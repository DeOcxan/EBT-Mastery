"""Key-value caches: of the causal transformer and of the EBT's observed stream (method.md section
25.6).

The prompt fills the cache once (`prefill`); each later position computes its query, key and
value only, appends its key and value, and attends to every cached position (`step`). The
positions are absolute, from 0, so the whole sequence must fit in the cache's capacity; there
is no sliding window. The logits equal those of the uncached model up to floating-point
rounding: a one-row attention product is not bitwise identical to the same row of the square
one (docs/numerics.md, consequence 2).
"""

import torch
from torch import Tensor

from equipoise.config import STEP_TOKENS
from equipoise.energy.energy import EnergyModel
from equipoise.models.attention import attention
from equipoise.models.causal_attention import causal_mask, prediction_attention
from equipoise.models.text_transformer import CausalTransformer, TextEnergy


class KeyValueStore:
    """The keys and values of every block for `capacity` positions, the storage of both caches
    here: `put` writes a block's keys and values of positions [start, start + new) and returns
    those of positions [0, start + new)."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("a cache needs at least one position")
        self.capacity = capacity
        self.keys: list[Tensor] = []
        self.values: list[Tensor] = []

    def put(self, index: int, key: Tensor, value: Tensor, start: int) -> tuple[Tensor, Tensor]:
        end = start + key.shape[-2]
        if end > self.capacity:
            raise ValueError(f"{end} positions exceed the cache's {self.capacity}")
        if index == len(self.keys):
            shape = (*key.shape[:2], self.capacity, key.shape[-1])
            self.keys.append(key.new_empty(shape))
            self.values.append(value.new_empty(shape))
        self.keys[index][:, :, start:end] = key
        self.values[index][:, :, start:end] = value
        return self.keys[index][:, :, :end], self.values[index][:, :, :end]


class KeyValueCache:
    """The cached keys and values of every block of `model` for `capacity` positions."""

    def __init__(self, model: CausalTransformer, capacity: int) -> None:
        self.model, self.store = model, KeyValueStore(capacity)
        self.capacity = capacity
        self.length = 0

    def _run_blocks(self, x: Tensor, positions: Tensor, mask: Tensor | None) -> Tensor:
        """Run the blocks on the new positions `x`, storing their keys and values."""
        for index, block in enumerate(self.model.backbone.blocks):
            query, key, value = block.project(x, positions)
            keys, values = self.store.put(index, key, value, self.length)
            x = block.finish(x, attention(query, keys, values, mask))
        self.length += x.shape[1]
        return x

    def _logits(self, x: Tensor) -> Tensor:
        """Next-character logits (B, V) at the last position of `x`."""
        return self.model.head(self.model.backbone.norm(x[:, -1:]))[:, 0]

    @torch.no_grad()
    def prefill(self, tokens: Tensor) -> Tensor:
        """Fill the empty cache with `tokens` (B, P); the logits (B, V) after the last one."""
        if self.length:
            raise ValueError("prefill needs an empty cache")
        size = tokens.shape[1]
        if size > self.capacity:
            raise ValueError(f"{size} positions exceed the cache's {self.capacity}")
        positions = torch.arange(size, device=tokens.device)
        x = self.model.backbone.embed(tokens)
        return self._logits(self._run_blocks(x, positions, causal_mask(size, tokens.device)))

    @torch.no_grad()
    def step(self, token: Tensor) -> Tensor:
        """Append one token per row, `token` (B,); the logits (B, V) after it."""
        if not self.length:
            raise ValueError("step needs a filled cache (prefill)")
        if self.length >= self.capacity:
            raise ValueError(f"the cache's {self.capacity} positions are full")
        positions = torch.tensor([self.length], device=token.device)
        x = self.model.backbone.embed(token.view(-1, 1))
        return self._logits(self._run_blocks(x, positions, None))


class ObservedStreamCache:
    """The keys and values of every block of the EBT's observed stream (method.md section 25.6).

    The observed stream (the step-index token, then the observed characters) is causal and does
    not depend on the candidates, so a generated character extends it by one position without
    recomputing the others. Positions are absolute, as in `TextEnergy` (step-index token at 0,
    character j at STEP_TOKENS + j). The last block's output is not computed: no prediction uses
    it, only its keys and values.
    """

    def __init__(self, model: TextEnergy, capacity: int) -> None:
        self.model, self.store = model, KeyValueStore(capacity)
        self.capacity = capacity
        self.length = 0

    @torch.no_grad()
    def extend(self, tokens: Tensor) -> None:
        """Append the characters `tokens` (B, k); the first call adds the step-index token
        before them."""
        backbone = self.model.backbone
        x = backbone.embed(tokens)
        if self.length == 0:
            step = self.model.step_embedding.weight.expand(len(tokens), -1, -1)
            x = torch.cat((step, x), dim=1)
        start, new = self.length, x.shape[1]
        end = start + new
        if end > self.capacity:
            raise ValueError(f"{end} observed positions exceed the cache's {self.capacity}")
        positions = torch.arange(start, end, device=tokens.device)
        mask = causal_mask(new, tokens.device, start)
        last = len(backbone.blocks) - 1
        for index, block in enumerate(backbone.blocks):
            query, key, value = block.project(x, positions)
            keys, values = self.store.put(index, key, value, start)
            if index < last:
                x = block.finish(x, attention(query, keys, values, mask))
        self.length = end


class NewestPredictionEnergy(EnergyModel):
    """The EBT's energy of its newest prediction alone, the candidate for the character after the
    last observed one, from the cached observed stream (method.md section 25.6).

    A prediction attends only to the observed stream up to its position and to itself
    (`models/causal_attention.py: prediction_attention`), and nothing in the thinking loop couples
    positions (the energy of each position depends on its own candidate only, the step size and
    the noise are per position, and there is no normalization or clipping across positions), so
    thinking on this position alone gives the newest position of the full computation.
    """

    candidate_event_dims = 1

    def __init__(self, model: TextEnergy, cache: ObservedStreamCache) -> None:
        super().__init__()
        self.model, self.cache = model, cache

    def transform_candidate(self, candidate: Tensor) -> Tensor:
        return self.model.transform_candidate(candidate)

    def encode_candidate(self, variable: Tensor) -> Tensor:
        return self.model.encode_candidate(variable)

    def after_step(self, candidate: Tensor) -> Tensor:
        return self.model.after_step(candidate)

    def energy(self, context: Tensor | None, encoded: Tensor) -> Tensor:
        """`encoded` (B, 1, D): the newest prediction, at position STEP_TOKENS + (number of
        observed characters), the position `TextEnergy` gives it; (B, 1) energies."""
        if encoded.shape[1] != 1:
            raise ValueError("the newest prediction is one position")
        observed = self.cache.length
        if observed <= STEP_TOKENS:
            raise ValueError("the observed stream holds no character")
        positions = torch.tensor([observed], device=encoded.device)
        predicted = encoded
        for index, block in enumerate(self.model.backbone.blocks):
            query, key, value = block.project(predicted, positions)
            keys = self.cache.store.keys[index][:, :, :observed]
            values = self.cache.store.values[index][:, :, :observed]
            predicted = block.finish(
                predicted, prediction_attention(query, keys, values, key, value)
            )
        return self.model.head(self.model.backbone.norm(predicted)).squeeze(-1)
