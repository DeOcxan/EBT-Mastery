"""FLOPs of the text models per kind of step and per optimizer step, and the machine cost of a
run's trunk and branches (method.md section 22).

What is counted (design.md section 4.9, item 4): the executed matrix-product FLOPs, 2·m·n·k per
product of an (m, n) and an (n, k) matrix, for every product the implementation computes:
attention entries that a mask later removes are counted, and so is the EBT's soft input
embedding (the candidate distribution over the vocabulary times the V x D map). Element-wise
operations (normalization, activations, softmax, rotary positions, noise, the thinking update)
and index lookups (the token embedding) are not counted, for every family alike. This is what
`torch.utils.flop_counter.FlopCounterMode` counts, so the analytic count of this module and the
measured count (`measured_flops`) must agree exactly.

The counts are read from the code: `models/text_transformer.py` (the blocks, the embedding of
the candidate and the energy head), `models/causal_attention.py` (the two attention layouts of
the EBT) and `energy/thinking.py` (which gradients each kind of step takes). Every count is
proportional to the number of rows. The engine counts a run's training FLOPs step by step with
the family's step counter (`ebt_step_counter`, `autoregressive_step_counter`), and the machine
cost of its trunk and branches with `total_flops`; a mark's FLOPs are the protocol's marks.
"""

from collections.abc import Callable
from dataclasses import dataclass

from torch.utils.flop_counter import FlopCounterMode

from equipoise.config import (
    FFN_MULTIPLIER,
    STEP_TOKENS,
    Layout,
    ObjectiveConfig,
    TextTransformerConfig,
    ThinkingConfig,
    TrainingMode,
)

Kinds = dict[str, Callable[[int, int, int], int]]

EBT_KINDS: Kinds = {
    "second_order": lambda forward, backward, second: forward + backward + second,
    "input_gradient": lambda forward, backward, second: forward + backward,
    "forward": lambda forward, backward, second: forward,
}
"""The kinds of step of the EBT and the FLOPs of each per row from the counts per pass
(forward, backward, second_order) of `ebt_unit_flops`: a second-order training step (the
gradient with respect to the candidate keeps its graph and the loss reaches the weights through
it), an input-gradient-only step, which is also the cost of an inference step (one forward pass
and the gradient with respect to the candidate, without a graph), and a forward pass alone (the
final energy). Every EBT count of this module is built from this table (`kind_flops`)."""
AUTOREGRESSIVE_KINDS: Kinds = {
    "training": lambda forward, backward, second: forward + backward,
    "forward": lambda forward, backward, second: forward,
}
"""The kinds of step of the autoregressive model: one training step (forward and backward) and
one forward pass. Which family uses which table is the family adapter's (`tasks/families.py`)."""


def product(rows: int, inner: int, columns: int) -> int:
    """FLOPs of one (rows, inner) x (inner, columns) matrix product: 2·rows·inner·columns."""
    return 2 * rows * inner * columns


def linear_per_token(config: TextTransformerConfig) -> int:
    """FLOPs of the linear maps of one block for one token: the query, key and value map
    (D -> 3D), the output map (D -> D) and the SwiGLU gate, up (D -> h) and down (h -> D) maps,
    with D = dim and h = FFN_MULTIPLIER·D: 2·D·(3D + D + 3h) = 2·(4 + 3·FFN_MULTIPLIER)·D²,
    32·D² with FFN_MULTIPLIER 4."""
    dim, hidden = config.dim, FFN_MULTIPLIER * config.dim
    return product(1, dim, 3 * dim) + product(1, dim, dim) + 3 * product(1, dim, hidden)


def attention(queries: int, keys: int, dim: int) -> int:
    """FLOPs of one attention of `queries` positions over `keys` positions in every head: the
    scores Q Kᵀ and the weighted values, each 2·queries·keys·D summed over the heads."""
    return 2 * product(queries, dim, keys)


@dataclass(frozen=True)
class Parts:
    """The FLOPs of one row of the EBT by part of its forward pass, summed over the blocks."""

    observed_linear: int
    """The linear maps of the observed stream (the step-index token and the S tokens)."""
    observed_attention: int
    """The attention of the observed stream (split layout; 0 in the full layout)."""
    predicted_linear: int
    """The linear maps of the predicted stream (full layout: of the whole sequence)."""
    predicted_attention: int
    """The attention of the predictions (full layout: of the whole sequence)."""
    last_observed_rest: int
    """The rest of the last block's observed stream: its attention, output map and
    feed-forward, whose result no energy uses (split layout)."""
    embed: int
    """The soft input embedding of the candidate: (S, V) x (V, D)."""
    head: int
    """The energy head: (S, D) x (D, 1)."""

    @property
    def forward(self) -> int:
        return (
            self.observed_linear
            + self.observed_attention
            + self.predicted_linear
            + self.predicted_attention
            + self.embed
            + self.head
        )


def ebt_parts(config: TextTransformerConfig, length: int) -> Parts:
    """The parts of one row of the text EBT with `length` predicted positions.

    Split layout (§C.3): the observed stream has P + S positions (P = STEP_TOKENS) and attends
    causally within itself; each prediction attends to the P + S observed keys, every one of
    them computed and the later ones masked, and to its own key, whose score is an element-wise
    product and is not counted. Full layout (§C.4): one sequence of P + 2S positions with a
    square mask.
    """
    dim, depth, per_token = config.dim, config.depth, linear_per_token(config)
    observed = STEP_TOKENS + length
    embed, head = product(length, config.vocabulary, dim), product(length, dim, 1)
    if config.layout is Layout.FULL:
        tokens = observed + length
        return Parts(
            observed_linear=0,
            observed_attention=0,
            predicted_linear=depth * tokens * per_token,
            predicted_attention=depth * attention(tokens, tokens, dim),
            last_observed_rest=0,
            embed=embed,
            head=head,
        )
    qkv = product(observed, dim, 3 * dim)
    return Parts(
        observed_linear=depth * observed * per_token,
        observed_attention=depth * attention(observed, observed, dim),
        predicted_linear=depth * length * per_token,
        predicted_attention=depth * attention(length, observed, dim),
        last_observed_rest=observed * per_token - qkv + attention(observed, observed, dim),
        embed=embed,
        head=head,
    )


SECOND_ORDER_STEPS = {
    TrainingMode.S2: lambda steps: 1,
    TrainingMode.S1: lambda steps: steps,
    TrainingMode.FULL: lambda steps: steps,
}
"""Second-order steps of one training call of `steps` steps in each mode (energy/thinking.py):
S2 the last step only; S1 (input detached between steps) and full unroll every step."""


def ebt_unit_flops(
    config: TextTransformerConfig, length: int, thinking: ThinkingConfig
) -> tuple[int, int, int]:
    """FLOPs of one row of the EBT per counted pass: (forward, backward, second_order).

    - forward: one energy evaluation.
    - backward: the gradient of the energy with respect to the candidate. Only the products on
      the path from the candidate are differentiated, each once, for its first operand (split
      layout: the predicted stream; the observed stream does not depend on the candidate).
      Full layout: every linear map over the whole sequence once, and both operands of every
      attention product (both depend on the candidate), 2 per product.
    - second_order: what the loss adds when it reaches the weights through that gradient. On
      the path from the candidate each product of the forward pass is executed 4 times: the
      double backward of the gradient (with respect to the incoming gradient and to the
      weight) and the ordinary backward of the forward activations that the gradient uses
      (with respect to the input and to the weight); this holds with or without the energy in
      the step size. The energy head: once (the double backward with respect to its weight;
      its incoming gradient is the constant 1), plus twice more with `energy_scaled_step`,
      whose step α · exp(E / 9) takes the loss through the energy itself (energy/step_size.py).
      Full layout: each attention product 6 times (the double backward of both
      first-backward products, 4, and the ordinary backward of both operands, 2). The observed
      stream of the split layout gets the ordinary backward only (2 per product), except the
      last block's attention, output map and feed-forward, whose result no energy uses, and
      which get none.
    """
    parts = ebt_parts(config, length)
    head = (3 if thinking.energy_scaled_step else 1) * parts.head
    if config.layout is Layout.FULL:
        backward = parts.predicted_linear + 2 * parts.predicted_attention + parts.embed + parts.head
        second = 4 * parts.predicted_linear + 6 * parts.predicted_attention + 4 * parts.embed
        return parts.forward, backward, second + head
    backward = parts.predicted_linear + parts.predicted_attention + parts.embed + parts.head
    observed = parts.observed_linear + parts.observed_attention - parts.last_observed_rest
    second = 4 * (parts.predicted_linear + parts.predicted_attention + parts.embed) + 2 * observed
    return parts.forward, backward, second + head


def autoregressive_unit_flops(config: TextTransformerConfig, length: int) -> tuple[int, int, int]:
    """FLOPs of one row of the causal transformer per counted pass: (forward, backward, 0).

    Forward: the blocks over S positions with the S x S causal scores, and the output map
    (S, D) x (D, V). Backward: both operands of every product, 2 times the forward (the first
    block's input depends on the embedding, so its input gradient is taken too).
    """
    dim, depth = config.dim, config.depth
    forward = depth * (length * linear_per_token(config) + attention(length, length, dim))
    forward += product(length, dim, config.vocabulary)
    return forward, 2 * forward, 0


def kind_flops(kinds: Kinds, kind: str, unit: tuple[int, int, int], rows: int) -> int:
    """FLOPs of one step of `kind` from the counts per pass `unit` on `rows` rows; ValueError for a
    kind not in `kinds`."""
    if kind not in kinds:
        raise ValueError(f"no kind {kind!r}; expected one of {list(kinds)}")
    return rows * kinds[kind](*unit)


def ebt_step_flops(
    kind: str, config: TextTransformerConfig, rows: int, length: int, thinking: ThinkingConfig
) -> int:
    """FLOPs of one EBT step of `kind` (EBT_KINDS) on `rows` rows of `length` positions."""
    return kind_flops(EBT_KINDS, kind, ebt_unit_flops(config, length, thinking), rows)


def autoregressive_step_flops(
    kind: str, config: TextTransformerConfig, rows: int, length: int
) -> int:
    """FLOPs of one autoregressive step of `kind` (AUTOREGRESSIVE_KINDS)."""
    return kind_flops(AUTOREGRESSIVE_KINDS, kind, autoregressive_unit_flops(config, length), rows)


def training_call_flops(
    config: TextTransformerConfig, thinking: ThinkingConfig, rows: int, length: int, steps: int
) -> int:
    """FLOPs of one EBT training call of `steps` thinking steps on `rows` rows (replayed rows
    included): the second-order steps of the mode (SECOND_ORDER_STEPS) are second-order steps,
    the others input-gradient-only steps (EBT_KINDS)."""
    unit = ebt_unit_flops(config, length, thinking)
    second_order = SECOND_ORDER_STEPS[thinking.mode](steps)
    return kind_flops(EBT_KINDS, "second_order", unit, rows * second_order) + kind_flops(
        EBT_KINDS, "input_gradient", unit, rows * (steps - second_order)
    )


def check_objective(objective: ObjectiveConfig) -> None:
    """ValueError for an EBT objective with a contrastive or energy-regularization weight: its
    energy of the target adds a forward pass and a backward pass to the weights, which this
    module does not count and `PassCount` records like the thinking passes."""
    weights = {
        "contrastive_weight": objective.contrastive_weight,
        "energy_regularization_weight": objective.energy_regularization_weight,
    }
    used = [name for name, weight in weights.items() if weight > 0]
    if used:
        raise ValueError(f"no FLOP count for an objective with {', '.join(used)}")


StepCounter = Callable[[int, int | None], int]
"""The training FLOPs of one optimizer step from its rows (replayed rows included) and the
thinking steps drawn (None without thinking), chosen once per run by the family adapter."""


def ebt_step_counter(
    config: TextTransformerConfig,
    length: int,
    thinking: ThinkingConfig,
    objective: ObjectiveConfig,
) -> StepCounter:
    """`training_call_flops` of the EBT; an objective whose extra passes are not counted raises
    (`check_objective`)."""
    check_objective(objective)
    return lambda rows, steps: training_call_flops(config, thinking, rows, length, steps)


def autoregressive_step_counter(config: TextTransformerConfig, length: int) -> StepCounter:
    """The training step of the autoregressive model."""
    training = autoregressive_step_flops("training", config, 1, length)
    return lambda rows, steps: rows * training


def autoregressive_prefill_flops(config: TextTransformerConfig, prompt: int) -> int:
    """FLOPs of one row of the causal transformer filling its key-value cache with a prompt of
    `prompt` positions (`inference/kv_cache.py`): the blocks over the prompt with the
    prompt x prompt causal scores, and the output map at the last position only."""
    dim, depth = config.dim, config.depth
    blocks = depth * (prompt * linear_per_token(config) + attention(prompt, prompt, dim))
    return blocks + product(1, dim, config.vocabulary)


def autoregressive_cached_step_flops(config: TextTransformerConfig, keys: int) -> int:
    """FLOPs of one row of the causal transformer for one new position with the key-value
    cache, `keys` positions attended to (the cached ones and the new one): the linear maps of
    one token, the attention of one query over `keys` keys in every block, and the output map."""
    dim, depth = config.dim, config.depth
    blocks = depth * (linear_per_token(config) + attention(1, keys, dim))
    return blocks + product(1, dim, config.vocabulary)


def autoregressive_generation_flops(
    config: TextTransformerConfig, rows: int, prompt: int, length: int, cache: bool
) -> int:
    """FLOPs of generating `length` characters after a prompt of `prompt` characters on `rows`
    rows (`inference/sampling.py: AutoregressiveSampler`), the whole sequence within the
    context. Without the cache, character i (from 0) costs a forward pass over the prompt + i
    positions so far, the output map at every position included. With the cache, the prompt
    fills it once and each later character costs one cached step over the keys so far: the
    prefill gives the first character's logits, and characters 1, ..., length - 1 attend to
    prompt + 1, ..., prompt + length - 1 keys. The own score (the log-likelihood) comes from
    the same logits and adds nothing."""
    if prompt < 1 or length < 1:
        raise ValueError("generation needs a prompt and at least one character")
    if not cache:
        per_row = sum(autoregressive_unit_flops(config, prompt + i)[0] for i in range(length))
        return rows * per_row
    per_row = autoregressive_prefill_flops(config, prompt) + sum(
        autoregressive_cached_step_flops(config, prompt + i + 1) for i in range(length - 1)
    )
    return rows * per_row


def ebt_inference_flops(
    config: TextTransformerConfig,
    thinking: ThinkingConfig,
    rows: int,
    length: int,
    steps: int,
    final_energy: bool,
) -> int:
    """FLOPs of one EBT inference of `steps` thinking steps on `rows` rows of `length`
    positions: each step an input-gradient-only step, and with `final_energy` one more forward
    pass for the energy of the final candidate (EBT_KINDS)."""
    unit = ebt_unit_flops(config, length, thinking)
    total = kind_flops(EBT_KINDS, "input_gradient", unit, rows * steps)
    return total + (kind_flops(EBT_KINDS, "forward", unit, rows) if final_energy else 0)


def ebt_uncached_generation_flops(
    config: TextTransformerConfig,
    thinking: ThinkingConfig,
    rows: int,
    prompt: int,
    length: int,
    steps: int,
) -> int:
    """FLOPs of generating `length` characters after a prompt of `prompt` characters on `rows`
    rows with `steps` thinking steps per character by recomputing the whole sequence for every
    character, as the authors' `inference/nlp/generate_text.py` does (the reference path of
    `inference/sampling.py: EBTSampler`): character i (from 0) costs one inference of `steps`
    steps over the prompt + i positions so far. The own score is not included."""
    if prompt < 1 or length < 1:
        raise ValueError("generation needs a prompt and at least one character")
    return sum(
        ebt_inference_flops(config, thinking, rows, prompt + i, steps, False) for i in range(length)
    )


def ebt_observed_flops(config: TextTransformerConfig, cached: int, new: int) -> int:
    """FLOPs of one row of the EBT extending its observed stream (`inference/kv_cache.py:
    ObservedStreamCache`) by `new` positions after `cached` stored ones: every block but the last
    runs the new positions in full (linear maps and the attention of `new` queries over
    `cached + new` keys, masked entries counted); the last block computes their queries, keys
    and values only, since no prediction uses its output."""
    dim, depth, per_token = config.dim, config.depth, linear_per_token(config)
    full = (depth - 1) * (new * per_token + attention(new, cached + new, dim))
    return full + product(new, dim, 3 * dim)


def ebt_newest_step_flops(config: TextTransformerConfig, keys: int) -> int:
    """FLOPs of one row of one thinking step on the newest prediction alone (`inference/kv_cache.py:
    NewestPredictionEnergy`) attending to `keys` cached observed positions: the forward pass (the
    candidate's embedding (1, V) x (V, D), every block's linear maps for one token and its
    attention of one query over `keys` keys, the energy head) and the candidate gradient, which
    differentiates each of these products once for its first operand: twice the forward."""
    dim, depth = config.dim, config.depth
    forward = depth * (linear_per_token(config) + attention(1, keys, dim))
    forward += product(1, config.vocabulary, dim) + product(1, dim, 1)
    return 2 * forward


def ebt_cached_generation_flops(
    config: TextTransformerConfig, rows: int, prompt: int, length: int, steps: int
) -> int:
    """FLOPs of generating `length` characters after a prompt of `prompt` characters on `rows`
    rows with `steps` thinking steps per character on the optimized exact path: the observed
    stream is computed once (the step-index token and the prompt for the first character, one
    new position for each later one) and `steps` steps run on the newest prediction only, which
    attends to the STEP_TOKENS + prompt + i observed positions. The own score is not included."""
    if prompt < 1 or length < 1:
        raise ValueError("generation needs a prompt and at least one character")
    total = 0
    for i in range(length):
        keys = STEP_TOKENS + prompt + i
        new = keys if i == 0 else 1
        total += ebt_observed_flops(config, keys - new, new)
        total += steps * ebt_newest_step_flops(config, keys)
    return rows * total


def ebt_score_flops(
    config: TextTransformerConfig,
    thinking: ThinkingConfig,
    rows: int,
    tokens: int,
    score_steps: int,
) -> int:
    """FLOPs of the EBT's own score of `rows` sequences of `tokens` characters, the prompt and the
    generated ones: one inference of `score_steps` steps with the final energy over the
    tokens - 1 positions of their context (`inference.sampling.ebt_score`)."""
    return ebt_inference_flops(config, thinking, rows, tokens - 1, score_steps, True)


@dataclass(frozen=True)
class Branch:
    """The cool-down branch of one compute mark."""

    start: int
    """Training FLOPs of the trunk at the start of the cool-down."""
    flops: int
    """Training FLOPs of the branch itself."""


def total_flops(trunk: int, branches: list[Branch]) -> int:
    """The machine cost of a trunk of `trunk` FLOPs and all its branches, reported separately
    from the FLOPs of each mark. ValueError if a branch starts after the end of the trunk."""
    late = [branch.start for branch in branches if branch.start > trunk]
    if late:
        raise ValueError(f"branches start at {late}, after the trunk's {trunk} FLOPs")
    return trunk + sum(branch.flops for branch in branches)


def paper_convention(non_embedding_parameters: int, tokens: int) -> int:
    """The sensitivity convention of [EBT] Appendix D.5 for one second-order step: F + B + B =
    10N FLOPs per token on the doubled sequence, that is 2 · 10 · N per observed token, with N
    the non-embedding parameters."""
    return 2 * 10 * non_embedding_parameters * tokens


def measured_flops(step: Callable[[], object]) -> int:
    """The matrix-product FLOPs that `torch.utils.flop_counter.FlopCounterMode` counts while
    `step` runs."""
    counter = FlopCounterMode(display=False)
    with counter:
        step()
    return counter.get_total_flops()
