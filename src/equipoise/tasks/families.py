"""Family adapters: what the v1.1 experiments need of each text family (method.md section 25.1).

One adapter per family, looked up with `ADAPTERS[family]` (an unknown family raises KeyError):
the configuration of a v1.1 run, the model and its training objective built from it, the FLOPs of
one optimizer step, the per-character log-probabilities on evaluation windows (from which BPC is
computed) and the declared trial axes. Nothing else: what the later families need is added with
them. The samplers, which only the evaluation and the pilot use, are in
`tasks/sampling_adapters.py`, so that the code fingerprint of the training does not cover them.
"""

import itertools
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import ClassVar

import torch
from torch import Tensor, nn

from equipoise.compute import flops
from equipoise.config import (
    Family,
    InferenceConfig,
    ObjectiveConfig,
    ReplayConfig,
    TextTransformerConfig,
    ThinkingConfig,
)
from equipoise.data.batch import Batch
from equipoise.energy.replay import ReplayBuffer
from equipoise.energy.thinking import ThinkingLoop
from equipoise.inference.evaluation import predict_ebt, predict_feedforward
from equipoise.inference.likelihood import InitialFn, log_probabilities, require_no_langevin
from equipoise.metrics.likelihood import (
    Bpc,
    LikelihoodKind,
    block_bits,
    bpc_from_block_bits,
    cross_entropy,
)
from equipoise.models.text_transformer import CausalTransformer, TextEnergy
from equipoise.runtime import make_generator
from equipoise.training.objectives import EBTObjective, FeedForwardObjective, PreparedObjective


def evaluated_steps(thinking: ThinkingConfig) -> int:
    """The inference step count at which the EBT is evaluated in v1.1: its largest trained step
    count, `steps_max` (design.md section 4.9, item 10; 4 in S2), the one source of the value."""
    return thinking.steps_max


def initial_logits(rows: int, length: int, vocabulary: int, generator: torch.Generator) -> Tensor:
    """The EBT's initial candidate logits, drawn from N(0, 1) (method.md section 4.1), on the
    generator's device."""
    return torch.randn((rows, length, vocabulary), generator=generator, device=generator.device)


def initial_fn(vocabulary: int) -> InitialFn:
    """`initial_logits` over `vocabulary` symbols, as a function of rows, length and generator,
    the form the samplers and the objective take."""
    return lambda rows, length, generator: initial_logits(rows, length, vocabulary, generator)


@dataclass(frozen=True)
class FamilyConfig:
    """The configuration a family is built from. The EBT needs its thinking, replay and
    evaluation inference configurations; the autoregressive model has none of them."""

    model: TextTransformerConfig
    thinking: ThinkingConfig | None = None
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    replay: ReplayConfig | None = None
    inference: InferenceConfig | None = None
    """The evaluated inference of the EBT (its likelihood and its own score)."""

    @classmethod
    def ebt_v1_1(
        cls,
        model: TextTransformerConfig,
        thinking: ThinkingConfig,
        effective_batch: int,
        objective: ObjectiveConfig | None = None,
    ) -> "FamilyConfig":
        """The EBT of a v1.1 run: the replay buffer of three optimizer steps of fresh rows of the
        effective batch (`ReplayConfig.for_batch`, method.md D17) and the evaluated inference at
        the largest trained step count (`evaluated_steps`; design.md section 4.9, item 10)."""
        return cls(
            model,
            thinking,
            objective or ObjectiveConfig(),
            ReplayConfig.for_batch(effective_batch),
            InferenceConfig(steps=evaluated_steps(thinking)),
        )


class Spacing(StrEnum):
    """How the values of a trial axis are spaced, which the edge rule extrapolates by (design.md
    section 4.3): by their ratio (geometric, positive values only) or their difference
    (linear)."""

    GEOMETRIC = "geometric"
    LINEAR = "linear"


@dataclass
class Built:
    """A built family: its model, its thinking loop (None without one) and its objective."""

    model: nn.Module
    loop: ThinkingLoop | None
    objective: PreparedObjective
    config: FamilyConfig


class FamilyAdapter(ABC):
    """What a v1.1 experiment needs of one family."""

    family: Family

    @abstractmethod
    def family_config(
        self,
        model: TextTransformerConfig,
        thinking: ThinkingConfig,
        effective_batch: int,
        candidate: dict | None = None,
    ) -> FamilyConfig:
        """The configuration of a v1.1 run of the family at `model`, with the protocol's S2
        `thinking` and `effective_batch`, and the hyperparameters of a tuned or trial
        `candidate` that enter the configuration; without a candidate, the configuration whose
        parameters every candidate shares."""

    @abstractmethod
    def build(self, config: FamilyConfig, replay_seed: int, device: torch.device) -> Built:
        """The model on `device` and its training objective; the parameters are drawn from the
        global generator (`runtime.seed_everything` first)."""

    @abstractmethod
    def step_flops(self, kind: str, config: FamilyConfig, rows: int, length: int) -> int:
        """FLOPs of one step of `kind` (the family's kinds in `compute/flops.py`)."""

    @abstractmethod
    def step_counter(self, config: FamilyConfig, length: int) -> flops.StepCounter:
        """The training FLOPs of one optimizer step from its rows and thinking steps."""

    @abstractmethod
    def evaluation_flops(
        self, config: FamilyConfig, rows: int, length: int, steps: int | None = None
    ) -> int:
        """The FLOPs of the log-probabilities of `rows` evaluation windows (`predict`); for the
        EBT at `steps` inference steps, by default the evaluated count (`evaluated`). They are not
        training FLOPs."""

    def evaluated(self, config: FamilyConfig) -> int | None:
        """The inference step count at which the family is evaluated: the EBT's largest trained
        step count (`evaluated_steps`); None for a family without inference steps."""
        return None

    @abstractmethod
    def chunk_log_probabilities(
        self, built: Built, windows: Batch, initial: Tensor | None, batch_size: int, steps: int
    ) -> Iterator[tuple[slice, Tensor]]:
        """The float64 log-probabilities of the next character of every position of `windows`,
        chunk by chunk of `batch_size` rows, with the rows of each chunk; for the EBT after
        `steps` inference steps from `initial`."""

    def initial(self, built: Built, windows: Batch, initial_seed: int) -> Tensor | None:
        """The initial logits of every row of `windows` (the EBT's, drawn at once from a CPU
        generator seeded with `initial_seed`); None for a family without them."""
        return None

    def predict(
        self,
        built: Built,
        windows: Batch,
        initial_seed: int,
        batch_size: int,
        device,
        steps: int | None = None,
    ) -> Tensor:
        """The log-probabilities (rows, S, V), float64 on the CPU, of the next character at
        every position of `windows`; for the EBT after `steps` inference steps (the evaluated
        count, `evaluated`, by default) from initial logits seeded with `initial_seed`."""
        steps = self.evaluated(built.config) if steps is None else steps
        windows = windows.to(device)
        initial = self.initial(built, windows, initial_seed)
        parts = self.chunk_log_probabilities(built, windows, initial, batch_size, steps)
        return torch.cat([values for _, values in parts])

    likelihood_kind: LikelihoodKind
    """The kind of the family's BPC, fixed per family (method.md section 26.1)."""

    @abstractmethod
    def embedding_parameters(self, built: Built) -> list[nn.Parameter]:
        """The family's vocabulary maps, left out of the non-embedding count N ([Kaplan]
        section 2.1; `compute/cost.py: non_embedding_parameter_count`). The models have no
        positional parameters (rotary positions)."""

    trial_axes: dict[str, Spacing]
    """The hyperparameters the family's tuning trials cover, in its declared order, each with
    the spacing of its values (design.md section 4.3; the values are item 7 of section 4.9)."""

    def trial_space(self, axes: dict[str, tuple[float, ...]]) -> list[dict[str, float]]:
        """The declared trials: every combination of the values of `axes`, whose names must be
        the family's `trial_axes` in that order, in grid order (the last axis fastest);
        ValueError for a value that is not positive on a geometric axis."""
        if tuple(axes) != tuple(self.trial_axes):
            raise ValueError(
                f"the {self.family} trial space covers {tuple(self.trial_axes)}, not {tuple(axes)}"
            )
        for axis, values in axes.items():
            if self.trial_axes[axis] is Spacing.GEOMETRIC and not all(v > 0 for v in values):
                raise ValueError(
                    f"the {self.family} axis {axis} is geometric; its values must be positive, "
                    f"not {values}"
                )
        return [
            dict(zip(axes, values, strict=True)) for values in itertools.product(*axes.values())
        ]

    @abstractmethod
    def likelihood_label(self, built: Built, initial_seed: int, steps: int) -> str:
        """The label of the family's BPC in a report."""

    def bpc(
        self,
        built: Built,
        windows: Batch,
        initial_seed: int,
        batch_size: int,
        device,
        steps: int | None = None,
    ) -> Bpc:
        """The BPC over the evaluation blocks `windows` (one block per row), with the family's
        kind and label, computed chunk by chunk so that only each block's bits are kept; the EBT
        at `steps` inference steps, by default the evaluated count (items 10 and 25 use other
        counts)."""
        steps = self.evaluated(built.config) if steps is None else steps
        windows = windows.to(device)
        initial = self.initial(built, windows, initial_seed)
        parts = self.chunk_log_probabilities(built, windows, initial, batch_size, steps)
        bits = torch.cat([block_bits(values, windows.target[rows].cpu()) for rows, values in parts])
        label = self.likelihood_label(built, initial_seed, steps)
        return bpc_from_block_bits(bits, windows.target.numel(), self.likelihood_kind, label)

    def primary_bpc(
        self, built: Built, windows: Batch, initial_seed: int, batch_size: int, device
    ) -> Bpc:
        """The BPC of C1: at the evaluated step count only (design.md section 4.9, item 10), the
        count every built EBT is configured for (`EBTAdapter.build`)."""
        return self.bpc(built, windows, initial_seed, batch_size, device)


class AutoregressiveAdapter(FamilyAdapter):
    family = Family.AUTOREGRESSIVE
    likelihood_kind = LikelihoodKind.EXACT
    trial_axes: ClassVar[dict[str, Spacing]] = {"learning_rate": Spacing.GEOMETRIC}

    def family_config(self, model, thinking, effective_batch, candidate=None) -> FamilyConfig:
        """The model as declared; no hyperparameter of a candidate enters it."""
        return FamilyConfig(model)

    def embedding_parameters(self, built: Built) -> list[nn.Parameter]:
        """The input embedding table and the output head (both V × D)."""
        return [built.model.backbone.embedding.weight, built.model.head.weight]

    def likelihood_label(self, built: Built, initial_seed: int, steps: int) -> str:
        return "exact"

    def step_flops(self, kind: str, config: FamilyConfig, rows: int, length: int) -> int:
        return flops.autoregressive_step_flops(kind, config.model, rows, length)

    def step_counter(self, config: FamilyConfig, length: int) -> flops.StepCounter:
        return flops.autoregressive_step_counter(config.model, length)

    def evaluation_flops(
        self, config: FamilyConfig, rows: int, length: int, steps: int | None = None
    ) -> int:
        return self.step_flops("forward", config, rows, length)

    def build(self, config: FamilyConfig, replay_seed: int, device: torch.device) -> Built:
        if config.thinking is not None or config.replay is not None:
            raise ValueError("the autoregressive model has no thinking and no replay")
        model = CausalTransformer(config.model).to(device)
        return Built(model, None, FeedForwardObjective(model, cross_entropy), config)

    def chunk_log_probabilities(self, built, windows, initial, batch_size, steps):
        for start in range(0, len(windows), batch_size):
            rows = slice(start, start + batch_size)
            final = predict_feedforward(built.model, windows.context[rows], batch_size).final
            yield rows, log_probabilities(final)


class EBTAdapter(FamilyAdapter):
    """The EBT's BPC is exact for its evaluated inference (decided 26 November 2026): at every
    position it outputs a normalized distribution over the vocabulary conditioned only on the
    preceding characters, so the product of these conditionals is a proper joint distribution
    and its bits per character are an exact code length, given the step count and the seed of
    the initial candidates."""

    family = Family.EBT
    likelihood_kind = LikelihoodKind.EXACT
    trial_axes: ClassVar[dict[str, Spacing]] = {
        "learning_rate": Spacing.GEOMETRIC,
        "step_size": Spacing.GEOMETRIC,
    }

    def family_config(self, model, thinking, effective_batch, candidate=None) -> FamilyConfig:
        """The v1.1 EBT (`FamilyConfig.ebt_v1_1`) with the candidate's step size α; without a
        candidate, the α of `thinking`, which changes no parameter."""
        if candidate is not None:
            thinking = replace(thinking, step_size=candidate["step_size"])
        return FamilyConfig.ebt_v1_1(model, thinking, effective_batch)

    def embedding_parameters(self, built: Built) -> list[nn.Parameter]:
        """The observed characters' embedding table (V × D), the projection of the predicted
        distribution onto the width (`vocab_to_embed`, V × D) and the step-index token's
        embedding."""
        model = built.model
        return [
            model.backbone.embedding.weight,
            model.vocab_to_embed.weight,
            model.step_embedding.weight,
        ]

    def likelihood_label(self, built: Built, initial_seed: int, steps: int) -> str:
        return f"exact at {steps} steps, seed {initial_seed}"

    def step_flops(self, kind: str, config: FamilyConfig, rows: int, length: int) -> int:
        return flops.ebt_step_flops(kind, config.model, rows, length, self.thinking(config))

    def step_counter(self, config: FamilyConfig, length: int) -> flops.StepCounter:
        return flops.ebt_step_counter(config.model, length, self.thinking(config), config.objective)

    def evaluation_flops(
        self, config: FamilyConfig, rows: int, length: int, steps: int | None = None
    ) -> int:
        """`steps` inference steps, the evaluated count by default, each a forward pass and the
        gradient with respect to the candidate (`predict_ebt` computes no final energy for the
        log-probabilities)."""
        steps = self.evaluated(config) if steps is None else steps
        return steps * self.step_flops("input_gradient", config, rows, length)

    def evaluated(self, config: FamilyConfig) -> int:
        return evaluated_steps(self.thinking(config))

    @staticmethod
    def thinking(config: FamilyConfig) -> ThinkingConfig:
        if config.thinking is None:
            raise ValueError("the EBT needs its thinking configuration")
        return config.thinking

    def build(self, config: FamilyConfig, replay_seed: int, device: torch.device) -> Built:
        if config.thinking is None or config.replay is None or config.inference is None:
            raise ValueError("the EBT needs its thinking, replay and inference configurations")
        evaluated = evaluated_steps(config.thinking)
        if config.inference.steps != evaluated:
            raise ValueError(
                f"the EBT is evaluated at {evaluated} inference steps, its largest trained count "
                f"(design.md section 4.9, item 10), its likelihood and its own score alike; this "
                f"configuration has {config.inference.steps}. Other step counts are passed to "
                "`bpc` as `steps`"
            )
        model = TextEnergy(config.model).to(device)
        loop = ThinkingLoop(config.thinking).to(device)
        replay = ReplayBuffer(config.replay, make_generator(replay_seed))
        initial = initial_fn(config.model.vocabulary)

        def batch_initial(batch: Batch, generator: torch.Generator) -> Tensor:
            return initial(*batch.context.shape, generator)

        objective = EBTObjective(
            model, loop, cross_entropy, config.objective, batch_initial, replay
        )
        return Built(model, loop, objective, config)

    def initial(self, built: Built, windows: Batch, initial_seed: int) -> Tensor:
        rows, length = windows.context.shape
        vocabulary = built.config.model.vocabulary
        return initial_logits(rows, length, vocabulary, make_generator(initial_seed))

    def chunk_log_probabilities(self, built, windows, initial, batch_size, steps):
        """The EBT's log-probabilities chunk by chunk; ValueError for Langevin noise, which no
        seeded generator would draw here (`likelihood.require_no_langevin`; design.md section 4.9,
        item 27)."""
        inference = replace(built.config.inference, steps=steps)
        require_no_langevin(inference)
        device = windows.context.device
        for start in range(0, len(windows), batch_size):
            rows = slice(start, start + batch_size)
            part = windows.rows(rows)
            predictions = predict_ebt(
                built.model, built.loop, part, initial[rows].to(device), inference, None,
                batch_size, False,
            )  # fmt: skip
            yield rows, log_probabilities(predictions.final)


ADAPTERS: dict[Family, FamilyAdapter] = {
    Family.AUTOREGRESSIVE: AutoregressiveAdapter(),
    Family.EBT: EBTAdapter(),
}
"""The adapter of every v1.1 family; `ADAPTERS[family]` raises KeyError for another."""
