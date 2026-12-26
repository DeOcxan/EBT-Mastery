"""The thinking loop: gradient descent on the energy (method.md sections 5 to 8 and 10)."""

import contextlib
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from equipoise.compute.cost import PassCount
from equipoise.config import InferenceConfig, ThinkingConfig, TrainingMode
from equipoise.energy.energy import EnergyModel
from equipoise.energy.step_size import StepSize


@dataclass
class Trajectory:
    """Result of one call of the thinking loop."""

    candidates: list[Tensor]
    """ŷ_0, ..., ŷ_k: the initial candidate followed by the candidate after every step."""
    energies: list[Tensor]
    """E(x, v_i) for i < k, with v_i = transform_candidate(ŷ_i + η_i), the thinking variable
    of each step.

    In training, the energy of a step that keeps its second-order graph keeps its graph too, so
    that a loss on it, such as the contrastive loss (method.md section 16), reaches the
    parameters. All other energies, and all energies at inference, are detached."""
    final_energy: Tensor | None
    """E(x, transform_candidate(ŷ_k)), computed only when requested; detached."""
    step_size: Tensor
    """α per energy element after jitter and before energy scaling; detached."""
    steps: int
    cost: PassCount


@dataclass(frozen=True)
class StepPolicy:
    """What differs between thinking in training and at evaluation (method.md sections 5 and
    6.2), decided once per call."""

    training: bool
    mode: TrainingMode

    def keeps_graph(self, step: int, steps: int) -> bool:
        """Whether step `step` of `steps` keeps its second-order graph: every step in S1 and the
        full unroll, the last in S2, none at evaluation."""
        return self.training and (self.mode is not TrainingMode.S2 or step == steps - 1)

    def fresh_leaf(self, candidate: Tensor) -> bool:
        """Whether a step starts from a detached candidate: at evaluation, in S1, and for a
        candidate without a graph."""
        return not self.training or self.mode is TrainingMode.S1 or not candidate.requires_grad

    def update(self):
        """The context of the update: with gradients in training, without at evaluation."""
        return contextlib.nullcontext() if self.training else torch.no_grad()

    def kept(self, candidate: Tensor) -> Tensor:
        """A candidate as the trajectory keeps it: with its graph in training, detached at
        evaluation."""
        return candidate if self.training else candidate.detach()


@dataclass
class ThinkingDraws:
    """Every random draw of one call of the thinking loop, made before the first step.

    Drawn in the order the loop uses them: the step count, the jitter of α, then the Langevin
    noise of every step. Every tensor has the rows of the call along dimension 0, so the draws
    of one batch can be split by rows (`rows`) and each part gets the numbers it would get in
    the whole batch.
    """

    steps: int
    jitter: Tensor | None
    """Uniform draws of the step-size jitter per energy element (`StepSize.draw_jitter`)."""
    noise: list[Tensor | None]
    """Langevin noise ε of each step, of the candidate's shape; None without noise."""

    def rows(self, index: slice) -> "ThinkingDraws":
        """The draws of the rows `index`."""
        return ThinkingDraws(
            steps=self.steps,
            jitter=None if self.jitter is None else self.jitter[index],
            noise=[None if eps is None else eps[index] for eps in self.noise],
        )


class ThinkingLoop(nn.Module):
    """Runs ŷ <- after_step(v - α ∇_v E(x, v)), v = transform_candidate(ŷ + η), and owns α.

    For an identity transform and no noise this is ŷ <- ŷ - α ∇ŷ E(x, ŷ) (method.md sections
    4.1, 5 and 10).
    """

    def __init__(self, config: ThinkingConfig) -> None:
        super().__init__()
        self.config = config
        self.step_size = StepSize(
            config.step_size,
            learnable=config.step_size_learnable,
            jitter=config.step_size_jitter,
            energy_scaled=config.energy_scaled_step,
        )

    def train_trajectory(
        self,
        model: EnergyModel,
        context: Tensor | None,
        initial: Tensor,
        generator: torch.Generator | None = None,
    ) -> Trajectory:
        """Thinking during training (method.md sections 6.2, 7, 8.1, 8.2).

        The step count is drawn once per call from {steps_min, ..., steps_max}; α is jittered
        per energy element; Langevin noise uses `config.langevin_std`. The graph kept between
        steps follows `config.mode` as in the table of method.md section 6.2. The returned
        candidates keep their graph so that the training loss reaches the parameters.
        """
        draws = self.draw(model.energy_shape(initial), initial, generator)
        return self.run_with(model, context, initial, draws)

    def draw(
        self,
        energy_shape: torch.Size,
        initial: Tensor,
        generator: torch.Generator | None,
        steps: int | None = None,
        langevin_std: float | None = None,
        training: bool = True,
    ) -> ThinkingDraws:
        """The draws of one call: the step count (drawn from {steps_min, ..., steps_max} unless
        `steps` is given), the jitter of α (training only) and the Langevin noise of each step
        with `langevin_std` (default `config.langevin_std`), in this order."""
        if steps is None:
            steps = self._sample_steps(generator)
        std = self.config.langevin_std if langevin_std is None else langevin_std
        jitter = self.step_size.draw_jitter(energy_shape, training, generator)
        noise = [
            std
            * torch.randn(
                initial.shape, generator=generator, dtype=initial.dtype, device=initial.device
            )
            if std > 0
            else None
            for _ in range(steps)
        ]
        return ThinkingDraws(steps=steps, jitter=jitter, noise=noise)

    def run_with(
        self, model: EnergyModel, context: Tensor | None, initial: Tensor, draws: ThinkingDraws
    ) -> Trajectory:
        """Thinking during training from the draws `draws` (`draw`), so that the draws of a
        batch can be made once and its rows thought in parts (method.md section 23)."""
        policy = StepPolicy(training=True, mode=self.config.mode)
        return self._run(model, context, initial, draws=draws, policy=policy, final_energy=False)

    def infer(
        self,
        model: EnergyModel,
        context: Tensor | None,
        initial: Tensor,
        config: InferenceConfig,
        generator: torch.Generator | None = None,
        final_energy: bool = False,
    ) -> Trajectory:
        """Thinking at evaluation (method.md sections 5.1 and 7).

        Runs exactly `config.steps` steps with the clamped α, no step-size or step-count
        randomness and Langevin noise `config.langevin_std`. Every step is detached and no
        second-order graph is built, whatever the training mode. Works inside torch.no_grad():
        gradients are enabled internally for the candidate only. All outputs are detached.
        """
        draws = self.draw(
            model.energy_shape(initial),
            initial,
            generator,
            steps=config.steps,
            langevin_std=config.langevin_std,
            training=False,
        )
        policy = StepPolicy(training=False, mode=self.config.mode)
        return self._run(
            model, context, initial, draws=draws, policy=policy, final_energy=final_energy
        )

    def _sample_steps(self, generator: torch.Generator | None) -> int:
        """Step count for one training call, uniform in {steps_min, ..., steps_max} (8.2)."""
        low, high = self.config.steps_min, self.config.steps_max
        if low == high:
            return low
        device = generator.device if generator is not None else "cpu"
        return int(torch.randint(low, high + 1, (1,), generator=generator, device=device).item())

    def _run(
        self,
        model: EnergyModel,
        context: Tensor | None,
        initial: Tensor,
        *,
        draws: ThinkingDraws,
        policy: StepPolicy,
        final_energy: bool,
    ) -> Trajectory:
        energy_shape = model.energy_shape(initial)
        steps = draws.steps
        cost = PassCount()

        with torch.enable_grad():
            alpha = self.step_size.from_jitter(energy_shape, draws.jitter).to(initial.dtype)
            candidate = initial
            candidates = [policy.kept(initial)]
            energies = []
            for i in range(steps):
                keep_graph = policy.keeps_graph(i, steps)
                candidate, energy = self._step(
                    model, context, candidate, alpha, draws.noise[i], keep_graph, policy, cost
                )
                candidates.append(policy.kept(candidate))
                energies.append(energy if keep_graph else energy.detach())

            last_energy = None
            if final_energy:
                with torch.no_grad():
                    variable = model.transform_candidate(candidate.detach())
                    last_energy = self._energy(model, context, variable, energy_shape)
                cost.forward += 1

        return Trajectory(
            candidates=candidates,
            energies=energies,
            final_energy=last_energy,
            step_size=alpha.detach(),
            steps=steps,
            cost=cost,
        )

    def _step(
        self,
        model: EnergyModel,
        context: Tensor | None,
        candidate: Tensor,
        alpha: Tensor,
        noise: Tensor | None,
        keep_graph: bool,
        policy: StepPolicy,
        cost: PassCount,
    ) -> tuple[Tensor, Tensor]:
        """One thinking step: the next candidate and the energy of this one; the passes are
        added to `cost`."""
        # S1 and evaluation start every step from a detached candidate. S2 and full unroll keep
        # the chain; a candidate without a graph becomes a fresh leaf.
        if policy.fresh_leaf(candidate):
            candidate = candidate.detach().requires_grad_(True)

        # Langevin noise is added before the energy (method.md section 7, disagreement D4 with
        # Eq. 2 of the paper). The gradient is taken with respect to the thinking variable of the
        # noisy point, and the step starts from it (4.1).
        noisy = candidate
        if noise is not None:
            noisy = candidate + noise

        variable = model.transform_candidate(noisy)
        energy = self._energy(model, context, variable, model.energy_shape(candidate))
        cost.forward += 1
        (gradient,) = torch.autograd.grad(energy.sum(), variable, create_graph=keep_graph)
        cost.backward += 1
        if keep_graph:
            cost.second_order += 1
        if not torch.isfinite(gradient).all():
            raise FloatingPointError("non-finite candidate gradient during thinking")

        # Under truncation and at evaluation the energy in the step size is a constant.
        step_energy = energy if keep_graph else energy.detach()
        step = self.step_size.scale(alpha, step_energy)
        step = step.reshape(*step.shape, *([1] * (variable.dim() - step.dim())))
        with policy.update():
            candidate = model.after_step(variable - step * gradient)
        return candidate, energy

    @staticmethod
    def _energy(
        model: EnergyModel, context: Tensor | None, variable: Tensor, energy_shape: torch.Size
    ) -> Tensor:
        energy = model.energy(context, model.encode_candidate(variable))
        if energy.shape != energy_shape:
            raise ValueError(
                f"energy has shape {tuple(energy.shape)}, expected {tuple(energy_shape)}"
            )
        return energy
