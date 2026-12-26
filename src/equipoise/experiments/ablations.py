"""The training components W5 can ablate (design.md section 4.9, item 21; questions.md G6).

Each component names the families it applies to, the change of the family's configuration, and
the protocol fields it replaces. Which components each family ablates is open (item 21), with
the same run budget for every family. Beside them, the `w5` stage always trains the reference
(`REFERENCE`, the identity component: nothing changed) per family and seed, at the same mark,
data size and seeds, inside that budget; W5 compares each component with it (owner,
2026-11-28). The EBT's components are those of the v1.0 design of G6
that change one setting of the S2 text configuration; the full and fixed-step variants of G6 need
a value the design does not give (the fixed step count) and are added when item 21 names it.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from equipoise.config import Family, ReplayConfig, TrainingMode
from equipoise.tasks.families import FamilyConfig, evaluated_steps


@dataclass(frozen=True)
class Component:
    families: frozenset
    adjust: Callable[[FamilyConfig], FamilyConfig] = lambda config: config
    overrides: dict = field(default_factory=dict)


def thinking(**changes) -> Callable[[FamilyConfig], FamilyConfig]:
    """A component that changes the EBT's thinking configuration by `changes`; its evaluated
    inference follows the changed thinking, at its largest trained step count (design.md
    section 4.9, item 10; `families.evaluated_steps`), so that a component changing the step
    counts is evaluated at its own."""

    def adjust(config: FamilyConfig) -> FamilyConfig:
        changed = replace(config.thinking, **changes)
        inference = replace(config.inference, steps=evaluated_steps(changed))
        return replace(config, thinking=changed, inference=inference)

    return adjust


EBT_ONLY = frozenset({Family.EBT})
BOTH = frozenset(Family)

REFERENCE = "identity"
"""The unablated reference of W5: the family's tuned configuration, nothing changed."""

COMPONENTS: dict[str, Component] = {
    REFERENCE: Component(BOTH),
    "no_langevin": Component(EBT_ONLY, thinking(langevin_std=0.0)),
    "fixed_step_size": Component(EBT_ONLY, thinking(step_size_jitter=1.0)),
    "no_replay": Component(
        EBT_ONLY, lambda config: replace(config, replay=ReplayConfig(capacity=1, fraction=0.0))
    ),
    "s1": Component(EBT_ONLY, thinking(mode=TrainingMode.S1)),
    "full_unroll": Component(EBT_ONLY, thinking(mode=TrainingMode.FULL)),
    "no_weight_decay": Component(BOTH, overrides={"weight_decay": 0.0}),
}
"""The components W5 trains, by name: the reference and those a declaration can name."""


def trained(names) -> tuple[str, ...]:
    """The components W5 trains for a family that declares `names`: the reference first."""
    return (REFERENCE, *names)


def check_components(components: dict, runs: int) -> None:
    """ValueError, before any run, unless every family's components exist, apply to it, do not
    name the reference (trained for every family anyway), and give every family the same run
    budget, the reference's runs included ((1 + components) × runs)."""
    for family, names in components.items():
        if REFERENCE in names:
            raise ValueError(f"{family} declares the W5 reference {REFERENCE!r}: it is always "
                             "trained, beside the declared components")  # fmt: skip
        unknown = [n for n in names if n not in COMPONENTS or family not in COMPONENTS[n].families]
        if unknown:
            raise ValueError(f"no W5 component {unknown} for {family}")
    budgets = {str(family): len(trained(names)) * runs for family, names in components.items()}
    if len(set(budgets.values())) != 1 or set(components) != set(Family):
        raise ValueError(f"W5 needs the same run budget for every family; declared: {budgets}")
