"""FLOPs per kind of step, per run and per compute mark (method.md section 22).

The analytic counts of `equipoise.compute.flops` are checked by hand on small cases and against
`torch.utils.flop_counter.FlopCounterMode` exactly, per kind of step, for both families, on the
CPU in float64: at three sizes used when the formulas were written, at a held-out size, and for
every thinking mode with and without the energy-scaled step.
"""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from equipoise.compute import flops
from equipoise.compute.cost import PassCount
from equipoise.config import (
    InferenceConfig,
    ObjectiveConfig,
    ReplayConfig,
    TextTransformerConfig,
    ThinkingConfig,
    TrainingMode,
)
from equipoise.data.batch import Batch
from equipoise.energy.replay import ReplayBuffer
from equipoise.energy.thinking import ThinkingLoop
from equipoise.models.text_transformer import CausalTransformer, TextEnergy
from equipoise.training.objectives import EBTObjective, trajectory_loss

SIZES = [
    # (vocabulary, dim, depth, head width, rows, length)
    (5, 8, 1, 4, 2, 3),
    (7, 12, 2, 4, 1, 5),
    (6, 16, 3, 8, 3, 4),
]
"""Three small sizes, the ones used when the formulas were written."""
HELD_OUT = (11, 32, 4, 8, 2, 16)
"""A size not used when the formulas were written."""
S2 = ThinkingConfig(
    mode=TrainingMode.S2,
    step_size=0.5,
    step_size_jitter=2.0,
    energy_scaled_step=True,
    steps_min=2,
    steps_max=4,
    langevin_std=3.0,
)
"""The S2 thinking of the text EBT (method.md 18.4)."""


def fixed(thinking: ThinkingConfig, steps: int) -> ThinkingConfig:
    return replace(thinking, steps_min=steps, steps_max=steps)


def text_loss(candidate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(candidate.reshape(-1, candidate.shape[-1]), target.reshape(-1))


def ebt_case(size, layout="split", seed=1):
    vocabulary, dim, depth, width, rows, length = size
    config = TextTransformerConfig(vocabulary, dim, depth, layout, head_width=width)
    torch.manual_seed(seed)
    model = TextEnergy(config).double()
    context = torch.randint(0, vocabulary, (rows, length))
    initial = torch.randn(rows, length, vocabulary, dtype=torch.float64)
    return config, model, context, initial


def training_call(model, context, initial, thinking):
    """One training call of the thinking loop and the backward pass of its loss, in its mode."""

    def call():
        loop = ThinkingLoop(thinking).double()
        trajectory = loop.train_trajectory(model, context, initial)
        loss = trajectory_loss(trajectory.candidates[1:], context, text_loss, thinking.mode)
        loss.backward()

    return call


# Hand-computed cases


def test_a_one_layer_linear_model_by_hand():
    layer = nn.Linear(4, 2, bias=False).double()
    x = torch.randn(3, 4, dtype=torch.float64)
    # (3, 4) x (4, 2): 2 · 3 · 4 · 2 = 48; its backward takes the weight gradient only (x needs
    # none), (2, 3) x (3, 4): 48 more.
    assert flops.product(3, 4, 2) == 48
    assert flops.measured_flops(lambda: layer(x)) == 48
    assert flops.measured_flops(lambda: layer(x).sum().backward()) == 96


def test_a_one_block_transformer_at_d_4_and_s_3_by_hand():
    config = TextTransformerConfig(vocabulary=5, dim=4, depth=1, head_width=2)
    # Per token: 2·4·12 (query, key, value) + 2·4·4 (output) + 3 · 2·4·16 (SwiGLU) = 512,
    # that is 2 · (4 + 3 · 4) · 4².
    assert flops.linear_per_token(config) == 512 == 2 * (4 + 3 * 4) * 4**2
    # Autoregressive: 3 tokens · 512 + attention 2 · 2·3·4·3 = 144 + output 2·3·4·5 = 120.
    assert flops.autoregressive_step_flops("forward", config, 1, 3) == 1536 + 144 + 120
    assert flops.autoregressive_step_flops("training", config, 1, 3) == 3 * 1800
    # EBT, split layout: 4 observed positions (the step token and 3 tokens), 3 predictions.
    # Observed: 4 · 512 + attention 2 · 2·4·4·4 = 256; predicted: 3 · 512 + 2 · 2·3·4·4 = 192;
    # soft embedding 2·3·5·4 = 120; head 2·3·4·1 = 24.
    forward = 2048 + 256 + 1536 + 192 + 120 + 24
    assert flops.ebt_step_flops("forward", config, 1, 3, S2) == forward == 4176
    # Input gradient: the predicted stream, the soft embedding and the head once.
    backward = 1536 + 192 + 120 + 24
    assert flops.ebt_step_flops("input_gradient", config, 1, 3, S2) == forward + backward
    # Second order: 4 times the predicted stream and the soft embedding, 3 times the head (once
    # without the energy-scaled step), and twice the last observed query, key and value map
    # (2·4·4·12 = 384).
    second = 4 * (1536 + 192 + 120) + 3 * 24 + 2 * 384
    assert second == 8232
    assert flops.ebt_step_flops("second_order", config, 1, 3, S2) == forward + backward + second
    plain = replace(S2, energy_scaled_step=False)
    assert flops.ebt_step_flops("second_order", config, 1, 3, plain) == 14280 - 2 * 24


def test_one_s2_step_at_k_2_by_kind():
    """One S2 training call with k = 2: an input-gradient-only step, then a second-order step."""
    config = TextTransformerConfig(vocabulary=5, dim=4, depth=1, head_width=2)
    input_gradient = flops.ebt_step_flops("input_gradient", config, 1, 3, S2)
    second_order = flops.ebt_step_flops("second_order", config, 1, 3, S2)
    assert (input_gradient, second_order) == (6048, 14280)
    cost = PassCount(forward=2, backward=2, second_order=1)
    assert passes(cost, flops.ebt_unit_flops(config, 3, S2)) == input_gradient + second_order
    assert input_gradient + second_order == 20328
    assert flops.training_call_flops(config, S2, 1, 3, 2) == 20328
    _, model, context, initial = ebt_case((5, 4, 1, 2, 1, 3), seed=0)
    assert flops.measured_flops(training_call(model, context, initial, fixed(S2, 2))) == 20328


def test_the_mark_accounting_of_a_trunk_with_two_branches_by_hand():
    first = flops.Branch(start=400, flops=100)
    second = flops.Branch(start=800, flops=150)
    assert flops.total_flops(1000, [first, second]) == 1250
    with pytest.raises(ValueError, match="after the trunk"):
        flops.total_flops(700, [first, second])


def test_the_paper_convention():
    """F + B + B = 10N per token on the doubled sequence: 20 N per observed token."""
    assert flops.paper_convention(non_embedding_parameters=1000, tokens=3) == 60_000


# The analytic count against FlopCounterMode, exactly


def assert_ebt_kinds(size, layout):
    config, model, context, initial = ebt_case(size, layout)
    rows, length = size[4], size[5]

    def forward():
        with torch.no_grad():
            model.energy(context, model.encode_candidate(initial.softmax(-1)))

    def inference():
        ThinkingLoop(S2).double().infer(model, context, initial, InferenceConfig(steps=1))

    def analytic(kind):
        return flops.ebt_step_flops(kind, config, rows, length, S2)

    assert flops.measured_flops(forward) == analytic("forward")
    assert flops.measured_flops(inference) == analytic("input_gradient")  # an inference step
    call = training_call(model, context, initial, fixed(S2, 1))
    assert flops.measured_flops(call) == analytic("second_order")
    # k = 3: two input-gradient-only steps, then the second-order step.
    call = training_call(model, context, initial, fixed(S2, 3))
    expected = 2 * analytic("input_gradient") + analytic("second_order")
    assert flops.measured_flops(call) == expected
    assert expected == flops.training_call_flops(config, S2, rows, length, 3)


def assert_autoregressive_kinds(size):
    vocabulary, dim, depth, width, rows, length = size
    config = TextTransformerConfig(vocabulary, dim, depth, head_width=width)
    torch.manual_seed(2)
    model = CausalTransformer(config).double()
    tokens = torch.randint(0, vocabulary, (rows, length))

    def forward():
        with torch.no_grad():
            model(tokens)

    def training():
        text_loss(model(tokens), tokens).backward()

    for kind, step in (("forward", forward), ("training", training)):
        analytic = flops.autoregressive_step_flops(kind, config, rows, length)
        assert flops.measured_flops(step) == analytic


@pytest.mark.parametrize("layout", ["split", "full"])
@pytest.mark.parametrize("size", SIZES)
def test_the_ebt_count_equals_the_measured_count_per_kind(size, layout):
    assert_ebt_kinds(size, layout)


@pytest.mark.parametrize("size", SIZES)
def test_the_autoregressive_count_equals_the_measured_count_per_kind(size):
    assert_autoregressive_kinds(size)


def test_the_counts_hold_at_a_held_out_size():
    """V 11, D 32, depth 4, head width 8, B 2, S 16: not used when the formulas were written."""
    assert_ebt_kinds(HELD_OUT, "split")
    assert_autoregressive_kinds(HELD_OUT)


@pytest.mark.parametrize("scaled", [True, False])
@pytest.mark.parametrize("mode", [TrainingMode.S2, TrainingMode.S1, TrainingMode.FULL])
@pytest.mark.parametrize(
    ("size", "layout"), [(SIZES[1], "split"), (SIZES[1], "full"), (HELD_OUT, "split")]
)
def test_every_mode_with_and_without_the_energy_scaled_step(size, layout, mode, scaled):
    """S2 (second order at the last step), S1 (detached, every step second order, loss over
    every step) and full unroll (every step second order, loss at the last step), each with and
    without α · exp(E / 9), against the measured count of a call of 1, 2 and 3 steps."""
    config, model, context, initial = ebt_case(size, layout)
    thinking = replace(S2, mode=mode, energy_scaled_step=scaled)
    rows, length = size[4], size[5]
    for steps in (1, 2, 3):
        call = training_call(model, context, initial, fixed(thinking, steps))
        analytic = flops.training_call_flops(config, thinking, rows, length, steps)
        assert flops.measured_flops(call) == analytic


def test_a_learnable_step_size_adds_no_product():
    config, model, context, initial = ebt_case(SIZES[0])
    thinking = replace(S2, step_size_learnable=True)
    call = training_call(model, context, initial, fixed(thinking, 2))
    assert flops.measured_flops(call) == flops.training_call_flops(config, thinking, 2, 3, 2)


def test_a_training_batch_with_replay_and_random_steps_is_charged_as_run():
    """The passes an EBT training batch records, each at its FLOPs per row (`ebt_unit_flops`),
    equal the measured FLOPs of the batch: the replayed rows are counted and the step count is
    charged as drawn."""
    vocabulary, length, fresh = 5, 3, 4
    config = TextTransformerConfig(vocabulary, 8, 1, head_width=4)
    torch.manual_seed(3)
    model = TextEnergy(config).double()
    replay = ReplayBuffer(ReplayConfig(capacity=8, fraction=0.5), torch.Generator().manual_seed(4))

    def initial(batch, generator):
        return torch.randn(len(batch), length, vocabulary, generator=generator).double()

    loop = ThinkingLoop(S2).double()
    objective = EBTObjective(model, loop, text_loss, ObjectiveConfig(), initial, replay)
    generator = torch.Generator().manual_seed(5)
    tokens = torch.randint(0, vocabulary, (fresh, length))
    batch = Batch(tokens, tokens.roll(-1, dims=1))
    objective.batch_loss(batch, generator)  # fills the buffer with the fresh rows
    recorded = []

    def step():
        result = objective.batch_loss(batch, generator)
        result.loss.backward()
        recorded.append(result.cost)

    measured = flops.measured_flops(step)
    (cost,) = recorded
    # 4 fresh rows and int(0.5 · 4) = 2 replayed rows, each charged with the drawn steps.
    assert cost.second_order == fresh + 2
    assert cost.forward % (fresh + 2) == 0 and 2 <= cost.forward // (fresh + 2) <= 4
    assert measured == passes(cost, flops.ebt_unit_flops(config, length, S2))


def test_an_unknown_kind_or_setting_raises():
    """A family outside v1.1 has no adapter (tests/test_families.py); here a kind outside a
    family's table, an unknown thinking mode and an objective without a count."""
    config = TextTransformerConfig(5, 8, 1, head_width=4)
    with pytest.raises(ValueError, match="no kind 'training'"):
        flops.ebt_step_flops("training", config, 1, 3, S2)
    with pytest.raises(ValueError, match="no kind 'second_order'"):
        flops.autoregressive_step_flops("second_order", config, 1, 3)
    with pytest.raises(ValueError, match="not a valid TrainingMode"):
        replace(S2, mode="other")
    contrastive = ObjectiveConfig(contrastive_weight=1.0)
    with pytest.raises(ValueError, match="contrastive_weight"):
        flops.ebt_step_counter(config, 3, S2, contrastive)
    regularized = ObjectiveConfig(energy_regularization_weight=0.1)
    with pytest.raises(ValueError, match="energy_regularization_weight"):
        flops.ebt_step_counter(config, 3, S2, regularized)


def test_every_thinking_mode_has_a_count():
    """`ThinkingConfig` takes only a TrainingMode, and every mode has a count."""
    assert set(flops.SECOND_ORDER_STEPS) == set(TrainingMode)
    assert replace(S2, mode="s1").mode is TrainingMode.S1


def passes(cost: PassCount, unit: tuple[int, int, int]) -> int:
    """The FLOPs of the passes `cost` at the FLOPs per row of each kind of pass `unit`."""
    forward, backward, second = unit
    return cost.forward * forward + cost.backward * backward + cost.second_order * second
