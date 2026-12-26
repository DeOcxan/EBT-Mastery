"""The optimized exact EBT generation against the full recomputation (method.md section 25.6;
design.md section 4.9, item 16).

The observed stream is cached and thinking runs on the newest prediction only; the reference
recomputes the whole sequence. The 1e-14 rule of docs/numerics.md (consequence 2) applies to one
computation, so it is applied per thinking step: one step of the optimized path from the
reference's candidate equals the reference's next step within 1e-14 in float64 on the CPU. Over a
trajectory each step starts from the previous step's rounded result, so the rounding compounds:
at 4 steps the newest position's logits and energies agree within 1e-12, and the drawn characters
and the own scores are identical. Both paths draw the same numbers: one (count, 1, V) draw of
initial logits per character, the reference filling the earlier positions with zeros.
"""

import pytest
import torch

from equipoise.config import InferenceConfig, TextTransformerConfig
from equipoise.energy.thinking import ThinkingLoop
from equipoise.inference.kv_cache import NewestPredictionEnergy, ObservedStreamCache
from equipoise.inference.sampling import EBTSampler
from equipoise.models.text_transformer import TextEnergy
from equipoise.runtime import make_generator
from equipoise.tasks.families import initial_fn
from test_flops import S2


def float64_case(layout: str, seed: int = 0):
    torch.manual_seed(seed)
    config = TextTransformerConfig(11, 16, 2, layout, head_width=8)
    return config, TextEnergy(config).double().eval(), ThinkingLoop(S2).double()


STEP = {"rtol": 0.0, "atol": 1e-14}
"""One thinking step (docs/numerics.md, consequence 2)."""
TRAJECTORY = {"rtol": 0.0, "atol": 1e-12}
"""A trajectory of 4 steps (method.md section 25.6; measured maximum 1.6e-14 on macOS arm64)."""


def trajectories(layout: str, steps: int):
    """For contexts of 1 to 7 characters extended one at a time: the full and the optimized
    trajectory of the newest position, and the optimized energy model."""
    config, model, loop = float64_case(layout)
    tokens = torch.randint(0, config.vocabulary, (3, 7))
    inference = InferenceConfig(steps=steps)
    cache = ObservedStreamCache(model, 1 + tokens.shape[1])
    newest_energy = NewestPredictionEnergy(model, cache)
    generator = torch.Generator().manual_seed(1)
    for length in range(1, tokens.shape[1] + 1):
        cache.extend(tokens[:, :1] if length == 1 else tokens[:, length - 1 : length])
        newest = torch.randn(3, 1, config.vocabulary, generator=generator, dtype=torch.float64)
        start = torch.cat((torch.zeros(3, length - 1, config.vocabulary).double(), newest), 1)
        full = loop.infer(model, tokens[:, :length], start, inference, final_energy=True)
        fast = loop.infer(newest_energy, None, newest, inference, final_energy=True)
        yield full, fast, loop, newest_energy


@pytest.mark.parametrize("layout", ["split", "full"])
def test_each_optimized_step_equals_the_reference_step_within_1e_14(layout):
    """For each step t of the 4-step reference trajectory: one optimized step from the reference's
    candidate at step t gives the reference's candidate at step t + 1 and its step energy."""
    one_step = InferenceConfig(steps=1)
    for full, _, loop, newest_energy in trajectories(layout, 4):
        for t in range(4):
            start = full.candidates[t][:, -1:]
            step = loop.infer(newest_energy, None, start, one_step)
            torch.testing.assert_close(
                step.candidates[1][:, 0], full.candidates[t + 1][:, -1], **STEP
            )
            torch.testing.assert_close(step.energies[0][:, 0], full.energies[t][:, -1], **STEP)


@pytest.mark.parametrize("layout", ["split", "full"])
def test_a_4_step_trajectory_agrees_within_1e_12(layout):
    """The newest position's candidates, step energies and final energy over 4 steps."""
    for full, fast, _, _ in trajectories(layout, 4):
        for a, b in zip(full.candidates, fast.candidates, strict=True):
            torch.testing.assert_close(a[:, -1], b[:, 0], **TRAJECTORY)
        for a, b in zip(full.energies, fast.energies, strict=True):
            torch.testing.assert_close(a[:, -1], b[:, 0], **TRAJECTORY)
        torch.testing.assert_close(full.final_energy[:, -1], fast.final_energy[:, 0], **TRAJECTORY)


@pytest.mark.parametrize("layout", ["split", "full"])
def test_both_samplers_draw_the_same_characters_and_scores(layout):
    config, model, loop = float64_case(layout, seed=3)
    samplers = [
        EBTSampler(
            model,
            loop,
            initial_fn(config.vocabulary),
            InferenceConfig(steps=4),
            context=12,
            incremental=incremental,
        )
        for incremental in (True, False)
    ]
    prompt = torch.tensor([1, 5, 2])

    def draw(sampler):
        generator = make_generator(4)
        initial = sampler.initial
        sampler.initial = lambda rows, length, g: initial(rows, length, g).double()
        try:
            return sampler.sample(prompt, 4, 8, 1.0, 4, generator)
        finally:
            sampler.initial = initial

    fast, reference = draw(samplers[0]), draw(samplers[1])
    assert torch.equal(fast.sequences, reference.sequences)
    assert torch.equal(fast.scores, reference.scores)
    assert fast.generation_flops < reference.generation_flops == fast.uncached_generation_flops


def test_the_observed_cache_refuses_a_misuse():
    config, model, _ = float64_case("split")
    cache = ObservedStreamCache(model, 3)
    energy = NewestPredictionEnergy(model, cache)
    with pytest.raises(ValueError, match="no character"):
        energy.energy(None, torch.zeros(1, 1, config.dim, dtype=torch.float64))
    cache.extend(torch.tensor([[1, 2]]))
    with pytest.raises(ValueError, match="exceed"):
        cache.extend(torch.tensor([[3]]))
    with pytest.raises(ValueError, match="one position"):
        energy.energy(None, torch.zeros(1, 2, config.dim, dtype=torch.float64))


def test_generation_with_langevin_noise_is_refused():
    config, model, loop = float64_case("split")
    sampler = EBTSampler(
        model,
        loop,
        initial_fn(config.vocabulary),
        InferenceConfig(steps=4, langevin_std=3.0),
        context=8,
    )
    with pytest.raises(ValueError, match="Langevin"):
        sampler.sample(torch.tensor([1]), 1, 2, 1.0, 1, make_generator(0))
