"""Generation FLOPs of both families against FlopCounterMode (method.md section 25.7).

As in tests/test_flops.py, the analytic count of compute/flops.py must equal the measured count
exactly: the executed matrix products, masked attention entries included.
"""

import pytest
import torch

from equipoise.compute import flops
from equipoise.config import InferenceConfig, TextTransformerConfig
from equipoise.energy.thinking import ThinkingLoop
from equipoise.inference.sampling import AutoregressiveSampler, EBTSampler
from equipoise.models.text_transformer import CausalTransformer, TextEnergy
from equipoise.runtime import make_generator
from equipoise.tasks.families import initial_fn
from test_flops import S2

SIZES = [(7, 12, 2, 4), (6, 16, 3, 8)]
"""(vocabulary, dim, depth, head width): two small sizes."""
PROMPT, LENGTH, COUNT = 3, 4, 2


def config(size, layout="split") -> TextTransformerConfig:
    vocabulary, dim, depth, width = size
    return TextTransformerConfig(vocabulary, dim, depth, layout, head_width=width)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("cache", [True, False])
@pytest.mark.parametrize("knob", [1, 3])
def test_autoregressive_generation_flops_equal_the_measured_count(size, cache, knob):
    torch.manual_seed(0)
    settings = config(size)
    model = CausalTransformer(settings).eval()
    sampler = AutoregressiveSampler(model, PROMPT + LENGTH, cache)
    prompt = torch.arange(PROMPT) % settings.vocabulary
    result = {}

    def call():
        result["samples"] = sampler.sample(prompt, COUNT, LENGTH, 1.0, knob, make_generator(0))

    measured = flops.measured_flops(call)
    expected = flops.autoregressive_generation_flops(settings, COUNT * knob, PROMPT, LENGTH, cache)
    samples = result["samples"]
    assert samples.generation_flops == samples.flops == expected == measured
    assert samples.score_flops == 0
    uncached = flops.autoregressive_generation_flops(settings, COUNT * knob, PROMPT, LENGTH, False)
    assert samples.uncached_generation_flops == uncached


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("layout", ["split", "full"])
@pytest.mark.parametrize("steps", [1, 3])
@pytest.mark.parametrize("incremental", [True, False])
def test_ebt_generation_and_score_flops_equal_the_measured_count(size, layout, steps, incremental):
    torch.manual_seed(0)
    settings = config(size, layout)
    model = TextEnergy(settings)
    sampler = EBTSampler(
        model,
        ThinkingLoop(S2),
        initial_fn(settings.vocabulary),
        InferenceConfig(steps=4),
        PROMPT + LENGTH,
        incremental,
    )
    prompt = torch.arange(PROMPT) % settings.vocabulary
    result = {}

    def generate():
        result["samples"] = sampler.sample(prompt, COUNT, LENGTH, 1.0, steps, make_generator(0))

    measured = flops.measured_flops(generate)
    samples = result["samples"]
    uncached = flops.ebt_uncached_generation_flops(settings, S2, COUNT, PROMPT, LENGTH, steps)
    cached = flops.ebt_cached_generation_flops(settings, COUNT, PROMPT, LENGTH, steps)
    score = flops.ebt_score_flops(settings, S2, COUNT, PROMPT + LENGTH, 4)
    assert samples.generation_flops == (cached if incremental else uncached)
    assert samples.score_flops == score
    assert samples.flops == measured
    assert samples.uncached_generation_flops == uncached
    if incremental:
        assert cached < uncached


def test_the_optimized_ebt_count_by_hand():
    """D = 4, one block, V = 3, prompt 1, two characters, one step each; per token the linear
    maps cost 512 (as below). Character 0: the observed stream of the step-index token and one
    character (2 positions) in the only block, which is the last: its query, key and value map
    only, 2 · (2 · 4 · 12) = 192; one step on the newest prediction over 2 keys: forward
    512 + 2 · (2 · 1 · 4 · 2) + 2 · 3 · 4 + 2 · 4 = 576, times 2 with the gradient: 1152.
    Character 1: one new observed position, 2 · 4 · 12 = 96; one step over 3 keys:
    2 · (512 + 2 · (2 · 1 · 4 · 3) + 24 + 8) = 1184. Total 192 + 1152 + 96 + 1184 = 2624."""
    settings = TextTransformerConfig(3, 4, 1, "split", head_width=4)
    assert flops.ebt_cached_generation_flops(settings, 1, 1, 2, 1) == 2624


def test_the_cache_saves_flops_and_the_counts_by_hand():
    """D = 4, one block, V = 3, prompt 2, two characters. Per token the linear maps cost
    2·D·(3D + D + 3·4D) = 512, the output map 2·D·V = 24.
    An attention of q queries over k keys costs 2·(2·q·D·k).
    Without the cache: forward(2) + forward(3) = (2·512 + 2·(2·2·4·2) + 2·24) + (3·512 +
    2·(2·3·4·3) + 3·24) = 1136 + 1752 = 2888.
    With the cache: prefill 2·512 + 2·(2·2·4·2) + 24 = 1112, one step over 3 keys
    512 + 2·(2·1·4·3) + 24 = 584: 1696."""
    settings = TextTransformerConfig(3, 4, 1, "split", head_width=4)
    assert flops.autoregressive_generation_flops(settings, 1, 2, 2, cache=False) == 2888
    assert flops.autoregressive_generation_flops(settings, 1, 2, 2, cache=True) == 1696


def test_a_sequence_beyond_the_context_raises():
    settings = config(SIZES[0])
    sampler = AutoregressiveSampler(CausalTransformer(settings), context=5)
    with pytest.raises(ValueError, match="context"):
        sampler.sample(torch.tensor([0, 1, 2]), 1, 4, 1.0, 1, make_generator(0))


def test_the_ebt_own_score_counts_its_flops_by_the_one_definition(monkeypatch):
    """`sampling.ebt_score` reports the FLOPs of `flops.ebt_score_flops`, the one definition of
    the own score's count, for the whole scored sequence (prompt and generated characters)."""
    from equipoise.inference import sampling

    seen = []

    def counted(config, thinking, rows, tokens, steps):
        seen.append((rows, tokens, steps))
        return 12345

    monkeypatch.setattr(sampling, "ebt_score_flops", counted)
    settings = config(SIZES[0])
    model, loop = TextEnergy(settings), ThinkingLoop(S2)
    initial, inference = initial_fn(settings.vocabulary), InferenceConfig(steps=4)
    tokens = torch.randint(0, settings.vocabulary, (2, 7))
    score = sampling.ebt_score(model, loop, initial, inference, tokens, make_generator(0))
    assert score.flops == 12345 and seen == [(2, 7, inference.steps)]
