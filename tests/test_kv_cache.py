"""The key-value cache of the causal transformer (method.md section 25.6).

A one-row attention product is not bitwise identical to the same row of the square product
(docs/numerics.md, consequence 2), so the cached logits are compared with the uncached ones with
the float64 tolerance of that rule, 1e-14, on the CPU; on MPS and on CUDA with the float32
defaults.
"""

import pytest
import torch

from equipoise.config import TextTransformerConfig
from equipoise.inference.kv_cache import KeyValueCache
from equipoise.inference.sampling import AutoregressiveSampler
from equipoise.models.text_transformer import CausalTransformer


def cached_and_uncached(model: CausalTransformer, tokens: torch.Tensor, prompt: int):
    """The logits after every position from the prompt on, with and without the cache."""
    cache = KeyValueCache(model, tokens.shape[1])
    cached = [cache.prefill(tokens[:, :prompt])]
    cached += [cache.step(tokens[:, t]) for t in range(prompt, tokens.shape[1])]
    with torch.no_grad():
        uncached = model(tokens)[:, prompt - 1 :]
    return torch.stack(cached, dim=1), uncached


@pytest.mark.parametrize("size", [(9, 16, 2, 8), (11, 32, 4, 8)])
def test_the_cached_logits_equal_the_uncached_ones_in_float64_on_the_cpu(size):
    vocabulary, dim, depth, width = size
    torch.manual_seed(0)
    model = CausalTransformer(TextTransformerConfig(vocabulary, dim, depth, "split", width))
    model = model.double().eval()
    tokens = torch.randint(0, vocabulary, (3, 24))
    cached, uncached = cached_and_uncached(model, tokens, 5)
    torch.testing.assert_close(cached, uncached, rtol=0, atol=1e-14)


def test_the_cache_refuses_a_misuse():
    model = CausalTransformer(TextTransformerConfig(5, 8, 1, "split", 4)).eval()
    cache = KeyValueCache(model, 3)
    with pytest.raises(ValueError, match="prefill"):
        cache.step(torch.tensor([0]))
    with pytest.raises(ValueError, match="exceed"):
        cache.prefill(torch.zeros(1, 4, dtype=torch.long))
    cache.prefill(torch.zeros(1, 2, dtype=torch.long))
    cache.step(torch.tensor([1]))
    with pytest.raises(ValueError, match="full"):
        cache.step(torch.tensor([1]))
    with pytest.raises(ValueError, match="empty"):
        cache.prefill(torch.zeros(1, 1, dtype=torch.long))


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS backend not available")
def test_the_cached_logits_equal_the_uncached_ones_on_mps():
    torch.manual_seed(0)
    model = CausalTransformer(TextTransformerConfig(11, 32, 4, "split", 8)).eval().to("mps")
    tokens = torch.randint(0, 11, (3, 24), device="mps")
    cached, uncached = cached_and_uncached(model, tokens, 5)
    torch.testing.assert_close(cached.cpu(), uncached.cpu())


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backend not available")
def test_the_cached_logits_equal_the_uncached_ones_on_cuda():
    """On CUDA in strict float32 (no TF32, deterministic algorithms; method.md section 26.12),
    with the float32 defaults of `assert_close`, as on MPS."""
    torch.manual_seed(0)
    model = CausalTransformer(TextTransformerConfig(11, 32, 4, "split", 8)).eval().to("cuda")
    tokens = torch.randint(0, 11, (3, 24), device="cuda")
    cached, uncached = cached_and_uncached(model, tokens, 5)
    torch.testing.assert_close(cached.cpu(), uncached.cpu())


@pytest.mark.parametrize("knob", [1, 3])
def test_the_cached_and_uncached_samplers_draw_the_same_characters_and_scores(knob):
    """The same generator gives the same characters with and without the cache; the scores
    (negative log-likelihoods from the logits) agree within the float64 tolerance above, since
    the logits do."""
    torch.manual_seed(0)
    model = CausalTransformer(TextTransformerConfig(9, 16, 2, "split", 8)).double().eval()
    prompt = torch.tensor([1, 5, 2])
    samples = [
        AutoregressiveSampler(model, context=32, cache=cache).sample(
            prompt, 4, 12, 1.0, knob, torch.Generator().manual_seed(7)
        )
        for cache in (True, False)
    ]
    cached, uncached = samples
    assert torch.equal(cached.sequences, uncached.sequences)
    torch.testing.assert_close(cached.scores, uncached.scores, rtol=0, atol=1e-14)
    assert cached.generation_flops < uncached.generation_flops == cached.uncached_generation_flops
