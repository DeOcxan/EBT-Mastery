"""The family adapters of the v1.1 text families (method.md section 25.1)."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from equipoise.compute import flops
from equipoise.config import Family, InferenceConfig, ReplayConfig, Tier
from equipoise.energy.thinking import ThinkingLoop
from equipoise.experiments import text_lm
from equipoise.inference.sampling import AutoregressiveSampler, EBTSampler, ebt_score
from equipoise.metrics.likelihood import (
    LikelihoodKind,
    bits_from_log_probabilities,
    bits_per_character,
)
from equipoise.models.text_transformer import CausalTransformer, TextEnergy
from equipoise.runtime import make_generator, seed_everything
from equipoise.tasks.families import ADAPTERS, FamilyConfig, initial_logits
from equipoise.tasks.sampling_adapters import SAMPLING
from equipoise.tasks.text import make_data
from equipoise.training.objectives import EBTObjective, FeedForwardObjective
from support import CPU

SETTINGS = text_lm.TIERS[Tier.FAST]
CORPUS = "".join(f"Line {i % 7}: to be, or not to be; that is the question.\n" for i in range(200))
OOD = (
    "*** START OF THE PROJECT GUTENBERG EBOOK PRIDE AND PREJUDICE ***\n"
    "Chapter I.]\n" + "It is a truth universally acknowledged. " * 200 + "\n"
    "*** END OF THE PROJECT GUTENBERG EBOOK PRIDE AND PREJUDICE ***\n"
)
DATA = make_data(CORPUS, OOD, SETTINGS.sequence_length)
SEEDS = {"replay": 3}


def fast_tier(model: str):
    """The model, thinking loop and objective of the first fast-tier candidate of `model`, built
    by `text_lm.build_objective` (through the adapter), from a fixed global seed."""
    candidate = text_lm.search_space(model, Tier.FAST, Path("/nonexistent"))[0]
    config = text_lm.model_config(SETTINGS, len(DATA.vocabulary))
    seed_everything(0)
    return candidate, config, text_lm.build_objective(candidate, config, SEEDS, CPU)


def family_config(model: str) -> tuple[Family, FamilyConfig]:
    candidate, config, _ = fast_tier(model)
    if model == "transformer":
        return Family.AUTOREGRESSIVE, FamilyConfig(config)
    thinking = text_lm.thinking_config(candidate)
    return Family.EBT, FamilyConfig(
        config, thinking, replay=text_lm.REPLAY, inference=text_lm.INFERENCE
    )


def test_the_adapters_are_looked_up_by_family_and_an_unknown_family_raises():
    assert {family: adapter.family for family, adapter in ADAPTERS.items()} == {
        Family.AUTOREGRESSIVE: Family.AUTOREGRESSIVE,
        Family.EBT: Family.EBT,
    }
    with pytest.raises(KeyError):
        ADAPTERS["diffusion"]


def test_construction_of_both_families():
    _, _, (model, loop, objective) = fast_tier("transformer")
    assert isinstance(model, CausalTransformer) and loop is None
    assert isinstance(objective, FeedForwardObjective)
    _, _, (model, loop, objective) = fast_tier("ebt")
    assert isinstance(model, TextEnergy) and isinstance(loop, ThinkingLoop)
    assert isinstance(objective, EBTObjective) and objective.replay.config == ReplayConfig()
    family, config = family_config("ebt")
    with pytest.raises(ValueError, match="needs its thinking"):
        ADAPTERS[family].build(FamilyConfig(config.model), 0, CPU)
    with pytest.raises(ValueError, match="no thinking"):
        ADAPTERS[Family.AUTOREGRESSIVE].build(config, 0, CPU)


def test_the_adapters_build_what_the_v1_0_construction_built():
    """The same parameters from the same global seed as the v1.0 constructors."""
    for model in text_lm.MODELS:
        family, config = family_config(model)
        seed_everything(0)
        built = ADAPTERS[family].build(config, SEEDS["replay"], CPU)
        seed_everything(0)
        v1_0 = (TextEnergy if model == "ebt" else CausalTransformer)(config.model)
        for (name, mine), (_, theirs) in zip(
            built.model.state_dict().items(), v1_0.state_dict().items(), strict=True
        ):
            assert torch.equal(mine, theirs), name


def test_the_step_counter_is_the_flop_modules():
    for model in text_lm.MODELS:
        family, config = family_config(model)
        adapter = ADAPTERS[family]
        if family is Family.EBT:
            expected = flops.training_call_flops(config.model, config.thinking, 4, 16, 3)
            assert adapter.step_counter(config, 16)(4, 3) == expected
            assert adapter.step_flops("input_gradient", config, 2, 16) == flops.ebt_step_flops(
                "input_gradient", config.model, 2, 16, config.thinking
            )
        else:
            expected = 4 * sum(flops.autoregressive_unit_flops(config.model, 16)[:2])
            assert adapter.step_counter(config, 16)(4, None) == expected


@pytest.mark.parametrize("model", text_lm.MODELS)
def test_the_entropy_curve_and_search_generate_only_with_the_same_sequences(model, monkeypatch):
    """The curve and the bisection read only the sequences: they generate without the own score,
    and every point's sequences are bit-identical to `sample`'s with the same seed (the own score
    draws after the generation, from the point's own generator)."""
    from equipoise.inference import temperature

    family, config = family_config(model)
    built = ADAPTERS[family].build(config, 0, CPU)
    sampler = SAMPLING[family].sampler(built, 32)
    prompt = DATA.validation.context[0, :4]
    request = temperature.Request(prompt, count=3, length=6, knob=2, seed=7)
    grid = [0.5, 1.0, 2.0]
    calls = []
    original = type(sampler).own_score
    monkeypatch.setattr(type(sampler), "own_score",
                        lambda self, *a: calls.append(1) or original(self, *a))  # fmt: skip
    points = temperature.entropy_curve(sampler, grid, request, 27)
    target = (points[0].entropy + points[-1].entropy) / 2
    temperature.temperature_on_curve(
        sampler, target, request, 27, points, tolerance=1e-9, max_iterations=3
    )
    assert calls == []
    monkeypatch.undo()
    for point in points:
        sampled = sampler.sample(prompt, 3, 6, point.temperature, 2, make_generator(7))
        assert torch.equal(point.samples.sequences, sampled.sequences)


def test_the_own_score_of_the_autoregressive_model_is_its_negative_log_likelihood():
    """The sampler's own score is the negative log-likelihood of each drawn character from the
    logits it was drawn from (item 16): a forward pass over the sequence gives the same, and the
    score costs no pass of its own."""
    family, config = family_config("transformer")
    built = ADAPTERS[family].build(config, 0, CPU)
    sampler = SAMPLING[family].sampler(built, 32)
    assert isinstance(sampler, AutoregressiveSampler) and sampler.cache
    prompt = DATA.validation.context[0, :4]
    generated = sampler.generate(prompt, 2, 5, 1.0, 1, make_generator(0))
    score = sampler.own_score(prompt, generated, make_generator(0))
    tokens = torch.cat((prompt.repeat(2, 1), generated.sequences.to(prompt.dtype)), dim=1)
    with torch.no_grad():
        logits = built.model(tokens[:, :-1]).double()[:, 3:]
    expected = torch.nn.functional.cross_entropy(
        logits.transpose(1, 2), tokens[:, 4:].long(), reduction="none"
    )
    torch.testing.assert_close(score.values, expected, rtol=0, atol=1e-5)
    assert score.flops == 0


def test_the_own_score_of_the_ebt_is_its_final_energy_at_the_evaluated_step_count():
    family, config = family_config("ebt")
    built = ADAPTERS[family].build(config, 0, CPU)
    sampler = SAMPLING[family].sampler(built, 32)
    assert isinstance(sampler, EBTSampler) and sampler.evaluated.steps == 4 and sampler.incremental
    tokens = DATA.validation.context[:2, :10]
    score = ebt_score(
        built.model, built.loop, sampler.initial, config.inference, tokens, make_generator(5)
    )
    initial = initial_logits(2, 9, config.model.vocabulary, make_generator(5))
    trajectory = built.loop.infer(
        built.model, tokens[:, :-1], initial, InferenceConfig(steps=4), final_energy=True
    )
    assert config.inference.steps == 4
    assert torch.equal(score.values, trajectory.final_energy.double())
    assert score.flops == flops.ebt_inference_flops(config.model, config.thinking, 2, 9, 4, True)


def test_the_ebt_sampler_scores_the_generated_characters_with_the_own_score():
    family, config = family_config("ebt")
    built = ADAPTERS[family].build(config, 0, CPU)
    sampler = SAMPLING[family].sampler(built, 32)
    prompt = DATA.validation.context[0, :4]
    samples = sampler.sample(prompt, 2, 5, 1.0, 2, make_generator(8))
    assert samples.sequences.shape == samples.scores.shape == (2, 5)
    # Replay the draws with the full recomputation: 5 characters, each from the newest
    # position's initial logits (earlier positions zero), then the score's initial logits.
    generator = make_generator(8)
    tokens = prompt.repeat(2, 1)
    vocabulary = config.model.vocabulary
    for _ in range(5):
        newest = initial_logits(2, 1, vocabulary, generator)
        start = torch.cat((torch.zeros(2, tokens.shape[1] - 1, vocabulary), newest), dim=1)
        final = built.loop.infer(built.model, tokens, start, InferenceConfig(steps=2))
        drawn = torch.multinomial(
            final.candidates[-1][:, -1].double().softmax(dim=-1), 1, generator=generator
        )
        tokens = torch.cat((tokens, drawn.to(tokens.dtype)), dim=1)
    assert torch.equal(tokens[:, 4:].long(), samples.sequences.long())
    score = ebt_score(built.model, built.loop, sampler.initial, config.inference, tokens, generator)
    assert torch.equal(score.values[:, 3:], samples.scores)


def test_other_step_counts_are_evaluated_and_only_the_primary_bpc_is_at_4_steps():
    """Items 10 and 25: the BPC at other step counts is available; the primary C1 value is at 4
    steps only, and an EBT configured for another count is refused when it is built, so that
    neither its likelihood nor its own score can be computed at that count."""
    family, config = family_config("ebt")
    seed = text_lm.FIXED_SEEDS["validation_initial"]
    built = ADAPTERS[family].build(config, SEEDS["replay"], CPU)
    two = ADAPTERS[family].bpc(built, DATA.validation, seed, SETTINGS.eval_batch, CPU, steps=2)
    four = ADAPTERS[family].primary_bpc(built, DATA.validation, seed, SETTINGS.eval_batch, CPU)
    assert two.label == f"exact at 2 steps, seed {seed}" and two.value != four.value
    with pytest.raises(ValueError, match=r"evaluated at 4 inference steps.* has 2"):
        ADAPTERS[family].build(replace(config, inference=InferenceConfig(steps=2)), 0, CPU)
    v1_1 = FamilyConfig.ebt_v1_1(config.model, config.thinking, effective_batch=32)
    assert v1_1.replay == ReplayConfig(capacity=96, fraction=0.5)
    assert v1_1.inference == InferenceConfig(steps=4)


def test_the_evaluated_step_count_is_the_largest_trained_one_from_one_source():
    """Item 10: the EBT is evaluated at its largest trained step count, `steps_max` of its
    thinking configuration, the one source of the value: with steps_max = 3 the evaluated
    inference, C1's BPC, the evaluation FLOPs and the top count of item 25 are at 3 steps."""
    from equipoise.experiments.evaluation_v11 import t25_steps
    from equipoise.experiments.protocol_config import FAST

    family, config = family_config("ebt")
    three = replace(config.thinking, steps_min=2, steps_max=3)
    v1_1 = FamilyConfig.ebt_v1_1(config.model, three, effective_batch=32)
    assert v1_1.inference == InferenceConfig(steps=3)
    built = ADAPTERS[family].build(v1_1, SEEDS["replay"], CPU)
    seed = text_lm.FIXED_SEEDS["validation_initial"]
    primary = ADAPTERS[family].primary_bpc(built, DATA.validation, seed, SETTINGS.eval_batch, CPU)
    assert primary.label == f"exact at 3 steps, seed {seed}"
    adapter = ADAPTERS[family]
    assert adapter.evaluation_flops(v1_1, 2, 8) == adapter.evaluation_flops(v1_1, 2, 8, 3)
    assert t25_steps(replace(FAST, thinking=replace(FAST.thinking, steps_max=3))) == (1, 2, 3)
    assert t25_steps(FAST) == (1, 2, FAST.thinking.steps_max)


@pytest.mark.parametrize("model", text_lm.MODELS)
def test_predict_and_bpc_give_the_v1_0_bpc_exact_with_its_label(model):
    """Against the frozen v1.0 `text_lm.predict` on a fast-tier batch: the float64
    log-probabilities give its BPC exactly, and the chunked BPC record agrees within rounding.
    Both families' BPC is exact (decided 26 November 2026); the EBT's for its evaluated step
    count and the seed of its initial candidates."""
    family, config = family_config(model)
    seed_everything(0)
    built = ADAPTERS[family].build(config, SEEDS["replay"], CPU)
    seed = text_lm.FIXED_SEEDS["validation_initial"]
    target = DATA.validation.target
    v1_0 = text_lm.predict(built.model, built.loop, DATA.validation, seed, SETTINGS, CPU)
    expected = bits_per_character(v1_0.final, target)
    log_probabilities = ADAPTERS[family].predict(
        built, DATA.validation, seed, SETTINGS.eval_batch, CPU
    )
    assert log_probabilities.dtype == torch.float64
    assert bits_from_log_probabilities(log_probabilities, target) == expected
    bpc = ADAPTERS[family].bpc(built, DATA.validation, seed, SETTINGS.eval_batch, CPU)
    assert bpc.kind is LikelihoodKind.EXACT
    label = "exact" if family is Family.AUTOREGRESSIVE else f"exact at 4 steps, seed {seed}"
    assert bpc.label == label
    assert bpc.value == pytest.approx(expected, abs=1e-12)
    assert (bpc.blocks, bpc.characters) == (target.shape[0], target.numel())


def test_no_langevin_noise_is_drawn_where_no_seeded_generator_is_given():
    """The EBT's likelihood (`chunk_log_probabilities`), its own score (`ebt_score`) and its
    sampler refuse an inference with Langevin noise: the thinking loop would draw it from the
    global generator, unseeded per chunk, until the σ = 3 evaluation passes a seeded generator of
    its own (design.md section 4.9, item 27)."""
    family, config = family_config("ebt")
    noisy = replace(config, inference=replace(config.inference, langevin_std=3.0))
    built = ADAPTERS[family].build(config, 0, CPU)
    built = replace(built, config=noisy)
    adapter = ADAPTERS[family]
    windows = DATA.validation.rows(slice(0, 2))
    initial = adapter.initial(built, windows, 0)
    with pytest.raises(ValueError, match="Langevin noise"):
        list(adapter.chunk_log_probabilities(built, windows, initial, 2, 4))
    sampler = SAMPLING[family].sampler(built, 32)
    tokens = DATA.validation.context[:2, :10]
    with pytest.raises(ValueError, match="Langevin noise"):
        ebt_score(built.model, built.loop, sampler.initial, noisy.inference, tokens,
                  make_generator(5))  # fmt: skip
    noisy_sampler = replace(sampler, evaluated=noisy.inference)
    with pytest.raises(ValueError, match="Langevin noise"):
        noisy_sampler.sample(DATA.validation.context[0, :4], 2, 5, 1.0, 1, make_generator(8))
