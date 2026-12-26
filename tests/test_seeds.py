"""Every random source of every run of an experiment has its own seed (method.md 16.6)."""

from pathlib import Path

import pytest

from equipoise.experiments import inference_g3_g4, mnist_denoising, regression_g2, text_lm
from equipoise.results import read_json
from equipoise.runtime import run_seed
from equipoise.runtime.seeding import (
    EVALUATION_SEED_OFFSET,
    RUN_SEED_OFFSET,
    derive_seed,
    run_seeds,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"


@pytest.mark.parametrize("experiment", [regression_g2, mnist_denoising, text_lm])
def test_no_two_random_sources_share_a_seed(experiment):
    """Over the data seeds, the fixed evaluation seeds, the search seed and the reported seeds,
    every seed of every random source occurs once."""
    seeds = list(experiment.FIXED_SEEDS.values())
    for run in (experiment.SEARCH_SEED, *experiment.REPORT_SEEDS):
        sources = run_seeds(experiment.RUN_SOURCES, run)
        assert tuple(sources) == experiment.RUN_SOURCES
        seeds += sources.values()
    assert len(seeds) == len(set(seeds))


@pytest.mark.parametrize("experiment", [regression_g2, mnist_denoising, text_lm])
def test_initialization_has_its_own_source(experiment):
    """Parameter initialization (the global generator) is one of the sources."""
    assert "initialization" in experiment.RUN_SOURCES


def test_run_seed_rejects_seeds_outside_its_range():
    with pytest.raises(ValueError, match=r"^run seed 1000 outside \[0, 1000\)$"):
        run_seed(0, 1_000)


def test_run_seed_rejects_seeds_outside_its_range_below_zero_too():
    with pytest.raises(ValueError, match=r"^run seed -1 outside \[0, 1000\)$"):
        run_seed(0, -1)


@pytest.mark.parametrize(
    ("experiment", "directory"),
    [(regression_g2, "regression/g2"), (mnist_denoising, "mnist/denoising"), (text_lm, "text/lm")],
)
def test_run_seeds_equal_the_seeds_recorded_by_the_v1_0_final_runs(experiment, directory):
    """derive_seed with offset 1 000 000 reproduces config.run_seeds of every committed final
    result file."""
    files = sorted((RESULTS / directory / "full").glob("*-seed*.json"))
    assert files
    for path in files:
        result = read_json(path)
        recorded = result["config"]["run_seeds"]
        assert run_seeds(experiment.RUN_SOURCES, result["seed"]) == recorded, path
        for index, source in enumerate(experiment.RUN_SOURCES):
            assert derive_seed(RUN_SEED_OFFSET, index, result["seed"]) == recorded[source]


@pytest.mark.parametrize("task", ["regression", "mnist", "text"])
def test_evaluation_seeds_equal_the_seeds_recorded_by_the_v1_0_g3_g4_results(task):
    """derive_seed with offset 2 000 000 reproduces evaluation_seeds of every committed G3/G4
    result file."""
    files = sorted((RESULTS / task / "g3_g4" / "full").glob("*-seed*.json"))
    assert files
    for path in files:
        result = read_json(path)
        assert inference_g3_g4.evaluation_seeds(result["seed"]) == result["evaluation_seeds"]
        for index, source in enumerate(inference_g3_g4.EVALUATION_SOURCES):
            expected = derive_seed(EVALUATION_SEED_OFFSET, index, result["seed"])
            assert expected == result["evaluation_seeds"][source]


def test_derive_seed_is_offset_plus_1000_per_source_plus_seed():
    assert derive_seed(1_000_000, 4, 3) == 1_004_003
    assert derive_seed(2_000_000, 1, 2) == 2_001_002
    for seed in (-1, 1_000):
        with pytest.raises(ValueError, match=r"outside \[0, 1000\)"):
            derive_seed(2_000_000, 0, seed)
