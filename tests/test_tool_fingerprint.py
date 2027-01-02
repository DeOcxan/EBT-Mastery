"""The code fingerprint of a tools module (tools/tool_fingerprint.py) follows the tools modules
it imports and the package's modules by the rule of the package's fingerprint; every
experiment's fingerprint is the recorded one."""

import json
from pathlib import Path

import pytest

from equipoise.fingerprint import PACKAGE, code_fingerprint
from tools import tool_fingerprint

ROOT = PACKAGE.parents[1]
EXPERIMENTS = sorted(
    path.stem for path in (PACKAGE / "experiments").glob("*.py") if path.stem != "__init__"
)


def test_a_tool_fingerprint_follows_its_tools_imports_and_the_package():
    files = tool_fingerprint.tool_files("tools.v11_budget.measure")
    names = {tool_fingerprint.hashed_name(path) for path in files}
    # The entry, the tools modules it imports, and the package __init__ on the way.
    assert {"tools/__init__.py", "tools/v11_budget/__init__.py", "tools/v11_budget/measure.py",
            "tools/v11_budget/step.py", "tools/v11_budget/common.py", "tools/measurement.py",
            "tools/tool_fingerprint.py"} <= names  # fmt: skip
    # The package's modules as the package's fingerprint follows them, without version.py.
    assert {"tasks/families.py", "energy/thinking.py", "training/accumulate.py"} <= names
    assert "version.py" not in names and "tools/text_budget.py" not in names
    assert [tool_fingerprint.hashed_name(p) for p in files] == sorted(names)


def test_a_tool_fingerprint_changes_with_a_tools_module_it_imports(monkeypatch):
    before = tool_fingerprint.tool_fingerprint("tools.v11_budget.measure")
    target = ROOT / "tools" / "measurement.py"
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: original(self) + (
        b"\n# an edit\n" if self == target else b""))  # fmt: skip
    assert tool_fingerprint.tool_fingerprint("tools.v11_budget.measure") != before
    with pytest.raises(ValueError, match="is not a module of tools/"):
        tool_fingerprint.tool_files("equipoise.experiments.text8_lm")


FINGERPRINTS = Path(__file__).parent / "data" / "experiment_fingerprints.json"
"""The code fingerprint of every experiment, recorded on 28 November 2026 when the tools
fingerprint was added. A change of an experiment's code changes its fingerprint: such a change
updates this file in the same change, with its reason. Updated 28 November 2026 for `text8_lm`
and the two modules of its `w5` stage, `training_stages` and `ablations`: W5 trains an
unablated reference per family and seed (method.md section 23.7). The fingerprints of the v1.0
experiments `text_lm`, `inference_text` and `inference_g5` differ from those v1.0 recorded:
they changed when `InitialFn` moved to `inference/likelihood.py` (27 November 2026), a
refactor with no effect on any result; this is accepted (owner, 2026-11-29), and the reference
test, which reruns the fast tier against the v1.0 values, guards the v1.0 numbers themselves.
Updated 29 November 2026 for the three modules the rules of design.md section 4.9 (items 1, 8,
9, 17, 19, 25 and 29 to 31) changed, `records_v11` (the `C7Initial` record of ℓ0),
`training_stages` (C7 evaluates each seed's initialized model once) and `report_config` (a
section per Holm family), and for the ten v1.1 modules whose fingerprint covers `records_v11`:
`evaluation_v11`, `generation_v11`, `pilot`, `selection_v11`, `text8_common`, `text8_eval`,
`text8_lm`, `text8_pilot`, `text8_setup` and `tuning`. No v1.0 experiment's fingerprint changed.
Updated again the same day for `report_config` alone: W2 takes the parameter `perplexity_floor`
(design.md section 4.9, item 29, owner, 2026-11-29). Updated a third time that day (owner,
2026-11-29): `records_v11` (`MarkResult.validation_curve`), `training_stages` (the curve, and
`validation_value` now imported from `training.convergence`), `pilot` (`validation_value` moved
out), `text8_pilot` (the check of the minimum-effect sources), `report_config` (`not_converged`,
W4's detectable effect, `check_minimum_effect_sources`), and the v1.1 modules that cover them;
and, through `statistics/floors.py`, whose C7 rule text now names the learning-rate
sensitivity, the five v1.0 experiments that import `equipoise.statistics`: `inference_g3_g4`,
`inference_g5`, `inference_mnist`, `inference_regression` and `inference_text`. That change is
a string of `PRACTICAL_FLOORS` only, no arithmetic; the reference test guards the v1.0
numbers. Updated for item 8 (owner, 2026-11-29): `sample_quality` (`reference_windows`, the
held-out windows) and `metrics/ngram.py` (`choose_order` split into `score_order` and
`best_order`, its choice unchanged), and the v1.1 modules that cover them: `generation_v11`,
`pilot`, `selection_v11`, `text8_eval` and `text8_pilot`. No v1.0 experiment changed.
Updated for the revised rule (b) of the divergence floor (owner, 2026-11-29):
`statistics/floors.py` (`divergence_floor` takes `held_out_sd`; its rule text) changes, through
`equipoise.statistics`, the five v1.0 experiments that import it (`inference_g3_g4`,
`inference_g5`, `inference_mnist`, `inference_regression`, `inference_text`; no arithmetic of
theirs changed, the reference test guards their numbers) and the v1.1 modules `pilot`,
`report_config`, `text8_lm`, `text8_pilot` and `training_stages`. Updated again for the
revised rule (a) (owner, 2026-11-29): `divergence_floor` refuses a negative gap and its rule text
names the gap from held-out text; the same modules but `report_config`, for the same reason.
Updated for the runtime of the training runs (owner, 2026-11-30): `records_v11` (a `runtime`
field on each record of a training run), `text8_setup` (`runtime`, `run_wall_seconds`,
`machine_name`), `training_stages` and `tuning` (the field written), and the v1.1 modules that
cover them: `evaluation_v11`, `generation_v11`, `pilot`, `selection_v11`, `text8_common`,
`text8_eval`, `text8_lm` and `text8_pilot`. No v1.1 record existed; no v1.0 experiment
changed. Updated for item 13 (owner, 2026-12-01): `inference/sampling.py` gains
`sequence_cost`, the mean over the scored positions, the one rule by which the autoregressive
knob and C3 choose (the knob summed before; among candidates of one length both choose alike),
and `evaluation_config` loses `score_reduction`; this changes `evaluation_config`,
`selection_v11` and the v1.1 modules that cover them (`evaluation_v11`, `generation_v11`,
`pilot`, `sample_quality`, `text8_eval`, `text8_pilot`), and, through `inference/sampling.py`,
of which they use only `categorical_draw`, unchanged, the v1.0 experiments `text_lm`,
`inference_text` and `inference_g5`; the reference test guards their numbers. No v1.1 record
existed. Updated again the same day for a docstring of `metrics/selection.py` (item 8 fixed on
29 November 2026, no code): it changes, through `equipoise.metrics.selection`, the v1.0
experiments `inference_g3_g4`, `inference_g5`, `inference_mnist`, `inference_regression` and
`inference_text`, and the v1.1 modules `selection_v11` and `text8_eval`. Updated for the
corrections of 1 December 2026: the run directory of a diverged run is checked as a finished
one is (`training/engine.py`); the evaluation and pilot records moved to `records_evaluation` and
`records_pilot` (two new modules); the pilot's report names the training code and every stage
that reads the test split needs it; `reference_rows` removed; the evaluated step count derived
from `steps_max` (`tasks/families.py`); the curve and the search generate only
(`inference/temperature.py`); the own score's FLOPs counted by `compute/flops.ebt_score_flops`
(`inference/sampling.py`); one scoring generator in C3; the machine FLOPs of each run in its
records; and docstrings of `metrics/__init__.py` and `metrics/selection.py` (item 8 fixed). Through
`compute/flops.py`, `inference/sampling.py`, `tasks/families.py` and the docstrings of `metrics/`,
the fingerprints of the v1.0 experiments `text_lm`, `inference_text`, `inference_g5`,
`inference_g3_g4`, `inference_mnist` and `inference_regression` change: none of the functions
they call changed its arithmetic, and the reference test, rerun, gives every v1.0 value
unchanged. Updated for the CUDA platform of v1.1 (owner, 2026-12-03; method.md section
26.12): `runtime/device.py` (`cuda` among the devices, configured by `select_device`, recorded
by `device_settings`) and the new `runtime/nvml.py`, which `equipoise.runtime` imports, change the
fingerprint of every experiment that imports `equipoise.runtime`, the v1.0 ones included
(`regression_g2`, `mnist_denoising`, `text_lm`, `inference_g3_g4`, `inference_g5`,
`inference_mnist`, `inference_regression`, `inference_text`); with them `runtime/memory.py` and
`metrics/latency.py` (the CUDA memory and synchronization), `cli.py` (the v1.0 experiments keep
the CPU and MPS, the v1.1 text8 experiments take CUDA), `text8_common` and `text8_setup` (the
device's settings in the runtime field) and the v1.1 modules that cover them. On the CPU and MPS
nothing a v1.0 experiment computes changed; the reference test, rerun, guards the v1.0
numbers. Updated for the provenance rules of 3 December 2026 (owner): one reuse check for every
v1.1 stage with the platform and the candidate (`records_v11`, every record type), the resume
check with the device type, GPU and settings (`training/engine.py`), the choices the pilot ran
on (`text8_common`, `pilot`, `records_pilot`), the configured CUDA settings enforced
(`runtime/device.py`), the evaluation records' checkpoint link and runtime
(`records_evaluation`), the refusal of Langevin noise without a seeded generator
(`inference/likelihood.py`, `inference/sampling.py`, `tasks/families.py`), the unused FLOP
functions removed (`compute/flops.py`), the calibration's counts on the CPU
(`metrics/calibration.py`), the timing records' device settings, GPU thermal state and peak
reset (`metrics/latency.py`), NVML's order and clock reasons (`runtime/nvml.py`), the C3 floor's
refusal of a negative or NaN effect (`statistics/floors.py`) and docstrings of `config.py`,
`metrics/compression.py` and `evaluation_config.py`. Through `equipoise.runtime`, `config.py`,
`statistics`, `inference/sampling.py` and `tasks/families.py` the v1.0 experiments change too;
on the CPU and MPS none of the functions they call changed its arithmetic, and the reference
test, rerun, guards the v1.0 numbers. Updated for the CUDA records and the provenance across
stages of 4 December 2026 (method.md sections 23.7, 24.6, 26.11 and 26.12): `runtime/device.py`
(TF32 off through PyTorch 2.15's `fp32_precision` settings alone, the TF32 overrides refused,
the GPU's UUID, SM count and compute capability, a null field a mismatch, the architecture
check and the recorded environment), `runtime/nvml.py` (each field read on its own, the
temperature through `nvmlDeviceGetTemperatureV`, `throttled`) and `runtime/memory.py` (the
peaks since `start_peak`) change, through `equipoise.runtime`, every experiment, the v1.0 ones
included; with them `metrics/latency.py`, `training/engine.py`, `records_v11` (the tuned
choice's runtime, `runtime_identity`), `records_evaluation` and `records_pilot` (the candidate
and the platform), `text8_common`, `text8_setup`, `tuning`, `pilot`, `evaluation_v11` and the
v1.1 modules that cover them. On the CPU and MPS none of the functions a v1.0 experiment calls
changed its arithmetic, and the reference test, rerun, guards the v1.0 numbers. Updated for the
platform identity of 3 December 2026 (owner; method.md section 26.12): `runtime/device.py`'s
GPU identity is the GPU's name, compute capability and SM count and the CUDA and cuDNN versions
(NVIDIA cuBLAS 13.2.2, section 2.1.4), without the UUID and the driver, which stay recorded;
through `equipoise.runtime` this changes every experiment that imports it, the v1.0 ones
included. On the CPU and MPS nothing a v1.0 experiment computes changed; the reference test,
rerun, guards the v1.0 numbers. Updated for v1.1 on CUDA only, on Linux, of 31 December 2026 (owner;
method.md section 26.12): `runtime/device.py` records the host's CPU (`host_cpu`) with every
device, `runtime/nvml.py` gains `MEMORY_FIELDS` and `not_on`, and `runtime/memory.py` holds the
one free-memory definition of v1.1 (`free_memory`, NVML's) and loses its MPS branch; through
`equipoise.runtime` these change every experiment that imports it, the v1.0 ones included (28 of
32; `evaluation_config`, `protocol_files`, `report_config` and `sample_quality` unchanged). With
them `metrics/latency.py` (its macOS `free_memory` and its MPS synchronization removed),
`text8_setup` (`machine_name` replaced by `device.cpu_model`), `cli` (`V1_1_DEVICES`) and
`text8_common` (the v1.1 experiments take the CPU and CUDA only). No function a v1.0 experiment
calls changed its arithmetic, and `select_device`'s MPS path is unchanged; the reference test,
rerun, guards the v1.0 numbers. Updated on 1 January 2027 for `training/engine.py` alone, the
docstring of `RunProvenance` (v1.1 on CUDA only), which changes the ten v1.1 modules that import
the engine: `evaluation_v11`, `generation_v11`, `pilot`, `selection_v11`, `text8_eval`,
`text8_lm`, `text8_pilot`, `text8_setup`, `training_stages` and `tuning`. No v1.0 experiment
imports it, and none changed. Updated again on 1 January 2027 for `metrics/latency.py` alone, the
docstring of `Conditions.free_memory_bytes` (when the free memory of a timing is read), which
changes the three v1.1 modules that import it: `generation_v11`, `selection_v11` and
`text8_eval`. No v1.0 experiment imports it, and none changed. Updated again on 1 January 2027
for `runtime/device.py` alone: TRITON_DEFAULT_FP_FUSION=1 among the CUDA settings, set, required
and recorded, TRITON_FORCE_DISABLE_FP_FUSION refused, and the CUDA variables in one definition
(`cuda_environment`; method.md section 26.12); through `equipoise.runtime` this changes every
experiment that imports it, the v1.0 ones included (28 of 32; `evaluation_config`,
`protocol_files`, `report_config` and `sample_quality` unchanged). Only CUDA is configured
differently; the CPU and MPS paths of v1.0 are unchanged, and the reference test, rerun, guards
the v1.0 numbers."""


def test_every_experiment_fingerprint_is_the_recorded_one():
    recorded = json.loads(FINGERPRINTS.read_text())
    assert sorted(recorded) == EXPERIMENTS
    assert {name: code_fingerprint(name) for name in EXPERIMENTS} == recorded


def test_each_measurement_is_stamped_with_the_code_it_runs(monkeypatch):
    """The stamp of `measure` covers its own module, the child it runs and the shared
    measurement code, with the package modules they import; an edit of the child changes the
    stamp of `measure` and not that of `prefixes`."""
    names = {tool_fingerprint.hashed_name(p)
             for p in tool_fingerprint.tool_files("tools.v11_budget.measure")}  # fmt: skip
    assert {"tools/v11_budget/measure.py", "tools/v11_budget/step.py", "tools/measurement.py",
            "tasks/families.py", "training/accumulate.py"} <= names  # fmt: skip
    measure = tool_fingerprint.tool_fingerprint("tools.v11_budget.measure")
    prefixes = tool_fingerprint.tool_fingerprint("tools.v11_budget.prefixes")
    target = ROOT / "tools" / "v11_budget" / "step.py"
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: original(self) + (
        b"\n# an edit\n" if self == target else b""))  # fmt: skip
    assert tool_fingerprint.tool_fingerprint("tools.v11_budget.measure") != measure
    assert tool_fingerprint.tool_fingerprint("tools.v11_budget.prefixes") == prefixes
