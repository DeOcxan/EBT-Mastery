"""W1 of both v1.1 text families (questions.md W1; method.md sections 5.3 and 27).

- The autoregressive model against the Transformer++ recipe ([Llama 2] section 2.2): RMSNorm,
  the pre-normalization order, SwiGLU and rotary positions, against values computed by hand in
  scalar Python arithmetic.
- The EBT: every flag of the S2 lists of method.md section 22.1 against the configuration a v1.1
  run builds (`FamilyConfig.ebt_v1_1` through `text8_setup.family_config`), and the worked example
  of one evaluation thinking step (method.md section 5.3), whose numbers are read from method.md.

Every check runs on the CPU in float64, compared exactly up to float64 rounding, and on CUDA in
float32 within the stated tolerance (design.md section 4.9, item 20; method.md sections 27.3 and
26.12). On MPS, in float32, run only the checks that execute code v1.0 runs on MPS (owner,
2027-01-01: an MPS test stays only where it checks a path v1.0 runs on MPS): the three
autoregressive checks (RMSNorm, the rotary positions, the block), whose modules v1.0's `text_lm`
builds on MPS; the S2 flag checks in `ON_DEVICE`, which run the model's or the loop's code; and
the worked example, which runs one thinking step of the loop. The flag checks that read
configuration values run on the CPU and on CUDA only, and the check of the documented flag list
does not depend on the device.
"""

import ast
import math
import re
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from equipoise.config import (
    STEP_TOKENS,
    Family,
    ReplayConfig,
    TextTransformerConfig,
    TrainingMode,
)
from equipoise.energy.energy import EnergyModel
from equipoise.energy.step_size import ENERGY_SCALE_TEMPERATURE
from equipoise.experiments.protocol_config import FAST_MODEL, FULL, S2_THINKING
from equipoise.experiments.text8_setup import family_config
from equipoise.models.causal_attention import ROTARY_BASE, causal_mask, rotary
from equipoise.models.text_transformer import NORM_EPS, Block, TextEnergy
from equipoise.tasks.families import ADAPTERS, initial_logits
from equipoise.tasks.text8 import CONTEXT

pytestmark = pytest.mark.w1

METHOD = Path(__file__).resolve().parents[1] / "docs" / "method.md"
SOURCE = Path(__file__).resolve().parents[1] / "src"

MPS_AVAILABLE = torch.backends.mps.is_available()
CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = [
    pytest.param("cpu", id="cpu"),
    pytest.param(
        "mps",
        id="mps",
        marks=[
            pytest.mark.mps,
            pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS backend not available"),
        ],
    ),
    pytest.param(
        "cuda",
        id="cuda",
        marks=[
            pytest.mark.cuda,
            pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA backend not available"),
        ],
    ),
]
DTYPES = {"cpu": torch.float64, "mps": torch.float32, "cuda": torch.float32}
TOLERANCES = {
    "cpu": {"rtol": 1e-13, "atol": 1e-15},
    "mps": {"rtol": 1e-5, "atol": 1e-6},
    "cuda": {"rtol": 1e-5, "atol": 1e-6},
}
"""On the CPU, float64 rounding only; on MPS and on CUDA (strict float32, no TF32), float32, with
the MPS tolerance (method.md sections 27.3 and 26.12)."""


def close(actual: torch.Tensor, expected: list, device: str) -> None:
    expected = torch.tensor(expected, dtype=torch.float64)
    torch.testing.assert_close(actual.cpu().double(), expected, **TOLERANCES[device])


# The autoregressive W1: RMSNorm, pre-normalization, SwiGLU and rotary positions.


@pytest.mark.parametrize("device", DEVICES)
def test_rmsnorm_is_x_over_the_root_mean_square_plus_eps_times_the_weight(device):
    """RMSNorm(x) = x / √(mean(x²) + ε) · g, with ε = 1e-5 as in the Llama 2 code."""
    dtype = DTYPES[device]
    block = Block(dim=4, heads=1).to(device, dtype)
    norm = block.attention_norm
    assert norm.eps == NORM_EPS == 1e-5
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([0.5, 1.0, 1.5, 2.0]))
    x = torch.tensor([[1.0, -2.0, 3.0, 0.5]], dtype=dtype, device=device)
    # By hand: mean square (1 + 4 + 9 + 0.25) / 4 = 3.5625.
    scale = 1 / math.sqrt(3.5625 + 1e-5)
    close(norm(x), [[0.5 * scale, -2.0 * scale, 4.5 * scale, 1.0 * scale]], device)


@pytest.mark.parametrize("device", DEVICES)
def test_rotary_rotates_consecutive_pairs_by_position_times_base_to_the_minus_2i_over_d(device):
    """Pair i of a width-4 vector at position p is rotated by p · 10000^(−2i / 4): by p and
    by p / 100. The pairs are (x0, x1) and (x2, x3), as the complex view of the Llama 2 code."""
    dtype = DTYPES[device]
    assert ROTARY_BASE == 10_000.0
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]] * 3, dtype=dtype, device=device)
    rotated = rotary(x, torch.arange(3, device=device))
    expected = []
    for p in range(3):
        a, b = p, p / 100
        expected.append([
            math.cos(a) - 2 * math.sin(a), math.sin(a) + 2 * math.cos(a),
            3 * math.cos(b) - 4 * math.sin(b), 3 * math.sin(b) + 4 * math.cos(b),
        ])  # fmt: skip
    close(rotated, expected, device)


def scalar_block(x, weights):
    """The pre-norm block of [Llama 2] section 2.2 in scalar arithmetic, one head of width 2:
    h = x + W_o · attention(RMSNorm(x)); out = h + W_down (SiLU(W_gate n) ⊙ W_up n),
    n = RMSNorm(h), with rotary positions and causal attention scaled by 1 / √2."""

    def matvec(matrix, vector):
        return [sum(m * v for m, v in zip(row, vector, strict=True)) for row in matrix]

    def rms(vector, weight):
        scale = 1 / math.sqrt(sum(v * v for v in vector) / len(vector) + 1e-5)
        return [v * scale * g for v, g in zip(vector, weight, strict=True)]

    def rotate(vector, position):
        c, s = math.cos(position), math.sin(position)
        return [vector[0] * c - vector[1] * s, vector[0] * s + vector[1] * c]

    normed = [rms(row, weights["attention_norm"]) for row in x]
    qkv = [matvec(weights["qkv"], row) for row in normed]
    queries = [rotate(row[0:2], p) for p, row in enumerate(qkv)]
    keys = [rotate(row[2:4], p) for p, row in enumerate(qkv)]
    values = [row[4:6] for row in qkv]
    out = []
    for i, query in enumerate(queries):
        scores = [sum(a * b for a, b in zip(query, keys[j], strict=True)) / math.sqrt(2)
                  for j in range(i + 1)]  # fmt: skip
        total = sum(math.exp(s) for s in scores)
        attended = [sum(math.exp(s) / total * values[j][d] for j, s in enumerate(scores))
                    for d in range(2)]  # fmt: skip
        h = [a + b for a, b in zip(x[i], matvec(weights["output"], attended), strict=True)]
        n = rms(h, weights["feed_forward_norm"])
        gate, up = matvec(weights["gate"], n), matvec(weights["up"], n)
        hidden = [g / (1 + math.exp(-g)) * u for g, u in zip(gate, up, strict=True)]
        out.append([a + b for a, b in zip(h, matvec(weights["down"], hidden), strict=True)])
    return out


@pytest.mark.parametrize("device", DEVICES)
def test_block_is_pre_norm_attention_then_pre_norm_swiglu(device):
    """A block of width 2 (one head, SwiGLU width 8) on two positions against the scalar
    pre-norm block: RMSNorm before attention and before the feed-forward, residuals around each,
    SiLU(gate) ⊙ up, causal attention with rotary positions."""
    dtype = DTYPES[device]
    weights = {
        "attention_norm": [1.5, 0.5],
        "qkv": [[0.5, -0.25], [0.1, 0.3], [-0.2, 0.4], [0.3, 0.1], [0.6, -0.5], [0.2, 0.7]],
        "output": [[0.4, -0.3], [0.2, 0.5]],
        "feed_forward_norm": [0.75, 1.25],
        "gate": [[math.sin(i + 2 * j + 1) for j in range(2)] for i in range(8)],
        "up": [[math.cos(2 * i + j) / 2 for j in range(2)] for i in range(8)],
        "down": [[math.sin(i * j + 0.5) / 3 for j in range(8)] for i in range(2)],
    }
    block = Block(dim=2, heads=1).to(device, dtype)
    with torch.no_grad():
        for name, value in weights.items():
            parameter = getattr(block, name).weight
            parameter.copy_(torch.tensor(value, dtype=dtype))
    x = [[1.0, -0.5], [0.25, 2.0]]
    inputs = torch.tensor([x], dtype=dtype, device=device)
    positions = torch.arange(2, device=device)
    got = block(inputs, positions, causal_mask(2, inputs.device))
    close(got[0], scalar_block(x, weights), device)


# The EBT W1: the S2 flag lists of method.md section 22.1.


def section(heading: str) -> str:
    """The text of the method.md section whose heading starts with `heading`, up to the next
    heading of the same or a higher level."""
    text = METHOD.read_text(encoding="utf-8")
    level = heading.split(" ", 1)[0]
    pattern = rf"^{re.escape(heading)}.*?$(.*?)(?=^#{{1,{len(level)}}} )"
    match = re.search(pattern, text, re.M | re.S)
    assert match, heading
    return match.group(1)


def table_rows(text: str) -> list[list[str]]:
    """The body rows of every Markdown table in `text`, as lists of stripped cells."""
    rows = []
    for line in text.splitlines():
        if line.startswith("|") and not re.match(r"^\|[-| ]+\|$", line):
            rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return [row for row in rows if row[0] not in ("Flag", "Quantity")]


def documented_flags() -> list[str]:
    """The flags of both S2 tables of method.md section 22.1: every name in backticks in the
    first column."""
    rows = table_rows(section("### 22.1 "))
    return [flag for row in rows for flag in re.findall(r"`([^`]+)`", row[0])]


def v1_1_ebt(device: str, alpha: float = 0.5):
    """The EBT a v1.1 run builds (`text8_setup.family_config`, hence `FamilyConfig.ebt_v1_1`),
    with the full protocol's fixed values, a small model, the effective batch of the authors' S2
    script (16 × 4 per process) and α = `alpha`."""
    protocol = replace(FULL, model=FAST_MODEL, effective_batch=64)
    config = family_config(protocol, Family.EBT, {"step_size": alpha})
    torch.manual_seed(0)
    built = ADAPTERS[Family.EBT].build(config, 0, torch.device(device))
    built.model.to(DTYPES[device])
    built.loop.to(DTYPES[device])
    return protocol, config, built


def training_call(built, device: str, steps: int):
    """One S2 training call of the built loop with `steps` steps, on random tokens and N(0, 1)
    logits."""
    generator = torch.Generator(device=device).manual_seed(1)
    context = torch.randint(0, FAST_MODEL.vocabulary, (2, 5), generator=generator, device=device)
    initial = initial_logits(2, 5, FAST_MODEL.vocabulary, generator).to(DTYPES[device])
    draws = built.loop.draw(built.model.energy_shape(initial), initial, generator, steps=steps)
    return built.loop.run_with(built.model, context, initial, draws)


def check_truncate_mcmc(protocol, config, built, device):
    """Only the last step keeps its second-order graph and has a loss."""
    assert config.thinking.mode is TrainingMode.S2
    trajectory = training_call(built, device, steps=3)
    assert (trajectory.cost.forward, trajectory.cost.second_order) == (3, 1)
    assert [energy.requires_grad for energy in trajectory.energies] == [False, False, True]


def check_no_mcmc_detach(protocol, config, built, device):
    """No detach between steps: the last candidate depends on the first step's output."""
    trajectory = training_call(built, device, steps=3)
    (gradient,) = torch.autograd.grad(trajectory.candidates[-1].sum(), trajectory.candidates[1])
    assert gradient.abs().sum() > 0


def check_step_count(protocol, config, built, device):
    """k uniform in {2, 3, 4}: k_min 2 and R 3 values."""
    assert (config.thinking.steps_min, config.thinking.steps_max) == (2, 4)
    generator = torch.Generator().manual_seed(0)
    drawn = {built.loop._sample_steps(generator) for _ in range(200)}
    assert drawn == {2, 3, 4}


def check_replay(protocol, config, built, device):
    """Capacity 3 optimizer steps of fresh rows (192 for 64 rows), fraction 0.5."""
    assert config.replay == ReplayConfig(capacity=192, fraction=0.5)
    assert built.objective.replay.config is config.replay


def check_norm_pred(protocol, config, built, device):
    """A learnable RMSNorm over the vocabulary after every step, with PyTorch's default ε."""
    norm = built.model.norm_pred
    assert isinstance(norm, nn.RMSNorm)
    assert norm.normalized_shape == (FAST_MODEL.vocabulary,) and norm.eps is None
    assert norm.weight.requires_grad
    candidate = torch.randn(3, FAST_MODEL.vocabulary, dtype=DTYPES[device], device=device)
    torch.testing.assert_close(built.model.after_step(candidate), norm(candidate))


def check_scale_alpha_with_energy(protocol, config, built, device):
    """α · exp(E / 9)."""
    assert config.thinking.energy_scaled_step and built.loop.step_size.energy_scaled
    assert ENERGY_SCALE_TEMPERATURE == 9.0
    alpha = torch.tensor([0.5], dtype=DTYPES[device], device=device)
    energy = torch.tensor([1.8], dtype=DTYPES[device], device=device)
    close(built.loop.step_size.scale(alpha, energy), [0.5 * math.exp(0.2)], device)


def check_langevin(protocol, config, built, device):
    """σ = 3 in training, none at inference."""
    assert config.thinking.langevin_std == 3.0
    assert config.inference.langevin_std == 0.0


def check_step_size_jitter(protocol, config, built, device):
    """r = 2: α uniform in [α / 2, 2α], as the authors' low + u · (high − low) (`model/nlp/ebt.py`,
    lines 82 to 84): u = 0, 0.5 and 1 give α / 2, 1.25 α and 2α."""
    assert config.thinking.step_size_jitter == 2.0
    draws = torch.tensor([0.0, 0.5, 1.0], dtype=DTYPES[device], device=device)
    alpha = 0.5
    close(
        built.loop.step_size.from_jitter(torch.Size([3]), draws),
        [alpha / 2, 1.25 * alpha, 2 * alpha], device,
    )  # fmt: skip


def check_step_size_fixed(protocol, config, built, device):
    """α fixed, not learned."""
    assert not config.thinking.step_size_learnable
    assert not built.loop.step_size.raw.requires_grad


def check_one_landscape(protocol, config, built, device):
    """One energy landscape: one step-index token."""
    assert STEP_TOKENS == 1 and built.model.step_embedding.num_embeddings == 1


def check_time_embed(protocol, config, built, device):
    """A learned embedding of the landscape index."""
    embedding = built.model.step_embedding
    assert isinstance(embedding, nn.Embedding) and embedding.weight.requires_grad


def check_normalize_initial_condition(protocol, config, built, device):
    """The candidate is made a probability distribution at every step: the softmax."""
    logits = torch.randn(2, FAST_MODEL.vocabulary, dtype=DTYPES[device], device=device)
    torch.testing.assert_close(built.model.transform_candidate(logits), logits.softmax(-1))


def check_random_noise_initial_condition(protocol, config, built, device):
    """Initial logits from N(0, 1), scaling 1."""
    expected = torch.randn((2, 5, 27), generator=torch.Generator().manual_seed(3))
    got = initial_logits(2, 5, 27, torch.Generator().manual_seed(3))
    assert torch.equal(got, expected)


def check_step_size_searched(protocol, config, built, device):
    """α from the tuned trial: the EBT's trial axes include it."""
    assert "step_size" in ADAPTERS[Family.EBT].trial_axes
    assert built.loop.step_size.value() == 0.5


def check_context_length(protocol, config, built, device):
    assert protocol.context_length == CONTEXT == 256


def check_weight_decay_and_clip(protocol, config, built, device):
    assert (protocol.weight_decay, protocol.gradient_clip) == (0.01, 1.0)


def check_matmul_precision(protocol, config, built, device):
    """Strict float32 (D14): `runtime.device.FP32_PRECISION` is "ieee" and every assignment of an
    `fp32_precision` under src/ assigns it (or "ieee"), the only ones being `configure_cuda`'s,
    on CUDA (method.md section 26.12); the legacy `allow_tf32` and
    `set_float32_matmul_precision`, which PyTorch 2.15 does not support mixing with
    `fp32_precision`, are not used (`tests/test_runtime.py`)."""
    from equipoise.runtime.device import FP32_PRECISION

    assert FP32_PRECISION == "ieee"
    lowered, assigned = [], 0
    for path in sorted(SOURCE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Assign) and any(
                getattr(target, "attr", None) == "fp32_precision" for target in node.targets
            ):
                assigned += 1
                value = node.value
                if not (getattr(value, "id", None) == "FP32_PRECISION"
                        or getattr(value, "value", None) == "ieee"):  # fmt: skip
                    lowered.append(f"{path}:{node.lineno}")
    assert assigned >= 1 and lowered == []


CHECKS = {
    "truncate_mcmc": check_truncate_mcmc,
    "no_mcmc_detach": check_no_mcmc_detach,
    "randomize_mcmc_num_steps_min": check_step_count,
    "randomize_mcmc_num_steps": check_step_count,
    "mcmc_replay_buffer": check_replay,
    "norm_pred": check_norm_pred,
    "scale_alpha_with_energy": check_scale_alpha_with_energy,
    "langevin_dynamics_noise": check_langevin,
    "randomize_mcmc_step_size_scale": check_step_size_jitter,
    "mcmc_step_size_learnable": check_step_size_fixed,
    "mcmc_num_steps": check_one_landscape,
    "ebt_type": check_time_embed,
    "normalize_initial_condition": check_normalize_initial_condition,
    "denoising_initial_condition": check_random_noise_initial_condition,
    "mcmc_step_size": check_step_size_searched,
    "context_length": check_context_length,
    "weight_decay": check_weight_decay_and_clip,
    "gradient_clip_val": check_weight_decay_and_clip,
    "set_matmul_precision": check_matmul_precision,
}
"""A check of the v1.1 value of every flag that has one fixed in the code."""

ON_DEVICE = {
    "truncate_mcmc", "no_mcmc_detach", "norm_pred", "scale_alpha_with_energy",
    "randomize_mcmc_step_size_scale", "normalize_initial_condition", "mcmc_step_size",
}  # fmt: skip
"""The flags whose check executes the model's or the loop's code on the device: a training call
of the loop, `after_step`, `step_size.scale`, `step_size.from_jitter`, `transform_candidate` and
`step_size.value` (its clamp). They run on MPS too: v1.0 runs the same code on MPS (`text_lm`
builds S2, `thinking_config`, with the energy-scaled step, the jitter, k in {2, 3, 4} and
Langevin noise, and builds the EBT through `ADAPTERS[Family.EBT].build`, as `v1_1_ebt` does). The
other checks read configuration values or run on the CPU alone, so no device variant adds to
them; they run on the CPU and on CUDA (owner, 2027-01-01)."""
FLAG_DEVICES = [
    pytest.param(flag, *device.values, marks=device.marks, id=f"{flag}-{device.id}")
    for flag in CHECKS
    for device in DEVICES
    if device.id != "mps" or flag in ON_DEVICE
]

NOT_CHECKED = {
    **dict.fromkeys(
        ("peak_learning_rate", "warm_up_steps", "max_steps"),
        "v1.1 schedule: open items 5 and 7 (method.md section 23.2)",
    ),
    **dict.fromkeys(
        ("max_scheduling_steps", "min_lr_scale"),
        "v1.1 replaces the cosine decay with the linear warm-up and the 1-sqrt cool-down of "
        "method.md section 23.2, checked by tests/test_engine.py: "
        "test_warm_up_in_steps_then_constant_and_the_rates_follow_the_position and "
        "test_the_1_sqrt_cool_down_at_hand_points_in_flops",
    ),
    **dict.fromkeys(
        ("gpus", "batch_size_per_device", "accumulate_grad_batches"),
        "effective batch: open item 6",
    ),
    **dict.fromkeys(
        ("tokenizer", "pretokenize_dataset", "dataset_name", "num_workers",
         "validation_split_pct", "val_check_interval"),
        "replaced by the characters of text8 (method.md section 21)",
    ),
    **dict.fromkeys(
        ("wandb_project", "log_model_archi", "log_gradients", "wandb_watch"), "logging only"
    ),
    "run_name": "the run's name, in its run record (`RunRecord.experiment`)",
    "modality": "text only",
    "model_name": "the family (`Family.EBT`)",
    "model_size": "the size: open item 2, of which 384 × 6 is the xxs shape (method.md D5)",
    "is_slurm_run": "none: a run is one process",
}  # fmt: skip
"""The flags without a fixed v1.1 value in the code, with the reason."""
SCRIPT_FLAGS = (
    "run_name", "modality", "model_name", "model_size", "pretokenize_dataset", "tokenizer",
    "no_mcmc_detach", "mcmc_replay_buffer", "truncate_mcmc", "langevin_dynamics_noise",
    "normalize_initial_condition", "ebt_type", "denoising_initial_condition", "mcmc_step_size",
    "randomize_mcmc_step_size_scale", "randomize_mcmc_num_steps", "randomize_mcmc_num_steps_min",
    "mcmc_num_steps", "norm_pred", "scale_alpha_with_energy", "context_length", "gpus",
    "peak_learning_rate", "batch_size_per_device", "accumulate_grad_batches",
    "gradient_clip_val", "weight_decay", "min_lr_scale", "max_steps", "max_scheduling_steps",
    "warm_up_steps", "dataset_name", "num_workers", "validation_split_pct", "val_check_interval",
    "wandb_project", "log_model_archi", "log_gradients", "set_matmul_precision", "wandb_watch",
    "is_slurm_run",
)  # fmt: skip
"""Every flag `job_scripts/nlp/pretrain/ebt_s2.sh` passes to `train_model.py` at commit 19420cb,
in its order (its #SBATCH directives apart): 41."""
SCRIPT_DEFAULTS = ("mcmc_step_size_learnable",)
"""Flags the script leaves at their default, documented beside them (method.md section 22.1)."""


def test_every_documented_flag_is_checked_or_has_a_reason():
    """The flags of method.md section 22.1 are exactly every flag the authors' S2 script passes
    (`SCRIPT_FLAGS`) and the one it leaves at its default, and exactly those of CHECKS and
    NOT_CHECKED, so a flag added to or removed from the tables fails here."""
    flags = documented_flags()
    assert len(flags) == len(set(flags))
    assert len(SCRIPT_FLAGS) == len(set(SCRIPT_FLAGS)) == 41
    assert set(flags) == set(SCRIPT_FLAGS) | set(SCRIPT_DEFAULTS)  # the script's whole list
    assert set(flags) == set(CHECKS) | set(NOT_CHECKED)
    assert not set(CHECKS) & set(NOT_CHECKED)
    # The tests a reason names exist.
    engine_tests = (Path(__file__).parent / "test_engine.py").read_text()
    named = {
        name
        for reason in NOT_CHECKED.values()
        for name in re.findall(r"\btest_\w+", reason)
        if f"{name}.py" not in reason
    }
    assert named and all(f"def {name}(" in engine_tests for name in named)


@pytest.mark.parametrize(("flag", "device"), FLAG_DEVICES)
def test_s2_flag_has_its_documented_value_in_the_v1_1_ebt(flag, device):
    CHECKS[flag](*v1_1_ebt(device), device)


# The worked example of method.md section 5.3.

ROWS = (
    "logits ŷ",
    "w",
    "c",
    "α",
    "ε of `norm_pred` in float64",
    "p = softmax(ŷ)",
    "E",
    "exp(E / 9)",
    "∇_p E = w + c · p",
    "s = p − α · exp(E / 9) · ∇_p E",
    "mean square m = (1 / 3) Σ_v s_v²",
    "scale 1 / √(m + ε)",
    "ŷ₁ = scale · s",
)
"""The rows of the table, in the printed order: the inputs, p, E and exp(E / 9), the gradient,
the step, the RMSNorm and the result."""


def published_example() -> dict[str, list[str]]:
    """The table of method.md section 5.3: each row's values as printed, with "−" as "-"."""
    rows = table_rows(section("### 5.3 "))
    assert tuple(row[0] for row in rows) == ROWS
    return {row[0]: row[1].replace("−", "-").strip("()").split(", ") for row in rows}


def printed(values) -> list[str]:
    return [f"{float(value):.6g}" for value in values]


class WorkedEnergy(EnergyModel):
    """E(p) = Σ_v w_v p_v + (c / 2) Σ_v p_v² over 3 symbols, with the candidate transform and the
    `after_step` of the text EBT. It records the thinking variable p, ∇_p E as the loop takes it,
    and the input of `norm_pred`."""

    candidate_event_dims = 1
    transform_candidate = TextEnergy.transform_candidate

    def __init__(self, w: torch.Tensor, c: float) -> None:
        super().__init__()
        self.w, self.c = w, c
        # The norm_pred of a text EBT over the same vocabulary, built as TextEnergy builds it.
        self.norm_pred = TextEnergy(TextTransformerConfig(len(w), 2, 1, head_width=2)).norm_pred
        self.seen: dict[str, torch.Tensor] = {}

    def energy(self, context, encoded):
        self.seen["p"] = encoded.detach()
        encoded.register_hook(lambda gradient: self.seen.__setitem__("gradient", gradient))
        return (encoded * self.w).sum(-1) + self.c / 2 * encoded.pow(2).sum(-1)

    def after_step(self, candidate):
        self.seen["step"] = candidate.detach()
        return TextEnergy.after_step(self, candidate)


def numbers(values: list[str]) -> list[float]:
    return [float(value) for value in values]


def by_hand(logits, w, c, alpha, eps):
    """The values of the table in scalar float64 arithmetic."""
    exponentials = [math.exp(v) for v in logits]
    p = [e / sum(exponentials) for e in exponentials]
    energy = sum(a * b for a, b in zip(w, p, strict=True)) + c / 2 * sum(v * v for v in p)
    factor = math.exp(energy / 9)
    gradient = [a + c * b for a, b in zip(w, p, strict=True)]
    step = [a - alpha * factor * g for a, g in zip(p, gradient, strict=True)]
    mean_square = sum(v * v for v in step) / 3
    scale = 1 / math.sqrt(mean_square + eps)
    result = [scale * v for v in step]
    return [p, [energy], [factor], gradient, step, [mean_square], [scale], result]


@pytest.mark.parametrize("device", DEVICES)
def test_worked_example_of_one_evaluation_step_is_the_published_table(device):
    """One evaluation step of the S2 loop of the v1.1 EBT as a run builds it (`built.loop` of
    `family_config`, with the table's α; `ThinkingLoop.infer` with the EBT's evaluated inference
    at one step) on the energy of method.md section 5.3. On the CPU the loop and the scalar
    computation print exactly the published digits; on CUDA and on MPS, where v1.0 runs the same
    loop, the loop agrees with them within the tolerance of method.md section 27.3."""
    table = published_example()
    dtype = DTYPES[device]
    logits, w = numbers(table[ROWS[0]]), numbers(table[ROWS[1]])
    (c,), (alpha,) = numbers(table[ROWS[2]]), numbers(table[ROWS[3]])
    model = WorkedEnergy(torch.tensor(w, dtype=dtype, device=device), c).to(device, dtype)
    assert model.norm_pred.eps is None and torch.all(model.norm_pred.weight == 1)
    eps = torch.finfo(torch.float64).eps
    assert printed([eps]) == table[ROWS[4]]

    _, config, built = v1_1_ebt(device, alpha)
    loop = built.loop
    assert config.thinking == replace(S2_THINKING, step_size=alpha)
    candidate = torch.tensor([[logits]], dtype=dtype, device=device)
    trajectory = loop.infer(model, None, candidate, replace(config.inference, steps=1))
    step, result = model.seen["step"][0, 0], trajectory.candidates[1][0, 0]
    scale = result / step
    torch.testing.assert_close(scale, scale[:1].expand(3))
    energy = trajectory.energies[0][0]
    from_loop = [
        model.seen["p"][0, 0], energy.reshape(1), torch.exp(energy / 9).reshape(1),
        model.seen["gradient"][0, 0], step, step.pow(2).mean().reshape(1), scale[:1], result,
    ]  # fmt: skip
    published = [table[row] for row in ROWS[5:]]
    if device == "cpu":
        assert [printed(values) for values in from_loop] == published
        assert [printed(values) for values in by_hand(logits, w, c, alpha, eps)] == published
    else:
        for values, expected in zip(from_loop, published, strict=True):
            torch.testing.assert_close(
                values.cpu().double(), torch.tensor(numbers(expected), dtype=torch.float64),
                rtol=1e-5, atol=0,
            )  # fmt: skip
