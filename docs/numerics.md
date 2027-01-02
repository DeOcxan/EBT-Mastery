# Numerics

This document states which floating-point type is used for what, why results from different
devices are compared with a tolerance, which tolerances are used, and what is reproducible.

Sources (PyTorch pages for version 2.15, the version pinned in `requirements.txt`):

- [S1] PyTorch, Numerical accuracy:
  <https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html>
- [S2] PyTorch, MPS backend: <https://docs.pytorch.org/docs/2.15/notes/mps.html>
- [S3] PyTorch, Reproducibility: <https://docs.pytorch.org/docs/2.15/notes/randomness.html>
- [S4] PyTorch, torch.testing: <https://docs.pytorch.org/docs/2.15/testing.html>
- [S5] PyTorch, torch.autograd.gradcheck:
  <https://docs.pytorch.org/docs/2.15/generated/torch.autograd.gradcheck.gradcheck.html>
- [S6] PyTorch, Type Info: <https://docs.pytorch.org/docs/2.15/type_info.html>
- [S7] Wikipedia, Single-precision floating-point format:
  <https://en.wikipedia.org/wiki/Single-precision_floating-point_format>
- [S8] NVIDIA, cuBLAS documentation for CUDA Toolkit 13.2 Update 2 (the toolkit of the pinned
  PyTorch wheel), section 2.1.4, "Results Reproducibility":
  <https://docs.nvidia.com/cuda/archive/13.2.2/cublas/index.html> ([cuBLAS reproducibility] in
  [design.md, References](design.md#references))
- [S9] PyTorch, CUDA semantics, "TensorFloat-32 (TF32) on Ampere (and later) devices":
  <https://docs.pytorch.org/docs/2.15/notes/cuda.html>, and CUDA Environment Variables:
  <https://docs.pytorch.org/docs/2.15/cuda_environment_variables.html>

The floating-point formats are defined by IEEE 754-2019, Standard for Floating-Point Arithmetic.

## Machine epsilon of float32

`torch.finfo(dtype).eps` is "the difference between 1.0 and the next smallest representable
float larger than 1.0" [S6].

The IEEE 754 binary32 format, which float32 implements, has a significand of 24 bits, 23 of them
stored [S7]. The spacing of floats just above 1.0 is therefore 2⁻²³.

Measured with the pinned torch: `torch.finfo(torch.float32).eps` = 1.1920928955078125e-07, which
equals 2⁻²³. PyTorch describes float32 as accurate to "about 7 decimal digits", and float64 to
about 16 [S1].

## Type per purpose

| Purpose | Type and device | Reason |
|---|---|---|
| Gradient checks against finite differences (`tests/test_gradients.py`, `tests/test_truncation.py`) | float64 on CPU | PyTorch's own gradient checker states "The default values are designed for input of double precision" [S5]. A central difference with step h has a rounding error of order ε/h. With h = 1e-6 this is about 1e-10 in float64, and in float32 it would be about 0.1, so the tests' 1e-6 relative tolerance is only meaningful in float64. |
| Training and evaluation of the experiments | float32, on CPU or MPS | MPS has no float64: "The MPS backend does not support torch.float64 (torch.double) or torch.complex128 (torch.cdouble) because Metal Shading Language has no double type" [S2]. float32 is used on CPU as well, so that results are comparable across the two devices. |
| Training, evaluation and timing of v1.1 on an NVIDIA GPU (method.md section 26.12) | float32 on CUDA, strict: every `fp32_precision` setting "ieee" (TF32 off for matrix products and for cuDNN), deterministic algorithms | strict float32 as on the CPU and MPS (method.md D14); cuDNN allows TF32 by default, so it is switched off explicitly, through PyTorch 2.15's `fp32_precision` settings only, since "we do not support to use mix of old and new settings" [S9], and a TF32 override in the environment (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE, NVIDIA_TF32_OVERRIDE) is refused [S9, S8]; deterministic algorithms (`torch.use_deterministic_algorithms(True)`, `cudnn.benchmark = False`, `cudnn.deterministic = True`) [S3] and CUBLAS_WORKSPACE_CONFIG=:4096:8 [S8], applied by `runtime/device.py: select_device` before any work and recorded with every run and timing. |
| Comparisons of MPS results with CPU results (`tests/test_mps.py`) | float32 on both | The comparison is only meaningful at a common precision, and MPS supports float32 only [S2]. |
| Categorical draw of generated text (method.md sections 18.5 and 25.2) | float64 on CPU | 32-bit floating-point precision makes categorical sampling inaccurate ([FHS] in design.md, References), and MPS has no float64 [S2]: the logits are moved to the CPU and converted to float64 before the softmax and the draw. |

## Why results from different devices are compared with a tolerance

Floating-point addition and multiplication are not associative, so the order of operations
changes the result. Because of this, PyTorch "is not guaranteed to produce bitwise identical
results for floating point computations that are mathematically identical", and bitwise
identical results "are not guaranteed across PyTorch releases, individual commits, or different
platforms". In particular, CPU and GPU results "can be different even for bitwise-identical
inputs and even after controlling for the sources of randomness" [S1].

The same page gives examples within one device. A batched matrix product is not guaranteed to
be bitwise identical to the product of the individual batch elements, and an operation applied
to a slice is not guaranteed to equal the slice of the operation applied to the whole tensor
[S1].

Two consequences for this project:

1. A result computed on MPS is never compared with a CPU result for exact equality. The
   comparison uses a tolerance.
2. A batched computation is compared with per-example computations with a tolerance, even on
   one device. The energy-contract tests (`tests/test_energy_contract.py`, `tests/test_mlp.py`)
   use 1e-14 in float64 for this reason, not exact equality. So does the key-value cache of the
   causal transformer (`tests/test_kv_cache.py`; method.md section 25.6), decided 26 November
   2026: a one-row attention product rounds differently from the same row of the full product,
   and the largest difference measured between the cached and the uncached logits in float64 on
   the CPU is 3.8e-15. The rule applies to one computation. For the EBT's optimized generation
   (method.md section 25.6), decided 27 November 2026, it is applied per thinking step: one step
   of the optimized path from the reference's candidate equals the reference's next step within
   1e-14 in float64 on the CPU. Over a trajectory each thinking step starts from the previous
   step's rounded result, so the rounding compounds with the steps: the largest absolute
   difference of the newest position's logits, measured on the CPU of macOS on arm64 (Apple
   silicon) with torch 2.15.0 in the cases of `tests/test_ebt_generation.py` (both layouts), was
   3.8e-15, 1.1e-14, 1.6e-14, 1.6e-14 and 2.9e-13 at 1, 2, 3, 4 and 8 steps (27 November 2026).
   At the evaluated 4 steps the logits and energies are
   compared within 1e-12, and the drawn characters must be identical
   (`tests/test_ebt_generation.py`); the own score is computed from the finished sequence by one
   code path for both, so identical characters give identical own scores. The largest per-step
   difference measured is 4.5e-15 on macOS arm64 and 9.8e-15 on Linux x86, the latter within 2%
   of the 1e-14 tolerance. The
   autoregressive sampler with and without its key-value cache draws identical characters, and
   its scores (negative log-likelihoods from the logits) agree within 1e-14, measured at most
   1.3e-15 (`tests/test_kv_cache.py`).

## Tolerance policy

- Cross-device comparisons use `torch.testing.assert_close` with its default tolerances. A value
  passes if |actual − expected| ≤ atol + rtol · |expected|. The defaults are rtol = 1.3e-6 and
  atol = 1e-5 for float32, and rtol = 1e-7 and atol = 1e-7 for float64 [S4].
- Tests in float64 on CPU that check an analytic or finite-difference value state their own
  tolerance in the test. The finite-difference tests use a relative error of 1e-6, and the
  hand-derived values use an absolute error of 1e-12.
- A cross-device test gets a tolerance other than the default only from a measurement of its
  float32 errors. For the text EBT gradients: `python -m tools.mps_text_gradients measure`
  computes the errors of the CPU and MPS float32 results against the same computation in
  float64 on CPU, and `python -m tools.mps_text_gradients decide` (`tools/mps_text_gradients.py:
  decide`, `tests/test_mps_text_gradients.py`) decides whether the MPS error is float32 rounding
  (in each layout, the MPS absolute error and normwise relative error each at most 2.5 times
  those of CPU float32) and derives the absolute tolerance.

The MPS tests of the test MLP energy (`tests/test_mps.py`: float32 parameter gradients of a
three-step training trajectory in S1, S2 and full unroll) use the float32 defaults of
`assert_close`. Their measured differences are not recorded in a file of this repository, so no
values are given here. The MPS checks (the tests marked `mps`) run only on a machine with MPS, so
they are local checks: continuous integration runs on Linux and skips them.

Text EBT gradients. The S2 parameter gradients of the small causal text EBT
(`tests/test_mps.py: test_mps_text_energy_s2_gradients_match_cpu`; three thinking steps through
softmax, rotary attention, SwiGLU and two RMSNorms, then a double backward) differ between MPS
and CPU by up to 1.67e-5 in the split layout, more than the float32 default atol of 1e-5, and by
up to 6.68e-6 in the full layout. Both float32 results were compared with the same computation in
float64 on CPU (`python -m tools.mps_text_gradients measure`). Errors against that reference:
absolute, elementwise relative (elements above 1e-3 of their tensor's largest value) and
normwise relative (‖error‖ / ‖reference‖ per tensor), the largest over all parameter tensors;
largest reference gradient magnitude 8.9. The values are those of `mps-decision.txt` (below), to 3
significant figures:

| Layout | CPU float32: abs | rel | normwise | MPS float32: abs | rel | normwise | MPS − CPU float32: abs |
|---|---|---|---|---|---|---|---|
| full | 2.05e-5 | 9.41e-4 | 2.94e-6 | 2.05e-5 | 1.17e-3 | 2.71e-6 | 6.68e-6 |
| split | 1.26e-5 | 1.84e-3 | 3.90e-6 | 1.02e-5 | 1.25e-3 | 2.55e-6 | 1.67e-5 |

The MPS absolute and normwise relative errors are within 2.5 times those of CPU float32 in both
layouts, so the difference is float32 rounding, not an MPS defect. The two float32 results can
differ by up to the sum of their errors, so the test uses atol = 7.2e-5: 3.5 times the largest CPU
float32 absolute error (3.5 × 2.05e-5 = 7.175e-5), rounded up, and at least 1.5 times the largest
measured MPS − CPU difference (1.5 × 1.67e-5 = 2.505e-5), with the float32 default rtol (`python -m
tools.mps_text_gradients decide`, `tools/mps_text_gradients.py: decide`). The diagnosis of 21
November 2026 that gives the numbers above is
`results/text/measurements-2026-11-21/mps-gradients/mps-diag.jsonl`, with the decision it gave in
`mps-decision.txt` next to it. The decision is applied to it again with

```sh
python -m tools.mps_text_gradients decide results/text/measurements-2026-11-21/mps-gradients/mps-diag.jsonl
```

and `tests/test_recorded_measurements.py` checks that it gives float32 rounding and
atol = 7.2e-5.

### Tolerances in use

Every test states its own tolerance; these are the rules behind them.

| Comparison | Tolerance | Where |
|---|---|---|
| MPS against CPU, float32 | `assert_close` defaults: rtol 1.3e-6, atol 1e-5 | `tests/test_mps.py` |
| MPS against CPU, text EBT S2 gradients | atol 7.2e-5 from the measurement above, default rtol | `tests/test_mps.py` |
| W1 checks on MPS and on CUDA, float32 against float64 values | rtol 1e-5, atol 1e-6 (method.md section 27.3) | `tests/test_w1.py` |
| one computation batched or cached against per example or uncached, float64 on the CPU | 1e-14 absolute | energy contract, MLP, key-value cache logits, autoregressive sampler scores, one EBT thinking step |
| EBT optimized generation over 4 steps, float64 on the CPU | 1e-12 absolute; characters identical | `tests/test_ebt_generation.py` |
| analytic gradient against central finite differences, float64 | 1e-6 relative | `tests/test_gradients.py`, `tests/test_truncation.py` |
| hand-derived values, float64 | 1e-12 absolute | the tests of each formula |
| regenerated v1.0 reports against the committed files | same type, floats within 1e-12 relative, text exact | `tests/test_published_reports.py` |
| v1.0 inputs under `results/` | SHA-256 equal to the manifest | `tests/test_published_reports.py` |
| `student_t_cdf` and `student_t_ppf` against scipy 1.18.1 | 1e-12 relative | `tests/test_statistics_v11.py` |
| noncentral t and power against scipy 1.18.1 | 1e-9 relative | `tests/test_statistics_v11.py` |
| outputs of the v1.0 `student_t_quantile` | exact | `tests/test_statistics_v11.py` |
| analytic FLOP counts against FlopCounterMode | exact | `tests/test_flops.py`, `tests/test_generation_flops.py` |
| M5's analytic counts against FlopCounterMode at the M1 sizes | exact | `tools/v11_budget/flops.py` |
| v1.1 reports and figures regenerated from their records | byte for byte | `tests/test_text8_report.py`, `tests/test_published_reports.py` |

## Three v1.1 computations in floating point

- The interpolation in log FLOPs (method.md section 22.5;
  `statistics.sensitivity.log_flop_interpolation`) is float64 arithmetic on the natural log of
  the FLOPs, v_i + (v_{i+1} − v_i) · (ln F − ln m_i) / (ln m_{i+1} − ln m_i). At a mark it returns
  that mark's value exactly, by comparison before any arithmetic, so no rounding of the logs
  enters a value at a mark; between marks its error is a few units in the last place of the
  values. A budget equal to an end mark is inside; one above it by any amount, even one unit in
  the last place, is outside and not measured. The tipping point bisects in ln multiplier to a
  resolution of 10⁻³ (about 0.1%), far above float64's resolution. An endpoint positioned at its
  mark under the multiplier 1 is 1.0 · `mark_flops`, exact in float64 for any mark below 2⁵³
  FLOPs, so the interpolation returns its value exactly and the multiplier 1 reproduces C1; under
  D.5 and without the replayed rows the position is the recounted integer times the float64
  ratio `mark_flops` / `flops_reached`, within a few units in the last place.
- The error of a latency percentile (design.md section 4.5): the count of timed calls for the
  90th percentile within a margin m of its rank at confidence c is ⌈z² p (1 − p) / m²⌉
  (`metrics.latency.repeats_for_percentile`), 23 886 at p = 0.9, m = 0.005 and c = 0.99. The
  percentile itself is NumPy's default (linear between order statistics) of the float64 seconds of
  `time.perf_counter`, read after a device synchronization; the margin bounds the error of the
  percentile's rank, not of the time, whose spread M6 measures (ten timings, their medians and
  90th percentiles against the 10% floor).
- The warm-up floor ⌈2 / (1 − β2)⌉ (method.md section 23.2; `training.warmup.warmup_floor`) is
  computed in exact rational arithmetic on the decimal β2 is written as (`Fraction(repr(β2))`):
  in binary floating point 2 / (1 − 0.999) is 1999.999999999998, whose ceiling would be right
  only by accident, and 2 / (1 − 0.999999999999) is 1.99982e12, not 2e12.

## Reproducibility

- Seeding. "You can use torch.manual_seed() to seed the RNG for all devices (both CPU and
  CUDA)" [S3]. `src/equipoise/runtime/seeding.py: seed_everything` does this. Every other random
  draw in the experiments (data, batch order, initial candidates, thinking noise, replay sampling)
  comes from an explicit `torch.Generator` with its own seed. Python's `random` module and NumPy's
  random generator are not used.
- Limits. "Completely reproducible results are not guaranteed across PyTorch releases,
  individual commits, or different platforms" [S3]. Exact reproducibility is therefore claimed
  only for a fixed torch version on one platform.
- CPU: exact. With the same seed on CPU, a run writes a byte-identical result file
  (`tests/test_training.py: test_same_seed_on_cpu_gives_an_identical_result_file`).
- MPS: not bit-reproducible. No exactness is claimed or tested for MPS runs. The tolerances above
  cover the parameter gradients of short trajectories (three thinking steps) against the CPU, and
  the resume check below covers a resumed short run against an uninterrupted one; they do not cover
  whole training runs of thousands of steps, so a training run repeated on MPS can give different
  numbers. The float32 errors measured above (normwise relative 2.55e-6 to 3.90e-6 for the text EBT
  gradients against float64) are far below the seed-to-seed spread of the reported metrics. The
  confidence intervals in the result tables show that spread. It is expected to bound the difference
  between the mean of a rerun and the committed mean; this was not tested.
- Resumed v1.1 runs (method.md section 23.4): bit-identical to the uninterrupted run on the CPU,
  and required to be on CUDA, the one platform of v1.1 (`tests/test_engine.py`, the CUDA suite).
  History, from when v1.1 was planned on MPS: there a resumed run was not bit-identical to the
  uninterrupted one. Measured on 26 November 2026 on a run of 16 optimizer steps of a small
  text EBT in float32 (`tests/test_engine.py`, the model of its CPU tests), over 20 resumes at 4
  stop points (largest absolute weight 2.63; the largest absolute weight difference of a resumed
  run against the uninterrupted one: median over the 20 resumes 7.7e-6, maximum 1.32e-5; two
  uninterrupted runs: maximum 8.5e-6), the differences were of the same order as the
  run-to-run spread of MPS. A test allowed 6e-5, the largest measured difference times 4, rounded
  up; it was removed on 1 January 2027, since v1.1 no longer runs on MPS and no v1.0 experiment
  uses the engine.
- CUDA (v1.1, method.md section 26.12): deterministic algorithms, cuDNN's benchmark off and its
  deterministic mode on [S3], and CUBLAS_WORKSPACE_CONFIG=:4096:8, which "will allow for
  deterministic behavior even with multiple concurrent streams sharing a single cuBLAS handle"
  [S8]; PyTorch reads the variable at its first cuBLAS workspace allocation, and `select_device`
  requires it before CUDA initializes, which is stricter. TRITON_DEFAULT_FP_FUSION=1 is set and
  recorded in the same way (method.md section 26.12). An operation without a deterministic
  implementation raises instead of running nondeterministically. cuBLAS gives "the same bit-wise
  results at every run when executed on GPUs with the same architecture and the same number of
  SMs" [S8], so exactness is claimed only on one GPU type, with its compute capability and SM
  count, and one torch, CUDA and cuDNN version, all recorded and compared; the driver version
  and the GPU's UUID are recorded, never required equal (owner, 2026-12-03; method.md section
  26.12); the tests marked
  `cuda` repeat a short training run and compare it bitwise. Every v1.1 run and timing is made
  on one GPU type, never mixed with MPS or CPU results, by the limit quoted above [S3].
- Result files record the torch version, the Python version and the platform
  (`src/equipoise/results.py: environment`), so that a rerun can use the same ones; v1.1 records
  also record the device and its settings (`runtime/device.py: device_settings`).
