# Changelog

## Unreleased (v1.1)

No v1.1 result exists yet. The v1.0 results, reports and fast-tier numbers are unchanged.

### Decisions fixed before the first v1.1 measurement

- Statistics (docs/design.md section 4.5, docs/method.md section 24): comparisons between families
  use Welch's t-test with Bonferroni Welch intervals, Holm's correction within each question and
  no correction across questions. The minimum meaningful effect for superiority is the larger of
  a practical floor and 1 times the blinded pooled standard deviation of a list-fixing pilot on
  text8's training and validation splits, which replaces the seed-spread measurement on Tiny
  Shakespeare. The practical floors are 0.01 BPC, a rule for the generation divergences, 2
  percentage points of the best-of-N selection fraction, 0.01 of the out-of-distribution BPC
  ratio, 10% relative for latency and throughput (on the log of the time, as is its standard
  deviation) and 0.02 BPC for learning-rate robustness. Equivalence is tested with two one-sided
  tests within ± the practical floor; m is the number of comparisons in a question, and Holm's
  correction is applied over the m superiority p-values and, separately, over the m equivalence
  p-values. The seeds per family are the fewest with 80% power at the minimum effect within a
  machine-time cap; otherwise the achieved power is reported.
- The v1.1 pre-registration list (docs/design.md section 4.9), with the status "fixed in part"
  defined: items 3, 4, 10, 14, 15 and 32 fixed; items 1, 7, 8, 11, 13, 16, 17, 21, 25 and 28 fixed
  in part; items 28 to 32 added. Item 10: the EBT's likelihood enters C1 at 4 inference steps, the
  other counts being a secondary sweep. Item 4: the executed matrix-product FLOPs, counted
  analytically and equal to the measured count exactly, with a sensitivity grid and tipping points.
  Item 7: a common warm-up rule of at least 2 / (1 − β2) steps and at most 20% of the EBT's steps at
  the smallest mark. Item 16: each family is measured in its best exact implementation, the
  autoregressive model with its key-value cache and the EBT with its observed stream cached across
  characters and its thinking on the newest prediction only; the FLOPs of a sample are split into
  generation and own score, with the FLOPs of recomputing the whole sequence for every character as
  a comparison line; C6 times generation only, and the own score is timed apart as a cost of C3.
  Item 13: in C3 a candidate is selected only by the family's own score, the likelihood of each
  drawn character for the autoregressive model and, for the EBT, the final-step energy of the
  optimized prediction at each position given the characters before it (the quantity of the
  authors' self-verification; the drawn character enters only later positions, the last one no
  score); whether the score is taken per character or summed was left open (fixed 1 December
  2026, below). Item 21: W5 has no decision
  rule of its own; it uses that of docs/design.md section 4.5 and item 1, with Holm's correction
  within W5. MAUVE is exploratory and not reported as a result;
  a compression-ratio diagnostic is added to docs/design.md section 5.
- Outside the list, because items depend on them: regression and MNIST stay runnable as a check
  that the v1.1 code reproduces v1.0; the text8 split; the cool-down; the use of published
  reference numbers; the code version.
- Numerical tolerances (docs/numerics.md, consequence 2): one batched, cached or incremental
  computation agrees with the per-example or full computation within 1e-14 in float64 on the CPU.
  The EBT's optimized generation is compared with its full recomputation per thinking step within
  1e-14, and over the evaluated 4 steps within 1e-12, with identical drawn characters and own
  scores; the autoregressive sampler with and without its key-value cache draws identical
  characters, and its scores agree within 1e-14.
- docs/questions.md gets a section on the limitations of v1.1.
- The list-fixing pilot runs after tuning, on each family's tuned configuration, at the smallest
  compute mark; the texts of the hypotheses and decision rules are fixed before tuning (decided
  27 November 2026; docs/design.md section 4.9, item 28). The pilot computes its pooled outputs
  itself and records both the code fingerprint of `text8_pilot` and the SHA-256 of `text8_pilot.py`.
- Item 20 (decided 28 November 2026): the W1 checks are exact in float64 on the CPU and run
  again on MPS in float32 within a stated tolerance, under the pytest marker `w1`.
- Item 26 (decided 28 November 2026): the worked example is one evaluation step of the S2 text
  loop, exactly as configured, on a three-symbol quadratic energy. It is published in
  docs/method.md section 5.3, and its test reads its numbers from there.
- Decided 28 November 2026 (docs/design.md section 4.9, items 7, 16 and 28):
  - the pilot's run set is every family with every pilot seed, refusing `--models` and
    `--seeds`; an invocation runs any part of it, and `pilot.json` and the archive wait for the
    whole set; the pilot's runs are named by an index in status lines, and no line names a
    diverged one;
  - the warm-up floor is exact, the ceiling is taken at the smallest of the marks fixed with W
    (the marks and the scoring mark), W5 trains at the common W, and the robustness warm-ups are
    checked before any run; marks fixed after W must be compatible with it;
  - each trial axis declares its spacing, which the edge rule extrapolates by, and a family
    whose every trial diverged gets no choice;
  - C6's timing temperature is a field recorded in every timing's conditions, and C3 selects by
    the sampler's own score.
- Decided 29 November 2026 (owner; docs/design.md section 4.9, items 1, 8, 9, 17, 19, 25 and 29
  to 31), the hypotheses and decision rules, written into the rule configuration
  `src/equipoise/protocol/text8_report.toml`:
  - hypotheses are two-sided; the comparison set is the EBT against the autoregressive model;
    each comparison is read by superiority (Welch with Holm) and by equivalence (TOST at ± the
    floor with Holm) on the same data, with five outcomes after [Lakens 2017] Figure 1 and
    [Lakens], the first split by the minimum effect; a verdict at a mark not converged is
    conditional; the seeds follow C1's power, every other question reports its achieved power
    ([ICH E9] section 3.5); the minimum effect uses the pilot's standard deviation only where
    the pilot measures the same quantity;
  - C1's primary metric is the test BPC, one comparison per mark, with the sample-quality
    profile a secondary family; C2's statistic is the normalized area of quality over log
    inference FLOPs per character over the range common to both families, after the area under
    the learning curve of [AutoDL]; C3 is judged by the character n-gram model; C4 at the
    largest mark; C5's primary statistic is the interaction contrast; C6 compares the medians at batch 1 and the largest
    batch, the 90th percentiles a secondary family; C7's statistic is the learning-rate
    sensitivity of [Wortsman], a diverged run contributing the loss at initialization, with a
    non-finite loss as the divergence rule;
  - W2 tests the paper's 29% claim as the percent perplexity improvement on the
    out-of-distribution text, and item 25 as the gain from thinking out of distribution minus
    that on the test split; W3 to W5 are one-sample tests per family, each its own Holm family;
    W6 is answered by v1.0's regression task and C6's time to first character; the warm-up
    robustness, item 10's sweep and item 25's step counts are descriptive. Still open: the
    machine-time cap, C7's seeds, the judge's n-gram order, and what follows
    from the marks (item 5), the W5 components (item 21) and the sample size (item 12).
  - Item 1 closed the same day (owner): W2 (a)'s floor is the BPC floor carried to perplexity,
    1 − 2^(−0.01) ≈ 0.0069; C1's sample-quality profile takes its minimum effect from the pilot's
    same divergences.
  - Then revised (owner, 2026-11-29): C5 pairs a seed's 1M and 90M runs within its family and
    compares the families' per-seed differences by Welch's test, with TOST at ± 0.01; W4's floor
    is C3's rule; W5's achieved power is planned at √2 σ; a C7 seed whose every run diverged has
    no sensitivity; `pilot_metrics` and `pilot_knob` are fixed, and the pilot refuses a
    minimum-effect source it does not measure; every section that compares carries the
    not-converged note, and each comparison at a mark of `final` a conditional flag, computed
    once δ and the window are fixed (item 18), from the validation curve each `final` record now
    holds.
- Item 8, fixed 29 November 2026 (owner; docs/design.md section 4.9) on the list-fixing
  measurement M12 (`python -m tools.v11_budget metric-choice`,
  results/v1.1-stage1/2026-11-29/metric_choice.json and .md): the n-gram divergence at n = 8, the
  largest n at which held-out text stays below 0.5 (0.405); held-out rows that are random
  non-overlapping windows of the test split for the confirmatory stages and of the validation
  split for the pilot, as many and as long as the samples, from a declared seed; the floor's
  held-out term between two disjoint sets of such windows; the NCD with xz (LZMA2, level 9,
  64 MiB), samples and windows each joined by "\n"; the judge's n-gram order 11, chosen on the
  validation split among 2 to 11; calibration with 15 bins. The sample size and length, and so
  the count of held-out rows and the divergence floor's inputs, stay open with item 12.
- The divergence floor's rule (b), revised 29 November 2026 (owner, before the pilot;
  docs/design.md section 4.5): twice the standard deviation, over at least 10 repeated disjoint
  draws of the samples' size, of the divergence between two disjoint held-out sets, in place of
  twice that divergence, which is the plug-in estimate's bias (0.73 at n = 8 and 1.84 for the
  NCD, against a real-text-to-order-5 difference of about 0.04) and cancels between families.
  Rule (a) revised the same day: the gap between the floor model and held-out text is measured
  from held-out text, D(floor-model samples, reference) − D(held-out windows, reference), every
  set of the samples' size, and a negative gap is refused. M12 computes both terms, the gap and
  rule (b)'s standard deviation at the configured sample size; at 5000 × 256 the floors are
  0.0038 at n = 8 and 0.0022 for the NCD. They stay open until item 12. The `metric-choice`
  record carries the fingerprint of the code that wrote it and is recomputed whole by newer code
  (docs/reproducing.md).
- Item 13, fixed 1 December 2026 (owner; docs/design.md section 4.9, item 13): each family's own
  score of a candidate is the mean over its scored positions, the practice of best-of-N
  selection by a model's own likelihood ([Codex] §3.3, [Kang] §3.2; a summed score is biased
  towards short outputs, [Murray-Chiang]). One rule, implemented once
  (`inference/sampling.sequence_cost`): C3 chooses by it, and so does the autoregressive
  sampler's best-of-N knob, which summed before; the protocol field `score_reduction` is
  removed, so no protocol value can disagree with the code. Every candidate either compares has
  the same length, so the mean and the sum choose the same candidate and no output changes. The
  EBT's per-position score is unchanged.
- Item 24, fixed 1 December 2026 (owner; docs/design.md section 4.9, item 24): the
  fill-in-the-middle variant of C8 trains in v1.2, with MDLM and FLM, not in v1.1; the
  fill-in-the-middle transform is built in v1.2 with the code that trains it. Its mode and rate
  are open in the v1.2 list, fixed with the other v1.2 training recipes.
- Item 27, fixed 1 December 2026 (owner; docs/design.md section 4.9): the primary evaluation of
  the text EBT stays without Langevin noise (σ = 0, docs/method.md D12), deterministic and
  comparable with v1.0, as training-time noise such as dropout is switched off at evaluation
  [Srivastava]. Beside it, a descriptive comparison with the authors' validation setting σ = 3:
  test BPC at 4 steps on the EBT's final checkpoints at the largest mark, every confirmatory
  seed of C1, the noise placed as in training at every step, one noise draw per seed from a
  declared rule; reported as the per-seed differences, their mean and spread, outside C1's
  verdict and every Holm family; its cost counted with M1b. σ = 3 as the primary evaluation is
  rejected: it would make C1's BPC random and compare a deterministic autoregressive model
  with a stochastic EBT.

### Package and command line

- The Python package is `equipoise` (`src/equipoise`), so that the project is not named after one
  of the families it compares; modules and model names of one family keep that family's name.
  The tag v1.0 and the Zenodo record keep the name `ebt`; the committed v1.0 result files keep
  the key `ebt` in their `environment` field, and new result files use `equipoise`. The rename
  changes every code fingerprint.
- Nine layers, from the bottom: infrastructure (`runtime`, the version, the fingerprint, result
  files, `statistics`, configuration and checkpoints), `data`, `compute`, `energy`, `models`,
  `training`, `inference` and `metrics`, `tasks`, `experiments`, and `tools`. A module imports
  only from its own layer and those below; within layer 6, `training` and `metrics` may import
  `inference`, which imports neither. A test checks every import, counts the task modules loaded
  by name, and lists every violation (docs/method.md, Code structure).
- The code version is held in `src/equipoise/version.py` only, read by `pyproject.toml` and left
  out of every code fingerprint, so that raising it makes no result stale. Until the release of
  v1.1 it is the PEP 440 development release 0.2.0.dev0, so that runs made before the release do
  not record v1.0's 0.1.0; it becomes 0.2.0 at the release.
- One command line and one path rule for every experiment (`experiments/cli.py`): `--tier`,
  `--device`, `--output`, `--checkpoints`, `--data`, `--reuse-stale`, `--replace-other-code`,
  `--seeds` and `--models`. Paths are relative to the working directory, which must be the
  repository root; a command started elsewhere stops before it reads or writes anything. The
  checkpoints follow `--output` unless `--checkpoints` is given, and no path is derived from the
  location of the source files.
- No run replaces a final result file, a `search.json` or a G3, G4 or G5 `summary.json` written
  by other code, such as the published v1.0 files, with or without `--reuse-stale`: the run stops
  before any work and lists them, unless `--replace-other-code` is given (docs/reproducing.md).
  The checks of a stage run before any of its work, in one function shared by every training
  experiment (`runner.check_stage`): with the stage `all` the final result files are checked
  before the first search call, and G5 checks every MNIST noise level before it evaluates any.
- Files are written atomically through one function (`runtime/files.py`: a temporary file of the
  same directory, flushed, synced with `F_FULLFSYNC` on macOS, then renamed), including result
  files and checkpoints; the checkpoint bytes are those of v1.0.
- The seeds of training runs and of checkpoint evaluations are derived by one function, with the
  values of v1.0.
- Modules moved since v1.0, unchanged in what they compute: `ebt.core` became `equipoise.energy`,
  except `core/cost.py`, now `compute/cost.py`, and `core/analytic.py`, now the test helper
  `tests/analytic.py`; `training/batch.py` became `data/batch.py`. `data/standardization.py` is
  new.

### Data

- text8 (`tasks/text8.py`, `python -m tools.download_text8`): the size and SHA-256 of
  `text8.zip`, and the length, the 27 symbols, the absence of two consecutive spaces and the
  SHA-256 of the extracted file, are checked; a file with another checksum is refused and named,
  and a checked file is not fetched again. The split is the first 90 000 000 characters for
  training, the next 5 000 000 for validation and the last 5 000 000 for test, with the
  evaluation windows of the v1.0 text task at context 256. The C5 subsets are nested prefixes of
  the training split. The out-of-distribution text is the Pride and Prejudice novel of v1.0,
  mapped onto the 27 symbols by the rules of the script that made text8 (docs/method.md
  section 21).
- Every data file is checked by one SHA-256 function (`data/checksum.py`). The text8 training
  windows are cut from the token tape when a batch is drawn (`TokenWindows`).

### FLOP accounting

- `compute/flops.py` (docs/method.md section 22): the executed matrix-product FLOPs of the
  autoregressive model and the text EBT per kind of step, per run and per compute mark, for S2,
  S1 and full unroll with and without the energy-scaled step, and of generation and own score
  for each sampler (docs/method.md section 25.7). Every analytic count equals the count of
  `torch.utils.flop_counter.FlopCounterMode` exactly at every size tested. A setting without a
  count raises an error, and the run count requires the objective. The family adapters choose
  each family's functions.

### Training engine

- `training/engine.py` (docs/method.md section 23): one optimizer step over K micro-batches,
  shared with the v1.0 loop, with every random draw of the EBT made once per optimizer step for
  the whole effective batch, so that K micro-batches give the gradient of one batch up to
  rounding (the authors' code draws per device and micro-batch, docs/method.md D15); warm-up in
  optimizer steps, then a constant rate, and at each compute mark a 1-sqrt cool-down branch in
  training FLOPs; budget boundaries that no step exceeds, a step landing exactly on a mark being
  taken; the warm-up checked before training, at the largest step cost, against the trunk point
  of the first mark, (1 − c) times its FLOPs, where the first cool-down branch starts
  (`engine.check_warmup_fits`, docs/method.md section 23.2; corrected 1 December 2026, this entry
  said "against the branch length"); `ReplayConfig.for_batch`, the v1.1 replay capacity of three optimizer steps of fresh
  rows (docs/method.md D17), the default `ReplayConfig()` keeping the 192 rows of v1.0.
- Resumable state written atomically at an interval, at every mark and at a stop, with the log
  synced first; a resume is refused for another code fingerprint, torch version or data checksum,
  and for a run record that differs from the log's first line, each differing field named. One
  process trains a run directory at a time (`run.lock`), and the files of the directory are read
  under that lock. A non-finite loss, energy or gradient norm stops the run before the parameters
  change, with a divergence record (the step not taken and the FLOPs before it), `diverged.json`
  and `RunDivergedError`, as does a non-finite candidate gradient met by the thinking loop and a
  non-finite validation loss, which never reaches the log; a diverged run is not resumed. A new run
  is refused in a directory that holds a log without a resumable state (a run stopped before its
  first resumable checkpoint), and a resume of such a directory says what to do. On the CPU a
  resumed run equals the uninterrupted run bit for bit; the MPS difference is measured and bounded
  in docs/numerics.md.
- A JSON-lines log with one record type per line kind, every field always present; the "not
  converged" rule with δ and its window as parameters (docs/design.md section 4.9, item 18).

### Sampling and inference

- A family adapter for the autoregressive model and the EBT (`tasks/families.py`, docs/method.md
  section 25.1): construction, FLOPs, float64 log-probabilities and BPC at a given step count
  (4 by default; other counts for the secondary sweep), sampler and own score. An EBT whose
  evaluated inference has a step count other than 4 is refused when it is built, so its primary C1
  value and its own score are computed at 4 steps. `text_lm` builds
  its models through the adapters with the parameters of v1.0.
- Samplers with each family's knob, best-of-N for the autoregressive model and thinking steps for
  the EBT, in two steps, one code path for every family: generation, and the own score of the
  finished sequence (`inference/sampling.py`). `categorical_draw` is the float64 draw on the CPU,
  which the v1.0 generation calls at temperature 1 with unchanged samples.
- The key-value cache of the autoregressive model, and the EBT's cached observed stream with
  thinking on the newest prediction (`inference/kv_cache.py`, docs/method.md section 25.6); the
  full recomputation stays as the EBT's reference path.
- Entropy matching with common random numbers and a bisection that reports a non-monotone
  entropy (`inference/temperature.py`); one best-of-N choice (`inference/best_of_n.py`), which
  the G4 summary, renamed `best_of_n_summary`, calls with the numbers and keys of v1.0; one
  log-probability and negative log-likelihood helper (`inference/likelihood.py`).

### Metrics

- `metrics/` (docs/method.md section 26): BPC over the evaluation blocks with its kind (exact or
  upper bound) in every record; a character n-gram floor with interpolated Kneser-Ney smoothing
  and the order chosen on validation data; the Jensen-Shannon n-gram divergence and the
  normalized compression distance, which refuses strings longer than the compressor's window;
  compressors with their windows and the compression ratio (gzip at level 9); expected
  calibration error; distinct-n, self-BLEU and duplication; memorization of 20-character spans
  against a hash index confirmed character by character; C3 selection by the family's own score;
  latency and throughput of generation, the own score timed apart, and memory snapshots, with
  their conditions. Every open parameter is a required argument.
- The BPC functions of `tasks/text.py`, `training/evaluation.py` (now `inference/evaluation.py`)
  and `selection_fraction` (now in `metrics/selection.py`, which the G4 summary calls) keep the
  v1.0 numbers.

### Statistics

- `statistics.py` becomes the package `statistics/` (docs/method.md sections 24.3 to 24.5), with
  the v1.0 functions unchanged and importable as before: Student's t at real degrees of freedom
  from the regularized incomplete beta function; Welch's test, its interval and the Bonferroni
  interval; Holm's correction; two one-sided tests; the blinded pooled standard deviation without
  family labels; the noncentral t distribution by the series of algorithm AS 243, summed outward
  from the mode of its Poisson weights so that no weight underflows (the power is 1 only where a
  bound in the degrees of freedom proves it), power under equal variances
  and equal sizes, the detectable effect, the seeds for a power with a cap and the paired
  break-even correlation; the practical floors with their scale and `minimum_effect`, which
  refuses a floor and a standard deviation on different scales. Every result is a typed record.
  The tests reproduce the tables of docs/method.md section 24 and reference values computed once
  with scipy.
- `statistics/contrast.py` (29 November 2026): the linear contrast of independent groups with
  Satterthwaite degrees of freedom, its interval, TOST and power, used as the one-sample test;
  `statistics/summaries.py`: C2's normalized area over log FLOPs, C7's
  learning-rate sensitivity and W2's perplexity improvement, each tested on hand-computed cases.
  The report keeps Welch's test for two groups.

### Protocol runners

- Three entry modules (docs/method.md section 23.7), as v1.0 splits training from evaluation:
  `experiments/text8_lm.py` (the training stages `tune`, `final`, `warmup-robustness`, `c5`,
  `c7`, `w5`), `experiments/text8_pilot.py` (the `pilot`) and `experiments/text8_eval.py` (the
  evaluation stages). The checkpoints and tuned choices carry the fingerprint of `text8_lm`,
  which covers training code only; the evaluation and the pilot check them against it and record
  their own, so a change of the evaluation code makes only the evaluation records stale. The
  values a stage needs are in two configurations, training and evaluation (below), whose full
  tier is read from protocol data files; on the full tier every value still open in
  docs/design.md section 4.9 is open, and a stage that needs one stops before any work, naming
  every such field. The fast tier runs every stage on the CPU on the first
  100 000 characters of text8, or in the tests on a seeded synthetic text of the 27 symbols.
- `cli.add_stage` takes the stages as a parameter (the v1.0 experiments keep search, final and
  all); `--max-hours` stops a stage at a resumable point and the same command continues it, to the
  same result on the CPU as one uninterrupted run. `--corpus` is not added: it served only the
  Tiny Shakespeare spread measurement, which the text8 pilot replaced.
- Seeds in three disjoint, declared ranges (`experiments/seeds_v11.py`): confirmatory 0 to 499,
  tuning 500 to 599, pilot 900 to 999, checked by every stage before any work.
- The warm-up rule of item 7 in code (`training/warmup.py`): W ≥ 2 / (1 − β2); W at most 20% of
  the EBT's fewest optimizer steps at the smallest mark; W equal to the floor above that ceiling
  stands and is recorded in the run record; the robustness runs at W / 2 and 2 W are exempt and
  say so. `engine.step_cost_bound` gives the EBT's largest step cost to both families.
- Tuning with an equal trial budget asserted in code, each family's trial space declared through
  its adapter (`trial_axes`, `trial_space`), the edge rule from the reserve inside the total, and
  the choice by validation BPC.
- The pilot: training and validation splits only (`tasks/text8.py: TrainingSplits`,
  `load_training_splits`), its runs in a working directory outside the repository, its pooled
  outputs (blinded pooled standard deviation per metric, the late-curve noise of
  `training/convergence.py: late_curve_noise`, the pooled quality-entropy curves) in `pilot.json`,
  and a deterministic tar archive of each run's log and result record whose SHA-256 is recorded.
- Typed v1.1 records with every field always present (`experiments/records_v11.py`); the run
  record of the engine gains `warmup_floor_over_ceiling` and `warmup_exempt`. The engine's
  progress hook (`RunSetup.progress`) receives the step, the training FLOPs and the wall-clock
  time only, and every stage's status lines show nothing else.
- `FamilyAdapter.evaluation_flops`, the FLOPs of the log-probabilities of evaluation windows;
  `training/optimizer.py: adamw`, the optimizer of both loops with β2 as a parameter
  (`build_optimizer` of v1.0 calls it with the same values); `compute/cost.py:
  non_embedding_parameter_count`, N of [Kaplan] section 2.1 with each family's vocabulary maps
  declared by its adapter (`FamilyAdapter.embedding_parameters`).
- Every training stage checks, once per protocol and before any work, that both families' total
  parameters are within 5% of each other (docs/design.md section 4.1), and records both counts,
  total and non-embedding. A diverged confirmatory run leaves a typed `DivergedRun` record where
  its results would be, with the marks it reached, and a stage's record listing includes it.
- The stages `c5` (the prefix of the whole training split read from `final`, not retrained),
  `c7` (a divergence is a result) and `w5` (components with the same run budget for every family,
  `experiments/ablations.py`); the evaluation stages `c2` (C2 and W3: the temperature at the
  entropy target, the quality-entropy curve, the n-gram divergence and the NCD, the samples with
  their SHA-256), `c3` (C3 and W4: the own score alone chooses before the judge evaluates; the own
  score timed apart), `c4`, `c6` (the generation alone timed, after `c2`), `t25` (the EBT at 1, 2
  and 4 steps) and `step-sweep`. They read cooled-down `final` checkpoints only, of confirmatory
  seeds and the current code, are atomic per item, and honour `--max-hours` between items. The
  pilot computes the NCD as well as the n-gram divergence (`experiments/sample_quality.py`). The
  σ = 3 comparison of item 27 is built later as the stage `t27`, with the rule fixed on
  1 December 2026.
- Two configurations (28 November 2026): the training configuration
  (`experiments/protocol_config.py`) and the evaluation configuration
  (`experiments/evaluation_config.py`: the evaluation stages and the pilot's seeds and metrics),
  which only `text8_eval` and `text8_pilot` import. The samplers moved out of the family adapters
  into `tasks/sampling_adapters.py`, the memory snapshot into `runtime/memory.py`, and the S2
  constants of `text_lm` into `config.py` with the same values, so that the fingerprint of
  `text8_lm` covers no sampling, latency timing, evaluation value or v1.0 module; a test asserts
  the list of excluded files.
- A finished run is never reused unchecked (`engine.train_or_continue`, `finished_outcome`): a
  run directory holding a finished run of other code, torch version, data or run settings stops
  the stage, naming the directory; `--replace-other-code` does not re-stamp it.
- A checkpoint that an evaluation stage cannot read because its `final` run diverged gets a typed
  `EvaluationExcluded` record and is skipped; the marks reached before are evaluated.
- C3 takes the own score from the sampler (`Sampler.own_score`, on the model's device; for the
  autoregressive model the negative log-likelihood of the generation) and selects with
  `metrics.selection.self_selection`; the family adapters have no score of their own. Its knob is
  a field (`c3_knob`, item 12), and an n-gram judge with a discount of 0 above order 1 is refused
  before any work. The temperature search of C2 and of the pilot bisects between the neighbouring
  grid points that bracket the target (`inference/temperature.py: temperature_on_curve`), so the
  separate bracket field is gone.
- The pilot: the working directory is also refused inside the `--output` results directory, and
  is compared as a file (`os.path.samefile`); every late-curve window is checked before any
  training; `pilot.json` goes to `results/v1.1-stage1/<date>/<tier>/` and records the pilot seeds
  and families, without the constant warning (which stays on the console).
- Records: `C7Result.bpc_label`, `RobustnessResult.common_warmup_steps`, the W5 override in the
  run record's configuration; c5 checks every family's `final` records before it copies any.
- Code and data apart (28 November 2026): the full tier's values are versioned protocol data
  files, `src/equipoise/protocol/text8_training.toml` and `text8_evaluation.toml`, read by
  `experiments/protocol_files.py`; the dataclasses, `Open` and the checks stay in code, and the
  fast tier's test values too. The code fingerprint covers code only. Every v1.1 record carries
  the protocol values it depends on and the SHA-256 of each protocol data file (for traceability
  only), and every run record the values each engine run reads. A tuned choice carries the values
  tuning used and none fixed after it, so filling the later seeds or the C5, C7 or W5 values leaves
  it current; the pilot and every stage after `tune` refuse a choice made with another value,
  naming the field, as `c5` and the evaluation stages do for the records of `final`, `c6` for
  those of `c2` and the pilot for its own runs. A stage's own records of other values are replaced
  only with `--replace-other-code`.
- The common W after tuning (docs/design.md section 4.9, item 7, 28 November 2026): it is decided
  over the marks and the scoring mark only, recorded with its ceiling and those marks in each
  `TuningChoice`, and checked unchanged by every later stage; a C5, C7 or W5 mark below the
  smallest mark W admits (`training/warmup.py: smallest_admissible_mark`) is refused before any
  work. W5 checks before any run that W fits each component's EBT step cost.
- The pilot's console: no line names a diverged run; each invocation ends with "pilot: k of n
  runs done, d diverged", and each run record says whether it diverged.
- `text8_eval` and `text8_pilot` refuse training and evaluation configurations of two tiers; C3's
  own-score timing has its own warm-up field (`own_score_warmup_calls`); `InitialFn` is defined
  once (`inference/likelihood.py`), and the sample metrics with their dispatch once
  (`experiments/sample_quality.py`).
- The synthetic fast text of the tests, used where `data/text8` is absent, draws its words with
  Zipf weights from a lexicon of skewed letter frequencies, so that it has rare character pairs
  and C3's 2-gram judge a positive discount; `EQUIPOISE_SYNTHETIC_TEXT8=1` uses it even where the
  data are present.

### Report tools and the Stage 1 measurements (28 November 2026)

- `tools/text8_report.py`: the v1.1 report of C1 to C7, W2 to W5, item 25, item 10's sweep and
  the warm-up robustness, each a section with its own Holm family (docs/method.md section 24.6):
  Welch differences, Bonferroni intervals at 1 − 0.05 / m, Holm over the m superiority and,
  separately, the m TOST p-values, the minimum effect, the detectable effect, the achieved power
  and the seeds for 80% power; C1 for both candidate primary metrics; every diverged run and
  excluded checkpoint counted and shown; the C1 sensitivity to the FLOP rule (the multipliers,
  D.5 and "replayed rows not counted", `tools/flop_sensitivity.py`). Records of mixed stamps are
  refused (`records_v11.check_stamps`), and so is a pilot.json inside the sealed directory. The
  output is byte-identical for the same records.
- The rule configuration `src/equipoise/protocol/text8_report.toml`
  (`experiments/report_config.py`), open at the full tier: verdicts come only from its tables,
  read by generic code (`tools/verdicts.py`).
- `statistics/sensitivity.py`: `log_flop_interpolation` (linear in log FLOPs between
  neighbouring cooled-down endpoints, None outside them) and `tipping_point` (bisection in log
  multiplier between the bracketing grid multipliers).
- `MarkResult` gains `flops_without_replay` and `replayed_characters`, counted by the engine.
- `tools/c2_figure.py` (the quality-entropy curves with the held-out target's interquartile band,
  quality against generation FLOPs with the uncached line), `tools/pilot.py` (pilot.md from
  pilot.json, never the archive).
- `tools/v11_budget/`: the Stage 1 measurements M1, M1b, M5, M6 with M7, M8 and M11, each
  resumable by setting under `--max-hours`, an out of memory recorded as a result, every
  invocation recorded in command.json with the code fingerprint of the tool
  (`tools/tool_fingerprint.py`, which changes no experiment's fingerprint); the v1.0 measurement
  helpers moved into `tools/measurement.py`. `tests/test_published_reports.py` regenerates the
  v1.1 reports and checks the recorded measurements for schema and stamp.
- Before the first measurement (28 November 2026): M1's processes and M6's run with the v1.0 MPS
  memory limits, set together; each subcommand is stamped with its own module's code
  fingerprint; M1b prices both families at common compute marks, the EBT at the micro-batch
  where every step count fits, C2 and C3 at their generation batch and C3 with the EBT's own
  score; records are written whole, no measurement process outlives the tool, and every
  experiment's code fingerprint is recorded as test data.
- Report corrections (28 November 2026):
  - the D.5 convention of the C1 sensitivity is the literal 20N × k per observed token per
    training call of k steps, replayed rows included (docs/method.md sections 22.4 and 22.5,
    design.md item 4), the thinking tokens following exactly from each record's FLOPs;
  - every cooled-down endpoint is positioned at its nominal mark, so the multiplier 1 reproduces
    C1 exactly; the report prints the largest shortfall of an endpoint below its mark;
  - an undefined conclusion stops the tipping-point search, which the report states as
    "measured only up to"; a verdict and a tipping point need the question's comparisons,
    minimum-effect sources and verdict table fixed and the comparison's floor and minimum effect
    known;
  - the comparisons are enumerated from the tier's protocol, never from the records present, and
    a comparison without data stays in m; within-family comparisons count excluded seeds;
  - the `w5` stage trains an unablated reference per family and seed inside the equal budget,
    and W5 compares each component with it (the code fingerprint of `text8_lm` changes);
  - records mixing data or protocol files, or of other values than the tier's, are refused
    (`tools/report_records.py`); the C2 figures average over the seeds of one mark, never
    across marks.
- Before the first Stage 1 unit (29 November 2026):
  - every section of the report keeps a comparison whose protocol value has no record; a stage
    with a declared seed without any record is incomplete, its seeds shown as missing and its
    comparisons without a verdict; one data SHA-256 across every experiment's records;
  - docs/method.md section 22.4 gives D.5 over this project's count in absolute FLOPs (1.38 to
    2.11 at the M1 sizes);
  - no measuring process outlives its tool, whatever signal ends the tool (SIGKILL included);
    latency measures in a child started with the MPS limits, and a resume of measure with other
    limits is refused;
  - M1 times the evaluation once per size and micro-batch; M7 measures at the sample lengths 64
    and 256, and M1b prices C2, C3 and C6 at their own lengths, with `--c3-knob` and `--steps`
    a subset of the measured k;
  - the code fingerprints of `text_lm`, `inference_text` and `inference_g5` differ from v1.0's
    since `InitialFn` moved to `inference/likelihood.py` (27 November 2026), a refactor with no
    effect on any result; the reference test guards the v1.0 numbers;
  - docs/reproducing.md gives the first unit's chained command.
- The report follows the rules of 29 November 2026 (docs/method.md section 24.6): one section per
  Holm family, so C1's profile, C5's per-prefix differences, C6's 90th percentiles and each
  family's W3, W4 and W5 are sections of their own; one-sample comparisons;
  item 25, item 10's sweep and the warm-up robustness descriptive. The `c7` stage records ℓ0,
  each family's model at each seed as initialized, evaluated once (`C7Initial`).
- M12 (`tools/v11_budget/metric_choice.py`, 29 November 2026): the evidence for item 8, with the
  repository's own metrics; `metrics/ngram.py` splits `choose_order` into `score_order` (BPC,
  memory, build time) and `best_order`, its choice unchanged; `experiments/sample_quality.py:
  reference_windows` draws the held-out windows of the stages, the pilot and M12.
- The timing units (30 November 2026; docs/reproducing.md, "The timing units"):
  - the first unit's M1, M6 and M7 timings are discarded: a repeat of M1 after a reboot was
    faster at all 26 settings it reached (median ratio 0.81, from 0.63 to 0.98). Their records
    left `results/v1.1-stage1/2026-11-29/`, whose `measure` and `latency` invocations are marked
    discarded by the new `python -m tools.v11_budget discard`; M5 and M12 stay there, and the
    timings start again in `results/v1.1-stage1/2026-11-30/`;
  - every measured child reads /dev/null as its standard input: the repeat's child had died at
    start on the standard input of a closed terminal. Under `nohup` the tools keep SIGHUP
    ignored, so that closing the terminal leaves a unit running;
  - `measure` and `latency` wait before their first setting for the 1-minute load average to
    fall to `--settle-load` (2.0), for at most `--settle-minutes` (30), and record the wait in
    `command.json`;
  - every timing unit starts after a reboot; the first runs M1 twice, the second run outside the
    repository, and `python -m tools.v11_budget compare-m1 A B` tells whether every setting's
    medians agree within 10%.
- The timings of the unit of 30 November, discarded (1 December 2026; docs/reproducing.md, "The
  timing units"):
  - its M1 failed the repeatability rule: 4 settings outside 10% (ratios 0.866 to 0.909), where
    the first run's 1-minute load was about 2.5 and the repeat's 0.5 to 1.3. The settle threshold
    of 3.0 had come from a load measured while the machine was in use; it is now 1.5, the
    default of `--settle-load`, above the idle load after a reboot (0.5 to 1.3) and below the
    loads at which the runs disagreed;
  - its M6 and M7 records are discarded too, though their load did not distort them: they were
    measured by code changed the same day (the autoregressive knob's choice, item 13; the settle
    default), and no measurement is kept that was made by code it was decided to change;
  - the records left `results/v1.1-stage1/2026-11-30/`, whose `measure` and `latency`
    invocations are marked discarded; M1, M6 and M7 start again from scratch in that directory.
- Timings in a stated thermal steady state (2 December 2026; docs/method.md section 26.10,
  docs/reproducing.md, "The timing units"):
  - the unit of 2 December is not used: its two M1 runs agreed within 10% at every setting but one
    (512 × 8, context 256, micro-batch 32, the autoregressive model, 1.104), and the macOS log
    showed the thermal pressure level heavy from about 7 minutes after M1 began, with the heavy
    settings 7% slower in the second run (median 1.071 over 8 settings) and the light ones
    unchanged (1.000 over 35). M1's records and the M6 and M7 records, measured by the procedure
    changed the same day, left `results/v1.1-stage1/2026-11-30/`, whose `measure` and `latency`
    invocations are marked discarded; M1, M6 and M7 start again from scratch there;
  - `tools/measurement.py: thermal_pressure` reads the thermal pressure level (0 nominal to 4
    sleeping) without elevated rights, from the Darwin notification
    `com.apple.system.thermalpressurelevel` through libSystem's notify(3), as Bazel does; null with
    the reason where it cannot be read. Every timed setting of `measure` and `latency` records it
    at its start and end in its conditions;
  - `tools/measurement.py: steady_state`, shared by M1 and M6/M7: before its timed calls, a setting
    runs its own workload until the coefficient of variation of its last 10 iterations is below
    0.02, for at most 30 (Georges et al. 2007, section 4.2; k = 10 and 0.02 from their section
    6.2.2, "following Section 4.2"; the cap of 30 is this project's, after the 30 iterations per
    invocation of their section 6.1), and records the iterations, the final
    coefficient of variation and whether it was reached; a setting that does not reach it is
    measured all the same (Barrett et al. 2017). It replaces the fixed warm-ups (M1's 2 steps,
    M6's 10 calls, M7's 1 call; `--warmup` and `--generation-warmup` are gone, M1's evaluation
    keeps 2 warm-up calls as `--evaluation-warmup`);
  - each `measure` invocation starts with a heat soak (`tools/v11_budget/heat_soak.py`): the
    largest setting of the grid that fits in memory trains for at least 10 minutes and then until
    two consecutive 1-minute windows' medians differ by less than 1%, for at most 30 minutes (this
    project's conventions, anchored to the observed 7 minutes), its curve recorded in
    `command.json`; a dry run soaks for one window, recorded as dry;
  - the repeatability rule is unchanged; `compare-m1` also prints each run's thermal levels and
    steady-state flags. The schema of `hardware.jsonl`, `latency.jsonl` and `generation.jsonl`
    adds `steady_state` (and M1's `evaluation_warmup` replaces `warmup_steps`; M7 adds its
    per-batch `conditions`). No package file changed; no experiment fingerprint changes.
- Energy per character, item 23 fixed in part by option 3 (2 December 2026; docs/method.md
  section 26.11, docs/design.md section 4.9):
  - M9 done: without elevated rights `powermetrics` refuses, while the IOReport energy counters
    (through zeus-apple-silicon) and the power telemetry of the I/O registry
    (`ioreg -rw0 -c AppleSmartBattery`, PowerTelemetryData) can be read;
  - `tools/energy.py`: the chip's energy of a window by component (CPU, GPU, ANE, DRAM) from
    zeus-apple-silicon, the main source, and the system's energy of a window from the
    telemetry's accumulators (Δ AccumulatedSystemLoad / Δ SystemLoadAccumulatorCount times the
    window's seconds), the cross-check, with the battery state at both ends; a window in which
    the battery charged or discharged is marked invalid, and a source that cannot be read is
    null with the reason. The telemetry is published about once a minute;
  - `python -m tools.v11_budget energy-check D`, first in a timing unit: idle 5 min, load 10 min
    (the heat soak's workload), idle 5 min, per 30-s interval, with four checks reported as
    passed or failed (idle phases within 5%; GPU and system above idle under load; the system's
    power above idle at least the chip's within the resolution; no battery window); `--dry-run`
    30 s per phase. The item is closed after this check has passed;
  - zeus-apple-silicon 1.1.0 is the pinned optional extra `energy`. No module of the package or
    other tool imports the energy code: no code fingerprint of the existing tools changed.
- M5 and M12 rerun on the current code (2 December 2026): `tools/measurement.py`, changed for
  the thermal steady state, is in the fingerprint of every Stage 1 tool, so the `flops` and
  `metric-choice` records of `results/v1.1-stage1/2026-11-29/` had been made by code since
  changed. Their records left the directory, their invocations are marked discarded, and both
  were run again. Every result value is unchanged: the analytic count equals the measured one in
  all 48 M5 rows (`flops.jsonl` and `flops.md` byte-identical), D.5 over this project's count
  1.379 to 2.113 for the training calls, k = 2 to 4 (0.931 to 1.069 for the second-order rows at
  k = 1); M12's n-gram order 8 (held-out divergence 0.405 at 8, 0.521 at 9), the judge's
  order 11, the floor inputs and floors, and every divergence and repeat value are equal. Only
  the code fingerprint and M12's build and scoring times and memory differ.
- M1 accepted (3 December 2026) by the repeatability rule of 30 November 2026: the two M1 runs of
  the timing unit of 3 December, `results/v1.1-stage1/2026-11-30/` and its repeat outside the
  repository, measured 62 settings each, with the same 18 out of memory; the ratio of their
  forward-backward medians is 1.000 at the median, from 0.983 to 1.037, none outside 10%. Every
  setting of both runs reached its steady state (10 to 16 iterations), and the thermal pressure
  level at each setting's start and end was moderate or heavy in both runs, never nominal, so the
  light 128 × 4 settings at the start of the grid did not cool the machine below the soaked
  state. The heat soak (512 × 8, context 256, micro-batch 64, the autoregressive model) went from
  a median step of 1.972 s to 2.083 s, moderate at minute 4, heavy at minute 6, its plateau at
  minute 10.
- The energy check's chip power corrected (3 December 2026): `energy_check.phase_chip` took a
  phase's chip and GPU energy in mJ over its seconds and multiplied by 1000, but mJ per second is
  already mW, so both figures were 1000 times too large and `system_covers_chip` failed on them.
  With the correct units the first check's intervals give a chip of 14.09 W and a GPU of 11.62 W
  under load and 16 to 26 mW idle, a system of 6.17 and 6.23 W idle and 29.12 W under load, 22.92 W
  above idle against the chip's 14.07 W: all four checks pass. A new test computes a phase's power
  from known energies and seconds; the earlier tests gave `checks` phase means already in mW and
  never asserted the chip figures the subcommand computed. `discard` now takes `energy-check`
  (its record `energy_check.json`); the first check's record left
  `results/v1.1-stage1/2026-11-30/`, its invocation marked discarded, and the check runs again
  first in the next timing unit. Item 23 stays fixed in part until it passes. The code
  fingerprints of `measure`, `latency`, `flops` and `metric-choice` are unchanged.
- v1.1 prepared to run on an NVIDIA GPU (3 December 2026; docs/method.md sections 26.11 and
  26.12, docs/reproducing.md, "Running v1.1 on an NVIDIA GPU (RunPod)"). Stage 1 measured the
  Mac's GPU at about 1.0 to 1.4 TFLOP/s in strict float32; v1.1's training is planned on a rented
  RTX 4090, decided after a benchmark there. Nothing was measured on it yet:
  - one place selects and configures the device, `equipoise/runtime/device.py: select_device`,
    now with `cuda`. On CUDA it applies before any work deterministic algorithms (an operation
    without a deterministic implementation raises), `cudnn.benchmark = False`,
    `cudnn.deterministic = True`, CUBLAS_WORKSPACE_CONFIG=:4096:8, and strict float32 (matrix
    precision "highest", TF32 off for matrix products and for cuDNN, whose default allows it);
    `device_settings` records them with the GPU, the driver, the CUDA and cuDNN versions and the
    enforced power limit (`equipoise/runtime/nvml.py`, through nvidia-ml-py) in the `runtime`
    field of every v1.1 run record and in the conditions of every Stage 1 timing. No fallback: a
    missing backend or an unreadable NVML figure is an error or a null with its reason;
  - the v1.0 experiments keep `--device cpu` and `--device mps` only; the v1.1 text8 experiments
    and the Stage 1 measurements (`measure`, `latency`, `energy-check`) take `--device cuda`;
  - on CUDA the Stage 1 tools read the GPU's memory (`torch.cuda.max_memory_allocated`,
    `memory_reserved`; NVML in memory.json) and NVML's temperature, SM clock and clocks event
    reasons, thermal slowdown among them, at the start and end of every timed setting and every
    heat-soak window (`gpu_thermal`), in place of the MPS watermarks, macOS's free memory and the
    thermal pressure level, which run only on MPS (`tools/v11_budget/machine.py`); the heat soak
    and the per-setting steady state are unchanged. The schema check accepts these records and
    refuses a directory whose timings come from two platforms; `measure` refuses to resume a
    directory of the other platform;
  - energy on CUDA: the GPU's energy from NVML's cumulative counter through Zeus, never
    instantaneous power, null with the reason where the driver lacks the counter; the energy
    check runs idle, load and idle with it, and its checks that need the system's input energy
    report "not applicable on this platform";
  - M1b (`project`) takes M1 records from CUDA, never mixed with MPS records, and with
    `--dollars-per-hour` prices every stage and the whole schedule in hours and dollars, with
    each family's achieved TFLOP/s and without units of 7 hours, for a pod that runs around the
    clock; without it the projection is unchanged;
  - a pytest marker `cuda` (`tests/test_cuda.py`, and CUDA variants of the W1 and key-value cache
    checks), skipped without CUDA; the optional extra `cuda` (nvidia-ml-py 13.615.71, Zeus
    0.17.0) and `requirements-cuda.txt` (torch 2.15.0+cu132 and the pinned dependencies);
  - the code fingerprints of every experiment change through `runtime/device.py` (the v1.0 ones
    included; the reference test reran the fast tier against the v1.0 values) and those of
    every Stage 1 tool; M5 and M12 were therefore run again on the Mac.
- Provenance and the decisions of 3 December 2026 (owner):
  - one reuse check for every v1.1 stage (`records_v11.reusable`): a record is reused only when
    its code fingerprint, protocol values, data checksum, torch version, device type, GPU
    identity (name, driver, CUDA and cuDNN) and device settings, and the candidate its run
    trained with, all match; a record made on another platform or with another candidate is
    refused, never replaced silently. Every training record carries its candidate, and every
    record its runtime with the device's settings; `copy_final` compares the candidate;
  - a run is resumed or reused (`engine.RunProvenance`) only on the same device type, GPU and
    device settings as well: a run started on MPS never resumes on CUDA;
  - `pilot.json` records the training fingerprint of the tuned choices the pilot ran on and each
    family's candidate, and every stage that reads the test split compares both with the
    current choices; the evaluation stages check the pilot before they write anything;
  - on CUDA no work starts unless every setting reads back as configured;
  - the report accepts only records of the current code of their experiment module, evaluation
    records only of checkpoints of the current training code, and a pilot report only of it;
  - a seed with no record at a point of a comparison is excluded only where a diverged run or
    an excluded checkpoint explains it; otherwise the stage is incomplete and the section has no
    verdict; C5's comparisons at the whole training split are at a mark of `final` and fall
    under the not-converged rule (item 18);
  - C5's planned and achieved power use √2 σ, as W5 (Faul, Erdfelder, Lang & Buchner 2007,
    G*Power 3, Table 3, matched pairs; the upper bound at ρ = 0, since a seed's two runs share
    their initialization): stated power only, never a verdict;
  - item 10's secondary sweep is fixed at the step counts 1, 2, 3, 4, 8 and 16, descriptive only,
    with each count's inference FLOPs;
  - details of the report: C2's and W3's notes are kept beside the open divergence floors, which
    name item 12; the C3 floor refuses a negative or NaN effect; item 10's table names the
    evaluated step count from the protocol;
  - every evaluation record and timing carries its device's settings, a CUDA timing the GPU's
    thermal state at its start and end and a reset of the peak-memory statistics before it; the
    free memory is null with its reason outside macOS; NVML records the board-limit and
    reliability clock reasons, and requires CUDA_DEVICE_ORDER=PCI_BUS_ID on any machine with more
    than one GPU;
  - the EBT's likelihood and own score refuse Langevin noise, which no seeded generator would
    draw there, until the σ = 3 evaluation (item 27) passes its own; calibration counts on the
    CPU; the v1.0 step measurement takes the v1.0 devices only;
  - a Stage 1 directory never mixes two codes or two platforms: an invocation of either is
    refused before any work, and each invocation records its platform; `metric-choice` no
    longer recomputes a record of other code in place; on CUDA the settle wait waits for the GPU
    itself to be idle; cuBLAS's and cuDNN's allocation failures and PyTorch's OutOfMemoryError
    are out of memory, recorded with the message; the logs are local diagnostics, not records;
  - `latency --pricing` times every setting once, in a directory of its own, and M1b prices the
    evaluation from it and names every size it does not price;
  - the FLOP functions no stage used (`mark_flops`, `passes_flops`, `ebt_run_flops`,
    `FamilyAdapter.run_flops` and `unit_flops`) are removed; the tests check the counts the
    engine uses;
  - platform: v1.1's code moves to the GPU on the branch `v1.1-dev`; every record keeps its code
    fingerprint as its provenance, and the commit hash is logged beside the results;
  - the code fingerprints of every experiment and Stage 1 tool change; M5 and M12 were run again
    on the Mac: every result value unchanged (M5's 48 records and `flops.md` identical; in M12 only the code fingerprint and the judge's times and memory differ); the v1.0 reference test: every v1.0 value unchanged.
- The pod runs the commit continuous integration passed, and stricter Stage 1 checks (owner,
  1 January 2027):
  - continuous integration downloads text8 with the project's own tool, its checksums checked, so
    that the tests that need it run on Linux, and stops after 150 minutes (the suite took up to
    98 minutes in a Linux container with text8); the extracted file is cached between runs,
    keyed on the file that holds its SHA-256, and the same tool checks a cached file without
    downloading it, so that the gate does not depend on the download site at every run;
  - continuous integration has two jobs, `lint` (ruff at the version `requirements.txt` pins, no
    torch) and `tests`, one run per branch (a newer push cancels the older run), a manual
    trigger, and the text8 cache keyed on `hashFiles('src/equipoise/tasks/text8.py')`, as the
    Scientific Python Development Guide lays out ("GitHub Actions: Intro", GH101 and GH102); the
    reasons moved from the workflow's comments to docs/reproducing.md;
  - the runbook's pod takes the commit of a green push run on `v1.1-dev`, never of a
    pull-request run, which tests a merge commit, and its cost estimates give the Secure Cloud
    price ($0.89 per hour) beside the Community Cloud one;
  - the runbook's setup block checks out the exact commit of the green run, verifies it before
    installing anything, refuses a clone at another commit and can be run again on the same pod;
  - MPS tests: one stays only where it runs code that v1.0 runs on MPS. Removed: the resume check
    of the v1.1 training engine, and the MPS variants of the W1 flag checks that only read
    configuration values. Kept on MPS in W1: RMSNorm, the rotary positions, the block, the
    worked example and the seven S2 flag checks that run the model's or the loop's code (v1.0's
    text experiment trains the same S2 loop on MPS);
  - the energy check's rule is stated: a phase with any interval whose energy was not read has no
    mean power, so `load_above_idle` fails; incomplete energy data stops the check and is never
    averaged over (before 31 December 2026 unread intervals were left out of the mean);
  - `energy-check --device cpu` never reads a GPU's counter: its figures are null with the reason;
    before, on a machine with a GPU, it read GPU 0's;
  - the energy check reads NVML's energy counter only at the two ends of the load phase and polls
    only the power between them; before, it read the counter every 0.1 s (every 5 ms for the first
    5 s), which makes the counter lose energy on a consumer GPU, and it failed on an RTX 4090
    (driver 595.112.13) with a ratio of the counter to the integrated power of 0.849 (dry run)
    and 0.894 (full check). Probes of 60 s on the same GPU: 0.8922 with the counter read every
    0.1 s, the same against three NVML power readings; 0.9997 with the counter read at the ends
    and the power every 0.1 s; 1.0003 with the power every 1 s. arXiv:2612.41490, citing Dauner et
    al.: "On the RTX 4090 the counter's increment falls below integrated NVML power by 95.4% at
    0.5 ms, 75.6% at 10 ms, 13.3% at 100 ms and 1.6% at 1 s"; and "With no other reader, the
    increment of the NVML energy counter and the integral of GetPowerUsage agree within 0.1% over
    60 s windows". The counter's update period, which took the fast polls, is no longer measured or
    recorded (docs/method.md section 26.11);
  - TRITON_DEFAULT_FP_FUSION=1 is set, required and recorded with the CUDA settings, the default of
    the pinned Triton 3.9.0, which Triton 3.10 changes; TRITON_FORCE_DISABLE_FP_FUSION is refused
    (docs/method.md section 26.12);
  - the check that the installed nvidia-ml-py has the functions the code calls is in the CUDA suite;
  - M1, M6 and M7 run the settings of each size in an order drawn from a fixed seed
    (`--order-seed`, default 0), both families interleaved and an M6 setting's timings apart,
    against measurement bias from drift over the hours of a run (setup randomization, Mytkowicz et
    al., ASPLOS 2009); the seed is recorded in each invocation and each record holds its position,
    and a resumed run continues the same order. Before, each size ran the autoregressive model
    first;
  - M1's optimizer part holds the EBT's store of its rows in the replay buffer, which every training
    step of the EBT does; before, the clock stopped before it. M6 and M7 make one untimed call after
    each timing's peak reset, which empties the caching allocator's cache; before, the first timed
    call filled it;
  - `compare-m1` and the M6 section of M1b's report show the SM clock at the start and end of each
    timing, marked where it fell by more than 5% (on a GeForce GPU the clock falls with heat before
    any slowdown flag), and a CRITICAL line when the timings compared ran on GPUs of different
    UUIDs, without refusing them; the docs state that the energy check shows the counter and the
    power consistent with each other, not accurate;
  - the schema checks every field inside `energy_check.json`: its counter check, checks, intervals,
    phases and workload;
  - the schema check refuses a directory whose timings ran on two device types, read from
    `conditions.device_settings`; before, it compared the thermal keys, of which one is left;
  - the code fingerprints of ten v1.1 experiments (a docstring of `training/engine.py`), then of
    three of them again (the docstring of `Conditions.free_memory_bytes` in `metrics/latency.py`,
    which says that a timing's free memory is read in the measured child after its timed calls,
    not comparable with `memory.json`'s), and then of 28 of the 32 experiments, the v1.0 ones
    included (`runtime/device.py`, the Triton setting; the CPU and MPS paths unchanged, and the
    v1.0 reference test, rerun, gives every v1.0 value unchanged), and of the Stage 1 tools change;
    M5 and M12 were run again on the Mac: every result value unchanged (M5's records and `flops.md` identical; in M12 only the code
    fingerprint and the judge's times and memory differ).
- v1.1 on CUDA only, one free memory, and Linux continuous integration as the gate (owner,
  31 December 2026):
  - on the RTX 4090 pod of 31 December 2026 the setup, ruff and the CUDA suite passed, and the CPU
    suite failed 26 tests that passed on the Mac: `measure` read the free memory with macOS's
    `memory_pressure`, which Linux lacks, so M1 could not run there; a measured child tied itself
    to its parent only after importing torch, so a child still importing outlived a parent ended
    by SIGKILL; and the pilot's command-line test made its tuned records from other data than
    the `data/text8` it read;
  - v1.1 runs on CUDA only: everything that measured v1.1 on macOS is removed (the free memory of
    `memory_pressure` in `tools/measurement.py` and `metrics/latency.py`, the thermal pressure
    level read through libSystem, the chip and system energy of zeus-apple-silicon and the I/O
    registry with their checks and the `energy` extra, the MPS watermark options of the Stage 1
    tools, the MPS branches of the v1.1 timing and memory code, and the Mac's timing-unit commands
    in docs/reproducing.md); the v1.1 experiments and the Stage 1 tools take the CPU and CUDA
    only, and the Stage 1 tools default to CUDA. Every v1.0 path is unchanged, MPS included; v1.0's budget tool
    keeps its watermark ratios and macOS free memory (`tools/text_budget.py`);
  - one free memory for v1.1, NVML's free device memory on CUDA and null with the reason on the
    CPU (`runtime/memory.free_memory`), in the conditions of every timing and in Stage 1's
    `memory.json`;
  - every measured child starts through `tools/measured_child.py`, which ties it to its parent
    before the measuring module is imported: the kernel's parent-death signal on Linux
    (`prctl(PR_SET_PDEATHSIG, SIGKILL)`) and a check of its parent on every system;
  - every device record holds the host's CPU model and its number of logical CPUs (`host_cpu`),
    recorded and never compared, and the pod's record files add `lscpu.txt`;
  - continuous integration runs on every push to `v1.1-dev` too, and installs the package in
    editable mode, as docs/reproducing.md does, so that the tools a test starts in a child
    process import the repository's source; the runbook rents a pod only for a commit whose CI
    run is green, moves the CPU suite off the pod (54 minutes of paid GPU time there) and starts
    every new pod with three checks (the driver, CUDA through the image's own torch, the download
    speed), after several Community Cloud hosts with the driver 595.112.07 failed `cuInit` with
    CUDA_ERROR_UNKNOWN (999); the setup, ruff and the CUDA suite ran on a Secure Cloud RTX 4090,
    the benchmark has not run, and the cloud for training is decided after it;
  - the code fingerprints of 28 of the 32 experiments and of every Stage 1 tool change
    (`equipoise.runtime`); M5 and M12 were run again on the Mac: every result value unchanged
    (M5's records and `flops.md` identical; in M12 only the code fingerprint and the judge's
    times and memory differ).
- Community Cloud, a platform identity of the GPU model, and the Mac's timings archived (owner,
  3 December 2026):
  - v1.1 runs on RunPod Community Cloud RTX 4090 pods, on-demand at $0.34/h (RunPod's RTX 4090
    page, updated 27 August 2026), with no network volume: docs/reproducing.md's runbook deploys
    a pod with a 40 GB volume disk at `/workspace`, which survives a stop and is deleted on
    terminate (RunPod's storage types, quoted), copies the results off after every series and
    before the pod is terminated, says how a lost host is replaced (a new pod, setup, the CPU and
    CUDA suites, the copy unpacked, the same command continued), records each pod in a directory
    of its own, and gives the benchmark's cost at $0.34/h: about $0.51 to $1.02, at worst about
    $1.87 for one run of each step;
  - runs may move between RTX 4090 hosts: the GPU identity compared for reuse and resume is the
    GPU's name, compute capability and SM count and the CUDA and cuDNN versions torch runs, with
    the torch version, the device type and the CUDA settings (NVIDIA cuBLAS 13.2.2, section
    2.1.4: bit-wise results "on GPUs with the same architecture and the same number of SMs");
    the GPU's UUID and the driver are recorded in every record and never compared; a null
    compared field still never matches. A Stage 1 invocation records the same identity, read in
    a child process that exits before the work starts;
  - the Mac's Stage 1 timing records, `results/v1.1-stage1/2026-11-30/` (M1 accepted on
    3 December, M6 and M7 in part), were archived out of the repository, whole; Stage 1's
    timings are measured on the pod. M5 and M12 stay in `results/v1.1-stage1/2026-11-29/`;
  - the code fingerprints of every experiment and Stage 1 tool change (`runtime/device.py`).
- The energy check's verdict and the runbook's stops (3 December 2026):
  - `energy-check` exits 4 when it is complete with the verdict "failed", after printing the
    verdict, its record kept; a second run reports the recorded verdict with the same exit, so
    that a failed check never reads as `exit 0` (`tools/v11_budget/__main__.py`);
  - the counter check catches any exception of a poll in its thread, records its type and
    message, and is then not consistent: no ratio of a partial span is judged; its span is
    described as it is, the load phase from the workload's start to its end, start-up included,
    the counter and the power integrated over the same span;
  - the report's missing rows name the point's run (C5's size, W5's component), every row with
    the same columns, so that two gaps of one seed at two runs are two rows;
  - docs/reproducing.md's RunPod runbook: the virtual environment is probed by making one, the
    setup block runs under `set -e` in a subshell so that a failed environment stops it before
    `pip`, the dry run requires `"verdict": "passed"`, `latency` runs only after `measure` exits
    0, and the worst case of the pod's time and cost from the `--max-hours` caps is stated;
  - the code fingerprints of the Stage 1 tools change (the package's documentation of the exit
    codes); no experiment's fingerprint changes. M5 and M12 were run again on the Mac: every
    result value unchanged (M5's 48 records and `flops.md` identical; in M12 only the code
    fingerprint and the judge's times and memory differ).
- Provenance across stages, CUDA records and the RunPod runbook (4 December 2026):
  - one platform, one data set and one candidate across every stage: the tuned choice records
    its runtime and every later stage refuses a choice of another platform or other data
    (`read_choices`, through the one reuse check `records_v11.require_same_run`); `pilot.json`
    records its platform and a stage that reads the test split refuses a pilot of another; the
    evaluation stages refuse a `final` record of another candidate or platform, and every
    evaluation record carries its checkpoint's candidate and is reused only for the same; the
    report refuses records of more than one platform, and `final` records of another candidate
    than the pilot ran on;
  - the report: in C7 a seed with a multiplier's run or its initial BPC missing is a gap that
    blocks the section, a seed whose every run diverged stays excluded and counted; at C5's and
    W5's points a diverged run explains a missing record only at its own size or component, and
    only if it diverged before that point;
  - TF32 is turned off through PyTorch 2.15's `fp32_precision` settings alone (the global, the
    CUDA matrix products, cuDNN, its convolutions and its recurrent networks, all "ieee"); the
    older `allow_tf32` flags and `set_float32_matmul_precision`, which PyTorch 2.15 does not
    support mixing with them, are no longer used; TORCH_ALLOW_TF32_CUBLAS_OVERRIDE or
    NVIDIA_TF32_OVERRIDE set to any value is refused. CUBLAS_WORKSPACE_CONFIG is cited to
    cuBLAS 13.2's "Results reproducibility" alone;
  - the GPU's identity adds its UUID, SM count and compute capability (cuBLAS's reproducibility
    holds for the same architecture and number of SMs), and a field that could not be read is a
    mismatch, never equal to another unread field; a run records the allocator, launch and
    visibility variables, `fill_uninitialized_memory`, the pod's RunPod variables and torch's
    architecture list, and refuses a GPU for which torch has no kernel it can run (torch 2.15's
    CUDA 13.2 wheel has none for sm_89: an RTX 4090 runs its sm_86 code, which is recorded);
  - on CUDA every timing and every training run starts with the cache emptied and the peak
    reset, and records the peaks since then, the reserved peak as its memory;
  - NVML is read field by field (a field the GPU does not support is null with its reason, the
    others kept; a failed shutdown is a reason, never an error), the temperature through
    `nvmlDeviceGetTemperatureV`, and a thermal reading says whether any clock reason other than
    idle holds (`throttled`); the settle wait on CUDA waits on the GPU's utilization only and
    records the compute processes, which a container does not list reliably;
  - the energy check on CUDA checks the energy counter against the power polled under load and
    integrated, within NVML's ±5% (`counter_consistent`, its verdict failed otherwise), records
    the counter's update period, and refuses to start when Zeus would read through its daemon;
  - `requirements-cuda.txt` installs torch 2.15.0 from PyPI, whose Linux wheel is the CUDA 13.2
    build, with no other index; the v1.0 gradient tool takes the v1.0 devices only;
  - docs/reproducing.md's RunPod runbook: the branch on GitHub before renting, the driver check
    against CUDA 13.2 Update 2's minimum, the pod's own record beside the results, what to do on
    exit 3, and how to copy the results off and end the pod (the pod's cloud and storage as
    decided on 3 December 2026, in the entry above);
  - the code fingerprints of every experiment and Stage 1 tool change; M5 and M12 were run again
    on the Mac: every result value unchanged (M5's 48 records and `flops.md` identical; in M12
    only the code fingerprint and the judge's times and memory differ).
- Gaps against the ML Test Score and the ML Reproducibility Checklist closed (30 November 2026):
  - `measure` and `latency` take `--dry-run`: the real launch path on a tiny grid (M1's first
    size and micro-batch, the autoregressive model and the EBT at the first k; M6's first timing
    setting), refused under `results/`; docs/reproducing.md runs it before every timing unit;
  - the settle wait defaults to a load of 3.0 for at most 15 minutes (the idle load of the
    machine is 2.2 to 2.5; 1.5 from 1 December 2026, above); the repeatability check of the two
    M1 runs stays the guard;
  - every record of a v1.1 training run carries a `runtime` field (machine, OS, device, Python,
    torch and NumPy versions, the run's wall-clock seconds), and the text8 report gives, from the
    records, each family's search of `tune` and the runtime and infrastructure of the runs. This
    changes the code fingerprints of the v1.1 experiments; no v1.1 record exists yet and no v1.0
    fingerprint changes;
  - the timing measurements M1, M6, M7, M8 and M10 go to `results/v1.1-stage1/2026-11-30/`, the
    computations M5, M11 and M12 stay in `results/v1.1-stage1/2026-11-29/`.

### Corrections of 1 December 2026

- A run directory whose run diverged is checked as a finished one is, before its divergence is
  recorded: its log's first line (code fingerprint, torch version, data checksum and every run
  setting) and, with a resumable state, its provenance. A diverged run of other code, data or
  run record is refused with "move the directory aside" in `tune`, `final`, `c7` and the pilot,
  never recorded as a divergence of the current run (`engine.check_same_run`).
- The pilot reports how many of its runs diverged only once the whole set is finished: its runs
  are ordered family by family, so a count after an invocation cut inside the set would tell
  which family diverges. Each invocation reports "k of n runs done".
- The report's comparisons take only the seeds the protocol declares for a stage. A recorded
  seed it does not declare is listed ("Seeds the protocol does not declare") and enters no
  comparison, and the section has no verdict, as with a missing seed. While the not-converged
  rule (item 18) is open, no section that compares at a mark of `final` has a verdict.
- The records of the evaluation stages (`experiments/records_evaluation.py`) and of the pilot
  (`experiments/records_pilot.py`) are apart from the training records, so that the
  fingerprint of `text8_lm` does not cover them; each module registers its kinds for `read_any`.
- Every stage that reads the test split (every stage of `text8_lm` but `tune`, every stage of
  `text8_eval`) takes `--pilot-report` and refuses, as its last check before any work, without
  the pilot's pooled report of the same training code and values (design.md section 4.9, item
  28). `pilot.json` records the training fingerprint the pilot ran on.
- One field gives the count of held-out rows and of samples: `reference_rows` is removed and the
  held-out rows are `sample_count` windows (item 8).
- The EBT's evaluated step count is read from `steps_max` of its thinking configuration
  (`families.evaluated_steps`), the one source of item 10's value; item 25's step counts are 1,
  2 and that count. A W5 component that changes the step counts is evaluated at its own.
- The entropy curve and the temperature search generate only; C2 computes the own score once,
  for its FLOPs. The sequences are those of `Sampler.sample` bit for bit.
- `inference.sampling.ebt_score` counts its FLOPs by `compute.flops.ebt_score_flops`, which
  takes the scored sequence's length. C3 scores every prompt from one generator of the run's
  validation seed. The checkpoint of a mark is named in one place (`engine.mark_path`).
- M5's D.5 column counts 20N × k per observed token per call (item 4); its records of
  29 November, which counted 20N per call, are discarded (`discard` now takes `flops`, the
  schema check accepts it) and M5 was run again in `results/v1.1-stage1/2026-11-29/` (a first
  rerun, made before a docstring in the code it runs was corrected the same day, is discarded
  likewise, with no number changed): the
  analytic count equals the measured one in every row, and D.5 over this project's count is
  1.379 to 2.113 for the training calls, k = 2 to 4 (0.931 to 1.069 for the second-order rows
  at k = 1; docs/method.md section 22.4).
- M12 (`metric-choice`) was run again on 1 December 2026 on the current code, whose fingerprint
  changed with these corrections: its record of 29 November and its four invocations are
  discarded (`discard` now takes `metric-choice`; the schema check reads a self-stamped record
  against its last invocation that is not discarded), and the new
  `results/v1.1-stage1/2026-11-29/metric_choice.json` holds the same values in every field but
  the code fingerprint, the command and the judge's build and evaluation times and memory: the
  n-gram order 8 (0.405 at 8, 0.521 at 9), the judge's order 11, the floors' inputs and every
  divergence and repeat value are unchanged, so item 8 stands as fixed.
- Each `final` and `c5` mark record holds the run's machine FLOPs up to the mark, the trunk and
  every branch so far (`machine_flops`); the report gives each stage's and family's runs and their
  total and mean (item 4: the total cost of all branches reported separately).
- `discard --moved-to` takes the name of a folder, never a path, and the record says the records
  went "outside the repository, folder NAME". One migration of 1 December 2026 rewrote the four
  path values of `results/v1.1-stage1/2026-11-30/command.json` (two `--moved-to` arguments, two
  `moved_to` marks) to that form with the tool's own `moved_out` and writer, every other byte
  unchanged; `results/v1.1-stage1/2026-11-29/command.json` named no path and is unchanged there.

### W1 checks

- `tests/test_w1.py`, under the pytest marker `w1` (docs/method.md section 27):
  - the autoregressive model's RMSNorm, pre-normalization order, SwiGLU and rotary positions,
    against values computed by hand;
  - every flag of the two S2 tables of docs/method.md section 22.1, against the configuration a
    v1.1 run builds; a flag added to or removed from the tables without a check or a stated
    reason fails;
  - the worked example of docs/method.md section 5.3.
- Each check runs in float64 on the CPU and in float32 on MPS. The backbone was also compared
  once with the authors' `model/ar_transformer.py` at commit 19420cb: the outputs agree within
  float32 rounding (docs/method.md section 27.1).

### Checks of the v1.0 results

- `tests/test_published_reports.py` regenerates every published report from the committed
  per-seed files (the G3 and G4 summaries and tables, the G5 summaries, `g5.json` and tables,
  the training tables and `samples.md`) and compares it with the committed file, JSON value by
  value with the same type and floats to a relative 1e-12. It checks the choice recorded in each
  `search.json`, every `tried` entry against its file under `search/`, the SHA-256 of every input
  against the committed manifest `tests/data/v1_0_inputs.sha256` (the files of the manifest's
  experiment and tier directories at any depth, the search entries included, other than the
  regenerated reports and the named v1.0 figures),
  and that every other file under `results/` is checked.
- `tools/g5_report.py` requires one code fingerprint shared by every G5 file of a report, one
  shared by its G3 files, no row limit on either, and the checkpoint record of each G5 file equal
  to that of its G3 counterpart, not the current code's
  fingerprint, so `python -m tools.g5_report` regenerates the committed v1.0 files byte for byte.
- The documentation tells the reader to reproduce the v1.0 G3, G4 and G5 results at the tag v1.0
  with the checkpoints of the v1.0 release, since the current code refuses checkpoints written by
  other code.

### Corrections of v1.0 statements (no number or conclusion changes)

- The text models' batch 32 was said to match the authors' recipe; it does not: the paper states
  128 for the S2 thinking runs (§D.1.2) and the authors' S2 script uses 256 (docs/method.md D16);
  32 is the batch the paper states for the xxs S1 runs (§D.1.1).
- The 3.33 times a Transformer++ step per second-order step was called a derivation of this
  project; [EBT] Appendix D.5 states it, and this project's derivation is only the 5 forward-pass
  equivalents per token.
- 2 was called the trained step count of the MNIST EBT; it was trained with 1 step and is
  evaluated at 2 (glossary, "evaluated step count"), and its PSNR falls from the trained step
  count, not at it.
- docs/numerics.md and docs/reproducing.md say that the seed-to-seed spread is expected to bound
  the difference between the mean of a rerun and the committed mean, and that this was not
  tested. The README says that the cause of (c3) not reaching a branch was not established, and
  that (a2) returns one branch with its deterministic readout and covers both branches when
  sampled.
- Comparisons fixed before the measurement are no longer called pre-registered where no
  hypothesis was recorded; the text8 split and its sources, the grid edges of the chosen
  hyperparameters among the limitations, and where the reuse of stale files is recorded are
  stated exactly. The README and CITATION.cff openings describe a project comparing families, of
  which v1.0 is the first step. The rule that no family is favoured links to principle 6 of
  docs/questions.md.

### Behaviour that changed without changing a result

- A text run whose every validation BPC is non-finite stops with FloatingPointError, so that the
  search records it as undefined; `train()` refuses `validate_every` 0; the root check reports an
  invalid pyproject.toml with the parser's message.
- The stale check of the search stage also lists search entries that exist only in
  `search.json`; `inference_g5 --levels` is refused for a task other than mnist;
  `inference_g5.run_task` takes the checkpoint and output directories as required arguments.
- The console status line of each evaluated checkpoint of G3, G4 and G5 reads "<experiment>
  <task> <path> (<seconds> s)".
- Where a reader of saved files needs a field that every v1.0 file of its kind has, it indexes the
  field instead of tolerating its absence, so a file without it is refused. The code fingerprint is
  still read with a default (`runner.stored_fingerprint`, and the summary check of
  `inference_g3_g4.check_jobs` and of the search stage): files written before fingerprints were
  recorded have none, and a missing fingerprint counts as other code. A result file with a field
  outside its schema is refused; the code fingerprint refuses a relative import.
- The thinking loop draws all of a call's random numbers before its first step, and so holds the
  Langevin noise of all k steps in memory at once (docs/method.md section 23.1).
- The batch sampler stores its pass's generator state instead of its permutation.
- The v1.4 roadmap adds the key v1.1 runs repeated without accumulation.

## v1.0

Released on 24 November 2026 as code version 0.1.0 ([docs/reproducing.md,
Installation](docs/reproducing.md#installation)). It contains the autoregressive and EBT families
on Tiny Shakespeare at equal parameters and equal steps, and the EBT study on three tasks
([docs/questions.md, section C](docs/questions.md#c-the-v10-answers)).

Archive record: Zenodo, DOI 10.5281/zenodo.24517959 (<https://doi.org/10.5281/zenodo.24517959>).

### Decisions and revisions made after results had been seen

The list below gives every such decision and revision of v1.0 with its date and reason. What they
mean for the answers is stated in [docs/questions.md, Limitations and threats to
validity](docs/questions.md#limitations-and-threats-to-validity).

#### 19 November 2026: four models added to G2

The first G2 results of (a), (b), (c1) and (c2) had been seen: (b) and (c2) predicted near the mean
of the two branches, and (c1) diverged. Four models were then added (docs/method.md sections 16.4
and 16.8):

- (c3), the contrastive loss with an energy-magnitude penalty [Du-Mordatch], intended as a remedy
  for the (c1) divergence. The divergence was diagnosed from the numbers of the (c1) search: across
  its 18 configurations the mean |ŷ_final − ŷ_0| on validation data was 12–23 at α = 0.1 and 57–80
  at α = 1 (docs/method.md section 16.4).
- (a2), a mixture density network [Bishop]; (c4), implicit behavioural cloning [IBC]; and (c5),
  IRED [IRED]. Reason: G2 then compares the main ways of obtaining multimodal predictions, rather
  than the EBT against one regressor. Each was implemented from its primary source.

The hypotheses for (a2), (c4) and (c5) were written after a 200-step trial run of each, after their
full-tier search had started and before any full-tier G2 metric was read. The date of the trial
runs is not recorded.

#### 20 to 21 November 2026: item 3 of the text budget rule reworded

Item 3 of the budget rule (docs/method.md section 18.7) was applied to the measurements of 20
November 2026 with the wording of that date. The new wording was adopted after that application had
been seen and before the measurement of 21 November 2026.

- Wording of 20 November 2026: "If no size fits with them, the setting steps down before the size
  does". Its literal reading takes the largest size that fits with S 256 and batch 64 first, and
  tries a smaller setting only if no size fits.
- New wording, as in docs/method.md section 18.7: for each size from the largest,
  the settings step down before the size does.
- Reason: the literal reading lets a preferred setting outweigh the size, and the condition "if no
  size fits with them" contradicts the words "before the size does".

Neither application to the measurements of 20 November 2026 was used, because those measurements
describe the model before corrections 13.1 to 13.4 (below). The records are in
`results/text/measurements-2026-11-20/`. `tests/test_recorded_measurements.py` reproduces from them
the 128 × 4 projections and the application with the new wording, which `tests/test_text_budget.py`
also reproduces from `tests/data/text_budget_2026-11-20.jsonl`. The application with the wording of
20 November 2026, which chose 128 × 4, is recorded here and reproduced by no test:

- With the wording of 20 November 2026: width 128, depth 4, S = 256, batch 64, T = 2 000, split
  layout. The 256 × 6 model needed 11.73 GiB at k = 4 at S 256 and batch 64, above the limit of
  7.68 GiB, and 128 × 4 needed 5.16 GiB. The 128 × 4 projections were 3.07 h for the search and
  3.85 h for the final runs at T = 2 000, and 7.63 h and 9.55 h at T = 5 000.
- With the new wording: width 256, depth 6, S = 256, batch 32, T = 2 000, split
  layout. 256 × 6 at batch 32 needed 7.26 GiB at k = 4, within 7.68 GiB. The projections were
  5.08 h for the search and 6.39 h for the final runs at T = 2 000. 384 × 6 was not measured, so
  this result held only if 384 × 6 met the rule at none of its settings.

The rule as reworded was applied to the measurement of 21 November 2026 of the current model. That
application gives the setting in use (docs/method.md section 18.8).

#### 21 November 2026: G3 and G4 rules revised

docs/method.md section 19 was written before any G3 or G4 result was read. Three rules were changed
after the first regression and MNIST G3 and G4 results had been seen:

- (a) Range rule (docs/method.md section 19.2). Until this date it compared neighbouring step
  counts pair by pair against the seed spread. A slow, steady change made of small steps, each
  within the spread, was then reported as flat. From this date it compares every pair of step
  counts in a range, so a range is flat only if no two of its step counts differ by at least their
  spread.
- (b) Undefined best-of-N fraction (docs/method.md section 19.4). From this date the fraction is
  undefined when the oracle's gain over random selection is at most 1e-5 · |random|. Reason: at the
  level of float32 rounding the fraction divides by a near-zero gap, and its value is meaningless.
  The threshold leaves room above the float32 resolution (about 1.2e-7 relative) for the rounding
  accumulated over the inference steps.
- (c) Non-finite G4 values (docs/method.md section 19.4). Until this date there was no rule for
  energies, errors or candidates that are not finite. From this date every G4 value of such a
  checkpoint is undefined, so that no non-finite value reaches the ranks, the best-of-N or a mean
  over seeds.

Every G3 and G4 result of docs/method.md section 19.5 was computed with the revised rules. The
regression results of the EBTs, (c5) and (a2) were computed on 21 November 2026, and the (c4),
MNIST and text results on 23 November 2026.

#### 23 November 2026: G5 rule refined and outcome texts set

docs/method.md section 20 was written on 23 November 2026, before any out-of-distribution G3 value
was computed. The regression split x ∈ [4, 9) had been generated but never evaluated, and no MNIST
image had been evaluated at a noise level other than 0.1. One out-of-distribution value existed:
the text final runs' BPC on the out-of-distribution block at the evaluated 4 steps (docs/method.md
section 18.9), with no curve over step counts. With only that value seen, two changes were made on
the same day:

- The rule of docs/method.md section 20.2 changed. Until then it reported a larger
  out-of-distribution improvement whenever the Δ interval lay above 0. From then on a degradation
  in both settings is a separate outcome (outcome 3). Reason: a rule on the Δ interval alone
  reports a model whose thinking makes the error worse in both settings, only less so out of
  distribution, as helping more, which is not the paper's effect. Section 20.2 also cites Figure 7
  as in §4.1.3 of [EBT], measuring thinking longer together with self-verification, and §4.3 as
  comparing the EBT with DiT without an out-of-distribution claim about thinking. It also states
  the starting-point effect.
- The outcome texts of section 20.2 were set, and the rule did not change with them. The paper is
  named for the text task only (outcomes 2 to 5), as its claim is for language (§4.1.3). §4.3
  makes no such claim for images, and the regression task has no counterpart in the paper.
  Outcome 2 with a negative mean of I_ID states the in-distribution degradation that Δ then
  includes. Outcome 6 with a negative mean of I_OOD states that thinking does not help out of
  distribution on average. Outcome 3 says "on average" for a side that is below 0 on its mean
  only. Reason: a text must not say more than the rule decides. The report also stops with the
  file and the field named when a result lacks a field it reads.

### Corrections 13.1 to 13.4

The text models follow the authors' code on four points where the paper says otherwise
(docs/method.md section 13). The model measured on 20 November 2026 did not have them, and the
model measured on 21 November 2026 and used for every text result has all four (docs/method.md
section 18.8). Results computed with a model without them are not reused.

- 13.1, text thinking step: the gradient is taken with respect to p = softmax(ŷ + η), and the step
  is taken from p.
- 13.2, step-index token: the text EBT has one learned step-index token at sequence position 0.
- 13.3, initialization of the text models: Xavier-normal weights for the linear layers, with the
  query, key and value maps as separate D × D blocks; N(0, 0.02²) for the token embedding; N(0, 1)
  for the step-index embedding.
- 13.4, feed-forward width of the text models: a SwiGLU hidden width of 4D.

Bracketed keys such as [EBT] refer to [docs/design.md, References](docs/design.md#references).
