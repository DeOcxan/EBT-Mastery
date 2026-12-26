# Glossary

The labels, abbreviations and quantities used in the v1.0 results, and the terms of v1.1. Each entry
links to the place where it is defined. Bracketed keys such as [Bishop] refer to [design.md,
References](design.md#references).

## Models

| Label | Name in the code and results | What it is | Defined in |
|---|---|---|---|
| (a) | `regressor` | feed-forward regressor trained with mean squared error | [method.md 16.3](method.md#163-models-compared) |
| (a2) | `mdn` | mixture density network [Bishop], trained by negative log-likelihood | [method.md 16.8](method.md#168-models-from-outside-the-ebt-paper-a2-c4-and-c5) |
| (b) | `ebt_mse` | EBT trained with the paper's objective: S2 thinking and mean squared error of the final candidate | [method.md 16.3](method.md#163-models-compared) |
| (c1) | `ebt_contrastive` | EBT trained with the contrastive energy loss alone; it diverged in v1.0 | [method.md 16.4](method.md#164-contrastive-loss) |
| (c2) | `ebt_combined` | EBT trained with mean squared error plus the contrastive loss | [method.md 16.3](method.md#163-models-compared) |
| (c3) | `ebt_regularized` | EBT trained with the contrastive loss plus an energy-magnitude penalty [Du-Mordatch], intended as a remedy for the (c1) divergence | [method.md 16.4](method.md#164-contrastive-loss) |
| (c4) | `ibc` | implicit behavioural cloning energy [IBC]: InfoNCE training, derivative-free inference | [method.md 16.8](method.md#168-models-from-outside-the-ebt-paper-a2-c4-and-c5) |
| (c5) | `ired` | IRED energy [IRED]: a sequence of noised energy landscapes and annealed gradient inference | [method.md 16.8](method.md#168-models-from-outside-the-ebt-paper-a2-c4-and-c5) |
| MNIST EBT | `ebt` | bidirectional patch-transformer EBT, S1, trained with 1 step, evaluated at 2 inference steps | [method.md 17.3](method.md#173-models) |
| One-pass denoiser | `denoiser` | one-pass patch transformer of the same architecture and size | [method.md 17.3](method.md#173-models) |
| Text EBT | `ebt` | causal EBT, S2, trained with 2 to 4 steps, evaluated at 4 inference steps | [method.md 18.3](method.md#183-models) |
| Causal Transformer | `transformer` | the autoregressive baseline of the same size | [method.md 18.3](method.md#183-models) |

## Training modes

| Term | Meaning | Defined in |
|---|---|---|
| S1 | the candidate is detached between thinking steps; every step keeps its second-order graph; the loss is the mean of the per-step losses | [method.md 6.2](method.md#62-training-modes) |
| S2 | the candidate is not detached; only the final step keeps its second-order graph; the loss is that of the final step | [method.md 6.2](method.md#62-training-modes) |
| full unroll | the candidate is not detached; every step keeps its second-order graph; the loss is that of the final step | [method.md 6.2](method.md#62-training-modes) |

## Questions

| v1.0 question | Subject | New numbering |
|---|---|---|
| [G1](questions.md#g1-is-the-implementation-faithful-to-the-method) | faithful implementation | W1 |
| [G2](questions.md#g2-why-use-an-energy) | why use an energy (several correct answers) | W6 |
| [G3](questions.md#g3-how-does-error-scale-with-thinking) | error against thinking steps | W3, and C2 at v1.0 conditions |
| [G4](questions.md#g4-does-energy-verify-answers) | energy as a verifier | W4 |
| [G5](questions.md#g5-does-thinking-help-more-out-of-distribution) | thinking out of distribution | W2 |
| [G6](questions.md#g6-which-training-components-matter) | training components (not run in v1.0) | W5 |
| [G7](questions.md#g7-is-the-comparison-fair-at-equal-cost) | comparison at equal cost (measured in v1.0 at equal parameters and equal steps only) | C1 at v1.0 conditions |

C1 to C10 compare the families ([questions.md, level
1](questions.md#level-1-comparison-of-families)); W1 to W6 are the template every family answers
for itself ([questions.md, level 2](questions.md#level-2-the-template-for-every-family)).

## Quantities

| Symbol | Meaning | Defined in |
|---|---|---|
| r | normalized distance from a regression prediction to the nearest correct branch y = ±√x; 0 on a branch | [method.md 16.7](method.md#167-metrics) |
| BPC | bits per character of the language model; lower is better | [method.md 18.6](method.md#186-metrics) |
| PSNR | peak signal-to-noise ratio of a denoised MNIST image, in dB, from one MSE over all test pixels; higher is better | [method.md 17.6](method.md#176-metrics) |
| ρ | Spearman rank correlation between the final energy and the error (G4) | [method.md 19.4](method.md#194-g4-energy-as-a-verifier) |
| fraction | best-of-N by lowest energy, with N the number of candidates (the M of method.md section 1): the improvement over random selection as a fraction of the oracle's improvement; 0 = no information, 1 = as good as the oracle, below 0 = worse than random (G4) | [method.md 19.4](method.md#194-g4-energy-as-a-verifier) |
| I | relative improvement from thinking, I = 1 − e₆₄ / e₁, with e_k the error after k steps (G5); I lies in (−∞, 1] and is below 0 when thinking makes the error worse | [method.md 20.2](method.md#202-relative-improvement-its-interval-and-the-outcome) |
| I_ID, I_OOD | I in distribution and out of distribution | [method.md 20.2](method.md#202-relative-improvement-its-interval-and-the-outcome) |
| Δ | I_OOD − I_ID per seed | [method.md 20.2](method.md#202-relative-improvement-its-interval-and-the-outcome) |
| evaluated step count | the number of inference steps at which an EBT's results are reported, fixed before the measurement (field `trained_inference` of the results): text 4 and regression 4, for models trained with 2 to 4 steps (S2); MNIST 2, the authors' inference steps, for a model trained with 1 step (S1) | [method.md 20.2](method.md#202-relative-improvement-its-interval-and-the-outcome) |
| ± | in the v1.0 results only: half-width of the 95% t-interval over seeds 0–4; v1.1 reports Welch intervals (see the v1.1 terms) | [method.md 20.2](method.md#202-relative-improvement-its-interval-and-the-outcome) |

## G5 outcomes

The seven outcomes of G5 and the texts the report writes for them are defined once, in [method.md
section 20.2](method.md#202-relative-improvement-its-interval-and-the-outcome).

## Names in the v1.1 reports

The v1.1 reports name families and metrics as `tools/report_common.py: DISPLAY_NAMES` does:

| Code name | In the reports |
|---|---|
| `ebt` | EBT |
| `autoregressive` | autoregressive |
| `test_bpc`, `validation_bpc` | test BPC, validation BPC |
| `ngram_divergence` | n-gram divergence |
| `ncd` | NCD |
| `fraction` | selection fraction (C3) |
| `ratio` | OOD BPC ratio (C4) |
| `median_seconds`, `p90_seconds` | median time, 90th-percentile time (C6) |
| `time_to_first_character`, `throughput` | time to first character, throughput (C6) |
| `judge_error` | judge error (W4) |
| `entropy` | entropy |

## v1.1 terms

| Term | Meaning | Defined in |
|---|---|---|
| list-fixing pilot | runs of both families on text8's training and validation splits that fix items of the pre-registration list; they report only pooled numbers and decide no question | [design.md 4.9](design.md#49-pre-registration), item 28 |
| blinded pooled SD | the one-sample standard deviation of every pilot run of both families together, without family labels | [method.md 24.5](method.md#245-blinded-pooled-standard-deviation-power-and-seeds) |
| practical floor | the smallest difference of a metric that matters on practical grounds, fixed before the pilot | [design.md 4.5](design.md#45-statistics) |
| minimum meaningful effect | for superiority, the larger of the practical floor and 1 times the blinded pooled SD | [design.md 4.5](design.md#45-statistics) |
| Welch | the unequal-variance t-test of two families' per-seed values, with real degrees of freedom | [method.md 24.4](method.md#244-welch-bonferroni-holm-and-equivalence) |
| Bonferroni interval | the two-sided Welch interval at level 1 − 0.05 / m for a question of m comparisons | [method.md 24.4](method.md#244-welch-bonferroni-holm-and-equivalence) |
| Holm | the step-down correction of the p-values within a question | [method.md 24.4](method.md#244-welch-bonferroni-holm-and-equivalence) |
| TOST | two one-sided tests of equivalence within ± the practical floor | [method.md 24.4](method.md#244-welch-bonferroni-holm-and-equivalence) |
| linear contrast | Σ c_i mean(x_i) of independent groups, with SE² = Σ c_i² s_i² / n_i and Satterthwaite degrees of freedom; one group is the one-sample test against 0 (W2 to W5) | [method.md 24.4](method.md#244-welch-bonferroni-holm-and-equivalence) |
| interaction contrast | C5's primary statistic: (EBT − autoregressive at the 1M prefix) − (EBT − autoregressive at the 90M split), test BPC at the largest mark both reach; tested as the families' per-seed differences (1M − 90M) by Welch's test | [design.md 4.9](design.md#49-pre-registration), item 31 |
| normalized log-FLOP area | C2's per-seed statistic: the integral of quality, linearly interpolated over the log of the inference FLOPs per character, across the range common to both families, divided by the range's width | [design.md 4.9](design.md#49-pre-registration), item 30 |
| learning-rate sensitivity | C7's per-seed statistic [Wortsman]: the mean over the learning-rate grid of min(BPC, ℓ0) − ℓ*, ℓ0 the BPC of the initialized model and ℓ* the lowest BPC on the grid; a diverged run contributes ℓ0 | [design.md 4.9](design.md#49-pre-registration), item 17 |
| ℓ0 | the validation and test BPC of a family's model at a seed as initialized, before any step, evaluated once by C7 (`C7Initial`) | [method.md 23.7](method.md#237-the-v11-stages-and-their-records) |
| conditional flag | beside each verdict at a mark of `final`: whether a family it compares is not converged there (item 32); "not computed: item 18 open" until δ and the window are fixed, and until then no verdict at a mark of `final` | [method.md 24.6](method.md#246-the-v11-report) |
| perplexity improvement | W2 (a): 1 − 2^(BPC₄ − BPC₁), the relative fall of the perplexity 2^BPC from 1 to 4 thinking steps | [design.md 4.9](design.md#49-pre-registration), item 29 |
| tipping point | the multiplier of the EBT's FLOPs at which a C1 conclusion changes | [method.md 22.5](method.md#225-sensitivity-to-the-flop-rule) |
| rule configuration | the protocol data file of the report: per section its comparisons, primary metric, minimum-effect sources, verdict table and parameters; fixed on 29 November 2026 except where a field depends on an open item, which it names | [method.md 24.6](method.md#246-the-v11-report) |
| verdict table | rows of conditions on computed quantities mapped to words, read first to last; the only source of a verdict | [method.md 24.6](method.md#246-the-v11-report) |
| five outcomes | the verdict table of item 1, first matching row: "<family> better" (superiority rejected, equivalence not, \|D\| at least the minimum effect); "<family> better, below the minimum meaningful effect"; "different but within ± the floor" (both rejected); "equivalent within ± the floor" (equivalence only); "inconclusive" (neither); within a family "greater than 0" or "less than 0" in place of "<family> better" | [design.md 4.9](design.md#49-pre-registration), item 1 |
| secondary family | a second Holm family of a question, its own section of the report, not used for the question's verdict: C1's sample-quality profile, C5's per-prefix differences, C6's 90th percentiles | [method.md 24.6](method.md#246-the-v11-report) |
| descriptive section | a section of the report with tables and no test: item 25, item 10's sweep, the warm-up robustness | [method.md 24.6](method.md#246-the-v11-report) |
| compute mark | a training budget in FLOPs at which both families are compared | [method.md 23.2](method.md#232-schedule-and-budget) |
| trunk | the run through warm-up and constant learning rate, from which every mark's branch starts; it continues as if no branch had run | [method.md 23.3](method.md#233-trunk-and-branches) |
| trunk point | the last trunk step not exceeding (1 − c) of a mark's FLOPs, c the cool-down fraction, where that mark's branch starts | [method.md 23.2](method.md#232-schedule-and-budget) |
| branch, cool-down | the branch runs from the trunk point to its mark with the learning rate cooled down to 0 by the 1-sqrt shape (the cool-down); its end is the cooled-down checkpoint, the only one compared | [method.md 23.3](method.md#233-trunk-and-branches) |
| noise floor | 1 times the blinded pooled SD, the second term of the minimum meaningful effect | [design.md 4.5](design.md#45-statistics) |
| equivalence bound | ± the practical floor of a metric, the bounds of its TOST; it does not use the pooled SD | [design.md 4.5](design.md#45-statistics) |
| log scale (C6) | C6's times, its floor ln(1.1) and its pooled SD are taken on the natural log of the time, so all are relative | [design.md 4.5](design.md#45-statistics) |
| best exact implementation | the implementation of a family's generation in which C6 measures it, declared before measuring: it draws the same characters as the full recomputation of the sequence for every character, with numbers equal within the tolerances of numerics.md; the key-value cache for the autoregressive model, the cached observed stream with thinking on the newest prediction only for the EBT | [design.md 4.9](design.md#49-pre-registration), item 16 |
| comparison line | the generation FLOPs of recomputing the whole sequence for every character, reported next to each family's own generation FLOPs | [method.md 25.7](method.md#257-generation-flops) |
| generation, own score (FLOPs, time) | the two steps of a sampler: drawing the characters, and scoring the finished sequence; C6 times the generation only, the own score is a cost of C3 | [method.md 25.2](method.md#252-sampling) |
| primary C1 value | the BPC of C1, for the EBT at the evaluated step count 4; other step counts are a secondary sweep | [method.md 25.1](method.md#251-family-adapters) |
| run record | the first line of a run's log: everything the run was started with; a resume must match it field by field | [method.md 23.5](method.md#235-the-log) |
| divergence | a non-finite loss or energy before an optimizer step: the run stops, records it and is not resumed | [method.md 23.4](method.md#234-resumption) |
| second-order step | a thinking step of training whose candidate gradient keeps its graph (`create_graph=True`) so that the loss differentiates through it: F + G + X FLOPs per row | [method.md 22.3](method.md#223-the-counts) |
| input-gradient-only step | a thinking step of training whose candidate gradient is detached (`create_graph=False`): F + G FLOPs per row, the products of an inference step | [method.md 22.3](method.md#223-the-counts) |
| entropy target | the entropy of held-out text cut to the sample length, at which every family's samples are compared in C2 | [method.md 25.3](method.md#253-entropy-and-its-target) |
| Holm family | the p-values that one Holm correction adjusts; each question of m comparisons has two: its m superiority p-values and its m TOST p-values | [method.md 24.4](method.md#244-welch-bonferroni-holm-and-equivalence) |
| replay buffer | the EBT's store of earlier final predictions, replayed as extra rows of each batch (⌊0.5 B⌋ per B fresh rows once full) | [method.md 23.1](method.md#231-accumulation-and-the-draw-rule) |
| knob | a family's inference-time setting of C2: best-of-N for the autoregressive model, thinking steps for the EBT | [method.md 25.2](method.md#252-sampling) |
| own score | a family's own cost at each generated position, lower is better, by which it chooses among candidates (C3): for the autoregressive model the negative log-likelihood of the drawn character; for the EBT the final-step energy of the optimized prediction given the characters before the position, so the drawn character enters only later positions and the last one no score | [method.md 25.1](method.md#251-family-adapters) |
| W | the number of warm-up optimizer steps, common to both families, fixed by the rule of item 7 | [design.md 4.9](design.md#49-pre-registration), item 7 |
