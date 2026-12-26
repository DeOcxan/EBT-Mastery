# Equipoise

- **Tested:** an independent reimplementation of the Energy-Based Transformer against same-size
  baselines, at equal parameters and equal training steps, on three small tasks.
- **Found:** in distribution, from 1 to 64 steps, thinking did not lower the error of any EBT
  that did not diverge, and the energy did not select better candidates on text or MNIST; the EBT
  was not better than its baseline at the settings fixed before the measurement.
- **Next:** from v1.1, the comparison of families at equal training compute on text8.
- **Status:** v1.0 is released (tag v1.0). v1.1 is in progress: its text8 data, FLOP accounting,
  training engine, sampling and inference knobs, metric suite and statistics are implemented and
  tested; no v1.1 model has been trained and there are no v1.1 results.

A project comparing text-generation families at equal training compute, under one protocol, at small
scale. v1.0 is its first step: an independent reimplementation of the Energy-Based Transformer,
compared with same-size baselines on three small tasks at equal parameters and equal training steps.
The comparison of families is built in the next versions (see [Roadmap](#roadmap)).

[![CI][ci-badge]][ci]
[![Licence: MIT][licence-badge]](LICENSE)
[![Python 3.12][python-badge]][python]
[![DOI][doi-badge]][doi]

[ci-badge]: https://github.com/DeOcxan/equipoise-lm/actions/workflows/ci.yml/badge.svg
[ci]: https://github.com/DeOcxan/equipoise-lm/actions/workflows/ci.yml
[licence-badge]: https://img.shields.io/badge/licence-MIT-blue.svg
[python-badge]: https://img.shields.io/badge/python-3.12-blue.svg
[python]: https://www.python.org/downloads/
[doi-badge]: https://zenodo.org/badge/1078664158.svg
[doi]: https://doi.org/10.5281/zenodo.24517958

## What this is

Papers on text generation report their families at different scales, on different data and under
different protocols, so their claims cannot be set side by side. The families include
autoregressive transformers and diffusion, flow, energy-based and recurrent-depth models.
Equipoise measures them under one protocol and at equal training compute, at a scale that anyone
can rerun on one machine. Hypotheses and decision rules are fixed before measuring. The project
asks how the families compare in quality, cost and return on inference-time compute, and whether
the central claim of each family's paper holds ([docs/design.md section
1.1](docs/design.md#11-main-question)).

v1.0 contributes the first family and the measurement machinery. It contains an independent
reimplementation of the Energy-Based Transformer (EBT) [EBT], whose gradients and thinking loop are
checked against finite differences. It asks seven questions about the EBT on three tasks with 5
seeds each. Five are answered by their rules (G1 to G5), G7 is answered in part, at equal
parameters and equal steps only, and G6 was not run. Every result file, checkpoint and table
needed to rerun them is published. Some v1.0 decisions were made after results had been seen, as
listed under [Limitations](#limitations).

The name: equipoise is the state of genuine uncertainty about which option is better, the
condition for a fair comparison.

## Findings of v1.0

Values are the mean over seeds 0–4 ± half-width of the 95% t-interval. The labels (a) to (c5), S1,
S2, I and the others are defined in the [glossary](docs/glossary.md).

- The reimplementation's gradients and thinking loop pass their checks against finite
  differences and hand-derived values
  ([G1](docs/questions.md#g1-is-the-implementation-faithful-to-the-method)).
- At equal parameters and equal training steps the EBT has the higher test BPC on text
  (2.332 ± 0.022 against 2.266 ± 0.020; the intervals do not overlap; G7 has no decision rule).
  On MNIST it has the lower PSNR at the authors' 2 inference steps, the comparison fixed before
  the measurement (27.00 ± 0.03 against 27.54 ± 0.04 dB), while it spends more compute per
  training step. The MNIST EBT was trained with 1 step, and at 1 inference step it reaches
  27.63 ± 0.05 dB, slightly above the baseline; that is not the comparison fixed before the
  measurement. On regression both predict near the mean of the two branches
  ([G7](docs/questions.md#g7-is-the-comparison-fair-at-equal-cost)).
- In distribution, from 1 to 64 steps, thinking did not lower the error of any EBT that did not
  diverge. Text bits per character stay within the seed spread from 1 to 64 inference steps,
  though they are slightly higher at 64 steps on every seed. MNIST PSNR falls from 1 step, the
  step count the model was trained with, to the authors' 2 inference steps and further beyond
  them
  ([G3](docs/questions.md#g3-how-does-error-scale-with-thinking)).

  ![Error against inference steps for text, MNIST and regression](results/g3_steps.png)

  *Error against 1 to 64 inference steps, mean over seeds 0–4 with the 95% interval as a band; the
  dotted line marks the evaluated step count (text 4, MNIST 2, regression 4). The text axis is
  zoomed: from 1 to 64 steps the bits per character rise by 0.014 (2.3208 to 2.3344). Regression r
  is on a log scale, with reference lines at r = 1 (between the branches) and r = 0.1 (on a branch);
  (c2) lies on (b).*
- The energy does not select better candidates on text or MNIST: choosing the lowest-energy
  candidate is worse than random selection
  ([G4](docs/questions.md#g4-does-energy-verify-answers)). Spearman ρ ranks test examples against
  each other by energy and error; best-of-N ranks the candidates for one example.
- The paper's out-of-distribution effect is not observed at this scale
  ([G5](docs/questions.md#g5-does-thinking-help-more-out-of-distribution)). Out of distribution
  the MNIST PSNR rises from 1 to 2 steps at every noise level.
- With two correct answers per input, the EBT trained with the paper's objective, (b), predicts
  near the mean of the two, as does (c2). The model (c1) diverged. (c3) does not reach a branch;
  the cause was not established. Only the models with objectives from outside the paper reach a
  branch: (a2), (c4) and (c5) each return, with their deterministic readout, one branch per input;
  sampled, (a2) also covers both branches
  ([G2](docs/questions.md#g2-why-use-an-energy)).

  ![Regression predictions of every model, seed 0](results/regression/g2/full/predictions.png)

  *Test data and predictions against x, seed 0: (a), (b) and (c2) predict near the mean, (c1)
  diverged, (c3) is scattered, and (a2), (c4) and (c5) lie on the branches.*

  | Label | Model |
  |---|---|
  | (a) | feed-forward regressor trained with mean squared error |
  | (a2) | mixture density network, trained by negative log-likelihood |
  | (b) | EBT with the paper's objective: S2 thinking, mean squared error of the final candidate |
  | (c1) | EBT trained with the contrastive energy loss alone |
  | (c2) | EBT trained with mean squared error plus the contrastive loss |
  | (c3) | EBT trained with the contrastive loss plus an energy-magnitude penalty |
  | (c4) | implicit behavioural cloning energy: InfoNCE training, derivative-free inference |
  | (c5) | IRED energy: a sequence of noised energy landscapes, annealed gradient inference |

  S1 detaches the candidate between thinking steps and averages the losses of all steps. S2 does
  not detach it, keeps the second-order graph of the final step only and uses the final step's
  loss. The other labels and quantities are in the [glossary](docs/glossary.md).

## Results

At equal parameters and equal training steps, test split, 5 seeds:

| Task | Metric | EBT | Baseline |
|---|---|---|---|
| Text, Tiny Shakespeare | bits per character, lower is better | 2.332 ± 0.022 (S2, 4 inference steps) | 2.266 ± 0.020 (causal Transformer) |
| MNIST denoising, noise 0.1 | PSNR in dB, higher is better | 27.00 ± 0.03 (S1, 2 inference steps) | 27.54 ± 0.04 (one-pass denoiser) |
| Regression, y = ±√x | branch distance r, lower is better | 0.979 ± 0.001, EBT (b) with mean squared error | 0.973 ± 0.002, feed-forward regressor (a) |

Sources: `results/text/lm/full/table.md`, `results/mnist/denoising/full/table.md` and
`results/regression/g2/full/table.md`. Per fresh training window the text EBT made about 4.49
forward and 4.49 first-order backward passes plus 1.50 second-order passes, against 1 and 1 for the
Transformer.

On MNIST at 1 inference step the EBT reaches 27.63 ± 0.05 dB, above the denoiser at 27.54 ± 0.04.
The comparison was fixed before measuring at the authors' 2 inference steps; the model was trained
with 1 step, so this is reported, not decided (`results/mnist/g3_g4/full/table.md`). On regression
both (a) and (b) predict near the mean of the two branches. Neither solves the task: (a) has the
lower mean r; no rule ranks them, and both are near r = 1.

Thinking, verification and out of distribution on text and MNIST
(`results/<task>/g3_g4/full/table.md` and `results/<task>/g5/full/table.md`). For MNIST the error
is the MSE, reported as PSNR (higher is better):

| Question and quantity | Text EBT, bits per character | MNIST EBT, PSNR in dB |
|---|---|---|
| G3, 1 inference step | 2.3208 ± 0.0218 | 27.6317 ± 0.0536 |
| G3, evaluated step count | 2.3318 ± 0.0222 (4 steps) | 27.0003 ± 0.0307 (2 steps) |
| G3, 64 steps | 2.3344 ± 0.0215 | 17.1189 ± 0.3812 |
| G4, Spearman ρ of energy and error, across test examples | 0.0482 ± 0.2094 | 0.6124 ± 0.0083 |
| G4, best-of-32 fraction of the oracle gain, among the candidates for one example | −0.450 ± 0.242 | −0.379 ± 0.025 |
| G5, I in distribution | −0.0095 ± 0.0060 | −10.2741 ± 0.9499 |
| G5, I out of distribution | −0.0003 ± 0.0074 | −0.2149 ± 0.1340 (noise 0.2) |
| G5, outcome | 3 | 3 |

Regression EBTs and energies (`results/regression/g3_g4/full/table.md` and
`results/regression/g5/full/table.md`):

| Model | G3 ranges of r | G4 Spearman ρ | G4 best-of-32 fraction | G5 outcome |
|---|---|---|---|---|
| (b) | rising 1–4, flat 4–64 | −0.1694 ± 0.1290 | 0.003 ± 0.050 | 3 |
| (c1), diverged | falling 1–16, flat 16–64 | 0.8650 ± 0.0447 | 1.000 ± 0.000 | 4 |
| (c2) | rising 1–4, flat 4–64 | 0.0168 ± 0.2449 | −0.020 ± 0.044 | 3 |
| (c3) | rising 1–2, flat 2–64 | 0.1674 ± 0.3707 | −2.049 ± 2.490 | 3 |
| (c4) | no step count | −0.2358 ± 0.1165 | 0.020 ± 0.040 | not measured |
| (c5) | no step count | 0.0850 ± 0.4003 | −0.558, 1 of 5 seeds defined | not measured |

- G3. The range rule calls the text curve flat, as it compares the curve with the spread across
  seeds. G5 compares 1 and 64 steps within each seed. On all 5 seeds the bits per character at 64
  steps are higher than at 1 step, so the paired comparison detects a small degradation
  ([G3](docs/questions.md#g3-how-does-error-scale-with-thinking)).
- G4. For the regression models that did not diverge, ρ is about 0 or negative, and best-of-32 by
  lowest energy is not better than random. Only (c1), the diverged model, selects as well as the
  oracle. On text and MNIST selection by energy is worse than random
  ([G4](docs/questions.md#g4-does-energy-verify-answers)).
- G5. The outcomes are those of [docs/method.md section
  20.2](docs/method.md#202-relative-improvement-its-interval-and-the-outcome). For text the report
  words outcome 3 as "Thinking degrades the result in distribution and out of distribution on
  average; the relative degradation out of distribution is not measurably different. This is not
  the paper's effect." In plain terms, I_ID is below 0 over its whole interval; the I_OOD interval
  contains 0, so no effect is observed out of distribution
  ([G5](docs/questions.md#g5-does-thinking-help-more-out-of-distribution)).
- G6, the training-component ablations, was not run in v1.0. It moves to W5 in v1.1 (planned).
- G7 was measured only at equal parameters and equal steps (the first table). Its part at equal
  cost and its plots are planned for v1.1.

### Comparison with the paper's numbers

The paper's numbers are not directly comparable with these. Its language models use the
GPT-NeoX-20B tokenizer at context length 256 ([EBT] Table D.2), and its thinking experiments use
the xxs size, 384 wide and 6 layers deep ([EBT] Appendix D.1.2, Table D.1; see
[docs/method.md section 13](docs/method.md#13-disagreements), D5). This project's 384 × 6 is that
shape (6 layers, width 384, 6 heads of width 64, as in the authors' `model/model_utils.py`) with
the code's 4D SwiGLU feed-forward (`ffn_dim_multiplier` default 4.0 in `train_model.py`): about
14.16M non-embedding parameters, not Table D.1's 6.18M, which assumes "no FFN multiplier (FFN
dimension being equal to the embedding dimension)" ([EBT] §D.1.1). The authors' image code works on
three RGB channels ([docs/method.md section 4.2](docs/method.md#42-images)). This project uses
characters of Tiny Shakespeare, one-channel MNIST and a regression task, at smaller sizes. The
implementation is checked against the authors' code, with every difference and corrections 13.1
to 13.4 in [docs/method.md section 13](docs/method.md#13-disagreements). Its gradients are
checked against finite differences
([G1](docs/questions.md#g1-is-the-implementation-faithful-to-the-method)). The paper's claims are
compared one by one in the [claims table](docs/questions.md#the-ebt-papers-claims-w2) of
docs/questions.md. The negative results hold at this scale and may not transfer to the paper's
scale ([Limitations](#limitations)).

## Limitations

v1.0 is small. It has one model size and one dataset per task, about 8.2 passes over Tiny
Shakespeare, and equal training steps rather than equal compute. Several best checkpoints are at
or near the last step, the searches used one seed, several chosen hyperparameters lie at an edge
of their search grid, and the intervals cover training randomness only. Everything ran on one
machine, whose MPS runs are not bit-reproducible. The full list, including the decisions and
revisions made after results had been seen, is in [docs/questions.md, Limitations and threats to
validity](docs/questions.md#limitations-and-threats-to-validity).

## Quick start

Tested on Python 3.12. macOS on Apple silicon (MPS):

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
```

Linux, CPU only:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
pip install -r requirements.txt
pip install --no-deps -e .
```

Data (not in the repository; sources, checksums and terms in
[docs/reproducing.md](docs/reproducing.md#data)):

```sh
mkdir -p data/mnist/raw data/text/raw
curl -L -o data/mnist/raw/train-images-idx3-ubyte.gz https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
curl -L -o data/mnist/raw/t10k-images-idx3-ubyte.gz https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
curl -L -o data/text/raw/tinyshakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
curl -L -o data/text/raw/pg1342.txt https://gutenberg.pglaf.org/cache/epub/1342/pg1342.txt
```

`pg1342.txt` is Pride and Prejudice from Project Gutenberg. It is used only as out-of-distribution
text: for the out-of-distribution BPC of the text final runs and for G5.

The v1.0 checkpoints come from the GitHub release v1.0 and are checked and unpacked in the root
of a checkout of the tag v1.0 (below). The check against the result files is in
[docs/reproducing.md](docs/reproducing.md#the-v10-checkpoints). With the GitHub command-line tool
(which needs `gh auth login` once):

```sh
gh release download v1.0 --repo DeOcxan/equipoise-lm
shasum -a 256 -c SHA256SUMS
for f in checkpoints-*-full.tar.gz; do tar -xzf "$f"; done
```

Or with curl, and `sha256sum` on Linux:

```sh
base=https://github.com/DeOcxan/equipoise-lm/releases/download/v1.0
for f in SHA256SUMS checkpoints-regression-g2-full.tar.gz checkpoints-mnist-denoising-full.tar.gz checkpoints-text-lm-full.tar.gz; do
  curl -LO "$base/$f"
done
sha256sum -c SHA256SUMS
for f in checkpoints-*-full.tar.gz; do tar -xzf "$f"; done
```

Regenerate the reports, tables and figures of the report tools from the committed per-seed files.
These tools need no checkpoints or data, while the experiments do ([docs/reproducing.md, Every
published file](docs/reproducing.md#every-published-file-and-how-it-is-made)):

```sh
python -m tools.regression_g2_report results/regression/g2/full
python -m tools.mnist_report results/mnist/denoising/full
python -m tools.text_report results/text/lm/full
python -m tools.g5_report
python -m tools.g3_figure
```

The v1.0 results are reproduced at the tag v1.0 with the checkpoints of the v1.0 release: the
current code refuses checkpoints written by other code, by design, and the v1.0 checkpoints carry
the code fingerprints of the tag. To rerun G3, G4 and G5 for text into a new directory and report
G5 from it: check out the tag next to this repository, install it in its own environment, put the
data and the v1.0 checkpoints into it, and run there. At the tag the package is named `ebt`; on
Linux, install the CPU-only torch wheel first (the commented line) and use `--device cpu` instead
of `--device mps`:

```sh
git clone --branch v1.0 https://github.com/DeOcxan/equipoise-lm.git ../equipoise-lm-v1.0
cd ../equipoise-lm-v1.0
python3 -m venv .venv
source .venv/bin/activate
# Linux, CPU only: pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
pip install -r requirements.txt
pip install --no-deps -e .
mkdir -p data/mnist/raw data/text/raw
curl -L -o data/mnist/raw/train-images-idx3-ubyte.gz https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
curl -L -o data/mnist/raw/t10k-images-idx3-ubyte.gz https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
curl -L -o data/text/raw/tinyshakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
curl -L -o data/text/raw/pg1342.txt https://gutenberg.pglaf.org/cache/epub/1342/pg1342.txt
gh release download v1.0 --repo DeOcxan/equipoise-lm
shasum -a 256 -c SHA256SUMS
for f in checkpoints-*-full.tar.gz; do tar -xzf "$f"; done
python -u -m ebt.experiments.inference_g3_g4 --task text --tier full --device mps --output ../equipoise-rerun/text/g3_g4/full
python -u -m ebt.experiments.inference_g5 --task text --tier full --device mps --output ../equipoise-rerun/text/g5/full
python -m tools.g5_report --results ../equipoise-rerun --tasks text
```

Time, on the Apple M5 Mac of v1.0: the report tools take seconds; G3/G4 takes about 38 minutes for
text, 23 for MNIST and about an hour for regression (49 minutes of it IBC), and G5 about 17 minutes
for text, 38 for MNIST and under a minute for regression; retraining the text models (search and
final runs) is projected at about 7 h on MPS. The CPU durations were not measured. The checkpoint
download is about 266 MB.

The commands for every task and stage are in [docs/reproducing.md](docs/reproducing.md). It also
explains what is overwritten, `--reuse-stale`, the fingerprints, the durations and the tests.

## Repository map

- `src/equipoise/` holds the package, in layers from the bottom: infrastructure (`runtime`, the
  version, the fingerprint, result files, statistics, configuration and checkpoints), `data`,
  `compute` (pass and FLOP accounting), `energy` (the energy contract and the thinking loop),
  `models`, `training` and `inference`, `tasks`, and `experiments`; `tools/` is the top layer. A
  module imports only from its own layer and those below ([docs/method.md, Code
  structure](docs/method.md#code-structure)).
- `tools/` holds the report scripts that write the tables and plots, and the measurement tools.
- `tests/` holds the test suite. The tests marked `mps` run on Apple MPS only.
- `results/` holds one JSON file per run, with the tables and plots generated from them.
- `docs/` holds the design, the questions and answers, the method, and how to rerun everything.
- `CHANGELOG.md` lists the decisions and revisions of each version with their dates.

## Documentation map

- [docs/design.md](docs/design.md): the main question, the families, the protocol, the
  pre-registration lists, the metrics, the versions and the references.
- [docs/questions.md](docs/questions.md): the principles, the questions, the v1.0 answers and
  their limitations.
- [docs/method.md](docs/method.md): the code structure, the implementation of the EBT and of the
  v1.0 experiments, with the points where the EBT paper and the authors' code disagree, and the
  v1.1 text8 data, FLOP accounting, training engine, statistics, sampling and inference knobs,
  and metric suite.
- [docs/numerics.md](docs/numerics.md): floating-point types, tolerances and reproducibility.
- [docs/reproducing.md](docs/reproducing.md): installation, data (with the v1.1 text8 data),
  checkpoints, rerun commands, outputs, figures, durations and tests.
- [docs/glossary.md](docs/glossary.md): model labels, training modes, questions and quantities,
  and the v1.1 terms.
- [CHANGELOG.md](CHANGELOG.md): the decisions and revisions of each version, with dates and
  reasons.

## Roadmap

From [docs/design.md section 6](docs/design.md#6-versions); v1.1 is in progress, the later
versions are planned:

- v1.1 (in progress): the autoregressive and EBT families at equal training compute on text8,
  questions C1 to C7.
- v1.2: MDLM, FLM with FMLM, and recurrent depth, with C8 and the DeepCrossAttention pilot (C9).
- v1.3: Duo and BD3-LM, and the comparison of distilled few-step models.
- v1.4: larger models, the compute-optimal frontier (C10), TinyStories at the character level;
  the key v1.1 runs repeated without gradient accumulation, as a check that accumulation changed
  no result beyond a tolerance measured and recorded in docs/numerics.md before the comparison.

## Citation

See [CITATION.cff](CITATION.cff). Release v1.0 is code version 0.1.0. The version is held in
`src/equipoise/version.py`, which is excluded from every code fingerprint. Until the release of
v1.1 it is the development release 0.2.0.dev0 (PEP 440), so that v1.1 runs made before the release
do not record 0.1.0; the release of v1.1 will be 0.2.0
([docs/reproducing.md](docs/reproducing.md#installation)).
The DOI 10.5281/zenodo.24517958 cites all versions; release v1.0 has its own DOI
10.5281/zenodo.24517959, which the entry below cites.

```bibtex
@software{mokrushin_equipoise_2026,
  author  = {Mokrushin, Artyom},
  title   = {Equipoise},
  version = {1.0},
  year    = {2026},
  url     = {https://github.com/DeOcxan/equipoise-lm},
  doi     = {10.5281/zenodo.24517959},
  license = {MIT}
}
```

## Licence

MIT, see [LICENSE](LICENSE).

## Reimplemented in v1.0

[EBT] A. Gladstone, G. Nanduru, M. M. Islam, P. Han, H. Ha, A. Chadha, Y. Du, H. Ji, J. Li,
T. Iqbal. Energy-Based Transformers are Scalable Learners and Thinkers. arXiv:2507.02092, v1,
2 July 2025; ICLR 2026 (oral). <https://arxiv.org/abs/2507.02092>,
<https://iclr.cc/virtual/2026/oral/10008833>

Authors' code: <https://github.com/alexiglad/EBT> (Apache-2.0). The EBT of this repository is a
reimplementation from the paper and that code, and no code from it is copied. The references of
every other family are in [docs/design.md](docs/design.md#references).
