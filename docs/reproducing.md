# Reproducing v1.0, and the v1.1 data

How to install the code, get the data and the v1.0 checkpoints, regenerate the published files,
rerun the experiments and compare a rerun with the committed results. The data section also covers
the download of text8, the data of v1.1, which no v1.1 experiment uses yet. The results themselves
are summarized in the [README](../README.md) and answered in [questions.md section
C](questions.md#c-the-v10-answers).

## Installation

Tested on Python 3.12 (3.12.8 on macOS, Apple silicon; 3.12 on Linux x86_64 in continuous
integration); `requires-python` is `>=3.12`. Run every command from the repository root: the
default paths of the data, the results and the checkpoints are relative to the working directory
(`data/`, `results/`, `checkpoints/`), and the tools are run as modules of the `tools` package of
the repository root (`python -m tools.<name>`). Started in another directory, an experiment or a
report tool stops before it reads or writes anything and names the directory; the root is the
directory whose `pyproject.toml` names the project `equipoise-lm`.

macOS on Apple silicon (MPS):

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
```

Linux, CPU only, with the CPU-only PyTorch wheel installed first:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
pip install -r requirements.txt
pip install --no-deps -e .
```

`requirements.txt` pins every package, including the dependencies of the dependencies. Both
blocks install the package `equipoise` (`src/equipoise`) in editable mode (`-e`). `pyproject.toml`
lists torch, numpy and matplotlib at the pinned versions, and `pip install -e '.[dev]'` adds pytest
and ruff. On an NVIDIA GPU, the extra `cuda` (nvidia-ml-py 13.615.71 for NVML's readings, Zeus 0.17.0 for
the GPU's energy counter) and the CUDA build of torch are installed from `requirements-cuda.txt`,
which pins them with Zeus's dependencies for Linux x86_64 ([Running v1.1 on an NVIDIA GPU
(RunPod)](#running-v11-on-an-nvidia-gpu-runpod)); without nvidia-ml-py the NVML figures are null
with the reason; the energy measurement of item 23 (method.md section 26.11) reads the GPU's
energy counter through it.

The checkpoints are read from and written to directories relative to the working directory
([How the experiments treat existing files](#how-the-experiments-treat-existing-files)), so an
editable and a non-editable install (`pip install .`) write to the same place. Install it
editable, as continuous integration does: pytest puts `src` first on the path (`pythonpath` in
`pyproject.toml`), but a tool a test starts in a child process (`python -m tools...`) imports the
installed `equipoise`, and the tools take its location as the repository's
(`tools/tool_fingerprint.py`): with a non-editable install they refuse ("is not a module of
tools/"). The v1.0 experiments take
`--device mps` and `--device cpu` only, and on Linux every v1.0 command uses `--device cpu`. The
v1.1 text8 experiments and the Stage 1 measurements take `--device cuda` and `--device cpu` only:
v1.1 runs on CUDA (owner, 2026-12-31), on an NVIDIA GPU with the CUDA environment of
`requirements-cuda.txt`, and the CPU serves the tests and the computations that do not depend on
the machine ([Running v1.1 on an NVIDIA GPU
(RunPod)](#running-v11-on-an-nvidia-gpu-runpod); method.md section 26.12).

Package name and version. The distribution is named `equipoise-lm` and the import package
`equipoise`. In release v1.0 the import package was named `ebt`, after the EBT implementation the
project started as; the tag v1.0 and the Zenodo record keep that name. It was renamed after v1.0 so
that no family gives its name to the project (CHANGELOG.md). The rename changed the source files and
with them the code fingerprint of every experiment, so the v1.0 results and checkpoints carry
fingerprints of the code at the tag v1.0. The committed v1.0 result files record the code version
under the key `ebt` of their `environment` field, and they are not rewritten; files written since
the rename record it under the key `equipoise`. Release v1.0 is code version 0.1.0. Until the
release of v1.1 the version is the PEP 440 development release 0.2.0.dev0, so that v1.1 runs made
before the release do not record 0.1.0; it becomes 0.2.0 at the release
([design.md section 4.9](design.md#49-pre-registration)). The version is held in
`src/equipoise/version.py`, which is excluded from every code fingerprint.

## Data

The data are not in the repository and are not redistributed. Each file is checked by its SHA-256
before use; a file with another checksum is refused.

| File | Expected path | Source | Licence or terms |
|---|---|---|---|
| MNIST training images | `data/mnist/raw/train-images-idx3-ubyte.gz` | <https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz> (the mirror listed by torchvision) | the source page, Y. LeCun, C. Cortes and C. J. C. Burges, <https://yann.lecun.com/exdb/mnist>, states no licence; the Hugging Face dataset card lists MIT (<https://huggingface.co/datasets/ylecun/mnist>); downloaded from the PyTorch mirror in the Source column; not redistributed here |
| MNIST test images | `data/mnist/raw/t10k-images-idx3-ubyte.gz` | <https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz> | as above |
| Tiny Shakespeare | `data/text/raw/tinyshakespeare.txt` | <https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt>; the file is `input.txt` in its source and is saved under the expected name | Shakespeare's text is in the public domain; the char-rnn repository that distributes the file has no licence file ([Tiny Shakespeare], method.md section 18.1) |
| Pride and Prejudice (out-of-distribution text) | `data/text/raw/pg1342.txt` | <https://gutenberg.pglaf.org/cache/epub/1342/pg1342.txt> | public domain in the USA; use of the file is subject to the Project Gutenberg terms (<https://www.gutenberg.org/policy/license.html>) |
| text8 (v1.1; not used in v1.0) | `data/text8/text8.zip` and the extracted `data/text8/text8` | <http://mattmahoney.net/dc/text8.zip>, described at <https://mattmahoney.net/dc/textdata.html> ([design.md, References](design.md#references)) | the text is derived from English Wikipedia, whose text is licensed under CC BY-SA and the GFDL |

```sh
mkdir -p data/mnist/raw data/text/raw
curl -L -o data/mnist/raw/train-images-idx3-ubyte.gz https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
curl -L -o data/mnist/raw/t10k-images-idx3-ubyte.gz https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
curl -L -o data/text/raw/tinyshakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
curl -L -o data/text/raw/pg1342.txt https://gutenberg.pglaf.org/cache/epub/1342/pg1342.txt
```

text8 is fetched and extracted by the package, which checks the size and SHA-256 of the zip and
the length, symbols and SHA-256 of the extracted file (method.md section 21.1). Run it from the
repository root; it stops before it writes anything elsewhere:

```sh
python -m tools.download_text8
```

The SHA-256 values of the MNIST files are in `src/equipoise/tasks/mnist.py` (`SHA256`); those of the
two text files are in `src/equipoise/tasks/text.py` and are listed in method.md section 18.1; those
of text8 are in `src/equipoise/tasks/text8.py` and method.md section 21.1. The files from the first
four sources matched them on 23 November 2026, and the text8 files on 25 November 2026. The
Gutenberg file used in v1.0 was downloaded on 20 November 2026; if the source changes the file, its
checksum differs and the text task refuses it. The regression task generates its data and needs no
file.

## The v1.0 checkpoints

The checkpoints are not committed. They are published as three archives with the GitHub release
v1.0, one per task, each holding `checkpoints/<experiment>/full/` with its repository-relative
path, and a file `SHA256SUMS`:

| Archive | Contents | Size |
|---|---|---|
| `checkpoints-regression-g2-full.tar.gz` | `checkpoints/regression_g2/full/`, 40 checkpoints | 716 733 bytes |
| `checkpoints-mnist-denoising-full.tar.gz` | `checkpoints/mnist_denoising/full/`, 10 checkpoints | 30 546 731 bytes |
| `checkpoints-text-lm-full.tar.gz` | `checkpoints/text_lm/full/`, 10 checkpoints | 234 851 899 bytes |

With the GitHub command-line tool, in the repository root:

```sh
gh release download v1.0 --repo DeOcxan/equipoise-lm
shasum -a 256 -c SHA256SUMS
for f in checkpoints-*-full.tar.gz; do tar -xzf "$f"; done
```

Without it, with curl, and with `sha256sum` on Linux:

```sh
base=https://github.com/DeOcxan/equipoise-lm/releases/download/v1.0
for f in SHA256SUMS checkpoints-regression-g2-full.tar.gz checkpoints-mnist-denoising-full.tar.gz checkpoints-text-lm-full.tar.gz; do
  curl -LO "$base/$f"
done
sha256sum -c SHA256SUMS
for f in checkpoints-*-full.tar.gz; do tar -xzf "$f"; done
```

Then check every unpacked checkpoint against the SHA-256 recorded in the result files:

```sh
python3 - <<'EOF'
import hashlib, json, pathlib
recorded = {}
for f in pathlib.Path("results").rglob("*.json"):
    c = json.loads(f.read_text()).get("checkpoint")
    if isinstance(c, dict) and "sha256" in c:
        recorded.setdefault(c["path"], set()).add(c["sha256"])
bad = [p for p, s in recorded.items()
       if not pathlib.Path(p).exists() or {hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()} != s]
print(f"{len(recorded) - len(bad)} of {len(recorded)} checkpoints match the result files")
for p in bad: print("MISMATCH or missing:", p)
raise SystemExit(1 if bad else 0)
EOF
```

It prints "45 of 45 checkpoints match the result files". The SHA-256 of a checkpoint is recorded
in the G3/G4 and G5 result files (`checkpoint.sha256`), so it covers the 45 checkpoints that G3,
G4 or G5 evaluate. The 15 baseline checkpoints (`regressor-seed*.pt`, `denoiser-seed*.pt`,
`transformer-seed*.pt`) are not evaluated there. Their training result files record only their
path (`code.checkpoint`), and only `SHA256SUMS` covers them.

## Every published file and how it is made

Every file under `results/` comes from one of the commands below. Only the report tools work from
the committed result files alone. The experiments themselves need the data, and the inference
experiments also need the checkpoints.

| Published files | Command | Needs checkpoints and data |
|---|---|---|
| `results/regression/g2/full/`: `table.md`, `predictions.png`, `energy_*.png`, `density_mdn.png` | `python -m tools.regression_g2_report results/regression/g2/full` | no |
| `results/mnist/denoising/full/`: `table.md`, `examples.png`, `validation.png` | `python -m tools.mnist_report results/mnist/denoising/full` | no |
| `results/text/lm/full/`: `table.md`, `samples.md`, `validation.png` | `python -m tools.text_report results/text/lm/full` | no |
| `results/<task>/g5/full/`: `g5.json`, `table.md` | `python -m tools.g5_report` | no |
| `results/g3_steps.png` | `python -m tools.g3_figure` | no |
| per-seed results, `search.json` and `search/` of `results/regression/g2/full/`, `results/mnist/denoising/full/` and `results/text/lm/full/` | `python -u -m equipoise.experiments.regression_g2`, `mnist_denoising` or `text_lm` ([below](#rerunning-the-final-runs-without-overwriting-v10)) | data (MNIST and text); writes the checkpoints |
| `results/<task>/g3_g4/full/`: per-seed results, `summary.json`, `table.md` | `python -u -m equipoise.experiments.inference_g3_g4` ([below](#rerunning-g3-g4-and-g5-from-the-checkpoints)) | checkpoints and data |
| `results/<task>/g5/full/` (MNIST: `noise-<level>/`): per-seed results, `summary.json` | `python -u -m equipoise.experiments.inference_g5` ([below](#rerunning-g3-g4-and-g5-from-the-checkpoints)) | checkpoints and data |
| `results/text/measurements-2026-11-20/` | a measurement script that is not in the repository (method.md section 18.8) | an MPS device |
| `results/text/measurements-2026-11-21/budget/` | `python -m tools.text_budget OUTPUT_DIR` (method.md sections 18.7 and 18.8); `section-18.8.md` is regenerated as [below](#regenerating-section-188md) | an MPS device to measure; none to regenerate |
| `results/text/measurements-2026-11-21/mps-gradients/` | `python -m tools.mps_text_gradients measure > mps-diag.jsonl`, then `python -m tools.mps_text_gradients decide mps-diag.jsonl > mps-decision.txt` ([numerics.md](numerics.md#tolerance-policy)) | an MPS device to measure; none to decide |

The regression task generates its data, so its training needs nothing; only its G3, G4 and G5
runs need the checkpoints. To regenerate the files of the report tools:

```sh
python -m tools.regression_g2_report results/regression/g2/full
python -m tools.mnist_report results/mnist/denoising/full
python -m tools.text_report results/text/lm/full
python -m tools.g5_report
python -m tools.g3_figure
```

`tests/test_published_reports.py` regenerates every `table.md` and the JSON reports, the
`summary.json` of G3 and G4, the `summary.json` of every G5 directory, the `g5.json` of G5 and
`samples.md`, from the committed per-seed files into a temporary directory. It compares each
with the committed file, JSON value by value with the same type and floats to a relative 1e-12,
text character by character, on the CPU without checkpoints or data. It also compares every
`tried` entry of each `search.json` with its file under `search/`, and checks the SHA-256 of
every input (every file of the manifest's directories other than the regenerated reports and
the figures: the per-seed result files, the `search.json` files, the search entries under
`search/` and the measurement files) against the committed manifest
`tests/data/v1_0_inputs.sha256`; files of other directories, such as those of v1.1 runs, are not
part of it. It does not compare the
figures.

### Regenerating section-18.8.md

`section-18.8.md` is regenerated without measuring, by the procedure of [method.md section
18.8](method.md#188-timings-and-the-chosen-setting): copy the folder into a temporary directory,
apply the rule there with `--measure-command false`, and copy `section-18.8.md` back.

```sh
copy=$(mktemp -d)
cp -R results/text/measurements-2026-11-21/budget/. "$copy"
python -m tools.text_budget "$copy" --measure-command false
cp "$copy/section-18.8.md" results/text/measurements-2026-11-21/budget/
```

Do not run the tool on `results/` itself: it would rewrite `memory.json` and add `timing.log`
there.

## How the experiments treat existing files

`src/equipoise/experiments/runner.py`:

- Paths (`src/equipoise/experiments/cli.py`). Without `--output`, results go to this repository,
  in place over the v1.0 files: `results/regression/g2/full/`, `results/mnist/denoising/full/` and
  `results/text/lm/full/`, and checkpoints to `checkpoints/regression_g2/full/`,
  `checkpoints/mnist_denoising/full/` and `checkpoints/text_lm/full/`. With `--output DIR`, results
  go to `DIR` and checkpoints to `DIR/checkpoints/`. `--checkpoints DIR` sets the checkpoint
  directory in both cases. The training experiments write their checkpoints there; G3, G4 and G5
  read them from there.
- A search configuration whose file exists is not run again. A final run is skipped only if its
  result file holds the chosen configuration and the current code fingerprint and its checkpoint
  exists with that fingerprint. Otherwise it is trained again and both files are replaced, except
  a result file written by other code, such as a published v1.0 file: that stops the stage before
  any work, with or without `--reuse-stale`, unless `--replace-other-code` is given (below).
- Code fingerprint: every search entry, choice and result file records the SHA-256 of the source
  files that compute it (`src/equipoise/fingerprint.py`; method.md section 16.6). An entry or choice
  with another fingerprint or none is stale.
- A stage that would use a stale search entry or choice stops before any work and lists them.
  With `--reuse-stale` it uses them as they are, without recomputing them, and records the reuse:
  the search stage in `reused_stale_files` of search.json; the final stage in
  `code.reused_stale_files` of each per-seed result file, for that file's model; G3, G4 and G5 in
  `reused_stale_files` of their summary.json.

Warning: a final or full rerun with `--replace-other-code` and without `--output` and
`--checkpoints`, on a machine that holds the v1.0 checkpoints, overwrites them. That makes the v1.0 G3, G4 and G5 results stale (they belong to
the old checkpoints) and removes the checkpoints that G3, G4 and G5 use.

## Rerunning the final runs without overwriting v1.0

The v1.0 final runs of all three tasks reused searches written by other code. The regression and
MNIST searches were recorded before code fingerprints existed. The text search was recorded under
the fingerprint f448d4e81408, which differs from the text code of the tag v1.0 by one line of
`generate()`
(method.md section 18.5). Every v1.0 final result file lists them in `code.reused_stale_files`, so
`--reuse-stale` is needed to rerun the final runs from the v1.0 searches.

To rerun them without touching the v1.0 files:

1. Copy each experiment's `search.json` and `search/` into a new output directory.
2. Run `--stage final --reuse-stale` with `--output` set to that directory, and the report tool on
   it. The checkpoints go to `checkpoints/` inside that directory, not to `checkpoints/` of the
   repository.

```sh
for e in regression/g2 mnist/denoising text/lm; do
  mkdir -p "../equipoise-rerun/$e/full"
  cp -R "results/$e/full/search.json" "results/$e/full/search" "../equipoise-rerun/$e/full/"
done

python -u -m equipoise.experiments.regression_g2 --tier full --device cpu --stage final --reuse-stale --output ../equipoise-rerun/regression/g2/full
python -m tools.regression_g2_report ../equipoise-rerun/regression/g2/full

python -u -m equipoise.experiments.mnist_denoising --tier full --device mps --stage final --reuse-stale --output ../equipoise-rerun/mnist/denoising/full
python -m tools.mnist_report ../equipoise-rerun/mnist/denoising/full

python -u -m equipoise.experiments.text_lm --tier full --device mps --stage final --reuse-stale --output ../equipoise-rerun/text/lm/full
python -m tools.text_report ../equipoise-rerun/text/lm/full
```

On Linux use `--device cpu` for MNIST and text as well. The new checkpoints are written to
`../equipoise-rerun/<experiment directory>/full/checkpoints/`; to evaluate them, run G3, G4 and G5
with the commands of the current code below.

Without `--output` the commands would write the results in place, over the v1.0 files: they stop
before any work at the v1.0 final result files, unless `--replace-other-code` is given.
`--stage search` or `--stage all` would stop at the stale search entries. With `--reuse-stale`
and `--replace-other-code` they would also run, under the current code, the regression
configurations that v1.0 recorded only in `search.json` (models (a), (b), (c1) and (c2)). In a new directory without the copied search, `--stage all` runs
the whole search under the current code and then the final runs with its choice. That is not what
v1.0 ran, and the choice may differ.

## Rerunning G3, G4 and G5 from the checkpoints

The v1.0 results are reproduced at the tag v1.0 with the checkpoints of the v1.0 release. The
current code refuses checkpoints written by other code, by design: the v1.0 checkpoints carry the
code fingerprints of the tag v1.0 ([Installation](#installation), package name and version), and
the commands of the current code below stop on them and list them. Check out the tag next to this
repository, install it in its own environment as in its Installation section (on Linux with the
CPU-only wheel first), put the data into its `data/` as in [Data](#data) and the v1.0 checkpoints
into its root as in [The v1.0 checkpoints](#the-v10-checkpoints), and run there:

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
python -u -m ebt.experiments.inference_g3_g4 --task regression --tier full --device cpu --output ../equipoise-rerun/regression/g3_g4/full
python -u -m ebt.experiments.inference_g3_g4 --task mnist --tier full --device mps --output ../equipoise-rerun/mnist/g3_g4/full
python -u -m ebt.experiments.inference_g3_g4 --task text --tier full --device mps --output ../equipoise-rerun/text/g3_g4/full
python -u -m ebt.experiments.inference_g5 --task regression --tier full --device cpu --output ../equipoise-rerun/regression/g5/full
python -u -m ebt.experiments.inference_g5 --task mnist --tier full --device mps --output ../equipoise-rerun/mnist/g5/full
python -u -m ebt.experiments.inference_g5 --task text --tier full --device mps --output ../equipoise-rerun/text/g5/full
python -m tools.g5_report --results ../equipoise-rerun
```

At the tag the package is named `ebt`. On Linux use `--device cpu` for MNIST and text.

The commands of the current code evaluate checkpoints written by the current code, for example
those of a rerun of the final runs (previous section): questions G3 and G4 on the final
checkpoints, without training (method.md section 19). They read the checkpoints from the
directory given with `--checkpoints`. Without `--checkpoints`, they read them from
`OUTPUT/checkpoints/` when `--output OUTPUT` is given, and from the three `checkpoints/`
directories above when neither is given. Always write a rerun to a new directory with
`--output`, so that the committed v1.0 results stay as they are. For the checkpoints of a rerun of
the final runs (previous section):

```sh
python -u -m equipoise.experiments.inference_g3_g4 --task regression --tier full --device cpu --checkpoints ../equipoise-rerun/regression/g2/full/checkpoints --output ../equipoise-rerun/regression/g3_g4/full
python -u -m equipoise.experiments.inference_g3_g4 --task mnist --tier full --device mps --checkpoints ../equipoise-rerun/mnist/denoising/full/checkpoints --output ../equipoise-rerun/mnist/g3_g4/full
python -u -m equipoise.experiments.inference_g3_g4 --task text --tier full --device mps --checkpoints ../equipoise-rerun/text/lm/full/checkpoints --output ../equipoise-rerun/text/g3_g4/full
```

Question G5 (method.md section 20) repeats G3 on out-of-distribution data and compares the
relative improvement from thinking in and out of distribution. Write it to the same new tree, and
run the G5 report on that tree with `--results`:

```sh
python -u -m equipoise.experiments.inference_g5 --task regression --tier full --device cpu --checkpoints ../equipoise-rerun/regression/g2/full/checkpoints --output ../equipoise-rerun/regression/g5/full
python -u -m equipoise.experiments.inference_g5 --task mnist --tier full --device mps --checkpoints ../equipoise-rerun/mnist/denoising/full/checkpoints --output ../equipoise-rerun/mnist/g5/full
python -u -m equipoise.experiments.inference_g5 --task text --tier full --device mps --checkpoints ../equipoise-rerun/text/lm/full/checkpoints --output ../equipoise-rerun/text/g5/full
python -m tools.g5_report --results ../equipoise-rerun
```

On Linux use `--device cpu` for MNIST and text. `tools/g5_report.py` reads the in-distribution G3
results from `<results>/<task>/g3_g4/full/` and the out-of-distribution results from
`<results>/<task>/g5/full/` (MNIST: one subdirectory `noise-<level>/` per level). It checks that
both come from the same checkpoint (equal checkpoint records: path, SHA-256 and the fingerprint
of the training code), that neither has a row limit, and that every out-of-distribution file of
the report carries one and the same `inference_g5` fingerprint and every in-distribution file one
and the same G3 fingerprint, which need not be the current code's, so the v1.0 files stay
reportable. It writes `g5.json` and `table.md` into `<results>/<task>/g5/full/`.

Without `--output` these commands write into `results/`. A result is current only for the
checkpoint it was computed on (path, fingerprint and SHA-256). After a retraining the committed G3,
G4 and G5 results are stale: the command without `--output` stops and lists them, and with
`--reuse-stale` it keeps them unchanged instead of recomputing them.

No run replaces a file written by other code that it would otherwise write again: a final result
file of a training experiment (`<model>-seed<seed>.json`), its `search.json`, or the
`summary.json` of G3, G4 or G5, such as the published v1.0 files. A run that would replace one,
with or without `--reuse-stale`, stops before any work and lists them; with the stage `all` the
final result files are checked before the search stage runs, and G5 checks every MNIST noise
level before it evaluates any. Only `--replace-other-code` lets the run replace them.

A checkpoint written by other code than the current training experiment, such as a v1.0
checkpoint under the current code, stops G3, G4 and G5 with its own message, which lists the
checkpoints. With `--reuse-stale` the checkpoint is evaluated as it is: every result file that does
not exist yet is computed from it and records `checkpoint_from_other_code: true`, and stale result
files are kept. The v1.0 results are reproduced from the v1.0 checkpoints at the tag v1.0, not
this way.

The `fast` tier runs the same code at a small size and is used by the tests.

## Comparing a rerun with the committed files

Compare each rerun table with its committed counterpart. For a rerun of G3, G4 and G5 at the tag
v1.0, in the checkout of the tag:

```sh
for t in regression mnist text; do
  diff "results/$t/g3_g4/full/table.md" "../equipoise-rerun/$t/g3_g4/full/table.md"
  diff "results/$t/g5/full/table.md" "../equipoise-rerun/$t/g5/full/table.md"
done
```

For a retraining of the final runs (section [Rerunning the final runs without overwriting
v1.0](#rerunning-the-final-runs-without-overwriting-v10)), after the report tools have been run on
the rerun directories:

```sh
diff results/regression/g2/full/table.md ../equipoise-rerun/regression/g2/full/table.md
diff results/mnist/denoising/full/table.md ../equipoise-rerun/mnist/denoising/full/table.md
diff results/text/lm/full/table.md ../equipoise-rerun/text/lm/full/table.md
```

The report tools without a directory argument (for example `python -m tools.g5_report` and
`python -m tools.g3_figure`) write into `results/` of the checkout; there `git diff` shows any
difference from the committed files.

What a rerun can reproduce ([numerics.md, Reproducibility](numerics.md#reproducibility)):

- Regression ran on the CPU. A rerun with the same torch version on the same platform (macOS on
  Apple silicon for v1.0) is expected to give identical numbers; the files still differ in what
  is not a result: the timings, the environment record, and the paths and SHA-256 of the
  checkpoints. On another platform or torch version the numbers may differ.
- MNIST and text ran on MPS, whose training runs are not bit-reproducible. No exact agreement with
  the committed values is claimed: the MPS tolerances of numerics.md cover gradients over short
  trajectories, not whole training runs. The confidence intervals in the tables show the spread
  across training seeds. That spread is expected to bound the difference between the mean of a
  rerun and the committed mean; this was not tested.

## The v1.1 runs on text8

The v1.1 protocol on text8 runs in stages (method.md section 23.7) from three modules:
`equipoise.experiments.text8_lm` (training: `tune`, `final`, `warmup-robustness`, `c5`, `c7`,
`w5`), `equipoise.experiments.text8_pilot` (the `pilot`) and `equipoise.experiments.text8_eval`
(evaluation: `c2`, `c3`, `c4`, `c6`, `t25`, `step-sweep`). The checkpoints and tuned choices
carry the code fingerprint of `text8_lm`; a change of the evaluation or the pilot code makes only
their own records stale, and the checkpoints stay usable. No full-tier stage can run yet: every
value design.md section 4.9 leaves open is open in the full tier's protocol data files (see
below), and a stage that needs one stops before any work and names every such field with its
item. The fast tier (the first 100 000 characters of `data/text8/text8`, test values only, in
code) runs every stage on the CPU in seconds. In order (design.md section 4.9, item 28: the pilot
comes after tuning). Every stage that reads the test split, every stage of `text8_lm` but `tune`
and every stage of `text8_eval`, takes the pilot's pooled report with `--pilot-report` and
refuses before any work without it, or with a report of other training code or of other values
in a field it shares with the pilot: no model output is scored on the test split before the
pilot (M12 read the test split's text only, with no model, for item 8's floors). `P` is the
report the pilot wrote (by default `results/v1.1-stage1/<date>/full/pilot.json`):

```sh
python -u -m equipoise.experiments.text8_lm --stage tune --tier full --device cuda --max-hours 7
python -u -m equipoise.experiments.text8_pilot --stage pilot --tier full --device cuda --max-hours 7 --sealed ../equipoise-pilot
P=results/v1.1-stage1/<date>/full/pilot.json   # the pilot's pooled report
python -u -m equipoise.experiments.text8_lm --stage final --tier full --device cuda --max-hours 7 --pilot-report "$P"
python -u -m equipoise.experiments.text8_lm --stage warmup-robustness --tier full --device cuda --max-hours 7 --pilot-report "$P"
python -u -m equipoise.experiments.text8_lm --stage c5 --tier full --device cuda --max-hours 7 --pilot-report "$P"
python -u -m equipoise.experiments.text8_lm --stage c7 --tier full --device cuda --max-hours 7 --pilot-report "$P"
python -u -m equipoise.experiments.text8_lm --stage w5 --tier full --device cuda --max-hours 7 --pilot-report "$P"
```

### The protocol data files

The full tier's values are two versioned TOML files in the package, one per configuration:

- `src/equipoise/protocol/text8_training.toml`: every field of the training configuration
  (`ProtocolConfig` in `src/equipoise/experiments/protocol_config.py`);
- `src/equipoise/protocol/text8_evaluation.toml`: every field of the evaluation configuration
  (`EvaluationConfig` in `src/equipoise/experiments/evaluation_config.py`);
- `src/equipoise/protocol/text8_report.toml`: the rule configuration of the report
  (`ReportConfig` in `src/equipoise/experiments/report_config.py`; method.md section 24.6), per
  section of the report, each one Holm family, a table `[questions.<name>]`; its rules were fixed
  on 29 November 2026, and the fields that depend on an open item name it.

Each file holds every field of its configuration once; a missing or an unknown field stops every
stage. A value still open is written `{ open = N }`, with N its item of design.md section 4.9. To
fill one, replace it with the decided value, in the form the configuration's field describes: a
number or a string as itself, a tuple as an array, the model or the thinking as a table of its
fields, a mapping by family as a table keyed by the family's name (`autoregressive`, `ebt`), the
C5 subsets as a table keyed by the prefix size. For example:

```toml
effective_batch = 64
marks = [1_000_000_000_000_000, 2_000_000_000_000_000]
micro_batches = { autoregressive = 1, ebt = 4 }
c5_subsets = { 10000000 = [1_000_000_000_000_000] }
model = { vocabulary = 27, dim = 256, depth = 6 }
```

(the values are illustrations, not decisions). A mark is a whole number of FLOPs: write it as an
integer, not as `1.0e15`. The code
fingerprint covers Python source only, so filling a value makes no record stale by itself: each
record carries the values it depends on and the SHA-256 of the file (method.md section 23.7). A
stage that reads another stage's records refuses one written with another value it depends on,
naming the field; a value tuning did not use (the seeds of the later stages, the C5, C7 and W5
values) leaves the tuned choices current. W and the marks it is decided over (the marks and the
scoring mark) are fixed before tuning; a C5, C7 or W5 mark filled later must be one W admits, or
its stage stops before any work, naming the mark.

### The stages

The evaluation stages read the cooled-down checkpoints of `final` and need it complete for the
seeds and marks they evaluate; `c6` also needs `c2` complete for the same checkpoints:

```sh
python -u -m equipoise.experiments.text8_eval --stage c2 --tier full --device cuda --max-hours 7 --pilot-report "$P"
python -u -m equipoise.experiments.text8_eval --stage c3 --tier full --device cuda --max-hours 7 --pilot-report "$P"
python -u -m equipoise.experiments.text8_eval --stage c4 --tier full --device cuda --max-hours 7 --pilot-report "$P"
python -u -m equipoise.experiments.text8_eval --stage t25 --tier full --device cuda --max-hours 7 --pilot-report "$P"
python -u -m equipoise.experiments.text8_eval --stage step-sweep --tier full --device cuda --max-hours 7 --pilot-report "$P"
python -u -m equipoise.experiments.text8_eval --stage c6 --tier full --device cuda --max-hours 7 --pilot-report "$P"
```

`c6` measures latency: run it on an idle machine, with no other process running (design.md
section 5); every timing records its conditions (machine, device, batch size, sequence length,
precision, the sampling temperature, library versions, free memory and the load averages).

- `--max-hours H` stops a stage at a resumable point once it has run H hours; the same command
  continues it, and a run whose record exists is skipped. Seeds default to the first seeds of the
  stage's range (`src/equipoise/experiments/seeds_v11.py`): confirmatory 0 to 499, tuning 500 to
  599, pilot 900 to 999; `--seeds` outside the range, or with a seed given twice, is refused.
  `tune` and `pilot` take their seeds from their configurations and refuse `--seeds`.
- Without `--output`, the records go to `results/text8/lm/<tier>/<stage>/` and the runs (logs,
  resumable states, mark checkpoints) to `checkpoints/text8_lm/<tier>/<stage>/`.
- The status lines show the optimizer step, the training FLOPs and the wall-clock time only.
- A training stage first checks that both families have equal total parameters within 5%
  (design.md section 4.1) and writes both counts to `parameters.json`. A run that diverges
  leaves a `DivergedRun` record where its results would be and is not trained again.
- A finished run is never reused unchecked: a run directory that holds a finished run of other
  code, torch version, data or run settings stops the stage, naming the directory; move the
  directory aside and run the same command to train it again. `--replace-other-code` does not
  change this: a training result is replaced only by training again.
- An evaluation stage refuses a checkpoint of other code unless `--replace-other-code`, and a
  checkpoint whose seed is not a confirmatory one; a checkpoint missing because its `final` run
  diverged gets an `EvaluationExcluded` record. `--max-hours` is honoured between its items.
- A stage refuses to replace its own records written by other code or with other protocol values
  (it lists them with the fields that differ) unless `--replace-other-code`, and refuses records
  of an earlier stage written with other values in any case, naming each field: run that stage
  again. `text8_pilot` and `text8_eval` refuse training and evaluation configurations of two
  tiers.

The pilot (`--stage pilot`) needs `tune` complete. Its run set is every family with every pilot seed
of the evaluation configuration; `--models` and `--seeds` are refused. Its runs, logs and
checkpoints go only into the working directory given with `--sealed`, which must lie outside the
repository and outside the `--output` directory. One invocation may run any part of the set within
`--max-hours`: the runs accumulate in the same working directory, and each invocation ends with one
line, "pilot: k of n runs done"; only once every run is finished does it add ", d diverged" (the
runs are ordered family by family, so an earlier count would tell which family diverges), and no
line names a run that diverged. When every run is
finished it writes its pooled outputs to `results/v1.1-stage1/<date>/<tier>/pilot.json` (with
`--output DIR`, to `DIR/pilot.json`) and packs each run's log and result record into `<sealed>.tar`
beside the working directory, whose SHA-256 is in `pilot.json`. If that finish was interrupted after
the archive was written, the same command repacks the runs and goes on only if the archive's bytes
are the same:

- do not open the archive until the confirmatory analysis;
- delete the working directory (`../equipoise-pilot` above) without opening it: it holds every
  run unpacked, with its resumable state and checkpoints. The code deletes nothing.

## The Stage 1 measurements of v1.1

The measurements that fix items of the v1.1 list (design.md section 4.9) train or evaluate no
model on text8 for a v1.1 outcome. Each writes into one directory given explicitly,
`results/v1.1-stage1/<date>/` with the date of its first unit (below `D`), so that a unit
resumed on a later day continues in it; each invocation is recorded in `D/command.json` (argv,
the code version, the start time and the code fingerprint of the subcommand's own module, which
covers the code it runs, and its platform: the torch version, the device type and the GPU).
Each subcommand's live invocations carry one code fingerprint and one platform: an invocation of
other code or of another platform is refused before any work (`common.check_unmixed`; owner,
2026-12-03), and `tools/v11_budget/schema.py` checks it; another code starts after `discard`, in
the same directory, another platform in a directory of its own. `metric-choice`'s record also
carries the fingerprint of the code that wrote it, which must be that of the last live
invocation; a record of other code is refused, never recomputed in place. Every unit fits in about 7 hours: each subcommand honours `--max-hours`
(hours, a fraction allowed; 0 or less exits 3 at once) between settings, writes each setting
whole, and skips the settings already recorded, so the same command continues it (exit 3 when
stopped, 0 when complete; `energy-check` exits 4 when it is complete with the verdict "failed",
its record kept, `tools/v11_budget/__main__.py`). The logs a subcommand writes beside its records (`timing.log`,
`measure-stderr.log`) are local diagnostics, never published records: `*.log` is gitignored, and
they can hold the paths of the machine they ran on.

The computations, M5, M11 and M12 (`metric-choice`), whose results do not depend on the
machine, are in `results/v1.1-stage1/2026-11-29/`, the one Stage 1 directory of the repository
(owner, 2026-11-30). The timing measurements, M1, M6, M7 and the energy check, with M1b, which
reads M1's records, are made on CUDA only (owner, 2026-12-31; method.md section 26.12): the Mac's
timing records were archived out of the repository on 2026-12-03 (below, "The timing units"),
and every piece of code that measured on macOS was removed on 2026-12-31. They run on a RunPod RTX
4090 into a Stage 1 directory of their own ([Running v1.1 on an NVIDIA GPU
(RunPod)](#running-v11-on-an-nvidia-gpu-runpod)). `D` below is the directory of each
measurement's kind; every command runs from the repository root:

| Measurement | Command | Machine time |
|---|---|---|
| The energy check of item 23: idle 5 min, load 10 min (the heat soak's workload), idle 5 min, the GPU's energy counter, two checks (method.md section 26.11); first, before M1 | `python -u -m tools.v11_budget energy-check D --device cuda` | 20 to 35 min |
| M1: step time, peak memory and FLOPs per step, one process per setting (80 settings: 64 at context 256, 16 at 128 for 256 × 6), the evaluation timed once per family, size and micro-batch; an out of memory is recorded in `oom.jsonl` as a result; each invocation starts with a heat soak of 10 to 30 minutes and each setting reaches its own steady state first (method.md section 26.10) | `python -u -m tools.v11_budget measure D --device cuda --max-hours 7` | see the benchmark below |
| M6 and M7: latency repeatability (ten timings of 200 calls, each after its setting's steady state, at 240 settings) and the generation cost per character at the sample lengths 64 and 256 (`--lengths`), untrained models of 256 × 6 and 384 × 6, measured in a child process; `--pricing` times each setting once, for M1b, into a directory of its own | `python -u -m tools.v11_budget latency D --device cuda --max-hours 7` | see the benchmark below |
| M1b: the cost of every feasible choice in hours and dollars (the option grids are arguments; see `--help`) | `python -m tools.v11_budget project D --dollars-per-hour PRICE` | minutes |
| M5: the analytic FLOPs against FlopCounterMode at the M1 sizes, on the CPU in float64 | `python -u -m tools.v11_budget flops D --max-hours 7` | under 1 h |
| M8: the span index on 90 000 000 random characters | `python -u -m tools.v11_budget span-index D` | under 1 h |
| M10: the W1 suite on the CPU and on CUDA, its wall time | `(time pytest -m "w1 and not mps and not cuda" --durations=10; time pytest -m "w1 and cuda" --durations=10) > D/w1.txt 2>&1` | under 1 h |
| M11: the representativeness of the C5 prefixes (sizes as arguments, item 5) | `python -u -m tools.v11_budget prefixes D --sizes 1000000 10000000 --max-hours 7` | under 1 h |
| M12: the evidence for item 8's metric parameters (the n-gram order, NCD, the judge's order; a computation, not a timing) | `python -u -m tools.v11_budget metric-choice D --max-hours 7` | about 1 h |

### The timing units

This section is the history of the timing units that ran on the Apple M5 machine until 3
December 2026; their records were archived on that day, and their commands are not run again:
the code that read macOS's free memory, its thermal pressure level, the MPS memory limits and
the Mac's energy telemetry was removed on 31 December 2026 (owner; CHANGELOG.md). The rules it
records that carry over to CUDA (the wait for an idle device, the heat soak, the steady state,
the repeat of M1 and `compare-m1`) are stated for CUDA in method.md sections 26.10 and 26.12.

**The first unit's timings are discarded (owner, 2026-11-30).** The first unit (29 November
2026) ran on a machine a week without reboot. A repeat of M1 after a reboot, on 30 November, was
faster at all 26 settings it reached before it failed: the ratio of its forward-backward medians
to the first unit's was 0.81 at the median and from 0.63 to 0.98 (0.63 at 128 × 4, micro-batch
64, the EBT at k = 4; 0.64 to 0.69 for the EBT at 256 × 6, micro-batch 8), at a higher load
average (5 to 45 against 1.3 to 3.4). The first unit's M1, M6 and M7 timings are therefore not
used: their records (`hardware.jsonl`, `oom.jsonl`, `memory.json`, `latency.jsonl`,
`generation.jsonl`, `timing.log`, `measure-stderr.log`) were moved out of the repository, and
the `measure` and `latency` invocations in `results/v1.1-stage1/2026-11-29/command.json` are
marked discarded, with the reason, by `python -m tools.v11_budget discard` (which refuses while
any of their records is still in the directory; the schema check then refuses any record of a
discarded subcommand there). M5 (`flops.jsonl`, `flops.md`) and M12 (`metric_choice.json`,
`metric_choice.md`) do not time anything and stay there. The timings started again in
`results/v1.1-stage1/2026-11-30/`, archived on 2026-12-03 (below).

**M5 measured again (2026-12-01).** M5's first records there showed the D.5 convention without
k (20N per observed token per call, where item 4 fixes 20N × k), so D.5 was equal for k = 1 to 4
and D.5 over this project's count read 0.45 to 0.80. The tool was corrected
(`tools/v11_budget/flops.py`, tested), the two records were moved out of the repository, the
`flops` invocation in `command.json` is marked discarded by `discard` (which now takes `flops`
too), and `python -m tools.v11_budget flops results/v1.1-stage1/2026-11-29 --max-hours 7` was run
again (a first rerun, made before a docstring in the code it runs was corrected the same day, is
discarded likewise; no number changed): the analytic count equals the measured one in all 48 rows, and D.5 over this project's
count is 1.379 to 2.113 for the training calls, k = 2 to 4 (0.931 to 1.069 for the second-order
rows at k = 1), as method.md section 22.4 states. A discard records the name of the
folder the records went to, outside the repository, never a path.

**The repeat failed at start.** Its measured child at "256x6 S256 B32 ebt k3" died before its
first line ("Fatal Python error: init_sys_streams: can't initialize sys standard streams",
`OSError: [Errno 9] Bad file descriptor`), about 3 minutes after the unit was started in the
background from a terminal that was then closed: macOS `nohup` does not redirect the standard
input, so the measured children inherited the terminal's, invalid once the terminal was gone.
Every measured child now reads /dev/null (`tools/measurement.py`, and the child of `latency`),
and the unit's command reads /dev/null too.

**The M1 of the unit of 30 November is not used (owner, 2026-12-01).** The unit of 30 November
ran M1 twice, into `results/v1.1-stage1/2026-11-30/` (run A) and into a directory outside the
repository (run B). Both runs completed: 62 settings measured, the same 18 out of memory. The
ratio B / A of their forward-backward medians was 0.958 at the median and from 0.866 to 1.080,
and 4 settings lay outside 10%: 256 × 6, context 128, micro-batch 16, the EBT at k = 3 (0.866)
and k = 2 (0.871); 256 × 6, context 128, micro-batch 32, the EBT at k = 4 (0.871); 512 × 8,
context 256, micro-batch 16, the autoregressive model (0.909). Run A ran at a 1-minute load
average of 1.1 to 2.8, run B at 0.5 to 1.3, and the deviations lie where run A's load was about
2.5. By the unit rule below, that M1 is not used. The cause: the settle threshold of 3.0 came
from an "idle" load measured while the machine was in use; the idle load after a reboot is 0.5
to 1.3. The threshold is now 1.5 (the unit rule below). Run A's records (`hardware.jsonl`,
`oom.jsonl`, `memory.json`, `timing.log`, `measure-stderr.log`) were moved out of the
repository, and the `measure` invocations in its `command.json` are marked discarded, with the
reason, by `python -m tools.v11_budget discard`.

**Its M6 and M7 are not used either (owner, 2026-12-01).** No measurement is kept that was made
by code it was decided to change. The unit's M6 and M7 records (`latency.jsonl`,
`generation.jsonl`) were measured by the code of 30 November, and two parts of that code were
changed on 1 December: the autoregressive model's best-of-N knob now chooses by the mean of its
own scores over the scored positions, the rule of C3 (design.md section 4.9, item 13), and the
settle threshold's default is 1.5. Their records were moved out of the repository too, and the
`latency` invocation in `command.json` is marked discarded with that reason. The directory
stays the timing directory `D`, holding only `command.json`. The next timing unit starts M1, M6
and M7 there from scratch: M1 twice, into `D` (every setting is measured and `memory.json` is
written anew) and into a new repeat directory outside the repository, then M6 and M7 into `D`.
The schema check accepts these new invocations after the discarded ones.

**The M1, M6 and M7 of the unit of 2 December are not used; timings in a stated thermal steady
state (owner, 2026-12-02).** The unit of 2 December 2026 ran M1 into `D` (run A, from 02:13) and
into a new repeat directory outside the repository (run B, 02:24 to 02:35), then M6 and M7 into
`D`. Both M1 runs measured the same 62 settings; the ratio B / A of their forward-backward medians
was 1.004 at the median and from 0.939 to 1.104, and one setting lay outside 10%: 512 × 8,
context 256, micro-batch 32, the autoregressive model (1.104). The macOS unified log
(thermalmonitord) recorded the machine's thermal pressure level rising to heavy (2) about 7
minutes after run A began and staying there through run B, which measured its heavy settings 7%
slower; method.md section 26.10 gives the evidence. The timings depend on the thermal state, so
the procedure changed: every timed setting records the thermal pressure level at its start and
end and reaches its own steady state before its timed calls, and each `measure` invocation starts
with a heat soak (method.md section 26.10). M1 is not accepted by its rule: run A's records
(`hardware.jsonl`, `oom.jsonl`, `memory.json`, `measure-stderr.log`, `timing.log`) were moved out
of the repository, and the `measure` invocations in `command.json` are marked discarded with the
reason. M6 and M7 (`latency.jsonl`, `generation.jsonl`) were measured by the procedure changed the
same day, so they were moved out and their `latency` invocations marked discarded too. `D` again
holds only `command.json`; the unit of 3 December then measured M1 twice from scratch, into `D`
and a new repeat directory outside the repository, then M6 and M7 from scratch in `D` (below,
"The state on 3 December 2026").

**The unit rule (owner, 2026-11-30; threshold 2026-12-01; thermal steady state 2026-12-02), as it
held on the Mac.** Every timing unit on the Mac:

- starts after a reboot of the machine, with nothing else running;
- waits for a settled machine: before the first setting of an invocation, `measure` and
  `latency` wait until the 1-minute load average is at or below `--settle-load`, reading it every
  30 s, for at most `--settle-minutes` (default 15); when the time runs out they start anyway.
  The time waited, the threshold, the load at the start and whether it settled are recorded in
  the invocation in `D/command.json` (`settle`). No other subcommand waited. The threshold was
  1.5 (owner, 2026-12-01), the default of `--settle-load`, and was given explicitly as well on
  every `measure` and `latency` of the Mac's commands. 1.5 lay above the
  measured idle load of this machine after a reboot (0.5 to 1.3) and below the loads at which
  the two M1 runs of 30 November disagreed (about 2.5); the earlier 3.0 came from an "idle" load
  of 2.2 to 2.5 measured while the machine was in use. A threshold the idle machine never
  reaches would only add the whole wait to every invocation.
  The wait is not what makes a timing trustworthy: the guard is the repeatability check below,
  two runs of M1 whose medians agree within 10% at every setting. This follows pyperf's practice
  ([pyperf, "Tune the system for benchmarks"](https://pyperf.readthedocs.io/en/latest/system.html)
  and ["How to get reproducible benchmark results"](https://pyperf.readthedocs.io/en/latest/run_benchmark.html)):
  run on an idle system, then check the stability of repeated runs rather than trust the system's
  state, its `check` command warning when the standard deviation exceeds 10% of the mean
  ([pyperf, "Commands"](https://pyperf.readthedocs.io/en/latest/cli.html)). pyperf sets no
  load-average threshold; 1.5 is this project's convention, from the measurement above;
- measured in a stated thermal steady state (owner, 2026-12-02; method.md section 26.10): every
  timed setting of `measure` and `latency` recorded the Mac's thermal pressure level (0 nominal
  to 4 sleeping; its reader was removed on 31 December 2026; on CUDA NVML's reading takes its
  place) at its start and end in its conditions, and ran its own workload until the
  coefficient of variation of its last 10 iterations is below 0.02, for at most 30, before its
  timed calls ([Georges et al. 2007](https://doi.org/10.1145/1297027.1297033), section 4.2, with
  k = 10 and 0.02 from their section 6.2.2; the cap of 30 is this project's, after the 30
  iterations per invocation of their section 6.1); a
  setting that does not reach it is measured all the same and recorded as not steady. Each
  `measure` invocation, after the wait for the load, runs a heat soak: the largest setting of the
  grid that fits in memory trains for at least 10 minutes and then until the medians of two
  consecutive 1-minute windows differ by less than 1%, for at most 30 minutes, recorded with its
  per-minute curve in `D/command.json` (`heat_soak`). The 10 minutes, the 1% and the 30 minutes
  are this project's conventions, anchored to the 7 minutes the Mac's thermal pressure level
  took to reach heavy under M1's load on 2 December; the heat soak and the steady state carry
  over to CUDA unchanged (method.md section 26.10). `latency` has no heat soak: generation did not
  heat the machine;
- reads its standard input from /dev/null, runs under `nohup` and is disowned, so that closing
  the terminal is safe: the unit goes on (under `nohup` the tools keep SIGHUP ignored);
- a timing unit that measures M1 runs it twice in a row, the second run into a directory outside
  the repository (`R` below), then M6 and M7 on the time left within the unit's hours (`H`
  below). M1 counts as
  repeatable when the two runs' forward-backward medians agree within 10% (a ratio from 1 / 1.1
  to 1.1) at every setting, or both ran out of memory there; otherwise the unit's M1 is not used
  and the cause is investigated. `python -m tools.v11_budget compare-m1 A B` prints, per setting,
  the ratio B / A of the two runs' medians and the load average of each, and whether every ratio
  lies within 10%, with each run's thermal levels, SM clock at start and end ("↓" where it fell
  by more than 5%) and steady-state flags, and first a CRITICAL line when the two runs ran on GPUs
  of different UUIDs (it goes on; method.md section 26.10); it writes nothing. M1, M6 and M7 run
  the settings of each size in an order drawn from `--order-seed` (default 0), recorded; resume
  with the same seed.

**The state on 3 December 2026, and the archive of the Mac's timings (owner, 2026-12-03).**
The unit of 3 December measured M1 twice, into `D` (`results/v1.1-stage1/2026-11-30/`) and into
a repeat directory outside the repository, each after its heat soak, and `compare-m1` found them
repeatable: 62 settings measured in both, the same 18 out of memory in both, the ratio of their
forward-backward medians 1.000 at the median and from 0.983 to 1.037, every setting within 10%,
the steady state reached in every setting of both runs, and the heat soak's plateau at minute
10. The unit's energy check was discarded: its phase power was 1000 times too large (mJ per
second taken as W, corrected on 3 December 2026). M6 and M7 stood at 109 of 240 timing settings
and 6 of 16 generation settings. v1.1 then moved to RunPod's RTX 4090s ([Running v1.1 on an
NVIDIA GPU (RunPod)](#running-v11-on-an-nvidia-gpu-runpod)), and the directory
`results/v1.1-stage1/2026-11-30/` was archived out of the repository, whole, on 2026-12-03: no
timing of the Mac is a result of v1.1, the M1 accepted above among them. Stage 1's timings, M1,
M6, M7 and the energy check, are measured on the pod; M5 and M12, in
`results/v1.1-stage1/2026-11-29/`, are computations that do not depend on the machine and stay.

Every timing invocation is preceded by a dry run of the same command with `--dry-run` on each
subcommand into a scratch directory outside the repository (owner, 2026-11-30), to test the
whole launch path, as the ML Test Score asks that
the full pipeline be integration-tested
([Breck et al. 2017](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/),
test Infra 3) and as PyTorch Lightning's
[`fast_dev_run`](https://lightning.ai/docs/pytorch/stable/common/trainer.html#fast-dev-run) does
for training. A dry run changes nothing but the grid: `measure` measures the first size and
micro-batch with the autoregressive model and the EBT at the first k (2 settings), after one
1-minute window of the heat soak (recorded as dry), `latency` its first timing setting only,
`energy-check` 30 s per phase on the dry grid's workload; it refuses an output directory under
`results/`.

Stop a unit with `pkill -TERM -f 'tools.v11_budget (measure|latency) '`: SIGTERM ends each tool
as Ctrl-C does, its measuring process killed first, and the same command resumes it. Before a
rerun, check that no measurement is still running: `pgrep -fl tools.v11_budget` must print
nothing. A measuring process whose tool is gone ends itself, even while it is still importing
(`tools/measured_child.py`: on Linux the kernel's parent-death signal, `prctl(PR_SET_PDEATHSIG)`;
everywhere a check of its parent). A resume on another device type than `D/memory.json` records
is refused.

Then items 2, 5, 6 and 7 are fixed, with the texts of items 1 and 29 to 31; then `tune`; then
the pilot (M2 with M3 and M4, the commands of "The v1.1 runs on text8"), 2 to 3 units, and
`python -m tools.pilot results/v1.1-stage1/<date>/full`, which writes `pilot.md` from
`pilot.json` and never opens the archive. About 5 to 7 units of machine work in all. M1 runs each setting in
its own process (`tools/v11_budget/step.py`), so the memory a setting reports is its own; its
records are `hardware.jsonl`, `oom.jsonl` and `memory.json`.

### The v1.1 report

After the stages, from the records of every stage and the pilot's pooled outputs:

```sh
python -m tools.text8_report --tier full --pilot results/v1.1-stage1/<date>/full/pilot.json
python -m tools.c2_figure --tier full
```

The report writes `results/text8/lm/<tier>/report/` (`report.json`, `report.md`, and the C2
figures in `figures/`, which `c2_figure` also draws alone). After its sections it gives, from the records
alone, what the ML Reproducibility Checklist asks of hyperparameters and of the runtime
([Pineau et al. 2021](https://jmlr.org/papers/v22/20-303.html)): per family the trial space of
`tune` (each axis and its values), every trial's score, the edge-rule trials and the chosen
values; and the machine, OS, device, Python, torch and NumPy versions the training runs' records
name, with the wall-clock time per run of each training stage, mean and total. Each record of a
training run carries them in its `runtime` field (owner, 2026-11-30). It refuses records of more than one
code fingerprint per experiment or of two values of a protocol field, naming the files, and a
`pilot.json` inside the pilot's sealed working directory. What its statistics are read against
is the rule configuration `src/equipoise/protocol/text8_report.toml`, filled like the other
protocol data files: while a question's verdict table is open, its section prints the statistics
and no verdict.

## Running v1.1 on an NVIDIA GPU (RunPod)

v1.1's training at the size of item 2 is planned on rented NVIDIA GeForce RTX 4090s on RunPod,
after a benchmark of about 1.5 to 3 hours of a pod, setup and tests included (owner, 2026-12-03;
method.md section 26.12); which of RunPod's clouds the training runs on is decided after the
benchmark (owner, 2026-12-31). v1.1 then runs wholly on that GPU model, and every timing and energy measurement of v1.1 is made again on it: results are not
guaranteed reproducible across platforms, so none is compared across them. Runs may move from
one RTX 4090 host to another (owner, 2026-12-03): the identity a record must share to be reused
or resumed is the GPU model, its SM count and architecture, the CUDA and cuDNN versions torch
runs, the torch version and the CUDA settings, since cuBLAS's results are bit-wise the same "on
GPUs with the same architecture and the same number of SMs" (NVIDIA cuBLAS 13.2.2, section 2.1.4);
the GPU's UUID and the driver are recorded, never compared (method.md section 26.12). v1.0 stays
on the CPU and MPS. The v1.1 code goes to the pod on the branch `v1.1-dev` (owner, 2026-12-03),
which must exist on GitHub before a pod is rented; every record carries the code fingerprint of
the code that wrote it, which is its provenance, and the commit is logged beside the results
(`git-head.txt`). The setup, the data, ruff and the CUDA suite were run on a pod on 31 December
2026 (below); the benchmark itself has not run yet, and its times are estimates.

**Linux CI is the gate (owner, 2026-12-31).** v1.1 runs on Linux, and the Mac is not that
platform: a test that passes on macOS can fail on Linux (on the pod of 31 December 2026, 26 tests
of the CPU suite failed that passed on the Mac). Continuous integration
(`.github/workflows/ci.yml`) therefore runs on Linux x86_64 with Python 3.12, on every push to
`main` and to `v1.1-dev`, the branch the pod clones, on pull requests, and by hand
(`workflow_dispatch`). A pod is rented only for a commit whose CI run is green, and it runs
exactly that commit: copy the commit SHA of a green run of the push event on `v1.1-dev` from
GitHub's Actions page, never of a pull-request run, which tests a merge commit ("`GITHUB_SHA` for
this event is the last merge commit of the pull request merge branch", while for `push` it is the
"Tip commit pushed to the ref": GitHub Docs, "Events that trigger workflows",
<https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows>),
and give it to the setup block below, which checks it out and refuses any other. The CPU suite
does not run on the pod: on the RTX 4090 host of 31 December 2026 it took 54 minutes of paid GPU
time (1289 passed), and it checks nothing that needs the GPU; CI runs it on the same commit. The
pod runs the CUDA suite and the dry run, the parts that need the GPU.

The workflow follows the Scientific Python Development Guide, "GitHub Actions: Intro"
(<https://learn.scientific-python.org/development/guides/gha-basic>; owner, 2027-01-01):

- Triggers: pull requests and pushes to `main`, plus `v1.1-dev` ("This will run on all pull
  requests, or pushes to main. If you use a develop branch, you probably will want to include
  that", section "Header", GH101), and `workflow_dispatch`, to start a run by hand.
- One run per branch or pull request: a concurrency group per workflow and ref, with
  `cancel-in-progress: true` ("you can ensure only one run per PR/branch happens at a time",
  "cancelling the old run when a new one starts", GH102). A push to `v1.1-dev` cancels the
  older run still going on it; a cancelled run is not green, and the pod takes the SHA of the
  latest green run, so it loses nothing.
- Two jobs, in parallel, each with its own status (sections "Prek / Pre-commit" and "Unit
  tests"): `lint` runs `ruff check .` and `ruff format --check .` with ruff alone, installed at
  the version `requirements.txt` pins (`pip install -c requirements.txt ruff`), so that the
  version has one definition and the job needs no torch; `tests` runs `pytest -rs`. There is no
  combined pass job, which serves auto-merge, not used here, and no task runner ("You do not need
  to use nox for linting on CI, or often even for testing on CI", the guide's "Task runners",
  <https://learn.scientific-python.org/development/guides/tasks>), and no Python matrix: Python
  3.12 is the protocol's one version.
- `tests` installs the CPU build of torch 2.15.0 first, from PyTorch's CPU index with
  `--no-deps`, then `requirements.txt`: on Linux x86_64 the torch 2.15.0 of PyPI is the CUDA 13.2
  build, whose dependencies pin the CUDA libraries (`requirements-cuda.txt`, from
  <https://pypi.org/pypi/torch/2.15.0/json>), which the CPU suite does not use. It then installs
  the package in editable mode, as this document does: the tests that start a tool in a child
  process (`python -m tools...`) import the repository's `equipoise`, whose location the tools'
  code fingerprint takes as the repository (`tools/tool_fingerprint.py`).
- text8 is downloaded by `python -m tools.download_text8`, its size and SHA-256 checked, so that
  the tests that need `data/text8` run instead of skipping; the other data sets are not
  downloaded. The extracted file is cached between runs with `actions/cache`, keyed on
  `hashFiles('src/equipoise/tasks/text8.py')` ("Returns a single hash for the set of files that
  matches the `path` pattern", GitHub Docs, "Expressions", `hashFiles`,
  <https://docs.github.com/en/actions/reference/workflows-and-actions/expressions>). That file
  holds the expected SHA-256 (`TEXT8_SHA256`), so a change of the expected data changes the key.
  On a cache hit the same tool checks the cached file (its length, symbols and SHA-256) without
  downloading anything, so an unreachable download site does not turn the gate red or hold it
  until its time limit ("Multiple workflow runs in a repository can share caches", and entries
  "not accessed in over 7 days" are removed: GitHub Docs, "Dependency caching reference",
  <https://docs.github.com/en/actions/reference/workflows-and-actions/dependency-caching>).
- `tests` stops after 150 minutes (`timeout-minutes`); without it a hung job runs 6 hours ("The
  maximum number of minutes to let a job run before GitHub automatically cancels it. Default:
  360", GitHub Docs, "Workflow syntax for GitHub Actions", `jobs.<job_id>.timeout-minutes`,
  <https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax>). The CPU suite took 54 minutes on the pod's AMD EPYC 7282
  (2026-12-31), 29 to 52 minutes in a Linux container without text8, and 98 minutes in one with
  text8 on a machine under other load (2027-01-01); 150 leaves room for the text8 tests.

**The pod.** One RTX 4090 (24 GB), on-demand. Which cloud the training runs on is decided after
the benchmark (owner, 2026-12-31). On 30 and 31 December 2026 several Community Cloud RTX 4090
hosts with the driver 595.112.07 failed `cuInit` with CUDA_ERROR_UNKNOWN (999), even through the
host's own libcuda, so no CUDA program could run on them. The host on which the setup, ruff and
the CUDA suite then ran, on 31 December 2026, was a Secure Cloud RTX 4090 (driver 595.112.13, AMD
EPYC 7282; owner, 2026-12-31); the benchmark has not run on any host yet. A pod that is lost costs a rerun
from the last resumable point, the results being copied off after every series (owner,
2026-12-03). Deploy it from RunPod's PyTorch template on
Ubuntu 24.04 with CUDA 13 (the image's own PyTorch is not used: the project installs its pinned
torch into a virtual environment), filtered by CUDA version 13.2 or later, with a volume disk
of 40 GB mounted at `/workspace`, its default. 40 GB holds, with room to spare, the virtual
environment (torch's CUDA wheel and the CUDA libraries it pins, about 3 to 4 GB of wheels, torch
539 MB and cuDNN 519 MB the largest on PyPI, several times that installed), the repository, the
data (text8, about 130 MB with its zip) and the results; it can only grow later: "volume disk
size can only be increased, not decreased" (<https://docs.runpod.io/pods/storage/types>).
Everything of the project is written under `/workspace`; pip runs with `--no-cache-dir`, so
that its cache does not fill the container disk.

- What survives, from RunPod's storage types
  (<https://docs.runpod.io/pods/storage/types>): the container disk is "Lost on stop/restart";
  the volume disk's data in `/workspace` "survives Pod stops and restarts, but is deleted when
  the Pod is terminated". A pod that is terminated, or a host that fails, takes `/workspace`
  with it, so the results are copied off the pod (below) after every long series and before the
  pod is terminated.
- Price: the RTX 4090 is listed at $0.34 per hour on Community Cloud, on-demand
  (<https://www.runpod.io/gpu-models/rtx-4090>, "Community Cloud $/hr" 0.34, "On-demand, per
  GPU hour", the page "Updated August 27, 2026"; read again on 2026-12-03), and at $0.89 per hour
  on Secure Cloud, on-demand (same page, "Secure Cloud $/hr" 0.89, read on 2027-01-01); "Pods
  are billed by the second for compute and storage" (<https://docs.runpod.io/pods/pricing>). The volume disk
  costs "$0.10/GB/month" while the pod runs and $0.20 per GB per month while it is stopped (same
  page): 40 GB cost $4.00 per month, about $0.006 per hour, while the pod exists; the container
  disk costs $0.10 per GB per month while the pod runs and nothing while it is stopped.
- Credit: "You must have at least one hour's worth of credits for your selected configuration to
  deploy an on-demand instance", and "Pods are automatically stopped when your account balance
  reaches $0" (<https://docs.runpod.io/pods/pricing>): keep credit for the whole benchmark and
  more.
- Do not edit a running pod: "Editing a running Pod resets it completely, erasing all data not
  stored in /workspace or a network volume" (<https://docs.runpod.io/pods/manage-pods>), and
  "Updating environment variables restarts your Pod"
  (<https://docs.runpod.io/pods/templates/environment-variables>).
- Do not stop the pod between the series of one benchmark: a stopped pod "may be allocated zero
  GPUs if capacity has changed" when it starts again (manage-pods). Every record carries the
  GPU's UUID and the driver (method.md section 26.12), so a move to another host shows in the
  records.

**The first commands on every new pod, before any install.** Read the GPU, its driver and its
UUID, check that CUDA can be initialized through the image's own PyTorch, and measure the
download speed:

```sh
nvidia-smi --query-gpu=name,driver_version,uuid --format=csv
/usr/bin/python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python3 -m pip download torch==2.15.0 --no-deps -d /tmp/speedtest
```

Terminate the pod and deploy another unless all three hold: the driver is 595.71.05 or later
(below), the second line ends with `True` (a host whose `cuInit` fails prints `False`, as the
Community Cloud hosts above did), and the download runs at several MB/s (the installation below
downloads several GB). The download goes to the container disk (`/tmp`), not to the volume.

The pinned torch is built with CUDA 13.2 Update 2 (below), whose driver is "CUDA 13.2 Update 2
>=595.71.05" on Linux x86_64 (NVIDIA, CUDA Toolkit 13.2 Update 2 release notes, Table 3, "CUDA
Toolkit and Corresponding Driver Versions",
<https://docs.nvidia.com/cuda/archive/13.2.2/cuda-toolkit-release-notes/index.html>). Minor
version compatibility lets a 13.x application run on a driver ">= 580" (Table 2 of the same
notes), but "with limited feature set": an application may meet "cudaErrorCallRequiresNewerDriver",
and "Applications that compile device code to PTX will not work on older drivers"
(<https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html>). The PyPI
wheel carries its own CUDA runtime and libraries (`cuda-toolkit==13.2.2` among its dependencies),
so it is such an application, and the benchmark does not rely on minor version compatibility: the
driver must be 595.71.05 or later. On an older driver, terminate the pod and deploy another.

**The environment**, with exact versions (`requirements.txt` and `requirements-cuda.txt`; Python
3.12, as on the Mac). torch 2.15.0 comes from PyPI, with no other index: its Linux x86_64 wheel
is the CUDA 13.2 build (it requires `cuda-toolkit[...]==13.2.2` on Linux,
<https://pypi.org/pypi/torch/2.15.0/json>, and reports `2.15.0+cu132`). Check first that Python
3.12 can make a virtual environment, by making one outside the volume, a probe that is not used
afterwards:

```sh
python3.12 -m venv /tmp/venv-probe
```

`python3.12 -m venv --help` is no such check: it succeeds where the module is present but cannot
make an environment. If the probe fails (Ubuntu ships `ensurepip`, which `venv` needs, apart, in
`python3.12-venv`), install it: `apt-get update && apt-get install -y python3.12-venv`, and run
the probe again. Set `V11_COMMIT` in the block to the 40-character SHA of the commit whose CI run
is green (above). The block clones the branch, checks out that commit and verifies that
`git rev-parse HEAD` equals it before installing anything, creates the virtual environment and
records the pod in a directory of its own inside the benchmark's (`pod-<RUNPOD_POD_ID>`), so that
every provenance file travels with the results and a later pod adds its own beside it. It is safe
to run again on the same pod: an existing clone at that commit is kept, and the existing virtual
environment reused (pip then finds everything installed); a clone at any other commit stops the
block with a message, never installing from it. It runs
in a subshell that starts with `set -e`: any command that fails, the creation of the virtual
environment or its activation among them, stops the block before `pip` could install into the
system's Python, and the terminal stays open (a `set -e` in the terminal's own shell would close
it on the first failure). Every later block starts by entering the environment:

```sh
(
set -e
V11_BRANCH=v1.1-dev
V11_COMMIT=                                      # the SHA of the green CI run, 40 characters
B=/workspace/benchmark-cuda
case "$V11_COMMIT" in
  *[!0-9a-f]* | "") echo "set V11_COMMIT to the 40-character SHA of the green CI run" >&2; exit 1 ;;
esac
[ "${#V11_COMMIT}" -eq 40 ] || { echo "V11_COMMIT must have 40 characters" >&2; exit 1; }
cd /workspace
if [ -d equipoise-lm ]; then
  found=$(git -C equipoise-lm rev-parse HEAD)
  [ "$found" = "$V11_COMMIT" ] || {
    echo "/workspace/equipoise-lm is at $found, not $V11_COMMIT: move it aside first" >&2; exit 1; }
else
  git clone --branch "$V11_BRANCH" https://github.com/DeOcxan/equipoise-lm.git
  git -C equipoise-lm checkout --detach "$V11_COMMIT"
fi
cd /workspace/equipoise-lm
[ "$(git rev-parse HEAD)" = "$V11_COMMIT" ] || { echo "HEAD is not $V11_COMMIT" >&2; exit 1; }
[ -d .venv ] || python3.12 -m venv .venv
. .venv/bin/activate
pip install --no-cache-dir -r requirements.txt -r requirements-cuda.txt
pip install --no-cache-dir --no-deps -e .
P="$B/pod-${RUNPOD_POD_ID:?}"                    # this pod's own record
mkdir -p "$P"
git rev-parse HEAD > "$P/git-head.txt"           # the commit
pip freeze > "$P/pip-freeze.txt"                 # every installed version
env | grep '^RUNPOD_' | grep -v '^RUNPOD_API_KEY=' > "$P/runpod-env.txt"   # the pod, without its key
nproc > "$P/nproc.txt"
free -g > "$P/free.txt"
nvidia-smi > "$P/nvidia-smi.txt"
nvidia-smi -q > "$P/nvidia-smi-q.txt"
lscpu > "$P/lscpu.txt"                           # the host's CPU, recorded only
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
)
```

The last line must print `2.15.0+cu132 13.2 True NVIDIA GeForce RTX 4090`. The `pip install` onto
the volume disk took about 15 minutes on 31 December 2026. `lscpu.txt` records the host's CPU
model and core count, recorded and never compared: on small models the step time can depend on
the CPU that launches the GPU's work, and every record also holds the CPU model and the number of
logical CPUs in its device settings (`host_cpu`, method.md section 26.12). RunPod also sets
RUNPOD_API_KEY, a "Pod-scoped API key"
(<https://docs.runpod.io/pods/templates/environment-variables>), which is why it is left out of
`runpod-env.txt`.

**The data.** text8 only, with its checksums checked by the package (method.md section 21.1;
zip 31 344 016 bytes). The v1.0 data (MNIST, Tiny Shakespeare) are not downloaded: the tests that
need them skip, each listed with its reason by `pytest -rs`.

```sh
cd /workspace/equipoise-lm && source .venv/bin/activate
python -m tools.download_text8
```

**Then, in this order, each only if the one before passed.** On CUDA the wait before the first
setting of a timing subcommand waits for the GPU's utilization (NVML's) to be at most 5%, for at
most `--settle-minutes` (15). The compute processes on the GPU are recorded, not waited on: NVML
documents nothing about PID namespaces, and in a container the list is not reliable. The host's
load average, which in a container is that of the shared host, is recorded, not waited on
(method.md section 26.12).

1. The CUDA suite (`pytest -m cuda`: `tests/test_cuda.py` and the tests marked `cuda` in
   `tests/test_w1.py`, `tests/test_kv_cache.py`, `tests/test_engine.py`,
   `tests/test_memorization_latency.py`, `tests/test_text8_lm.py`, `tests/test_metric_suite.py`
   and `tests/test_runtime.py`, whose
   `test_the_real_nvidia_ml_py_is_absent_or_names_its_functions` checks the installed
   nvidia-ml-py; a few minutes). It checks that every device setting of method.md section
   26.12 is applied and recorded, that deterministic mode raises on a nondeterministic operation,
   that no product runs in TF32, that NVML and the GPU's energy counter can be read, and that a
   short training run repeats bitwise. A test that fails here stops the benchmark: an operation
   of a run without a deterministic implementation on CUDA is an error by design.

   ```sh
   cd /workspace/equipoise-lm && source .venv/bin/activate
   pytest -rs -m cuda
   ```

2. The dry run of the benchmark's launch path, into a scratch directory outside `results/`
   (about 20 to 25 minutes: each of its three invocations waits for an idle GPU before its first
   setting): the energy check, M1 and M6 on their tiny grids, then a look at the log and the
   records.

   ```sh
   cd /workspace/equipoise-lm && source .venv/bin/activate
   S=/workspace/dry-run-cuda
   L=/workspace/dry-run-cuda.log
   nohup sh -c '
     python -u -m tools.v11_budget energy-check "$1" --device cuda --dry-run; echo "exit $?"
     python -u -m tools.v11_budget measure "$1" --device cuda --dry-run; echo "exit $?"
     python -u -m tools.v11_budget latency "$1" --device cuda --dry-run; echo "exit $?"
   ' sh "$S" < /dev/null >> "$L" 2>&1 &
   ```

   `$L` must end with three lines `exit 0`; `$S/hardware.jsonl` must hold two records whose
   `conditions.device_settings.configured` is true and whose `conditions.gpu_thermal` holds
   temperatures; `$S/energy_check.json` must hold `"verdict": "passed"` and the GPU's energy per
   interval (or null with the reason where the driver lacks the counter). A line `exit 4` after
   the energy check means that its verdict is "failed" (its record kept, each check's line
   above it in `$L` saying which): the benchmark does not go on.

3. The benchmark: M1's grid restricted to the sizes 384 × 6 and 512 × 8 at context 256, both
   families, every micro-batch (8, 16, 32, 64) and k = 2, 3 and 4, 32 settings without the
   context-128 comparison, after the heat soak, into the benchmark's directory, outside
   `results/`; then a pricing run of M6 and M7 at 384 × 6 into the same directory, which holds
   no M6 repeatability records: one timing per setting, every M7 length and batch size, recorded
   as pricing (its invocation in `command.json` carries `--pricing`, and a directory never mixes
   pricing and repeatability invocations):

   ```sh
   cd /workspace/equipoise-lm && source .venv/bin/activate
   B=/workspace/benchmark-cuda
   L=/workspace/benchmark-cuda/benchmark.log
   nohup sh -c '
     python -u -m tools.v11_budget measure "$1" --device cuda --sizes 384x6 512x8 --comparison-sizes --max-hours 2
     code=$?; echo "exit $code"
     [ "$code" -eq 0 ] || exit "$code"
     python -u -m tools.v11_budget latency "$1" --device cuda --sizes 384x6 --pricing --max-hours 2; echo "exit $?"
   ' sh "$B" < /dev/null >> "$L" 2>&1 &
   ```

   `latency` runs only after `measure` exits 0. A line `exit 3` means that the subcommand reached
   `--max-hours` and stopped at a resumable point ("stopped at a resumable point; run the same
   command to continue"): run the same block again. It continues `measure`, which skips the
   settings already recorded (and, once all are recorded, exits 0 at once, without a wait or a
   heat soak), then `latency`, which does the same. Any other exit stops the block: read `$L`.
   When `$L` ends with two lines `exit 0` in a row, M1b on the pod's price per hour, as RunPod
   shows it on the day (`--dollars-per-hour`; $0.34 on Community Cloud, $0.89 on Secure Cloud,
   above; the block shows the Community price):

   ```sh
   cd /workspace/equipoise-lm && source .venv/bin/activate
   B=/workspace/benchmark-cuda
   python -m tools.v11_budget project "$B" --sizes 384x6 512x8 --dollars-per-hour 0.34
   ```

   `$B/projection.md` gives, for each size, micro-batch and option of items 5 to 7, each family's
   step time and achieved TFLOP/s, and every stage and the whole schedule in hours and dollars,
   with no units of 7 hours: a pod runs around the clock. It prices C2, C3 and C6 from the
   pricing records at 384 × 6 and says plainly where the evaluation is not priced: 512 × 8 has no
   M6 or M7 records. The owner chooses item 2 on it.

The logs (`*.log`) are local diagnostics, never published records: they are gitignored, and they
can hold the paths of the machine they ran on. The records are the JSON and JSON-lines files.

**Copying the results off.** Everything of the benchmark is in `$B`: its records, its log and
each pod's record (`pod-<id>/`: `git-head.txt`, `pip-freeze.txt`, `runpod-env.txt`,
`nproc.txt`, `free.txt`, `lscpu.txt` and the two `nvidia-smi` files). After every series (each run of the
benchmark's block, whatever its exit) and before the pod is terminated, pack the folder whole
and send it with `runpodctl`, preinstalled on every pod, which prints a one-time code
(<https://docs.runpod.io/pods/storage/transfer-files>):

```sh
cd /workspace
tar czf benchmark-cuda.tar.gz benchmark-cuda
runpodctl send benchmark-cuda.tar.gz
```

On the receiving machine, `runpodctl receive CODE` with the code it printed; check that the
archive unpacks (`tar tzf benchmark-cuda.tar.gz`) before going on. The last copy is the point a
lost pod restarts from.

**A lost or failed host.** When the pod is lost (terminated, its host failed, or stopped and
left without a GPU), deploy a new pod as above and run, on it, the first commands, the setup
block, the data and the CUDA suite (step 1): the CUDA suite repeats a short
training run of each family bitwise, which shows that the new host repeats the computation.
Then send the last copy to the new pod (`runpodctl send benchmark-cuda.tar.gz` on the machine
that holds it, `runpodctl receive CODE` in `/workspace` on the pod), unpack it there and run the
same benchmark block again:

```sh
cd /workspace
tar xzf benchmark-cuda.tar.gz
```

The block continues each subcommand from its records: the Stage 1 tools accept the directory's
invocations of the same GPU model on another host and refuse any of another platform (method.md
section 26.12). The settings measured after the last copy are measured again.

**Ending.** When the copy of the finished benchmark is checked, terminate the pod: its volume
disk, and with it `/workspace`, is deleted with it.

**Expected time and cost (an estimate, not measured).** Setup and the data about 20 minutes (the
`pip install` alone took about 15 on 31 December 2026); the CUDA suite a few minutes; the dry run 20 to 25; the
benchmark's heat soak 10 to 30 minutes and its 32 settings, each in its own process (start-up,
its steady state of 10 to 30 steps, 5 timed steps and the evaluation), about 20 to 45 minutes;
the pricing run at 384 × 6, one timing of each of its 12 M6 settings and each of its 8 M7
settings, about 20 to 45 minutes: about 1.5 to 3 hours of the pod in all. At $0.34 per hour
(Community Cloud, on-demand), that is about $0.51 to $1.02; at $0.89 per hour (Secure Cloud,
on-demand, above), about $1.34 to $2.67; plus the volume disk, 40 GB at $0.10
per GB per month while the pod runs: about $0.01 to $0.02. The worst case, from the
`--max-hours` caps: one run of the benchmark's block takes at most about 4 hours (2 for `measure`
and 2 for `latency`, the wait for an idle GPU and the heat soak included; a setting started before
a cap may end a little after it); with the steps before it at their longest (setup 20 minutes,
the CUDA suite about 5, the dry run up to about 1 hour if each of its three waits for an idle GPU
reaches its 15 minutes), about 5.5 hours of the pod, about $1.87 at $0.34 per hour or $4.90 at
$0.89, and $0.03 of volume disk. Each further run of the block after an `exit 3` adds at most 4 hours, about $1.36
(Community) or $3.56 (Secure); a lost host adds the new pod's first commands, setup, data and
CUDA suite, about 30 to 45 minutes, about $0.17 to $0.26 (Community) or $0.45 to $0.67 (Secure),
and the settings measured again.

**After the benchmark.** The Mac's Stage 1 timing records were archived on 2026-12-03, out of the
repository (owner, 2026-12-03): the timings of v1.1 (M1, M6, M7 and the energy check) are made on
the pod, into a Stage 1 directory of their own: the schema check refuses a directory whose
timings come from two platforms, the Stage 1 tools refuse to add an invocation of other code or
another platform to a directory, `measure` refuses to resume a directory of the other platform,
and M1b refuses M1 records of two platforms.

## Where every output is written

| Output | Directory | Written by |
|---|---|---|
| G2 regression: per-seed results, `search.json`, `search/`, `table.md`, plots | `results/regression/g2/full/` | `equipoise.experiments.regression_g2`, `tools.regression_g2_report` |
| MNIST denoising: per-seed results, `search.json`, `search/`, `table.md`, plots | `results/mnist/denoising/full/` | `equipoise.experiments.mnist_denoising`, `tools.mnist_report` |
| Text: per-seed results, `search.json`, `search/`, `table.md`, `samples.md`, plot | `results/text/lm/full/` | `equipoise.experiments.text_lm`, `tools.text_report` |
| Text budget and timing measurements | `results/text/measurements-2026-11-20/`, `results/text/measurements-2026-11-21/` | see [Every published file](#every-published-file-and-how-it-is-made) |
| G3 and G4: per-seed results, `summary.json`, `table.md` | `results/<task>/g3_g4/full/` | `equipoise.experiments.inference_g3_g4` |
| G5: per-seed results, `summary.json`, `g5.json`, `table.md` | `results/<task>/g5/full/` (MNIST: `noise-<level>/` per level) | `equipoise.experiments.inference_g5`, `tools.g5_report` |
| G3 figure | `results/g3_steps.png` | `tools.g3_figure` |
| Checkpoints | `checkpoints/<experiment>/full/`; with `--output DIR`, `DIR/checkpoints/`; or `--checkpoints` (not committed) | the training experiments |
| v1.1 text8 records (every stage but `pilot`) and C2's samples | `results/text8/lm/<tier>/<stage>/` | `equipoise.experiments.text8_lm`, `equipoise.experiments.text8_eval` |
| v1.1 text8 runs: logs, resumable states, mark checkpoints | `checkpoints/text8_lm/<tier>/<stage>/` (not committed) | `equipoise.experiments.text8_lm` |
| The pilot's pooled outputs | `results/v1.1-stage1/<date>/<tier>/pilot.json` | `equipoise.experiments.text8_pilot` |
| The pilot's runs and archive | the `--sealed` directory and `<sealed>.tar`, outside the repository (not opened until the confirmatory analysis) | `equipoise.experiments.text8_pilot` |

## Figures

The PNG files under `results/`, each generated by the report tool of its directory, except
`results/g3_steps.png`, which `python -m tools.g3_figure` draws from the three G3 summaries:

| File | What it shows | Described in |
|---|---|---|
| `results/regression/g2/full/predictions.png` | the test data and the predictions of every model against x, seed 0 | [method.md 16.7](method.md#167-metrics) |
| `results/regression/g2/full/energy_ebt_mse.png`, `energy_ebt_contrastive.png`, `energy_ebt_combined.png`, `energy_ebt_regularized.png` | E(x, ŷ) minus its minimum over ŷ at each x for (b), (c1), (c2) and (c3), seed 0 | [method.md 16.7](method.md#167-metrics) |
| `results/regression/g2/full/energy_ibc.png` | the same for (c4) | [method.md 16.8](method.md#168-models-from-outside-the-ebt-paper-a2-c4-and-c5) |
| `results/regression/g2/full/energy_ired.png`, `energy_ired_k9.png` | the same for (c5), on landscape k = 0 and on the smoothest landscape k = 9 | [method.md 16.8](method.md#168-models-from-outside-the-ebt-paper-a2-c4-and-c5) |
| `results/regression/g2/full/density_mdn.png` | −ln p(ŷ \| x) minus its minimum over ŷ for (a2), seed 0 | [method.md 16.8](method.md#168-models-from-outside-the-ebt-paper-a2-c4-and-c5) |
| `results/mnist/denoising/full/examples.png` | test images of seed 0: clean, noisy input, the one-pass denoiser's output and the EBT's output after each step | [method.md 17.6](method.md#176-metrics) |
| `results/mnist/denoising/full/validation.png` | validation PSNR and Smooth L1 against the training step, one line per seed | [method.md 17.6](method.md#176-metrics) |
| `results/text/lm/full/validation.png` | validation bits per character against the training step, one line per seed | [method.md 18.9](method.md#189-results-of-the-final-runs) |
| `results/g3_steps.png` | G3: text BPC, MNIST PSNR and regression r of (b), (c1), (c2) and (c3) against 1 to 64 inference steps, mean over seeds 0–4 with the 95% t-interval as a band and the evaluated step count marked; regression r on a log scale | [method.md 19.5](method.md#195-results) |

## Durations and hardware

v1.0 ran on one Apple M5 Mac with 16 GB of unified memory: regression on the CPU, MNIST and text
on MPS. Recorded durations (field `seconds` of each per-seed result file):

- G3/G4 evaluation (`results/<task>/g3_g4/full/`): text 457 to 458 s per seed (2 287 s for 5
  seeds); MNIST 275 to 277 s per seed (1 382 s); regression under 20 s per seed for every model
  except IBC (c4), 560 to 599 s per seed (2 943 s for 5 seeds).
- G5 evaluation (`results/<task>/g5/full/`): text 185 to 215 s per seed (1 009 s); MNIST 151 to
  153 s per seed and level (2 283 s for 15 runs); regression under 1 s per checkpoint.
- Text training: the result files record no duration. The projection of method.md section 18.8,
  from measured step times, is 3.19 h for the search and 4.03 h for the final runs
  (`results/text/measurements-2026-11-21/budget/choice.json`, `search_hours` and `final_hours`).
- Regression and MNIST training: their durations were not recorded.

## Tests

```sh
ruff check .
ruff format --check .
pytest                 # every test; the MPS and CUDA tests are skipped where unavailable
pytest -m "not mps"    # the CPU suite on the Mac: the MPS tests deselected (CUDA tests skip)
pytest -m "not mps and not cuda"   # the CPU suite alone; continuous integration runs `pytest -rs`
pytest -m cuda         # the CUDA suite, on an NVIDIA GPU (method.md section 26.12)
pytest -m w1           # the W1 checks: CPU, CUDA, and MPS where v1.0 runs the code on MPS
```

At the tag v1.0, on the Apple M5 machine of v1.0, the CPU suite (`pytest -m "not mps"`) has 467
tests, which passed in 403 s on 24 November 2026, with 10 deselected. On 27 November 2026, with the
code of that date, it had 904 tests, which passed in 141 s, with 13 deselected; the 13 `mps` tests
passed on their own (`pytest -m mps`). On 28 November 2026, with the W1 checks added, it had 928
tests, which passed in 144 s, with 36 deselected; the 36 `mps` tests passed on their own in 5 s.
Later that day, after the fixes of the v1.1 stages, it had 957 tests, which passed in 174 s, with 37
deselected; the 37 `mps` tests passed on their own in 12 s. After further fixes of those stages it
had 977 tests, which passed in 320 s on a machine under load from other work, with 37 deselected;
the 37 `mps` tests passed on their own. With the report tools and the Stage 1 measurements, it
had 1 051 tests, of which 1 049 passed in 224 s and 2 were skipped (the checks of committed v1.1
outputs, none committed yet), with 37 deselected; the 37 `mps` tests passed on their own in 14 s.
On 31 December 2026 and 1 January 2027, with v1.1 on CUDA only, an `mps` test stays only where it
runs code that v1.0 runs on MPS (owner): the tests that timed or measured v1.1 on MPS were removed
(the MPS latency timing, C3 run on MPS, the Mac's thermal level and energy readings), and so was
the resume check of the v1.1 training engine, which no v1.0 experiment imports. The W1 checks
keep their MPS variant where they run the model's or the loop's code on the device, which v1.0's
`text_lm` runs on MPS (method.md section 27.3). From 1 January 2027 there are 23 `mps` tests,
11 of them W1 checks, in five files:

- `tests/test_mps.py`;
- `tests/test_text_training.py`;
- `tests/test_kv_cache.py`;
- `tests/test_metric_suite.py`;
- `tests/test_w1.py`.

On a machine without MPS a plain `pytest` skips them. The `cuda` tests (43 on 1 January 2027:
`tests/test_cuda.py`, and the tests marked `cuda` in `tests/test_w1.py`, `tests/test_kv_cache.py`,
`tests/test_engine.py`, `tests/test_memorization_latency.py`, `tests/test_text8_lm.py`,
`tests/test_metric_suite.py` and `tests/test_runtime.py`) are skipped where CUDA is unavailable, so on the Mac
`pytest -m "not mps"` collects and skips them; they run on the pod
([Running v1.1 on an NVIDIA GPU (RunPod)](#running-v11-on-an-nvidia-gpu-runpod)), where the
conftest fixture `configured_cuda` configures the device by `select_device` before each of them.

The W1 checks (`pytest -m w1`, docs/method.md section 27) took these times on 28 November 2026:

| Run | Command | Tests | Time |
|---|---|---|---|
| CPU | `pytest -m "w1 and not mps"` | 24 | 1.4 s |
| MPS | `pytest -m "w1 and mps"` | 23 | 1.4 s |

The MPS run had one test fewer because the check of the documented flag list does not depend on
the device. From 1 January 2027 the MPS run has 11 tests: RMSNorm, the rotary positions, the
block, the worked example and the seven S2 flag checks that run code on the device; the flag
checks that read configuration values run on the CPU and on CUDA only.

Continuous integration runs ruff and `pytest -rs` on Linux, with text8 downloaded; its structure
and the reasons for it are in [Linux CI is the gate](#running-v11-on-an-nvidia-gpu-runpod), in the
RunPod section. Where Docker is available, the same commands as its two jobs on a development
machine, from the repository root, with the data as in CI:

```sh
docker run --rm --init -v "$PWD":/repo:ro python:3.12 sh -c '
  cp -R /repo /work && cd /work && rm -rf data/text8 data/text data/mnist
  pip install -q --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
  pip install -q -r requirements.txt && pip install -q --no-deps -e .
  python -m tools.download_text8
  ruff check . && ruff format --check . && pytest -rs'
```

`--init` runs an init process as PID 1, which reaps the orphaned children of the tests that end a
parent by a signal ("Specifying an init process ensures the usual responsibilities of an init
system, such as reaping zombie processes, are performed inside the created container", Docker,
`docker run --init`): without it a killed child stays a zombie, which signal 0 still finds ("an
existing process might be a zombie", kill(2)). Continuous integration lists every skipped test
with its reason; there the tests that need `data/text/raw` or the MNIST files are skipped, since
only text8 is downloaded, and the v1.1 stages run on a seeded synthetic text of the 27 symbols
(`tests/support.py: fast_text8_splits`, which takes text8's fast cut only where `data/text/raw`
is present too); `EQUIPOISE_SYNTHETIC_TEXT8=1 pytest` runs them on it
where the data are present. Checkpoints that several tests evaluate are trained once per test run by the session
fixtures of `tests/conftest.py`, in a temporary directory.
