# Design

This document records the decisions that define the project: its main question and scope, the
families of text generation it compares and their representatives, the axes crossed with the
families, the protocol, the metrics and the versions. Each decision is given with its reason and
its references. The references are listed at the end, with their arXiv identifier or URL and their
date. A claim made by the vendor of a closed model is labelled as a vendor claim.

The questions are in [questions.md](questions.md). The implementation of the autoregressive and
EBT families and the v1.0 experiments are in [method.md](method.md).

Everything in this document that has not yet been run is planned, with the version given in
[section 6](#6-versions). The only results of this repository are those of v1.0 ([questions.md
section C](questions.md#c-the-v10-answers)).

## 1. Main question and scope

### 1.1 Main question

Under equal training compute and identical measurement, at small scale, how do families of text
generation compare in quality, cost and return on inference-time compute, and do the central
claims of each family's paper hold?

### 1.2 Why it matters

- The EBT part of this project is an independent small-scale reimplementation of Energy-Based
  Transformers [EBT]. A search on 23 November 2026 of arXiv, the general web, GitHub, Hugging
  Face and OpenReview found no published independent replication of the paper's claims. [Malloy]
  trains its own EBT for a different purpose, choosing the inference depth with instance-based
  learning, and does not replicate the paper's experiments.
- Commercial systems report their own quality figures: Mercury [Mercury] and Gemini Diffusion
  [Gemini Diffusion] are closed models, and their quality and speed figures are vendor-reported;
  some of Mercury's cite third-party evaluations (Artificial Analysis, Copilot Arena).
- At matched scale, masked diffusion language models "still lag behind comparably sized
  autoregressive models" [2601.15593]. On text8, Table 2 of [2412.10193] reports a retrained MDLM
  at ≤ 1.38 bits per character against 1.23 for an autoregressive model quoted from earlier work.
- The comparison is not one-sided: [2410.18514] reports that in text generation, masked diffusion
  models with 16 times more pre-training time match autoregressive models that use a key-value
  cache (abstract), and [Prabhudesai] and
  [Ni] report diffusion ahead of autoregressive models when unique data are limited (question C5).
- On efficiency, [2510.18480] reports that "AR models generally achieve higher throughput, while
  DLMs consistently lag", and that dual cache and parallel decoding "mainly offer gains at small
  batch sizes".

This project examines whether the ranking of the families holds at small scale under one protocol,
with every number traceable to a result file in one repository and rerunnable with its code.

### 1.3 Non-goals

- Conclusions about frontier-scale models. The models are small (v1.0: 6 328 064 and 6 328 641
  parameters on text, method.md section 18.8; v1.1 to v1.3: one size, fixed in the v1.1 list of
  section 4.9; several sizes in v1.4, section 6); a result holds at the
  scale at which it was measured.
- Reinforcement-learning post-training.
- Long context.
- Instruction following.
- Chain-of-thought reasoning. It does not apply to a character-level model.
- External API judges as primary metrics. A primary metric is computed in this repository
  ([section 5](#5-metrics)).

## 2. Families and representatives

A family is defined by its training objective, its procedure for producing a sample, or its way of
spending inference compute: a method that differs from the others in at least one of the three is
a family. A change that leaves all three unchanged and applies to every family, such as how the
layers are connected, is an axis (section 3). Reason: the comparison must vary what makes the
families generate differently and keep everything else the same for all of them. Each family is
represented by one method, chosen below.

A family enters the project only with its full W1–W6 template ([questions.md, level
2](questions.md#level-2-the-template-for-every-family)). The rule applies from v1.1: the two v1.0
families, autoregressive and EBT, complete their templates in v1.1. Reason: v1.0 was designed
before the template existed.

Implementation: each new family is reimplemented in this codebase, as the EBT was, so that all
families share one harness, run on one platform and are measured identically: MPS for v1.0;
for v1.1's training, an NVIDIA GPU (CUDA) with deterministic algorithms and strict float32
(method.md section 26.12), every run and timing of v1.1 on that one GPU type, on any host of it
(owner, 2026-12-03: the GPU's UUID and driver are recorded, never compared), since "Completely
reproducible results are not guaranteed across PyTorch releases, individual commits, or different
platforms" ([PyTorch reproducibility]), and cuBLAS's bit-wise results hold only "on GPUs with
the same architecture and the same number of SMs" ([cuBLAS reproducibility]);
CUBLAS_WORKSPACE_CONFIG=:4096:8 as NVIDIA's cuBLAS documentation gives it for deterministic
results ([cuBLAS reproducibility]). The official code of each
family is the reference for its W1: its numbers and behaviour are checked against that code. The
exception is the reference family, whose W1 reference is the Transformer++ recipe (section 2.1).

| Family | Representative | Version (planned unless stated) |
|---|---|---|
| Autoregressive Transformer | causal Transformer, the reference | v1.0 (done, equal steps); v1.1 under the protocol |
| Energy-based optimization | EBT [EBT] | v1.0 (done, equal steps); v1.1 under the protocol |
| Masked discrete diffusion | MDLM [MDLM] with RADD simplifications [RADD] and the first-hitting sampler [FHS] | v1.2 |
| Continuous flow | FLM with its distilled FMLM [FLM] | v1.2 |
| Recurrent depth | prelude, recurrent core and coda as in Huginn [Huginn] | v1.2 |
| Uniform-state diffusion | Duo [Duo], [Duo-2] | v1.3 |
| Block diffusion | BD3-LM [BD3-LM] | v1.3 |

### 2.1 Autoregressive Transformer

- Idea: predict each token from the tokens before it; generate left to right.
- Role: the reference family. Every other family is compared with it (section 4.5). Its W1 to W6
  are listed in [questions.md, level 2](questions.md#level-2-the-template-for-every-family); it
  has no W2, because no claim of its own is tested.
- Reference recipe for W1: the Transformer++ that the EBT paper uses as its baseline. The paper
  compares with "the standard Transformer++ recipe" ([EBT] section 4.1, citing [Mamba], [Llama 2]
  and [TTT]) and uses "the Llama 2 transformer implementation" for it ([EBT] Appendix D). Its
  components: pre-normalization with RMSNorm, the SwiGLU activation and rotary position embeddings
  ([Llama 2] section 2.2); AdamW with β = (0.9, 0.999), weight decay 0.01, gradient clip 1, a
  linear warm-up of 1e4 steps then cosine decay to a tenth of the learning rate, context length
  256 and the GPT-NeoX-20B tokenizer ([EBT] Table D.2); no feed-forward multiplier ([EBT]
  Appendix D.1.1); and the learning rate of the Mamba paper ([EBT] Appendix D.1.1).
- Differences of the v1.0 Transformer from that recipe (method.md sections 13, 18.3 and 18.4):
  - characters, with a vocabulary of 65, instead of the GPT-NeoX-20B tokenizer;
  - context length 128 instead of 256 (method.md section 18.8);
  - SwiGLU hidden width 4D, the default of the EBT authors' code, where the paper states no
    feed-forward multiplier (D11);
  - warm-up over 10% of the T training steps (200 steps) instead of 1e4 steps (D13);
  - learning rate chosen by a search over 4 values (method.md section 18.5) instead of the Mamba
    paper's;
  - strict float32 matrix multiplication, where the EBT authors' text scripts set "medium" (D14);
  - model size 256 wide and 6 layers deep, where the authors' thinking experiments use the xxs size,
    384 wide and 6 layers deep ([EBT] Appendix D.1.2 and the authors' S2 script; method.md D5 and
    section 18.8); this project's 384 × 6 is the authors' code xxs shape — 6 layers, width 384, 6 heads of width 64 ([EBT] Table D.1; `model/model_utils.py` at 19420cb) — with the code's 4D SwiGLU (method.md D11 and section 13.4; `train_model.py` `ffn_dim_multiplier` default 4.0); N ≈ 14.16M (14 161 179 non-embedding parameters for the EBT, 14 160 768 for the autoregressive model, method.md section 22.4), not Table D.1's 6.18M, which assumes "no FFN multiplier (FFN dimension being equal to the embedding dimension)" ([EBT] §D.1.1);
  - training length T = 2 000 steps, where the authors' text code schedules 1 000 000 steps
    (method.md D13);
  - batch 32, where [EBT] §D.1.2 states 128 for the S2 thinking runs and the authors' S2 script
    uses 256 (method.md D16); 32 is the batch the paper states for the xxs S1 runs (§D.1.1).
    Correction (26 November 2026): v1.0 said that the batch 32 matches the authors' recipe; it
    does not.
- Code: the causal Transformer of v1.0 in this repository (MIT), on the backbone of the EBT
  authors' text models (method.md section 18.3). Added in v1.1 (planned): best-of-N with selection
  by the model's own likelihood (question C2). Planned: a fill-in-the-middle variant [FIM]
  (question C8), trained in v1.2 (item 24 of the v1.1 list, section 4.9).

### 2.2 Energy-based optimization: EBT

- Idea: a Transformer assigns a scalar energy to a context and a candidate prediction; a
  prediction is made by gradient descent on the energy from an initial candidate [EBT].
- Reference: [EBT]. Official code: <https://github.com/alexiglad/EBT> (Apache-2.0).
- Why chosen: no published independent replication was found in a search on 23 November 2026
  (section 1.2).
- Taken as is or changed: implemented in this repository from the paper and the official code,
  with no code copied from it. Where the paper and the code differ, the implementation follows the
  code; every difference and correction is listed in method.md sections 13 and 14.

### 2.3 Masked discrete diffusion: MDLM

- Idea: tokens are progressively replaced by a mask token; the model learns to predict the
  original tokens from the partly masked sequence. The training objective is a weighted
  cross-entropy that bounds the likelihood.
- Reference: [MDLM]. Official code: <https://github.com/kuleshov-group/mdlm> (Apache-2.0).
- Why chosen: one implementation covers the shared objective of MD4 [MD4], RADD [RADD] and LLaDA
  [LLaDA]. A published text8 reference exists: Table 2 of [2412.10193] reports a retrained MDLM at
  ≤ 1.38 bits per character, against 1.23 for an autoregressive model quoted from earlier work.
- Taken as is or changed: reimplemented in this codebase; the MDLM objective, with the
  simplifications of RADD (no time conditioning) [RADD] and the first-hitting sampler [FHS]. The
  official code is the reference for W1.

### 2.4 Continuous flow: FLM and FMLM

- Idea: text is generated by a flow in a continuous space; a distilled model, FMLM, generates in
  few steps.
- Reference: [FLM]. Official code: <https://github.com/david3684/flm> (Apache-2.0).
- Why chosen: it represents the continuous-flow family.
- Taken as is or changed: reimplemented in this codebase; FLM, and FMLM for 1, 2 and 4 steps. The
  official code is the reference for W1.
- FMLM: in v1.2 it is tested inside FLM's own template, as a claim of its paper (W2, W3), and is not
  part of the main C2 comparison, which compares base models. In v1.3 C2 adds a separate comparison
  of distilled few-step models, FMLM against Duo with its own distillation (section 3).
- Known gap: the paper reports no likelihood; measuring it would require auxiliary training [FLM].
  Its primary comparison is therefore on the generation-quality metrics of section 5.

### 2.5 Recurrent depth

- Idea: a prelude embeds the input, a recurrent core is applied a variable number of times, and a
  coda decodes. More iterations spend more compute at inference without more parameters.
- Why a family: it spends inference compute by iterating a block, one of the three properties
  that define a family (section 2).
- Reference: Huginn [Huginn] (NeurIPS 2025). Official code:
  <https://github.com/seal-rg/recurrent-pretraining> (Apache-2.0).
- Why chosen: it spends inference-time compute in a latent state rather than in tokens.
- Taken as is or changed: reimplemented in this codebase; the official code is the reference for
  W1.
- Control models: a non-looped model with the same parameters and a non-looped model with the
  same FLOPs. Both kinds of comparison are made in [Looped]; [2604.21106] makes the equal-FLOPs
  (iso-depth) comparison. The two control models are part of the family's W5 and are trained from
  its ablation budget. Reason: every family has the same budget for its own questions (principle
  6), and the controls test a component of this family, the recurrence.
- The paper reports a training run whose model learned to ignore its recurrent state, with the
  same validation perplexity for 1 and 32 recurrences [Huginn]; question C2 checks for this in
  every family.

### 2.6 v1.3: Duo and BD3-LM

- Duo: uniform-state diffusion, in which tokens are corrupted towards uniformly random tokens
  instead of a mask [Duo], [Duo-2]. Official code: <https://github.com/s-sahoo/duo>. Its own
  distillation, Discrete Consistency Distillation (DCD, from the Duo paper [Duo]), gives the
  few-step model of the separate C2 comparison against FMLM (section 3).
- BD3-LM: block diffusion, which generates blocks of tokens autoregressively and the tokens within
  a block by diffusion, between the autoregressive and diffusion families [BD3-LM].
- Both are reimplemented in this codebase; the official code of each is the reference for its W1.

### 2.7 Rejected options

| Option | Reason |
|---|---|
| SEDD [SEDD] | Its absorbing case is covered by MDLM: for absorbing discrete diffusion, [RADD] shows that the concrete score is a time-independent conditional distribution of clean data times an analytic time-dependent term (Section 3.1, Theorem 1) and that the objective equals the any-order autoregressive objective (Section 3.3, Theorem 2); its Section 5 notes that [MDLM] derives the same cross-entropy losses as [MD4]. |
| D3PM [D3PM] | Its absorbing-state process is the one that MDLM trains with a continuous-time objective [MDLM], so the MDLM implementation covers it. |
| MD4 [MD4] and LLaDA [LLaDA] as separate entries | Same objective as MDLM; LLaDA is a scale reference. |
| BFN [BFN] | A second continuous method next to FLM; one method represents each family, and FLM was chosen because its distilled model FMLM reaches 1 to 4 steps [FLM]. BFN's character-level result is kept as a reference point: text8, ≤ 1.41 bits per character [BFN]. |
| Diffusion-LM [Diffusion-LM] | Its aim is controllable generation: it denoises Gaussian vectors into word vectors so that a gradient-based algorithm can steer the output [Diffusion-LM]; control is not a question of this project, and the continuous family is represented by FLM. |
| CDCD [CDCD] | A continuous diffusion framework, "continuous both in time and input space" [CDCD], of the same family as FLM, which represents it. |
| SSD-LM [SSD-LM] | It generates blocks of text semi-autoregressively by simplex diffusion over the vocabulary [SSD-LM]; the family that interpolates between autoregressive and diffusion generation is represented by BD3-LM [BD3-LM]. |
| Plaid [Plaid] | A likelihood-based continuous diffusion model whose stated aim is to take first steps towards closing the likelihood gap to autoregressive models; Plaid 1B outperforms GPT-2 124M in likelihood [Plaid]. That scale is outside this project, and the continuous family is represented by FLM. |
| HRM [HRM] and TRM [TRM] | Puzzle solvers, not next-token language models. An autoregressive TRM did worse than a dense Transformer on character tasks [TinyARM]: 12%, 11% and 10% character accuracy on addition, copy and reverse against 80%, 100% and 100%. An independent analysis attributes HRM's ARC-AGI results mainly to its outer refinement loop and data augmentation rather than to its hierarchical architecture [ARC HRM]. |
| Coconut [Coconut] | It needs chain-of-thought supervision, which the data lack: its training curriculum replaces steps of language chain-of-thought data with continuous thoughts. |
| Mercury [Mercury] and Gemini Diffusion [Gemini Diffusion] | Closed; context only (section 1.2). |
| FS-DFM [FS-DFM] | A step-aware fine-tune of a pretrained discrete flow model, from a separate paper; only a distillation from a family's own paper is included (section 3). |
| SDTT [SDTT] for MDLM | A distillation from a separate paper, not from MDLM's own. Only a distillation from the family's own paper is included (section 3), so that each family is tested with what its own paper proposes. |
| State-space and other backbones (Mamba [Mamba], RWKV [RWKV-7]) | Backbone replacements: each changes every family at once, so the families would not share a backbone and the comparison would mix family and backbone. |

## 3. Axes

Three axes are crossed with the families.

| Axis | Values | Question |
|---|---|---|
| Inference-time compute | the shared knob grid 1, 2, 4, …, 64; the x-axis is inference FLOPs per generated character, onto which each family's knob is mapped; diffusion's point at the sequence length is reported as an extra point of that family | C2 |
| Backbone | standard residual connections, DeepCrossAttention [DCA] | C9 |
| Unique data | planned: about 1M, 10M and 90M characters, all subsets of text8 (the sizes follow from the compute marks, item 5, open) | C5; related work [Muennighoff], [Prabhudesai], [Ni] |

Inference-time compute. Knob values are not comparable across families: one EBT step, one
diffusion step and one recurrent iteration cost different amounts of compute. The x-axis of C2 is
therefore inference FLOPs per generated character, counted by the FLOP rule of the version's list
(section 4.9), and each family's knob values are placed on it. The knob grid 1 to 64 is shared;
the sequence length is a natural end point for diffusion only, so that point is reported for
diffusion as an extra point and is not part of the shared grid.

Few-step generation. A distilled few-step model is a second training stage on a base model (FMLM
[FLM], DCD [Duo], SDTT [SDTT], FS-DFM [FS-DFM]); it is not a family, and its steps lie on the
inference-compute axis. The main C2 comparison is between base models. A distilled model is
included only if the distillation comes from the family's own paper: FMLM inside FLM's template
in v1.2, and in v1.3 a separate C2 comparison of FMLM against Duo-DCD. Reason: a distilled model
compared with undistilled ones at 1 to 4 steps would confound distillation with family; and a
distillation from another paper would test that paper, not the family's.

Backbone. DeepCrossAttention changes none of the three properties that define a family (section 2),
only how the layers are connected, and it applies to every family; placing it in one family only
would confound every comparison. It is therefore an axis (question C9) [DCA], [DCA blog]. It is the
only backbone change tested: state-space and recurrent backbones such as Mamba [Mamba] and RWKV
[RWKV-7] replace the Transformer and change every family at once (section 2.7), while
DeepCrossAttention keeps the Transformer and has a reported gain at the same depth as here, 6
layers: on LM1B the perplexity falls from 18.98 ± 0.01 for the Transformer to 18.06 ± 0.01 for DCA
([DCA] Table 5, at about 50M parameters and 131B training tokens, [DCA] section 5). As that gain
was measured with far more data than this project uses, a pilot comes first. Its seeds and its
decision rule are in the v1.2 list (section 4.9).

Unique data. All three points are subsets of text8, so that between the points only the amount of
unique text changes, not its source or its vocabulary. Tiny Shakespeare is not a point on this
axis: it remains the development set and the corpus of the v1.0 regime (section 4.2).

## 4. Protocol

The protocol applies one rule to every family: no family is favoured ([questions.md principle
6](questions.md#a-principles)). Every family gets the same budget, the same protocol and the same
rules, and no family's results are reported with more prominence than another's.

### 4.1 Conditions

- Primary condition: equal parameters (within ±5%, with the non-embedding parameters stated, N of
  [Kaplan] section 2.1: every parameter but the vocabulary and positional maps) and
  equal training FLOPs at fixed compute marks. FLOPs are counted per family, by the rule of item 4
  of the v1.1 list (section 4.9), fixed: the executed matrix-product FLOPs, counted analytically
  and equal to the measured count exactly; the per-step formula is fixed once per model, and the
  total of a run is summed over its steps as drawn.
- Secondary views: equal tokens, and equal wall-clock time on the same machine. They are reported;
  no decision is taken on them.
- Reason: a step costs a different amount of compute in each family. For S1 pretraining with two
  optimization steps, EBTs used 6.66 times the training FLOPs of a comparable Transformer++ [EBT,
  Appendix D.5]. Equal steps, the condition of v1.0, is therefore not a fair condition across
  families ([questions.md principle 1](questions.md#a-principles)).
- The compute-optimal frontier (several sizes and several budgets per family) is v1.4, following the
  scaling-law method for masked diffusion models of [2410.18514].
- Scope of the answers: from v1.1 to v1.3 every family is trained at one model size, fixed in the
  v1.1 list (section 4.9), so the answers of those versions hold at that size only (question C1).
  C10 begins in v1.4 with the compute-optimal frontier.

### 4.2 Data

| Dataset | Role | Reason |
|---|---|---|
| text8 [text8] | main dataset | 100M characters, 27 symbols (a–z and space); published numbers exist for the autoregressive family, MDLM, MD4 and BFN ([2412.10193], [MD4], [BFN]). |
| Tiny Shakespeare | development set; the corpus of the v1.0 regime | the v1.0 corpus (method.md section 18.1); about 1M characters. It is not a point of the unique-data axis, whose points are subsets of text8 (section 3). |
| TinyStories [TinyStories] (CDLA-Sharing-1.0) | main generation-quality dataset, v1.4 | an independent controlled comparison of autoregressive and MDLM models exists on it [2603.22075]. It is used at the character level, like every other dataset, so that compute is counted per character, and with no external model as a judge in a primary metric. |

Out-of-distribution text keeps a fixed rule for mapping its characters onto the training
vocabulary, decided before training.

### 4.3 Tuning

- Equal for all families: the total number of trials, the number of seeds per trial, and the
  compute mark and data size at which the trials are scored. These are fixed in the v1.1 list
  (section 4.9). Reason: equal budget (principle 6); the seeds and the scoring point are part of
  the compute spent on tuning.
- Chosen by each family, declared before its search: which hyperparameters its trials cover,
  centred on the family's reference values (for the EBT including the step size α), and the grid
  spacing. Settings not covered are fixed from the family's paper. Reason: families differ in which
  hyperparameters matter (on text, v1.0 searched 4 learning rates for the baseline, and for the EBT
  3 step sizes at learning rate 1.2e-3 and 1 configuration at 3e-3; method.md section 18.5,
  `results/text/lm/full/search.json`), and declaring the space beforehand keeps the search from
  being shaped by its results.
- Edge rule, recorded before the search: if the best value is at the edge of the grid, one value
  beyond it is tried. That trial is taken from a reserve inside the same total, not added to it;
  trials not used stay unused, and the trials actually spent are reported. Reason: an extension
  added to the total would give a family whose optimum lies at an edge more trials than the
  others.
- The expected best score against the number of trials is reported [Show Your Work].
- The warm-up is not in any trial space: both families use one common number of warm-up optimizer
  steps W, fixed with the compute marks (section 4.9, item 7).

### 4.4 Training length

- Schedule: warm-up, then a constant learning rate, with a cool-down branch at each compute mark
  [Hägele].
- Only cooled-down checkpoints are compared [No Train No Gain].
- A family still improving by more than a fixed δ at the final mark is reported as not converged.
  δ is fixed in the v1.1 list (section 4.9). A conclusion at a mark where a family has not
  converged is reported as conditional on that non-convergence (section 4.9, item 32).

### 4.5 Statistics

Decided 26 November 2026 (section 4.9, item 1).

- Seeds: the number of seeds per family is the smallest that gives 80% power at the minimum
  meaningful effect for superiority under α / m with Welch's test, within the machine-time cap; if
  the cap binds, the achieved power and the effect detectable at 80% power are computed and
  reported. Both are tabulated in method.md section 24. Decided 29 November 2026 (section 4.9,
  item 1): the seeds follow this rule at C1's minimum effect and m, C1 being v1.1's primary
  question; every other comparison reports its achieved power where a pilot standard deviation
  exists, and its standardized detectable effect elsewhere (method.md section 24.6).
- Primary test of a comparison between families: Welch's unequal-variance t-test [Colas], not a
  paired test. [Bouthillier] (Appendix C.2) recommend pairing the compared models, randomizing the
  sources of variation alike for both; this project departs from that recommendation. Its reasons
  are in method.md section 24.2: here a seed shares only the batch order, and at equal FLOPs the EBT
  takes about 7.4 times fewer optimizer steps (method.md section 22.4), so that pairing gains little
  is this project's conclusion. At 5 seeds per family the pair correlation at which a paired test
  would match Welch's test is about 0.3 at m = 1 and 0.5 at m = 8 (method.md section 24.2).
  Bootstrap and permutation p-values are not used at these seed counts [Colas].
- Within a family (W2 to W5), a per-seed statistic or a per-seed difference on the same checkpoint
  or seed is tested against 0 by the one-sample t-test (method.md section 24.4; decided 29
  November 2026, section 4.9, item 29). C5's interaction pairs a seed's two runs within its
  family and compares the families' per-seed differences by Welch's test (item 31).
- For each comparison: the difference of the means and its Welch interval.
- A fixed comparison set per version: each family against the autoregressive reference, plus the
  pairs listed before the version's first measurement. Reason: an all-against-all set grows with
  every family added, which changes the correction applied to earlier comparisons.
- Holm correction [Holm] of the p-values within each question, with the family of tests defined
  per version and per question; no correction across questions, which is stated with every result.
  m is the number of comparisons in the question, not the number of tests (decided 27 November
  2026). Each comparison is read twice from the same data, superiority with Welch's test and
  equivalence with two one-sided tests within ± the practical floor fixed before the pilot;
  Holm's correction is applied over the m superiority p-values and, separately, over the m
  equivalence p-values. Reason: [EMA switching] (sections IV and VII) states that one confidence
  interval for the difference can be interpreted for either objective ("There is no fundamental
  problem associated with the use of this confidence interval as a basis for either mode of
  interpretation"), and that switching raises no multiplicity issue ("There is no multiplicity
  argument that affects this interpretation", IV.1; "there does not appear to be a statistical
  multiplicity issue per se", IV.2) when the margin is fixed in advance, the difficulty being a
  margin defined after the data. The document treats superiority and non-inferiority and sets
  equivalence trials apart ("The place of equivalence trials is so specific that they stand
  alone", section IV); reading it for the two one-sided tests of equivalence, whose bounds are
  fixed before the pilot, is this project's. Reading a test of difference and two one-sided
  tests on the same data follows [Lakens 2017], which gives the four outcomes of the pair:
  statistically equivalent or not, and statistically different from zero or not (Figure 1); it
  does not address multiplicity.
- Intervals reported with Holm-adjusted tests are Bonferroni-adjusted intervals: two-sided Welch
  intervals at level 1 − 0.05 / m for a question of m comparisons, from the same Welch statistic as
  the test. Reason: Bonferroni intervals have a simple form and are conservative, and they agree
  with the Holm test in one direction: Holm rejects at least what Bonferroni rejects, so an interval
  that excludes 0 belongs to a difference that Holm rejects; the reverse need not hold.
- Minimum meaningful effect for superiority of each metric: the larger of a practical floor in the
  metric's own units, the smallest effect of interest set on practical grounds before the pilot
  [Lakens], and a noise floor, 1 times the blinded pooled standard deviation of the list-fixing
  pilot (section 4.9, item 28). The factor 1 is fixed and does not depend on the number of seeds.
  Reason: in [Melis] the best-validation checkpoints lie about one standard deviation below the
  mean of the reruns; that a difference below one seed standard deviation is therefore within
  seed noise is this project's inference.
- Practical floors, decided 26 November 2026, each an absolute difference between two families
  unless stated otherwise:
  - Bits per character (C1, C5): 0.01 BPC. Anchor: the smallest improvement presented as a new state
    of the art on text8 or enwik8, which occurs four times: [Adaptive Span] on text8 (1.07 against
    1.08 of [Transformer-XL]) and on enwik8 (0.98 against 0.99), [Compressive] on enwik8 (0.97) and
    [Feedback Transformer] on enwik8 (0.96). It lies below the 1% minimum improvement of
    [Hutter Prize rules] (about 0.014 at 1.4 BPC; there the minimum award, 1% of the fund, is paid
    for a 1% smaller record). Seed spreads of text8 BPC are rarely published ([D3PM] reports two
    seeds, with ±0.01 to ±0.04 on its diffusion bounds), which is why the pilot measures this
    project's own.
  - Generation divergences (C2: the character n-gram divergence and the compression-based
    divergence to held-out text): the larger of (a) 10% of the gap between the character n-gram
    floor model (section 4.6) and held-out text, measured from held-out text: D(floor-model
    samples, reference) − D(held-out windows, reference), every set of the samples' size, so that
    the plug-in bias both share cancels; a negative gap, a floor model closer to the reference
    than held-out text, is refused; and (b) twice the standard deviation, over
    repeated disjoint draws of the samples' size (at least 10, from declared seeds), of the
    divergence between two disjoint held-out sets, each a set of random non-overlapping windows
    of one split of the samples' count and length (section 4.9, item 8). Rule (b) revised before
    the pilot (owner, 2026-11-29); its old wording was "twice the divergence between two disjoint
    held-out slices of the same size". Reason: the divergence between two finite samples of the
    same text is not zero but the bias of the plug-in estimate, large at n = 8, where most
    8-grams occur once. Measured by M12 at 5000 × 256 (`metric_choice.json`): twice that
    divergence is 0.73 for the n-gram divergence at n = 8 and 1.84 for the NCD, against a
    difference of about 0.04 between real text and an order-5 Markov chain. That bias is the same
    for every model at equal sample size and cancels in a difference between families, so it is
    not the noise a difference must exceed; its spread over draws is. Rule (a) revised the same
    day (owner, 2026-11-29), from 10% of the floor model's divergence to the reference read from
    zero: that reading gave floors of 0.040 at n = 8 and 0.094 for the NCD, at or above the
    measured model differences, since the floor model's divergence of 0.404 holds the 0.366
    that held-out text shows too; measured from held-out text the gap is 0.038 at n = 8, a floor
    term of 0.004, and about 0.002 for the NCD. Both inputs are computed by M12 at the
    configured sample size and stay open in the protocol until item 12 fixes the sample size and
    count, when M12 is rerun. Measured with at least 5000 samples per model, following the README
    of the MAUVE implementation [MAUVE README] ("each distribution must contain at least a few
    thousand samples (we use 5000 each)"), and with identical settings for every model. The
    README's rule of identical hyperparameters concerns MAUVE's own settings ("the
    hyperparameters are exactly the same for the MAUVE scores under comparison"); applying it to
    the settings of these divergences is this project's. No published floor exists; this floor is
    a reasoned convention of this project.
  - Best-of-N selection fraction (C3): 2 percentage points, and never below the effect detectable
    at 80% power with the number of evaluated examples. Anchor: [Card] report minimum detectable
    effects of 0.11 to 5.26 points on GLUE test sets (0.55 to 1.62 excluding WNLI and QQP) and
    mean reported gains of 0.36 to 3.89
    points; the 2 points are a convention of this project.
  - Out-of-distribution BPC ratio (C4): 0.01 in ratio units (about 1% relative), carried over from
    the BPC floor; a reasoned convention of this project.
  - Latency and throughput (C6): 10% relative, on the median and on the 90th percentile, with fixed
    seeds and enough queries to keep the error of the percentile at or below 0.5%. The floor is on
    the log of the time, ln(1.1), so it is relative; C6's minimum effect is the floor alone, the
    pilot measuring no time (section 4.9, item 1; a floor and a standard deviation on different
    scales are refused). Nearest anchor:
    [MLPerf inference rules], whose 10% tolerance of audited performance and whose query-count
    rule for the confidence of a latency percentile are audit rules, not significance rules; the
    floor is a convention of this project. C6 uses the count of the formula ⌈z² p (1 − p) / m²⌉,
    23 886 queries for the 90th percentile at 0.5% margin and 99% confidence; the MLPerf table
    rounds it up to 24 576 and calls itself a suggested starting point.
  - Learning-rate robustness (C7): 0.02 BPC between the families on the learning-rate
    sensitivity of section 4.9, item 17: twice the BPC floor, because the sensitivity is a
    difference of BPC; a reasoned convention of this project.
- Equivalence is pre-registered: two one-sided tests [Lakens] with bounds ± the practical floor of
  the metric above only, fixed before the pilot, so a null result is stated as equivalence when both
  reject. The equivalence p-value is the larger of the two one-sided p-values; within a question
  Holm's correction is applied over the m equivalence p-values, separately from the m superiority
  p-values (above). In interval form, both one-sided
  tests reject at α' = 0.05 / m exactly when the Welch interval at level 1 − 2α' lies inside
  (−bound, bound) (method.md section 24.4). The bounds do not use the pooled standard deviation: the
  blinded pooled standard deviation grows with the true difference between the families, so bounds
  built on it would widen with the effect, and [FDA adaptive] (Section IV) notes a possible
  inflation of the Type I error for equivalence testing.
- The answers of an earlier version stay as they were, under that version's own comparison set
  (principle 5).
- Diffusion likelihoods are upper bounds and are always written "≤" [SEDD].

### 4.6 Reference points

- A character n-gram model, its order chosen on validation data, as the floor.
- The published text8 numbers as the external check (section 4.2).

### 4.7 Effective batch size

- All families train with one common effective batch size, fixed in the v1.1 list (section 4.9):
  the number of fresh training windows per optimizer step, the same for every family. The EBT's
  replayed rows are part of its method and are counted in its FLOPs, not in the batch. Reason:
  every family sees the same amount of data per step, and extra compute is charged through the
  FLOP count.
- Gradient accumulation exists to reach that batch size within the 16 GB of memory of the machine.
- Reason for one batch size: the reference papers use different batch sizes. At equal training
  compute, a batch size per reference paper would give each family a different number of
  optimizer steps, so the comparison would mix the family with its number of updates.

### 4.8 Context length

- One sequence length for training and evaluation, the same for all families. The likelihood
  metric is computed on the same non-overlapping blocks of that length for every family; a sliding
  window is not used in the primary metric.
- Reason: bits per character depend on the context each character sees. An autoregressive model
  evaluated with a sliding window sees almost the full context for every character, a diffusion
  model only its block; equal blocks give every family the same context.
- The value is fixed in the v1.1 list (section 4.9).

### 4.9 Pre-registration

Each version has its own numbered list of the settings that are fixed before its first
measurement, with a status: open; fixed in part, with its date and its open parts named; or fixed
with its date. A version's first measurement starts only when every item of its list is fixed.
Measurements that exist to fix items of the list (hardware time and memory, FLOP counts, the
list-fixing pilot on text8 with its blinded pooled spread and late-curve noise (item 28), the
entropy of held-out text, the representativeness of the C5 prefixes, latency repeatability, the
feasibility of the span index, the availability of an energy measurement) are not measurements of
a question: they report no difference between families and
decide no question, and their outputs are committed with the command that wrote them. Every later
version has its own list, fixed before its first measurement and covering its new families: for
each, at least its FLOP rule, its declared trial space, its C6 inference optimizations, its
temperature-setting method for the entropy target, its C3 confidence score and how better candidates
are judged, and its W1 check against the official code. Reason: principle 3 of questions.md; a
setting fixed before any measurement cannot be shaped by the results.

v1.1 (autoregressive and EBT under the protocol):

1. For each of C1 to C8: its hypothesis, primary metric, decision rule, minimum meaningful effect
   and Holm family. C8 is fixed here, before its first measurement in v1.2. Status: fixed in part
   2026-11-26 and 2026-11-29, the machine-time cap open. Fixed 2026-11-26: the statistics of
   section 4.5 (Welch's test, Bonferroni-adjusted Welch intervals, Holm within each question and
   no correction across questions, no bootstrap or permutation p-values [Colas]); the minimum
   meaningful effect for superiority is the larger of a practical floor [Lakens] and 1 times the
   blinded pooled standard deviation of the pilot (item 28) [Melis]; equivalence by two one-sided
   tests [Lakens] at ± the practical floor only is pre-registered; the seeds per family are the
   fewest giving 80% power at the superiority effect under α / m, within the machine-time cap, or
   else the achieved power and the effect detectable at 80% power are
   reported (method.md section 24). Fixed 2026-11-26: the practical floor per metric, which is also
   the equivalence bound (section 4.5, with each floor's anchor; the floors for generation
   divergences, the out-of-distribution ratio, latency and learning-rate robustness are reasoned
   conventions without a published standard). Fixed 2026-11-29 (owner): the texts of the
   hypotheses and decision rules, in the rule configuration
   `src/equipoise/protocol/text8_report.toml` (method.md section 24.6):
   - Hypotheses are two-sided: no direction is pre-registered.
   - The comparison set is the EBT against the autoregressive model (item 19).
   - Each comparison is read twice on the same data: superiority by Welch's test (for a contrast,
     its Welch statistic) with Holm, and equivalence by TOST at ± the floor with Holm (section
     4.5).
   - The verdict table, read in order, the first matching row giving the verdict, its conditions
     on computed quantities only: (1) superiority rejected, equivalence not rejected and |D| at
     least the minimum effect: "<family> better"; (2) the same with |D| below the minimum effect:
     "<family> better, below the minimum meaningful effect"; (3) superiority and equivalence both
     rejected: "different but within ± the floor"; (4) superiority not rejected, equivalence
     rejected: "equivalent within ± the floor"; (5) neither rejected: "inconclusive". Source: the
     four outcomes of a test of difference and TOST on the same data, [Lakens 2017] Figure 1
     ("four combinations of test results that are statistically equivalent or not and
     statistically different from zero or not"), and [Lakens] (the Version of Record), who
     recommend performing both on the same data ("We recommend that researchers by default
     perform both a null-hypothesis significance test and an equivalence test on their data",
     p. 267) and state for the fifth: "If the observed effect is neither statistically different
     from zero nor statistically equivalent, there is insufficient data to draw conclusions"
     (p. 260). Splitting the first outcome by the minimum effect
     is this project's. "<family> better" names the family whose mean is better in the direction
     in which the metric improves (lower BPC, divergence, ratio, time and sensitivity; a higher
     selection fraction), a convention of this project; within a family (W2 to W5) the same five
     outcomes are read against 0, "greater than 0" and "less than 0" in place of "<family>
     better", also this project's convention.
   - At a mark reported as not converged, the verdict is marked conditional (item 32): every
     section that compares at a mark carries the note, and each comparison at a mark of `final`
     a conditional flag beside its verdict, computed once δ and the window are fixed (item 18).
   - Seeds per family follow the power rule of section 4.5 at C1's minimum effect and m, C1 being
     v1.1's primary question; every other comparison reports its achieved power where a pilot
     standard deviation exists, and its standardized detectable effect elsewhere. Source:
     [ICH E9] section 3.5: "The number of subjects in a clinical trial should always be large
     enough to provide a reliable answer to the questions addressed. This number is usually
     determined by the primary objective of the trial."
   - Minimum effect: max(floor, 1 × the pilot's blinded pooled standard deviation) only where the
     pilot measures the same quantity: the validation BPC for C1, C5 and W5; the n-gram divergence
     and NCD at the entropy target for C1's sample-quality profile, which at knob 1 is exactly
     the quantity the pilot measures (owner, 2026-11-29), and for C2, an approximation, since
     C2's statistic averages them over the knob values. Everywhere else the floor alone (C3, C4,
     C6, C7 and W2 to W4), stated with each result. The pilot's settings this relies on are
     fixed with this item (owner, 2026-11-29): `pilot_metrics = ["validation_bpc",
     "ngram_divergence", "ncd"]` and `pilot_knob = 1`; before any run the pilot checks that every
     minimum-effect source of the rule file is one of its metrics, measured at the knob that
     source assumes, and refuses otherwise (`report_config.check_minimum_effect_sources`).
   - Per question, the primary metric, the comparisons (which fix m) and the floor: C1 item 9;
     C2 item 30; C3 (items 8 and 13) the selection fraction as `metrics/selection.py` defines it,
     judged by item 8's judge, m = 1 at the largest evaluation mark, floor 2 percentage points and
     never below the detectable effect (section 4.5); C4 the ratio of out-of-distribution BPC to
     test BPC, m = 1 at the largest mark, floor 0.01; C5 item 31; C6 the medians of the time to
     first character at batch 1 and of the throughput at the largest measured batch (item 16),
     at both points, m = 4, floor ln 1.1 on the log of the time, the 90th percentiles a secondary
     family, a point a family does not reach undefined and kept in m; C7 item 17; C8 (v1.2) the
     BPC, or its upper bound "≤", of the missing middle span given its prefix and suffix, on the
     test split, each v1.2 family against the fill-in-the-middle autoregressive model, by this
     rule, the span lengths and positions fixed in the v1.2 list with item 24.
   Open: the machine-time cap, from the cost projection, before the pilot; and what depends on
   items still open: C1's m and its secondary families' comparisons (the marks, item 5), the
   divergence floors' inputs (measured at item 12's size), C3's detectable effect (the evaluated
   examples, item 12) and C8's spans (the v1.2 list, item 24).
2. The single model size used in v1.1 to v1.3 (section 4.1). Status: open: fixed from the hardware
   and cost measurements only, before the pilot (item 28).
3. The context length (section 4.8). Status: fixed 2026-11-24: 256 characters.
4. The FLOP counting rule per family: analytic or measured; for the EBT, the second-order term, the
   two input streams and the replay rows; random step and iteration counts; whether cool-down
   branches count. Status: fixed 2026-11-24, 2026-11-25 and 2026-11-26. Fixed 2026-11-24: the
   analytic count per kind of step (for the EBT the second-order step, the input-gradient-only step
   and the inference step), checked against the measured count. The two input streams are counted.
   Random step counts are charged as drawn, and replay rows are counted. The FLOPs of a compute mark
   are those of its trunk up to the start of its cool-down plus its own cool-down branch; the total
   cost of all branches is reported as a separate number. Fixed 2026-11-26, replacing the one-sided
   check of 2026-11-24 against the convention of [EBT] Appendix D.5: the sensitivity of the C1
   conclusions to the FLOP rule is pre-specified, in the spirit of [ICH E9(R1)] (which concerns the
   assumptions behind an estimand): (a) a grid of multipliers on the EBT's counted training cost,
   0.5, 0.75, 1, 1.33 and 2, with the comparison recomputed at each; (b) one named alternative in
   each direction, the convention of Appendix D.5 (F + B + B = 10N per token of the doubled
   sequence, that is 20N per observed token per thinking step (5 forward passes of 2N per
   doubled-sequence token; the 5 is this project's derivation), so 20N × k per observed token per
   training call of k steps, replayed rows included, more expensive for the EBT than this
   project's rule) and "replayed rows not counted" (cheaper for the EBT); corrected 2026-11-28
   (owner) from 20N per call, which D.5 does not give: it states F + B + B per second-order step
   and that more steps and the replay buffer use more FLOPs; (c) the tipping-point cost ratio in
   each direction at which a C1 conclusion changes, reported. A comparison at a cost other than a compute mark interpolates
   linearly in log FLOPs between the two neighbouring cooled-down endpoints, with no extrapolation
   beyond the smallest or the largest mark. Fixed 2026-11-25: what is counted is, for every family,
   the executed matrix-product FLOPs (2·m·n·k per product): every product the implementation
   computes, including attention entries that a mask later removes and the EBT's soft input
   embedding (the candidate distribution over the vocabulary times the embedding matrix);
   element-wise operations (normalization, activations, softmax, noise, step updates) and index
   lookups (the token-embedding gather of both models) are not counted, for every family alike,
   because this is what torch.utils.flop_counter.FlopCounterMode counts. The analytic count must
   equal the measured count exactly, per kind of step, at every size tested; any difference is an
   error in the formula, found and fixed, not absorbed by a tolerance. The counts of the
   autoregressive model and the text EBT are in method.md section 22; the counts at the v1.1 model
   size follow from item 2 and the formulas, and are checked again by measurement at that size.
5. The compute marks; the number of passes over each unique-data subset follows from them (C5).
   Status: open, together with the cool-down fraction, 20% of each mark's FLOPs or 10% as the
   cheaper alternative.
6. The common effective batch size (section 4.7). Status: open.
7. Tuning: the total number of trials and the reserve for the edge rule, the seeds per trial, the
   compute mark and data size at which trials are scored, and each family's declared trial space
   (section 4.3). Status: fixed in part 2026-11-26: the warm-up is one common number W of warm-up
   optimizer steps for both families, not part of a trial space. Floor: W ≥ 2 / (1 − β2) of the
   optimizer, the default of [Ma-Yarats] (linear warm-up over 2 / (1 − β2) steps), used here as a
   floor; with AdamW's β2 = 0.999 (method.md section 18.4) that is 2 000 steps. Ceiling: W at most
   20% of the EBT's optimizer steps at the smallest compute mark, and ending before its first
   cool-down, a ceiling adapted from the 20% cap of [Porian] (footnote 5, for cosine-decay runs, as
   a share of the run's tokens); applying it at the smallest compute mark before the first cool-down
   is this project's rule. If the floor exceeds the ceiling, the smallest mark is too small for the
   EBT; that is recorded, and W is not cut below the floor. W is fixed with item 5 from the cost
   measurements. Robustness: at the smallest mark both families are also trained with W / 2 and 2 W,
   and a change of their order is reported. Warm-up is counted in optimizer steps, as in [RAdam],
   [Kalra-Barkeshli], [Kosson], [Hägele] (300 steps for most runs, 1000 to 3000 for longer runs) and
   [EBT] (10 000 steps for both families, Tables D.2 and D.3). Decided (owner, 2026-11-28): the
   floor is computed exactly, ⌈2 / (1 − β2)⌉ in rational arithmetic on the decimal value of β2; "the
   smallest compute mark" is the smallest mark any training stage trains to (the compute marks, the
   scoring mark, the C5 subset marks, and the C7 and W5 marks), checked once before any work
   (superseded the same day, below: the marks fixed with W only); the W5 ablations train at the
   common W, so that one setting is changed at a time; the robustness runs at W / 2 and 2 W are
   checked, before any run, to end before the first cool-down for both families, and record the
   common W they derive from. Each trial axis declares its spacing, geometric or linear, and the
   edge rule extrapolates by it; a geometric axis takes positive values only. When every trial of a
   family has diverged, tuning makes no choice and stops. Decided (owner, 2026-11-28): W is fixed
   with item 5 and does not move after tuning; the ceiling is taken at the smallest of the marks
   fixed with W, the compute marks and the scoring mark, and no longer at the C5, C7 and W5 marks;
   `tune` records W, its ceiling and those marks in each tuned choice, and no later stage decides
   the ceiling over other marks. Marks fixed after W must be compatible with it: a C5, C7 or W5 mark
   below the smallest mark at which W stands (W within its ceiling, or, for W taken as the floor
   over the ceiling, the smallest mark it was decided at) is refused before any work, as too small
   for the common W. Open: the total number of trials and its reserve, the seeds per trial, the
   scoring mark and data size, each family's trial space, and the seeds of the robustness runs
   (`robustness_seeds`); fixed before the pilot, the trial
   budget with the cost projection.
8. The exact definition of each metric (section 5), including how better candidates are judged
   for C3. Status: fixed 2026-11-29 (owner), with 2026-11-24: MAUVE is exploratory, not
   reported as a result; in C3 a candidate is selected only by the model's own score (item 13).
   Better candidates are judged by the character n-gram model of section 4.6, which only
   evaluates (`c3_judge = "ngram_bpc"`); C3's statistic is the selection fraction as
   `metrics/selection.py` defines it. The parameters below rest on the list-fixing measurement
   M12 (`python -m tools.v11_budget metric-choice`, records
   `results/v1.1-stage1/2026-11-29/metric_choice.json` and `metric_choice.md`): 5000 rows of 256
   characters against as many random windows of the test split, 3 repeats from declared seeds,
   mean ± standard deviation over them.
   - The n-gram order of the divergence: `ngram_order = 8`. Rule, a convention of this project:
     the largest n at which the divergence of held-out text to the reference stays below 0.5, so
     that worse models keep room on the scale. Measured: held-out 0.405 ± 0.002 at n = 8 and
     0.521 ± 0.002 at n = 9; an order-5 Markov chain fitted on the training split 0.444 ± 0.001
     at n = 8. Below n ≈ 7 the divergence does not separate an order-5 chain from real text,
     since such a chain reproduces every (k + 1)-gram statistic: at n = 6 held-out 0.175, the
     chain 0.173. n = 3 to 9 are reported as a supplementary profile. The choice holds at
     5000 × 256; if item 12 fixes another sample size or length, M12 is rerun and n re-chosen by
     the same rule.
   - The held-out rows: `reference_split = "test"` for the confirmatory stages, the validation
     split for the pilot (which never reads the test split); `sample_count` random
     non-overlapping windows of `sample_length` from that split, positions from a declared seed
     (`sample_quality.reference_windows`), the same count and length as the samples, so that both
     sides have equal size; one field, `sample_count`, gives both counts (2026-12-01). Reason: two adjacent contiguous slices are more alike than
     random places of text8, since they share articles; windows match how samples are made, many
     short independent pieces. The floor's rule (b) of section 4.5: two disjoint sets of such
     windows of the same split. Measured, between two disjoint sets: 0.366 ± 0.001 at n = 8 and
     an NCD of 0.921 ± 0.001.
   - The NCD: `compressor = ["xz", 9, 67108864]`, LZMA2 at level 9 with a dictionary of 64 MiB,
     which exceeds len(xy) [Cebrian]; `ncd_pairing = "joined"`, the samples joined by "\n"
     against the reference windows joined by "\n". Measured: held-out 0.937 ± 0.001, the
     order-5 chain 0.964 ± 0.001, the order-2 chain 0.998.
   - The judge's order: chosen by `choose_order` on the validation split among the orders 2 to
     11, each built on the whole training split; its BPC measured on the whole validation split
     (5 000 000 characters), 1.6405 at order 7, 1.5931 at 8, 1.5671 at 9, 1.5556 at 10 and 1.5517
     at 11, so the chosen order is 11 (`judge_ngram_order = 11`), its model 2.5 GiB, with a gain
     from 10 to 11 of 0.0039. Reason for stopping at 11: the BPC gain from 10
     to 11 is 0.0039, below the 0.01 floor, and order 12 needs more memory than the build allows
     next to the evaluated model (the model grows from 1.5 GiB at 10 to 2.5 GiB at 11; the build
     reached a resident peak of 3.4 GiB).
   - The divergence floor's inputs (section 4.5, rules (a) and (b) revised 2026-11-29), measured
     by M12 at 5000 × 256 over 10 disjoint draws: rule (a)'s `model_gap`, the order-11 judge
     model's divergence to the reference minus that of held-out windows, 0.4039 − 0.3657 = 0.0383
     at n = 8 and 0.9429 − 0.9212 = 0.0218 for the NCD (the model's and the Markov chains' rows
     hold only generated characters: the seed, the first characters of a training window, is
     their context, not part of the row, as a stage's prompt is not part of its sample);
     rule (b)'s `held_out_sd`, 0.0009 and 0.0010; the floors they give, max(0.0038, 0.0018) =
     0.0038 at n = 8 and max(0.0022, 0.0020) = 0.0022 for the NCD. They stay open in the protocol
     until item 12 fixes the sample size and count.
   - Calibration: 15 equal-width bins, as [Guo] Table 1 ("ECE (%) (with M = 15 bins)").
   Open, with item 12: the sample length, count and prompt, and so the held-out rows and the
   divergence floor's inputs, which are measured at that size.
9. The primary metric of C1 and its decision rule, given exact likelihoods, upper bounds and
   FLM without a likelihood. Status: fixed 2026-11-29 (owner): the test BPC, exact for both v1.1
   families, primary, one comparison per compute mark (m = the number of marks, item 5), floor
   0.01, minimum effect from the pilot's validation BPC, by the rule of item 1. The sample-quality
   profile at matched entropy (C2's records at knob 1) is a secondary family with its own Holm
   correction, not used for the verdict of C1. Reason: the BPC is exact for both v1.1 families, is
   the established text8 metric, and its floor of 0.01 is anchored in published steps on text8
   and enwik8 (section 4.5); the profile depends on items 8 and 11 and is noisier. v1.2, where FLM
   has no likelihood, fixes its own primary metric in its list (principle 5). Open: m, with the
   marks (item 5).
10. The inference step at which the EBT's likelihood enters C1. Status: fixed 2026-11-26: the
    largest trained step count, 4, read in code from the training configuration's `steps_max`
    (`tasks/families.evaluated_steps`), the one source of the value, as is the top count of item
    25 (2026-12-01). Reason: the authors' code validates S2 models at the largest
    trained count (`model/nlp/ebt.py`, line 107, the branch without randomness, commented "use
    max steps"); the paper claims no gain beyond the trained
    range ([EBT] Appendix A.2); choosing the count on validation data would give the EBT a selection
    the autoregressive model does not get. The other step counts are a secondary sweep, declared
    here, with their inference FLOPs counted. Sweep counts fixed 2026-12-03 (owner):
    `step_sweep_counts` = [1, 2, 3, 4, 8, 16] (`text8_evaluation.toml`): the EBT's test BPC at each
    count, at the evaluated marks of `final`, with the inference FLOPs of each count
    (`evaluation_flops`); descriptive only, with no test, no Holm family and no verdict, in a
    section of its own in the report. Reasons:
    - the paper defines thinking longer as more optimization steps at inference ([EBT] Table 2:
      "Thinking Longer denotes more optimization steps") and measures thinking scalability in
      forward passes, one per optimization step for an EBM ([EBT] section 4, its introduction:
      "one for every forward pass completed (for EBMs this is one function evaluation per
      optimization step)"; the measure of Figure 6 in section 4.1.2);
    - the authors trained with two or three steps and could not go further ([EBT] Appendix A.2:
      "we primarily trained EBTs with either two or three optimization steps"; "we were unable to
      successfully increase past two or three steps"); this project trains with k in {2, 3, 4}
      and evaluates at 4 (above);
    - within the trained range, item 25 already measures 1, 2 and 4 steps (`t25`); the sweep adds
      3 and, beyond the trained range, 8 and 16: whether thinking longer than trained still
      lowers BPC at this scale, which Appendix A.2 leaves untested;
    - doubling the count beyond the trained range is this project's grid convention; 16 steps
      cost about 4 times the inference FLOPs of the evaluated count, and the FLOPs of every count
      are counted and reported beside its point;
    - the counts are declared before any measurement, so that their choice cannot follow the
      results (pre-registration, this section).
11. The entropy target of C2 (the entropy of held-out text) and how each family's sampling
    temperature is set to reach it at every knob value. Status: fixed in part 2026-11-24 and
    2026-11-26. Fixed 2026-11-24: the result
    is the quality-entropy curve over a grid of temperatures, sampled in float64, with entropy the
    mean per-sample unigram entropy of the generated sequences. The value in the table is the point
    on that curve at the entropy of held-out text8 cut to the same length, with the interquartile
    band of the per-sample entropies of held-out text; the grid gives the curve, and bisection
    between grid points finds the temperature of that point. Open: the temperature grid, the
    sample length, the bisection's tolerance and iterations (`temperature_tolerance`,
    `temperature_iterations`) and C3's sampling temperature (`c3_temperature`). Fixed 2026-11-26: the entropy
    of held-out text is computed on text8's validation split directly; it needs no model.
12. The sampling and generation budget: number and length of samples per model. Status: open.
13. The confidence score each family uses for C3. Status: fixed 2026-11-24 and 2026-12-01. Fixed
    2026-11-24: a candidate is
    selected only by the model's own score, the EBT's final-step energy for the EBT and the
    likelihood for the autoregressive model; the n-gram model and any other model only evaluate
    and never select. The EBT's score at position j is the final-step energy of the optimized
    prediction given the characters before j: the character drawn at j enters the scores of later
    positions through their context, not its own, and the last generated character enters no
    score. This is the quantity of the authors' self-verification (`model/nlp/ebt.py`,
    `ebt_advanced_inference`: per position, the argmin of the final energy over several optimized
    predictions). The text EBT's energy at one-hot characters is not trained in S2, which has no
    contrastive term, here and in the authors' S2 text runs, so it is not used as a score. Fixed
    2026-12-01 (owner): each family's own score of a candidate is the mean over its scored
    positions, the one rule by which both C3 and the autoregressive model's best-of-N knob
    choose, implemented once in code (`inference/sampling.sequence_cost`). Reasons:
    - The reference practice for best-of-N selection by a model's own likelihood is the mean
      log-probability per token: in [Codex] §3.3 the sample with the highest mean token
      log-probability outperforms a random sample, while the sum "can perform slightly worse than
      picking randomly"; [Kang] §3.2 uses the average log-probability: "both measures are
      equivalent when selecting the most certain response" (v1). A summed log-probability is biased towards short outputs when lengths
      differ, corrected in practice by dividing by the length ([Murray-Chiang] §1; its §2.2
      traces the bias to the end-of-sentence probability).
    - In C3 every candidate of a prompt has the same length (one `sample_length` per stage,
      `experiments/selection_v11.py`), and the reduced score is used only to choose the lowest
      (`inference/best_of_n.choose`), so the mean and the sum choose the same candidate. The mean
      is kept as the practice: it stays correct if a later family's candidates differ in length,
      and it reads per character, like BPC.
    - The EBT's score per position stays the authors' self-verification quantity above; the mean
      over positions does not change it.
14. The out-of-distribution text used with text8 and its character mapping (section 4.2).
    Status: fixed 2026-11-24: Pride and Prejudice, the out-of-distribution text of v1.0 (method.md
    section 18.1), mapped onto the 27 symbols by the wikifil rules of [text8].
15. How the C5 subsets of text8 are cut. Status: fixed 2026-11-25: the subsets are nested prefixes
    of the training split, the subset of N characters being the first N characters of the 90 000
    000-character training split. Reason: between two points of the unique-data axis only the amount
    of data changes, while random blocks would add a second source of variation that needs several
    draws. The sizes follow from item 5 (the compute marks); see method.md section 21.4.
16. C6: the common quality level for the second latency point, the conditions under which latency
    and peak memory are measured, and the implementation of each family: each family is measured
    in its best exact implementation, declared before measuring: for the autoregressive model the
    key-value cache, for the EBT the cached observed stream with thinking on the newest prediction
    only. C6 times the generation only; the own score is timed apart as a cost of C3. Status:
    fixed in part 2026-11-25 and 2026-11-27.
    Fixed 2026-11-25: the key-value cache for the autoregressive model. Fixed 2026-11-27: each
    family is measured in its best exact implementation: the autoregressive model with its
    key-value cache; the EBT with its observed stream computed once per character and its
    per-layer keys and values cached across characters, and its thinking run on the newest
    prediction only (each prediction attends only to the observed stream and to itself, and
    nothing in the thinking loop couples positions; method.md section 25.6). The FLOPs of C2 are
    split into generation and own score. The FLOPs of recomputing the whole sequence for every
    character, the setup of the authors' `inference/nlp/generate_text.py` for both models, are
    reported as a comparison line, computed analytically (method.md sections 22.6 and 25.7).
    C6 times generation only: the sampler's generation without its own score, one code path for
    every family; the own score is timed separately and reported as a cost of C3 (method.md
    sections 25.1 and 26.9). The autoregressive generation computes the negative log-likelihood of
    each drawn character, which best-of-N chooses by, so that time is in C6. Decided (owner,
    2026-11-28): the sampling temperature of the timed generation is a field of the evaluation
    configuration and is recorded in the conditions of every timing; the quality level names one
    of C2's sample metrics, checked before any work; C3 selects by the sampler's own score, the
    one implementation of each family's score (method.md section 26.7). Open: the quality level,
    the timing temperature, the other families' optimizations and the measurement conditions.
17. C7: the common learning-rate grid (1/4, 1/2, 1, 2 and 4 times the best learning rate) and its
    seeds. Status: fixed in part 2026-11-25 and 2026-11-29: the grid of section 5. Fixed
    2026-11-29 (owner): per seed, the learning-rate sensitivity of [Wortsman] (section 2.2): with
    ℓ* the loss at the best learning rate of the grid and ℓ0 the loss at initialization,
    E_η[min(ℓ(η), ℓ0) − ℓ*], here the mean over the five multipliers of the test BPC, ℓ0 the test
    BPC of that seed's initialized model, evaluated once (the `C7Initial` record; method.md
    section 23.7). A diverged run contributes ℓ0; the divergence fraction per family is reported
    beside the statistic, not tested. The divergence rule is a
    non-finite loss, the engine's (`c7_divergence_rule = "non_finite"`). m = 1 at C7's mark; floor
    0.02 BPC on the learning-rate sensitivity (section 4.5). A seed whose five runs all diverge
    has no defined sensitivity (ℓ* = ℓ0 would score it 0, the best value): its value is
    undefined, excluded and counted, the seed is listed by name, and the divergence-fraction table
    shows it (owner, 2026-11-29). Reason: the worst-case BPC is undefined or
    arbitrary when a run diverges, and dropping diverged runs would hide the instability C7 asks
    about. [Wortsman] use the validation loss; the test BPC is this project's choice, and a
    diverged run contributing ℓ0 is this project's rule. Open: the seeds per grid point.
18. The δ for "not converged" (section 4.4). Status: open: δ, and the window over which the
    improvement is measured (a fraction of the run's FLOPs), both from the late-curve noise of the
    pilot (item 28), which the pilot reports pooled across the families (method.md section 23.6).
    Decided (owner, 2026-11-29): once δ and the window are fixed (`not_converged` in the rule
    file), the report computes not_converged per family and mark of `final` from the runs'
    validation curves ending at that mark (`MarkResult.validation_curve`), the family's late
    change being the mean over its seeds (this project's), and sets a per-comparison
    "conditional" flag beside the verdict, whose words stay as they are; until then it says "not
    computed: item 18 open", and no comparison at a mark of `final` has a verdict, as with any
    other open rule (2026-12-01).
19. The comparison set of v1.1 (section 4.5). Status: fixed 2026-11-29 (owner): the EBT against
    the autoregressive model, the only pair of v1.1.
20. How each family's W1 check against its reference runs on this hardware. Status: decided
    (owner, 2026-11-28; revised 2027-01-01). The checks are exact in float64 on the CPU. The same
    checks run on CUDA, v1.1's platform, in float32 with a stated tolerance, and on MPS only where
    they execute code that v1.0 runs on MPS. The pytest marker `w1` selects them (method.md
    section 27.3).
21. The W5 budget, the same for every family: the number of ablated components, the runs per
    component, and the compute mark and data size of those runs. Status: fixed in part
    2026-11-27: W5 has no decision rule of its own; it uses that of section 4.5 and item 1, Holm
    within W5 as within every question (questions.md, G6). Fixed 2026-11-28 (owner): W5's
    reference is an unablated run per family and seed, at the same mark, data size and seeds as
    the ablations and inside the same equal budget; W5 compares each component with it. Open: the
    number of ablated components, the runs per component, and their compute mark and data size.
22. The compute mark and data size of the C7 runs. Status: open.
23. How energy per character is measured and logged, or that it is not measured in v1.1. Status:
    fixed in part (owner, 2026-12-02): option 3, the chip's energy from the IOReport counters
    through zeus-apple-silicon as the main source and the system's input energy from the power
    telemetry as an independent cross-check, both without elevated rights, each above the idle
    power measured around it ([Zeus Apple silicon], [MLPerf Power]; method.md section 26.11).
    On an NVIDIA GPU (CUDA; owner, 2026-12-03): the GPU's energy from NVML's cumulative energy
    counter (`nvmlDeviceGetTotalEnergyConsumption`) read through Zeus ([Zeus]), never sampled
    instantaneous power, since on A100 and H100 GPUs "only 25% of the runtime is sampled for power
    consumption" ([Yang power]); a GPU without the counter records null with the reason; the host's
    input energy is not available, so the checks that need it are "not applicable on this
    platform". v1.1 is measured on CUDA only (owner, 2026-12-31): the Mac's sources of option 3
    (the IOReport counters through zeus-apple-silicon, the power telemetry) were removed with
    their checks, and the energy check judges the GPU's counter alone. Closed after the energy
    check (`energy-check`, run before M1) has passed on the platform the timings are made on.
24. The fill-in-the-middle variant for C8: trained at the same compute marks as the other C8
    models, with the tuned settings of the autoregressive model and no separate search. Reason: C8
    tests infilling, not tuning, and the other families infill without a separate model. Status:
    fixed 2026-12-01 (owner): the variant trains in v1.2, with MDLM and FLM, not in v1.1; its
    mode and rate are fixed in the v1.2 list (item 4 there) with the other v1.2 training recipes;
    its compute marks are those of item 5. Reasons: C8 is measured in v1.2 and its other models
    first exist there, the causal EBT does not infill, and no v1.1 question uses the variant;
    training every C8 model with one code version, on one machine, in one series of units keeps
    C8 free of a code-version difference (a variant trained in v1.1 would carry v1.1's code
    fingerprint against v1.2's); and v1.1's cost projection (M1b) counts only what v1.1 uses.
    Rejected: training v1.1's autoregressive model itself with the transform, the
    "FIM-for-free" property of [FIM] §4.1, which was shown at 50M to 6.9B parameters on 100B
    tokens, not at this scale; [Code Llama] §3.2 and Table 5 report a cost on left-to-right
    pass@k of 0.6 points on average at 7B and 1.1 at 13B with an unchanged test loss;
    [DeepSeek-Coder] §3.1.2 finds that a 100% rate gives the weakest code completion; and it
    would train the two C1 families on differently transformed data and break the continuity
    with v1.0. Rejected: fine-tuning v1.1's autoregressive model into the variant in v1.2: in
    [FIM] §5 only one of 16 fine-tuned variants closed the gap to the model pretrained with the
    transform, and joint pretraining is the more effective. The fill-in-the-middle transform is
    built in v1.2 with the code that trains the variant, not before (method.md section 25).
25. The question raised by the descriptive G5 observations of v1.0 ([questions.md,
    G5](questions.md#g5-does-thinking-help-more-out-of-distribution)): the effect of thinking at
    small step counts (1, 2 and 4 steps, including the evaluated step count) and its dependence on
    the distance from the training distribution. Its hypothesis, metric, decision rule, minimum
    meaningful effect and Holm family are fixed with the other items of this list, before the
    first v1.1 measurement. Status: fixed 2026-11-24 and 2026-11-29. Fixed 2026-11-24: a
    confirmatory test of the effect
    uses only checkpoints not seen in v1.0: the v1.1 text8 final checkpoints, trained for both
    families under the equal schedule, so it adds no budget for one family (principle 6). An
    exploratory reproduction on the v1.0 checkpoints, if run, comes only after the hypothesis,
    metric, decision rule, minimum meaningful effect and Holm family are written into this list,
    and is reported as exploratory. Fixed 2026-11-29 (owner): the confirmatory test is W2 (b)
    (item 29), the claim of [EBT] Figure 7 ("As the data becomes more OOD, thinking leads to
    greater performance improvements"): per seed, (BPC₁ − BPC₄ on the out-of-distribution text) −
    (BPC₁ − BPC₄ on the test split), on the same checkpoint, the largest evaluated mark of `t25`;
    a two-sided one-sample test against 0 by the rule of item 1; floor 0.01 BPC, minimum effect
    the floor alone; in W2's Holm family (m = 2). The out-of-distribution text is that of item 14
    (`distance_points = ["ood"]`), so the distance has two points, the test split and that text.
    The BPC at 1, 2 and 4 steps per split is reported descriptively, with no test.
26. A worked example of one thinking step whose numbers can be checked by hand (questions.md,
    [G1](questions.md#g1-is-the-implementation-faithful-to-the-method)): the energy, the inputs, the
    step size and where the example is published. Status: decided (owner, 2026-11-28).
    - The example is one evaluation step of the S2 text loop, exactly as configured, through the
      project's own `ThinkingLoop`: the softmax as the candidate transform, the gradient with
      respect to p, the step p − α · exp(E / 9) · ∇_p E, then `norm_pred` (an RMSNorm with
      weight 1 and PyTorch's default ε, whose float64 value the example states).
    - It has no Langevin noise and no step-size jitter.
    - The energy is E(p) = Σ_v w_v p_v + (c / 2) Σ_v p_v² over 3 symbols at one position.
    - It is published in method.md section 5.3, to 6 significant digits.
    - That table is the only copy of the numbers: `tests/test_w1.py` reads it.
27. Whether the text EBT is also evaluated with the training Langevin noise (σ = 3, the authors'
    text setting; method.md D12) for comparison with the evaluation without noise, on which
    checkpoints, and how it is reported. Status: fixed 2026-12-01 (owner).
    - The primary evaluation of the text EBT stays without Langevin noise (σ = 0, method.md D12),
      as in v1.0: it is deterministic and reproducible, and v1.1 stays comparable with v1.0.
    - In addition, a descriptive comparison with the authors' text validation setting, σ = 3
      (method.md section 7 and D12: the authors' text model applies the training σ at
      validation, having no evaluation switch):
      - checkpoints: the EBT's final checkpoints at the largest compute mark, at every
        confirmatory seed of C1;
      - metric: test BPC as in C1, at the evaluated step count of item 10 (4 steps), the noise
        placed as in training (D4: added to the candidate before the energy) at every thinking
        step;
      - one noise draw per seed, its noise seed derived from the run's seed by a declared rule:
        the reported quantity is the per-seed difference BPC(σ = 3) − BPC(σ = 0), whose spread
        across seeds already includes the noise draw;
      - reported: the per-seed differences, their mean and their spread; descriptive, not part of
        C1's verdict or of any Holm family;
      - σ = 1, the noise of the authors' text inference script, is not evaluated: the item
        concerns the authors' validation setting;
      - its evaluation cost is counted with the cost projection (M1b); the stage `t27` is built
        with this rule.
    - Rejected: σ = 3 as the primary evaluation. BPC would become a random quantity with a noise
      source of its own in C1, the autoregressive model would be evaluated deterministically
      against a stochastic EBT, and v1.1 would lose its comparability with v1.0.
    - Reference practice for σ = 0 at evaluation: noise regularizers of training are switched off
      at evaluation, as dropout is [Srivastava] and as PyTorch's `Module.eval` does for its
      modules ([PyTorch
      `Module.eval`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.eval)).
      The analogy is incomplete, since in an energy-based model the Langevin noise is also part
      of the inference procedure; the comparison above exists for that reason.
28. The list-fixing pilot, which replaces the seed-spread measurement on Tiny Shakespeare. Status:
    fixed in part 2026-11-26.
    - Data: text8's training split for training and its validation split for scoring; no model
      output is scored on the test split before the confirmatory runs (Stage 1's M12 read the test
      split's text only, with no model, for item 8's floors: the reference windows of the
      confirmatory stages are drawn from test); in code, every stage that reads it refuses before
      any work unless the pilot's pooled report of the same training code and values is given
      (`text8_common.check_pilot_report`, 2026-12-01). Exploratory and confirmatory work are separated and
      the study is pre-registered with the data available [van Miltenburg]. The seeds of the pilot
      are disjoint from the confirmatory seeds, and no pilot run enters a confirmatory test; this
      pilot design is this project's, after [Kieser-Friede] and [Gould-Shih]. text8 is tuned on its
      validation split as in [Al-Rfou], and the seed spread is measured on validation data as in
      [Melis].
    - Blinding: for each metric the pilot reports one number only, the blinded pooled standard
      deviation of all pilot runs of both families together, ignoring the family labels [Gould-Shih]
      [Kieser-Friede] [ICH E9] [FDA adaptive]. It never reports a per-family mean, a per-family
      standard deviation or a within-family standard deviation: the pooled and the within-family
      variances together would reveal the difference between the families. The raw per-run results
      are written to a sealed file whose SHA-256 is recorded here and which is not opened until the
      confirmatory analysis. The late-curve noise (item 18) is reported the same way, pooled across
      the families.
    - When it runs (decided 27 November 2026): after tuning, on the tuned configuration of each
      family, at the smallest compute mark. The order of the list-fixing work is: the hardware
      and cost measurements; items 2, 5, 6 and 7, with the texts of items 1 and 29 to 31 and the
      parameters of items 8, 11 and 12 that the pilot's metrics need; tuning; the pilot; the
      remaining items; the confirmatory runs. Reason: the pilot estimates the seed variance of
      the confirmatory configuration, which the internal-pilot design of [Kieser-Friede] and
      [Gould-Shih] assumes is run under the main protocol; items 5 to 7 depend on the cost
      measurements, not on the pilot; the texts of the hypotheses and decision rules are fixed
      before tuning, because tuning shows per-family validation scores. The pilot's numbers stay
      blinded, and the minimum effect follows from them mechanically (section 4.5).
    - Fixed before the pilot runs: the texts of the hypotheses and decision rules of item 1 (before
      tuning), the minimum-effect rule and the practical floors (the equivalence bounds) of item 1,
      the sensitivity grid of item 4, the model size of item 2 (from the hardware and cost
      measurements only), items 5, 6 and 7, the tuned configuration of each family, and the
      pilot script itself, recorded here twice: the code fingerprint of `text8_pilot` (every file
      it imports, which detects any change) and the SHA-256 of the file `text8_pilot.py`.
    - What it writes: its runs go into a working directory outside the repository; the pilot
      computes every pooled output itself (per metric the blinded pooled standard deviation, the
      late-curve noise and the pooled quality-entropy curves) and writes them to `pilot.json`;
      each run's log, run record and result record are packed into one deterministic archive,
      whose SHA-256 is recorded with them (method.md section 23.7).
    - Open: the number of pilot seeds (`pilot_seeds`), with the trial budget and the cost
      projection.
    - Also before the pilot, a list-fixing measurement of the representativeness of the C5 prefixes
      (item 15): the Jensen–Shannon divergence between the word-unigram and the hashed character
      3-gram distributions of each prefix and of text8's validation split, against 200 random
      slices of the same size from the training split; each prefix's percentile among the slices
      and its vocabulary coverage are reported, following the hashed n-gram features of [DSIR]; the
      Jensen–Shannon divergence, the character 3-grams and the 200-slice percentile are this
      project's.
    - Decided (owner, 2026-11-28): the pilot's run set is always every family with every pilot
      seed; `--models` and `--seeds` are refused. One invocation may run any part of the set
      within `--max-hours`, the runs accumulating in the same working directory; `pilot.json`
      and the archive are written only when every run of the set is finished. Status lines name
      the pilot's runs by an index, which does not hide the family (the run order and the FLOPs
      per step identify it), so no line names a diverged run; each invocation ends with one line,
      "pilot: k of n runs done" (owner, 2026-11-28), with ", d diverged" only once every run is
      finished, since the family-by-family order would let an earlier count tell which family
      diverges (2026-12-01). The working directory must
      lie outside the repository and the results directory, compared as files (`os.path.samefile`),
      checked when the stage starts; a finish interrupted after the archive was written is rerun
      when packing again gives the same SHA-256. `pilot.json` goes to
      `results/v1.1-stage1/<date>/<tier>/` and records the pilot seeds and the families. Before
      any training, every late-curve window is checked to have a validation at or before its start
      under the validation cadence.
    Open: the pilot script's fingerprint and SHA-256, recorded when the list is fixed, before the
    pilot runs, and the archive's SHA-256, recorded when it exists.
29. The hypotheses and decision rules of W2 to W6 for each v1.1 family, W2 including the EBT paper's
    claim that "During inference, EBTs improve performance with System 2 Thinking (i.e., extra
    computation) by 29% more than the Transformer++ on language tasks" ([EBT] v1, abstract;
    questions.md, The EBT paper's claims). Status: fixed 2026-11-29 (owner). By the rule of item
    1, each family's W2 to W5 its own Holm family;
    one-sample tests against 0, two-sided:
    - W2, the EBT, at the largest evaluated mark of `t25`: (a) the claim above, with Figure 6(a):
      "EBTs are able to improve performance by as much as 29% by increasing the amount of forward
      passes (thinking time), whereas the Transformer++ cannot improve performance at all". Per
      seed the percent perplexity improvement on the out-of-distribution text from 1 to 4
      thinking steps, 1 − 2^(BPC₄ − BPC₁) (perplexity 2^BPC), tested against 0, its mean reported
      against the paper's 29% with the note that the paper's models are token-level, on other
      data. Its floor is the BPC floor carried to perplexity, 1 − 2^(−0.01) ≈ 0.0069 (0.69
      percentage points of perplexity improvement), so that one floor serves every BPC-based
      quantity (owner, 2026-11-29); minimum effect the floor alone. (b) Item 25. m = 2.
      Self-verification is not tested in BPC (C3 and W4 cover it); the scaling and downstream
      claims are listed as not testable at this scale (questions.md).
    - W3, both families: per seed the n-gram divergence at the largest knob minus at knob 1, on
      the same checkpoint, at the largest evaluation mark; floor the divergence floor of section
      4.5; m = 1.
    - W4, both families: the selection fraction against 0 (whether the own score chooses better
      than a random candidate); floor C3's rule, 2 percentage points, never below the effect
      detectable with the evaluated examples (`selection_floor`; owner, 2026-11-29); m = 1.
    - W5, both families: each component against the identity reference, paired by seed, the test
      BPC at W5's mark; Holm over the components; floor 0.01, minimum effect from the pilot's
      validation BPC. Its achieved power is planned at the standard deviation of a difference of
      two runs with no pair correlation, √2 σ, a conservative assumption, stated (owner,
      2026-11-29). Source: [G*Power] Table 3 (matched pairs): the effect size d_z divides by the standard deviation of the difference, σ_{x−y} = √(σx² + σy² − 2ρσxσy); with σx = σy = σ it is σ √(2(1 − ρ)), √2 σ at ρ = 0 and less for ρ > 0. Reason: a component's run and the reference
      run of a seed share their initialization, so ρ ≥ 0 is expected; the pilot measures σ of one
      run, not ρ; √2 σ is therefore the upper bound, and the achieved power is not overstated. It
      affects the stated power only, never a verdict.
    - W6: the EBT's distinctive capability is answered by v1.0's regression task (method.md
      section 16) and is not measured again in v1.1; the autoregressive family's, streaming with a
      key-value cache, is shown descriptively from C6's time to first character.
    - Descriptive, with no test: the warm-up robustness (item 7), whether the sign of the
      difference changes at W / 2 and 2 W; the step sweep (item 10), the BPC and the FLOPs per
      step count.
    What depends on other items stays open with them: W5's components (item 21) and the
    divergence floor's inputs (measured at item 12's size).
30. C2: the summary statistic of the curve of quality against inference FLOPs, and the rule that
    interpolates the curve between measured knob values. Status: fixed 2026-11-29 (owner): per
    seed, the normalized area under the curve of quality against the log of the inference FLOPs
    per character, over the FLOP range common to both families: the integral over that log-FLOP
    range divided by its width, so a mean quality in the metric's units. Linear interpolation in
    log FLOPs between measured knob values, no extrapolation; no common range: undefined, kept in
    m. Computed for the n-gram divergence and for NCD at the largest evaluation mark: m = 2; floor
    the divergence floor of section 4.5; minimum effect from the pilot's divergences at the entropy
    target, an approximation (item 1). Precedent: the area under the learning curve of the
    ChaLearn AutoDL challenge, whose time axis is log-transformed and normalized ([AutoDL] section
    2.3, equations 1 and 2); applying it to inference FLOPs is this project's. The FLOPs are the
    generation FLOPs per character of item 16 (the own score is a cost of C3), and the common
    range is that of every seed's curve of both families, so that every area covers the same
    interval; a seed whose curve has fewer than two defined knob values is excluded: both this
    project's. Open: the divergence floor's inputs (measured at item 12's size).
31. C5: the interaction contrast, the difference between the families of their differences between
    two unique-data points, with its own minimum meaningful effect under the rule of item 1.
    Status: fixed 2026-11-29 (owner): the primary statistic is (EBT − autoregressive at the 1M
    prefix) − (EBT − autoregressive at the 90M split), the test BPC at the largest mark both
    prefixes reach. Revised (owner, 2026-11-29): the 1M and 90M runs of a seed are paired within
    a family, so the contrast is tested exactly: per seed, its difference (BPC at 1M) − (BPC at
    90M), and the per-seed differences of the two families compared by Welch's two-sample test,
    with TOST at ± 0.01. This needs no independence or correlation assumption. A seed missing
    either run is excluded and counted. m = 1; floor 0.01; minimum effect from the pilot's
    validation BPC. The differences at each prefix form a secondary family.
    Reason: the question is whether the ranking changes with the amount of unique data, which is
    the interaction. Power (owner, 2026-12-03): C5's planned and achieved power use the standard
    deviation of a seed's difference at √2 σ (`sd_factor` √2), as W5's (item 29). Source:
    [G*Power] Table 3 (matched pairs): the effect size d_z divides by the standard deviation of the difference, σ_{x−y} = √(σx² + σy² − 2ρσxσy); with σx = σy = σ it is σ √(2(1 − ρ)), √2 σ at ρ = 0 and less for ρ > 0. Reason: the two runs of a C5 seed (1M and 90M) share their
    initialization, so ρ ≥ 0 is expected; the pilot measures σ of one run, not ρ; √2 σ is
    therefore the upper bound, and the achieved power is not overstated. It affects the stated
    power only, never a verdict. Open: the mark, the largest both prefixes reach, with the compute marks
    (item 5).
32. What a "not converged" result means for a decision (section 4.4). Status: fixed 2026-11-26: the
    conclusion at that mark is reported as conditional on the non-convergence.

Fixed for v1.1 outside the list, 2026-11-24, because items of the list depend on them:

- Code version: `__version__` is excluded from the code fingerprint. Until the release of v1.1 the
  code version is the PEP 440 development release 0.2.0.dev0 (decided 27 November 2026), so that
  runs made before the release do not record v1.0's 0.1.0; it becomes 0.2.0 at the release. The v1.0
  tables keep their format at the tag v1.0 and in the Zenodo archive.
- Regression and MNIST stay runnable under the v1.1 code as a check that the v1.1 code reproduces
  v1.0: their fast-tier numbers equal those of v1.0 within 1e-12. Their v1.0 results are not
  rerun or updated.
- The text8 split: the first 90 000 000 characters for training, the next 5 000 000 for validation
  and the last 5 000 000 for test, the 90M/5M/5M consecutive split stated by [BFN] and used by
  [D3PM] (Austin et al.; its appendix prints the validation size as 500000, presumably a typo for
  5000000), [SEDD] and [MD4]; UDLM [2412.10193] trains on the first 90M characters and evaluates on
  the final 5M, which it calls validation.
- The cool-down: shape 1-sqrt; length 20% (or 10%, as the cheaper alternative) of the training FLOPs
  up to the mark, the choice made together with item 5 (compute marks). Every schedule decays in the
  unit of the budget, training FLOPs. Comparisons use only the cooled-down endpoints, never
  intermediate checkpoints. Sources: [Hägele], [MiniCPM], [No Train No Gain].
- Reference numbers: the autoregressive 1.23 bits per character quoted by the diffusion papers is
  the baseline of [D3PM] (about 70M parameters, 12 layers, context 256). It is an orientation, not
  a target at this project's model size. Results at longer context ([Al-Rfou] 1.13 to 1.18,
  [Transformer-XL] 1.08) are not like for like and are not compared directly.

Fixed for v1.1 outside the list, 2026-11-26:

- The replay buffer of the EBT holds three optimizer steps of fresh rows of the effective batch,
  the depth of the authors' buffer of 192 rows under their S2 script, sampled once per optimizer
  step for half the batch, fresh rows only, first in first out (`ReplayConfig.for_batch`;
  method.md D17). The v1.0 experiments keep 192 rows.

v1.2 (MDLM, FLM with FMLM, recurrent depth; C8; the DeepCrossAttention pilot):

1. For each new family: its FLOP rule (for the diffusion families masked-only supervision; for
   FMLM its distillation and teacher passes and how they count against FLM's budget; for recurrent
   depth the iteration counts), its declared trial space, its C6 inference optimizations, its
   method for setting the temperature to the entropy target of C2, its C3 confidence score and how
   better candidates are judged, and its W1 check. Status: open.
2. C9, the DeepCrossAttention pilot: its hypothesis, primary metric, minimum meaningful effect, Holm
   family, seeds and the families it runs on, and its decision rule: how its results are combined
   across families, the threshold for running the full crossed grid, and where the decision is
   recorded. Status: open.
3. The comparison set of v1.2. Status: open.
4. The fill-in-the-middle variant of C8 (item 24 of the v1.1 list): its mode and rate, fixed with
   the other v1.2 training recipes. The reference practice, recorded here and not a decision:
   [FIM] §8.1 recommends a rate of 0.5 to 0.9 and joint training in PSM and SPM modes (its main
   runs split the two evenly, §3.1); a rate of 1.0 degrades the left-to-right test loss (§4.2).
   Status: open.

v1.3 (Duo with DCD, BD3-LM): the list follows the same rule, with the separate C2 comparison of
FMLM against Duo-DCD. Status: open.

v1.4 (larger models, the compute-optimal frontier, TinyStories at the character level): the list
follows the same rule, with the hypothesis and decision rule of C10. Status: open.

## 5. Metrics

| Metric | Definition | Families | Logged | Pitfalls |
|---|---|---|---|---|
| Likelihood | bits per character on held-out text, on the non-overlapping blocks of section 4.8; exact for the autoregressive family; exact for the EBT for the stated inference step count and initial-candidate seed, labelled "exact at 4 steps, seed s" (decided 26 November 2026: at every position it outputs a normalized distribution conditioned only on the preceding characters, so their product is a proper joint distribution and its bits per character an exact code length); an upper bound "≤" for diffusion; for MDLM also the exact left-to-right likelihood | all that define one; FLM reports none (section 2.4) | per-chunk validation losses; test and out-of-distribution values per checkpoint | bounds and exact values are not the same quantity [SEDD] |
| Generation quality | primary metric of C2: a profile at matched entropy (the entropy of held-out text, section 4.9 item 11): character n-gram divergence to held-out text, the Jensen–Shannon divergence in bits (base 2, between 0 and 1) between the n-gram frequencies of the samples and of held-out text, n = 8 (item 8); a compression-based divergence, the normalized compression distance NCD(x, y) = (C(xy) − min(C(x), C(y))) / max(C(x), C(y)) [Cilibrasi-Vitanyi] with a compressor whose window exceeds len(xy) [Cebrian], xz (LZMA2, level 9, dictionary 64 MiB), x the samples and y the held-out windows each joined by "\n" (item 8); MAUVE [MAUVE] exploratory, not reported as a result | all | raw samples with the full sampler settings | quality and entropy trade off, so samples are compared at matched entropy; 32-bit floating-point categorical sampling is inaccurate and distorts masked-diffusion samples [FHS] |
| Self-scoring | C3: the error of the candidate chosen by the family's own score against random and oracle choice among the same candidates, summarized as the selection fraction; how better candidates are judged is fixed per family in the version's list (section 4.9; v1.1: the n-gram model of section 4.6, item 8) | all | every candidate with its score | a score that tracks length or entropy rather than quality |
| Diversity (supplementary) | distinct-n [distinct-n], self-BLEU [Texygen], duplication | all | raw samples | depends on the number and length of samples |
| Compression ratio (diagnostic) | len(bytes) / len(gzip at level 9) of N generated samples of a fixed length L ≤ 32 KB joined by "\n", reported as the ratio to the same measure on N random validation slices of length L, with an xz variant; the gzip compression ratio of [Shaib]; the compression level, the joiner, the normalization by validation slices and the xz variant are this project's; not a decision metric | all | raw samples | unigram entropy does not see repetition, which this ratio does |
| Memorization (supplementary) | share of spans of 20 or more characters copied from the training data, reported against a baseline: the same measure applied to held-out text | all | raw samples; training data index | depends on the amount of unique data (C5); held-out text shares spans with the training data by chance |
| Training FLOPs, inference FLOPs per character | counted per family by the rule of item 4 of the v1.1 list (sections 4.1 and 4.9), fixed: the executed matrix-product FLOPs, counted analytically and equal to the measured count exactly; the per-step formula fixed once per model, the run total summed as drawn | all | cumulative FLOPs and tokens | counts per family must cover every pass, including iterations and candidates |
| Latency | primary metric of C6: time to first character and throughput, by batch size, at knob value 1 and at the smallest knob value at which the family reaches the common quality level, with each family's own declared inference optimizations | all | wall-clock time per call, with the conditions: machine, device, batch size, sequence length, precision, library versions, free memory, no other process running | machine-dependent: measured on the stated machine with the conditions recorded, and in v1.1 every timing on one GPU type, with its device settings, GPU, driver and thermal state recorded (method.md section 26.12), the settings of each size timed in an order drawn from a fixed, recorded seed, both families interleaved, against measurement bias from drift over the hours of a run (owner, 2027-01-01; setup randomization, [Mytkowicz]; method.md section 26.10); the latency of a diffusion model at 1 step and at L steps differs by orders of magnitude, and optimizations change the ranking [2510.18480] |
| Peak memory (supplementary) | peak memory of training and inference | all | peak memory, with the same conditions as latency | machine-dependent; reported with its conditions; no decision on it |
| Test-time scaling curve | quality against inference FLOPs per generated character, with each family's knob mapped onto it (section 3); C2 summarizes it per seed by its normalized area over log FLOPs (section 4.9, item 30) | all | per-step values and their FLOPs | extra iterations may not change the output at all [Huginn] |
| Out-of-distribution ratio | quality on out-of-distribution text relative to in-distribution text | all | values on both splits | the character mapping is fixed before training (section 4.2) |
| Training stability, hyperparameter sensitivity | C7: the loss of the primary metric across the common learning-rate grid (1/4, 1/2, 1, 2 and 4 times the best learning rate, same seeds), summarized per seed by the learning-rate sensitivity of [Wortsman] (section 4.9, item 17), and the fraction of diverged runs | all | per-chunk validation losses of every run | the grid is relative to each family's tuned optimum |
| Calibration (supplementary) | calibration of next-character probabilities: the expected calibration error of the top-1 confidence with 15 equal-width bins, as [Guo] Table 1 ("ECE (%) (with M = 15 bins)"; item 8) | families with next-character probabilities | per-position probabilities | — |
| Infilling quality | quality of a filled missing middle span | families that can infill, from v1.2; the autoregressive family with a fill-in-the-middle variant [FIM]; not the causal EBT | raw infills with settings | — |
| Energy per character (supplementary) | energy used per generated character above idle: the GPU's, from NVML's cumulative energy counter (item 23; method.md section 26.11) | all | GPU energy of each timed window, idle power | no decision on it |

A metric with no question is supplementary: calibration, diversity and memorization. The
compression ratio is a diagnostic, added 26 November 2026: it explains a result and decides
nothing. Peak memory
and energy per character are also supplementary. MAUVE is exploratory, not reported as a result. A
supplementary metric is reported with its conditions and no decision is taken on it. Reason: a
decision needs a question with a hypothesis and a decision rule fixed beforehand (principle 3). The
exact definition of each metric, the minimum meaningful effects, the δ for "not converged" and the
compute marks are fixed in the v1.1 list (section 4.9).

The networks run on one platform per version (section 2): v1.0 on MPS, v1.1 on an NVIDIA GPU
(CUDA, method.md section 26.12). Only the categorical draw runs in float64 on the CPU, because
32-bit floating-point precision makes categorical sampling inaccurate [FHS] and MPS has no
float64.

### 5.1 What must be logged during training

- the configuration and the code fingerprint;
- all seeds;
- parameter counts (total and non-embedding);
- cumulative FLOPs and tokens;
- wall-clock time;
- peak memory;
- per-chunk validation losses;
- checkpoints at the compute marks, before and after the cool-down;
- family internals: EBT energies and steps; diffusion time samples and the terms of the ELBO;
  recurrent iteration counts;
- raw samples with the full sampler settings.

## 6. Versions

| Version | What it answers |
|---|---|
| v1.0 | the autoregressive and EBT families on Tiny Shakespeare at equal parameters and equal steps (G7 at equal parameters and equal steps only; its part at equal cost and its plots are planned for v1.1); the EBT study on three tasks; G5 measured; G6 not run, moved to W5 ([questions.md section C](questions.md#c-the-v10-answers)) |
| v1.1 (in progress; data, FLOP accounting, training engine, sampling and inference knobs, metric suite and statistics implemented, the protocol runners in part; no v1.1 results) | protocol infrastructure: FLOP accounting, logging, the cool-down schedule, text8, the metric suite, categorical draws in float64 on the CPU, the common effective batch size with gradient accumulation to reach it within 16 GB (section 4.7), the n-gram reference. The autoregressive and EBT families under the protocol, C1 to C7, each completing its W1–W6 template; best-of-N for the autoregressive family |
| v1.2 (planned) | MDLM, FLM (with FMLM inside FLM's template) and recurrent depth, each with its full W1–W6; C8, with the fill-in-the-middle variant of the autoregressive family (section 4.9 item 24); the DeepCrossAttention pilot (C9) |
| v1.3 (planned) | Duo and BD3-LM, each with its full W1–W6; the separate C2 comparison of distilled few-step models, FMLM against Duo-DCD |
| v1.4 (planned) | larger models on a Mac with 64 GB or more; the compute-optimal frontier (C10); TinyStories at the character level; on a machine with enough memory, the key v1.1 runs repeated without gradient accumulation (one micro-batch per optimizer step), as a check that accumulation changed no result beyond rounding: by the draw rule of method.md section 23.1 the two are mathematically the same, so a difference beyond a tolerance measured and recorded in numerics.md before the comparison is a defect to report |

Each version has its own pre-registration list (section 4.9).

### 6.1 From v1.0 to v1.1

v1.1 changes the conditions of the answers. The v1.0 answers stay as they are, tied to the v1.0
conditions; the v1.1 answers are added next to them ([questions.md principle
5](questions.md#a-principles)).

| | v1.0 | v1.1 (planned) | Reason |
|---|---|---|---|
| Condition | equal parameters and equal training steps (T = 2 000 on text) | equal parameters and equal training FLOPs at fixed compute marks | a step costs different compute per family (section 4.1) |
| Main data | Tiny Shakespeare, about 8.2 passes over 1 003 854 training characters | text8, with the unique-data points as subsets of it; Tiny Shakespeare for development | v1.0 is in a regime of many passes over a small corpus; text8 has published reference numbers (section 4.2) |
| Checkpoint compared | on text, the best checkpoint by validation BPC within T steps | cooled-down checkpoints at each compute mark; "not converged" reported | the v1.0 text EBT had its best checkpoint at the last step on two of five seeds (questions.md section C); [Hägele], [No Train No Gain] |
| Tuning | per family as in method.md section 18.5 (text: baseline 4 learning rates; EBT 3 step sizes at learning rate 1.2e-3 and 1 configuration at 3e-3, `results/text/lm/full/search.json`) | the same total number of trials, seeds per trial and scoring point for every family, over a trial space each family declares beforehand; the edge rule from a reserve inside the total | equal budget per family (principle 6; section 4.3) |
| Context length | 128 characters on text, evaluated on non-overlapping windows of that length (method.md section 18.2) | 256 characters for all families (section 4.9 item 3), likelihood on the same non-overlapping blocks | section 4.8 |
| Statistics | mean over 5 seeds ± half-width of the 95% t-interval per model | Welch's test between families, seeds from a power rule; a fixed comparison set per version; Holm correction per version and question, with Bonferroni-adjusted Welch intervals; equivalence tests | a seed shares only the batch order between families, so pairing gains little (section 4.5) |
| Sampling | text generation already drew in float64 on the CPU: the logits are moved to the CPU and converted to float64 before the softmax and the draw (method.md section 18.5) | the same draw in float64 on the CPU for every family and for every sample that enters a metric, with the networks on MPS | [FHS] |
| Effective batch size | per task (text: 32 windows of 128 characters) | one common effective batch size for all families, with gradient accumulation | section 4.7 |
| Reference points | none | character n-gram floor; published text8 numbers | section 4.6 |
| Inference compute of the autoregressive family | one pass | best-of-N with selection by its own likelihood, at the common entropy target | every family gets a knob for question C2 |
| Model size | one per task | one size for all families in v1.1 to v1.3, fixed in the v1.1 list (section 4.1); several sizes in v1.4 | section 4.1 |

## References

Dates are those of the first arXiv version unless stated otherwise.

- [2410.18514] S. Nie et al. Scaling up Masked Diffusion Models on Text. arXiv:2410.18514,
  2024-10-24. <https://arxiv.org/abs/2410.18514>
- [2412.10193] Y. Schiff et al. Simple Guidance Mechanisms for Discrete Diffusion Models.
  arXiv:2412.10193, 2024-12-13; ICLR 2025. Table 2 (text8): autoregressive 1.23 (quoted from
  earlier work), MDLM retrained ≤ 1.38 bits per character. <https://arxiv.org/abs/2412.10193>
- [2510.18480] Peng et al. How Efficient Are Diffusion Language Models? A Critical Examination of
  Efficiency Evaluation Practices. arXiv:2510.18480, 2025-10-22.
  <https://arxiv.org/abs/2510.18480>
- [2601.15593] Zhong et al. Parallelism and Generation Order in Masked Diffusion Language Models:
  Limits Today, Potential Tomorrow. arXiv:2601.15593, 2026-01-22.
  <https://arxiv.org/abs/2601.15593>
- [2603.22075] Vicentino. Autoregressive vs. Masked Diffusion Language Models: A Controlled
  Comparison. arXiv:2603.22075, 2026-03-23. <https://arxiv.org/abs/2603.22075>
- [2604.21106] Schwethelm et al. How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for
  Looped Language Models. arXiv:2604.21106, April 2026. <https://arxiv.org/abs/2604.21106>
- [Adaptive Span] S. Sukhbaatar, E. Grave, P. Bojanowski, A. Joulin. Adaptive Attention Span in
  Transformers. arXiv:1905.07799, 2019-05-19; accepted to ACL 2019. <https://arxiv.org/abs/1905.07799>
- [Abramowitz-Stegun] M. Abramowitz, I. A. Stegun (eds.). Handbook of Mathematical Functions.
  National Bureau of Standards, Applied Mathematics Series 55; formula 26.5.27 on page 945.
  <https://personal.math.ubc.ca/~cbm/aands/page_945.htm>
- [Al-Rfou] R. Al-Rfou et al. Character-Level Language Modeling with Deeper Self-Attention.
  arXiv:1808.04444, 2018-08-09. <https://arxiv.org/abs/1808.04444>
- [Apple I/O registry] Apple Developer Technical Support, Apple Developer Forums, thread
  725464: keys of the I/O registry prefixed by Apple are implementation details, not API.
  <https://developer.apple.com/forums/thread/725464>
- [ARC HRM] ARC Prize Team. The Hidden Drivers of HRM's Performance on ARC-AGI. 2025-08-15.
  <https://arcprize.org/blog/hrm-analysis>
- [AutoDL] Z. Liu, A. Pavao, Z. Xu et al. Winning solutions and post-challenge analyses of the
  ChaLearn AutoDL challenge 2019. arXiv:2201.03801v1, 2022-01-11. Section 2.3, equations 1 and 2:
  the Area under the Learning Curve (ALC) over the transformed time t̃(t) = log(1 + t/t0) /
  log(1 + T/t0). <https://arxiv.org/abs/2201.03801>
- [Barrett] E. Barrett, C. F. Bolz-Tereick, R. Killick, S. Mount, L. Tratt. Virtual Machine
  Warmup Blows Hot and Cold. arXiv:1602.00602, February 2016; OOPSLA 2017. A steady state is to be
  checked, not assumed, and reported when it is not reached. <https://arxiv.org/abs/1602.00602>
- [Bazel thermal] The Bazel build system: `src/main/native/darwin/system_thermal_monitor_jni.cc`
  reads the thermal pressure level as the state of the notify(3) key
  `com.apple.system.thermalpressurelevel` (`notify_register_check`, `notify_get_state`).
  <https://github.com/bazelbuild/bazel/blob/master/src/main/native/darwin/system_thermal_monitor_jni.cc>
- [BD3-LM] M. Arriola et al. Block Diffusion: Interpolating Between Autoregressive and Diffusion
  Language Models. arXiv:2503.09573, 2025-03-12; ICLR 2025. <https://arxiv.org/abs/2503.09573>
- [Benton-Krishnamoorthy] D. Benton, K. Krishnamoorthy. Computing discrete mixtures of continuous
  distributions: noncentral chisquare, noncentral t and the distribution of the square of the
  sample multiple correlation coefficient. Computational Statistics & Data Analysis 43(2),
  249–267, 2003. DOI 10.1016/S0167-9473(02)00283-9. Section 1 (Method 2: start at the mode of
  the weights, recur forward and backward), Section 3 (the noncentral t) and Table 2.
- [BFN] A. Graves et al. Bayesian Flow Networks. arXiv:2308.07037, 2023-08-14. Table 4: text8,
  1.41 bits per character, an upper bound. <https://arxiv.org/abs/2308.07037>
- [Bishop] C. M. Bishop. Mixture Density Networks. Neural Computing Research Group report
  NCRG/94/004, Aston University, 1994. Model (a2) of G2 (method.md section 16.8).
- [Bouthillier] X. Bouthillier et al. Accounting for Variance in Machine Learning Benchmarks.
  Proceedings of Machine Learning and Systems 3, 747–769, 2021; arXiv:2103.03098.
  <https://arxiv.org/abs/2103.03098>
- [Card] D. Card, P. Henderson, U. Khandelwal, R. Jia, K. Mahowald, D. Jurafsky. With Little Power
  Comes Great Responsibility. Proceedings of EMNLP 2020, 9263–9274. DOI
  10.18653/v1/2020.emnlp-main.745. <https://aclanthology.org/2020.emnlp-main.745/>
- [CDCD] S. Dieleman et al. Continuous diffusion for categorical data. arXiv:2211.15089,
  2022-11-28. <https://arxiv.org/abs/2211.15089>
- [Cebrian] M. Cebrián, M. Alfonseca, A. Ortega. Common Pitfalls Using the Normalized Compression
  Distance: What to Watch Out for in a Compressor. Communications in Information and Systems 5(4),
  367–384, 2005. DOI 10.4310/CIS.2005.v5.n4.a1.
- [Chen-Goodman] S. F. Chen, J. Goodman. An empirical study of smoothing techniques for language
  modeling. Computer Speech and Language 13(4), 359–394, 1999. DOI 10.1006/csla.1999.0128.
- [Cilibrasi-Vitanyi] R. Cilibrasi, P. M. B. Vitányi. Clustering by compression. IEEE
  Transactions on Information Theory 51(4), 1523–1545, 2005. DOI 10.1109/TIT.2005.844059;
  arXiv:cs/0312044. <https://arxiv.org/abs/cs/0312044>
- [Coconut] S. Hao et al. Training Large Language Models to Reason in a Continuous Latent Space.
  arXiv:2412.06769, 2024-12-09; ICLR 2025 Workshop on Reasoning and Planning for LLMs. Section 3:
  "We leverage language CoT data to supervise continuous thought".
  <https://arxiv.org/abs/2412.06769>
- [Code Llama] B. Rozière et al. Code Llama: Open Foundation Models for Code. arXiv:2308.12950,
  2023-08-24. Section 3.2 and Table 5: infilling training costs 0.6 percentage points on average
  across HumanEval and MBPP pass@1, pass@10 and pass@100 at 7B and 1.1 at 13B, with no cost on
  the autoregressive test loss. <https://arxiv.org/abs/2308.12950>
- [Codex] M. Chen et al. Evaluating Large Language Models Trained on Code. arXiv:2107.03374,
  2021-07-07. Section 3.3: "choosing the sample with the highest mean token log probability
  outperforms evaluating a random sample, while choosing the sample based on sum log probability
  can perform slightly worse than picking randomly". <https://arxiv.org/abs/2107.03374>
- [Colas] C. Colas, O. Sigaud, P.-Y. Oudeyer. A Hitchhiker's Guide to Statistical Comparisons of
  Reinforcement Learning Algorithms. arXiv:1904.06979, 2019-04-15. <https://arxiv.org/abs/1904.06979>
- [Compressive] J. W. Rae, A. Potapenko, S. M. Jayakumar, C. Hillier, T. P. Lillicrap. Compressive
  Transformers for Long-Range Sequence Modelling. ICLR 2020; arXiv:1911.05507, 2019-11-13.
  <https://openreview.net/forum?id=SylKikSYDH>
- [cuBLAS reproducibility] NVIDIA. cuBLAS documentation for CUDA Toolkit 13.2 Update 2, the
  toolkit of the pinned PyTorch wheel, section 2.1.4, "Results Reproducibility" (read on
  2026-12-03): "By design, all cuBLAS API routines from a given toolkit version, generate the same
  bit-wise results at every run when executed on GPUs with the same architecture and the same
  number of SMs. However, bit-wise reproducibility is not guaranteed across toolkit versions";
  "set a debug environment variable CUBLAS_WORKSPACE_CONFIG to :16:8 (may limit overall
  performance) or :4096:8 (will increase library footprint in GPU memory by approximately
  24MiB)"; "Any of those settings will allow for deterministic behavior even with multiple
  concurrent streams sharing a single cuBLAS handle." Section 2.2.11's note: "Setting the
  environment variable NVIDIA_TF32_OVERRIDE = 0 will override any defaults or programmatic
  configuration of NVIDIA libraries". <https://docs.nvidia.com/cuda/archive/13.2.2/cublas/index.html>
- [D3PM] J. Austin et al. Structured Denoising Diffusion Models in Discrete State-Spaces.
  arXiv:2107.03006, 2021-07-07. <https://arxiv.org/abs/2107.03006>
- [Dagréou] M. Dagréou, P. Ablin, S. Vaiter, T. Moreau. How to compute Hessian-vector products?
  ICLR Blogposts 2024; authors in the order of the ICLR 2024 listing
  (<https://iclr.cc/virtual/2024/20692>). Cited by [EBT] Appendix D.5 for the cost of a
  second-order step (method.md section 6.3). <https://iclr-blogposts.github.io/2024/blog/bench-hvp/>
- [Dauner] M. Dauner, M. Steinberg, A. Brunnert, B. Schicker, B. Zönnchen. Evaluating the
  Influence of Measurement Frequency on Energy Readings Using Intel RAPL and NVIDIA NVML.
  HotCarbon 2026; ACM SIGENERGY Energy Informatics Review 6(2), July 2026. Cited here as [Energy
  meters] reports it.
- [DCA] M. Heddes et al. DeepCrossAttention: Supercharging Transformer Residual Connections.
  arXiv:2502.06785, 2025-02-10; cited in its current version, v2, ICML 2025, PMLR volume 267.
  Table 5 (6-layer model on LM1B, comparison with related work): perplexity 18.98 ± 0.01 for the
  Transformer and 18.06 ± 0.01 for DCA. arXiv v1 printed 18.961 and 17.998 in the same table.
  Section 5: 500k steps, 131B tokens. <https://proceedings.mlr.press/v267/heddes25a.html>,
  <https://arxiv.org/abs/2502.06785>
- [DCA blog] K. Axiotis, T. Fu. Supercharging transformer residual connections. Google Research
  blog; states that the paper appeared at ICML 2025. Accessed 2026-11-23.
  <https://research.google/blog/supercharging-transformer-residual-connections/>
- [DeepSeek-Coder] D. Guo et al. DeepSeek-Coder: When the Large Language Model Meets Programming
  -- The Rise of Code Intelligence. arXiv:2401.14196, 2024-01-25. Section 3.1.2: a 100%
  fill-in-the-middle rate gives the best HumanEval-FIM score and the weakest code completion; the
  models use a rate of 0.5 in PSM mode. <https://arxiv.org/abs/2401.14196>
- [Diffusion-LM] X. L. Li et al. Diffusion-LM Improves Controllable Text Generation.
  arXiv:2205.14217, 2022-05-27. <https://arxiv.org/abs/2205.14217>
- [distinct-n] J. Li et al. A Diversity-Promoting Objective Function for Neural Conversation
  Models. arXiv:1510.03055, 2015-10-11; NAACL 2016. <https://arxiv.org/abs/1510.03055>
- [DLMF] NIST Digital Library of Mathematical Functions, section 8.17 (the incomplete beta
  function), read on 26 November 2026. <https://dlmf.nist.gov/8.17>
- [DSIR] S. M. Xie et al. Data Selection for Language Models via Importance Resampling.
  arXiv:2302.03169, 2023-02-06; NeurIPS 2023. <https://arxiv.org/abs/2302.03169>
- [Du-Mordatch] Y. Du, I. Mordatch. Implicit Generation and Generalization in Energy-Based Models.
  arXiv:1903.08689, 2019-03-20 (<https://arxiv.org/abs/1903.08689>). Published at NeurIPS 2019 as
  "Implicit Generation and Modeling with Energy Based Models"
  (<https://proceedings.neurips.cc/paper_files/paper/2019/hash/378a063b8fdb1db941e34f4bde584c7d-Abstract.html>).
  Section 3.3 and Algorithm 1: the energy-magnitude penalty of model (c3) of G2 (method.md section
  16.4).
- [Duo] S. S. Sahoo et al. The Diffusion Duality. arXiv:2506.10892, 2025-06-12; ICML 2025.
  Introduces Discrete Consistency Distillation (DCD). <https://arxiv.org/abs/2506.10892> Code:
  <https://github.com/s-sahoo/duo> (Apache-2.0).
- [Duo-2] J. Deschenaux et al. The Diffusion Duality, Chapter II: Ψ-Samplers. arXiv:2602.21185,
  2026-02-24. <https://arxiv.org/abs/2602.21185>
- [EBT] A. Gladstone et al. Energy-Based Transformers are Scalable Learners and Thinkers.
  arXiv:2507.02092, 2025-07-02. Section 4.1: the baseline is "the standard Transformer++ recipe",
  citing [Mamba], [Llama 2] and [TTT]; Appendix D: "the Llama 2 transformer implementation" for
  it, with its settings in Table D.2. Appendix D.5, for S1 pretraining with two optimization steps:
  "EBTs used 6.66× the FLOPs of a comparable Transformer++ during training". Appendix D.5 also
  states F + B + B = 10N per token of the doubled sequence, 20N per observed token, against 6N
  for a Transformer++ step, about 3.33 times per second-order step. Correction (26 November 2026):
  v1.0 called the 3.33 times a derivation of this project; Appendix D.5 states it. ICLR 2026 oral:
  <https://iclr.cc/virtual/2026/oral/10008833>. <https://arxiv.org/abs/2507.02092>. Code:
  <https://github.com/alexiglad/EBT> (Apache-2.0).
- [EMA switching] European Agency for the Evaluation of Medicinal Products, Committee for
  Proprietary Medicinal Products. Points to Consider on Switching between Superiority and
  Non-inferiority. CPMP/EWP/482/99, London, 27 July 2000. Sections IV (Switching the objective
  of the comparison) and VII (Overall conclusions).
  <https://www.ema.europa.eu/en/documents/scientific-guideline/points-consider-switching-between-superiority-and-non-inferiority_en.pdf>
- [Energy meters] G. Kliukovkin. One Run, Several Meters: How LLM-Inference Energy Is Measured and
  What That Does to Joules per Token. arXiv:2612.41490, 2026-12-24: NVML's energy counter loses
  energy when it is read often on consumer GPUs, also when another process reads it; "With no
  other reader, the increment of the NVML energy counter and the integral of GetPowerUsage agree
  within 0.1% over 60 s windows". <https://arxiv.org/abs/2612.41490>
- [FDA adaptive] U.S. Food and Drug Administration. Adaptive Designs for Clinical Trials of Drugs
  and Biologics: Guidance for Industry. November 2019; docket FDA-2018-D-3124.
  <https://www.fda.gov/regulatory-information/search-fda-guidance-documents/adaptive-design-clinical-trials-drugs-and-biologics-guidance-industry>
- [Feedback Transformer] A. Fan, T. Lavril, E. Grave, A. Joulin, S. Sukhbaatar. Addressing Some
  Limitations of Transformers with Feedback Memory. arXiv:2002.09402, 2020-02-21.
  <https://arxiv.org/abs/2002.09402>
- [FHS] K. Zheng et al. Masked Diffusion Models are Secretly Time-Agnostic Masked Models and
  Exploit Inaccurate Categorical Sampling. arXiv:2409.02908, 2024-09-04; ICLR 2025. Introduces the
  first-hitting sampler and shows that 32-bit floating-point precision makes categorical sampling
  inaccurate. <https://arxiv.org/abs/2409.02908>
- [FIM] M. Bavarian et al. Efficient Training of Language Models to Fill in the Middle.
  arXiv:2207.14255, 2022-07-28. <https://arxiv.org/abs/2207.14255>
- [FLM] Lee et al. Flow Map Language Models: One-step Language Modeling via Continuous Denoising.
  arXiv:2602.16813, 2026-02-18. FMLM at 1, 2 and 4 steps (Table 13); validation perplexity not
  reported because measuring it "requires auxiliary training" (footnote 1).
  <https://arxiv.org/abs/2602.16813>. Code: <https://github.com/david3684/flm> (Apache-2.0).
- [FS-DFM] Karimi Monsefi et al. FS-DFM: Fast and Accurate Long Text Generation with Few-Step
  Diffusion Language Models. arXiv:2509.20624, 2025-09-24; ICLR 2026.
  <https://arxiv.org/abs/2509.20624>
- [G*Power] F. Faul, E. Erdfelder, A.-G. Lang, A. Buchner. G*Power 3: A flexible statistical
  power analysis program for the social, behavioral, and biomedical sciences. Behavior Research
  Methods 39(2), 175–191, 2007. DOI 10.3758/BF03193146. Table 3, "Tests for Means (Univariate
  Case)", row "Inequality of two dependent means (matched pairs)" (p. 182): d_z = |μ_{x−y}| /
  σ_{x−y}, σ_{x−y} = √(σx² + σy² − 2ρσxσy). <https://doi.org/10.3758/BF03193146>
- [Gemini Diffusion] Google DeepMind. Gemini Diffusion. Product page; benchmark scores and speed
  (1479 tokens per second) are vendor claims. Accessed 2026-11-23.
  <https://deepmind.google/models/gemini-diffusion/>
- [Georges] A. Georges, D. Buytaert, L. Eeckhout. Statistically Rigorous Java Performance
  Evaluation. OOPSLA 2007. Section 4.2: steady-state performance is measured once the coefficient
  of variation of the last k iterations falls below a threshold ("say 0.01 or 0.02"), each VM
  invocation "running at most q benchmark iterations", q given no value. Section 6.2.2: "following
  Section 4.2, we retain k = 10 iterations per VM invocation for which the CoV is smaller than
  0.02". Section 6.1 runs "10 VM invocations and 30 benchmark iterations per VM invocation" for
  steady-state performance; this project's cap of 30 iterations is its own choice after it.
  <https://doi.org/10.1145/1297027.1297033>
- [Gould-Shih] A. L. Gould, W. J. Shih. Sample size re-estimation without unblinding for normally
  distributed outcomes with unknown variance. Communications in Statistics – Theory and Methods
  21(10), 2833–2853, 1992. DOI 10.1080/03610929208830947.
- [GPU Boost] NVIDIA. "NVIDIA Technologies and GPU Architectures", GPU Boost (read on 2027-01-01):
  "A feature available on NVIDIA® GeForce® and Tesla® GPUs that boosts application performance by
  increasing GPU core and memory clock rates when sufficient power and thermal headroom are
  available." <https://www.nvidia.com/en-us/geforce/technologies/gpu-boost/>; and J. Kraus,
  "Increase Performance with GPU Boost and K80 Autoboost", NVIDIA Developer Blog, 2014-11-17: "If
  the GPU cannot safely run at the selected clocks, for example due to thermal or power reasons,
  it will dynamically lower the clocks."
  <https://developer.nvidia.com/blog/increase-performance-gpu-boost-k80-autoboost>
- [Guo] C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. On Calibration of Modern Neural Networks.
  Proceedings of ICML 2017, PMLR 70, 1321–1330; arXiv:1706.04599.
  <https://proceedings.mlr.press/v70/guo17a.html>
- [Hägele] A. Hägele et al. Scaling Laws and Compute-Optimal Training Beyond Fixed Training
  Durations. arXiv:2405.18392, 2024-05-28; NeurIPS 2024. <https://arxiv.org/abs/2405.18392>
- [Holm] S. Holm. A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of
  Statistics 6(2), 65–70, 1979. DOI 10.2307/4615733.
- [HRM] G. Wang et al. Hierarchical Reasoning Model. arXiv:2506.21734, 2025-06-26.
  <https://arxiv.org/abs/2506.21734>
- [Huginn] J. Geiping et al. Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth
  Approach. arXiv:2502.05171, 2025-02-07; NeurIPS 2025. "Bad Run 2": validation perplexity "is the
  same whether 1 or 32 recurrences are used"; the model "has learned early to ignore the incoming
  state". <https://arxiv.org/abs/2502.05171>. Code:
  <https://github.com/seal-rg/recurrent-pretraining> (Apache-2.0).
- [IBC] P. Florence et al. Implicit Behavioral Cloning. arXiv:2109.00137, 2021-09-01; CoRL 2021.
  Model (c4) of G2 (method.md section 16.8). <https://arxiv.org/abs/2109.00137>. Code:
  <https://github.com/google-research/ibc> (Apache-2.0).
- [Hutter Prize rules] M. Hutter. Human Knowledge Compression Contest: Detailed Rules for
  Participation. Read on 26 November 2026; the award is Z × (L − S) / L with a minimum award of 1%
  of Z, a minimum improvement of about 1 MB on the current record of about 116 MB.
  <http://prize.hutter1.net/hrules.htm>
- [ICH E9] International Conference on Harmonisation. E9: Statistical Principles for Clinical
  Trials, Step 4 version of 5 February 1998; sections 3.5 and 4.4. <https://database.ich.org/sites/default/files/E9_Guideline.pdf>
- [ICH E9(R1)] International Council for Harmonisation. E9(R1): Addendum on Estimands and
  Sensitivity Analysis in Clinical Trials to the Guideline on Statistical Principles for Clinical
  Trials. Adopted 20 November 2019.
  <https://database.ich.org/sites/default/files/E9-R1_Step4_Guideline_2019_1203.pdf>
- [IRED] Y. Du, J. Mao, J. B. Tenenbaum. Learning Iterative Reasoning through Energy Diffusion.
  arXiv:2406.11179, 2024-06-17; ICML 2024. Model (c5) of G2 (method.md section 16.8).
  <https://arxiv.org/abs/2406.11179>. Code: <https://github.com/yilundu/ired_code_release>; its
  LICENSE file is the MIT License, copyright 2020 Phil Wang (read 2026-11-24).
- [Kalra-Barkeshli] D. S. Kalra, M. Barkeshli. Why Warmup the Learning Rate? Underlying
  Mechanisms and Improvements. arXiv:2406.09405, 2024-06-13; NeurIPS 2024.
  <https://arxiv.org/abs/2406.09405>
- [Kang] Z. Kang, X. Zhao, D. Song. Scalable Best-of-N Selection for Large Language Models via
  Self-Certainty. arXiv:2502.18581, 2025-02-25. Section 3.2: the average log-probability of the
  sampled tokens as a confidence measure, and of it and perplexity, in v1: "both measures are
  equivalent when selecting the most certain response" (v3 of 2025-12-12 reads "when selecting
  responses"). <https://arxiv.org/abs/2502.18581v1>
- [Kaplan] J. Kaplan, S. McCandlish, T. Henighan et al. Scaling Laws for Neural Language Models.
  arXiv:2001.08361, 2020-01-23. Section 1.3: "N – the number of model parameters, excluding all
  vocabulary and positional embeddings"; section 2.1 and Table 1: N, the non-embedding
  parameters. <https://arxiv.org/abs/2001.08361>
- [Kieser-Friede] M. Kieser, T. Friede. Simple procedures for blinded sample size adjustment that
  do not affect the type I error rate. Statistics in Medicine 22(23), 3571–3581, 2003.
  DOI 10.1002/sim.1585.
- [Kosson] A. Kosson, B. Messmer, M. Jaggi. Analyzing & Reducing the Need for Learning Rate Warmup
  in GPT Training. arXiv:2410.23922, 2024-10-31; NeurIPS 2024. <https://arxiv.org/abs/2410.23922>
- [Lakens] D. Lakens, A. M. Scheel, P. M. Isager. Equivalence Testing for Psychological Research:
  A Tutorial. Advances in Methods and Practices in Psychological Science 1(2), 259–269, 2018.
  DOI 10.1177/2515245918770963.
- [Lakens 2017] D. Lakens. Equivalence Tests: A Practical Primer for t Tests, Correlations, and
  Meta-Analyses. Social Psychological and Personality Science 8(4), 355–362, 2017.
  DOI 10.1177/1948550617697177.
- [Lenth] R. V. Lenth. Algorithm AS 243: Cumulative distribution function of the non-central t
  distribution. Journal of the Royal Statistical Society, Series C (Applied Statistics) 38(1),
  185–189, 1989. DOI 10.2307/2347693. <https://lib.stat.cmu.edu/apstat/243>
- [LLaDA] S. Nie et al. Large Language Diffusion Models. arXiv:2502.09992, 2025-02-14.
  <https://arxiv.org/abs/2502.09992>
- [Llama 2] H. Touvron et al. Llama 2: Open Foundation and Fine-Tuned Chat Models.
  arXiv:2307.09288, 2023-07-18. Section 2.2: the standard Transformer with pre-normalization using
  RMSNorm, the SwiGLU activation and rotary positional embeddings.
  <https://arxiv.org/abs/2307.09288>
- [Looped] N. Saunshi et al. Reasoning with Latent Thoughts: On the Power of Looped Transformers.
  arXiv:2502.17416, 2025-02-24; ICLR 2025. <https://arxiv.org/abs/2502.17416>
- [Ma-Yarats] J. Ma, D. Yarats. On the adequacy of untuned warmup for adaptive optimization.
  arXiv:1910.04209, 2019-10-09; AAAI 2021. <https://arxiv.org/abs/1910.04209>
- [Malloy] T. Malloy, P. K. Rajput, S. L. Nikiema, C. Gonzalez, T. F. Bissyandé. Metacognitive
  Reasoning in Energy Based Models using Instance Based Learning Theory. arXiv:2610.00399,
  2026-09-30. <https://arxiv.org/abs/2610.00399>
- [Mamba] A. Gu, T. Dao. Mamba: Linear-Time Sequence Modeling with Selective State Spaces.
  arXiv:2312.00752, 2023-12-01. <https://arxiv.org/abs/2312.00752>
- [MAUVE] K. Pillutla et al. MAUVE: Measuring the Gap Between Neural Text and Human Text using
  Divergence Frontiers. arXiv:2102.01454, 2021-02-02; NeurIPS 2021.
  <https://arxiv.org/abs/2102.01454>
- [MAUVE README] K. Pillutla et al. mauve, the reference implementation of [MAUVE]: README,
  sections "Quick Start" and "Best Practices for MAUVE". <https://github.com/krishnap25/mauve>
- [MD4] J. Shi et al. Simplified and Generalized Masked Diffusion for Discrete Data.
  arXiv:2406.04329, 2024-06-06; NeurIPS 2024. <https://arxiv.org/abs/2406.04329>
- [MDLM] S. S. Sahoo et al. Simple and Effective Masked Diffusion Language Models.
  arXiv:2406.07524, 2024-06-11; NeurIPS 2024. <https://arxiv.org/abs/2406.07524>. Code:
  <https://github.com/kuleshov-group/mdlm> (Apache-2.0).
- [Melis] G. Melis, C. Dyer, P. Blunsom. On the State of the Art of Evaluation in Neural Language
  Models. arXiv:1707.05589, 2017-07-18; ICLR 2018. <https://arxiv.org/abs/1707.05589>
- [Mercury] Inception Labs et al. Mercury: Ultra-Fast Language Models Based on Diffusion.
  arXiv:2506.17298, 2025-06-17. A vendor report; its quality and speed figures are vendor claims,
  some citing third-party evaluations (Artificial Analysis for speed, Copilot Arena for quality).
  <https://arxiv.org/abs/2506.17298>
- [MiniCPM] S. Hu et al. MiniCPM: Unveiling the Potential of Small Language Models with Scalable
  Training Strategies. arXiv:2404.06395, 2024-04-09. <https://arxiv.org/abs/2404.06395>
- [MLPerf inference rules] MLCommons. MLPerf Inference Rules (`inference_rules.adoc`, repository
  mlcommons/inference_policies, branch master), read on 26 November 2026; section 2.8 (the 10%
  audit tolerance) and section 3 (minimum query counts for latency percentiles).
  <https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc>
- [MLPerf Power] A. Tschand et al. MLPerf Power: Benchmarking the Energy Efficiency of Machine
  Learning Systems from μWatts to MWatts for Sustainable AI. arXiv:2410.12032, October 2024.
  Sections III-C and IV-A: the full system is measured, since isolating components misses their
  interplay. <https://arxiv.org/abs/2410.12032>
- [Mytkowicz] T. Mytkowicz, A. Diwan, M. Hauswirth, P. F. Sweeney. Producing Wrong Data Without
  Doing Anything Obviously Wrong! ASPLOS XIV, 265–276, 2009. DOI 10.1145/1508244.1508275. Section
  1: experimental setup randomization "runs each experiment in many different experimental setups;
  these experiments result in a distribution of observations which we summarize using statistical
  methods to eliminate or reduce measurement bias"; section 7.1.2 varies the link order and the
  UNIX environment's size. <https://dl.acm.org/doi/10.1145/1508244.1508275>
- [Muennighoff] N. Muennighoff et al. Scaling Data-Constrained Language Models. arXiv:2305.16264,
  2023-05-25. <https://arxiv.org/abs/2305.16264>
- [Murray-Chiang] K. Murray, D. Chiang. Correcting Length Bias in Neural Machine Translation.
  arXiv:1808.10006, 2018-08-29; WMT 2018. Section 1: translation scores are divided by their
  length to correct translations that are too short; section 2.2, "Length bias in NMT", traces
  the bias to the model's overestimate of the end-of-sentence probability.
  <https://arxiv.org/abs/1808.10006>
- [Ni] Ni et al. Diffusion Language Models are Super Data Learners. arXiv:2511.03276, 2025-11-05.
  <https://arxiv.org/abs/2511.03276>
- [NLTK] The NLTK Project. `nltk/translate/bleu_score.py` (`sentence_bleu`,
  `SmoothingFunction.method1`), branch develop, read on 26 November 2026.
  <https://github.com/nltk/nltk/blob/develop/nltk/translate/bleu_score.py>
- [No Train No Gain] J. Kaddour et al. No Train No Gain: Revisiting Efficient Training Algorithms
  For Transformer-based Language Models. arXiv:2307.06440, 2023-07-12; NeurIPS 2023.
  <https://arxiv.org/abs/2307.06440>
- [NVML API] NVIDIA. NVML API Reference Guide, "Device Queries" (read on 2026-12-03):
  `nvmlDeviceGetPowerUsage`: "On Fermi and Kepler GPUs the reading is accurate to within +/- 5%
  of current power draw. On Ampere (except GA100) or newer GPUs, the API returns power averaged
  over 1 sec interval. On GA100 and older architectures, instantaneous power is returned.";
  `nvmlDeviceGetTemperature`: "Deprecated: Use nvmlDeviceGetTemperatureV instead";
  `nvmlDeviceGetTotalEnergyConsumption`: "Retrieves total energy consumption for this GPU in
  millijoules (mJ) since the driver was last reloaded. For Volta or newer fully supported
  devices."; "Clocks event reasons": `nvmlClocksEventReasonGpuIdle`, "Nothing is running on the
  GPU and the clocks are dropping to Idle state."
  <https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html>
- [Plaid] I. Gulrajani, T. Hashimoto. Likelihood-Based Diffusion Language Models.
  arXiv:2305.18619, 2023-05-30. <https://arxiv.org/abs/2305.18619>
- [Porian] T. Porian et al. Resolving Discrepancies in Compute-Optimal Scaling of Language Models.
  arXiv:2406.19146, 2024-06-27; NeurIPS 2024. <https://arxiv.org/abs/2406.19146>
- [powermetrics] Apple. powermetrics(1), the macOS manual page: it must be run as the superuser,
  and its power figures are "estimated and may be inaccurate".
- [Prabhudesai] M. Prabhudesai et al. Diffusion Beats Autoregressive in Data-Constrained Settings.
  arXiv:2507.15857, 2025-07-21. <https://arxiv.org/abs/2507.15857>
- [PyTorch reproducibility] PyTorch 2.15 documentation, "Reproducibility" notes (read on
  2026-12-03): "Completely reproducible results are not guaranteed across PyTorch releases,
  individual commits, or different platforms"; "Disabling the benchmarking feature with
  torch.backends.cudnn.benchmark = False causes cuDNN to deterministically select an algorithm,
  possibly at the cost of reduced performance"; `torch.use_deterministic_algorithms()` makes
  PyTorch use deterministic algorithms "instead of nondeterministic ones where available" and
  "throw an error if an operation is known to be nondeterministic (and without a deterministic
  alternative)". The notes do not name CUBLAS_WORKSPACE_CONFIG ([cuBLAS reproducibility]).
  <https://docs.pytorch.org/docs/2.15/notes/randomness.html>
- [PyTorch CUDA semantics] PyTorch 2.15 documentation, "CUDA semantics", "TensorFloat-32 (TF32)
  on Ampere (and later) devices" (read on 2026-12-03): the `fp32_precision` settings
  (`torch.backends.fp32_precision`, `torch.backends.cuda.matmul.fp32_precision`,
  `torch.backends.cudnn.fp32_precision`, `torch.backends.cudnn.conv.fp32_precision`,
  `torch.backends.cudnn.rnn.fp32_precision`); "`ieee` uses FP32 for internal computation, while
  `tf32` allows TF32 for internal computation"; "We suggest to use the new settings for better
  control. And we do not support to use mix of old and new settings." Its page "CUDA Environment
  Variables": TORCH_ALLOW_TF32_CUBLAS_OVERRIDE "If set to `1`, forces TF32 enablement, overrides
  `set_float32_matmul_precision` setting."; NVIDIA_TF32_OVERRIDE "If set to `0`, disables TF32
  globally across all kernels, overriding all PyTorch settings."; PYTORCH_ALLOC_CONF, of which
  "`PYTORCH_CUDA_ALLOC_CONF` is its alias". <https://docs.pytorch.org/docs/2.15/notes/cuda.html>,
  <https://docs.pytorch.org/docs/2.15/cuda_environment_variables.html>
- [RAdam] L. Liu et al. On the Variance of the Adaptive Learning Rate and Beyond. arXiv:1908.03265,
  2019-08-08; ICLR 2020. <https://arxiv.org/abs/1908.03265>
- [RADD] J. Ou et al. Your Absorbing Discrete Diffusion Secretly Models the Conditional
  Distributions of Clean Data. arXiv:2406.03736, 2024-06-06. <https://arxiv.org/abs/2406.03736>
- [RWKV-7] B. Peng et al. RWKV-7 "Goose" with Expressive Dynamic State Evolution.
  arXiv:2503.14456, 2025-03-18. <https://arxiv.org/abs/2503.14456>
- [SDTT] J. Deschenaux, C. Gulcehre. Beyond Autoregression: Fast LLMs via Self-Distillation
  Through Time. arXiv:2410.21035, 2024-10-28. <https://arxiv.org/abs/2410.21035>
- [SEDD] A. Lou et al. Discrete Diffusion Modeling by Estimating the Ratios of the Data
  Distribution. arXiv:2310.16834, 2023-10-25; ICML 2024. Its diffusion perplexities are reported
  as upper bounds ("≤"). <https://arxiv.org/abs/2310.16834>
- [Shaib] C. Shaib, V. S. Govindarajan, J. Barrow, J. Sun, A. Siu, B. C. Wallace, A. Nenkova.
  Standardizing the Measurement of Text Diversity: A Tool and Comparative Analysis. Proceedings
  of IJCNLP-AACL 2025: System Demonstrations, 36–46, 2025. DOI 10.18653/v1/2025.ijcnlp-demo.5.
  <https://aclanthology.org/2025.ijcnlp-demo.5/>
- [Show Your Work] J. Dodge et al. Show Your Work: Improved Reporting of Experimental Results.
  arXiv:1909.03004, 2019-09-06. <https://arxiv.org/abs/1909.03004>
- [Srivastava] N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, R. Salakhutdinov. Dropout:
  A Simple Way to Prevent Neural Networks from Overfitting. Journal of Machine Learning Research
  15(56), 1929–1958, 2014. Units are dropped during training only; at test time the full network
  is used, its weights scaled. <https://jmlr.org/papers/v15/srivastava14a.html>
- [SSD-LM] X. Han et al. SSD-LM: Semi-autoregressive Simplex-based Diffusion Language Model for
  Text Generation and Modular Control. arXiv:2210.17432, 2022-10-31; ACL 2023.
  <https://arxiv.org/abs/2210.17432>
- [text8] M. Mahoney. About the Test Data (text8: the first 100 000 000 bytes of the cleaned
  Wikipedia text, a 27-character alphabet of a–z and space). Accessed 2026-11-23.
  <https://www.mattmahoney.net/dc/textdata.html>
- [Texygen] Y. Zhu, S. Lu, L. Zheng, J. Guo, W. Zhang, J. Wang, Y. Yu. Texygen: A Benchmarking
  Platform for Text Generation Models. Proceedings of SIGIR 2018, 1097–1100. DOI
  10.1145/3209978.3210080; arXiv:1802.01886. <https://arxiv.org/abs/1802.01886>
- [Tiny Shakespeare] A. Karpathy. char-rnn, file `data/tinyshakespeare/input.txt`, 2015; the v1.0
  text corpus (method.md section 18.1). The repository has no licence file.
  <https://github.com/karpathy/char-rnn>
- [TinyARM] Rauba et al. Tiny Autoregressive Recursive Models. arXiv:2603.08082, 2026-03-09; ICLR
  2026 Workshop. Figure 3: character accuracy at length 10 on addition, copy and reverse,
  autoregressive TRM 12%, 11% and 10%, dense Transformer 80%, 100% and 100%.
  <https://arxiv.org/abs/2603.08082>
- [TinyStories] R. Eldan, Y. Li. TinyStories: How Small Can Language Models Be and Still Speak
  Coherent English? arXiv:2305.07759, 2023-05-12. Dataset licence CDLA-Sharing-1.0:
  <https://huggingface.co/datasets/roneneldan/TinyStories>. <https://arxiv.org/abs/2305.07759>
- [Transformer-XL] Z. Dai et al. Transformer-XL: Attentive Language Models Beyond a Fixed-Length
  Context. arXiv:1901.02860, 2019-01-09. <https://arxiv.org/abs/1901.02860>
- [Triton 3.9] Triton 3.9.0 release notes, "Floating-point fusion default" (read on 2027-01-01):
  "Triton 3.10 will turn off implicit floating-point fusion (multiply-add to FMA) by default. In
  3.9, fusion stays on"; "The new `TRITON_FORCE_DISABLE_FP_FUSION=1` disables implicit fusion even
  for kernels that request it". <https://github.com/triton-lang/triton/releases/tag/v3.9.0>
- [TRM] A. Jolicoeur-Martineau. Less is More: Recursive Reasoning with Tiny Networks.
  arXiv:2510.04871, 2025-10-06. <https://arxiv.org/abs/2510.04871>
- [TTT] Y. Sun et al. Learning to (Learn at Test Time): RNNs with Expressive Hidden States.
  arXiv:2407.04620, 2024-07-05. <https://arxiv.org/abs/2407.04620>
- [van Miltenburg] E. van Miltenburg, C. van der Lee, E. Krahmer. Preregistering NLP research.
  Proceedings of NAACL 2021, 613–623. DOI 10.18653/v1/2021.naacl-main.51; arXiv:2103.06944.
  <https://arxiv.org/abs/2103.06944>
- [Wortsman] M. Wortsman et al. Small-scale proxies for large-scale Transformer training
  instabilities. arXiv:2309.14322v2, 2023-10-16; ICLR 2024. Section 2.2: "LR sensitivity is
  defined as E_{η∈[a,b]}[min(ℓ(A(η)), ℓ0) − ℓ*]", ℓ* the loss at the best learning rate and ℓ0
  the loss at initialization. <https://arxiv.org/abs/2309.14322>
- [Yang power] Z. Yang, K. Adamek, W. Armour. Part-time Power Measurements: nvidia-smi's Lack of
  Attention. arXiv:2312.02741v3, 2024-12-12: "on the A100 and H100 GPUs only 25% of the runtime
  is sampled for power consumption". <https://arxiv.org/abs/2312.02741>
- [Zeus] The ML.ENERGY initiative. Zeus 0.17.0 (PyPI): GPU energy "measured very cheaply with
  the `nvmlDeviceGetTotalEnergyConsumption` API" on Volta or newer GPUs (`ZeusMonitor`); its GPU
  interface (`zeus.device.gpu.get_gpus`) gives `supports_get_total_energy_consumption` and
  `get_total_energy_consumption`, "the total energy consumption of the GPU since driver load.
  Units: mJ". <https://pypi.org/project/zeus/>
- [Zeus Apple silicon] The ML.ENERGY initiative. zeus-apple-silicon 1.1.0 (PyPI), part of Zeus:
  the IOReport "Energy Model" counters of the CPU, GPU, ANE and DRAM in mJ over a window
  (`begin_window`, `end_window`), "No sudo is required"; the values are "believed to be
  model-based estimates", and windows under about 10 ms are dominated by quantization.
  <https://pypi.org/project/zeus-apple-silicon/>
