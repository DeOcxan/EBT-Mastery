# Method specification

This document records the code structure, the implementation of the autoregressive and EBT
families and the v1.0 experiments with them on three tasks: regression, MNIST denoising and a
character-level language model. Sections 21 to 26 describe the v1.1 infrastructure: the text8
data, the FLOP accounting, the training engine, the statistics, the sampling and inference knobs
and the metrics. Section 27 gives the W1 checks of the two text families, and section 5.3 a
worked example of one thinking step. The project's protocol, its families and its
versions are in [design.md](design.md); the questions and the v1.0 answers are in
[questions.md](questions.md).

This document specifies the Energy-Based Transformer (EBT) method as described in the paper and as
implemented in the authors' code. Every later part of this repository is checked against it.

Sources:

- Paper: A. Gladstone et al., "Energy-Based Transformers are Scalable Learners and Thinkers",
  arXiv:2507.02092v1 (2025). Cited below as "§" plus a section, table, algorithm or equation number.
- Code: <https://github.com/alexiglad/EBT>, branch `main`, read on 2026-11-18. Cited as
  `path/file.py: function` with line numbers where they help. The code is described here in our
  own words; no code from that repository is copied.
- Other sources are cited by bracketed keys, such as [Bishop], that refer to [design.md,
  References](design.md#references).

Each point is labelled:

- agree: the paper and the code say the same thing;
- disagree: they differ, or the paper differs from itself (all such points are collected in
  section 13);
- not confirmed: neither source settles the point (collected in section 14).

Each section opens with its label in a status line. These labels compare the paper with the
authors' code only. Where this project follows the authors' code on a point listed among the
corrections of section 13 (corrections 13.1 to 13.4), the status line of every section that the
correction cites adds "this project: matches the code, correction 13.n".

## Code structure

The package `src/equipoise/` is built in layers. A module imports only from its own layer and the
layers below it (`tests/test_layers.py` reads the imports with `ast`, as the code fingerprint does,
counts the task modules that `inference_g3_g4` loads by name as its imports, checks every module
of the package and of `tools/`, and lists every violation at once). From the bottom:

| Layer | Packages and modules | What they hold |
|---|---|---|
| 1. infrastructure | `runtime/`, `version.py`, `fingerprint.py`, `results.py`, `statistics/`, `config.py`, `checkpoints.py` | device and seeds, atomic file writes, the memory snapshot of a device (`runtime/memory.py`), the code version and fingerprint, result files, the statistics (`statistics/`: the v1.0 intervals, Student's t at real degrees of freedom, Welch's test and intervals, Holm, two one-sided tests, power and seeds, the practical floors; section 24), configuration dataclasses (the text model configuration included), checkpoints |
| 2. data | `data/` | `Batch`, the task data configurations (`RegressionDataConfig`) and `Standardization` |
| 3. compute | `compute/` | the count of the passes every family spends (`PassCount`, `cost_record`), the parameter count of a model (`parameter_count`) and the FLOPs of each kind of step, run and compute mark (`flops.py`, section 22) |
| 4. energy | `energy/` | thinking by gradient descent on a learned energy: the energy contract (`EnergyModel`), the thinking loop, its objective, the replay buffer, the step size and the contrastive loss; it imports no concrete model |
| 5. models | `models/` | the concrete networks, including the energies that implement the contract of `energy/` |
| 6. training, inference and metrics | `training/`, `inference/`, `metrics/` | the v1.0 training loop and the v1.1 engine (accumulation, schedule, marks, resumption, log; section 23) and the objectives; the inference procedures of the models from outside the EBT paper (DFO for (c4), annealed gradient inference for (c5)); the sampling of text with each family's knob, entropy matching, best-of-N, the key-value caches, the log-probabilities and negative log-likelihoods (`inference/likelihood.py`) and the batched evaluation predictions (`inference/evaluation.py`, section 25); the metrics of design.md section 5 (section 26); training/ may import inference/, never the reverse; metrics/ may import inference/, never training/; inference/ imports neither training/ nor metrics/ |
| 7. tasks | `tasks/` | data, initial candidates and metrics of each task; the adapter of each v1.1 text family (`families.py`, section 25.1) and its sampler (`sampling_adapters.py`) |
| 8. experiments | `experiments/` | the command line (`cli.py`), the runner and the experiments of every question; the training and evaluation configurations of the v1.1 stages (`protocol_config.py`, `evaluation_config.py`), whose full tier `protocol_files.py` reads from `src/equipoise/protocol/` |
| 9. tools | `tools/` | report and measurement tools; `report_common.py` holds what the report tools share and the number format of the v1.1 reports; the v1.1 report (`text8_report.py` with `text8_sections.py`, `comparisons.py`, `verdicts.py`, `flop_sensitivity.py`, `report_records.py`, `c2_figure.py`, `pilot.py`), the Stage 1 measurements (`v11_budget/`, with `measurement.py`, shared with the v1.0 `text_budget.py`) and the code fingerprint of a tools module (`tool_fingerprint.py`) |

The energy layer lies below the models because it is the abstraction the models implement: the
thinking loop works on any model through the energy contract, and no model is imported by it.

## 1. Notation

- x: the context (observed tokens, or nothing for image denoising, see 3.2).
- y: the target. ŷ: a candidate prediction. ŷ_i: the candidate after i thinking steps.
- E_θ(x, ŷ): a scalar energy, lower meaning more compatible (§3.1). The model is unnormalized: no
  partition function is computed or approximated.
- α: the step size of the thinking loop. N: the number of thinking steps. σ: the Langevin noise
  standard deviation. M: the number of candidates in best-of-M inference. Sections 19 and 20, the
  result files and questions.md name the candidate count N, as in best-of-N (the G4 summary
  `best_of_n_summary` and its result key `best_of_n`); there N is the M of this list.
- B, S, V, D: batch size, sequence length, vocabulary size, embedding width.

The paper defines two configurations (§C.2):

- S1 ("System 1") is tuned for stable training. The paper states that "Many of the pretraining
  scaling experiments conducted in Section 4 are with S1 models" (§C.2).
- S2 ("System 2") is tuned for thinking. Its text thinking results use it.

## 2. Overview of one training step

1. Build an initial candidate ŷ_0 (section 4).
2. Repeat N times: evaluate E_θ(x, ŷ_i), take its gradient with respect to ŷ_i, and step
   ŷ_{i+1} = ŷ_i − α ∇_ŷ E_θ(x, ŷ_i) (§3.2 Eq. 1, Algorithm 1). Langevin noise, randomized α and a
   randomized N are optional (sections 7 and 8).
3. Compare the candidate(s) with y using a standard supervised loss (section 6).
4. Backpropagate into θ. Because ŷ_{i+1} depends on θ through ∇_ŷ E_θ, this needs gradients of
   gradients, computed as Hessian-vector products (§3.2). Which steps contribute to the parameter
   gradient depends on the training mode (section 6).

Inference runs step 2 without step 3 and 4, optionally for several candidates with the
lowest-energy one returned (§3.3, Algorithm 2).

## 3. Energy function E(x, ŷ)

### 3.1 Text: causal EBT

Status: agree; this project: matches the code, correction 13.2.

The transformer receives a sequence of length 2S:

- the S observed token embeddings (first half);
- one predicted embedding for each next position (second half).

The text configurations prepend one more embedding, the step-index token of section 3.3, at
sequence position 0, which every observed token and every prediction attends to.

Attention is arranged so that:

- an observed position attends causally to observed positions only;
- the predicted embedding for position j+1 attends to observed positions 1..j and to itself only
  (§C.3, Eq. 3).

So each prediction is made independently of the other predictions, and the observed half does not
depend on any prediction.

After the last block, a bias-free linear layer maps each predicted-half representation to one
scalar. That scalar is the energy of that position's candidate
(`model/ar_ebt_default.py: EBTDefault.forward`, lines 525–570; the bias is omitted because a
constant offset does not change the energy minimum).

The thinking gradient is taken of the sum of all per-position energies
(`model/nlp/ebt.py: EBT_NLP.forward`, line 153). Because the predictions are independent, the
gradient of the sum with respect to the candidate at position j equals the gradient of position j's
own energy.

The paper gives two implementations of this attention pattern:

- an efficient one that computes observed-to-observed and predicted-to-observed scores separately
  and inserts each prediction's self-score on the superdiagonal (§C.3,
  `model/ar_ebt_default.py: Attention.forward`, lines 243–369);
- a simpler one that uses full 2S × 2S attention with a generalized causal mask, about twice the
  attention FLOPs of the efficient version (§C.4).

Query, key and value weights are shared between the two halves (§C.3, footnote 13).

The backbone follows the Llama 2 design: RMSNorm, SwiGLU feed-forward, rotary position embeddings
and Xavier initialization (§I.1.2, §D).

### 3.2 Images: bidirectional EBT

Status: agree, with one disagreement in 4.2.

The image energy is a DiT-style transformer over image patches with no diffusion time input
(`model/bi_ebt_adaln.py: EBT`). The final layer maps each patch representation to one scalar,
again without bias (`model/bi_ebt_adaln.py: FinalLayer`). The image energy is the mean of the patch
scalars (`model/img/ebt_denoise.py: EBT_IMG_Denoise.forward`, line 103).

For denoising the energy is unconditional. Its only input besides the candidate image is a single
learned embedding that is the same for every example
(`model/img/ebt_denoise.py: EBT_IMG_Denoise.__init__`, the `learned_adaln_condition` embedding).
The noisy image enters only as the starting point of the thinking loop (section 4.2).

This project keeps that design.

### 3.3 Step-conditioned energy

Status: agree; this project: matches the code, correction 13.2.

The text configurations in the paper use a learned "step" embedding prepended to the sequence
(`ebt_type = time_embed`). It makes the energy depend on the index of the current thinking step
(§I.1.2, `model/ar_ebt_time_embed.py: EBTTimeConcat`).

- S1 text models use one such landscape per step, i.e. N different energy functions.
- S2 models perform all steps on a single landscape (§I.3). The S2 script sets the number of
  landscapes to 1 (`job_scripts/nlp/pretrain/ebt_s2.sh`, `--mcmc_num_steps 1`), so the S2 model
  is `EBTTimeConcat` with one learned embedding, the same at every step. It still changes the
  energy: the embedding is a token at sequence position 0 that every observed token and every
  prediction attends to, and its output is removed before the energy head. The positions shift
  by one: observed tokens are at 1..S and the prediction for the character after observed
  token j at j + 2.

This project implements the S2 form for the text EBT: one learned step-index embedding, in both
attention layouts (section 18.3; correction 13.2).

The image model does not use step conditioning: `ebt_type` is passed by the image scripts but
ignored by `model/model_utils.py: setup_bidirectional_ebt`.

## 4. Candidate representation and initialization

### 4.1 Text

Status: agree, except the S2 options of D7; this project: matches the code, correction 13.1.

The candidate is a tensor of unnormalized logits over the vocabulary, one vector per position
(shape B × S × V).

It is initialized by sampling each logit from N(0, s²) with s = `gaussian_random_noise_scaling`,
default 1 (`model/nlp/ebt.py: EBT_NLP.corrupt_embeddings`, `denoising_initial_condition =
random_noise`; Algorithm 1 line 1). Zeros are also supported but not used in the paper's scripts.

One thinking step of the authors' S2 text code (`model/nlp/ebt.py: EBT_NLP.forward`, lines
127–180, with `--normalize_initial_condition` and without
`--normalize_initial_condition_only_first_step`, as in the S2 script):

1. Langevin noise is added to the candidate: ŷ + η (section 7).
2. Softmax over the vocabulary: p = softmax(ŷ + η). The code overwrites the candidate variable
   with p. The paper reports that without this normalization training was unstable (§I.1.5).
3. p is mapped to a D-dimensional embedding by a learned bias-free linear map from V to D
   (`vocab_to_embed`, lines 39–49). The listings in §I.2 describe the same map.
4. The gradient of the summed energy is taken with respect to p, not with respect to the logits.
5. The step starts from p: p − α · exp(E / 9) · ∇_p E (section 10). Under S2 truncation the
   energy in the step size is detached on every step except the last.
6. `norm_pred`, a learnable RMSNorm over the vocabulary, is applied to the result (lines
   179–180; disagreement D7). Its output is the candidate of the next step and, after the last
   step, the logits of the cross-entropy.

This project implements exactly this update. The thinking loop has one extension point for it
(`EnergyModel.transform_candidate`, `src/equipoise/energy/energy.py`): a transform of the noisy
candidate whose output is both the variable of differentiation and the base of the step. It is
softmax for text and the identity for regression and images, whose updates are unchanged
(`tests/test_identity_transform.py` runs a separate implementation of the update without the
transform on the same inputs and generators and requires bitwise equality on the machine that
runs it).
`encode_candidate` then maps that variable to the energy's input, `vocab_to_embed` for text. The
replay buffer stores the final candidate after `norm_pred`, as upstream.
`tests/test_text_models.py` checks one step against a separate implementation of steps 1 to 6.

The paper writes the thinking step as a gradient step on the candidate ŷ (§3.2 Eq. 1, Algorithm
1). For text the authors' code differentiates with respect to the probabilities p and steps from
p, and this project does the same (correction 13.1). Results computed with the gradient taken
with respect to the noisy logits and the step taken from them are not reused.

The code offers an alternative to step 3: the probability-weighted sum of the input embedding
table (`vocab_to_embed_uses_prob_dist`). No paper script uses it.

### 4.2 Images

Status: disagree with Algorithm 1, see D3.

The candidate is the image itself in pixel space: three RGB channels, no VAE
(`model/model_utils.py: setup_bidirectional_ebt`, branch `image_task == "denoising"`).

The thinking loop starts from the noisy image (`model/img/ebt_denoise.py: EBT_IMG_Denoise.forward`,
line 54), not from Gaussian noise as in Algorithm 1. The `denoising_initial_condition` flag is not
read by the image model.

Noise follows the DiT linear variance schedule from 1e-4 to 2e-2 (§4.3). It is variance-preserving:

x_t = sqrt(ᾱ_t) · x_0 + sqrt(1 − ᾱ_t) · ε, ε ~ N(0, I)

(`model/diffusion/gaussian_diffusion.py: GaussianDiffusion.q_sample`). The clean image is scaled
down as well as noised.

The noise level is given as a fraction of the schedule: 0.1 during training and 0.2 for the
out-of-distribution test (§4.3). The code implements this by building a schedule of
`diffusion_steps / noise_level` steps and noising at a fixed step index
(`model/img/ebt_denoise.py: EBT_IMG_Denoise.__init__` line 36 and `forward_loss_wrapper` lines
134–138; `inference/img/generate_image.py: generate_image`).

PSNR is computed from the mean squared error on pixel values clamped to [0, 255], with peak value
255 (`inference/img/generate_image.py: generate_image`). This project computes PSNR from MSE in the
same way, whatever training loss is used.

## 5. Thinking loop

### 5.1 One step

Status: agree.

For each step i:

1. Optionally add Langevin noise (section 7).
2. Evaluate the energy.
3. Compute g = ∇_ŷ E_θ(x, ŷ_i) by automatic differentiation, with gradients enabled even during
   evaluation (`torch.set_grad_enabled(True)` around the loop in both models).
4. Update ŷ_{i+1} = ŷ_i − α g (§3.2 Eq. 1; `model/nlp/ebt.py: EBT_NLP.forward`, line 171;
   `model/img/ebt_denoise.py: EBT_IMG_Denoise.forward`, line 122).

For text, ŷ_i in steps 2 to 4 is the softmax of the noisy logits, and `norm_pred` follows the
update (section 4.1).

The code raises an error if g contains NaN or infinite values.

### 5.2 Inference with self-verification

Status: agree.

M candidates are initialized independently and each is optimized for N steps. The candidate with
the lowest final energy is returned (§3.3, Algorithm 2).

For text the selection is made per position, not per sequence
(`model/nlp/ebt.py: EBT_NLP.ebt_advanced_inference`, lines 395–435). The code also offers selection
by highest energy and by largest energy decrease (`infer_energy_sampling_technique` values `max`
and `max_gap`); the paper uses the lowest energy (§3.3).

The number of inference steps can differ from the number used in training
(`infer_ebt_num_steps`).

### 5.3 Worked example: one evaluation step of the text EBT (v1.1)

Item 26 of the v1.1 list ([design.md section 4.9](design.md#49-pre-registration); owner,
28 November 2026). This is one evaluation step of the S2 text loop, exactly as configured, run
through this project's own `ThinkingLoop`:

- the softmax is the candidate transform, as in `TextEnergy.transform_candidate`;
- the gradient of the energy is taken with respect to p (section 4.1, step 4);
- the step is p − α · exp(E / 9) · ∇_p E (section 10);
- then comes `norm_pred`, an RMSNorm over the vocabulary with weight 1 and PyTorch's default ε
  (`TextEnergy.after_step`).

The step is evaluated, so it has no Langevin noise and no step-size jitter.

The energy replaces the transformer with one that can be followed by hand. The vocabulary has 3
symbols and there is one position:

E(p) = Σ_v w_v p_v + (c / 2) Σ_v p_v²,  so ∂E / ∂p_v = w_v + c · p_v.

Every number is printed to 6 significant digits.

| Quantity | Value |
|---|---|
| logits ŷ | (1, 0, −1) |
| w | (1, −1, 0) |
| c | 2 |
| α | 0.5 |
| ε of `norm_pred` in float64 | 2.22045e-16 |
| p = softmax(ŷ) | (0.665241, 0.244728, 0.0900306) |
| E | 0.931056 |
| exp(E / 9) | 1.10899 |
| ∇_p E = w + c · p | (2.33048, −0.510543, 0.180061) |
| s = p − α · exp(E / 9) · ∇_p E | (−0.627001, 0.527822, −0.00981252) |
| mean square m = (1 / 3) Σ_v s_v² | 0.223941 |
| scale 1 / √(m + ε) | 2.11316 |
| ŷ₁ = scale · s | (−1.32496, 1.11538, −0.0207355) |

Notes on the table:

- ε is `torch.finfo(torch.float64).eps`: `nn.RMSNorm` without an explicit ε uses the machine
  epsilon of the input's dtype. It changes none of the printed digits.
- ŷ₁ is the candidate of the next step. After the last step it gives the logits of the
  cross-entropy.

Training adds four things to this step:

- Langevin noise with σ = 3 on ŷ before the softmax (section 7);
- a jitter of α, uniform in [α / 2, 2α] (r = 2, section 8.1);
- a step count k drawn from {2, 3, 4} (section 8.2);
- S2 truncation, under which only the last step keeps its second-order graph (section 6.2).

This table is the only copy of the numbers. `tests/test_w1.py` reads both the inputs and the
values from it, and computes the values twice:

- through `ThinkingLoop.infer` of the loop a v1.1 run builds (`built.loop` of
  `text8_setup.family_config`, the S2 configuration `experiments/protocol_config.py: S2_THINKING`
  with the table's α), using the transform and the `after_step` of `TextEnergy`;
- by hand, in scalar Python arithmetic.

On the CPU, in float64, both must print exactly the digits above. On MPS, in float32, the loop's
values must agree with the table within a relative tolerance of 1e-5 (section 27.3).

## 6. Training objective and gradient flow

### 6.1 Losses

Status: text: agree; images: disagree, see D1.

- Text: cross-entropy between the updated logits and the next token, ignoring padding
  (`model/nlp/ebt.py: EBT_NLP.forward_loss_wrapper`; §3.2).
- Images: Smooth L1 with β = 1 between the denoised and the clean image
  (`model/img/ebt_denoise.py: EBT_IMG_Denoise.forward_loss_wrapper`; §I.2 Listing 2). §3.2 states
  mean squared error.

This project uses Smooth L1 (β = 1) as the image default and reports mean squared error as a
variant.

### 6.2 Training modes

Two switches combine into the three modes this project implements:

- whether ŷ is detached between steps (`no_mcmc_detach`);
- whether only the last step's loss and second-order graph are kept (`truncate_mcmc`).

| Mode | Detach between steps | Second-order graph | Loss | Source |
|---|---|---|---|---|
| S1 | yes | at every step | mean over the N per-step losses | §C.2, §I.2; `ebt_s1.sh`; `forward_loss_wrapper` lines 226–230 |
| S2 | no | final step only | final step only | §C.2, §D.5, Table D.4; `ebt_s2.sh`; `forward` lines 147–151 |
| Full unroll | no | at every step | final step only | Algorithm 1 and the text of §3.2 |

S1:

- Each step starts from a detached copy of the previous candidate.
- Each step's update is differentiated with respect to θ (`create_graph=True`), so the per-step
  loss reaches θ through that step's gradient.
- The losses of all steps are averaged.

S2:

- The candidate is not detached.
- Gradients at all steps except the last are computed without a second-order graph
  (`create_graph=False`), so they enter the chain as constants.
- Only the final step's loss is used.

Which parameters the earlier steps reach under this truncation (U1, resolved by
`tests/test_truncation.py`):

- Energy parameters: not at all. Their gradient equals that of a single S2 step started from the
  detached ŷ_{k−1}, with or without the energy-scaled step size
  (`test_s2_energy_parameters_are_reached_by_the_final_step_only`).
- Parameters of the post-step transform (`norm_pred` in the authors' text S2 configuration):
  yes. Detaching ŷ_{k−1} changes their gradient
  (`test_s2_post_step_transform_is_reached_by_earlier_steps`).
- The step size α would be reached as well if it were learnable
  (`test_s2_learnable_step_size_would_be_reached_by_earlier_steps`). S2 keeps α fixed
  (section 10), so this path is not used.
- Without a post-step transform and with fixed α, S2 trains every parameter through the final
  step only (`test_s2_without_post_step_transform_learns_from_the_final_step_only`).

The statement derived from reading the code is therefore confirmed: in the authors' S2
configuration, the earlier steps reach the parameters only through the RMSNorm applied to the
logits after each step. The energy-scaled step size opens no further path, because its energy is
detached on non-final steps (section 10).

Full unroll:

- The candidate is not detached and every step keeps its second-order graph.
- The loss is taken on ŷ_N only.

This is the literal reading of Algorithm 1 and of §3.2 ("backpropagated through the entire
optimization process"). The authors' code can build the full graph (`no_mcmc_detach` without
`truncate_mcmc`), but then it averages the loss over steps rather than using only the final step.
No paper script uses that combination.

§I.2 recommends:

- not detaching when the loss is taken only at the last step;
- the S1 combination (detach, per-step loss) for stability.

### 6.3 Cost of a step

Status: agree, approximate by the authors' own statement.

A training step that is differentiated to second order costs about one forward pass, one backward
pass for ∇_ŷ E, and one Hessian-vector product, which costs about one more backward pass
(§D.5, citing [Dagréou]). The authors call these estimates approximate
(§D.5).

This project reports cost as counts of forward passes, first-order backward passes and second-order
backward passes, not as time (`src/equipoise/compute/cost.py: PassCount`). The counts are made where
the passes happen in `src/equipoise/energy/thinking.py: ThinkingLoop`:

- every energy evaluation is one forward pass;
- every gradient of the energy with respect to the candidate is one first-order backward pass;
- every such gradient that keeps its graph during training is one second-order pass: the
  training loss later backpropagates through it, which costs one Hessian-vector product plus the
  backward pass through that step's energy.

Counts are per input example: a batched pass counts once for every example in the batch. For k
steps (`tests/test_cost.py`):

| Call | Forward | First-order backward | Second-order |
|---|---|---|---|
| Training, S1 | k | k | k |
| Training, S2 | k | k | 1 |
| Training, full unroll | k | k | k |
| Inference, k steps | k, plus 1 if the final energy is requested | k | 0 |

The thinking loop's own best-of-M selection, with M · (k + 1) / M · k / 0 passes, was removed in
v1.1; it was used by no experiment. Best-of-N in G4 (section 19.4) runs N separate inferences,
each counted as one inference above.

The extra forward pass is made only when the caller requests the final energy (`final_energy` in
`src/equipoise/energy/thinking.py: ThinkingLoop`); best-of-N in G4 (section 19.4) always requests
it, to rank the candidates. The evaluated inference of the tasks does not: per example, text 4 / 4 /
0 (section 18.9) and MNIST 2 / 2 / 0 (`results/mnist/denoising/full/table.md`).

## 7. Langevin noise

Status: disagree on placement, see D4.

§3.3 Eq. 2 adds noise after the gradient step: ŷ_{i+1} = ŷ_i − α ∇E(x, ŷ_i) + η_i with
η_i ~ N(0, σ²).

The code adds the noise to the candidate before the energy is evaluated, and takes the gradient at
the noisy point: ŷ_{i+1} = (ŷ_i + η_i) − α ∇E(x, ŷ_i + η_i)
(`model/nlp/ebt.py: EBT_NLP.forward`, lines 123–125; `model/img/ebt_denoise.py`, lines 96–98).

- For text the noise is added to the logits, before softmax.
- σ = 3 in text S2 (Table D.4, `ebt_s2.sh`).
- σ = 0 for images (`job_scripts/img/pretrain_denoising/ebt_s2.sh`); the image S1 script does not
  enable it.

Inference has its own noise level (`infer_langevin_dynamics_noise`). The text inference script
sets it to 1.

Upstream text validation applies the training σ, because the text model has no switch that turns
the noise off outside training (`model/nlp/ebt.py: EBT_NLP.forward`, line 123); the image model has
one (`no_langevin_during_eval`). In this project every evaluation uses the inference noise
`InferenceConfig.langevin_std` (default 0), so evaluation without inference noise is
deterministic.

The code stores σ as a parameter that is frozen unless `langevin_dynamics_noise_learnable` is set;
no paper script sets it.

## 8. Randomized step size and step count

### 8.1 Step size

Status: agree.

During training only, α is replaced by a value drawn uniformly from [α / r, α · r] with r = 2
(Table D.4; `randomize_mcmc_step_size_scale`; `model/nlp/ebt.py: EBT_NLP.forward`, lines 78–84).

- For text the draw is made separately for every batch element and position. §I.1.3 reports that
  a single value per batch hurt convergence.
- For images the draw is made per batch element (`model/img/ebt_denoise.py`, lines 57–63).

### 8.2 Step count

Status: disagree on the range, see D9.

During training only, the number of steps is random. The code draws an integer k uniformly from
{k_min, …, R + 1} once per batch, using `randomize_mcmc_num_steps_min` = k_min (1 when unset) and
`randomize_mcmc_num_steps` = R (`model/nlp/ebt.py: EBT_NLP.forward`, lines 93–113). It then repeats
the step on one landscape k times.

- With step conditioning and more than one landscape, the repetition can apply to every landscape
  or only to the last one (`randomize_mcmc_num_steps_final_landscape`).
- In evaluation the maximum, R + 1 steps, is used.

§I.1.3 states that a step count drawn per example was not tried: "we did not experiment with
such a configuration".

## 9. Replay buffer

Status: agree for text; not used for images.

The buffer is a first-in-first-out list of single examples (`model/replay_buffer.py:
CausalReplayBuffer`). Each record holds one example's full token sequence and its final predicted
logits from the step in which it was trained.

For each training batch:

1. A random subset of stored records is drawn, without replacement, of size min(f · B, current
   buffer size), where f = `mcmc_replay_buffer_sample_bs_percent`.
2. These are appended after the fresh examples.
3. Fresh examples start from the usual random initialization; replayed examples start from their
   stored logits (`model/nlp/ebt.py: EBT_NLP.forward` lines 88–90, `forward_loss_wrapper` lines
   192–196).
4. After the step, the fresh examples of the batch are added with their final logits. Replayed
   examples are not stored again: `CausalReplayBuffer.update` iterates over the fresh batch only.
   The oldest records are dropped beyond capacity.

The effect is that a replayed example continues from where an earlier training step left it,
which simulates a longer optimization trajectory (§3.3).

Defaults are capacity 192 and f = 0.5 (`train_model.py`). The S2 script does not override them
(see U2).

The image model raises an error if the buffer is enabled (`model/img/ebt_denoise.py`, line 46).

## 10. Step-size parameterization

Status: agree.

α is a raw scalar parameter, not log-parameterized. It is clamped below at 1e-4 before use
(`model/nlp/ebt.py: EBT_NLP.forward`, line 77; `model/img/ebt_denoise.py`, line 56).

- In S1 it is learnable. It sits in its own optimizer group with learning rate equal to a
  multiplier times the base learning rate, and with no weight decay (`base_model_trainer.py`,
  lines 372–422; §I.1.1). §I.2 recommends a multiplier of about 3 × α.
- In S2 it is fixed (§C.2, §I.3, Table D.4). The values used are in disagreement D8.

The S2 text script also scales α per position by exp(E / T) with T = 9, the code default
(`scale_alpha_with_energy`, `scale_alpha_with_energy_temp`; `model/nlp/ebt.py: EBT_NLP.forward`,
lines 164–169). Under truncation the energy in that factor is detached on all steps except the
last. The paper does not describe this scaling (see D7).

## 11. Defaults adopted in this project

Status: this project: matches the code, correction 13.2.

- Each task's training default follows what the authors ran for the corresponding task:
  - text: S1 for scaling, S2 for thinking (§D.1.1, §D.1.2);
  - images: S1 (§D.3, "it was not necessary to train EBTs with the S2 hyperparameters").
- The thinking experiments (questions G3 to G5 in `questions.md`) use, for each task, the mode
  the authors used for that task's thinking results:
  - text: S2 (§D.1.2);
  - images: S1 (§D.3);
  - regression: S2.
- The other modes are G6 variants: S1 and full unroll for text and regression, S2 and full
  unroll for images. They are planned for W5 in v1.1 and are not compared in v1.0 (questions.md,
  G6).
- Image loss: Smooth L1 (β = 1) by default, mean squared error as a reported variant; PSNR is
  always computed from mean squared error.
- Image energy: unconditional, thinking starts from the noisy image (section 3.2).
- One energy landscape for all steps (section 3.3). The text EBT has the authors' S2 form, one
  learned step-index token that is the same at every step; the image model has none, as the
  authors' image model ignores step conditioning. This deviates from the authors' text S1
  configuration, which uses one landscape per step. In this project text S1 is a G6 variant,
  planned for W5 in v1.1, whose results will state this deviation (correction 13.2).
- The multimodal regression task has no counterpart in the paper. Its candidate is the
  real-valued ŷ itself, updated as in section 5.1 without softmax or embedding map. Its thinking
  experiments use S2.

## 12. Code options not used in the paper

Status: excluded.

These exist in the authors' code but the paper reports no experiment with them, or reports that
they were not used:

- clamping of the thinking gradient (`clamp_futures_grad`; §I.1.4 says no paper experiment uses
  it);
- absolute clamping of the logits (`absolute_clamp`);
- logit sharpening (`sharpen_predicted_distribution`);
- label smoothing that varies across steps (`soften_target_prob_dist`);
- accept-only-lower-energy updates at inference (`infer_accept_lower_energies`). An update of
  this kind is part of the IRED method and is used for model (c5) of question G2 only
  (section 16.8), not as an option of the EBT;
- memory-augmented `vocab_to_embed` variants;
- adaptive layer normalization in place of the step embedding (`ebt_type = adaln`). §I.1.2 reports
  that the step embedding worked better.

This project does not implement them.

One option is used outside the paper's configurations: the contrastive energy loss
(`contrastive_loss`, `EBT_NLP.calculate_contrastive_loss`). It is used only for the regression
variants (c1), (c2) and (c3) of question G2 (section 16.4) and in no other task.

## 13. Disagreements

D1. Image loss.
- §3.2: mean squared error for image denoising.
- Code (`EBT_IMG_Denoise.forward_loss_wrapper`) and §I.2 Listing 2: Smooth L1 with β = 1.
- Project default: Smooth L1.

D2. Gradient flow through the thinking steps.
- §3.2 says the loss is "backpropagated through the entire optimization process", and Algorithm 1
  computes the loss on ŷ_N only.
- §C.2 and §D.5 state that S2 truncates backpropagation, and that S1 detaches between steps and
  takes the loss at every step. The scripts and code match §C.2.
- No paper configuration backpropagates the final-step loss through all steps. Section 6.2 defines
  that variant as "full unroll".

D3. Initial candidate for images.
- Algorithm 1: ŷ_0 ~ N(0, I).
- Image denoising code: starts from the noisy image, with an unconditional energy (sections 3.2
  and 4.2).
- The `denoising_initial_condition = random_noise` flag in the image scripts has no effect on the
  image model.

D4. Langevin noise placement.
- Eq. 2: noise added after the gradient step.
- Code: noise added before the energy evaluation, with the gradient taken at the noisy point
  (section 7).

D5. Size of the S2 text model.
- §D.1.2: the thinking experiments use xxs models.
- Table D.4: model size "Small".
- The S2 script sets `RUN_NAME="ebt-xxs-…"` and reads the size from the run name, so the script
  agrees with §D.1.2; only Table D.4 says Small. This project follows §D.1.2 and the script
  (xxs, 384 × 6) as the largest size its budget rule considers (section 18.7).
- 384 × 6 here is the authors' code xxs shape — 6 layers, width 384, 6 heads of width 64 ([EBT] Table D.1; `model/model_utils.py` at 19420cb) — with the code's 4D SwiGLU (D11, section 13.4; `train_model.py` `ffn_dim_multiplier` default 4.0); N ≈ 14.16M (14 161 179 non-embedding parameters for the EBT, 14 160 768 for the autoregressive model, section 22.4), not Table D.1's 6.18M, which assumes "no FFN multiplier (FFN dimension being equal to the embedding dimension)" ([EBT] §D.1.1).

D6. Shape in §I.2 Listing 1. The listing initializes the logits with the shape of the next-token
embeddings (B × S × D) while its comment says B × S × V. The code samples B × S × V
(`EBT_NLP.corrupt_embeddings`).

D7. S2 options missing from Table D.4. The S2 text script enables two options that Table D.4 and
the text do not mention:
- RMSNorm on the logits after every step (`--norm_pred`);
- energy-scaled step size (`--scale_alpha_with_energy`).
The text inference script also enables both.

D8. Text step sizes.
- Table D.3 (S1): α = 500, multiplier 1500. The upstream minimal example
  (`example_code/minimal_nlp_training_loop.py`) uses the same values.
- `job_scripts/nlp/pretrain/ebt_s1.sh`: α = 0.5, multiplier 1.5.
- Table D.4 (S2): α = 5. `ebt_s2.sh`: α = 0.5.
- §I.1.1: "between 5 and 500 for text".

D9. S2 step count.
- Table D.4: 2–3 steps ("2-3 (randomized)").
- `ebt_s2.sh`: minimum 2 and R = 3. By the rule in section 8.2 this gives k ∈ {2, 3, 4} in
  training and 4 in evaluation.

D10. Image training noise level in the S2 script.
- §4.3: training at noise level 0.1.
- `job_scripts/img/pretrain_denoising/ebt_s2.sh`: trains at 0.2.
- The S1 image script uses 0.1. That matches §D.3, which says the image results did not need S2
  settings.

D11. Feed-forward width of the text models.
- §D.1.1: no feed-forward multiplier.
- Code: `--ffn_dim_multiplier` defaults to 4.0 (`train_model.py`, line 484), and the SwiGLU
  hidden width is int(dim · 4.0) without rounding to a multiple (`model/ar_transformer.py`,
  line 345; the `FeedForward` of `model/ar_ebt_time_embed.py`). No text script overrides it;
  only the image scripts and the minimal example pass 1.
- Project: hidden width 4D for the text EBT and the baseline, following the code, as everywhere
  else where paper and code disagree (section 18.3).

D12. Langevin noise when the text model is evaluated.
- Code: the NLP model applies the training σ = 3 at every thinking step also at validation
  (`model/nlp/ebt.py`, `EBT_NLP.forward`); it has no evaluation switch, unlike
  `no_langevin_during_eval` of the image model (`ebt_denoise.py`).
- Project: the text EBT is evaluated without Langevin noise (σ = 0, `InferenceConfig`;
  section 7), kept deliberately: the evaluation is deterministic and reproducible, and v1.1
  stays comparable with v1.0. An evaluation with σ = 3 for comparison is not part of v1.0. In
  v1.1 it is a descriptive comparison beside the primary evaluation without noise: the
  per-seed difference in test BPC at 4 steps on the final checkpoints, one noise draw per seed,
  outside C1's verdict (fixed 1 December 2026); it is item 27 of the v1.1
  pre-registration list (design.md section 4.9).

D13. Learning-rate schedule length of the text models.
- Code: linear warm-up for 1% of the schedule (10 000 of 1 000 000 steps), then cosine decay to
  lr / 10.
- Project: linear warm-up for 10% of the T training steps, then cosine decay to lr / 10, as in
  the code, over the T steps of this run (section 18.4).
- Project, v1.1: a schedule in training FLOPs, not in steps, and without cosine decay: linear
  warm-up over W optimizer steps, then a constant rate, and at each compute mark a cool-down
  branch from the trunk point (1 − c) times the mark's FLOPs, the rate decaying by 1-sqrt to the
  mark (section 23.2). This diverges from the authors' cosine decay so that every mark is a
  cooled-down endpoint of one trunk, comparable across families at equal FLOPs.

D14. Float32 matrix-multiplication precision of the text models.
- Code: the text scripts set the float32 matrix-multiplication precision to "medium".
- Project: strict float32 (section 18.4). On an NVIDIA GPU (v1.1, section 26.12) strict float32
  is set explicitly, since cuDNN allows TF32 by default, through PyTorch 2.15's `fp32_precision`
  settings only, all "ieee": `torch.backends.fp32_precision`,
  `torch.backends.cuda.matmul.fp32_precision`, `torch.backends.cudnn.fp32_precision`,
  `torch.backends.cudnn.conv.fp32_precision` and `torch.backends.cudnn.rnn.fp32_precision`
  ([PyTorch CUDA semantics]: "we do not support to use mix of old and new settings").

D15. Random draws under multi-device training and gradient accumulation.
- Code (commit 19420cb, read on 26 November 2026): the S2 text script runs on one node with four
  GPUs (`job_scripts/nlp/pretrain/ebt_s2.sh`: "#SBATCH --nodes=1", "#SBATCH --gpus-per-node=4",
  `--gpus "-1"`) with "--batch_size_per_device 16" and "--accumulate_grad_batches 4", and
  `train_model.py` computes "effective_batch_size = args.num_gpus * args.batch_size_per_device *
  args.accumulate_grad_batches" (line 138), 4 · 16 · 4 = 256, the "bs=256" of the run name. The
  model draws the step count in every forward call (`model/nlp/ebt.py`, line 105: "repeats =
  torch.randint(min_steps, self.hparams.randomize_mcmc_num_steps + 2, (1,)).item()"), sizes the
  replayed rows by the per-device batch (line 61: "self.replay_buffer_samples =
  self.hparams.batch_size_per_device * self.hparams.mcmc_replay_buffer_sample_bs_percent") and
  updates its buffer after every call (line 196: "self.replay_buffer.update(all_tokens.detach(),
  predicted_distributions[-1].detach())"). Each device process holds its own model and buffer,
  so k and the replayed rows are drawn per device and per micro-batch of 16 rows: an optimizer
  step makes 16 forward calls, each drawing k.
- Project: k, the replayed rows and every other random draw are made once per optimizer step for the
  whole effective batch, the micro-batches split that batch, and the buffer is updated once per
  optimizer step, after all micro-batches (decided 26 November 2026; section 23.1). Reason: the
  method must not depend on the micro-batch size, which is chosen only to fit memory; K
  micro-batches then give the same gradient as one batch up to floating-point rounding. v1.0 drew
  per batch as well, with one micro-batch per optimizer step.
- Note: `train_model.py`, line 44, calls "seed_everything(33, workers=True)" in every process,
  so the four devices probably draw the same k for each micro-batch; this is inferred from the
  code and was not verified by running it.

D16. Batch size of the S2 text runs.
- Paper: §D.1.2, for the S2 thinking runs: "a batch size of 128 for 1M training steps". Table D.2
  has no batch-size row; §D.1.1 states "32, 46, 90, 170, and 256" for the S1 scaling runs of the
  sizes xxs to large.
- Code: `job_scripts/nlp/pretrain/ebt_s2.sh` runs "--batch_size_per_device 16" with
  "--accumulate_grad_batches 4" on "#SBATCH --gpus-per-node=4" (lines 5, 52 and 53; `--gpus "-1"`
  on line 49), and `train_model.py` computes "effective_batch_size = args.num_gpus *
  args.batch_size_per_device * args.accumulate_grad_batches" (line 138): 256, the "bs=256" of
  the run name.
- Project: v1.0 trained the text models with batch 32 (section 18.8). The common effective batch
  size of v1.1 is open (design.md section 4.9, item 6).

D17. Replay buffer of the S2 text runs.
- Code (`replay_buffer.py`; `model/nlp/ebt.py`, lines 61 and 196; `ebt_s2.sh`): each device
  process holds its own buffer of 192 rows (the default `mcmc_replay_buffer_size`), which stores
  only the fresh rows of each forward call, drops the oldest first, and is sampled at every
  forward call for 0.5 of the per-device batch (8 of 16 rows). With 16 rows per call and 4 calls
  per optimizer step, 192 rows are 3 optimizer steps of one process's fresh rows. The buffer is
  not part of the model's state and is not saved in a checkpoint.
- Project: one buffer for the whole effective batch, which stores only fresh rows, drops the
  oldest first, and is sampled once per optimizer step for 0.5 of the effective batch (section
  23.1). It is saved in every checkpoint (section 23.4). Its capacity in v1.1 is 3 optimizer
  steps of fresh rows, the depth of the authors' buffer (`ReplayConfig.for_batch`; decided 26
  November 2026); v1.0 keeps 192 rows (U2).

Corrections 13.1 to 13.4: points on which this project follows the authors' code. Each gives
what the paper says, what the code does and what this project does. Results computed with a
model that did otherwise are not reused.

### 13.1 Text thinking step

Cited in section 4.1. The paper writes the step as ŷ_{i+1} = ŷ_i − α ∇_ŷ E_θ(x, ŷ_i) (§3.2 Eq. 1,
Algorithm 1). The authors' S2 text code takes the gradient with respect to p = softmax(ŷ + η) and
steps from p. This project does the same; results of a text EBT that differentiated with respect to
the logits and stepped from them are not reused.

### 13.2 Step-index token

Cited in sections 3.1, 3.3 and 11. The paper says that S2 models perform all steps on a single
landscape (§I.3). The authors' S2 model is `EBTTimeConcat` with one learned embedding at sequence
position 0, so its energy has a step-index token. This project's text EBT has it; results of a text
EBT without the token are not reused.

### 13.3 Initialization of the text models

Cited in section 18.3. The authors' `init_whole_model_weights` uses Xavier-normal weights for the
linear layers, with the query, key and value maps initialized as separate D × D blocks, and N(0,
0.02²) for the token embedding. The step-index embedding is never re-initialized
(`model/ar_ebt_time_embed.py`, line 701), so it keeps PyTorch's default N(0, 1). Both text models
of this project use that scheme, with N(0, 1) for the step-index embedding. Results of text models
with Xavier-uniform weights for every linear layer and embedding, or with N(0, 0.02²) for the
step-index embedding, are not reused.

### 13.4 Feed-forward width of the text models

Cited in D11, section 18.3. §D.1.1 gives no feed-forward multiplier, which reads as a SwiGLU hidden
width of D. The authors' code uses 4D. This project uses 4D for both text models; results with a
hidden width of D are not reused.

## 14. Not confirmed

U1. Gradient path under S2 truncation. Resolved: confirmed by `tests/test_truncation.py`. Under
truncation the earlier steps reach no energy parameter; they reach only the parameters of the
post-step transform (the `norm_pred` RMSNorm), and would reach α if it were learnable, which S2
does not allow. Details in section 6.2.

U2. Replay buffer settings behind the paper's results. The code defaults are capacity 192 and
fraction 0.5, and the S2 script does not override them. The paper does not state the values.

U3. Which step sizes produced the reported text results. See D8: tables and scripts differ by up to
a factor of 1000.

U4. Number of thinking steps behind the image results.
- The S1 image script trains with one step.
- The image inference script uses two steps.
- §D.3 states that the best out-of-distribution results came from applying the model three times
  recursively to its own output. The step count of each application is not stated.

U5. Settings behind the text thinking figures (Figures 6 and 7): step counts, number of samples and
inference noise. The text inference script uses two steps and inference noise 1. The paper does not
tie these to a figure.

U6. Equivalence of the two causal attention implementations. §C.3 and §C.4 describe them as
computing the same attention pattern. Resolved for this implementation: both layouts give the
same energies and first- and second-order gradients (section 18.3).

U7. Cost estimate. The F + B + B per-step cost of §D.5 is the authors' approximation. v1.0 counts
passes (section 6.3); v1.1 counts FLOPs (section 22).

## 15. Name mapping

This project uses its own configuration names, defined as dataclasses in `src/equipoise/config.py`.
The tables map them to the authors' flags.

Implemented:

| This project | Upstream flag | Meaning |
|---|---|---|
| `ThinkingConfig.mode` = `s1` / `s2` / `full` | `no_mcmc_detach`, `truncate_mcmc` | training mode, section 6.2 |
| `ThinkingConfig.steps_min`, `steps_max` | `randomize_mcmc_num_steps_min` (k_min), `randomize_mcmc_num_steps` (R), `mcmc_num_steps` | training step count, section 8.2 |
| `ThinkingConfig.step_size` | `mcmc_step_size` | α |
| `ThinkingConfig.step_size_learnable` | `mcmc_step_size_learnable` | learnable α, section 10 |
| `ThinkingConfig.step_size_jitter` | `randomize_mcmc_step_size_scale` | r in section 8.1 |
| `ThinkingConfig.energy_scaled_step` | `scale_alpha_with_energy` | step size α · exp(E / T), section 10 |
| constant `ENERGY_SCALE_TEMPERATURE = 9` in `src/equipoise/energy/step_size.py` | `scale_alpha_with_energy_temp` | T; no upstream script changes the default 9 |
| `ThinkingConfig.langevin_std` | `langevin_dynamics_noise` | σ in section 7 |
| `InferenceConfig.steps` | `infer_ebt_num_steps` | thinking steps at inference |
| `InferenceConfig.samples` | `infer_generated_samples` | M in best-of-M; kept in the result schema only and unused by the code, since best-of-M was removed from the thinking loop in v1.1 |
| `InferenceConfig.langevin_std` | `infer_langevin_dynamics_noise` | inference noise |
| `ReplayConfig.capacity`, `ReplayConfig.fraction` | `mcmc_replay_buffer_size`, `mcmc_replay_buffer_sample_bs_percent` | section 9 |
| `TrainingConfig.learning_rate` | `peak_learning_rate` | base learning rate |
| `TrainingConfig.train_steps`, `warmup_steps` | `max_steps`, `warm_up_steps` | schedule length |
| `TrainingConfig.batch_size` | `batch_size_per_device` | batch size |
| `TrainingConfig.weight_decay` | `weight_decay` | AdamW weight decay, not applied to α |
| `TrainingConfig.min_lr_scale` | `min_lr_scale` | cosine decay to learning_rate / min_lr_scale |
| `TrainingConfig.gradient_clip` | `gradient_clip_val` | gradient-norm clip |
| `TrainingConfig.step_size_lr_multiplier` | `mcmc_step_size_lr_multiplier` | learning rate of α relative to the base rate |
| `ObjectiveConfig.reconstruction_weight` | `reconstruction_coeff` | weight of the trajectory loss |
| `ObjectiveConfig.contrastive_weight` | `contrastive_loss_coeff` (with `contrastive_loss`) | weight of the contrastive loss, section 16.4 |
| `ObjectiveConfig.energy_regularization_weight` | none: not in the upstream code | λ of the energy-magnitude penalty, section 16.4 |
| `MLPConfig.activation` | none: the upstream MLPs are fixed | activation of the G2 MLPs, section 16.8 |
| `PatchTransformerConfig.patch` | `patch_size` | patch size, section 17.3 |
| `PatchTransformerConfig.dim`, `depth`, `heads` | `model_size` presets: `embedding_dim`, `num_transformer_blocks`, `multiheaded_attention_heads` (`model/model_utils.py`) | image model size, section 17.3 |
| `PatchTransformerConfig.mlp_ratio` | `ffn_dim_multiplier` | block MLP width relative to `dim` |
| `DIFFUSION_STEPS`, `NOISE_LEVEL` in the image task | `diffusion_steps`, `denoise_images_noise_level` | noise schedule, section 17.2 |

Step count. With one landscape (section 11), the upstream training step count is drawn from
{k_min, …, R + 1}, with k_min = 1 when `randomize_mcmc_num_steps_min` is unset (section 8.2).
So `steps_min` = k_min and `steps_max` = R + 1. Without step-count randomization (R = 0),
`steps_min` = `steps_max` = `mcmc_num_steps`. Examples:

| Upstream configuration | Upstream flags | `steps_min`, `steps_max` |
|---|---|---|
| text S2, `ebt_s2.sh` | k_min = 2, R = 3 | 2, 4, so k ∈ {2, 3, 4} |
| images S2, `ebt_s2.sh` | k_min = 2, R = 2 | 2, 3 |
| text S1, `ebt_s1.sh` | `mcmc_num_steps` 2, R = 0 | 2, 2 |

Implemented in the task code rather than as configuration fields:

| This project | Upstream flag | Meaning |
|---|---|---|
| `text_lm.initial_logits` (scale 1); `regression.initial_candidates` (`init_std`) | `gaussian_random_noise_scaling` | scale of the random initial candidates: 1 for text, the default of the code; the regression task derives its scale from the data (section 16.2) |
| `EnergyModel.transform_candidate`, softmax in `TextEnergy` | `normalize_initial_condition` | softmax of the noisy logits; the thinking variable (section 4.1) |
| `EnergyModel.after_step`, `TextEnergy.norm_pred` | `norm_pred` | RMSNorm over the vocabulary after each step (section 4.1) |
| `FFN_MULTIPLIER = 4` in `src/equipoise/config.py` | `ffn_dim_multiplier` | SwiGLU hidden width of the text models (D11) |

## 16. Regression task (question G2)

This task has no counterpart in the paper. It tests whether an EBT can represent an input with
several correct answers (questions.md, G2). Implementation: `src/equipoise/tasks/regression.py`,
`src/equipoise/models/mlp.py`, `src/equipoise/experiments/regression_g2.py`.

### 16.1 Data

- x sampled uniformly in [0.25, 4) and y = s·√x, where s = +1 or −1 with probability ½ each,
  drawn independently of x and of everything else.
- The range keeps x away from 0, where the two branches meet. At x = 0.25 the branches are 1.0
  apart.
- Splits for the full tier: 8 192 training, 2 048 validation and 4 096 test examples. The fast tier
  uses 512, 256 and 256.
- An out-of-distribution split with x sampled uniformly in [4, 9) is generated for question G5
  (section 20) and not evaluated for G2.
- Every split comes from its own generator derived from one data seed (0). The data are the same
  for every model and every training seed. Confidence intervals over seeds therefore cover
  training randomness (initialization, batch order, initial candidates and thinking noise), not
  data sampling.

### 16.2 Candidate and models

- The candidate ŷ is a real number, updated as in section 5.1 with no candidate transform.
- Initial candidate: ŷ_0 ~ N(0, s²), with s the standard deviation of the training targets
  (1.46 for the full-tier data). ŷ_0 is independent of y. The authors' scale of 1 applies to
  logits (section 4.1); here the scale is matched to the targets instead.
- Energy: `MLPEnergy`, E(x, ŷ) = MLP([x; ŷ]) with hidden layers of widths (64, 64), SiLU, and
  a bias-free scalar output (section 3.1). Trainable parameters: (2·64 + 64) + (64·64 + 64) + 64
  = 4416. α is fixed in S2 and not counted.
- Baseline: `MLPRegressor`, ŷ = MLP(x), with hidden layers of widths (65, 64), SiLU, and an
  output bias. Trainable parameters: (65 + 65) + (65·64 + 64) + (64 + 1) = 4419, within 0.1% of
  the energy. The first layer is one unit wider because the regressor has one input less.
- SiLU instead of ReLU. With ReLU the energy is piecewise linear in ŷ, so its second derivative
  with respect to ŷ is zero almost everywhere. The mixed derivative ∂(∇_ŷ E)/∂θ that S2 trains
  through does not vanish, so S2 would still train. The curvature in ŷ, however, matters when
  the loss is backpropagated through several steps (S1, full unroll). SiLU gives an energy that
  is smooth in ŷ.

### 16.3 Models compared

| Model | Name in results | Training objective |
|---|---|---|
| (a) | `regressor` | MSE of ŷ = MLP(x) |
| (b) | `ebt_mse` | S2 thinking (section 6.2), MSE of the final candidate; the paper's objective (§3.2) |
| (c1) | `ebt_contrastive` | S2 thinking, contrastive loss alone (`reconstruction_weight` 0, `contrastive_weight` 1) |
| (c2) | `ebt_combined` | S2 thinking, MSE of the final candidate plus `contrastive_weight` × contrastive loss |
| (c3) | `ebt_regularized` | S2 thinking, contrastive loss plus λ · mean(E_real² + E_fake²) (`energy_regularization_weight` λ); section 16.4 |
| (a2) | `mdn` | mixture density network, negative log-likelihood; outside the EBT paper, section 16.8 |
| (c4) | `ibc` | implicit behavioural cloning energy, InfoNCE; outside the EBT paper, section 16.8 |
| (c5) | `ired` | IRED energy over 10 landscapes, denoising plus contrastive loss; outside the EBT paper, section 16.8 |

### 16.4 Contrastive loss

Upstream form (`model/nlp/ebt.py: EBT_NLP.calculate_contrastive_loss`, lines 272–319):

- The real energy is the energy of the context with the true next token, given as a one-hot
  distribution, on the last energy landscape.
- The fake energy is the last entry of the per-step energies: the energy at the input of the
  final thinking step, with its graph.
- The loss is the cross-entropy of the logits (−E_real, −E_fake) with the real sample as the
  correct class, averaged over non-padding positions.
- The total loss is `reconstruction_coeff` × reconstruction loss + `contrastive_loss_coeff` ×
  contrastive loss.
- The flag that enables it cites IRED ([IRED]) as the source of the idea
  (`train_model.py`, `--contrastive_loss`). The help text of its coefficient (default 0.0005)
  reads "coefficient for contrastive loss, didnt work well not used"
  (`train_model.py`, `--contrastive_loss_coeff`). The paper reports no experiment with it.

This project (`src/equipoise/energy/contrastive.py: contrastive_loss`,
`src/equipoise/training/objectives.py: EBTObjective`):

- A cross-entropy over two logits with the first as the correct class equals
  softplus(E_real − E_fake). The loss is therefore L_c = mean over the batch of
  softplus(E(x, y) − E(x, ŷ_{k−1} + η_{k−1})).
- E(x, y) is evaluated at the true target y, which replaces the one-hot true token.
- The fake energy is `Trajectory.energies[-1]`, the energy at the input of the final step. In
  training it keeps its graph, because the final step always keeps a second-order graph
  (section 6.2).
- The total loss is `reconstruction_weight` × trajectory loss + `contrastive_weight` × L_c
  (`ObjectiveConfig`).
- The loss lowers the energy at the data, which lies on both branches, and raises it where the
  model's own thinking arrives.

Energy-magnitude penalty, model (c3). This is a deviation from the EBT paper and its code,
neither of which uses it.

- Why it was added: (c1) diverged. (c3) was added on 19 November 2026, after the first G2 results
  of (a), (b), (c1) and (c2) had been seen ([changelog](../CHANGELOG.md#v10)). In the full-tier
  search, every one of the 18 (c1) configurations ended with predictions far from the data. The
  mean |ŷ_final − ŷ_0| on validation data was 12–23 at α = 0.1 and 57–80 at α = 1. Over 5 seeds,
  the test MSE is 7637.797 ± 4416.252 (results/regression/g2/full/table.md), against the
  mean-predictor floor of 2.125.
- What its energy looks like: the seed-0 landscape (the energy grid of
  `ebt_contrastive-seed0.json`) has wells on the branches, with the column minima at a median
  |ŷ| of 1.45 (√x at mid-range). Its curvature at the minima, by second differences on the grid
  (step 0.05 in ŷ), has a median of about 870, while gradient descent is stable only for
  curvature below 2/α = 2.
- Explanation: softplus(E_real − E_fake) keeps falling as the energy gap grows. Nothing bounds
  the energy scale, so the gradients grow until a step of fixed size overshoots the wells.
- The remedy: Du and Mordatch [Du-Mordatch], section 3.3 and Algorithm 1, add α_L2 · (E(x⁺)² +
  E(x⁻)²) to the training objective. They report that without it the energies "would fluctuate to
  numerically unstable values" while their difference was preserved. Model (c3) adds λ ·
  mean(E_real² + E_fake²) to L_c (`src/equipoise/energy/contrastive.py: energy_magnitude`). The
  penalty has the same form as the paper's; λ plays the role of their α_L2, renamed to avoid a clash
  with the step size.
- Differences from Du and Mordatch:
  - their contrastive term is the difference E(x⁺) − E(x⁻), where (c3) keeps the upstream
    softplus;
  - they also apply spectral normalization to the energy network, which (c3) does not;
  - their negatives come from Langevin dynamics with gradients stopped, where (c3) takes the
    energy at the input of the final thinking step, as in (c1).

### 16.5 Derivation: what the MSE objective can learn

Derivation, not a measured result.

Conditional mean. Let f(x, ŷ_0, η) be the final candidate, for any energy, step size and number
of steps, where η collects the thinking noise. The MSE objective is E[(f(x, ŷ_0, η) − y)²]. For
fixed (x, ŷ_0, η), the value of f that minimizes E[(f − y)² | x, ŷ_0, η] is the conditional mean
E[y | x, ŷ_0, η]. The sign s is independent of (x, ŷ_0, η), so this mean equals E[y | x] =
E[s]·√x = 0. A model that minimizes the MSE objective therefore predicts 0 for every x and every
initial candidate, exactly as an MSE regressor does.

The derivation constrains only where the thinking steps end. That the energy of such a model has
a single minimum near 0, rather than wells on the branches, is a hypothesis (questions.md, G2).

Mean-predictor floor. Predicting 0 has mean squared error E[y²] = E[s²·x] = E[x] = (0.25 + 4)/2 =
2.125 for x uniform in [0.25, 4). A model that learned the conditional mean reaches this value. No
predictor can do better on average, because any other value f has
E[(f − y)² | x] = f² + x ≥ x.

Only an objective that shapes the energy around the data, such as the contrastive loss in
section 16.4, can make thinking end on a branch.

### 16.6 Hyperparameter rule

Written before any G2 measurement and applied as written (`regression_g2.py: search_space`,
`selection_objective`).

Fixed at the authors' values:

- AdamW with β = (0.9, 0.999), weight decay 0.01, gradient-norm clip 1, linear warm-up followed
  by cosine decay to the learning rate / 10 (Table D.2);
- mode S2 (section 11) with `steps_min` 2 and `steps_max` 4, the text S2 range {2, 3, 4}
  (section 15, D9);
- step-size jitter r = 2 (Table D.4);
- replay capacity 192 and fraction 0.5 (code defaults, U2);
- inference with 4 steps, which is R + 1, the count the upstream code evaluates with
  (section 8.2), and inference noise 0 (section 7).

Fixed with a deviation from the authors, each with its reason:

- Energy-scaled step size off: upstream implements it for text only (section 10).
- Initial-candidate scale s = standard deviation of the training targets (section 16.2).
- Full tier: batch size 256, 20 000 training steps and 1000 warm-up steps. Upstream warms up for
  1e4 of 1e6 steps; this run is 50 times shorter, and the search must fit on one machine.
- Fast tier: batch size 64, 200 steps, 20 warm-up steps. It exists for tests and CI only.

Tuned on validation data. α, σ and the learning rate depend on the scale of the candidate and
of the energy. The upstream values (α = 0.5 or 5, σ = 3) were set for logits, so they do not
transfer.

| Model | Grid | Configurations |
|---|---|---|
| (a) | learning rate ∈ {1e-3, 3e-3, 1e-2} | 3 |
| (b), (c1) | learning rate ∈ {1e-3, 3e-3} × α ∈ {0.1, 0.3, 1.0} × σ ∈ {0, 0.1, 0.3} | 18 each |
| (c2) | the (b) grid × `contrastive_weight` ∈ {0.0005, 0.05, 1}, where 0.0005 is the upstream default | 54 |
| (c3) | the (b) grid × λ ∈ {0.01, 0.1, 1} | 54 |

The (c3) row was added before any (c3) measurement (section 16.4). The search for (c3) would have
been cut to λ = 0.1 alone (18 configurations) had it been projected to exceed 3 hours. The (c1) run
times, observed but not recorded in a file of this repository, projected less than 3 hours for 54
configurations, so the full grid is used.

Procedure:

1. Every configuration is trained once with the search seed 100, which is not among the
   reported seeds 0–4.
2. Each model is selected by its own training objective on the validation split, evaluated on
   the inference trajectory:
   - (a) and (b): MSE;
   - (c1): the contrastive loss, with the energy at the input of the final inference step as
     the fake energy;
   - (c2): MSE + `contrastive_weight` × contrastive loss;
   - (c3): contrastive loss + λ · mean(E_real² + E_fake²), with the same fake energy as (c1).
3. No G2 metric is used for selection. Selecting on the reported metric would be selection on
   the outcome. It could also favour an EBT whose thinking barely moves from its random initial
   candidate, because a random candidate lies closer to a branch on average than 0 does.
4. The chosen configuration is trained with seeds 0–4 and evaluated on the test split, which no
   earlier step uses.
5. `results/regression/g2/full/search.json` records every configuration tried, the number used
   for selection, the name of that number, and the G2 validation metrics, for information only.

Ties. The rule that was applied to the selections above, read from the code that made them
(Python's `min` over the configurations in grid order), and the rule for every selection in
this project (`src/equipoise/experiments/runner.py: choose`):

- the selection values are compared exactly, as the floats that were computed, with no
  rounding;
- among exactly equal values, the first configuration in grid order is chosen. Grid order is
  the order of the table above, read as nested loops with the learning rate outermost, then α,
  then σ, then the last column;
- an undefined value ranks after every defined value. A value is undefined if it is NaN or
  infinite, or if the run stopped because the thinking gradient became non-finite. The search
  then goes on; the configuration is recorded with selection value null and the reason in
  `selection_value_undefined`.

Seeds. Every random source of a run has its own seed, from one function per experiment
(`runtime/seeding.py: run_seeds` over the experiment's `RUN_SOURCES`, and `run_seed`). Source number
i of run seed s (s from 0 to 999) gets 1 000 000 + 1000 i + s. The sources, in order: torch's global
generator (parameter initialization), batch order, thinking noise and the training randomness of
each objective, replay sampling, evaluation (initial candidates and DFO samples) and the
mixture-density readout. The fixed seeds lie below 1 000 000 and are kept unchanged: the data splits
use seeds 0 to 3 (section 16.1), and the selection counter-examples use 20 000. Across the data
seeds, the fixed seed, the search seed 100 and the final seeds 0–4, no two sources share a seed
(`tests/test_seeds.py`). Each result file records its seeds in `config.run_seeds`. The evaluations
on saved checkpoints of section 19 use their own range: source number i of the checkpoint of run s
gets 2 000 000 + 1000 i + s, above every training and fixed seed (`inference_g3_g4.py:
evaluation_seeds`, `tests/test_inference_g3_g4.py`).

The final runs of all eight models use these seeds. The search uses the seeds of the scheme of
the code it was run with, with s = 100: global generator 100, batch order 200, thinking noise
201, replay sampling 202, evaluation 10 100 and readout 30 100. These seeds do not coincide with
the data seeds or the counter-example seed. Because the search was run with code of another
fingerprint, its files are reused as stale files, and every final result lists them in
`code.reused_stale_files`. Under the scheme of the search, final runs share seeds: the global
generator is seeded with s, the replay seed 2s + 2 equals the batch seed of run s + 1, and runs 0
and 1 use the data seeds 0 to 3 for batch order and noise; final runs under that scheme are not
reused.

Checkpoints. Every final run saves its trained parameters to
`checkpoints/regression_g2/<tier>/<model>-seed<s>.pt` by default (not in the repository; the
directory follows `--output` and `--checkpoints`, reproducing.md): the state of
the trained module, which for an EBT includes the thinking loop and its α, together with the
code fingerprint and the run's model, tier, seed and config (`checkpoints.py`).
`regression_g2.py: restore` rebuilds the model from that config and loads the parameters. A
reloaded model gives the same predictions on the CPU as the trained one
(`tests/test_checkpoints.py`).

Code fingerprint. Every search entry, every model's choice in search.json and every result
file records the SHA-256 of the source files that compute it (`fingerprint.py`): the
experiment's module and every `equipoise` module it imports, directly or indirectly, with the
`__init__.py` of each package on the way. One file is left out of every fingerprint:
`version.py`, which holds the code version, so that raising the version with a release makes no
result stale. A search records the current fingerprint only for the
models it searches. An entry or a choice with another fingerprint or none is stale, including
an entry that exists only in a search.json `tried` list. The runner stops before any work if
the stage would use a stale entry or choice, and lists them. With `--reuse-stale` it goes on and
records the reuse: the search stage in `reused_stale_files` of search.json; the final stage in
`code.reused_stale_files` of each per-seed result file, with the stale entries and choice of that
file's model (an entry or choice held only in search.json is listed as
`search.json#models/<model>/tried/<configuration>` or `search.json#models/<model>/chosen`); G3,
G4 and G5 in `reused_stale_files` of their summary.json. The
v1.0 final runs (`--stage final`) record the reused files there only; no committed search.json
lists them.

No two values in the existing search were exactly equal. The closest pair was in (c3):
0.0906060717 (chosen: learning rate 3e-3, α 1, σ 0.1, λ 0.01) and 0.0906061608 (σ 0, otherwise
the same), a difference of 9e-8. Six (c3) configurations lie within 1e-4 of the chosen value,
with validation r from 0.81 to 2.87 (search.json). Differences this small decided which (c3)
configuration the results describe. It is reported, not changed: the selections were not
rerun.

### 16.7 Metrics

Computed on the test split (`regression.py: regression_metrics`):

- Normalized branch distance r = min(|ŷ − √x|, |ŷ + √x|) / √x, reported as its mean. r = 0 on
  a branch, r = 1 at the conditional mean 0.
- Fraction on a branch: r ≤ 0.1, i.e. within 5% of the branch separation 2√x.
- Branch split: the fraction of predictions above 0.
- For an EBT, dependence on the initial candidate: P(sign ŷ_final = sign ŷ_0). 0.5 means the
  branch is independent of ŷ_0.
- For an EBT, mean |ŷ_final − ŷ_0|, which shows whether thinking moves the candidate.
- Test MSE, compared with the mean-predictor floor 2.125 (section 16.5) and with the split's
  own mean of y².

Diagnostic for the contrastive EBTs, on seed 0: the mean |∂E/∂ŷ| over the test split, at the
targets (on the branches) and at ŷ = 0, together with α
(`regression.py: energy_gradient_magnitude`). α times this value is the size of one thinking
step at those points, which can be compared with the branch separation 2√x.

Each metric is reported as the mean over the 5 seeds with a 95% t-interval
(`src/equipoise/statistics/seeds.py`).

Figures (seed 0; [reproducing.md, Figures](reproducing.md#figures)):
`results/regression/g2/full/predictions.png`, the test data and the predictions of every model;
`energy_ebt_mse.png`, `energy_ebt_contrastive.png`, `energy_ebt_combined.png` and
`energy_ebt_regularized.png` in the same directory, E(x, ŷ) minus its minimum over ŷ for (b),
(c1), (c2) and (c3).

### 16.8 Models from outside the EBT paper: (a2), (c4) and (c5)

Three further models answer G2 with the methods of their own sources. None of them is part of the
EBT paper or its code. They were added to G2 on 19 November 2026, together with (c3), so that G2
compares the main ways of obtaining multimodal predictions rather than the EBT against one
regressor ([changelog](../CHANGELOG.md#v10)). Each is
implemented from its paper and, where named, its code, both read for this project and described
here in our own words; no code is copied.

Common rules, the same as for models (a) to (c3):

- the data, splits, seeds and metrics of sections 16.1 and 16.7;
- about 4416 trainable parameters;
- the common training budget: 20 000 steps, batch size 256, AdamW with β = (0.9, 0.999) and
  weight decay 0.01, gradient-norm clip 1, 1000 warm-up steps and cosine decay to the learning
  rate / 10, with the learning rate searched. Each source's own batch size and schedule are
  listed below as deviations. The common budget keeps data and compute equal across the G2
  models;
- selection by each model's own training objective on validation data, with the tie rule of
  section 16.6, search seed 100, reported seeds 0–4.

#### (a2) Mixture density network

Source: [Bishop], section 3 (`src/equipoise/models/mdn.py`).

- The network maps x to the parameters of a mixture of m Gaussian kernels in y:
  p(y | x) = Σ_i α_i(x) φ_i(y | x) (Bishop's eq. 22 and 23). The mixing coefficients are a
  softmax of m outputs (eq. 25), the widths σ_i the exponential of m outputs (eq. 26), and the
  centres μ_i are m outputs directly (eq. 27).
- Loss: the negative log-likelihood −ln Σ_i α_i φ_i(y | x), averaged over the batch (eq. 28
  and 29).
- Readouts. Primary, used in the G2 table: the centre of the kernel with the largest α_i, the
  "most probable branch" (eq. 49). Bishop recommends it for multi-valued mappings with a finite
  number of distinct branches. Also reported: the centre of the kernel with the largest
  α_i / σ_i (eq. 48, with c = 1), and the centre of a kernel drawn with probability α_i, which
  shows whether both branches carry weight.
- Network: tanh hidden layers, as in Bishop. The hidden widths depend on m so that the
  parameter count stays at the budget: m = 2: (49, 77), 4416 parameters; m = 5: (71, 49), 4420;
  m = 10: (47, 55), 4414.
- Deviations from the source: two hidden layers instead of Bishop's one, to match the other G2
  models; AdamW with the common schedule instead of BFGS.
- Number of kernels: Bishop uses "the minimum number needed" for the branches and calls the
  choice part of model-order selection (sections 5 and 7). Here m ∈ {2, 5, 10} is searched: 2
  is the minimum for two branches and 10 is the number IBC used for its MDN baseline.
- Selection objective: validation negative log-likelihood.
- P(sign ŷ = sign ŷ_0) and mean |ŷ − ŷ_0| are undefined: the model has no initial candidate.
- Plot: −ln p(y | x) on the grid of the energy plots.
- Inference cost: one forward pass per example.

#### (c4) Implicit behavioural cloning energy

Source: [IBC] and the authors' code `google-research/ibc` (Apache-2.0)
(`src/equipoise/energy/contrastive.py: info_nce`,
`src/equipoise/training/objectives.py: InfoNCEObjective`, `src/equipoise/inference/dfo.py`).

- Loss (§2): InfoNCE. For each example, N counter-examples ỹ_j are drawn, and the loss is
  −log(e^{−E(x, y)} / (e^{−E(x, y)} + Σ_j e^{−E(x, ỹ_j)})), the cross-entropy of the logits −E
  with the true sample as the correct class (the code's `ibc/losses/ebm_loss.py: info_nce`,
  temperature 1). With N = 1 this equals the contrastive loss of section 16.4.
- Counter-examples: uniform in [y_min, y_max] (Appendix B.1). The code's configuration for
  derivative-free inference widens the bounds of the training targets by 5% of their range on
  each side (`uniform_boundary_buffer` 0.05); this project does the same. N = 256, the code's
  default.
- Inputs and targets are standardized to zero mean and unit variance with training-split
  statistics (Appendix B.1). Predictions are mapped back to the original units before the
  metrics are computed.
- Inference: Algorithm 1, the derivative-free optimizer, with 16 384 samples, 3 iterations,
  σ_init = 0.33 and shrink factor K = 0.5 (Appendix B.1). Candidates start uniform in the
  bounds. At every iteration but the last they are resampled with replacement in proportion to
  softmax(−E), perturbed by N(0, σ²), clipped to the bounds, and σ is multiplied by K. The
  candidate with the highest probability at the last iteration is returned. Gradient-based
  thinking is not used for this model; the paper's section 3 experiments on multi-valued
  functions also use this optimizer.
- Disagreement between the paper and the code, resolved in favour of the paper:
  `src/equipoise/inference/dfo.py` follows Algorithm 1 in pairing the probabilities p̃ with the
  samples on which they were computed, and returns the sample with the highest p̃ of the last
  iteration. In the code (`ibc/agents/mcmc.py: iterative_dfo`) every iteration computes the
  probabilities on its input samples and then resamples, the last iteration included; the
  function returns the probabilities of the previous set together with the resampled set, and
  `ibc/agents/ibc_policy.py` pairs them in one categorical distribution, so each probability
  belongs to a different sample than the one it is attached to. (With Langevin refinement
  after the optimizer, the code recomputes the probabilities on the final samples; this
  project does not use that refinement.)
- Network: ReLU, as in the paper's 1-D experiments (an MLP 2:512:512 there); here widths
  (64, 64), 4416 parameters. ReLU makes the energy piecewise linear in y, which does not matter
  to an optimizer that uses no gradients.
- Deviations from the source: batch size 256 instead of 512, AdamW with the common schedule
  instead of Adam with an exponential decay of 0.99 every 100 steps, 20 000 instead of 5000
  training steps (section 3 of the paper), smaller network.
- Selection objective: the InfoNCE loss on the validation split with one fixed set of
  counter-examples (seed 20 000), the same for every configuration.
- P(sign ŷ = sign ŷ_0) and mean |ŷ − ŷ_0| are undefined: the optimizer starts from uniform
  samples, not from one candidate.
- Plots: the energy landscape, in the original units, and the gradient diagnostic of section
  16.7 with no step size, since the model takes no gradient steps.
- Cost per example: training, N + 1 = 257 forward and 257 backward passes; inference,
  3 × 16 384 = 49 152 forward passes.

#### (c5) IRED

Source: [IRED] and the authors' code `yilundu/ired_code_release`
(MIT License), files `models.py` and `diffusion_lib/denoising_diffusion_pytorch_1d.py`
(`src/equipoise/models/ired.py`, `src/equipoise/training/ired.py`,
`src/equipoise/inference/annealed.py`).

Landscapes. The energy is conditioned on a landscape index k = 0, …, K − 1 with K = 10
(footnote 2 of the paper). Landscape k models the targets noised as √ᾱ_k y + √(1 − ᾱ_k) ε
(Eq. 4). ᾱ follows the cosine schedule with offset s = 0.008 (the code's
`cosine_beta_schedule`). Measured values, k = 0 to 9: 0.9721, 0.8987, 0.7869, 0.6475, 0.4938,
0.3408, 0.2031, 0.0940, 0.0241 and about 0. The gradient step size on landscape k is
λ_k = β_k / √(1 − ᾱ_k) (the code's `opt_step_size`), from 0.167 at k = 0 to 0.999 at k = 9.

Energy (the code's `models.py: EBM`): three swish layers on [x, y]. The index k enters through
a sinusoidal embedding followed by a small MLP, which gives a gain and a bias for layers 2 and
3 (h ← swish(W h · (1 + gain) + bias)). The energy is the squared norm of a final linear map,
‖fc4(h)‖². The code uses width 512 and embedding sizes 128; here width 37 and embedding sizes
8 and 8 give 4437 trainable parameters, 0.5% above the 4416 of the EBT energy. The index is
passed as a last context column, [x, k], so the energy contract of section 3 is unchanged.

Standardization. x and y are standardized to zero mean and unit variance with training-split
statistics, as for (c4). The code clamps predicted clean values to ±2 for continuous tasks; on
the full-tier training split the standard deviation of y is 1.4565 and |y| ≤ 2, so the
standardized targets satisfy |y| ≤ 1.38 and the clamp contains them. Predictions are mapped
back to the original units before the metrics are computed.

Training loss (the code's `p_losses`, continuous branch; Eq. 5 and §3.3 of the paper). For each
example a landscape k is drawn uniformly. With ε, ε' ~ N(0, 1):

1. Denoising: ‖∇_y E(x, √ᾱ_k y + √(1 − ᾱ_k) ε; k) − ε‖², the gradient of the energy
   supervised as the noise. Its parameter gradient is second order.
2. Negative: start from √ᾱ_k y + √(1 − ᾱ_k) · 3ε', take 2 accept-only-lower gradient steps
   (below) on landscape k without a graph, divide by √ᾱ_k, clamp to ±2 and noise again with
   the same ε'.
3. Contrastive: the two-class cross-entropy between the positive √ᾱ_k y + √(1 − ᾱ_k) ε' and
   the negative, with the positive as the correct class, i.e. softplus(E⁺ − E⁻). The paper
   states that both use "the same sampled noise value".
4. Total: denoising + 0.5 · contrastive (the code's `loss_scale` for continuous tasks).

Accept-only-lower step (the code's `opt_step`): ŷ' = ŷ − λ ∇_y E(x, ŷ; k), clamped to
±2√ᾱ_k; ŷ' replaces ŷ only where E(x, ŷ'; k) ≤ E(x, ŷ; k). In the code, the factor that
multiplies the step is 1 for the first step and is then overwritten by the continuous clamp
factor 2, so every later step on the same landscape uses 2λ_k. This project does the same
(`annealed.py: LATER_STEP_FACTOR`). Every step is one call of `ThinkingLoop.infer` with one
step and a fixed α; the clamp and the acceptance test are applied outside the loop, which is
not changed.

Inference (the code's `p_sample_loop`, which produced the paper's results). Start from
ŷ ~ N(0, 1) in standardized units. For k from 9 down to 0:

1. Jump: predict the clean value ŷ_0 = (ŷ − √(1 − ᾱ_k) ∇_y E(x, ŷ; k)) / √ᾱ_k (the gradient
   read as the predicted noise), clamp it to ±2 and set ŷ = √ᾱ_k ŷ_0. This is one thinking
   step with α = √(1 − ᾱ_k) followed by a rescaling.
2. Descend: 5 accept-only-lower steps on landscape k.
3. Clamp ŷ to ±2√ᾱ_k and, unless k = 0, rescale it to the next landscape:
   ŷ ← ŷ · √ᾱ_{k−1} / √ᾱ_k.

The prediction is ŷ after landscape 0. Like the code, it is not divided by √ᾱ_0 = 0.986.

Disagreement between paper and code. Algorithm 2 of the paper has no jump step and no clamps;
it takes gradient steps with acceptance on each landscape and rescales between landscapes. The
code adds the jump of step 1 and the clamps. This project follows the code.

Deviations from the code:

- The clamp bound of the training negatives is computed for each example's own landscape. The
  code takes the bound of the first example of the batch for all examples.
- No exponential moving average of the weights. The code evaluates an averaged copy of the
  model; this project evaluates the trained weights, as for every other G2 model.
- The common training budget instead of the code's batch size 2048 and Adam at learning rate
  1e-4 (about 50 000 iterations according to the paper's appendix).

Selection objective: the IRED training loss on the validation split, with one fixed draw of
landscapes and noise (seed 20 000), the same for every configuration.

Metrics: all G2 metrics, including P(sign ŷ = sign ŷ_0) and mean |ŷ − ŷ_0|, with ŷ_0 the
initial sample mapped to the original units. Plots: the energy landscape on k = 0 and on k = 9,
in the original units. Gradient diagnostic on k = 0, in the original units of y, with step size
σ_y² λ_0: one step of λ_0 in standardized units moves y by σ_y² λ_0 |∂E/∂y|.

Cost per example: training, 7 forward, 5 first-order backward and 1 second-order pass;
inference, 110 forward and 60 backward passes (per landscape 1 + 2 · 5 forward and 1 + 5
backward).

#### Hyperparameter rule for (a2), (c4) and (c5)

Written before any full-tier measurement of these models.

| Model | Grid | Configurations | Fixed at the source's values |
|---|---|---|---|
| (a2) | learning rate ∈ {1e-3, 3e-3, 1e-2} × m ∈ {2, 5, 10} | 9 | tanh |
| (c4) | learning rate ∈ {3e-4, 1e-3, 3e-3} | 3 | N = 256, 5% bound buffer, DFO settings, ReLU |
| (c5) | learning rate ∈ {1e-4, 3e-4, 1e-3} | 3 | K = 10, 5 descent steps, 2 negative steps, weight 0.5, clamp 2 |

Grid order for ties: learning rate outermost, then m.

#### Measured: one branch for each x

(a2), (c4) and (c5) place their test predictions on a branch: the fraction with r ≤ 0.1 is
1.000 on every seed. Each returns one prediction per x, and that prediction lies on a single
branch. For (a2), readout eq. 49, it is the centre of the kernel with the largest α_i, a function
of x alone. The fraction on the positive branch per seed, and the x at which (a2) changes branch on
seed 0, are in [questions.md, G2](questions.md#g2-why-use-an-energy).

Both-branch coverage, measured on the final checkpoints (question G4, section 19.4;
`results/regression/g3_g4/full/summary.json`): the fraction of the 4 096 test x whose first N
candidates include one with r ≤ 0.1 on each branch, mean over seeds 0–4 ± half-width of the 95%
t-interval:

| Model | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 |
|---|---|---|---|---|---|---|
| (b), (c2), (c3) | 0 | 0 | 0 | 0 | 0 | 0 |
| (c1) | 0 | 0 | 0 | 0.00005 ± 0.00014 | 0.00010 ± 0.00017 | 0.00029 ± 0.00040 |
| (c5) | 0 | 0.00020 ± 0.00054 | 0.00039 ± 0.00108 | 0.00088 ± 0.00244 | 0.00117 ± 0.00325 | 0.00122 ± 0.00339 |
| (c4) | 0 | 0.01313 ± 0.01066 | 0.02598 ± 0.01947 | 0.04102 ± 0.03087 | 0.06338 ± 0.04317 | 0.08813 ± 0.05304 |
| (a2) | 0 | 0.50186 ± 0.01338 | 0.87480 ± 0.00315 | 0.99355 ± 0.00108 | 0.99990 ± 0.00027 | 1 |

N = 1 is 0 by definition: one candidate cannot lie on both branches.

Figures (seed 0; [reproducing.md, Figures](reproducing.md#figures)):
`results/regression/g2/full/energy_ibc.png` for (c4), `energy_ired.png` and `energy_ired_k9.png`
for (c5) on landscapes k = 0 and k = 9, and `density_mdn.png`, −ln p(ŷ | x) for (a2).

## 17. Image denoising task (MNIST)

The image task of the paper (§4.3) at a size that runs on one machine. Implementation:
`src/equipoise/tasks/mnist.py`, `src/equipoise/models/patch_transformer.py`,
`src/equipoise/models/attention.py`, `src/equipoise/experiments/mnist_denoising.py`.

### 17.1 Data

- MNIST, from the original gzip-compressed IDX files (`train-images-idx3-ubyte.gz`,
  `t10k-images-idx3-ubyte.gz`), read without any image library. The files are not in the
  repository; `load_images` checks their SHA-256 (listed in `mnist.py`). Their MD5 checksums
  match those published with torchvision's MNIST dataset class. Expected location:
  `data/mnist/raw/`.
- Splits: 55 000 training and 5 000 validation images, from one fixed permutation (data seed 0)
  of the 60 000 official training images; the 10 000 official test images.
- One channel, 28 × 28 pixels. The paper's image experiments use three RGB channels (section
  4.2); nothing else in the method depends on the number of channels.
- Pixels are scaled to [−1, 1] by (p / 255 − 0.5) / 0.5, as the authors' data pipeline does
  (`base_model_trainer.py`, lines 105–111).

### 17.2 Noise

The variance-preserving DiT linear schedule of section 4.2: noise level f builds a schedule of
int(100 / f) timesteps with β from 1e-4 · 1000 / T to 2e-2 · 1000 / T, and the noisy image is
√ᾱ x + √(1 − ᾱ) ε with ᾱ the product of 1 − β over the first 100 steps
(`mnist.py: alpha_bar`, `add_noise`).

| Level | Timesteps | ᾱ | √ᾱ | √(1 − ᾱ) |
|---|---|---|---|---|
| 0.1, training and evaluation | 1000 | 0.89702 | 0.9471 | 0.3209 |
| 0.2, out of distribution (question G5, section 20) | 500 | 0.65972 | 0.8122 | 0.5833 |

Training draws fresh noise for every batch, as upstream does. Validation and test images are
noised once with fixed generators (seeds 40 000 and 40 001), so every model and seed sees the
same noisy images.

### 17.3 Models

Energy (`PatchEnergy`), following the authors' image EBT (section 3.2):

- convolutional patch embedding with patch size 4, giving 7 × 7 = 49 patches (the authors'
  128-pixel images with patch size 16 give 64);
- fixed 2-D sine-cosine positions, half of the channels for the column and half for the row;
- 4 blocks of width 128 with 4 attention heads. Each block applies attention and an MLP
  (hidden width 128, `mlp_ratio` 1 as in the authors' image scripts, GELU with the tanh
  approximation), each after a layer norm without affine parameters, modulated by shift,
  scale and residual-scale vectors computed from the condition vector (adaptive layer norm);
- one learned condition vector, the same for every image, initialized from N(0, 1) like the
  authors' one-entry embedding (`learned_adaln_condition`);
- a final modulated layer norm and a bias-free linear map to one scalar per patch; the energy
  is the mean over patches;
- initialization as upstream: Xavier-uniform weights and zero biases for the linear maps and
  the patch embedding, zero for every modulation layer and for the head. The initial energy is
  therefore zero for every image.

Trainable parameters: 828 032, plus the learnable α (828 033).

Attention is computed explicitly as softmax(QKᵀ / √d) V (`attention.py`). PyTorch's fused
attention has no second derivative on the CPU (measured on torch 2.15: "derivative for
aten::_scaled_dot_product_flash_attention_for_cpu_backward is not implemented"), and S1 training
differentiates the energy's gradient. The authors force the plain-math attention kernel for the
same reason. Measured before the runs: with explicit attention, second-order gradients on MPS
agree with the CPU within the float32 tolerances of `docs/numerics.md` for S1 (1 and 2 steps),
S2 and full unroll. The differences were observed but are not recorded in a file of this
repository.

Baseline (`PatchDenoiser`): the same backbone with a head that maps each patch to its 16 pixels,
with bias, reassembled into the image. It predicts the clean image from the noisy one in one
forward pass. Trainable parameters: 829 968, 0.23% more than the energy.

### 17.4 Thinking and training

Fixed at the authors' values for image denoising (`job_scripts/img/pretrain_denoising/ebt_s1.sh`,
`job_scripts/img/inference/ebt_denoising.sh`):

- mode S1 with 1 training step; 2 inference steps;
- thinking starts from the noisy image (section 4.2);
- learnable α in its own optimizer group, learning-rate multiplier 3 × the initial α
  (§I.2; the authors' 3000 and 9000);
- Smooth L1 loss with β = 1 between the denoised and the clean image;
- no Langevin noise, step-size jitter, random step count or replay buffer;
- AdamW with β = (0.9, 0.999), weight decay 0.01, gradient-norm clip 1, batch size 128, linear
  warm-up for 10% of training (upstream 1e4 of 1e5 steps), cosine decay to the learning
  rate / 10.

Changed for the size of this run: 10 000 training steps (1000 warm-up), and the model size of
section 17.3 instead of the paper's (Table D.1).

Deviation in the learning-rate schedule, found while checking the script after the runs had
started: the authors' script trains for 1e5 steps but sets the cosine schedule's length to 1e6
steps (`max_steps 100000`, `max_scheduling_steps 1000000`; `base_model_trainer.py`, line 354).
Their learning rate therefore ends training at about 98% of its peak. This project decays it to
the learning rate / 10 over its 1e4 steps, as for every other task.

The baseline uses the same optimizer, schedule, batch size, loss and noise.

### 17.5 Hyperparameter rule

Written before any full-tier measurement.

Transfer. The [−1, 1] pixel scale transfers. The energy is a mean over patches, so the gradient
per pixel has a similar scale for 49 and for 64 patches, which makes the authors' α = 3000 a
plausible start. That is weak evidence, so α is searched around it. The authors' learning rate
is set for a larger model and batch, so it is searched too.

| Model | Grid | Configurations |
|---|---|---|
| EBT | learning rate ∈ {1e-4, 3e-4, 1e-3} × initial α ∈ {300, 3000, 30 000} | 9 |
| Baseline | learning rate ∈ {1e-4, 3e-4, 1e-3} | 3 |

Extension. Both selections of this grid lay at its edge: the EBT at learning rate 1e-3 and
α = 30 000 (validation Smooth L1 0.004186), the baseline at learning rate 1e-3 (0.003702).
The grid was therefore extended once, at that edge only, with the same seed, training length
and rule, and the extension is part of the grid:

| Model | Added configurations, in grid order after the first grid |
|---|---|
| EBT | (learning rate, α) = (3e-3, 30 000), (3e-3, 100 000), (1e-3, 100 000) |
| Baseline | learning rate 3e-3 |

Measured validation Smooth L1 of the added configurations: EBT 0.003987, 0.004021 and
0.004153; baseline 0.003566. The selections after the extension are the EBT at learning rate
3e-3 and α = 30 000 (0.003987) and the baseline at learning rate 3e-3 (0.003566), and the
final runs use them. Both again lie at the edge of the extended grid (learning rate 3e-3).
The grid is not extended further: this is recorded as a limit of the search, and a higher
learning rate may give a lower validation loss for either model.

Procedure: as in section 16.6, including the tie rule (grid order: learning rate outermost, then
α, with the extension after the first grid). Each configuration is trained once with seed 100.
Each model is selected by its own objective, the Smooth L1 loss on the 5 000 noisy validation
images: for the EBT after the 2 inference steps that are reported, for the baseline after its
forward pass. The chosen configurations are trained with seeds 0–4 and evaluated on the test
split.

Validation curve: every 500 training steps, the validation Smooth L1 loss and PSNR after 2
inference steps (for the baseline, after its forward pass) are recorded. The results state
whether the curve was still falling at the end of training.

Seeds, checkpoints and fingerprint: as in section 16.6 (`runtime/seeding.py: run_seeds`). The
sources are the global generator (parameter initialization), batch order and training noise,
each with seed 1 000 000 + 1000 i + s for source number i. The fixed seeds are the split
permutation (0) and the noise of the validation and test images (40 000 and 40 001). The final
runs use these seeds. The search uses the seeds of the scheme of the code it was run with, with
s = 100 (global generator 100, batch 200, noise 201), and its files are reused as stale files and
listed in each result. Under the scheme of the search the global generator of run s uses seed s,
the same as the batch seed of run s/2 (s even) or the noise seed of run (s − 1)/2 (s odd), and
run 0's batch seed is the split seed 0; final runs under that scheme are not reused. Checkpoints:
`checkpoints/mnist_denoising/<tier>/<model>-seed<s>.pt` by default (the directory follows
`--output` and `--checkpoints`), rebuilt by `mnist_denoising.py: restore`.

### 17.6 Metrics

- PSNR on the test split: pixels are mapped back by x · 0.5 + 0.5, clamped to [0, 1] and
  multiplied by 255; PSNR = 10 log10(255² / MSE), with the MSE taken over every pixel of every
  test image (`mnist.py: psnr`). Upstream computes PSNR from the MSE of each batch
  (`inference/img/generate_image.py`); how it combines the batches is not shown there. This
  project uses one MSE over the whole test set.
- The same PSNR for the noisy input, as a reference.
- Smooth L1 and MSE in the [−1, 1] scale.
- Cost per example as pass counts (section 6.3): EBT training 1 forward, 1 first-order backward
  and 1 second-order pass; EBT inference 2 forward and 2 backward passes (the final energy is not
  evaluated); baseline training 1 forward and 1 backward pass; baseline inference 1 forward pass.

Each metric is reported as the mean over seeds 0–4 with a 95% t-interval.

Figures ([reproducing.md, Figures](reproducing.md#figures)):
`results/mnist/denoising/full/examples.png`, test images of seed 0 (clean, noisy, and the output
of each model); `results/mnist/denoising/full/validation.png`, the validation PSNR and Smooth L1
against the training step, one line per seed.

## 18. Character-level language model

This task supplies the language-model curves of questions G3 to G5. It compares a causal S2 EBT
with a causal Transformer of the same backbone (`experiments/text_lm.py`).

### 18.1 Data

Training corpus: Tiny Shakespeare [Tiny Shakespeare], the file `data/tinyshakespeare/input.txt` of
Karpathy's char-rnn repository, saved as `data/text/raw/tinyshakespeare.txt`. It has 1 115 394
characters (all ASCII), 65 distinct characters and SHA-256
86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed. The text is Shakespeare's plays,
which are public domain by age. The repository that distributes the file has no licence file. The
corpus is used because it is the standard character-level benchmark, so the results can be compared
with other work. It is read from `data/text/raw` and checked by its SHA-256 (`tasks/text.py`); it
is not stored in this repository.

Splits: contiguous blocks. Training takes the first floor(0.9 N) characters and the rest is
halved, giving 1 003 854 / 55 770 / 55 770 characters. Contiguous blocks mean that no training
window overlaps validation or test text. Validation and test use no character that is absent
from the training split.

Out-of-distribution text (question G5): Jane Austen, Pride and Prejudice, Project Gutenberg
eBook 1342. The UTF-8 file is 772 386 bytes with SHA-256
3f6bb9d6f78e0293b56acd4714dd68cb7d6d1d293402031ce9d5a216bcaf9d75, downloaded on 20 November
2026 from gutenberg.pglaf.org/cache/epub/1342/pg1342.txt. It is public domain in the USA, and
only its body is used. This edition contains the 1894 illustrated title pages, a preface by
George Saintsbury and illustration markers. The evaluated block was fixed by the following rule,
written down before the block was read (`tasks/text.py: out_of_distribution_text`):

1. Decode as UTF-8; replace CRLF by LF.
2. Body: the lines strictly between the line starting "*** START OF THE PROJECT GUTENBERG
   EBOOK" and the line starting "*** END OF THE PROJECT GUTENBERG EBOOK".
3. Novel: the body from the line after the first line equal to "Chapter I.]", the end of the
   illustrated heading of chapter 1. This drops the title pages and the preface.
4. Remove every illustration marker (regular expression `\[Illustration[^\]]*\]`).
5. Fold U+2018 and U+2019 to `'`, U+201C and U+201D to `"`, U+2013 and U+2014 to `-`, and
   U+00A0 to a space.
6. Drop every character outside the 65-character training vocabulary.
7. The evaluated block is the first 55 770 characters (the length of the test split).

Measured: the body has 728 749 characters and the novel 688 551 after step 4. Step 6 drops
4 564 characters (0.66%): 3 502 double quotes (the training text has none), 934 underscores
(italics), 35 `]`, 18 `/`, 18 `*`, 17 `(`, 17 `)`, 14 non-ASCII letters (ê, à, é, œ) and 9
digits. The evaluated block has SHA-256
6d84b7147a15e208e68f4fcc00fa31727da0667d9eedf3550031eb3264ffbf5f (UTF-8). It is reproduced from the
two data files, from the repository root, by

```python
import hashlib
from pathlib import Path
from equipoise.tasks.text import load_data

block = load_data(Path("data/text/raw"), 128).ood_text.block
print(hashlib.sha256(block.encode()).hexdigest(), len(block))
```

which prints the hash and 55770. Out-of-distribution BPC is therefore BPC on the folded and
filtered text, and the results state this.

### 18.2 Vocabulary and windows

The vocabulary is the 65 characters of the training split, sorted by code point; a character's
index is its rank. There is no unknown token and no padding. Uniform prediction gives
log2 65 = 6.022 bits per character.

Training rows are every window of S characters with the next character of each position as the
target, one row per start offset. Evaluation uses non-overlapping windows,
floor((N − 1) / S) per split; early positions of a window have a short context, the same for
both models.

### 18.3 Models

Status: this project: matches the code, corrections 13.3 and 13.4.

Both models share the backbone of the authors' text models (§I.1.2, §D.1):

- pre-norm blocks with RMSNorm (ε = 1e-5);
- attention with rotary positions (base 10 000);
- a SwiGLU feed-forward of hidden width 4D, the authors' code default (D11; §D.1.1 says no
  multiplier); so the 384 × 6 size is the authors' code xxs shape — 6 layers, width 384, 6 heads of width 64 ([EBT] Table D.1; `model/model_utils.py` at 19420cb) — with the code's 4D SwiGLU (D11, section 13.4; `train_model.py` `ffn_dim_multiplier` default 4.0); N ≈ 14.16M (14 161 179 non-embedding parameters for the EBT, 14 160 768 for the autoregressive model, section 22.4), not Table D.1's 6.18M, which assumes "no FFN multiplier (FFN dimension being equal to the embedding dimension)" ([EBT] §D.1.1);
- bias-free linear layers and a final RMSNorm;
- head width 64 (`models/text_transformer.py`);
- initialization as the authors' `init_whole_model_weights`: Xavier-normal weights for every
  linear layer, with the query, key and value maps initialized as three separate D × D blocks
  of the fused projection; N(0, 0.02²) for the token embedding; RMSNorm weights 1. The
  step-index embedding keeps PyTorch's default N(0, 1), as upstream, which never re-initializes
  it (correction 13.3). The image models keep the initialization of section 17.3.

- Baseline: token embedding, the blocks with a causal mask, and a bias-free D → V output layer;
  trained with cross-entropy.
- EBT (sections 3.1, 3.3 and 4.1): one learned step-index embedding, the S observed tokens and
  the candidate of every next position (B × S × V). The step-index token has rotary position
  0, observed token i position i + 1, and the prediction for the character after observed token
  j position j + 2. Every observed token and every prediction attends to the step-index token;
  its output is not passed to the energy head. The thinking variable is p = softmax(ŷ + η)
  over V, and a bias-free V → D map (`vocab_to_embed`) encodes it. A bias-free D → 1 head gives
  one energy per predicted position, and the thinking gradient of their sum is taken with
  respect to p (section 4.1). `norm_pred`, a learnable RMSNorm over V, is applied after every
  step, including the last; its ε is PyTorch's default for `nn.RMSNorm(V)` (eps=None, the
  machine epsilon of the dtype), as upstream. The backbone's RMSNorms use ε = 1e-5.
- The baseline has no step-index token (the authors' Transformer++ has none); its positions
  are 0..S − 1.
- The EBT has 2D + V more parameters than the baseline: D for the step-index embedding, V·D for
  `vocab_to_embed`, D for the energy head and V for `norm_pred`, against V·D for the baseline's
  output layer. With V = 65 and the 4D feed-forward: 128 × 4, EBT 1 066 689 and baseline
  1 066 368; 256 × 6, EBT 6 328 641 and baseline 6 328 064; 384 × 6, EBT 14 211 521 and
  baseline 14 210 688.

Attention layouts (U6, `models/causal_attention.py`):

- full: one sequence of length 2S + 1 (the step-index token, the observed tokens, the
  predictions) with the square mask of §C.4, extended by the step-index token;
- split: the observed stream (the step-index token and the observed tokens) attends causally to
  itself, and each prediction attends to the observed stream's keys 0..j + 1 plus its own key,
  as one extra softmax column (§C.3). There is no square score matrix over both streams.

The two layouts give the same energies, candidate gradients, parameter gradients and
second-order parameter gradients (of the squared candidate gradient, through `create_graph`)
in float64: energies and candidate gradients to 1e-10 relative, parameter gradients to 1e-9
(`tests/test_text_models.py`). This settles U6 for this implementation. The runs use the
layout chosen by the budget rule of section 18.7.

### 18.4 Thinking and training

EBT (S2, section 11):

- Every step is the update of section 4.1: p = softmax(ŷ + η), the gradient of the summed
  energy with respect to p, p − α · exp(E / 9) · ∇_p E, then `norm_pred`.
- No detach between steps, a second-order graph at the final step only, and cross-entropy of
  the final candidate (after `norm_pred`) as logits.
- α fixed (not learnable, Table D.4), energy-scaled by exp(E / 9) (D7), with jitter r = 2 per
  position.
- k uniform in {2, 3, 4} per batch (D9).
- Langevin σ = 3 in training, added before the energy (D4).
- Replay buffer with capacity 192 and fraction 0.5 (U2). A replayed row holds its window, its
  targets and its final candidate after `norm_pred`, as upstream.
- Initial logits from N(0, 1).
- Evaluation: 4 steps without noise, from initial logits drawn with a fixed seed per split, the
  same for every run and checkpoint.

Precision: the authors' text scripts set the float32 matrix-multiplication precision to
"medium" on the GPU; this project computes in strict float32.

Both models: AdamW (0.9, 0.999), weight decay 0.01, gradient-norm clip 1, linear warm-up over
10% of the T steps, then cosine decay to lr / 10. The validation BPC is measured every T / 10
steps.

Best checkpoint (§D.1.2): the test and out-of-distribution BPC are reported at the checkpoint
with the lowest validation BPC. The same rule applies to both models. The parameters of that
checkpoint are kept in memory during training and saved as the run's checkpoint for later
inference experiments. The validation curve is reported. Test data are never used for this
choice.

Seeds, fingerprint and checkpoints: as in section 16.6 (`runtime/seeding.py: run_seeds`). The
sources are parameter initialization, batch order, training noise (initial logits, jitter, Langevin
and step count), replay sampling and generation. The fixed seeds 50 000, 50 001 and 50 002 give the
initial logits of the validation, test and out-of-distribution evaluations.

### 18.5 Hyperparameter rule

Written before any full-tier measurement.

| Model | Grid | Configurations |
|---|---|---|
| Baseline | learning rate ∈ {3e-4, 1e-3, 3e-3, 1e-2} | 4 |
| EBT, stage 1 | α ∈ {0.5, 5, 50} at learning rate 0.0012 (Table D.4) | 3 |
| EBT, stage 2 | learning rate 3e-3 at the α chosen in stage 1 | 1 |

Reasons:

- α: the sources disagree (D8: 0.5 in the S2 script, 5 in Table D.4, 5 to 500 in §I.1.1).
  With V = 65 instead of 50 277, the softmax gradient per logit has another scale, so the
  authors' value may not transfer.
- EBT learning rate: on MNIST both models selected the highest learning rate of their grid
  (section 17.5), so it is searched. The two-stage form keeps the EBT search at 4
  configurations.

Procedure: each configuration is trained once with seed 100. Each model is selected by its own
objective, the validation BPC at its best checkpoint, over all of its configurations (for the
EBT, all four), with the comparison and tie rule of section 16.6. Grid order is stage 1 in
increasing α, then stage 2. The stage 2 configuration exists only once every stage 1
configuration is on disk (`text_lm.py: search_space`). The chosen configurations are trained
with seeds 0–4 and evaluated on the test split and the out-of-distribution block. The search
and the final runs are two separate stages, each within the wall-clock budget of section 18.7.

Measured, full-tier search of 21 November 2026 (`results/text/lm/full/search/ebt/`): the
validation BPC at learning rate 1.2e-3 is 2.1017, 2.1185 and 2.1008 for α = 0.5, 5 and 50
(2.101663604953629, 2.1185162126041734 and 2.1008074758089124 in the search files). Across this
100× range of α the values differ by at most 0.018 BPC, and each comes from one seed (100) per
setting. The chosen α = 50 is the largest value of the grid. The grid was fixed before the
search and is not extended afterwards. Whether thinking changes the result at this scale is
measured by question G3 (BPC against the number of inference steps) on the final checkpoints;
the results are in section 19.5.

The whole search (`results/text/lm/full/search.json`, validation BPC at the best checkpoint,
seed 100):

| Model | Configuration | Validation BPC |
|---|---|---|
| EBT, stage 1 | learning rate 1.2e-3, α = 0.5 | 2.101663604953629 |
| EBT, stage 1 | learning rate 1.2e-3, α = 5 | 2.1185162126041734 |
| EBT, stage 1 | learning rate 1.2e-3, α = 50 | 2.1008074758089124 |
| EBT, stage 2 | learning rate 3e-3, α = 50 | 2.125150615921709 |
| Baseline | learning rate 3e-4 | 2.0759426639189273 |
| Baseline | learning rate 1e-3 | 2.084121522187001 |
| Baseline | learning rate 3e-3 | 2.054657803427174 |
| Baseline | learning rate 1e-2 | 2.2878877142940333 |

Chosen: the EBT with learning rate 1.2e-3 and α = 50; the baseline with learning rate 3e-3.

The baseline's chosen learning rate, 3e-3, has a
tried value on each side (1e-3 and 1e-2), both with a higher validation BPC. The EBT's chosen
learning rate, 1.2e-3, is the lower of its two learning rates, and no lower one was tried. The
EBT's choice of α = 50 over α = 0.5 rests on a difference of 0.0009 BPC (2.1008 against
2.1017), smaller than the 0.018 BPC spread of the three stage 1 values, each from a single
seed. The grid was fixed before the search and is not extended.

Why α can matter little in this model: after every step, p − α · exp(E/9) · ∇_p E passes
through `norm_pred`, an RMSNorm over the V entries with a learned weight w (section 18.3), where
p = softmax(ŷ + η) is the thinking variable, the probabilities of the candidate logits ŷ plus
the Langevin noise η (`src/equipoise/energy/thinking.py`), and α is drawn from the jitter range.
RMSNorm is invariant to the scale of its input. When α · exp(E/9) · ‖∇_p E‖ is much larger than ‖p‖,
the input of `norm_pred` is dominated by the gradient term, and its output is close to
−w ⊙ g / rms(g) with g = ∇_p E, independent of α and of the jitter. The authors' code has the
same structure (`model/nlp/ebt.py`: `norm_pred` applied after the step). Whether the trained
models are in that regime is measured by G3 on the final checkpoints (section 19.5).

Code of the search and of the final runs. The search was run under the text_lm code
fingerprint f448d4e81408 (f448d4e814083f64dd087bf6676f3e56300bba02c99308d629962c45dc26deb0),
which every search entry and both choices in `search.json` record. In the code of the tag v1.0,
the only later change to the code of that fingerprint is one line of `generate()` in `text_lm.py`:
the logits are moved to the CPU before the conversion to float64
(`logits.cpu().double().softmax(dim=-1)` instead of `logits.double().softmax(dim=-1).cpu()`),
because MPS has no float64. The sampled characters come from the same CPU generator as before.
`generate()` writes the illustration samples of a final run and is not called by the search
(`runner.search` trains each configuration without test data, and `run` calls `generate()` only with
test data). The fingerprint changes with this line, so the search entries are stale by the rule of
`runner.py`. The final runs reuse them with `--reuse-stale`, and every final result file lists
the reused entries and choice of its model in `code.reused_stale_files`.

### 18.6 Metrics

- Bits per character: mean cross-entropy in nats, divided by ln 2, over every position of the
  non-overlapping windows of a split. For the EBT the logits are the final logits after 4
  inference steps.
- Reported for the test split and the out-of-distribution block at the best checkpoint, as the
  mean over seeds 0–4 with a 95% t-interval; the validation curve per seed.
- Generation samples (illustration, not a metric): 2 × 500 characters per model from seed 0's
  final run, at temperature 1. The prompt is the first 32 characters of the validation split. For
  each new character the window is the last S characters; the EBT thinks 4 steps from N(0, 1)
  logits and samples from its last position.
- Cost as pass counts per window (section 6.3): EBT training k forward, k first-order backward and
  1 second-order pass; EBT inference 4 forward and 4 backward passes; baseline training 1 and 1;
  baseline inference 1 forward pass.
- Training cost with replay. From the second training step on, each EBT batch of B fresh windows
  is extended by B / 2 replayed windows (fraction 0.5; full tier 32 and 16), so the training loss
  and its gradient are taken over 1.5 · B rows, 1.5 times the fresh rows (the first step has an
  empty buffer and B rows). The pass counts are counted over every row of the batch, replayed rows
  included (`EBTObjective.batch_loss`), and the result's `train_examples` counts fresh windows
  only. The training passes per window of the report (`tools/text_report.py`) are their quotient:
  the passes spent per fresh training window, about 1.5 times the per-row counts above ((32 + 48 ·
  (T − 1)) / (32 · T) = 1.49975 rows per fresh window at T = 2 000), with k averaged over the
  steps. The baseline has no replay; its figure is 1 and 1 per window.

### 18.7 Budget rule

Written before the measurement of 21 November 2026 was applied. Item 3 was reworded before that
measurement ([changelog](../CHANGELOG.md#v10)).

1. Layout: the faster of the two attention layouts at equal results. Equal results means that
   the U6 test passes (section 18.3). "Faster" is the EBT training step time at k = 4.
2. Size: the largest of {128 × 4, 256 × 6, 384 × 6} (width × depth; 384 × 6 is the authors'
   xxs size) whose EBT peak MPS memory at k = 4 is at most 75% of the free memory recorded
   before the measurements, and whose training length T ≥ 1 000 fits the time rule below.
3. Context and batch: S = 256 and batch 64 are preferred (Table D.2). The sizes are tried from
   the largest to the smallest. For each size the settings are tried in this order:
   (S 256, batch 64), (S 256, batch 32), (S 128, batch 64), (S 128, batch 32). The first size
   and setting that meet items 2 and 4 are chosen; the next smaller size is tried only after
   all four settings of the larger size have failed.
4. Training length: T is the largest of {1 000, 2 000, 5 000} for which the projected search
   (4 baseline and 4 EBT configurations) takes at most 8 hours and the projected 5 + 5 final
   runs take at most 8 hours. A projection is the measured step time times T, plus 10
   validation evaluations at their measured time; final runs add one test, one
   out-of-distribution evaluation and, for seed 0, the samples. The EBT step time is the mean of
   the measured times at k = 2, 3 and 4. The samples are one call of `text_lm.generate` per
   model: 500 characters, both samples of section 18.6 in one batch of 2 rows. Each model's
   generation is counted once, at 500 times its time per character on 2 rows. The EBT's time
   per character is measured; the baseline's is not, and is counted at the EBT's, an upper
   bound (one forward pass per character against 4 forward and 4 backward passes on the same
   rows).
5. Every departure from Table D.2 (S = 256, batch 64) is recorded here with the measurement that
   forced it.

Correction (26 November 2026). The rule above is kept as it was applied in v1.0, but its source
for the batch was wrong.
- Paper: Table D.2 gives S = 256 and no batch size. The paper states the batch only in the text:
  §D.1.1, for the S1 scaling runs, "32, 46, 90, 170, and 256" for the sizes xxs to large and 128
  for the data-scaling experiment; §D.1.2, for the S2 thinking runs, "a batch size of 128 for 1M
  training steps".
- Code: the S2 script gives 4 GPUs × 16 per device × 4 accumulated batches = 256
  (`job_scripts/nlp/pretrain/ebt_s2.sh`, lines 4–5, 49 and 52–53, with `train_model.py`, lines
  122–123 and 138); the S1 script gives 4 × 32 × 2 = 256 (`ebt_s1.sh`, lines 5, 40 and 43–44); D16.
- Project: the batch 64 of items 3 and 5 had no source. The v1.0 choice of batch 32 stands, as
  measured and applied; it equals the paper's batch for the xxs S1 runs.

The budget of item 4 is the wall-clock budget of v1.0: 8 hours per stage (the search; the final
runs) on one Apple M5 Mac with 16 GB of unified memory. Later versions record their own budget
where it applies.

Generation count. `tools/text_budget.py` counts one EBT and one baseline generation for the final
runs, as in item 4, because `text_lm.generate` produces both samples of a model in one batch. A
count of 2 · 500 EBT generation times and none for the baseline, which the tool used before 23
November 2026, gives the same sum with the baseline at the EBT's time, so the projected hours and
the choice of section 18.8 are the same under both counts.

Implementation: `tools/text_budget.py: decide` applies items 1 to 4 to measurement records and
the free memory, and names the next measurement it needs until it can decide
(`tests/test_text_budget.py`). `python -m tools.text_budget OUTPUT_DIR` reads the free memory,
measures each setting the rule asks for in its own process with
`python -m tools.text_step_measurement` (step times, peak memory, validation evaluation and
generation time of one setting), records an out-of-memory process as out of memory, and writes
the records, the decision (choice.json) and the text for section 18.8 to OUTPUT_DIR. A process
that exits with 0 is a measurement. A process with a non-zero exit is out of memory
(`is_out_of_memory`) if its error output contains "out of memory" (case ignored), at any
non-zero exit code; if it was killed by the system (exit 137, signal 9); or if it is a Metal
driver abort (SIGABRT, exit 134 or signal 6) whose error output reports "Insufficient Memory" or
"kIOGPUCommandBufferCallbackErrorOutOfMemory". Any other non-zero exit, including a SIGABRT
without these, is a failure and stops the measurements.

A measurement process that runs longer than 1 800 s is killed with its process group and
recorded as over the time limit; the rule treats it exactly as out of memory for that layout and
setting.

Two further rules of `decide`, for a size and setting:

- if the EBT in the split layout is out of memory or over the time limit, the setting fails
  without measuring the full layout;
- if the baseline is out of memory or over the time limit, the setting fails.

Why a process over 1 800 s cannot fit: `tools/text_step_measurement.py` runs 2 warm-up and 5
timed training steps, 7 in all, once for the baseline and once for each k = 2, 3, 4 for the EBT,
21 in all, then one validation evaluation and, for the EBT, 10 generations. Taking warm-up steps
as long as timed ones and leaving out the time to build the model, a process over 1 800 s spent
more than 900 s either in its n training steps (n = 7 or 21, mean step time m) and its
validation evaluation v, or in its 10 generations. In the first case n · m + v > 900 s. One run
at the smallest T = 1 000 is projected at 1 000 · m + 10 · v, at least 10 · (n · m + v) because
1 000 ≥ 10 · 21, so above 9 000 s, and the 4 runs of that model in the search above 36 000 s =
10 h, over the 8 h budget. In the second case one EBT generation takes more than 90 s, and the
projected final runs include 500 of them (the EBT's samples, item 4), above 45 000 s = 12.5 h,
without the baseline's samples. Either way no T in {1 000, 2 000, 5 000} fits
(`tests/test_text_budget.py` checks this from the tool's counts).

### 18.8 Timings and the chosen setting

Measurements of 20 November 2026, model of that date. Measured on one machine (Apple M5, 16 GB
unified memory, MPS limit 11.84 GiB), with no other training process running. Before the
measurements: `memory_pressure` reported 64% system-wide free memory, that is 10.24 GiB of 16 GiB;
`vm_stat` reported 3.81 GiB free pages and 6.88 GiB free, inactive and speculative pages together.
After the measurements: 61% free. The free memory of the rule is the `memory_pressure` value, 10.24
GiB, so the memory limit is 7.68 GiB.

Each setting ran in its own process on random tokens, with the modules of this repository: the
training step (loss, backward, gradient clip, AdamW) timed as the mean of 5 steps after 2 warm-up
steps; for the EBT the step count k was fixed to 2, 3 and 4 in turn, with replay and the training
noise of section 18.4. Memory is the MPS driver allocation after the timed steps of each k (the
allocator cache is emptied before each k and kept during it, so the value includes the peak). The
validation evaluation is one pass over 55 770 characters in windows of S. Generation is one EBT
inference of 4 steps on a window of 2 rows of length S, per character.
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0` held the allocator to the MPS limit, so that memory
exhaustion raises an error instead of swapping. The measurement code is
`tools/text_step_measurement.py`; for these measurements it ran as a separate script that differed
only in having no device argument and four fewer fields in its record. The records the rule uses
are in `tests/data/text_budget_2026-11-20.jsonl`, and `tests/test_text_budget.py` reproduces the
application with item 3 as stated in section 18.7 from them. All 23 records of these measurements
are in `results/text/measurements-2026-11-20/measurements.jsonl`, with the memory readings before
and after (`memory-before.txt`, `memory-after.txt`) and the one setting that ran out of memory with
its error message (`oom.jsonl`); `tests/test_recorded_measurements.py` reproduces from them the
128 × 4 projections and the application of item 3 as worded now. The application with the
wording of 20 November 2026, which chose 128 × 4, is recorded in the
[changelog](../CHANGELOG.md#v10) and reproduced by no test. The parameter column is that of the
model of 20 November 2026, without corrections 13.1 to 13.4 (section 13); the counts of the
current model are in section 18.3.
Settings ran from the smallest upward; the sweep stopped at the first out-of-memory error, 256 × 6
with S 256, batch 64 and the full layout (11.82 GiB allocated). 384 × 6 was therefore not measured.

Layouts: the U6 test (section 18.3) passes, and the split layout is faster in every measured
setting, by a factor of 1.5 to 1.8 at k = 4, with 31% to 51% less memory.

| size | S | batch | model | layout | parameters | step k=2 (s) | step k=3 (s) | step k=4 (s) | step (s) | peak k=4 (GiB) | validation eval (s) | generation (s/char) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 × 4 | 128 | 32 | transformer | - | 476 544 | | | | 0.0225 | 0.21 | 0.10 | |
| 128 × 4 | 128 | 32 | EBT | split | 476 737 | 0.1886 | 0.2379 | 0.2872 | 0.2379 | 1.03 | 1.80 | 0.0211 |
| 128 × 4 | 128 | 32 | EBT | full | 476 737 | 0.3231 | 0.3960 | 0.4735 | 0.3976 | 2.09 | 2.62 | 0.0176 |
| 128 × 4 | 128 | 64 | transformer | - | 476 544 | | | | 0.0461 | 0.36 | 0.11 | |
| 128 × 4 | 128 | 64 | EBT | split | 476 737 | 0.3995 | 0.5038 | 0.6089 | 0.5041 | 2.06 | 1.74 | 0.0177 |
| 128 × 4 | 128 | 64 | EBT | full | 476 737 | 0.6724 | 0.8323 | 0.9985 | 0.8344 | 4.12 | 2.70 | 0.0171 |
| 128 × 4 | 256 | 32 | transformer | - | 476 544 | | | | 0.0522 | 1.08 | 0.12 | |
| 128 × 4 | 256 | 32 | EBT | split | 476 737 | 0.4721 | 0.5970 | 0.7400 | 0.6030 | 3.19 | 2.14 | 0.0293 |
| 128 × 4 | 256 | 32 | EBT | full | 476 737 | 0.8894 | 1.0934 | 1.2947 | 1.0925 | 5.13 | 3.57 | 0.0376 |
| 128 × 4 | 256 | 64 | transformer | - | 476 544 | | | | 0.1116 | 1.05 | 0.12 | |
| 128 × 4 | 256 | 64 | EBT | split | 476 737 | 0.9924 | 1.2565 | 1.5205 | 1.2565 | 5.16 | 2.21 | 0.0247 |
| 128 × 4 | 256 | 64 | EBT | full | 476 737 | 1.8775 | 2.3132 | 2.7401 | 2.3103 | 9.07 | 3.58 | 0.0327 |
| 256 × 6 | 128 | 32 | transformer | - | 2 789 120 | | | | 0.0806 | 1.49 | 0.35 | |
| 256 × 6 | 128 | 32 | EBT | split | 2 789 441 | 0.6936 | 0.8612 | 1.0390 | 0.8646 | 3.32 | 6.11 | 0.0376 |
| 256 × 6 | 128 | 32 | EBT | full | 2 789 441 | 1.1054 | 1.3668 | 1.6345 | 1.3689 | 5.19 | 9.29 | 0.0434 |
| 256 × 6 | 128 | 64 | transformer | - | 2 789 120 | | | | 0.1797 | 1.08 | 0.37 | |
| 256 × 6 | 128 | 64 | EBT | split | 2 789 441 | 1.4270 | 1.7942 | 2.1645 | 1.7953 | 6.32 | 6.12 | 0.0348 |
| 256 × 6 | 128 | 64 | EBT | full | 2 789 441 | 2.2324 | 2.7689 | 3.3146 | 2.7720 | 9.10 | 9.29 | 0.0438 |
| 256 × 6 | 256 | 32 | transformer | - | 2 789 120 | | | | 0.1913 | 1.08 | 0.42 | |
| 256 × 6 | 256 | 32 | EBT | split | 2 789 441 | 1.6416 | 2.0500 | 2.4708 | 2.0542 | 7.26 | 7.37 | 0.0824 |
| 256 × 6 | 256 | 32 | EBT | full | 2 789 441 | 2.8861 | 3.6033 | 4.1866 | 3.5587 | 11.18 | 11.90 | 0.1019 |
| 256 × 6 | 256 | 64 | transformer | - | 2 789 120 | | | | 0.4007 | 3.05 | 0.43 | |
| 256 × 6 | 256 | 64 | EBT | split | 2 789 441 | 5.2751 | 4.3393 | 5.1934 | 4.9359 | 11.73 | 7.69 | 0.0689 |

The column "step (s)" is the EBT step time averaged over k = 2, 3 and 4, the value the rule uses;
for the transformer it is its training step. In the 256 × 6, S 256, batch 64 split row, k = 2 is
slower than k = 4; that setting runs at 11.73 of 11.84 GiB.

The two applications of the rule to these measurements, one with item 3 as worded on 20 November
2026 and one with its new wording, were not used. They are recorded in the
[changelog](../CHANGELOG.md#v10).

The model of 20 November 2026 differs from the current model by corrections 13.1 to 13.4 (section
13). Correction 13.1 takes the thinking gradient with respect to the probabilities instead of
through the softmax; correction 13.2 adds one token, the step-index token, to the observed stream;
correction 13.3 changes initial values only. These three change step time and memory very little.
Correction 13.4 makes the feed-forward four times wider, which changes step time and memory
substantially. The measurements of 20 November 2026 therefore do not describe the current model.
The current model was measured on 21 November 2026 at the settings the rule needs, and the rule was
applied to that measurement before the search.

Measurements of 21 November 2026, current model, applied.

Measurement of the current model (sections 4.1 and 18.3, corrections 13.1 to 13.4), 2026-11-21, no
other training process running. Before the measurements: `memory_pressure` reported 61% free, that
is 9.76 GiB of 16 GiB, so the memory limit is 7.32 GiB; load averages { 2.42 2.52 2.91 }. Same
procedure as above; the measurements follow the order of item 3 and stop at the first size and
setting that meet items 2 and 4. A process that ran out of MPS memory, was killed by the system or
was ended by a Metal out-of-memory abort is recorded as out of memory; one that ran longer than
1 800 s is stopped and recorded as over the time limit. Measured and applied with `python -m
tools.text_budget` (`tools/text_budget.py`, one process per setting with
`tools/text_step_measurement.py`).

The measurement files of this run are in `results/text/measurements-2026-11-21/budget/`
(`measurements.jsonl`, `oom.jsonl`, `memory.json`, `choice.json` and `section-18.8.md`, from which
the table, the list and the choice below are copied). `tests/test_recorded_measurements.py` checks
that `tools/text_budget.py: decide` on them gives `choice.json` and `section-18.8.md`.
`section-18.8.md` is generated by the command below, last on 23 November 2026; `choice.json` and
the projected hours are those of the measurement of 21 November 2026. The recorded files hold the
date of the measurement without the time of day. The command applies the rule again, without
measuring, to a copy of the folder in a temporary directory outside the repository. It writes into
the folder it is given: `memory.json`, written again with the time limit of the command
(`timeout_s`, 1 800 by default; the free memory in it is read, not measured again); `timing.log`,
appended to, each line starting with the seconds since the command started; `section-18.8.md`; and
`choice.json` if a setting fits. `measurements.jsonl` and `oom.jsonl` are only read, as no
measurement is missing. The generated `section-18.8.md` is then copied back:

```sh
copy=$(mktemp -d)
cp -R results/text/measurements-2026-11-21/budget/. "$copy"
python -m tools.text_budget "$copy" --measure-command false
cp "$copy/section-18.8.md" results/text/measurements-2026-11-21/budget/
```

| size | S | batch | model | layout | parameters | step k=2 (s) | step k=3 (s) | step k=4 (s) | step (s) | peak k=4 (GiB) | validation eval (s) | generation (s/char) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 384 × 6 | 128 | 32 | EBT | split | 14,211,521 | 1.9872 | 2.3218 | 2.7650 | 2.3580 | 10.13 | 16.20 | 0.1055 |
| 256 × 6 | 256 | 32 | EBT | split | 6,328,641 | 2.2643 | 2.8169 | 3.4150 | 2.8321 | 11.02 | 9.99 | 0.1059 |
| 256 × 6 | 128 | 64 | EBT | split | 6,328,641 | 2.0599 | 2.5765 | 3.1018 | 2.5794 | 10.25 | 8.78 | 0.0700 |
| 256 × 6 | 128 | 32 | EBT | split | 6,328,641 | 1.0127 | 1.2627 | 1.5188 | 1.2648 | 5.21 | 8.90 | 0.0484 |
| 256 × 6 | 128 | 32 | EBT | full | 6,328,641 | 1.6077 | 1.9714 | 2.3355 | 1.9715 | 8.21 | 12.97 | 0.0724 |
| 256 × 6 | 128 | 32 | transformer | - | 6,328,064 | | | | 0.1255 | 1.20 | 0.56 | |

Out of memory: 256x6 S128 B64 ebt full; 256x6 S256 B32 ebt full; 256x6 S256 B64 ebt split; 384x6
S128 B32 ebt full; 384x6 S128 B64 ebt split; 384x6 S256 B32 ebt split; 384x6 S256 B64 ebt split.

Application of section 18.7 (item 3):

- 384 × 6, S 256, batch 64: the EBT ran out of memory (split layout).
- 384 × 6, S 256, batch 32: the EBT ran out of memory (split layout).
- 384 × 6, S 128, batch 64: the EBT ran out of memory (split layout).
- 384 × 6, S 128, batch 32: faster layout split (k = 4: split 2.765 s, full out of memory); 10.13
  GiB at k = 4, above 7.32 GiB.
- 256 × 6, S 256, batch 64: the EBT ran out of memory (split layout).
- 256 × 6, S 256, batch 32: faster layout split (k = 4: split 3.415 s, full out of memory); 11.02
  GiB at k = 4, above 7.32 GiB.
- 256 × 6, S 128, batch 64: faster layout split (k = 4: split 3.102 s, full out of memory); 10.25
  GiB at k = 4, above 7.32 GiB.
- 256 × 6, S 128, batch 32: faster layout split (k = 4: split 1.519 s, full 2.336 s); 5.21 GiB at
  k = 4, within 7.32 GiB; mean EBT step 1.265 s, baseline 0.126 s; T = 1 000: search 1.65 h,
  finals 2.10 h; T = 2 000: search 3.19 h, finals 4.03 h; T = 5 000: search 7.83 h, finals 9.83 h.

Chosen: width 256, depth 6 (6 328 641 EBT and 6 328 064 baseline parameters), S = 128, batch 32, T
= 2 000, split layout, validation every 200 steps; projected search 3.19 h and final runs 4.03 h,
each within the v1.0 budget of 8 h per stage.

Departures from Table D.2: S 128 instead of 256 (Table D.2); batch 32 against 128 in the paper
(§D.1.2) and 256 in the authors' code (D16), forced by the rows above; a size smaller than the
authors' xxs (384 × 6), forced by the rows above. The recorded output of the rule
(`results/text/measurements-2026-11-21/budget/section-18.8.md`) keeps its v1.0 wording, "batch 32
instead of S 256 and batch 64", as written by `tools/text_budget.py`.

### 18.9 Results of the final runs

Final runs of 23 November 2026, the configurations chosen in section 18.5, seeds 0–4, full tier
(`results/text/lm/full/table.md` and the per-seed files `ebt-seed<s>.json` and
`transformer-seed<s>.json`). Values at each run's best checkpoint (lowest validation BPC); mean
over the 5 seeds ± half-width of the 95% t-interval.

| Model | test BPC | out-of-distribution BPC | validation BPC | parameters |
|---|---|---|---|---|
| EBT, S2, 4 inference steps | 2.332 ± 0.022 | 2.612 ± 0.061 | 2.115 ± 0.011 | 6 328 641 |
| Causal Transformer | 2.266 ± 0.020 | 2.538 ± 0.034 | 2.045 ± 0.008 | 6 328 064 |

Per seed (test / out-of-distribution / validation BPC, best step):

| Seed | EBT | Transformer |
|---|---|---|
| 0 | 2.3485 / 2.6380 / 2.1274, step 1800 | 2.2799 / 2.5603 / 2.0429, step 1800 |
| 1 | 2.3326 / 2.6792 / 2.1151, step 1800 | 2.2727 / 2.5352 / 2.0380, step 1800 |
| 2 | 2.3502 / 2.5953 / 2.1145, step 2000 | 2.2536 / 2.5061 / 2.0429, step 1800 |
| 3 | 2.3115 / 2.5997 / 2.1155, step 2000 | 2.2441 / 2.5173 / 2.0455, step 1600 |
| 4 | 2.3164 / 2.5486 / 2.1027, step 1800 | 2.2780 / 2.5689 / 2.0562, step 1800 |

Passes per window (forward / first-order backward / second-order, section 18.6): training, per
fresh window with the replayed rows included, EBT forward and first-order backward 4.48715 on
average over the seeds (4.43875 to 4.55700; the step count k is drawn per step) and second-order
1.49975 on every seed, transformer 1 / 1 / 0; inference, EBT 4 / 4 / 0 and transformer 1 / 0 / 0.
Every final result file records the reused search entries and choice of its model
(`code.reused_stale_files`, section 18.5). The samples of seed 0 are in
`results/text/lm/full/samples.md`. The G3 and G4 results on the EBT checkpoints are in section
19.5.

Figure ([reproducing.md, Figures](reproducing.md#figures)):
`results/text/lm/full/validation.png`, the validation bits per character against the training
step, one line per seed.

## 19. Inference on saved checkpoints (questions G3 and G4)

Implementation: the shared code in `src/equipoise/experiments/inference_g3_g4.py` and one module
per task, `inference_regression.py`, `inference_mnist.py` and `inference_text.py`, run as

```sh
python -u -m equipoise.experiments.inference_g3_g4 --task regression --tier full --device cpu
python -u -m equipoise.experiments.inference_g3_g4 --task mnist --tier full --device mps
python -u -m equipoise.experiments.inference_g3_g4 --task text --tier full --device mps
```

For reruns, with `--output` and at the tag v1.0 for the v1.0 checkpoints, see
[reproducing.md](reproducing.md#rerunning-g3-g4-and-g5-from-the-checkpoints).

Written before any G3 or G4 result was read. The rules of sections 19.2 and 19.4 were revised on
21 November 2026, after the first regression and MNIST results had been seen, and every result of
section 19.5 was computed with the revised rules ([changelog](../CHANGELOG.md#v10)).

### 19.1 Procedure and files

- Only the final checkpoints of seeds 0–4 are loaded (`restore` of each experiment); nothing
  is trained. Every evaluation uses the test split. Only the EBT of the text task is evaluated:
  the transformer has no thinking loop.
- Code fingerprint per task. The fingerprint of `src/equipoise/fingerprint.py` covers one module of
  `equipoise.experiments` and the `equipoise` modules it imports. The shared module imports no task
  code; each task module imports the shared module and the experiment of its own task only, and the
  command line loads the task module by name. A result carries the fingerprint of its task
  module (`code_fingerprint("inference_regression")`, `"inference_mnist"` or
  `"inference_text"`, recorded as `fingerprint_module`), so a change in the code of one task, or
  of a module only it imports, leaves the results of the other tasks current; a change in the
  shared module makes all of them stale.
- One result file per checkpoint, `results/<task>/g3_g4/<tier>/<model>-seed<s>.json`, written
  as soon as it is finished. It records that code fingerprint, the checkpoint's path, its code
  fingerprint and its SHA-256, the evaluation seeds and any limit on the test rows.
  `summary.json` and `table.md` collect the seeds: each value as the mean over seeds with a 95%
  t-interval (`src/equipoise/statistics/seeds.py`). Undefined values of a seed (None or not
  finite) are left out of the mean and its interval; the table then shows "(k of 5 defined)",
  and a value with no defined seed as "undefined".
- A rerun skips a result whose fingerprints, checkpoint and settings equal the current ones.
  Before any work, the run stops and lists every stale result (other code, another checkpoint
  or another setting) and every checkpoint whose fingerprint differs from the current code of
  its experiment. With `--reuse-stale` the stale results are kept, not recomputed, and listed
  in `summary.json` (`reused_stale_files`); a checkpoint from other code is then evaluated and
  its result marked `checkpoint_from_other_code: true`.
- Seeds: source 0 (`g3_initial`) gives the initial candidates of G3 and of the (c3)
  experiment, source 1 (`g4_candidates`) the candidates of G4; 2 000 000 + 1000 i + s for the
  checkpoint of run s (section 16.6). All random draws are made on the CPU, except the
  derivative-free optimizer and the IRED sampler, which draw on the evaluation device as in
  their final runs.

### 19.2 G3: error against the number of inference steps

- Step counts 1, 2, 4, 8, 16, 32 and 64 (the grid of questions.md G3). All step counts
  start from the same initial candidates; one step at a time gives the same candidates as one
  call with k steps, because inference has no step-size or step-count randomness. No noise.
- Models: those whose inference is the thinking loop, so that a step count is defined: the
  regression EBTs (b), (c1), (c2) and (c3); the MNIST EBT; the text EBT. The training mode,
  step range and evaluated inference step count are recorded with each result.
- Initial candidates and error: regression, ŷ_0 ~ N(0, s²) as in training (section 16.2) and the
  mean normalized branch distance r (section 16.7), with the fraction r ≤ 0.1 also recorded;
  MNIST, the noisy test image as in training (section 17.4) and the PSNR of section 17.6;
  text, N(0, 1) logits and the bits per character of section 18.6.
- Ranges (questions.md G3: a range is flat when its change is smaller than the spread across
  seeds). The rule works on ranges, not on neighbouring step counts only:
  1. Pairs. For step counts i < j, m_i is the mean over the 5 seeds and s_i the sample standard
     deviation. The change is m_j − m_i and the spread max(s_i, s_j). The pair is level if the
     change is zero (also when the spread is zero) or its magnitude is smaller than the spread;
     otherwise it is falling or rising by the sign of the change in error. For PSNR a rising
     value is a falling error.
  2. Ranges. A flat range has every pair of its step counts level. A falling (rising) range
     has falling (rising) end points and no rising (falling) pair; pairs inside it may be
     level.
  3. Segmentation, from the first step count a = 1. Let F be the end of the longest flat range
     from a and M the end of the longest falling or rising range from a. If there is no
     falling or rising range from a, or F > M, the next range is the flat range a–F.
     Otherwise it is the falling (rising) range from a to M, ended early at the smallest step
     count c at least two intervals before M such that c–M is flat and the change from a to c
     is still falling (rising). The next range starts where this one ends, until the last
     defined step count.
  4. Undefined. From the first step count at which a value of any seed is undefined, the steps
     form one undefined range from the last defined step count to 64.

  So no flat range holds two step counts whose change is at least the larger of their two
  spreads, and every falling or rising range is monotone in the same sense. A flat stretch of
  two or more intervals at the end of a change becomes its own range; a flat stretch before a
  change is part of the change. Each kind is reported with its ranges, or as absent, and the
  ranges also in order.
- A step whose gradient or candidate is not finite ends the curve of that checkpoint; the
  later values are recorded as undefined, and step 4 above applies.

### 19.3 G3: inference experiment on the (c3) checkpoints

Without retraining, for each (c3) checkpoint (`ebt_regularized`): the trained α divided by 1,
2, 4, 8 and 16, each with plain gradient steps and with the accept-only-lower step, each on the
step counts of section 19.2, from the G3 initial candidates. The accept-only-lower step is the
acceptance rule of section 16.8: a step is kept only where it does not raise the energy. The
clamp to ±2√ᾱ_k and the factor 2 on later steps belong to IRED's landscapes and are not used.
Every setting is reported, with r and the fraction r ≤ 0.1 at every step count; none is chosen,
and the G2 metrics are not used to choose one.

### 19.4 G4: energy as a verifier

Candidates, 32 per test example (a window position for text). The candidate count is named N, as in
the result files (section 1):

- regression EBTs (b) to (c3): 32 initial candidates ŷ_0 ~ N(0, s²), each thought for the
  evaluated 4 inference steps; the energy is E(x, ŷ_4);
- (c5) IRED: 32 annealed samples from 32 initial draws; the energy is that of landscape 0 in
  the original units;
- (c4) IBC: 32 restarts of the derivative-free optimizer; the energy is E(x, ŷ) at the returned
  candidate;
- (a2) MDN: 32 samples y ~ p(y | x), a kernel drawn with probability α_i and then a draw from
  it; no energy, so the MDN enters the coverage only;
- MNIST EBT: 32 starts, each the noisy test image plus independent N(0, σ²) noise with
  σ = √(1 − ᾱ) = 0.3209 at noise level 0.1, the scale of the corruption already in the image,
  followed by the evaluated inference (2 steps, no Langevin noise). σ is fixed by this definition
  and not tuned. The definition is needed because the authors' image denoising code always
  starts from the noisy image and has no multi-candidate inference; it follows the
  independently initialized candidates of Algorithm 2 (section 5.2). The PSNR of the standard
  output (from the unperturbed noisy image) is reported next to that of the first perturbed
  candidate;
- text EBT: 32 sets of N(0, 1) initial logits, each thought for the evaluated 4 steps; energy and
  error per position.

Error: regression, r; MNIST, the per-image mean squared error in pixel units after the clamp
of section 17.6, on the 0–255 scale of the PSNR (its mean over images is the MSE of the PSNR);
text, the cross-entropy in bits of each position. The MNIST error is therefore not on the scale of
the test MSE of the denoising table, which is the [−1, 1] scale of section 17.6.

- Spearman correlation between final energy and error over the test examples (positions for
  text), ties given their mean rank, one value per checkpoint; regression and text use the
  first of the 32 candidates, MNIST the standard output (the first perturbed candidate is also
  recorded). The interval is the 95% t-interval over the 5 per-seed values. The correlation is
  undefined (None) when the energy or the error is constant over the test examples.
- Best-of-N for N = 1, 2, 4, 8, 16 and 32 over the first N of the 32 candidates: the mean error
  of the lowest-energy candidate (the first in candidate order among equal energies), of
  random selection (the expected error of a uniformly random candidate, the mean of the N
  errors) and of the oracle (the lowest of the N errors). The fraction is
  (random − lowest energy) / (random − oracle), per checkpoint, and its summary is the mean of
  the per-seed fractions. It is undefined when the oracle's gain over random selection is at
  most 1e-5 · |random|, relative to the random error. The errors come from float32 candidates
  (resolution about 1.2e-7 relative); the factor leaves room for the rounding accumulated
  over the inference steps. The rule includes N = 1 and N candidates with equal errors, and it
  is the only undefined rule of the best-of-N.
- For MNIST, each best-of-N row also records the PSNR of the lowest-energy and of the oracle
  candidates (`lowest_energy_psnr`, `oracle_psnr`), and the G4 record holds the PSNR of the
  standard output (`standard_psnr`) and of the first perturbed candidate
  (`perturbed_first_psnr`), with the Spearman correlation of each (`spearman`,
  `spearman_perturbed_first`).
- Non-finite values. If any energy, error or candidate of a checkpoint's G4 evaluation is not
  finite, or a step raises a floating-point error, every G4 value of that checkpoint
  (Spearman, best-of-N, coverage) is undefined, as a non-finite step makes the later G3 values
  undefined. A floating-point error during a step is recorded as its message
  (`floating_point_error`) with no count (`non_finite_values` null); otherwise the number of
  non-finite values found by the check after the steps (`g4_non_finite`) is recorded in
  `non_finite_values`. No non-finite value reaches the ranks or the best-of-N. No current result
  has either.
- Both-branch coverage (regression; the EBTs, (c5), (c4) and (a2)): the fraction of test x whose
  first N candidates include one with r ≤ 0.1 on the positive branch and one with r ≤ 0.1 on
  the negative branch.

### 19.5 Results

Final checkpoints of seeds 0–4, full tier; mean over the 5 seeds ± half-width of the 95%
t-interval. Files: `results/regression/g3_g4/full/`, `results/mnist/g3_g4/full/` and
`results/text/g3_g4/full/` (`summary.json`, `table.md` and one file per checkpoint). No value of
any checkpoint is undefined by the non-finite rule of section 19.4 (`non_finite_values` is 0
everywhere).

Range labels. The ranges of section 19.2 describe the error: "falling" means the error falls
and "rising" that it rises. For MNIST the error is read from the PSNR, so "rising" means that
the PSNR falls.

G3 ranges:

| Model | Error | Ranges |
|---|---|---|
| regression (b) `ebt_mse` | branch distance r | rising 1–4; flat 4–64 |
| regression (c1) `ebt_contrastive` | branch distance r | falling 1–16; flat 16–64 |
| regression (c2) `ebt_combined` | branch distance r | rising 1–4; flat 4–64 |
| regression (c3) `ebt_regularized` | branch distance r | rising 1–2; flat 2–64 |
| MNIST EBT | PSNR | rising 1–64 |
| text EBT | bits per character | flat 1–64 |

G3, MNIST (PSNR in dB; evaluated inference: 2 steps):

| Steps | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| PSNR | 27.6317 ± 0.0536 | 27.0003 ± 0.0307 | 25.4051 ± 0.0422 | 23.4187 ± 0.0807 | 21.2754 ± 0.1459 | 19.1120 ± 0.2524 | 17.1189 ± 0.3812 |

G3, text (test bits per character; evaluated inference: 4 steps):

| Steps | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| BPC | 2.3208 ± 0.0218 | 2.3236 ± 0.0214 | 2.3318 ± 0.0222 | 2.3338 ± 0.0218 | 2.3343 ± 0.0216 | 2.3343 ± 0.0216 | 2.3344 ± 0.0215 |

G3 at the evaluated step count and the final test value. The text G3 curve starts from its own
initial logits (seed source `g3_initial`, section 19.1), not from the initial logits of the
final run's test evaluation (`fixed_seeds.test_initial`), so its value at 4 steps differs from
the final test BPC of section 18.9 within noise. Differences per seed, G3 at 4 steps minus final
test BPC, seeds 0–4: +0.000108, +0.000034, +0.000014, −0.000017, −0.000129. The MNIST G3 curve
starts from the noisy test image, as the final run does, and its value at 2 steps equals the
final test PSNR exactly on seeds 1–4 and to within 4e-15 dB on seed 0 (26.96023075042699
against 26.960230750426994); the mean is 27.0003 ± 0.0307 in both.

G4, Spearman correlation between final energy and error. The number of pairs per seed is the
number of test examples: regression 4 096 x, MNIST 10 000 images, text 55 680 positions (435
test windows × 128 positions) on every seed.

| Model | Spearman ρ |
|---|---|
| regression (b) `ebt_mse` | −0.1694 ± 0.1290 |
| regression (c1) `ebt_contrastive` | 0.8650 ± 0.0447 |
| regression (c2) `ebt_combined` | 0.0168 ± 0.2449 |
| regression (c3) `ebt_regularized` | 0.1674 ± 0.3707 |
| regression (c4) IBC | −0.2358 ± 0.1165 |
| regression (c5) IRED | 0.0850 ± 0.4003 |
| MNIST EBT, standard output | 0.6124 ± 0.0083 |
| MNIST EBT, first perturbed candidate | 0.6434 ± 0.0095 |
| text EBT | 0.0482 ± 0.2094 |

G4, best-of-N fraction (random − lowest energy) / (random − oracle). N = 1 is undefined for every
model; for (c5) the fraction is defined on 1 of the 5 seeds at every N > 1.

| Model | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 |
|---|---|---|---|---|---|
| regression (b) | −0.065 ± 0.073 | −0.016 ± 0.072 | 0.000 ± 0.068 | 0.002 ± 0.060 | 0.003 ± 0.050 |
| regression (c1) | 0.992 ± 0.006 | 0.997 ± 0.003 | 0.999 ± 0.001 | 0.999 ± 0.001 | 1.000 ± 0.000 |
| regression (c2) | −0.096 ± 0.150 | −0.063 ± 0.082 | −0.038 ± 0.056 | −0.027 ± 0.049 | −0.020 ± 0.044 |
| regression (c3) | 0.135 ± 0.474 | −0.109 ± 0.772 | −0.552 ± 1.246 | −1.203 ± 1.821 | −2.049 ± 2.490 |
| regression (c4) | 0.077 ± 0.098 | 0.042 ± 0.079 | 0.031 ± 0.059 | 0.024 ± 0.047 | 0.020 ± 0.040 |
| regression (c5), 1 of 5 seeds | −1.000 | −0.684 | −0.618 | −0.507 | −0.558 |
| MNIST EBT | −0.119 ± 0.033 | −0.198 ± 0.030 | −0.264 ± 0.031 | −0.323 ± 0.029 | −0.379 ± 0.025 |
| text EBT | −0.399 ± 0.152 | −0.408 ± 0.137 | −0.436 ± 0.157 | −0.442 ± 0.185 | −0.450 ± 0.242 |

The errors of the random, lowest-energy and oracle selections at every N are in the `table.md`
of each task. MNIST: PSNR of the standard output 27.0003 ± 0.0307, of the first perturbed
candidate 25.4971 ± 0.0508.

The both-branch coverage of every model is in section 16.8.

The (c3) inference experiment of section 19.3 is in `results/regression/g3_g4/full/table.md`;
the fraction with r ≤ 0.1 after 64 steps is in questions.md G3.

Figure ([reproducing.md, Figures](reproducing.md#figures)): `results/g3_steps.png`, the G3 curves
of the three tasks, drawn from the three `summary.json` files by `python -m tools.g3_figure`.

## 20. Thinking out of distribution (question G5)

Status: measured; the results are in section 20.5.

Written on 23 November 2026, before any out-of-distribution G3 value was computed; the only
out-of-distribution value seen was the text final runs' BPC at the evaluated 4 steps (section 18.9).
The rule of section 20.2 and its outcome texts were refined on the same day
([changelog](../CHANGELOG.md#v10)).

Implementation: `src/equipoise/experiments/inference_g5.py`, run as

```sh
python -u -m equipoise.experiments.inference_g5 --task regression --tier full --device cpu
python -u -m equipoise.experiments.inference_g5 --task mnist --tier full --device mps
python -u -m equipoise.experiments.inference_g5 --task text --tier full --device mps
python -m tools.g5_report
```

For reruns, with `--output` and at the tag v1.0 for the v1.0 checkpoints, see
[reproducing.md](reproducing.md#rerunning-g3-g4-and-g5-from-the-checkpoints).

### 20.1 What is measured

Only G3 is measured out of distribution: the task error after 1, 2, 4, 8, 16, 32 and 64
inference steps from the same initial candidates, with no noise, exactly as in section 19.2,
on the final checkpoints of seeds 0–4. Nothing is trained and no G4 value is computed out of
distribution. The in-distribution side is the existing G3 results of section 19
(`results/<task>/g3_g4/full/<model>-seed<s>.json`, field `g3`); it is not recomputed.

Results are written to `results/regression/g5/full/`, `results/mnist/g5/full/noise-<level>/` and
`results/text/g5/full/`, one file per checkpoint with the code fingerprint of `inference_g5` (it
covers the three task modules of section 19 and their experiments), the checkpoint's path,
fingerprint and SHA-256, the row limit, and the split and, for MNIST, the noise level and seed
(`settings`); a rerun skips a current result and stops at a stale one, as in section 19.1. The
fingerprints of the G3 and G4 results do not cover `inference_g5`. The split is chosen by name
(`split_of`, which returns the rows of the named split of a task's data without changing the data);
each task uses the `g3_curve` of its task module on those rows, the function its G3 uses on the test
split, and MNIST on the test images noised at a level (`mnist_denoising.fixed_noise`). Seeds of the
initial candidates: the `g3_initial` source of section 19.1, the same as in distribution. The run
time of each checkpoint is recorded in its result file (`seconds`).

`tools/g5_report.py` computes I_ID, I_OOD and Δ and the outcome of section 20.2 and writes
`g5.json` and `table.md` next to the out-of-distribution results (`tests/test_g5.py`). Before
computing it checks every result: each out-of-distribution file of every model, seed and level
must exist, be an `inference_g5` result, have no row limit and the expected split and level (for
MNIST the noise level and its noise seed), and come from the same checkpoint (equal SHA-256) as
the in-distribution result of its seed. Each in-distribution file must exist, be an
`inference_g3_g4` result and have no row limit. All out-of-distribution files of a report must
carry one and the same `inference_g5` fingerprint, and all its in-distribution files one and the
same G3 fingerprint; neither has to be the fingerprint of the current code, so the published
files stay reportable. Both files must have every field the report reads: the seed,
`checkpoint.sha256`, the evaluated step count (field `trained_inference`) and a G3 curve with a
value at every step of the grid. Any failure stops the report with the file named, and for a
missing field the field named (`G5ReportError`).

### 20.2 Relative improvement, its interval and the outcome

Definition C.1 of the paper: STT(x, θ, F) = E_x[P(x, θ, F) / P(x, θ, F₀) − 1], the expected
relative change of a performance P from F₀, the fewest function evaluations that give a
prediction, to F evaluations. Here F₀ = 1 inference step and F = 64, the ends of the G3 grid.
The paper does not give the step counts behind its Figure 7, so F₀ and F follow Definition C.1
only. The evaluated step count is reported alongside, with the error at it: regression 4 and
text 4 (both trained with 2 to 4 steps, S2), and MNIST 2, the authors' 2 inference steps, at which
the comparison was fixed before measuring (the MNIST EBT was trained with 1 step, S1, and reaches
27.63 ± 0.05 dB at 1 inference step).

Departure from the paper. Figure 7 (§4.1.3, language) plots the improvement of "Max Thinking",
which combines thinking longer with self-verification (best of several candidates), against the
size of the distribution shift. G5 measures thinking longer only, as G3 does; self-verification
is measured by G4, in distribution. For images the paper (§4.3) compares the EBT with a
diffusion transformer at a test noise level of 0.2 after training at 0.1; it does not claim that
thinking helps more out of distribution there. The MNIST part of G5 is this project's test, at
the paper's test level.

The errors here are lower-is-better, so the improvement is the relative reduction of the error,
the form of the paper's percent perplexity improvement:

    I = 1 − e₆₄ / e₁

per checkpoint, with e_k the error after k steps:

- regression: e_k the mean normalized branch distance r over the split (section 16.7);
- MNIST: e_k the MSE in pixel units over every pixel of the split, the MSE behind the PSNR of
  section 17.6, so I = 1 − 10^((PSNR₁ − PSNR₆₄) / 10);
- text: e_k the perplexity 2^BPC over every position of the split, so
  I = 1 − 2^(BPC₆₄ − BPC₁).

I lies in (−∞, 1]: I = 1 means the error vanished, I = 0 that it did not change, I = −1 that it
doubled. Negative values are therefore not symmetric with positive ones: halving the error gives
0.5, doubling it −1. I is undefined for a checkpoint if e₁ or e₆₄ is undefined (a non-finite
step, section 19.2) or e₁ = 0.

Ratio of dataset-level errors instead of the per-input average. Definition C.1 averages the
ratio over inputs. Here e₁ and e₆₄ are each the error over the whole split and I is computed
from their ratio. For regression the per-input ratio is unbounded: one step can bring a
prediction onto a branch (r ≈ 0), and the ratio of that input then has a near-zero
denominator. For text the per-position perplexity is at least 1, so its ratio is bounded there;
the dataset-level form is used for every task so that I is computed in one way, from the
quantities the G3 results record (per-input values are not stored), and it is the form of a
perplexity or a PSNR over a split.

Starting point. With F₀ = 1 the error after one step depends largely on the initial candidates,
and these relate differently to the two splits before any step: for regression the initial
candidates N(0, s²) have the scale s of the training targets, while the out-of-distribution
targets reach |y| = 3; for MNIST the out-of-distribution start is a noisier image. Δ therefore
includes an effect of the starting point as well as of thinking. The errors at the evaluated step
count are reported next to I so that this can be seen.

Comparison. For each seed s, I_ID(s) and I_OOD(s) come from the same checkpoint, and
Δ(s) = I_OOD(s) − I_ID(s). I_ID, I_OOD and Δ are reported as the mean over the seeds ± the
half-width of the 95% t-interval (`src/equipoise/statistics/seeds.py`, t with n − 1
degrees of freedom);
a seed with an undefined I is left out of that quantity and counted. An interval is above 0 if
its lower end is above 0 and below 0 if its upper end is below 0; an end exactly at 0 is neither.

Outcome, the first that applies, in this order, with the text the report writes
(`tools/g5_report.py: outcome_text`):

1. Undefined: I_ID, I_OOD or Δ has fewer than 2 defined seeds, so it has no interval. Text:
   "Undefined: I_ID, I_OOD or Δ has fewer than 2 defined seeds."
2. Thinking helps more out of distribution: the Δ interval and the I_OOD interval are both above
   0. Text: "Thinking helps more out of distribution." If the mean of I_ID is below 0, the text
   is instead "Thinking helps out of distribution and degrades the result in distribution; Δ
   therefore includes the in-distribution degradation." For the text task only, the text adds
   "This is the effect the paper reports for language (§4.1.3).", or, when the mean of I_ID is
   below 0, "Out of distribution, this matches the effect the paper reports for language
   (§4.1.3)."; for MNIST and regression it makes no reference to the paper (§4.3 makes no such
   claim for images, and the regression task has no counterpart in the paper).
3. Thinking degrades the result in both: the mean of I_ID is below 0, and the I_OOD interval is
   below 0 or the mean of I_OOD is below 0. The relative degradation out of distribution is
   smaller (Δ interval above 0), larger (Δ interval below 0) or not measurably different
   (otherwise). Text: "Thinking degrades the result in both; the relative degradation out of
   distribution is smaller." (or "larger", or "not measurably different"), followed for the text
   task only by "This is not the paper's effect." A side whose interval is not below 0, so that
   it is below 0 on its mean only, is marked "on average": "in both" then reads "in distribution
   on average and out of distribution", "in distribution and out of distribution on average" or
   "in distribution on average and out of distribution on average".
4. Thinking degrades the result out of distribution only: the I_OOD interval is below 0 and the
   mean of I_ID is not below 0. Text: "Thinking degrades the result out of distribution only.",
   followed for the text task only by "This is not the paper's effect."
5. The difference is above 0 but the out-of-distribution improvement is not measurably above 0:
   the Δ interval is above 0 and the I_OOD interval is not. Text: "The difference is above 0 but
   the out-of-distribution improvement is not measurably above 0.", followed for the text task
   only by "This is not the paper's effect."
6. Thinking helps less out of distribution: the Δ interval is below 0. Text: "Thinking helps
   less out of distribution." If the mean of I_OOD is below 0, the text is instead "Thinking
   does not help out of distribution on average; its effect there is smaller than in
   distribution."
7. No measurable difference: otherwise. Text: "No measurable difference."

For MNIST and regression outcomes 3, 4 and 5 make no reference to the paper, for the reason
given under outcome 2.

For MNIST the G5 outcome is that of level 0.2; levels 0.15 and 0.3 are reported with their
intervals and no outcome.

### 20.3 Out-of-distribution settings

MNIST. The test images (10 000) noised once at three levels above the training level 0.1, each
with its own fixed generator, with the noise of section 17.2 (`mnist.add_noise` with
`mnist.alpha_bar(level)`); thinking starts from the noisy image and runs the evaluated inference
loop without noise, as in section 19.2. The model is not told the level, and α is not changed.

| Level | Role | ᾱ | √ᾱ | √(1 − ᾱ) | Noise seed |
|---|---|---|---|---|---|
| 0.1 | in distribution (section 19) | 0.89702 | 0.9471 | 0.3209 | 40 001 |
| 0.15 | additional | 0.78836 | 0.8879 | 0.4600 | 40 002 |
| 0.2 | primary | 0.65972 | 0.8122 | 0.5833 | 40 003 |
| 0.3 | additional | 0.39587 | 0.6292 | 0.7773 | 40 004 |

- 0.2 is the primary level: it is the paper's test level for images (§4.3, training at 0.1),
  and section 17.2 named it as the out-of-distribution level of G5.
- 0.15 and 0.3 are a smaller and a larger shift, so that the improvement can be read against the
  size of the shift; they are reported without an outcome.
- No level of 0.4 or above: at 0.4 the clean image enters with weight √ᾱ = 0.4404 and the noise
  with weight √(1 − ᾱ) = 0.8978.
- The noise seeds are new fixed seeds next to those of section 17.5 (40 000 and 40 001), below
  every training and evaluation seed.

Regression. The out-of-distribution split of section 16.1: 4 096 examples with x sampled
uniformly in [4, 9) and y = ±√x, from its own generator of the data seed 0. Initial candidates
N(0, s²) with s = 1.4565, the training-split value, as in distribution.

- The range adjoins the training range [0.25, 4) on the side away from x = 0, where the branches
  meet and r, normalized by √x, is ill-conditioned.
- The targets reach |y| = 3, 1.5 times the largest training |y| (2), with branch separation
  2√x from 4 to 6, so the shift is in both x and the scale of y.

Text. The out-of-distribution block of section 18.1: 55 770 characters of Pride and Prejudice,
in the 435 non-overlapping windows of 128 used by the final runs, initial logits N(0, 1). The
final runs' BPC on it at 4 steps (section 18.9) uses other initial logits (`ood_initial`), so
it differs from the G3 value at 4 steps within noise, as on the test split (section 19.5).

### 20.4 Models

Included: the models whose inference is the thinking loop, so that error after 1 and after 64
steps is defined, as in section 19.2: the regression EBTs (b) `ebt_mse`, (c1) `ebt_contrastive`,
(c2) `ebt_combined` and (c3) `ebt_regularized`; the MNIST EBT; the text EBT.

Not included:

- the baselines (a), the one-pass MNIST denoiser and the causal Transformer, and (a2) the MDN: they
  predict in one forward pass and have no step count;
- (c4) IBC: its inference is the derivative-free optimizer, with no gradient step count. Its
  candidates are also confined to the bounds of the training targets widened by 5%, about
  ±2.20 in the original units, so for x above about 4.84 neither branch can be reached;
- (c5) IRED: its inference is the fixed annealed schedule of section 16.8 (10 landscapes with 5
  steps each), not a count of thinking steps, and its prediction is clamped to ±2√ᾱ₀ in
  standardized units, −2.86 to 2.88 in the original units, so the negative branch is out of
  reach above x ≈ 8.19 and the positive branch above x ≈ 8.30.

### 20.5 Results

Measured on 24 November 2026, on the final checkpoints of seeds 0–4. The tables are copied
exactly from the report files `results/text/g5/full/table.md`, `results/mnist/g5/full/table.md`
and `results/regression/g5/full/table.md`; the values with their per-seed lists are in `g5.json`
in the same folders. I = 1 − e₆₄ / e₁ per checkpoint and Δ = I_OOD − I_ID per seed (section
20.2); mean over seeds ± half-width of the 95% t-interval. The outcome texts are those the report
wrote. The rule compares 1 step with 64 steps, the comparison pre-registered in section 20.2; the
error at the evaluated step count is reported for reference only.

Text (`results/text/g5/full/table.md`):

| model | out of distribution | I_ID | I_OOD | Δ | outcome |
|---|---|---|---|---|---|
| ebt | split | -0.0095 ± 0.0060 | -0.0003 ± 0.0074 | 0.0092 ± 0.0101 | Thinking degrades the result in distribution and out of distribution on average; the relative degradation out of distribution is not measurably different. This is not the paper's effect. |

bpc at 1 step, at the evaluated step count and at 64 steps:

| model | out of distribution | data | 1 | trained | 64 |
|---|---|---|---|---|---|
| ebt | split | in distribution | 2.3208 ± 0.0218 | 2.3318 ± 0.0222 (4 steps) | 2.3344 ± 0.0215 |
| ebt | split | out of distribution | 2.6126 ± 0.0548 | 2.6121 ± 0.0610 (4 steps) | 2.6131 ± 0.0611 |

MNIST (`results/mnist/g5/full/table.md`):

| model | out of distribution | I_ID | I_OOD | Δ | outcome |
|---|---|---|---|---|---|
| ebt | noise 0.15 (no decision) | -10.2741 ± 0.9499 | -3.5816 ± 0.4285 | 6.6925 ± 0.5330 | - |
| ebt | noise 0.2 | -10.2741 ± 0.9499 | -0.2149 ± 0.1340 | 10.0592 ± 0.8272 | Thinking degrades the result in both; the relative degradation out of distribution is smaller. |
| ebt | noise 0.3 (no decision) | -10.2741 ± 0.9499 | 0.5412 ± 0.0656 | 10.8153 ± 0.9503 | - |

psnr at 1 step, at the evaluated step count and at 64 steps:

| model | out of distribution | data | 1 | trained | 64 |
|---|---|---|---|---|---|
| ebt | noise 0.15 (no decision) | in distribution | 27.6317 ± 0.0536 | 27.0003 ± 0.0307 (2 steps) | 17.1189 ± 0.3812 |
| ebt | noise 0.15 (no decision) | out of distribution | 23.6533 ± 0.1295 | 25.0057 ± 0.0604 (2 steps) | 17.0532 ± 0.3755 |
| ebt | noise 0.2 | in distribution | 27.6317 ± 0.0536 | 27.0003 ± 0.0307 (2 steps) | 17.1189 ± 0.3812 |
| ebt | noise 0.2 | out of distribution | 17.6727 ± 0.1785 | 21.0193 ± 0.3113 (2 steps) | 16.8408 ± 0.3468 |
| ebt | noise 0.3 (no decision) | in distribution | 27.6317 ± 0.0536 | 27.0003 ± 0.0307 (2 steps) | 17.1189 ± 0.3812 |
| ebt | noise 0.3 (no decision) | out of distribution | 10.8204 ± 0.1481 | 12.4526 ± 0.3109 (2 steps) | 14.2262 ± 0.6804 |

Regression (`results/regression/g5/full/table.md`):

| model | out of distribution | I_ID | I_OOD | Δ | outcome |
|---|---|---|---|---|---|
| ebt_mse | split | -0.2932 ± 0.0208 | -0.0795 ± 0.0578 | 0.2137 ± 0.0726 | Thinking degrades the result in both; the relative degradation out of distribution is smaller. |
| ebt_contrastive | split | 0.1563 ± 0.1137 | -0.6714 ± 0.5500 | -0.8277 ± 0.4422 | Thinking degrades the result out of distribution only. |
| ebt_combined | split | -0.2539 ± 0.0169 | -0.0113 ± 0.0400 | 0.2426 ± 0.0410 | Thinking degrades the result in distribution and out of distribution on average; the relative degradation out of distribution is smaller. |
| ebt_regularized | split | -0.1150 ± 0.0844 | -0.9601 ± 2.1183 | -0.8451 ± 2.0633 | Thinking degrades the result in distribution and out of distribution on average; the relative degradation out of distribution is not measurably different. |

branch_distance at 1 step, at the evaluated step count and at 64 steps:

| model | out of distribution | data | 1 | trained | 64 |
|---|---|---|---|---|---|
| ebt_mse | split | in distribution | 0.7574 ± 0.0119 | 0.9794 ± 0.0009 (4 steps) | 0.9794 ± 0.0012 |
| ebt_mse | split | out of distribution | 0.8363 ± 0.0187 | 0.9025 ± 0.0636 (4 steps) | 0.9032 ± 0.0640 |
| ebt_contrastive | split | in distribution | 65.5789 ± 11.4427 | 58.4247 ± 18.7188 (4 steps) | 55.4700 ± 13.0901 |
| ebt_contrastive | split | out of distribution | 16.7662 ± 4.1104 | 33.6809 ± 9.9128 (4 steps) | 27.4973 ± 7.3748 |
| ebt_combined | split | in distribution | 0.7801 ± 0.0111 | 0.9781 ± 0.0021 (4 steps) | 0.9781 ± 0.0019 |
| ebt_combined | split | out of distribution | 0.8468 ± 0.0163 | 0.8584 ± 0.0468 (4 steps) | 0.8567 ± 0.0496 |
| ebt_regularized | split | in distribution | 2.7277 ± 0.1224 | 3.0304 ± 0.2823 (4 steps) | 3.0438 ± 0.3192 |
| ebt_regularized | split | out of distribution | 0.8462 ± 0.0505 | 0.9464 ± 0.2483 (4 steps) | 1.6253 ± 1.6566 |

Reading of "on average" in the outcome texts (outcome 3 of section 20.2), checked against the
intervals:

- Text: the in-distribution degradation is decided on its interval (I_ID −0.0095 ± 0.0060, below
  0); the out-of-distribution degradation is on its mean only (I_OOD −0.0003 ± 0.0074, an
  interval that contains 0).
- Regression `ebt_combined`: in distribution on its interval (I_ID −0.2539 ± 0.0169); out of
  distribution on its mean only (I_OOD −0.0113 ± 0.0400).
- Regression `ebt_regularized`: in distribution on its interval (I_ID −0.1150 ± 0.0844); out of
  distribution on its mean only (I_OOD −0.9601 ± 2.1183).

The outcomes without "on average", MNIST at noise 0.2 and regression `ebt_mse`, have both the
I_ID and the I_OOD interval below 0. Regression `ebt_contrastive` (outcome 4) has its I_OOD
interval below 0 and its I_ID mean above 0. The answer to G5 and descriptive observations that
the rule does not decide are in questions.md (G5).

## 21. text8 data (v1.1)

text8 is the main dataset of v1.1 ([design.md section 4.2](design.md#42-data)). This
section describes the data only; no v1.1 model has been trained on it yet. The code is in
`tasks/text8.py`.

### 21.1 Source and checks

text8 is the first 100 000 000 bytes of the cleaned English Wikipedia text of M. Mahoney, "About
the Test Data" (<https://mattmahoney.net/dc/textdata.html>, [text8]), in 27 symbols: a to z and
the space. `download(directory)` fetches <http://mattmahoney.net/dc/text8.zip> into
`data/text8/` and extracts the file `text8`; `data/` is not stored in the repository. Every
download makes all the checks below; every read checks the SHA-256 only.

| File | Size | SHA-256 |
|---|---|---|
| `text8.zip` | 31 344 016 bytes | a6640522afe85d1963ad56c05b0ede0a0c000dddc9671758a6cc09b7a38e5232 |
| `text8` | 100 000 000 characters | 6e890197040d37d85beb962ae1f041ff1d9a9ca8d20c7d99c85027eebf51dca7 |

The zip must hold the one member `text8`; the extracted text must have exactly 100 000 000
characters, all among the 27 symbols, and no two consecutive spaces. A file with another size or
checksum is refused. The files downloaded on 25 November 2026 passed every check. The text
starts with a space (" anarchism originated as a term of abuse").

### 21.2 Split

The first 90 000 000 characters are the training split, the next 5 000 000 the validation split and
the last 5 000 000 the test split (`split_text8`). This is the 90M/5M/5M consecutive split stated by
[BFN] and used by [D3PM] (Austin et al.; its appendix prints the validation size as 500000,
presumably a typo for 5000000), [SEDD] and [MD4]; UDLM [2412.10193] trains on the first 90M
characters and evaluates on the final 5M, which it calls validation ([design.md section
4.9](design.md#49-pre-registration), the decisions outside the list). The vocabulary is the 27
symbols of the training split sorted by code point, the space first; uniform prediction gives log2
27 = 4.755 bits per character.

### 21.3 Evaluation windows

The context is 256 characters ([design.md section 4.9](design.md#49-pre-registration), item 3).
Validation, test and out-of-distribution BPC are computed on non-overlapping windows of 256
characters over the whole split, with the function of the v1.0 text task
(`tasks/characters.py: evaluation_windows`, section 18.2): row i holds characters
[256 i, 256 (i + 1)) as context and the next character of each position as target, so a split of
N characters gives floor((N − 1) / 256) rows. BPC is the mean over every predicted character,
the space included, over the 27 symbols.

The remainder: a split of 5 000 000 characters gives 19 531 rows and 4 999 936 predicted
characters. The first character of the split is context only and is never predicted, and the 63
characters after the last predicted one are not used, so 64 characters of each 5 000 000 are not
predicted. The out-of-distribution text below (660 222 characters) gives 2 578 rows and 659 968
predicted characters; its first character and its last 253 are not predicted. The early
positions of every window have a short context, the same for every model.

### 21.4 Subsets for C5

The C5 subsets are nested prefixes of the training split: the subset of N characters is the first
N characters of the 90 000 000-character training split (`subset(train, size)`;
[design.md section 4.9](design.md#49-pre-registration), item 15). Between two points of the
unique-data axis only the amount of data changes; random blocks would add a second source of
variation that needs several draws. The sizes follow item 5 (the compute marks) and are not fixed
here. No subset overlaps the validation or test split, since both lie after the training split.

### 21.5 Out-of-distribution text

The out-of-distribution text is Pride and Prejudice, the novel of the v1.0 rule (section 18.1,
steps 1 to 4: the body between the Gutenberg markers, from the line after "Chapter I.]", with the
illustration markers removed; `tasks/characters.py: gutenberg_novel`), mapped onto the 27 symbols by
the rules of `wikifil.pl`, the script that made text8 (Appendix A of the page above;
`tasks/text8.py: map_out_of_distribution`). The applicable lines of the script:

```perl
# convert to lowercase letters and spaces, spell digits
$_=" $_ ";
tr/A-Z/a-z/;
s/0/ zero /g;
s/1/ one /g;
s/2/ two /g;
s/3/ three /g;
s/4/ four /g;
s/5/ five /g;
s/6/ six /g;
s/7/ seven /g;
s/8/ eight /g;
s/9/ nine /g;
tr/a-z/ /cs;
chop;
print $_;
```

In order: the text is padded with a space on each side; the capitals A to Z become a to z; each
digit becomes its English name with a space on each side; every character other than a to z
becomes a space, and every run of such characters one space; the last character, then always a
space, is removed, so the text starts with a space and does not end with one. Letters outside A
to Z, such as ê, à, é and œ, are not lowercased and become spaces. The other lines of the script
handle the XML and wiki markup of the Wikipedia dump and do not apply to the novel: the input
record separator `$/=">"` (the novel contains no ">", so it is one record), the selection of the
`<text ...>` elements, `#redirect` pages, the removal of tags, the decoding of `&amp;`, `&lt;`
and `&gt;` and the removal of the remaining `&...;` entities (the novel contains no `&`),
`<ref ...>` references, XHTML tags, `[http:` links, image options, `[[image:` and `[[category:`
links, language links, the wiki URL, `{{...}}` templates and `{...}` tables. The removal of the
brackets (`s/\[//g` and `s/\]//g`) would delete the novel's 35 `]` characters (it has no `[`);
each stands between a line break or a space and a line break, inside a run of characters other
than letters and digits, so deleting it gives the same output as making it a space, and the rule
is not applied.

Measured: the novel has 688 551 characters and the mapped text 660 222, with SHA-256
8ba28b0acb3eb3f4689a7be892e2884849aa4585929b079a534dc2748a080e5a (UTF-8). The mapping changes
53 550 characters of the novel (7.78%): 13 448 capitals lowercased, 9 digits spelled out, 13 637
line breaks and 25 023 other characters made spaces or merged into a neighbouring space (9 493
commas, 6 203 full stops, 4 255 Unicode quotes, 1 661 semicolons, 1 258 hyphens, 934
underscores, 475 question marks, 424 exclamation marks, 201 colons, 35 `]`, 18 `/`, 18 `*`, 17
`(`, 17 `)` and 14 non-ASCII letters), and 1 433 spaces removed by the squeeze. A character
counts as unchanged if it is a letter a to z, or the one space of a stretch between two letters
(A to Z or a to z) or digits that holds a space and becomes the single space of the output
(`unchanged_characters`). The whole mapped text is evaluated; it is not cut to the length of the
test split.

## 22. FLOP accounting (v1.1)

Equal training FLOPs is the primary condition of the v1.1 comparisons
([design.md section 4.1](design.md#41-conditions)). This section states what is counted,
the count of each family and kind of step as read from the code (`compute/flops.py`), and how
the count is checked. No v1.1 run has been made with it yet.

### 22.1 The configuration of the text EBT, flag by flag

The v1.1 text EBT follows the S2 text configuration of the authors' code, as in v1.0. The flags,
named as in `model/nlp/ebt.py` of the authors' repository (commit 19420cb), with the value this
project uses and where it is set. "Where" names the v1.0 code, `experiments/text_lm.py:
thinking_config`; a v1.1 run passes its `ThinkingConfig` to `FamilyConfig.ebt_v1_1`
(`tasks/families.py`, section 25.1); the v1.1 runner builds it with the values of this table
(`experiments/protocol_config.py: S2_THINKING`, with α from tuning; section 23.7).

| Flag | Value | Where | Source |
|---|---|---|---|
| `truncate_mcmc` | on: only the last step keeps its second-order graph and has a loss | `ThinkingConfig.mode` = `s2` (`experiments/text_lm.py: thinking_config`) | section 6.2; corrections 13.1 to 13.4 |
| `no_mcmc_detach` | on: no detach between steps | the same | section 6.2 |
| `randomize_mcmc_num_steps_min`, `randomize_mcmc_num_steps` | k_min 2, R 3: k uniform in {2, 3, 4}, drawn once per optimizer step (section 23.1) | `STEPS_MIN`, `STEPS_MAX` | sections 8.2 and 18.4 (D9) |
| `mcmc_replay_buffer` | on, capacity 192 per process (3 optimizer steps of its 16 × 4 fresh rows), fraction 0.5 | v1.1: 3 × the fresh rows of one optimizer step, fraction 0.5 (`FamilyConfig.ebt_v1_1`, which calls `ReplayConfig.for_batch`); v1.0: `REPLAY = ReplayConfig()`, 192 rows | sections 9 and 18.4 (U2), D17 |
| `norm_pred` | on: a learnable RMSNorm over the vocabulary after every step | `TextEnergy.after_step` | sections 4.1 and 18.4 (D7) |
| `scale_alpha_with_energy` | on: α · exp(E / 9) | `energy_scaled_step=True` | sections 10 and 18.4 (D7) |
| `langevin_dynamics_noise` | σ = 3 in training, none at inference | `LANGEVIN_STD` | sections 7 and 18.4 (D4) |
| `randomize_mcmc_step_size_scale` | r = 2 | `STEP_SIZE_JITTER` | sections 8.1 and 18.4 |
| `mcmc_step_size_learnable` | off: α fixed | `ThinkingConfig.step_size_learnable` default | section 18.4 (Table D.4) |

The other flags of the S2 script (`job_scripts/nlp/pretrain/ebt_s2.sh`), with their meaning in
`train_model.py` and `model/nlp/ebt.py` and this project's counterpart. Of these, `mcmc_num_steps`
and `ebt_type` (the step-index token in every sequence) and `context_length` change the matrix
products of a row, and so the FLOP count of section 22.3; the batch flags change only the rows of
an optimizer step; the others change no product.

| Flag | Value | This project | Source |
|---|---|---|---|
| `mcmc_num_steps` | 1: one energy landscape (with `time_embed`, the number of landscapes) | one step-index token, `STEP_TOKENS` = 1 | sections 11 and 13.2 |
| `ebt_type` | "time_embed": a learned embedding of the landscape index | `TextEnergy.step_embedding` | section 13.2 |
| `normalize_initial_condition` | on: the candidate is made a probability distribution at every step | the softmax of `TextEnergy.transform_candidate` | sections 4.1 and 13.1 |
| `denoising_initial_condition` | "random_noise": initial logits from N(0, 1) (`gaussian_random_noise_scaling` 1) | `text_lm.initial_logits` | sections 4.1 and 18.4 |
| `mcmc_step_size` | 0.5 | α from the search grid | section 18.5 (D8) |
| `context_length` | 256 | 256 in v1.1 (128 in v1.0) | design.md section 4.9, item 3 |
| `peak_learning_rate`, `warm_up_steps`, `max_steps`, `max_scheduling_steps`, `min_lr_scale` | 0.0012; 10 000; 1 000 000; 1 000 000; 10 | v1.0: warm-up 10%, cosine to lr / 10 over T steps; v1.1: section 23.2 | D13 |
| `weight_decay`, `gradient_clip_val` | 0.01; 1.0 | the same | section 18.4 |
| `gpus`, `batch_size_per_device`, `accumulate_grad_batches` | "-1" (4 GPUs); 16; 4: 256 per optimizer step | design.md section 4.9, item 6 | D15, D16 |
| `set_matmul_precision` | "medium" | strict float32 | D14 |
| `tokenizer`, `pretokenize_dataset`, `dataset_name`, `num_workers`, `validation_split_pct`, `val_check_interval` | GPT-NeoX-20B; on; "fineweb"; 12; 0.0005; 15 000 | characters of text8, validation every T / 10 steps in v1.0 | sections 18.1 and 21 |
| `wandb_project`, `log_model_archi`, `log_gradients`, `wandb_watch` | logging only | `training/log.py` | section 23.5 |
| `run_name`, `modality`, `model_name`, `model_size`, `is_slurm_run` | "ebt-xxs-bs=256_s2_lr=0.0012"; "NLP"; "ebt" and "xxs", both cut from the run name; set by Slurm array jobs only | the run's name in its run record (`RunRecord.experiment`); text only; the family (`Family.EBT`); the size of item 2, of which 384 × 6 is the xxs shape (D5); none, a run is one process | sections 18.3 and 23.7, D5 |

Every flag the script passes (41: `run_name`, `modality`, `model_name`, `model_size`,
`pretokenize_dataset`, `tokenizer`, `no_mcmc_detach`, `mcmc_replay_buffer`, `truncate_mcmc`,
`langevin_dynamics_noise`, `normalize_initial_condition`, `ebt_type`,
`denoising_initial_condition`, `mcmc_step_size`, `randomize_mcmc_step_size_scale`,
`randomize_mcmc_num_steps`, `randomize_mcmc_num_steps_min`, `mcmc_num_steps`, `norm_pred`,
`scale_alpha_with_energy`, `context_length`, `gpus`, `peak_learning_rate`,
`batch_size_per_device`, `accumulate_grad_batches`, `gradient_clip_val`, `weight_decay`,
`min_lr_scale`, `max_steps`, `max_scheduling_steps`, `warm_up_steps`, `dataset_name`,
`num_workers`, `validation_split_pct`, `val_check_interval`, `wandb_project`, `log_model_archi`,
`log_gradients`, `set_matmul_precision`, `wandb_watch`, `is_slurm_run`) is in one of the two
tables; `mcmc_step_size_learnable`, which the script leaves at its default, is in the first.

The repository of the authors may differ from the runs of the paper: `norm_pred` and
`scale_alpha_with_energy` are not in Table D.4 and may be later additions (D7).

### 22.2 What is counted

The FLOPs of every family are the executed matrix-product FLOPs, 2 · a · b · c for each product
of an (a, b) and a (b, c) matrix, for every product the implementation computes, in training
and in inference ([design.md section 4.9](design.md#49-pre-registration), item 4, fixed on
25 November 2026). Attention entries that a mask later removes are counted, since their products
are computed; the EBT's soft input embedding, the candidate distribution over the vocabulary
times the V × D map, is counted. Element-wise operations (RMSNorm, SiLU, softmax, rotary
positions, noise, the thinking update) and index lookups (the token embedding of both models)
are not counted, for every family alike. Reason: this is what
`torch.utils.flop_counter.FlopCounterMode` counts, so the analytic count and the measured count
can be required to agree exactly.

Agreement rule: the analytic count must equal the measured count exactly, per kind of step, at every
size tested; a difference is an error in the formula, which is found and fixed, not absorbed by a
tolerance. `tests/test_flops.py` checks this for both families on the CPU in float64, at the three
sizes used when the formulas were written and at a held-out size (another held-out size was run
once; section 22.3), for the forward pass, the inference step, the second-order step and a training
call of three steps.

### 22.3 The counts

Notation: D the width, d the depth, V the vocabulary, S the sequence length, P = 1 the EBT's
step-index token, h = m · D the SwiGLU width with m = `FFN_MULTIPLIER` (4 in `config.py`). Per
token and block, the linear maps cost ℓ = 2D · 3D (query, key and value) + 2D · D (output)
+ 3 · 2D · h (gate, up, down) = 2 (4 + 3m) D² (`linear_per_token`), which is 32 D² with m = 4. An
attention of q query positions over k key positions costs 2 · 2 · q · k · D summed over the heads
(the scores and the weighted values). All counts are per row; a batch of B rows costs B times as
much.

Autoregressive model (`CausalTransformer`): forward F_AR = d · (S · ℓ + 4 S² D) + 2 S D V (the
output map). One training step is F_AR + 2 F_AR = 3 F_AR: the backward pass computes both
operands of every product; the first block's input gradient is needed, because its input
depends on the embedding. The generation count per character, with and without the key-value
cache, is in section 25.7; it uses the forward count at a given length.

EBT (`TextEnergy`), split layout (§C.3, the layout of every run): the observed stream has
T = P + S positions, each attending causally within the stream; each of the S predictions
attends to the T observed keys (all computed, the later ones masked) and to its own key, whose
score is an element-wise product and is not counted. The parts of one forward pass:

| Part | FLOPs |
|---|---|
| observed linear maps, O_ℓ | d · T · ℓ |
| observed attention, O_a | d · 4 T² D |
| predicted linear maps, P_ℓ | d · S · ℓ |
| predicted attention, P_a | d · 4 S T D |
| soft input embedding, E | 2 S V D |
| energy head, H | 2 S D |

F = O_ℓ + O_a + P_ℓ + P_a + E + H.

The three counted passes of `PassCount` (section 6.3) and what each costs:

- forward: F, one energy evaluation;
- backward, the gradient of the energy with respect to the candidate: G = P_ℓ + P_a + E + H.
  Only the products on the path from the candidate are differentiated, each once, for the
  operand that depends on the candidate; the observed stream does not depend on it;
- second order, what the loss adds when it reaches the weights through that gradient:
  X = 4 (P_ℓ + P_a + E) + c_H · H + 2 [(d − 1)(T ℓ + 4 T² D) + 6 T D²], with c_H = 3 when the
  step size is energy-scaled (`energy_scaled_step`, α · exp(E / 9), the text EBT) and c_H = 1
  otherwise. On the path from the candidate every product runs four more times: the double
  backward of the gradient, with respect to the incoming gradient and to the weight, and the
  ordinary backward of the forward activations that the gradient uses, with respect to the
  input and to the weight. The factor 4 does not depend on the energy-scaled step: the double
  backward needs the derivatives of those activations whether or not the loss also reaches the
  energy. The energy head runs once more (the double backward with respect to its weight; its
  incoming gradient is the constant 1, which needs none); only with the energy-scaled step does
  the loss reach the energy itself, and the head's ordinary backward adds two more. The observed
  stream gets the ordinary backward only (two products each), through the keys and values the
  predictions attend to; in the last block only its query, key and value map
  (2 · T · D · 3D = 6 T D²) is on that path, since the last block's observed attention, output map
  and feed-forward feed no energy. The term that depends on the path through exp(E / 9) is
  therefore 2H, the difference between c_H = 3 and c_H = 1.

The kinds of step (`energy/thinking.py`):

| Kind | Graph | FLOPs per row |
|---|---|---|
| second-order training step | `create_graph=True`, the loss through it | F + G + X |
| input-gradient-only training step | `create_graph=False` | F + G |
| inference step | none | F + G |
| final energy | none | F |

An inference step and an input-gradient-only step execute the same products. A training call of k
steps costs k (F + G) + n X, with n the second-order steps of the mode (`training_call_flops`): n =
1 in S2 (the last step only), n = k in S1 (detached between steps, a loss at every step) and in the
full unroll (no detach, the loss at the last step); in the full unroll the products through the
earlier steps' gradients are those of their own second-order steps, so its count equals that of S1.
The losses, the replay buffer, gradient clipping and the optimizer add no matrix product, and
neither do the other thinking settings: the step size, its jitter, a learnable α (checked against
the measured count), the Langevin noise and the step range act element-wise or through the drawn
step count. The EBT's step counter (`ebt_step_counter`, through `check_objective`) raises for
an objective with a contrastive or energy-regularization weight, whose energy of the target adds
a forward pass and a backward pass to the weights that `PassCount` records like the thinking
passes.

Full layout (§C.4): one sequence of U = P + 2S positions with a square mask, so every linear map
runs over all U positions and every attention product is U × U:

- F = d (U ℓ + 4 U² D) + E + H.
- G = d (U ℓ + 8 U² D) + E + H. The linear maps are differentiated once, over the whole
  sequence, since the input of every block mixes both streams; each of the two attention
  products of a block (the scores Q Kᵀ and the weighted values) has both operands depending on
  the candidate, so its backward takes both: 2 · 4 U² D = 8 U² D per block.
- X = 4 d U ℓ + 24 d U² D + 4 E + c_H · H. The linear maps and the soft embedding run four more
  times, as in the split layout. Each attention product runs six more times: the double
  backward of each of its two first-backward products takes two products (with respect to the
  incoming gradient and to the other operand), 4, and the ordinary backward of the forward
  product takes both operands, 2; 6 · 4 U² D = 24 U² D per block. As in the split layout, only
  c_H depends on the energy-scaled step.

What runs (2026-12-03): the engine counts a run's training FLOPs optimizer step by optimizer
step with the family's step counter (`FamilyAdapter.step_counter`: `ebt_step_counter`,
`autoregressive_step_counter`), from the step's rows and drawn step count, and the evaluation with
`evaluation_flops`. These equal the example passes times the counts per row, forward passes · F
+ backward passes · G + second-order passes · X (for the autoregressive model F_AR and 2 F_AR,
with no second-order pass), which the tests check against the passes a batch records
(`ebt_unit_flops`) and the measured count. The step count is charged as drawn, since every call
records its own passes. The replay buffer adds rows: each fresh batch of
B rows is extended with min(⌊0.5 B⌋, rows stored) replayed rows, which go through every step, and
the passes are counted per row, replayed rows included (`EBTObjective.batch_loss`).

Compute marks: the FLOPs of a mark are those of the trunk up to the start of its cool-down plus
its own branch, as if it were a standalone run: the protocol's mark, which the schedule's trunk
point and branch reach (`training/schedule.py`); the machine cost of the trunk and
all its branches is a separate number (`total_flops`): each `final` and `c5` mark record holds the
run's machine FLOPs up to that mark (`machine_flops`, from the cooled-down states, which keep the
trunk point of their branch), and the report gives, per stage and family, the runs and the total
and mean of their machine FLOPs, a run's being that of its last mark (`text8_report.machine_flops`;
2026-12-01).

Measured at the three sizes used when the formulas were written, analytic and `FlopCounterMode`
counts, equal (B rows, split layout, S2 with the energy-scaled step):

| V, D, d, head width, B, S | forward | inference step | second-order step | training call, k = 3 |
|---|---|---|---|---|
| 5, 8, 1, 4, 2, 3 | 31 040 | 44 672 | 105 248 | 194 592 |
| 7, 12, 2, 4, 1, 5 | 108 672 | 158 592 | 427 272 | 744 456 |
| 6, 16, 3, 8, 3, 4 | 692 160 | 1 001 280 | 2 794 176 | 4 796 736 |

The autoregressive model at the same sizes: forward 13 344, 49 320 and 306 432; training step
40 032, 147 960 and 919 296. `tests/test_flops.py` also checks the full layout at these sizes,
and every mode (S2, S1, full unroll) with and without the energy-scaled step, for calls of 1, 2
and 3 steps.

Held-out sizes, not used when the formulas were written, analytic and measured counts equal for
every kind and both families:

| Size | EBT forward | EBT inference and input-gradient-only step | EBT second-order step | EBT training call, k = 3 | autoregressive forward | autoregressive training step |
|---|---|---|---|---|---|---|
| (a) V 11, D 32, d 4, head width 8, B 2, S 16 | 9 249 792 | 13 747 200 | 39 281 152 | 66 775 552 | 4 478 976 | 13 436 928 |
| (b) V 27, D 256, d 6, head width 64, B 1, S 256, P 1 | 7 268 734 976 | 10 897 856 512 | 31 682 347 008 | 53 478 060 032 | 3 627 417 600 | 10 882 252 800 |

Size (a) is in `tests/test_flops.py`. Size (b) is width 256, depth 6, head width 64, at the v1.1
context 256; it ran on 25 November 2026 on the CPU in float64 in 2 s and is not part of the default
test suite. From the repository root:

```sh
python -c "import sys; sys.path.insert(0, 'tests'); import test_flops as t; size = (27, 256, 6, 64, 1, 256); t.assert_ebt_kinds(size, 'split'); t.assert_autoregressive_kinds(size)"
```

### 22.4 The cost of an EBT training call against an autoregressive training step

Analytic, no runs: the FLOPs of one EBT training call (split layout, S2 with the energy-scaled step,
k steps, the replay buffer as configured) divided by one autoregressive training step, at context S
= 256 and V = 27, for candidate model sizes of design.md section 4.9, item 2, which is open (head width 64). The replay
buffer, once full, extends each batch of B fresh rows by ⌊0.5 B⌋ replayed rows, so a call costs 1.5
rows per fresh row; the autoregressive step has none.

Formulas, per fresh row: this project's rule 1.5 · [k (F + G) + X] / (3 F_AR), with F, G, X and
F_AR of section 22.3; this project's reading of the paper's convention (D.5), for this table only,
1.5 · [(k − 1) · 12 N + 20 N] / (6 N), with N the non-embedding parameters, which cancel: a
second-order step is (F + B + B) × 2 = 10N × 2 per token, a Transformer++ step 6N. D.5 states the
second-order step only; charging each input-gradient-only step F + B = (2N + 4N) × 2 = 12N per
token is this project's reading, not stated by the paper; it stays in this table as that
reading. The sensitivity of section 22.5 charges the literal D.5 convention instead: F + B + B =
20N per observed token for every thinking step, 20N × k per observed token per call of k steps,
replayed rows included (owner, 2026-11-28, correcting the 20N per call of the same day: D.5 gives
F + B + B per second-order step and says that more steps and the replay buffer use more FLOPs).
Per fresh row that is 1.5 · 20 k N / (6 N) = 5k (10, 15 and 20 at k = 2, 3 and 4), in units of
6N per token, the Transformer++ step as D.5 counts it, not of the autoregressive model's executed
count 3 F_AR, the unit of the table's other columns; the two cannot be divided into each other.

| Size (D × d) | rule, k = 2 | rule, k = 3 | rule, k = 4 | D.5, k = 2 | D.5, k = 3 | D.5, k = 4 |
|---|---|---|---|---|---|---|
| 128 × 4 | 5.795 | 7.296 | 8.798 | 8.000 | 11.000 | 14.000 |
| 256 × 6 | 5.869 | 7.371 | 8.874 | 8.000 | 11.000 | 14.000 |
| 384 × 6 | 5.870 | 7.372 | 8.874 | 8.000 | 11.000 | 14.000 |
| 512 × 8 | 5.905 | 7.407 | 8.909 | 8.000 | 11.000 | 14.000 |

The step count is drawn uniformly from {2, 3, 4}, so the expected ratio is that of k = 3. Under
this project's rule the EBT's forward pass costs about 2.00 autoregressive forward passes (the two
streams), its candidate gradient about 0.50 of its forward pass (only the predicted stream is
differentiated) and its second-order addition about 2.8 to 2.9 of its forward pass, so the rule
gives lower ratios than D.5, which charges the whole doubled sequence at every pass.

In absolute FLOPs, the literal D.5 count, 20 N k S per row, over this project's count of the
same call, k (F + G) + X per row (the repository's adapters: split layout, S2 with the
energy-scaled step, S = 256, V = 27, N the EBT's non-embedding parameters; the replayed rows,
1.5 per fresh row in both, cancel), is what the sensitivity's D.5 setting multiplies the EBT's
cost by: 1.38 to 2.11 at these sizes (owner, 2026-11-29).

| Size (D × d) | N | D.5 / rule, k = 2 | D.5 / rule, k = 3 | D.5 / rule, k = 4 |
|---|---|---|---|---|
| 128 × 4 | 1 049 883 | 1.379 | 1.642 | 1.816 |
| 256 × 6 | 6 295 067 | 1.514 | 1.808 | 2.003 |
| 384 × 6 | 14 161 179 | 1.572 | 1.878 | 2.080 |
| 512 × 8 | 33 563 675 | 1.594 | 1.906 | 2.113 |

Against the paper's 6.66 times for S1 at two steps (D.5, without replay): the same figure under
this project's rule, two second-order S1 steps, 2 (F + G + X) / (3 F_AR) without replay, is 5.724,
5.823, 5.824 and 5.871 at the four sizes.

### 22.5 Sensitivity to the FLOP rule

Decided 26 November 2026 ([design.md section 4.9](design.md#49-pre-registration), item 4). The C1
conclusions are recomputed with the EBT's training FLOPs under:

- the multipliers 0.5, 0.75, 1, 1.33 and 2 on this section's count;
- the literal convention of [EBT] Appendix D.5, which costs the EBT more: F + B + B = 10N FLOPs
  per token of the doubled sequence, with N the non-embedding parameters, that is 20N per
  observed token per thinking step (5 forward passes of 2N per doubled-sequence token; the 5 is
  this project's derivation), about 3.33 times a Transformer++ step per step and 6.66 times for
  S1 at two steps, as D.5 states, so 20N × k per observed token per training call of k steps
  (`paper_convention` on the thinking tokens); the tokens are the rows times the context,
  replayed rows included (owner, 2026-11-28; D.5 also says that more steps and the replay buffer
  use more FLOPs). The (k − 1) · 12N + 20N reading of section 22.4 is not used here;
- this section's count without the replayed rows, which costs the EBT less.

Under D.5 the EBT costs more than under this project's rule and without the replayed rows less:
one named alternative in each direction (design.md section 4.9, item 4).

For each direction the tipping point is reported: the multiplier at which the conclusion changes.
A value at a recomputed budget comes from linear interpolation in log FLOPs between the two
neighbouring cooled-down endpoints (the marks of section 23.2); there is no extrapolation beyond
the first or the last mark, and a budget outside them is reported as not measured.

In code (decided owner, 2026-11-28): each `final` record (`MarkResult`) carries what the
recounts need, counted by the engine from its steps: `flops_reached`, `flops_without_replay`
(every step's cost on its fresh rows only, the step's cost times fresh / rows, exact since every
count is per row) and `fresh_characters` with `replayed_characters` (the rows of D.5). The
thinking tokens of D.5, Σ rows · k · S over the steps counted, follow exactly from
`flops_reached`: the EBT's step cost is per row and affine in k (in S2 one second-order step and
k − 1 input-gradient-only steps), rows · (a + b k), so `flops_reached` = a · Σ rows + b · Σ rows ·
k, with a and b from the family's step counter, checked at every k of the S2 range
(`flop_sensitivity.thinking_rows`).

Each cooled-down endpoint is positioned at its nominal mark: under a multiplier c it lies at c ·
`mark_flops`, under D.5 and without the replayed rows at the recounted value times `mark_flops` /
`flops_reached`. A run stops at the step that reaches a mark's FLOPs from below, so
`flops_reached` falls short of `mark_flops` by less than one step: under 10⁻⁴ in ln FLOPs at the
full tier, far below the floors. With the endpoints at their marks the multiplier 1 reproduces
C1's comparisons exactly. The report prints the largest ln(`mark_flops` / `flops_reached`) of the
records, and says when a family's common W was taken at its floor over its ceiling
(`training/warmup.py`), where the runs at the smallest mark take few steps and the shortfall need
not be small. The comparison at a mark is at its nominal FLOPs; the EBT's value there under a
convention is `statistics.sensitivity.log_flop_interpolation` on each seed's positioned
endpoints, None outside them, and the whole C1 family is recomputed with it
(`tools/flop_sensitivity.py`). Under a multiplier below 1 the largest mark lies above every
endpoint, and under one above 1 the smallest below them: the EBT is not measured there.

The tipping point (`statistics.sensitivity.tipping_point`) walks the grid outward from 1 and
bisects between the last grid multiplier with the conclusion at 1 and the first with another
defined conclusion, in log multiplier to a resolution of 10⁻³, each evaluation a full
recomputation. A grid or bisection point whose conclusion is undefined (not measured, too few
seeds) is no change of conclusion: the walk stops there, and the report says that the conclusion
is measured only up to the multiplier before it; a bisection runs only between two defined,
different conclusions. "The conclusion" is the verdict of the rule configuration (section
24.6), so a tipping point is computed only where C1's comparisons, minimum-effect sources and
verdict table are fixed and the comparison's floor and minimum effect are known; otherwise the
report says which of them is open.

### 22.6 Generation counts

Each family is measured in its best exact implementation (design.md section 4.9, item 16, fixed
27 November 2026): the autoregressive model with its key-value cache, the EBT with its observed
stream cached across characters and its thinking run on the newest prediction only (section
25.6). The FLOPs of a C2 sample are split into generation and own score (section 25.7). The
authors' `inference/nlp/generate_text.py` recomputes the whole sequence for every new character
for both models ("TODO eventually add back kv caching"); the FLOPs of that setup are reported
beside every C2 count as a comparison line, computed analytically from the same formulas
(`autoregressive_generation_flops` without the cache, `ebt_uncached_generation_flops`), without
extra runs.

## 23. Training engine (v1.1)

The training loop of the v1.1 runs (`training/engine.py: train_to_marks`, `resume`), for every
family. The v1.0 experiments keep their own loop (`training/trainer.py: train`), which shares the
optimizer step with it. No v1.1 run has been made with it yet.

### 23.1 Accumulation and the draw rule

An optimizer step trains on one effective batch of B fresh windows (design.md section 4.7),
split into K micro-batches only to fit memory. The objective prepares the whole batch with every
random draw made once (`PreparedObjective.prepare`). For the EBT these are, in this order:

- the initial candidates;
- the replayed rows, min(⌊0.5 B⌋, rows stored), appended after the fresh rows;
- the step count k;
- the jitter of α;
- the Langevin noise of each step.

The micro-batches split the rows of that batch, fresh and replayed, into K contiguous parts as
equal as possible, and draw nothing on their own (`ThinkingLoop.draw` and `run_with`). The replay
buffer is updated once per optimizer step, after every micro-batch, with the final candidates of
the fresh rows (`PreparedObjective.complete`, `ReplayBuffer.store`; replayed rows are not stored
again). Each micro-batch's loss, a mean over its rows, is scaled by its share of the rows, 1/K
when the parts are equal, so the summed gradient is the gradient of the whole batch up to
floating-point rounding, replay and random k included: the micro-batch size does not change
the method (decided 26 November 2026). The authors' code draws k and the replayed rows
per device and per micro-batch (D15).

One optimizer-step function serves both loops (`training/accumulate.py: optimizer_step`):

1. the gradient of each micro-batch loss times its share, one backward pass at a time;
2. the gradient norm clipped to 1;
3. the AdamW step;
4. the schedule step.

The v1.0 `train` calls it with one micro-batch and share 1, with its own warm-up and cosine
schedule, so the v1.0 experiments reproduce their numbers within 1e-12.

### 23.2 Schedule and budget

Warm-up is a number of optimizer steps, the common W of both families, fixed by the rule of
design.md section 4.9, item 7, not tuned; the learning rate rises as (n + 1) / N_warmup at step n
(counted from 0), carried over from v1.0, where [Hägele] Eq. 1 uses n / N_warmup. Then the rate is
constant. The constant phase, the compute marks and the cool-down are in training FLOPs, the unit of
the budget. At each mark a cool-down branch of shape 1-sqrt [Hägele] runs from the trunk. [Hägele]
defines the schedule in section 3, Eq. 1 (warm-up, constant, then a cool-down shape f), and in
section 3.2 "the (1-sqrt) cooldown" over steps n of a run of N steps whose last N_decay steps cool
down as f(n, N, N_decay) = (1 − sqrt((n − (N − N_decay)) / N_decay)). Here, with φ the cumulative
training FLOPs at the start of an optimizer step, the branch from φ_start to the mark φ_end uses
lr(φ) = lr_max · (1 − sqrt((φ − φ_start) / (φ_end − φ_start))) (`training/schedule.py`).

The number of warm-up steps W is one value common to both families (decided 26 November 2026;
design.md section 4.9, item 7): at least 2 / (1 − β2) steps, the default of [Ma-Yarats] (linear
warm-up over 2 / (1 − β2) steps), used here as a floor: 2 000 at β2 = 0.999; and at most 20% of
the EBT's optimizer steps at the smallest mark, ending before its first cool-down (adapted from
the 20% cap of [Porian]; design.md section 4.9, item 7). If the lower bound exceeds the upper one,
that is recorded and W is not cut.

The rule is enforced in code before any training (`training/warmup.py: decide_warmup`, called by
every training stage of `text8_lm` for both families with the same W):

- floor = ⌈2 / (1 − β2)⌉, computed exactly in rational arithmetic on the decimal value of β2
  (in binary floating point 2 / (1 − 0.999) is 1999.999999999998); a W below it is refused;
- ceiling = ⌊0.2 · F₁ / C⌋, with F₁ the FLOPs of the smallest of the marks W is fixed with: the
  compute marks of item 5 and the scoring mark of tuning (`ProtocolConfig.warmup_marks`; decided
  owner, 2026-11-28), and C the EBT's largest
  optimizer-step cost (`engine.step_cost_bound`: every fresh row, the most replayed rows and the
  largest thinking step count). F₁ / C is the fewest optimizer steps the EBT can take up to the
  smallest mark, so the ceiling is never overstated (convention decided 27 November 2026); the
  autoregressive runs use the same ceiling, computed from the EBT's configuration;
- a W above the ceiling is refused, unless W equals the floor and the floor exceeds the ceiling;
  then W stands, and `warmup_floor_over_ceiling` is true in the run record (section 23.5);
- the warm-up robustness runs at W / 2 and 2 W (item 7, the stage `warmup-robustness`; ⌊W / 2⌋
  steps for an odd W) are exempt from the floor and the ceiling, and their run records say so
  (`warmup_exempt`); before any of their runs, both warm-ups are checked to end before the first
  cool-down for both families, by the arithmetic of `engine.check_warmup_fits` with each family's
  largest step cost, and each `RobustnessResult` records the common W it derives from;
- the W5 ablations train at the common W: one setting is changed at a time, so a component that
  changes the EBT's step cost (no replay buffer, S1, the full unroll) keeps the warm-up of the
  other runs; before any W5 run, W is checked to end before the first cool-down of W5's mark for
  every family and component, with the largest step cost of the family with the component
  changed;
- W does not move after tuning (owner, 2026-11-28): `tune` records W, its floor and ceiling and
  the marks it was decided over in each `TuningChoice`, and every later training stage decides
  it over the same marks and refuses a choice whose W or marks differ. A mark fixed after W (the
  C5 subset marks, C7's and W5's) must be one W admits: at least 5 · C · W FLOPs, the smallest
  mark whose ceiling is W, or, when W was taken as the floor over the ceiling, at least the
  smallest mark it was decided at (`warmup.smallest_admissible_mark`). A smaller one is refused
  before any work, naming the mark;
- `engine.check_warmup` still checks, per run, that the warm-up ends before the first cool-down.

The FLOPs of each optimizer step come from `compute/flops.py` with the rows and the step count
actually drawn (the family adapter's `step_counter(config, length)`, chosen once per run:
`flops.ebt_step_counter`, from `training_call_flops` with the EBT's thinking configuration, and
`flops.autoregressive_step_counter`, the training step of the autoregressive model; section 22),
so the
schedule, the marks and the budget use the same count. Validation FLOPs are not training FLOPs;
they are logged separately.

Boundaries: a run or branch takes an optimizer step only if its cumulative training FLOPs after
the step do not exceed its target; the step's draws are made first, and a step that does not fit
is not taken and its draws are undone. The target of a branch is its mark; the trunk point where
the branch of a mark starts is the last step not exceeding (1 − c) of the mark, with c the
cool-down fraction (design.md section 4.9, item 5). No family exceeds its budget, and the FLOPs
actually reached are recorded with every checkpoint and every step.

### 23.3 Trunk and branches

The trunk runs to the trunk point of the first mark and saves its full state
(`marks/trunk-<m>.pt`). The branch of that mark continues from that state, with the same batch
order and random draws, until the next step would exceed the mark. It is then validated and saved
as the cooled-down checkpoint (`marks/mark-<m>.pt`), the only kind of checkpoint that is compared
(design.md section 4.4). The trunk then restores its saved state and continues to the trunk point
of the next mark, as if the branch had not run. The warm-up must end before the first branch.

### 23.4 Resumption

A run writes its resumable state, `resume.pt`, atomically: into a temporary file of the same
directory (`mkstemp`), flushed and synced (`F_FULLFSYNC` on macOS, `fsync` elsewhere), then
renamed over the old state (`runtime/files.py`). The log is synced before each state is
written, so the state never counts log lines that are not on disk. It writes the state:

- at a fixed wall-clock interval (a setting);
- at every mark, before and after the cool-down;
- when it stops after a given number of steps or hours (`--max-hours`).

The state holds:

- the model and optimizer states;
- the position in the schedule in steps and FLOPs, and the branch's bounds;
- the cumulative training FLOPs and fresh characters, and the wall-clock time;
- the base learning rates;
- the batch sampler (its generator, the current permutation and the position in it);
- the noise generator and the global CPU generator;
- the replay buffer's rows and generator;
- the number of log lines.

One process at a time trains a run directory: a lock file, `run.lock`, is created exclusively
(`O_CREAT | O_EXCL`) for the length of the run and removed at its end; a second process stops
with `RunLockedError`. Before every optimizer step the loss and the energies of each
micro-batch are checked to be finite, and so is the gradient norm, the one the gradient clipping
computes, after the clipping and before the parameters change (a check that adds no arithmetic);
the thinking loop checks each candidate gradient. A non-finite value takes no step, writes a
divergence record to the log (phase, mark, the step not taken, the FLOPs before it, reason),
syncs the log, writes `diverged.json` and stops with `RunDivergedError`, so no saved state holds a
weight that a non-finite gradient wrote. A non-finite validation loss is a divergence too, with
the step and the FLOPs reached; it never reaches the log, which holds finite numbers only. A diverged run is neither trained on nor resumed, so a resume never replays
the steps into the same divergence. Before any step the warm-up is checked against the branch
length with the largest step cost of the run (the largest replayed rows come from the objective,
`largest_replayed_rows`), and the run record against the run (marks, cool-down fraction,
warm-up, micro-batches, gradient clip, batch size). Under the lock, a new run is refused in a
directory that holds a diverged run, a resumable state, or a log without a resumable state (a
run stopped before its first resumable checkpoint, which cannot be resumed; the message says to
move the directory aside or delete it). When a call ends, a missing cooled-down checkpoint of a
mark already reached is logged as critical.

A finished run is never trained again and never reused unchecked (`engine.train_or_continue`,
which every v1.1 stage calls): a directory without a resumable state starts a run, an unfinished
state is resumed, and a finished state gives its outcome only after the checks of a resume,
under the lock (`finished_outcome`): its code fingerprint, torch version, data checksum, device
type, GPU identity (name, SM count, compute capability, CUDA and cuDNN: `runtime/device.py:
gpu_identity`; the GPU's UUID and the driver version are recorded, never compared, section 26.12)
and device settings (`RunProvenance`; owner, 2026-12-03: no run resumes on another device
type), and its run record against the current run's. A difference stops the stage with the run
directory named and the instruction to move it aside; `--replace-other-code` does not change this, since a
training result is replaced only by training again (decided owner, 2026-11-28).

`resume` reads the run directory under the lock: it refuses a diverged run, and a directory
without `resume.pt` (no run, or a run stopped before its first resumable state was written, such
as one killed while writing it), with a message that says to move the directory aside or delete
it and start again. It refuses a state whose code fingerprint, torch version, data checksum,
device type, GPU identity or device settings differs from the current run, or does not record
one of them, naming each difference, and a log whose first line, the run record, differs from the
current run's record in any field, naming every differing field; only the first line of the log is
read for this. It truncates the log to the state's last line, so no line is duplicated. On the CPU a
run stopped at an arbitrary step, inside a cool-down branch, at the end of a branch or just after
the trunk is restored, then resumed, equals the uninterrupted run bit for bit, in weights, optimizer
state, replay buffer, generators and log (wall-clock time, memory and the checkpoints of the stop
left out; `tests/test_engine.py`). On CUDA, where v1.1 runs, a resumed run must equal the
uninterrupted one bit for bit too, which the CUDA suite checks on the GPU (section 26.12;
numerics.md, Reproducibility).

### 23.5 The log

One JSON-lines file per run (`training/log.py`), one record type per kind of line, each with every
field always present (null when undefined):

- run: the configuration (with a W5 ablation's protocol overrides), code fingerprint, torch
  version, data checksum, seeds, the characters of the training text the run reads, batch size, device, dtype, gradient clip, parameter counts (total and non-embedding: N of
  [Kaplan] section 2.1, "the number of model parameters, excluding all vocabulary and positional
  embeddings", the vocabulary maps being those each adapter declares,
  `FamilyAdapter.embedding_parameters`: the autoregressive model's input embedding and output
  head; the EBT's observed-character embedding, its projection of the predicted distribution onto
  the width (`vocab_to_embed`) and its step-index token; neither model has positional parameters,
  its positions being rotary; `compute/cost.py`; the V weights of the EBT's `norm_pred` are
  counted in N: [Kaplan] leaves out the vocabulary and positional embeddings, and `norm_pred` is
  an RMSNorm over the predicted distribution, not a map between the vocabulary and the width),
  marks, cool-down fraction,
  warm-up, whether the warm-up is the floor above its ceiling and whether it is a robustness run
  exempt from the rule (section 23.2), micro-batches and what the memory figure measures;
- step: phase, mark, step, cumulative FLOPs and fresh characters, rows, learning rate, loss, the
  EBT's step count and mean energy per thinking step, wall-clock time, peak memory;
- validation: the per-chunk losses and their FLOPs;
- checkpoint: reason, path, FLOPs reached;
- divergence: phase, mark, the step not taken, the FLOPs before it and the reason of a
  non-finite loss, energy, gradient norm or candidate gradient; for a non-finite validation loss,
  the last step taken and the FLOPs after it;
- sample: prompt, text and the full sampler settings.

These cover every field of design.md section 5.1 for the autoregressive model and the EBT; the
diffusion and recurrent internals are added with their families in v1.2.

### 23.6 Not converged

`training/convergence.py: not_converged(curve, window, delta)`: a lower-is-better curve of (training
FLOPs, value) pairs is not converged when its value at the last point at or before (1 − window) · F,
with F its last FLOPs, minus its last value exceeds δ. Both δ and the window are open in design.md
section 4.9, item 18, and come from the late-curve noise of the list-fixing pilot, pooled across
both families (design.md section 4.9, item 28); the rule is this project's own and has no
precedent in the cited papers.

The late-curve noise (`late_curve_noise(curves, windows)`, decided 27 November 2026) is the
spread of the rule's own statistic, `late_change(curve, window)` (the value at the window's start
minus the last value, which `not_converged` compares with δ): for each window of a declared grid
(item 18), the blinded pooled standard deviation of that statistic over every run of both
families, given as one flat sequence of curves without labels (section 24.5). δ is a threshold on
that statistic, so its spread across runs is the scale δ is read against. The pilot computes it
on two curves per run: the trunk's validations (without the cool-down) and the curve ending at
the cooled-down endpoint (with it).

### 23.7 The v1.1 stages and their records

The v1.1 protocol on text8 runs in stages (built 27 and 28 November 2026) from three entry
modules, as v1.0 splits training (`text_lm`) from evaluation (`inference_g3_g4`); they share
`experiments/text8_common.py`, and each records its own code fingerprint:

- `experiments/text8_lm.py`, the training stages, sequences of engine runs built through the
  family adapters (`experiments/text8_setup.py`): `tune` (`experiments/tuning.py`), and `final`,
  `warmup-robustness`, `c5`, `c7` and `w5` (`experiments/training_stages.py`). Its fingerprint,
  which every checkpoint and tuned choice carries, covers training code only: no module used only
  by the evaluation or the pilot is among its files (`fingerprint_files`);
- `experiments/text8_pilot.py`, the `pilot` (`experiments/pilot.py`); it checks the tuned choices
  against the fingerprint of `text8_lm`;
- `experiments/text8_eval.py`, the evaluation stages on the cooled-down checkpoints of `final`:
  `c2` and `c6` (`experiments/generation_v11.py`), `c3` (`experiments/selection_v11.py`), and
  `c4`, `t25` and `step-sweep` (`experiments/evaluation_v11.py`). Each checkpoint is checked
  against the fingerprint of `text8_lm`, as `inference_g3_g4` checks its checkpoints against the
  training experiment, and each record carries the fingerprint of `text8_eval`.

A change of the evaluation code therefore makes only the evaluation records stale, and a change
of the pilot code only the pilot's; the trained checkpoints stay current until the training code
changes (decided 28 November 2026). The values come from two configurations: the training
configuration (`experiments/protocol_config.py`: every value of the training stages, and the
training values the others share with them) and the evaluation configuration
(`experiments/evaluation_config.py`: every value of the evaluation stages and the pilot's seeds
and metrics), which only `text8_eval` and `text8_pilot` import.

Code and data are apart (owner, 2026-11-28): the full tier's values are versioned protocol data
files, `src/equipoise/protocol/text8_training.toml` and `text8_evaluation.toml`, one per
configuration, read by `experiments/protocol_files.py`; the dataclasses, `Open` and the checks
stay in code, and so do the fast tier's test values. The code fingerprint hashes Python source
only, so filling a value changes no fingerprint. A record is stale when its inputs changed, not
when an unrelated value was filled in: every v1.1 record carries, after its result, the code
fingerprint, the data's SHA-256, the protocol values it depends on (`protocol`) and the SHA-256
of each protocol data file they come from (`protocol_sha256`, null at the fast tier; for
traceability only, never a check). The values a record depends on are its stage's
(`ProtocolConfig.values`, `EvaluationConfig.values`):

- a `TuningChoice` carries every value tuning used: what its runs read (the model, the batch and
  micro-batches, the evaluation batch, the marks, the cool-down fraction, W, β2, the weight decay,
  the clip, the thinking, the validation cadence and size) and the tuning budget, trial axes,
  seeds per trial, scoring mark and data size; never a value fixed after tuning (the seeds of the
  later stages, C5's, C7's and W5's values), so filling one leaves every choice current;
- the records of `final`, `warmup-robustness` and the pilot carry the same values; those of
  `c5`, `c7` and `w5` also the stage's own fields;
- an evaluation record carries the training values of the checkpoints it reads and the evaluation
  values of its stage, without `evaluation_marks`, which only selects the checkpoints (C6 also
  C2's knob grid and its timed calls); a count of seeds is no value of a record, each of one
  seed;
- each run record carries the values every engine run reads (`ProtocolConfig.run_values`), so
  the engine refuses to resume or reuse a run of other values; `checkpoint_seconds` is none of
  them, since a resumed run equals an uninterrupted one bit for bit.

A stage that reads another stage's records checks the code fingerprint and the values those
records carry against the current ones, and refuses a difference, naming each field with its
recorded and its current value: the pilot and every stage after `tune` check the tuned choices
(`text8_common.read_choices`, which also refuses a choice made on another platform or data:
each `TuningChoice` carries the platform identity of section 26.12 in its `runtime`), `c5` and
the evaluation stages check the records of `final`, `c6`
those of `c2`, and the pilot each run already in its working directory. A stage's own records of
other code or other values are listed, with the fields that differ, and replaced only with
`--replace-other-code`. The samplers are apart from the
family adapters (`tasks/sampling_adapters.py`), the memory snapshot of the run log apart from the
latency timing (`runtime/memory.py`), and the S2 constants that v1.0's `text_lm` and the
training configuration share are in `config.py`, so that the fingerprint of `text8_lm` covers no
module of the evaluation, the pilot, the sampling or the latency timing; a test asserts the list
(`tests/test_text8_lm.py: EVALUATION_ONLY`; decided owner, 2026-11-28). The σ = 3 comparison of item 27 (fixed 1 December 2026,
design.md section 4.9) is built in a later step, as the stage `t27`, with that rule; the
fill-in-the-middle variant is built in v1.2 (item 24).

Before any work, every stage:

- takes every value it needs from the two configurations, where a value still open in design.md
  section 4.9 is `Open(item)`. The full tier holds every open value as open and refuses a stage
  that needs one, naming every such field of both configurations with its item;
  the fast tier (the first 100 000 characters of text8, cut 90 000 / 5 000 / 5 000, and the first
  5 000 characters of the out-of-distribution text; a seeded synthetic text of the 27 symbols in
  the tests when `data/text8` is absent) has test values only;
- checks its seeds against its range (`experiments/seeds_v11.py`): confirmatory 0 to 499 (every
  stage but `tune` and `pilot`), tuning 500 to 599, pilot 900 to 999, disjoint; a seed given twice
  is refused, and `tune` and `pilot` take their seeds from their configurations and refuse
  `--seeds`;
- checks that the training and the evaluation configuration are of one tier (the pilot and the
  evaluation stages);
- refuses to replace a record written by other code or with other protocol values without
  `--replace-other-code`, and a record of another stage written with other values in any case.

A training stage also checks, once per protocol, the primary condition of design.md section 4.1:
both families are built at the protocol's size, and a total parameter count of the EBT more than
5% away from the autoregressive one is refused, naming both counts and the ratio
(`text8_setup.check_parameters`); both counts, total and non-embedding (section 23.5), are written
to the stage's `parameters.json` (`ParameterCheck`), and into `pilot.json` for the pilot. It also
checks the common warm-up (section 23.2), the equal trial budget (`tune`), C7's divergence rule
and W5's components with the same run budget for every family (`training_stages.check_stage`).

`--max-hours` sets one deadline for an invocation. A training run gets the time that remains as
the engine's `max_seconds` and stops at a resumable state; an evaluation item is atomic, and the
next one starts only while the time left exceeds the longest item so far. The same command
continues the stage; a run or item with a reusable record is skipped, and one whose record was
made on another platform or with another candidate is refused (`records_v11.reusable`, the one
reuse check of every stage: the same code fingerprint, protocol values, data checksum, torch
version, device type, GPU identity and settings, and the run's candidate; an evaluation record
also the training fingerprint of its checkpoint; owner, 2026-12-03: no record is reused or
resumed on any mismatch). Every stage's status lines
show the optimizer step, the training FLOPs and the wall-clock time only: the engine's progress
hook receives nothing else (`RunSetup.progress`, `experiments/units.py: progress_line`), and a
divergence is reported without its reason. Outside the pilot a run is named by its stage, family
and seed, and a divergence by its seed and directory. The pilot names its runs by an index ("run
3"), which does not hide the family, since the run order and the FLOPs per step identify it; so
no line names a diverged pilot run, and each invocation ends with one line about the runs, "pilot:
k of n runs done" (decided owner, 2026-11-28); the count ", d diverged" is added only once every
run is finished, because the runs are ordered family by family and an earlier count would tell
which family diverges (2026-12-01).

A confirmatory run that diverges (section 23.4) leaves a typed record where its results would be,
`DivergedRun`: the stage, family, seed and setting, the step and the FLOPs before it, the reason,
and the records of the cooled-down marks it reached, which are evaluated and written as for a
finished run. A report reads every record of a stage, diverged runs included
(`records_v11.list_records`), so no run is left out silently. A diverged run is not trained again:
the engine refuses it, and its record stands. C7 keeps its divergence in its own `C7Result`.

- `tune` (design.md sections 4.3 and 4.9, item 7): each family declares its trial space through its
  adapter (`trial_axes`, each axis with its spacing, geometric or linear, and `trial_space`; a
  geometric axis takes positive values only); each space holds exactly total − reserve trials, the
  same for both families, asserted before any trial and before `parameters.json` is written
  (`experiments/tuning.py: check_budget`). A trial
  trains each of its seeds on a prefix of the training split to the scoring mark and is scored by
  the mean validation BPC of its cooled-down checkpoints at the evaluated inference, as in v1.0
  (section 18.5). The edge rule then tries, for each axis on whose edge the best trial lies, in the
  declared order, one value beyond that edge at the axis's spacing there (the ratio of its two
  outermost values on a geometric axis, their difference on a linear one), while the reserve
  lasts; no trial beyond the total is ever run. The lowest score is chosen (`runner.choose`); a
  trial with a diverged seed has no score and ranks last, and when every trial has diverged no
  choice is made and the stage stops. Only the training and validation splits are read.
- `final`: each family's tuned configuration, every confirmatory seed, every mark, the whole
  training split; each cooled-down checkpoint is evaluated on the validation and the test split.
- `warmup-robustness`: W / 2 and 2 W to the smallest mark, both families, exempt from the warm-up
  rule.
- `c5` (C5; items 5, 15 and 31): every family and seed on each prefix of the training split to
  its marks (`c5_subsets`). The point of the whole training split is the `final` runs themselves:
  `c5` reads their records and trains nothing for it, checking every family's records before it
  copies any; a `final` run that diverged gives the marks it reached and its `DivergedRun`.
- `c7` (C7; items 17 and 22): 1/4, 1/2, 1, 2 and 4 times each family's tuned learning rate, with
  the first seeds of `final`, at C7's mark and data size; a divergence, by the rule of item 17
  (`non_finite`: the engine's divergence, a non-finite loss, energy, gradient norm or validation
  loss), is a `C7Result`, not an error. Before its runs, each family's model at each seed is
  evaluated once as its runs initialize it (`training_stages.initial_bpc`: `text8_setup.build_run`
  with the run's seeds, no step taken), on the validation and test splits at the evaluated
  inference: the `C7Initial`, ℓ0 of the learning-rate sensitivity (item 17, owner, 2026-11-29).
  The initialization depends on the seed only, so one ℓ0 serves every learning rate.
- `w5` (W5; item 21): per family and seed, the unablated reference (`ablations.REFERENCE`,
  "identity": the tuned configuration, nothing changed) and the family with each of its declared
  components changed, at W5's mark, data size and seeds; the same run budget for every family,
  the reference's runs included, asserted before any run (owner, 2026-11-28). Which components
  each family ablates is open (item 21); the registry `experiments/ablations.py` holds the
  options a declaration can name, not a choice: no Langevin noise, a fixed step size, no replay
  buffer, S1 and the full unroll for the EBT, and no weight decay for either family; a
  declaration that names the reference is refused, since it is always trained. Every W5 run
  trains at the common W (section 23.2), and a component's protocol overrides are written into
  the run record's configuration.
- `pilot` (design.md section 4.9, item 28): after `tune`, each family's tuned configuration to the
  smallest mark, on `TrainingSplits` (the training and validation splits and the vocabulary,
  with no test split, from `tasks/text8.py: load_training_splits`). Its run set is always every
  family with every pilot seed of the evaluation configuration; `--models` and `--seeds` are
  refused (decided owner, 2026-11-28). An invocation may run any part of the set within
  `--max-hours`: the runs accumulate in the same working directory, the run the time cuts is
  resumable and no later run starts, and until every run of the set is finished the stage
  reports only how many are done; how many of them diverged is reported once the set is
  finished.
  Before any training it checks that every late-curve window has a validation at or before its
  start on both curves of every run, under the validation cadence: with v steps between
  validations, C a family's largest step cost, m the smallest mark and c the cool-down fraction,
  the first validation comes at most v · C FLOPs in and the last trunk validation at least
  (1 − c) · m − (v + 1) · C, so a window w needs v · C ≤ (1 − w) · ((1 − c) · m − (v + 1) · C)
  (`pilot.check_late_curve_windows`). Its runs go only into a working directory given with
  `--sealed`, outside the repository and outside the `--output` results directory, compared as
  files (`os.path.samefile`) when the stage starts. For each run it
  computes the metrics listed in `pilot_metrics` (fixed 2026-11-29, items 1 and 9: the validation
  BPC, and the two primary sample-quality measures of design.md section 5, the n-gram divergence
  and the NCD, at the temperature whose entropy matches held-out text), the two validation curves
  of section 23.6, and the entropy and sample metrics at every temperature of the grid. It then
  writes, over every run of both families without labels: per metric the blinded pooled standard
  deviation (M2), the late-curve noise per window (M3) and, per temperature, each quantity's mean
  and blinded pooled standard deviation (M4), to `pilot.json`. Each run's log (its first line is
  the run record) and its result record are packed into one tar archive beside the working
  directory, with members sorted by path, modification time 0, owner and group 0 without names and
  mode 0644; its SHA-256, the code fingerprint of `text8_pilot` and the SHA-256 of `text8_pilot.py`
  are recorded in `pilot.json`, with the pilot seeds and the families, under
  `results/v1.1-stage1/<date>/<tier>/`. A finish interrupted after the archive was written is
  rerun: the runs are packed again and the stage goes on only if the bytes are those of the
  archive. The archive is not opened until the confirmatory analysis; the working directory,
  with its resumable states and checkpoints, is deleted by its owner without opening it.

The evaluation stages read cooled-down checkpoints of `final` only and never write to them; each
checkpoint needs its `final` record and a seed in the confirmatory range, and a checkpoint of other
training code than `text8_lm`'s is refused unless `--replace-other-code`, and so is a `final`
record of another candidate than the current choices' or made on another platform than the
evaluating device's (`evaluation_v11.final_checkpoints`). The platform and the candidate are thus
checked at every stage: `tune`'s choices, the pilot's `pilot.json` (which records the platform;
`text8_common.check_pilot_report`), `final`, every evaluation record (through
`records_v11.reusable`) and the report. A mark without a `final` record whose run diverged before
it (its `DivergedRun`) is not evaluated: an `EvaluationExcluded` record (stage, family, seed,
mark, the reason and the path of the `DivergedRun`) is written where its records would be, and
the marks the run reached are evaluated as usual; a mark with neither is refused ("run final
first"). The marks each evaluates are open (`evaluation_marks`, items 5 and 12).

- `c2` (C2 and W3; items 8, 11 and 12), per family, seed, mark and knob of the grid 1, 2, 4, …, 64:
  the entropy target from the validation split, computed once and cached; the quality-entropy
  curve over the temperature grid (`entropy_curve`, so the curve always exists); the temperature
  whose entropy matches the target, by bisection between the neighbouring grid points whose
  entropies bracket it (`temperature_on_curve`, section 25.4, with the tolerance and iterations
  of item 11); the n-gram divergence and the NCD to the held-out reference rows (`reference_split`,
  as many as the samples, `sample_count`; how samples and held-out text form x and y of the NCD, `ncd_pairing`, and the
  compressor are item 8's; `experiments/sample_quality.py`) at the target and along the curve; the
  generation, own-score and uncached-comparison FLOPs per character; every sample in a file whose
  SHA-256 is in the record.
- `c3` (C3 and W4; items 8, 12, 13 and 16): per prompt, N candidates from `Sampler.generate` at
  the C3 temperature and knob (`c3_knob`, item 12), chosen by the family's own score alone, the
  sampler's `own_score` on the model's device (section 26.7), reduced per candidate by item 13's
  `sequence_cost`, the mean over the scored positions (`inference/best_of_n.choose`); the judge of item 8 (`c3_judge`, the bits per
  character under the training split's n-gram model) is called only after the choice and only
  evaluates the chosen, a random and the oracle candidate (`metrics.selection.self_selection`).
  An n-gram judge whose discount is 0 at an order above 1, which would give an unseen
  continuation probability 0 and an infinite error, is refused before any work. The same own
  score is timed apart at the same knob (`metrics.latency.time_own_score`), a cost of C3 (item
  16), after its own untimed calls (`own_score_warmup_calls`, open with item 16), not C6's.
- `c4` (C4): the BPC on the test split and on the out-of-distribution text, and their ratio.
- `c6` (C6; item 16): the time of `Sampler.generate` alone, never the own score
  (`metrics.latency`), at the timing temperature `c6_temperature`, at point 1 (knob 1) and point 2
  (the smallest knob of C2's grid whose C2 record reaches the quality level, `quality_level`,
  whose metric must be one of C2's sample metrics; a point not reached is recorded with no knob
  and no timing), per batch size, with 23 886 timed calls on the full tier and the `Conditions` of
  every timing, the temperature among them. `c6` refuses while a C2 record of the same checkpoints
  is missing or stale, and needs an idle machine.
- `t25` (item 25): the EBT only, its BPC at 1, 2 and 4 steps on the test split and at each
  distance point (`distance_points`, item 25; available: the out-of-distribution text).
- `step-sweep` (item 10): the EBT only, its test BPC at each declared step count
  (`step_sweep_counts` = [1, 2, 3, 4, 8, 16], fixed 2026-12-03 by the owner), at the evaluated
  marks of `final`, with the inference FLOPs of each count (`evaluation_flops`); descriptive only:
  no test, no Holm family, no verdict, a section of its own in the report. The counts: thinking
  longer is more optimization steps at inference ([EBT] Table 2), counted in forward passes
  ([EBT] section 4, its introduction, before 4.1; the measure of Figure 6, section 4.1.2); the
  authors trained with two or three steps and "were unable to successfully increase past two or
  three steps" ([EBT] Appendix A.2), this project trains with
  k in {2, 3, 4} and evaluates at 4; `t25` already has 1, 2 and 4, the sweep adds 3 and, beyond
  the trained range, 8 and 16 (doubling, this project's grid convention; 16 steps cost about 4
  times the evaluated count's inference FLOPs, reported beside each point); declared before any
  measurement (design.md section 4.9, item 10).

The records follow the v1.1 schema rule. Those of the training stages, with `Stamp` and the
reading and writing of every record, are in `experiments/records_v11.py`; those of the evaluation
stages (`EvaluationExcluded`, `EntropyTargetRecord`, `GenerationPoint`, `SelectionResult`,
`OodResult`, `LatencyResult`, `StepCountResult`, `SweepResult`) in
`experiments/records_evaluation.py`, and those of the pilot (`PilotRun`, `PilotReport`) in
`experiments/records_pilot.py`, which `text8_lm` never imports, so that a change of one of them
changes only the evaluation or pilot fingerprints (2026-12-01); each module registers its kinds
for `read_any`. The rule: one record type per result
kind, every field always present (null when undefined), no field that is the same in every record
of its kind, each with the code fingerprint that wrote it and the SHA-256 of its data; a file with
another kind, or a missing or an extra field, is refused. `RunResult` stays the record of the v1.0
experiments.

| Record | Written by | Fields |
|---|---|---|
| `TrialResult` | `tune`, one per trial | family, trial, candidate, edge_rule, seeds, validation_bpc (per seed), score (their mean; null if a seed diverged), flops_reached |
| `TuningChoice` | `tune`, one per family | family, budget, reserve, trials_spent, edge_trials_spent, chosen, chosen_trial, scores |
| `ParameterCheck` | every training stage, `parameters.json` | autoregressive_parameters, autoregressive_non_embedding_parameters, ebt_parameters, ebt_non_embedding_parameters, ratio |
| `MarkResult` | `final`, one per run and mark | family, seed, candidate, mark, mark_flops, flops_reached, machine_flops, optimizer_steps, fresh_characters, validation_bpc, test_bpc, bpc_label, validation_curve (the trunk's validations up to the mark's trunk point, then its branch's validation, [FLOPs, BPC]) |
| `RobustnessResult` | `warmup-robustness`, one per run | family, seed, warmup_steps, warmup_factor, common_warmup_steps, mark_flops, flops_reached, validation_bpc, test_bpc, bpc_label |
| `DivergedRun` | `final`, `warmup-robustness`, `c5`, `w5`, for a diverged run | stage, family, seed, setting, step, flops_before, reason, marks_reached |
| `EvaluationExcluded` | every evaluation stage, for a checkpoint whose `final` run diverged before it | stage, family, seed, mark, reason, diverged_run |
| `SubsetResult` | `c5`, one per run and mark | family, seed, subset_size, mark_flops, flops_reached, machine_flops, validation_bpc, test_bpc, bpc_label, source |
| `C7Result` | `c7`, one per run | family, seed, lr_multiplier, learning_rate, mark_flops, flops_reached, diverged, divergence_step, divergence_flops, divergence_reason, validation_bpc, test_bpc, bpc_label |
| `C7Initial` | `c7`, one per family and seed, before its runs | family, seed, validation_bpc, test_bpc, bpc_label |
| `AblationResult` | `w5`, one per run, the reference (`identity`) included | family, component, seed, mark_flops, flops_reached, validation_bpc, test_bpc, bpc_label |
| `EntropyTargetRecord` | `c2`, once | sample_length, mean, lower_quartile, upper_quartile, slices |
| `GenerationPoint` | `c2`, per checkpoint and knob | family, seed, mark, knob, search_outcome, temperature, entropy, evaluations, ngram_divergence, ncd, curve, generation_flops_per_character, own_score_flops_per_character, uncached_flops_per_character, samples_file, samples_sha256 |
| `SelectionResult` | `c3`, per checkpoint | family, seed, mark, prompts, candidates, chosen, chosen_error, random_error, oracle_error, fraction, own_score_seconds |
| `OodResult` | `c4`, per checkpoint | family, seed, mark, test_bpc, ood_bpc, ratio, bpc_label |
| `LatencyResult` | `c6`, per checkpoint, point and batch size | family, seed, mark, point, knob, batch_size, time_to_first_character, throughput |
| `StepCountResult` | `t25`, per checkpoint, split and step count | seed, mark, split, steps, bpc, bpc_label |
| `SweepResult` | `step-sweep`, per checkpoint and step count | seed, mark, steps, bpc, bpc_label, evaluation_flops |
| `PilotRun` | `pilot`, one per run, inside the archive only | family, seed, metrics, trunk_curve, cooled_curve, entropy_curve |
| `PilotReport` | `pilot`, `pilot.json` | runs, seeds, families, metrics, late_curve_noise, entropy_curve, parameters, archive_sha256, archive_bytes, script_sha256 |

Every record also carries `code_fingerprint` and `data_sha256`.

## 24. Statistics of the v1.1 comparisons

Decided 26 November 2026 ([design.md section 4.5](design.md#45-statistics)). A comparison between
two families at one mark and one metric uses the per-seed values of each family: Welch's t-test,
with the two-sided Welch interval at level 1 − 0.05 / m for a question of m comparisons, and
Holm's correction within each question.

### 24.1 Minimum effect, seeds and power

The minimum meaningful effect for superiority is the larger of the practical floor and 1 times the
blinded pooled standard deviation of the pilot; the factor 1 is fixed and does not depend on the
number of seeds (design.md section 4.5). Equivalence bounds are ± the practical floor only. The
number of seeds per family is the smallest n at which Welch's test has 80% power at the
superiority effect under α / m, within the machine-time cap. When the noise floor is the larger
term, the effect is d = 1 in units of the pooled standard deviation; the seeds this needs and the
power at smaller n (same assumptions as the next table):

| m | n for 80% power at d = 1 | power at n = 5 | n = 8 | n = 10 |
|---|---|---|---|---|
| 1 | 17 | 0.29 | 0.46 | 0.56 |
| 2 | 21 | 0.18 | 0.34 | 0.44 |
| 4 | 24 | 0.11 | 0.24 | 0.33 |
| 8 | 28 | 0.07 | 0.16 | 0.23 |

If the cap binds, the achieved power at the effect and the effect detectable at 80% power are
reported, the latter from this table of the standardized effect d (difference of the means over
the common standard deviation) that Welch's test detects with 80% power, two-sided at
α = 0.05 / m, n seeds per family, equal variances (df = 2n − 2), computed from the noncentral t
distribution:

| n | m = 1 | m = 2 | m = 4 | m = 8 |
|---|---|---|---|---|
| 5 | 2.02 | 2.33 | 2.64 | 2.97 |
| 8 | 1.51 | 1.70 | 1.88 | 2.07 |
| 10 | 1.32 | 1.48 | 1.64 | 1.79 |

`statistics/floors.py` holds the practical floors of design.md section 4.5 (`PRACTICAL_FLOORS`,
with the rules of C2 and C3 as `divergence_floor` and `selection_floor`) and
`minimum_effect(practical_floor, blinded_pooled_sd, floor_scale=…, sd_scale=…)`, the larger of
the two with the factor 1, which refuses a floor and a standard deviation on different scales
(`Scale`: C6's floor ln(1.1) and its standard deviation are on the log of the time, every other
floor in the metric's own units);
`tests/test_statistics_v11.py` reproduces the table.

The m of these tables and of section 24.2 is the number of comparisons in the question (section
24.4): the superiority tests of a question form one Holm family of m p-values, and the TOST
p-values another of the same m, so the decision of 27 November 2026 changes neither table.

### 24.2 Why the test is not paired

A paired test on the n seed pairs has n − 1 degrees of freedom and the difference variance
2σ²(1 − ρ), with ρ the correlation of the two families' values across seeds. It matches the power
of Welch's test at the d of section 24.1 only when ρ reaches:

| n | m = 1 | m = 8 |
|---|---|---|
| 5 | 0.28 | 0.50 |
| 8 | 0.15 | 0.29 |
| 10 | 0.12 | 0.22 |

The two families share only the batch order of a seed, and at equal FLOPs the EBT takes about 7.4
times fewer optimizer steps (section 22.4); that pairing gains little is this project's
conclusion.

### 24.3 Student's t at real degrees of freedom

`statistics/student_t.py`. Welch's degrees of freedom are real, so the t distribution function
is computed from the regularized incomplete beta function I_x(a, b): for t > 0 with ν degrees of
freedom, P(T > t) = (1/2) I_x(ν/2, 1/2) with x = ν / (ν + t²) ([Abramowitz-Stegun] 26.5.27,
read on the scanned page 945). I_x(a, b) is the continued fraction of [DLMF] 8.17.22 with the
coefficients d_{2m} = m(b − m)x / ((a + 2m − 1)(a + 2m)) and d_{2m+1} = −(a + m)(a + b + m)x /
((a + 2m)(a + 2m + 1)) of 8.17.23, evaluated by the modified Lentz method to a relative step of
1e-16, for x < (a + 1) / (a + b + 2), where it "converges rapidly", and through
I_x(a, b) = 1 − I_{1−x}(b, a) (8.17.4) otherwise. The quantile (`student_t_ppf`) is bisection on
that distribution function to the resolution of a double. Against scipy 1.18.1 (computed once
outside the package and hard-coded in `tests/test_statistics_v11.py`) the distribution function
agrees to a relative 1e-12 and the quantile to 1e-12.

The v1.0 `student_t_quantile`, which the v1.0 intervals use, is unchanged: bisection on the
distribution function by Simpson's rule, kept like the other v1.0 code so that the v1.0 reports
reproduce exactly, bit for bit (decided 26 November 2026). It accepts probabilities up to 0.995,
the range its integration was checked over. Replaced by `student_t_ppf`, its outputs would
change in 270 of 280 pairs of the degrees of freedom 1 to 40 and the probabilities 0.6, 0.75,
0.9, 0.95, 0.975, 0.99 and 0.995 (measured 27 November 2026): by at most 1.3e-12 (ν = 1,
p = 0.995, t = 63.66) and at most 1.6e-13 relative (ν = 33, p = 0.995); at 0.975, the
probability of every v1.0 interval, by at most 8.5e-14, 4.2e-14 relative. The change is below
the 1e-12 relative tolerance of `tests/test_published_reports.py`; the reason for keeping the
v1.0 function is that the v1.0 reports reproduce exactly, not that tolerance. A test fixes its
exact outputs; new code uses `student_t_cdf` and `student_t_ppf`.

### 24.4 Welch, Bonferroni, Holm and equivalence

For runs a (n_a) and b (n_b) with sample variances s_a² and s_b² (divisor n − 1),
`welch_difference` gives D = mean(a) − mean(b), SE = √(s_a²/n_a + s_b²/n_b), the
Welch–Satterthwaite degrees of freedom ν = SE⁴ / ((s_a²/n_a)²/(n_a − 1) + (s_b²/n_b)²/(n_b − 1)),
t = D / SE and the two-sided p-value 2 P(T_ν > |t|); fewer than 2 runs in a group raise.
`welch_interval(a, b, α)` is D ± t_{1−α/2, ν} SE; `bonferroni_interval(a, b, m)` is the one at
α = 0.05 / m. It excludes 0 exactly when p < 0.05 / m, and every comparison it marks is also
rejected by Holm. `holm(p_values, α)` orders the p-values (ties in their given order), adjusts
p_(i) to max_{j ≤ i} min(1, (m − j + 1) p_(j)) and rejects where the adjusted value is at most α
[Holm]. `tost(a, b, bound)`: the two one-sided Welch tests of D ≤ −bound and D ≥ bound, with
p-values P(T_ν > (D + bound)/SE) and P(T_ν > (bound − D)/SE), and the equivalence p-value the
larger [Lakens]. Each comparison is read twice from the same data, superiority with
`welch_difference` and equivalence with `tost` within ± the practical floor fixed before the
pilot; m is the number of comparisons in the question, not the number of tests, and Holm's
correction is applied over the m superiority p-values and, separately, over the m TOST p-values
(decided 27 November 2026; the reason, from [EMA switching] sections IV and VII, is in design.md
section 4.5). Its interval form: both one-sided tests reject at α' = 0.05 / m exactly when the
Welch interval at level 1 − 2α' lies inside (−bound, bound). The bound is a required argument,
the practical floor of design.md section 4.5. Every result is a typed record with every field
present (None where the standard error is 0).

A comparison within a family is a linear contrast of independent groups, of one group
(`statistics/contrast.py`, decided 29 November 2026; design.md section 4.9, item 29), written
for any number of groups:
for groups x_i of n_i values with sample variances s_i² and coefficients c_i, the estimate
L = Σ c_i mean(x_i), SE = √(Σ q_i) with q_i = c_i² s_i² / n_i, the Satterthwaite degrees of
freedom ν = (Σ q_i)² / Σ (q_i² / (n_i − 1)), and the two-sided p-value 2 P(T_ν > |L / SE|).
One group with c = 1 is the one-sample t-test of a mean against 0 (ν = n − 1): W2 to W5 test a
per-seed statistic, or a per-seed difference on the same checkpoint or seed, against 0 (C5,
whose seeds pair their runs within a family, compares per-seed differences by Welch's test
instead; section 24.6). Its interval is L ± t_{1−α/2, ν} SE and
its TOST takes the same L, SE and ν. Two groups with (1, −1) give Welch's test, which the report
keeps computing with `welch_difference`. For power, the planning assumption of section 24.5
extends to k groups of n with one standard deviation: δ = d √n / √(Σ c_i²) and
ν = (Σ c_i²)² (n − 1) / Σ c_i⁴, which are Welch's d √(n/2) and 2n − 2 for (1, −1) and d √n and
n − 1 for one group (`power_contrast`, `detectable_contrast`); the seeds for power are planned
for Welch's test at C1 only (design.md section 4.9, item 1). `tests/test_statistics_v11.py`
checks the contrast against the formulas written out, its reduction to Welch's test and to the
one-sample test, and its power.

### 24.5 Blinded pooled standard deviation, power and seeds

`blinded_pooled_sd(values)` takes one flat sequence of the pilot's runs and no family labels, and
returns their one-sample standard deviation. For two groups of n runs with common variance σ²
whose means differ by Δ its expected variance is σ² + nΔ²/(2(2n − 1)), about σ² + Δ²/4: it
overstates the within-family standard deviation by a term that grows with the family difference
[Gould-Shih] [Kieser-Friede], which makes the superiority threshold conservative.

Power is computed under a planning assumption, stated with every result: equal variances and
equal sizes n per family, so Welch's degrees of freedom are 2n − 2 and the noncentrality of a
standardized difference d is δ = d √(n/2); `power_welch(d, n, α)` = P(T > c) + P(T < −c) for T
noncentral t with 2n − 2 degrees of freedom and noncentrality δ, c = t_{1−α/2, 2n−2}. The
noncentral t distribution function (`noncentral_t_cdf`) is the series of algorithm AS 243
[Lenth]: for t ≥ 0, with x = t² / (t² + ν) and μ = δ²/2, P(Z > δ) plus the Poisson-weighted
incomplete beta terms p_j I_x(j + 1/2, ν/2) + q_j I_x(j + 1, ν/2), with p_j = e^(−μ) μ^j / (2 j!)
and q_j = δ e^(−μ) μ^j / (2 √2 Γ(j + 3/2)); for t < 0 the complement at (−t, −δ). AS 243 sums from
j = 0, where p₀ = e^(−μ)/2 underflows beyond μ = 745. Here the sum starts at the mode of the
Poisson weights, j = ⌊μ⌋, and runs outward in both directions [Benton-Krishnamoorthy], with the
weights and the steps of the incomplete beta recurrence carried as logarithms, so that no weight
underflows at any δ; each direction stops once its remaining terms are bounded by 1e-17 of the
sum. Against the same series in mpmath at 30 digits (ν from 1 to 60, |t| up to 400) the largest
absolute difference is 7.7e-13 for |δ| ≤ 37.4, 3.1e-12 for |δ| ≤ 100 and 6.1e-11 for |δ| ≤ 400,
the floor that lgamma of arguments near δ²/2 sets; against scipy 1.18.1 it agrees to a relative
1e-9 or better, and the power to 1e-9. The power is returned
as exactly 1 only where a bound in the degrees of freedom proves it within 1e-15 of 1: for δ > 0,
1 − power ≤ P(Z ≤ −δ/2) + P(V ≥ ν (δ/2c)²) for V chi-square with ν degrees of freedom, the second
term at most (u e^(1−u))^(ν/2) for u = (δ/2c)² > 1 (Markov's inequality on e^(sV), whose mean is
(1 − 2s)^(−ν/2), at s = (1 − 1/u)/2); for δ < 0 the same with |δ|. The values of Table 2 of
[Benton-Krishnamoorthy], two of which AS 243 returns as 0, are reproduced to 1e-12. A
noncentrality alone does not decide it: at ν = 1 and α = 0.05/6 the critical value is 76.4, and
δ = 37.4 has a power of 0.376 (mpmath quadrature). `detectable_effect(n, m, power)`
solves power_welch(d, n, 0.05/m) = power for d by bisection; `seeds_for_power(d, m, power, cap)`
returns the fewest runs per family, from 2 to the cap, that reach the power, or, when the cap
binds, the cap, the power achieved there and the effect detectable there. `power_paired` and
`break_even_correlation` give the paired test of section 24.2 (df n − 1, δ = d √n / √(2(1 − ρ))).
`tests/test_statistics_v11.py` reproduces every entry of the tables of sections 24.1 and 24.2 at
its printed precision.

### 24.6 The v1.1 report

`tools/text8_report.py` reads the records of every stage and the pilot's `pilot.json`, and writes
`results/text8/lm/<tier>/report/` (`report.json`, `report.md`, and the C2 figures of
`tools/c2_figure.py` in `figures/`, one panel per mark, each mean over the seeds of one mark, never
across marks). Before it writes anything it refuses a record not written by the current code of its
experiment module, an evaluation record whose checkpoints older training code wrote and a
`pilot.json` of older training code (`check_current_code`; a self-consistent set of older records
is not reported), records of one experiment module with more than
one code fingerprint or data SHA-256 (a mix of synthetic and real text8 is refused), any protocol
field with two values or any protocol data file with two SHA-256 among the records and `pilot.json`,
a record of other protocol values than the tier's configurations
(`tools/report_records.check_sources`, with `records_v11.check_stamps`), a set of records of more
than one platform (torch version, device type, GPU identity and CUDA settings; section 26.12), a
set where the candidates of `final`'s records differ from the pilot's `candidates`, and a
`pilot.json` inside
the pilot's sealed working directory. It never reads the archive or a run of the pilot. Regenerating
from the same records is byte-identical.

Each section is one Holm family (`report_config.QUESTIONS`; the rules of design.md section 4.9,
items 1, 8, 9, 17, 19, 25 and 29 to 31, owner, 2026-11-29):

- C1: the test BPC at each mark of `final`, one comparison per mark (m = the number of marks).
  C1's secondary family, its own section: the sample-quality profile at matched entropy (C2's
  records at knob 1) at each evaluated mark of `c2`, not used for C1's verdict; its minimum
  effect is max(divergence floor, 1 × the pilot's blinded pooled standard deviation of the same
  divergence), which the pilot measures exactly there (owner, 2026-11-29).
- C2: per seed and sample metric, the normalized area of quality over the natural log of the
  generation FLOPs per character at the largest evaluated mark (`statistics/summaries.py:
  normalized_area`): the integral of the linear interpolation between the knob values, over the
  range common to every curve of both families (`common_range`), divided by its width, with no
  extrapolation; a seed whose curve has fewer than 2 defined points is excluded, and with no
  common range both comparisons are undefined and stay in m (m = 2). The precedent is the area
  under the learning curve of [AutoDL] (section 2.3), whose time axis is log-transformed and
  normalized; applying it to inference FLOPs, and the interpolation, are this project's.
- C3: the selection fraction at the largest evaluated mark (m = 1); C4: the ratio of the
  out-of-distribution BPC to the test BPC there (m = 1).
- C5: the interaction, (EBT − autoregressive at the first size of the rules) − (EBT −
  autoregressive at the second), the test BPC at the largest mark both sizes reach, tested
  exactly with a seed's two runs paired within its family: per seed (BPC at the first size) −
  (BPC at the second), the families' per-seed differences compared by Welch's test with TOST at
  ± 0.01 (m = 1; owner, 2026-11-29); a seed missing either run is excluded and counted. Its
  planned and achieved power use √2 times the pilot's standard deviation, as W5's (owner,
  2026-12-03; design.md section 4.9, item 31): [G*Power] Table 3 (matched pairs): the effect size d_z divides by the standard deviation of the difference, σ_{x−y} = √(σx² + σy² − 2ρσxσy); with σx = σy = σ it is σ √(2(1 − ρ)), √2 σ at ρ = 0 and less for ρ > 0; a seed's two runs share their
  initialization, so ρ ≥ 0 and √2 σ is the upper bound, which never overstates the power and
  changes no verdict. Its secondary family, its own section: the difference at each size and mark
  of `c5_subsets`.
- C6: at the largest evaluated mark and both points, the log of the median time to first
  character at batch 1 and of the median throughput time at the largest batch of the protocol
  (m = 4); its secondary family, its own section: the same at the 90th percentile.
- C7: per seed, the learning-rate sensitivity of [Wortsman] (section 2.2,
  `summaries.lr_sensitivity`): the mean over the five multipliers of min(BPC(η), ℓ0) − ℓ*, ℓ*
  the lowest BPC of the seed's grid and ℓ0 the BPC of its `C7Initial`, a diverged run
  contributing ℓ0 (m = 1). A seed whose every run diverged has no sensitivity: undefined,
  excluded and counted, and named. The divergence fraction per family and multiplier, and the
  seeds whose every run diverged, are tabled, not tested.
- W2, the EBT, at the largest evaluated mark of `t25`, each against 0 (m = 2): (a) per seed the
  perplexity improvement 1 − 2^(BPC₄ − BPC₁) on the out-of-distribution text
  (`summaries.perplexity_improvement`), its mean tabled beside the paper's 29%, its floor the
  BPC floor carried to perplexity, 1 − 2^(−0.01) ≈ 0.0069, the rule file's `perplexity_floor`
  (owner, 2026-11-29); (b) per seed
  (BPC₁ − BPC₄) out of distribution minus the same on the test split.
- W3, W4 and W5, one section per family each: W3 the n-gram divergence at the largest knob minus
  at knob 1, per seed at the largest evaluated mark of `c2` (m = 1); W4 the selection fraction
  against 0, its floor C3's `selection_floor` (m = 1); W5 each declared component minus the
  unablated reference the `w5` stage trains per family and seed, paired by seed, Holm over the
  components (owner, 2026-11-28), its achieved power planned at √2 times the pilot's standard
  deviation, a difference of two runs with no pair correlation assumed: the upper bound of
  σ √(2(1 − ρ)) for ρ ≥ 0 ([G*Power] Table 3, matched pairs), since a component's run and the
  reference share their initialization.
- Descriptive, with no test: item 25 (the EBT's mean BPC at 1, 2 and 4 steps per split and mark;
  its confirmatory test is W2 (b)), item 10's sweep (mean test BPC and evaluation FLOPs per step
  count beside the evaluated 4 steps) and the warm-up robustness (the order of the families at
  W / 2, W and 2 W and whether it is the order at W).

The comparisons are enumerated from the tier's protocol (its marks, knobs, batch sizes, subsets,
components, step counts and splits), never from the records present (owner, 2026-11-28): a
comparison with no defined seed, such as a mark before which every run diverged, or one whose
protocol value is still open, is shown as undefined and stays in m, in the provisional family and
when the rules fix the comparisons. A seed is never dropped: a run that diverged before a mark, or
a checkpoint an evaluation stage excluded, is excluded from that comparison and counted in its
"n (excluded)", within a family as between the families; every `DivergedRun`,
`EvaluationExcluded` and diverged `C7Result` is listed in its section.

Per comparison (`tools/comparisons.py`) the report computes, with the functions of section 24:
D and its p-value (Welch's for two groups, the contrast of section 24.4 for one or four), its
Bonferroni interval at 1 − 0.05 / m; the TOST p-value within ± the practical floor
(`statistics.floors`); Holm's correction over the m superiority p-values and, separately, over
the m TOST p-values; the minimum effect; n per group, the effect detectable at 80% power at that
n, and, with a pilot standard deviation, the achieved power, and for two groups the seeds for 80%
power within the cap. A comparison with fewer than 2 defined seeds in a group is shown as
undefined with its counts and still counted in m (as p = 1 in the correction): m is fixed in
advance and does not shrink with the data.

What the statistics are read against is the rule configuration, the protocol data file
`src/equipoise/protocol/text8_report.toml` (`experiments/report_config.py`), read as the other
two. Per section it holds the comparisons of its Holm family (and so m; none for a descriptive
section), its primary metric or metrics ("none" for a secondary or descriptive section), for each
metric the source of its minimum effect (the pilot metric whose blinded pooled standard deviation
applies, or "floor only"), the verdict table, and the section's own parameters (the inputs of the
divergence floor, C3's detectable effect, C5's two sizes, C7's statistic and split, W2 (a)'s
floor). Its fields
were fixed on 29 November 2026, except those that depend on open items, which name them: C1's
and the secondary families' comparisons (the marks, item 5), W5's (its components, item 21), the
divergence floors' inputs (item 12's sample size), C3's detectable effect (the examples, item
12) and the machine-time cap (item 1). The verdict table maps conditions on computed quantities only (the
Holm-adjusted superiority rejected, the direction of D, D beyond the minimum effect, the
Holm-adjusted TOST rejected) to words, read first to last by generic code with no question in it
(`tools/verdicts.py`); every tested section has the five outcomes of design.md section 4.9, item
1, with "better" by the direction in which its metric improves between the families, and
"greater than 0" or "less than 0" within a family. No verdict word is in code. A comparison has a
verdict only where its section's comparisons, minimum-effect sources and verdict table are fixed
and its floor and minimum effect are known (owner, 2026-11-28); otherwise the report prints its
statistics with "no verdict" and the open fields. While a section's comparisons are open its
family is provisional, every comparison it computes, and the report says so. A verdict at a mark
reported as not converged is conditional on it (item 32): every section that compares carries
the note, and each comparison carries a "conditional" flag beside its verdict
(`text8_report.flag_conditional`). With the rule file's `not_converged` = {δ, window} (item 18),
each family's late change at each mark of `final` is the mean over its seeds of
`training.convergence.late_change` on `MarkResult.validation_curve`, the family is not converged
where it exceeds δ, and a comparison at that mark is conditional where a family it compares is
(between the families both; W2 the EBT; W3 and W4 their family); C5's comparisons at the whole
training split, whose runs are `final`'s, are at that mark of `final` (`text8_sections.final_mark`;
owner, 2026-12-03), and a comparison of other runs (C5's prefixes, C7, W5) is "not a mark of
final". While item 18 is open every flag reads "not computed: item 18 open", and a section that
compares at a mark of `final` has no verdict, "not converged open (item 18)", as with any other
open rule (`text8_report.report_open`; 2026-12-01), C5 included (design.md section 4.9, item 18:
"no comparison at a mark of final has a verdict"); C5's prefixes, C7 and W5 are not concerned. A
seed with no record at a point of a comparison is excluded and counted only where its
`DivergedRun` (a mark the run did not reach) or `EvaluationExcluded` explains it; a gap nothing
explains makes the stage incomplete, and none of the section's comparisons has a verdict: no
verdict rests on fewer seeds than declared (`text8_sections.group` and `gap`). At a point
without a mark, a `DivergedRun` explains a missing record only for the same size (C5) or the
same component (W5), and only if the run diverged before reaching that point
(`text8_sections.explained`). In C7 a seed with some multipliers or its `C7Initial` missing is a
gap that blocks the section, not an excluded seed; a seed whose every run diverged stays
excluded and counted. Before any run, the pilot checks that every minimum-effect source of the tier's rule file
is one of its `pilot_metrics`, measured at the knob the source assumes (the divergences at knob
1; `report_config.check_minimum_effect_sources`). Numbers are formatted with
`report_common.number`, names with `report_common.DISPLAY_NAMES` (glossary.md).

## 25. Sampling and inference knobs (v1.1)

Every sample that enters a v1.1 metric is drawn the same way, and each family has its C2 knob
(design.md sections 2.1 and 5). No v1.1 sample has been drawn with this code yet.

### 25.1 Family adapters

`tasks/families.py`: one adapter per v1.1 family, an abstract base class as the objectives
are, looked up with `ADAPTERS[Family.AUTOREGRESSIVE]` and `ADAPTERS[Family.EBT]`; another
family raises KeyError. The adapters hold every family branch of the FLOP counts:
`compute/flops.py` gives each family's functions, and the adapter chooses. Each adapter has:

- `family_config(model, thinking, effective_batch, candidate)`: the configuration of a v1.1 run
  (the model as declared for the autoregressive model; `FamilyConfig.ebt_v1_1` with the
  candidate's step size α for the EBT; without a candidate, the configuration whose parameters
  and step costs every candidate shares), which `text8_setup.family_config` asks for;
- `build(config, replay_seed, device)`: the model and its training objective from a
  `FamilyConfig` (the model configuration; for the EBT also its thinking, replay and evaluated
  inference configurations; `FamilyConfig.ebt_v1_1` gives the v1.1 EBT with the replay buffer
  of `ReplayConfig.for_batch` and 4 inference steps);
- `step_flops(kind, …)`, `step_counter(config, length)` and `evaluation_flops`: the FLOPs per
  step, per optimizer step and of an evaluation (section 22);
- `predict(built, windows, initial_seed, batch_size, device, steps=4)`: the float64
  log-probabilities of the next character at every position of evaluation windows; for the EBT
  after `steps` inference steps from initial logits seeded with `initial_seed`, drawn once for
  all rows (`initial`) and passed to each chunk of `batch_size` rows
  (`chunk_log_probabilities`);
- `bpc(built, windows, initial_seed, batch_size, device, steps=4)`: the BPC over the blocks with
  the family's fixed kind (section 26.1) and `likelihood_label(built, initial_seed, steps)`,
  "exact" for the autoregressive model and "exact at s steps, seed k" for the EBT, computed chunk
  by chunk so that only the bits of each block are kept. The step count is an argument because
  items 10 and 25 of design.md section 4.9 evaluate other counts; `primary_bpc` gives the
  primary C1 value at the evaluated count, 4 (item 10). The count is enforced once, by `build`,
  which refuses an EBT configured for another;
- `evaluation_flops(config, rows, length, steps=4)`: the FLOPs of those log-probabilities, not
  training FLOPs: a forward pass for the autoregressive model; for the EBT `steps` inference
  steps (a forward pass and the candidate gradient each; no final energy is computed);
- `embedding_parameters(built)`: the family's vocabulary maps, left out of the non-embedding count
  N (section 23.5);
- `trial_axes` and `trial_space(axes)`: the hyperparameters the family's tuning trials cover, in
  its declared order, each with its spacing (the learning rate, geometric; for the EBT also the
  step size α, geometric), and every combination of their declared values in grid order
  (section 23.7).

The samplers, which only the evaluation and the pilot use, are apart, so that the fingerprint of
the training does not cover them (`tasks/sampling_adapters.py`): `SAMPLING[family].sampler(built,
context)` is the family's sampler in its best exact implementation (section 25.2), and its
`own_score` is the family's only own score, lower is better, with its FLOPs: the negative
log-likelihood in nats of each drawn character, from the logits it was drawn from, for the
autoregressive model; for the EBT the final energy at each generated position after the
evaluated inference from initial logits drawn with the given generator (`inference/sampling.py:
ebt_score`), the energy G4 uses (section 19), computed on the model's device. The EBT's score at
position j is the final-step energy of the optimized prediction given the characters before j:
the character drawn at j enters the scores of later positions through their context, not its
own, and the last character enters no score. This is the quantity of the authors'
self-verification (`model/nlp/ebt.py`, `ebt_advanced_inference`: per position, the argmin of the
final energy over optimized predictions); the text EBT's energy at one-hot characters is not
trained in S2 (no contrastive term, here and in the authors' S2 text runs) and is not used as a
score (design.md section 4.9, item 13).

The scores are per position: a candidate's score in C3 is their mean over its scored positions,
for each family (design.md section 4.9, item 13, fixed 1 December 2026; `sequence_cost`, the
one rule of best-of-N by the own score, used by C3 and by the autoregressive knob). `text_lm` builds its models and objectives with the
adapters, with the same parameters from the same seeds as before; its `predict`, `restore` and
`generate` keep their own paths, which return what the v1.0 result files record (the logits,
the energies and the passes of `Predictions`; the model and loop of a checkpoint).

### 25.2 Sampling

`inference/sampling.py: categorical_draw(logits, temperature, generator)` draws one character
per row from softmax(logits / temperature), the softmax and the draw in float64 on the CPU
(docs/numerics.md). It is the draw of the v1.0 generation (section 18.5), which now calls it at
temperature 1: dividing by 1.0 is exact, so the v1.0 samples are unchanged.

A `Sampler` draws N sequences of L characters after a prompt at a temperature and a knob value,
every draw from one CPU generator. It has two steps, one code path for every family: `generate`
checks the request and draws (`Generated`: the sequences, the negative log-likelihood of each drawn
character for the autoregressive model and None for the EBT, the generation FLOPs and, as a
comparison, the generation FLOPs of recomputing the whole sequence for every character, section
22.6); `own_score` scores a finished generation (`Score`: the values and their FLOPs). `sample` is
the two in turn and returns `Samples`: the sequences, the own score of each generated character, the
generation FLOPs, the own-score FLOPs and the comparison FLOPs. C6 times `generate` only and the own
score apart (section 26.9). The prompt and the first L − 1 generated characters must fit in the
context: positions do not slide.

- `AutoregressiveSampler`: the knob is best-of-N. N × knob sequences are drawn in one batch,
  one character at a time, from the logits of the last position (with or without the key-value
  cache, section 25.6); the score of each character is its negative log-likelihood at
  temperature 1 from the same logits. Each returned sequence is the one of its group of knob
  candidates with the lowest mean negative log-likelihood per character (`sequence_cost`,
  section 25.5; item 13).
- `EBTSampler`: the knob is the number of thinking steps, with every other setting of the
  evaluated inference (`dataclasses.replace`). Each character is drawn from the final logits of
  the newest prediction after knob steps from fresh N(0, 1) initial logits. By default the
  observed stream is cached and the steps run on the newest prediction only (section 25.6); the
  reference path (`incremental=False`) recomputes the whole sequence, as the v1.0 generation and
  the authors' code do, with its earlier positions starting from zero logits so that both paths
  draw the same numbers. Generation with Langevin noise is refused. The own score is then
  computed once over the finished sequence, with the evaluated inference of 4 steps: at each
  generated position the final-step energy of the prediction given the characters before it
  (section 25.1).

### 25.3 Entropy and its target

`inference/temperature.py`. The entropy of a sample is its unigram entropy in bits, −Σ p log₂ p
over the frequencies p of its characters; the entropy of a set of samples is the mean over the
samples (design.md section 4.9, item 11). The target (`entropy_target`) is the same measure on
the non-overlapping consecutive slices of the sample length of text8's validation split, with the
interquartile band of the slices' entropies. The units do not affect the matching, since the
target and the samples use the same measure.

`entropy_curve` draws the samples at every temperature of a grid and records their entropy; the
quality metrics (section 26) are computed from the same samples, so the quality-entropy curve is
always produced.

### 25.4 Temperature search

`temperature_for_entropy` uses common random numbers: each evaluation draws from a new CPU
generator seeded with the same seed, so the sampled entropy is a deterministic function of the
temperature for that seed. `bisect_temperature` evaluates both ends of the bracket, then bisects
until an evaluated entropy lies within the stated tolerance of the target, for at most the stated
number of iterations; the tolerance and the number of iterations are arguments without defaults.
Its outcome is one of:

- found: the temperature and its entropy;
- not monotone: the evaluated entropies, ordered by temperature, decrease somewhere; the bracket
  is returned instead of a point;
- not bracketed: the target lies outside the entropies at the ends;
- not converged: the iterations ran out; the last bracket is returned.

Every evaluated (temperature, entropy) pair is returned with the outcome.

The stages bracket the search with the curve (`temperature_on_curve`; design.md section 4.9,
item 11, "bisection between grid points"): the curve of section 25.3 is drawn first, and the
bracket is the first pair of neighbouring grid temperatures whose entropies on the curve enclose
the target. Both use the same seed, so the ends of the bracket give the curve's entropies again.
When no neighbouring pair encloses the target, the outcome is not bracketed, with the grid's ends
as the bracket and the curve's points as the evaluations; only the tolerance and the number of
iterations are configured.

### 25.5 Best-of-N

`inference/best_of_n.py: choose(costs)`: the index of the lowest cost along the last dimension,
the first among equal costs. It is the only implementation of the choice: the autoregressive
sampler chooses with it by the mean negative log-likelihood per character (`sequence_cost`,
the rule C3 uses too; among candidates of one length the sum chose alike), and the G4 summary
of v1.0
(`experiments/inference_g3_g4.best_of_n_summary`, formerly `best_of_n`) chooses with it by the
final energy, with the same numbers and keys as before. One v1.0 computation applies the same
rule in its own line: the MNIST G4 table's PSNR of the lowest-energy candidate
(`experiments/inference_mnist.py`, `energies[:, :n].argmin(dim=1, keepdim=True)`, the first
among equal energies as `torch.argmin` returns it), left as v1.0 wrote it so that the v1.0 code
and numbers stay unchanged. No other model chooses.

### 25.6 Key-value caches

`inference/kv_cache.py: KeyValueCache(model, capacity)`: `prefill(tokens)` runs the prompt
through the blocks with the causal mask, stores every block's keys and values and returns the
logits after the last prompt position (the output map at that position only); `step(token)`
computes the query, key and value of one new position, appends its key and value, attends to
every stored position without a mask and returns the logits after it. Positions are absolute
from 0, so the cache holds the whole sequence; there is no sliding window. Cached and uncached
logits differ only by rounding: the linear maps and the softmax of one row are bitwise those of
the full sequence, but a one-row attention product is not bitwise the same row of the square
product. The test compares them in float64 on the CPU with 1e-14, the rule of docs/numerics.md
(consequence 2) for batched against per-example computations (decided 26 November 2026; the
largest difference measured is 3.8e-15), and on MPS with the float32 defaults.

`ObservedStreamCache(model, capacity)` and `NewestPredictionEnergy(model, cache)`: the EBT's
observed stream (the step-index token and the observed characters) is causal and does not depend on
the candidates, so it is computed once per character and its per-layer keys and values are kept
across characters; the last block's output is not computed, since no prediction uses it. A
prediction attends only to the observed stream up to its position and to itself
(`models/causal_attention.py: prediction_attention`, and the same pattern in the full layout's
mask), and nothing in the thinking loop couples positions: the energy of each position depends on
its own candidate only, the loop differentiates the sum of the energies, the step size α · exp(E/9)
and its jitter are per position, the softmax and `norm_pred` act per position, the Langevin noise is
per element, and there is no gradient normalization or clipping. So thinking on the newest
prediction alone, through `NewestPredictionEnergy`, gives the newest position of the full
computation. The tolerance, decided 27 November 2026, applies the 1e-14 rule of docs/numerics.md
(consequence 2), which concerns one computation, per thinking step: in float64 on the CPU
(`tests/test_ebt_generation.py`, both layouts), one optimized step from the reference path's
candidate at each step t of a 4-step trajectory equals the reference's step t + 1 and its step
energy within 1e-14. Over a trajectory each step starts from the previous step's rounded result, so
the rounding compounds with the steps: the largest absolute difference of the newest position's
logits, measured on the CPU of macOS on arm64 with torch 2.15.0, was 3.8e-15, 1.1e-14, 1.6e-14,
1.6e-14 and 2.9e-13 at 1, 2, 3, 4 and 8 steps (docs/numerics.md, consequence 2). The largest
per-step difference measured is 4.5e-15 there and 9.8e-15 on Linux x86, within 2% of the 1e-14
tolerance; the tolerance is unchanged. At 4 steps, with both paths drawing the same numbers, the
drawn characters and the own scores are identical, and the newest position's logits, step energies
and final energy agree within 1e-12.

### 25.7 Generation FLOPs

The executed matrix products of each sampler (the FLOP rule of section 22), from
`compute/flops.py`, with P the prompt length, L the generated length, R the rows drawn (N ×
knob for the autoregressive model, N for the EBT), ℓ the linear maps of one token (32 D² at
FFN_MULTIPLIER 4) and P_s = STEP_TOKENS = 1; F_AR(t) is the forward count of the autoregressive
model over t positions (section 22.3), and F(t), G(t) the forward and candidate gradient counts
of the EBT over t positions:

- autoregressive, with the cache (generation): R · [prefill(P) + Σ_{i=1}^{L−1} step(P + i)],
  prefill(P) = depth · (P · ℓ + 4 P² D) + 2 D V and step(k) = depth · (ℓ + 4 k D) + 2 D V, with k
  the keys attended to; its own score comes from the same logits and adds nothing;
- autoregressive, without the cache (the comparison line): R · Σ_{i=0}^{L−1} F_AR(P + i);
- EBT, cached, with knob steps s (generation): R · Σ_{i=0}^{L−1} [obs_i + s · 2 f(k_i)], with
  k_i = P_s + P + i observed positions; obs_0 = (depth − 1)(k_0 ℓ + 4 k_0² D) + 2 k_0 D · 3D for
  the step-index token and the prompt, obs_i = (depth − 1)(ℓ + 4 k_i D) + 2 D · 3D for one new
  position; f(k) = depth · (ℓ + 4 k D) + 2 V D + 2 D, the newest prediction's forward pass, and
  its candidate gradient differentiates each product once (2 f per step);
- EBT, own score: R · [4 · (F(P + L − 1) + G(P + L − 1)) + F(P + L − 1)];
- EBT, recomputing the whole sequence (the comparison line): R · Σ_{i=0}^{L−1} s · (F(P + i) +
  G(P + i)).

Analytic and measured counts (FlopCounterMode, which measures generation and own score
together), N = 2, P = 3, L = 4:

| family | size (V, D, depth, head width) | layout | setting | generation | own score | measured (both) | uncached generation |
|---|---|---|---|---|---|---|---|
| autoregressive | (7, 12, 2, 4) | — | cache, best-of-1 | 116 544 | 0 | 116 544 | 354 336 |
| autoregressive | (7, 12, 2, 4) | — | cache, best-of-3 | 349 632 | 0 | 349 632 | 1 063 008 |
| EBT | (7, 12, 2, 4) | split | 1 step, cached | 238 848 | 1 780 800 | 2 019 648 | 1 147 008 |
| EBT | (7, 12, 2, 4) | split | 3 steps, cached | 556 800 | 1 780 800 | 2 337 600 | 3 441 024 |
| EBT | (7, 12, 2, 4) | full | 1 step, cached | 238 848 | 2 599 104 | 2 837 952 | 1 730 304 |
| EBT | (7, 12, 2, 4) | full | 3 steps, cached | 556 800 | 2 599 104 | 3 155 904 | 5 190 912 |
| autoregressive | (6, 16, 3, 8) | — | cache, best-of-1 | 305 664 | 0 | 305 664 | 924 672 |
| autoregressive | (6, 16, 3, 8) | — | cache, best-of-3 | 916 992 | 0 | 916 992 | 2 774 016 |
| EBT | (6, 16, 3, 8) | split | 1 step, cached | 673 280 | 4 637 952 | 5 311 232 | 2 995 200 |
| EBT | (6, 16, 3, 8) | split | 3 steps, cached | 1 500 672 | 4 637 952 | 6 138 624 | 8 985 600 |
| EBT | (6, 16, 3, 8) | full | 1 step, cached | 673 280 | 6 618 624 | 7 291 904 | 4 432 128 |
| EBT | (6, 16, 3, 8) | full | 3 steps, cached | 1 500 672 | 6 618 624 | 8 119 296 | 13 296 384 |

The uncached paths are measured too: the autoregressive model without its cache and the EBT's
reference path match their counts exactly (`tests/test_generation_flops.py`, which also checks
two hand counts). The EBT's cached generation does not depend on the layout, since both layouts
give each prediction the same attention pattern.

The fill-in-the-middle transform is not built here: its variant trains in v1.2 (design.md
section 4.9, item 24, fixed 2026-12-01), and the transform is built in v1.2 with the code that
trains it.

## 26. Metrics (v1.1)

`metrics/`, layer 6: every metric of design.md section 5, with its source and its open
parameters. Every value of a metric is a required argument without a default, so that the
protocol gives it: item 8's (the n-gram order of the divergence, the compressor and its level,
the calibration bins, how better candidates are judged) are fixed since 29 November 2026, and
only item 12's, the sample length and count, remain open; the tests pass their own values. The
score reduction of item 13, the mean (fixed 1 December 2026), is applied by the `c3` stage before
the costs reach `select`. Every metric returns a typed record whose
fields are always present (None when undefined). Moved here or next to it in v1.1, unchanged:
the BPC functions from `tasks/text.py` to `metrics/likelihood.py`, `training/evaluation.py` to
`inference/evaluation.py`, and `selection_fraction` with its tolerance from
`experiments/inference_g3_g4.py` to `metrics/selection.py`; the v1.0 experiments call them there.

### 26.1 Likelihood

`metrics/likelihood.py: bpc_over_blocks(log_probabilities, target, kind)`: the bits per character
over the non-overlapping blocks of held-out text (design.md section 4.8), the same blocks for
every family: the sum over blocks of each block's −Σ log₂ p(target) (`block_bits`) over the number
of characters. The `Bpc` record carries its kind, `LikelihoodKind.EXACT` or
`LikelihoodKind.UPPER_BOUND`, and the label a report shows, and refuses to be made without a
kind. Each family adapter fixes its kind (`FamilyAdapter.bpc`; decided 26 November 2026): the
autoregressive model is exact ("exact"); the EBT is exact for the stated inference step count and
initial-candidate seed ("exact at 4 steps, seed s"). At every position the EBT outputs a
normalized distribution over the 27 symbols conditioned only on the preceding characters, so the
product of these conditionals is a proper joint distribution and its bits per character are an
exact code length, not a bound; the diffusion families' variational bound is an upper bound.

### 26.2 Character n-gram floor

`metrics/ngram.py`: the floor of design.md section 4.6, a character n-gram model with interpolated
Kneser–Ney smoothing as [Chen-Goodman] define it (Section 2.7, Equation 13):

p_KN(w_i | w_{i−n+1}^{i−1}) = max{c(w_{i−n+1}^i) − D, 0} / Σ_{w_i} c(w_{i−n+1}^i)
+ D / Σ_{w_i} c(w_{i−n+1}^i) · N₁₊(w_{i−n+1}^{i−1} •) · p_KN(w_i | w_{i−n+2}^{i−1}),

with the counts of every lower order replaced by the continuation counts of Equation (14),
N₁₊(• w_{i−n+2}^i), the number of distinct characters seen before the shorter n-gram. Each order k
has its own discount from Equation (11), D_k = n₁ / (n₁ + 2 n₂). The recursion ends, as in Section
2.3, at the zeroth-order uniform distribution 1 / |V|, into which the unigram level is
interpolated by the same equation. A context never seen at an order takes the next lower order's
distribution; a position with fewer earlier characters than the order needs uses those it has.
The order is chosen on validation data among candidate orders given as an argument
(`choose_order`; the lowest validation BPC, the first among equal values).

Equation (11) is undefined where no n-gram of an order has count 1 or 2. With text8's 27 symbols
this happens at the unigram level for every order: every character has three or more distinct
predecessors, so its continuation count is at least 3 (on the first 1 000 000 training
characters, n₁ = n₂ = 0 at the unigram level of the models of orders 2 to 6, while their
levels of orders 2 and above have singletons). Decided 26 November 2026: at any order whose
count-of-counts has no singletons (n₁ = 0), D = 0. The estimate assigns unseen mass in proportion
to singletons; with none, no mass is reserved, the limit of the formula as n₁ → 0 (it already
gives 0 when n₁ = 0 and n₂ > 0). At the unigram level of text8 all 27 symbols are seen, so the
uniform floor receives weight 0. The rule has no argument (`ngram.discount`).

Counts are stored as sorted int64 arrays of integer-coded n-grams (the code of x₁ … x_k is
Σ_j x_j · V^(k−j)) with int64 counts, and per context its count total and its number of distinct
continuations, so the memory follows from the number of distinct n-grams. Measured on the CPU
(this Mac) on slices from the start of text8's training split, with the projection to 90 000 000
characters by a power law fitted through the three sizes:

| order | model at 1M | 4M | 16M | projected 90M (exponent) | bound 90M | build 1M / 16M | projected build | build peak 16M | projected peak |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.01 MiB | 0.01 MiB | 0.01 MiB | 0.01 MiB (0.05) | 0.01 MiB | 0.02 / 0.25 s | 1.4 s | 275 MiB | 1.5 GiB |
| 3 | 0.12 MiB | 0.17 MiB | 0.21 MiB | 0.3 MiB (0.19) | 0.3 MiB | 0.03 / 0.45 s | 2.6 s | 275 MiB | 1.5 GiB |
| 4 | 0.76 MiB | 1.21 MiB | 1.79 MiB | 3 MiB (0.31) | 9 MiB | 0.05 / 0.73 s | 4.0 s | 275 MiB | 1.5 GiB |
| 5 | 2.89 MiB | 5.30 MiB | 9.02 MiB | 19 MiB (0.41) | 240 MiB | 0.07 / 1.06 s | 5.5 s | 276 MiB | 1.4 GiB |
| 6 | 7.88 MiB | 16.29 MiB | 31.06 MiB | 74 MiB (0.49) | 1.9 GiB | 0.11 / 1.48 s | 7.6 s | 287 MiB | 1.4 GiB |

The bound counts every possible n-gram up to min(27^k, 90 000 000) at 16 bytes and every context
at 24 bytes. The build peak (tracemalloc, which sees NumPy's allocations) is dominated by the
int64 codes of every position and their sort, about 17 bytes per character, linear in the slice.
On the same 1 000 000 characters (900 000 for training, the last 100 000 held out), the
held-out BPC is 3.406950, 2.928267, 2.505104, 2.237869 and 2.170955 at orders 2 to 6, with the
rule D = 0 at the unigram level. Every distribution sums to 1 over the 27 symbols for every
context (`tests/test_ngram.py`).

### 26.3 Sample-quality divergences

`metrics/divergence.py`, the primary measure of C2 (design.md section 5):

- `ngram_divergence(samples, reference, n, vocabulary)`: the Jensen–Shannon divergence in bits,
  (KL(P ‖ M) + KL(Q ‖ M)) / 2 with M = (P + Q) / 2 and base-2 logarithms, between the character
  n-gram frequencies of the samples and of held-out rows; 0 for identical frequencies and 1 for
  disjoint supports. n-grams are counted within each row. n = 8 (item 8, fixed 29 November 2026
  from the measurement M12, `tools/v11_budget/metric_choice.py`).
- `ncd(x, y, compressor)`: the normalized compression distance of [Cilibrasi-Vitanyi],
  NCD(x, y) = (C(xy) − min(C(x), C(y))) / max(C(x), C(y)). A real compressor finds repetitions
  only within its window, so beyond it C(xx) ≈ C(x) fails and the distance stops measuring
  similarity [Cebrian] (their tests found the break at gzip's 32 KB window and at half of bzip2's
  900 000-byte block; the paper was not read first-hand here, only its bibliographic record and
  quotations of its table). The function raises unless the compressor's window exceeds
  len(x) + len(y). Fixed with item 8 (29 November 2026): xz, LZMA2, level 9, a dictionary of
  64 MiB, which exceeds len(xy) at 5000 × 256 characters per side; x the samples joined by "\n",
  y the held-out windows joined by "\n" (`sample_quality.joined_pair`).
- The held-out rows (`experiments/sample_quality.py: reference_windows`, item 8): as many
  random non-overlapping windows as there are samples (`sample_count`, the one field of both) of the sample length of `reference_split` ("test" for the
  confirmatory stages; the pilot, which never reads the test split, takes the validation
  split's), the split cut into consecutive blocks of the sample length and the windows drawn
  among them without replacement by a declared seed (`REFERENCE_SEED`); further sets, as the
  floor's rule (b) needs, are disjoint from the first. Reason: two adjacent contiguous slices are
  more alike than random places of text8, since they share articles; windows match how samples
  are made, many short independent pieces.
- Helpers for the prefix-representativeness measurement of design.md section 4.9, item 28: the
  word-unigram counts, the counts of character n-grams hashed into a given number of buckets
  (the n-gram's bytes as an integer, times 2⁶⁴ / φ modulo 2⁶⁴, the upper 32 bits modulo the
  buckets), and the same Jensen–Shannon divergence. The measurement itself (200 slices and the
  percentile) is a tool.

NCD(x, x) of 8 000 characters of random words, the stated overhead in `tests/test_metric_suite.py`:
gzip 0.030 (one length-distance pair per at most 258 bytes, DEFLATE's longest match), xz 0.013,
bzip2 0.26 (0.23 at 2 000 and 0.32 at 30 000 characters); for two independent texts bzip2 gives
1.03, above 1.

### 26.4 Compressors and the compression ratio

`metrics/compression.py`. A `Compressor` carries its window: `gzip_compressor(level)` (gzip format
through zlib, wbits 31, a 2¹⁵ = 32 768-byte window, the largest zlib allows: Python's zlib
documentation; its matches reach back at most MAX_DIST = 32 768 − 262 = 32 506 bytes, since zlib's
deflate.h subtracts MIN_LOOKAHEAD = MAX_MATCH + MIN_MATCH + 1 = 258 + 3 + 1, and `Compressor.window`
is that distance), `bzip2_compressor(level)` (blocks of 100 000 · level bytes, each compressed
independently: bzip2 manual, sections 2.5 and 2.6) and `xz_compressor(level, dictionary)` (LZMA2
with the dictionary set explicitly). The compression ratio (`compression_ratio`, a diagnostic only):
len(bytes) / len(compressed) of N samples joined by "\n", over the same measure of N validation
slices; each sample and slice is at most 32 KB.

### 26.5 Calibration

`metrics/calibration.py: expected_calibration_error(probabilities, target, bins)`: the expected
calibration error of the top-1 confidence with equal-width bins [Guo]: bin m holds the positions
whose confidence lies in I_m = ((m − 1) / M, m / M], and ECE = Σ_m |B_m| / n · |acc(B_m) −
conf(B_m)|, with acc(B_m) the share of positions of the bin whose most probable character is
the target and conf(B_m) their mean top-1 probability, as [Guo] define them in their Section 2;
the per-bin counts, accuracies and confidences are returned with it. The number of bins is 15
(item 8, 29 November 2026), as [Guo] Table 1 ("ECE (%) (with M = 15 bins)"); calibration is
supplementary and no stage computes it yet, so the number has no protocol field.

### 26.6 Diversity

`metrics/diversity.py`:

- `distinct_n(samples, n, unit)` [distinct-n]: the distinct n-grams of all samples over the total
  number of their tokens, characters or space-separated words, as Li et al. define it ("the number
  of distinct unigrams and bigrams divided by total number of generated words", Table 2 caption;
  section 5.2);
- `self_bleu(samples, n)` [Texygen]: the mean over samples of the BLEU of each against all the
  others, over words, uniform weights over orders 1 to n. Texygen computes it with NLTK's
  `sentence_bleu` and `SmoothingFunction().method1` (`utils/metrics/SelfBleu.py`); NLTK is not a
  dependency here, so `bleu` follows NLTK's `nltk/translate/bleu_score.py` [NLTK]: counts clipped by
  the maximum over references, denominators at least 1, a zero precision counted as epsilon = 0.1
  matches (method1), the brevity penalty against the closest reference length (the shorter among
  ties), and BLEU 0 when no unigram matches;
- `duplication(samples)`: the share of samples identical to another sample.

### 26.7 Self-scoring selection (C3)

`metrics/selection.py`: `select(errors, costs)` takes the family's own choice
(`inference/best_of_n.choose`, the lowest own cost), the mean error of a uniformly random
candidate (the row mean) and of the oracle (the lowest error), and the fraction (random −
chosen) / (random − oracle) of the v1.0 G4 definition (section 19), undefined within the moved
tolerance. `self_selection(candidates, costs, judge)` takes the errors from a judge given by the
caller, the judge of item 8 (fixed 29 November 2026: the bits per character under the n-gram
model of order 11); C3 selects with it (section
23.7). The own costs are the samplers' per-position scores, `Sampler.own_score`, the one
implementation of each family's score (section 25.1): for the autoregressive model the negative
log-likelihood of each drawn character, for the EBT the final-step energy of the optimized
prediction given the characters before each position, the quantity of the authors'
self-verification; the EBT's energy at one-hot characters, untrained in S2, is not a score
(item 13). The G4 summary of v1.0
(`best_of_n_summary`) now calls `select`, with the same numbers.

### 26.8 Memorization

`metrics/memorization.py`: the share of the 20-character windows of the samples that occur in the
training text, against the same share for held-out rows; overlapping windows all count, so a
copied span of 20 + k characters counts k + 1 windows. The index (`build_index`) holds the sorted
64-bit polynomial hashes (Σ_j x_j · 1 000 003^(20−j) modulo 2⁶⁴) of every 20-character window of
the training text with each window's start (uint32) and the text itself; every hash hit is
confirmed by comparing the characters of every stored window with that hash, so a collision never
counts (`tests/test_memorization_latency.py` forces every hash to collide). Measured on slices
from the start of text8's training split:

| characters | index | build | build peak |
|---|---|---|---|
| 1 000 000 | 12.4 MiB | 0.10 s | 26.7 MiB |
| 4 000 000 | 49.6 MiB | 0.63 s | 106.8 MiB |
| 16 000 000 | 198.4 MiB | 4.80 s | 427.2 MiB |
| 90 000 000 (projected) | 1.09 GiB (13 bytes per character: 8 hash, 4 start, 1 character) | about 50 s (power law, exponent 1.38) | about 2.3 GiB (linear) |

A lookup of 19 050 windows took 3 to 6 ms at every size.

### 26.9 Latency and peak memory

`metrics/latency.py`: `time_to_first_character` and `throughput` time the generation of a sampler of
section 25.2 (`generate`, without the own score) at a batch size and a knob value, after a given
number of warm-up calls, for a given number of timed calls, each from a generator with the same
seed; the device is synchronized before every clock read (`torch.cuda.synchronize` on CUDA). They
report every time, the median and the 90th percentile (NumPy's default percentile) and the
characters per second at the median, with the `Conditions` of design.md section 5 in one record:
machine and processor, device, batch size, sequence length, precision, the sampling temperature
of the timed generation (none for the own score), the Python, PyTorch and NumPy versions, the
free memory, and the load averages as the trace of other processes. The free memory has one
definition in v1.1 (`runtime/memory.py: free_memory`; owner, 2026-12-31), which Stage 1's
`memory.json` uses too: on CUDA NVML's free device memory, `nvmlDeviceGetMemoryInfo`'s `free`,
"Unallocated device memory (in bytes)" ([NVML API]), read without a CUDA context; on the CPU null
with the reason. Not `torch.cuda.mem_get_info` ("Return the global free and total GPU memory for
a given device using cudaMemGetInfo", PyTorch 2.15), the same quantity read through a CUDA
context, which the parent of Stage 1's measured children must not create. v1.1's timing refuses
any device but the CPU and CUDA: a device whose queue nothing waits for would give a wrong time.
Until 31 December 2026 the free memory was macOS's `memory_pressure` reading, null elsewhere, and
Stage 1 kept a second copy of it, which stopped M1 on Linux (`memory_pressure` does not exist
there); both were removed (owner, 2026-12-31). `repeats_for_percentile(p, margin, confidence)` = ⌈z² p (1 − p) / margin²⌉: 23 886 calls
for the 90th percentile within 0.5% at 99% confidence, the condition of the C6 floor (design.md
section 4.5), which C6 uses. The table of [MLPerf inference rules] rounds this count up to 24 576
and calls itself a suggested starting point. `time_own_score` times the own score of a finished
generation apart, with the same conditions and record (`measure` "own_score"): it is a cost of C3,
not part of C6 (design.md section 4.9, item 16).

`runtime/memory.py: memory_snapshot(device)`, which the training log uses as well, apart from the
timing: on CUDA the peaks since the timing's or the run's start (section 26.12); on the CPU only
the process's peak resident set size (`resource.getrusage`), labelled as process memory, since
tracemalloc does not see PyTorch's tensor allocations. Each timed record carries
`largest_memory`, the largest snapshot taken after each timed call.

Not built: MAUVE (exploratory only, design.md section 5; it needs an external feature model and
decides nothing). Energy per character is measured by section 26.11 (item 23, fixed in part).

### 26.10 Timings in a stated thermal steady state (Stage 1)

The timings of Stage 1, M1 (`tools/v11_budget/measure.py`, `step.py`) and M6 and M7
(`tools/v11_budget/latency.py`), are made in a stated thermal steady state (owner, 2026-12-02):
every timed setting records the machine's thermal pressure level at its start and end, reaches
its own steady state before its timed calls, and M1 starts from a heat soak.

**The evidence (owner, 2026-12-02).** From the macOS unified log of the unit of 2 December 2026
(thermalmonitord, "mTPL"), with the laptop open on an active cooling pad: the thermal pressure
level rose from 0 to 1 at 02:18 and to 2 (heavy) at 02:20, about 7 minutes after M1's first run
(A) began (02:13); it stayed 2 through the second run (B, 02:24 to 02:35) and fell to 0 within a
minute after M1 ended. During M6 and M7 the level was 0, except 1 from 03:25 to 03:34, while the
autoregressive model at knob 8 and batch size 32 ran (reconstructed from the records' own call
times, which sum to 8.52 h of the 8.57 h). In M1, one setting lay outside 10% (512 × 8, context
256, micro-batch 32, the autoregressive model: B / A = 1.104; the 62 settings measured in both
from 0.939 to 1.104, 1.004 at the median); the heavy settings measured at level 1 in A and at 2
in B were 7% slower in B (median ratio 1.071, 8 settings), while the light settings did not
differ even at level 2 (median 1.000, 35 settings). The timings depend on the thermal state, and
that M1 is not accepted by its rule (docs/reproducing.md, "The timing units").

**The thermal state.** Every timed setting records NVML's thermal reading of the GPU at its start
and end (`gpu_thermal` in its conditions: temperature, SM clock, clocks event reasons with
`thermal_slowdown` and `throttled`; section 26.12), M1 in each setting's conditions, M6 in the
conditions of each timing of each kind, M7 per batch size. Where it cannot be read, each field is
null with the reason, never a default. On the Mac, until 3 December 2026, the reading was the
macOS thermal pressure level (the Darwin notification `com.apple.system.thermalpressurelevel`,
read through libSystem, as [Bazel thermal] reads it); its reader was removed on 31 December
2026 with every other part that measured v1.1 on macOS (owner).
On a GeForce GPU the SM clock, not the slowdown flag, shows what heat does to a timing: GPU Boost
raises the clocks "when sufficient power and thermal headroom are available" ([GPU Boost]) and "If
the GPU cannot safely run at the selected clocks, for example due to thermal or power reasons, it
will dynamically lower the clocks" ([GPU Boost]), so a clock lowered by heat need not raise
`thermal_slowdown`. The comparisons therefore show the clock at each timing's start and end (below).
Neither NVIDIA source states at which temperature the clock begins to fall on an RTX 4090. That
generation does not heat the GPU, the reason M6 and M7 have no heat soak, rests on the Mac's
evidence of 2 December 2026 and is not verified on the RTX 4090: it is judged from the clocks of the
first pod records.

**The steady state of a setting** (`tools/measurement.py: steady_state`, the one implementation
M1 and M6/M7 share) follows [Georges] section 4.2: before a setting's timed calls, its own
workload runs until the coefficient of variation (the sample standard deviation over the mean)
of the last k iterations falls below a threshold ("say 0.01 or 0.02"); with the values of their
evaluation, k = 10 and a coefficient of variation below 0.02 ([Georges] section 6.2.2, "following
Section 4.2"), and at most 30 iterations, this project's cap (section 4.2 names its cap q with no
value; 30 follows the 30 iterations per invocation of their section 6.1). An iteration is
M1's training step (its forward-backward time is read), and for M6 and M7 a call of the kind
timed next (time to first character, throughput, or the throughput of one M7 batch size). When
the limit comes first the setting is measured all the same and recorded as not steady:
[Barrett] found that a steady state must be checked, not assumed, since many of their process
executions never reached one, and report such executions as not steady. Each record holds the
iterations run, every iteration's time, the final coefficient of variation and whether it was
below the threshold (`steady_state`). PyTorch's own adaptive timer applies the same kind of
stopping rule to the spread of its blocks; its docstring in the installed PyTorch 2.15
(`torch/utils/benchmark/utils/timer.py`, `Timer.adaptive_autorange`) reads: "Similar to
`blocked_autorange` but also checks for variability in measurements and repeats until
iqr/median is smaller than `threshold` or `max_run_time` is reached." The steady state replaces
the fixed warm-up of before (M1's 2 training steps, M6's 10 calls, M7's 1 call); M1's
evaluation keeps its 2 warm-up calls (`--evaluation-warmup`), since the rule of M1 compares the
forward-backward medians.

**The order of the settings** (owner, 2027-01-01). Within each size (and context), M1 runs the
autoregressive model and the EBT at each k, and M6 and M7 run both families, every knob, batch size
and length and each setting's timings, in an order drawn from a fixed seed
(`tools/v11_budget/common.py: measurement_order`, the one function both share; `--order-seed`,
default 0); the sizes keep their given order, and M1's heat soak still comes first. Until 1 January
2027 every size ran the autoregressive model first and the EBT after it, and an M6 setting's ten
timings ran in a row, so a drift of the machine over the hours of a run (its load, its clock) fell
on one family and never between the timings compared. The order follows the practice [Mytkowicz]
call experimental setup randomization, which "runs each experiment in many different experimental
setups; these experiments result in a distribution of observations which we summarize using
statistical methods to eliminate or reduce measurement bias" (section 1); their setups vary the link
order and the UNIX environment's size (section 7.1.2), and here the setting's place in the hours of
a run is the factor varied. The seed is recorded in each invocation in `command.json` and each
record holds it with the setting's position, so the order can be reproduced; a resumed run, which
skips the settings already recorded, continues the same order, and a resume with another seed is
refused.

**What each timing holds** (2027-01-01). M1's optimizer part holds, besides the clipping and the
optimizer step, the work the objective does once per optimizer step: the EBT's store of its rows in
the replay buffer (`step.py: Training.step`; nothing for the autoregressive model). Every training
step of the EBT does that work; until 1 January 2027 the clock stopped before it, the next step's
first synchronization absorbed its GPU work, and the EBT's step looked cheaper than it is. In M6 and
M7 one untimed call of the same workload follows each timing's peak reset, before its timed calls
(`latency.py: WARMUP`): the reset releases what the caching allocator held after the steady state
("Calling `empty_cache()` releases all unused cached memory from PyTorch so that those can be used
by other GPU applications", [PyTorch CUDA semantics], "Memory management"), and until 1 January 2027
the first timed call of every timing filled it afresh.

**The heat soak of M1** (`tools/v11_budget/heat_soak.py`). The evidence shows training load
heating the machine to heavy within minutes and generation not heating it, so M1 alone starts
from a heat soak: after the wait for an idle GPU and before the first setting of each
`measure` invocation, one fixed heavy workload, the largest setting of the grid that fits in
memory (the main-context grid in reverse order, the largest size, micro-batch and k first, each
tried in its own process until one does not run out of memory), trains in windows of 1 minute,
for at least 10 minutes and then until the medians of the forward-backward time of two
consecutive windows differ by less than 1%, for at most 30 minutes. These three numbers are this
project's conventions. They were set on the Mac, from the 7 minutes its thermal pressure level
took to reach 2 (heavy) under M1's load on 2 December 2026: 10 minutes is that time with a margin,
1% lies well inside the 10% of M1's rule, and 30 minutes bounds the time. They carry over to CUDA
as conventions; no such time has been measured on the RTX 4090 yet, and the windows' record shows
there whether the plateau was reached.
The record in the invocation's entry of `command.json` (`heat_soak`) holds the setting soaked and
those that ran out of memory before it, each window (steps, median time, NVML's thermal reading
at its end) and whether the plateau was reached; when it was not, M1 is measured all the same. Both runs
of M1 start this way, so that A and B are measured from the same state. A dry run runs the heat
soak for one window only, recorded as dry.

**The comparisons.** M1's repeatability rule is unchanged (every setting within 10%, or out of
memory in both). `compare-m1` prints each setting's GPU temperatures (start→end, "!" under a thermal
slowdown, "?" where not read), its SM clock at start and end, marked "↓" where it fell by more than
5% (`machine.CLOCK_DROP`, this project's convention, half of C6's 10% floor), and steady-state flags
in both runs; the M6 section of M1b's report shows, per setting, the SM clock of the timing whose
clock fell most, marked the same way. Where the two runs of a comparison, or M6's timings, ran on
GPUs of different UUIDs, a CRITICAL line names every UUID and the comparison goes on: nothing is
refused (owner, 2027-01-01). The benchmark runs on one pod without a stop, so the case has not
happened; its handling is added only if it does.

### 26.11 Energy per character (item 23, option 3)

Item 23 is fixed in part (owner, 2026-12-02; design.md section 4.9): energy is measured on the
platform the timings of v1.1 are made on, the RTX 4090 (section 26.12), from the GPU's own energy
counter (`tools/energy.py`), and it is closed once the energy check below has passed there. Until
31 December 2026 the code also held the Mac's sources of option 3, checked on the Apple M5
machine on 2 December 2026 (M9): the chip's energy from the IOReport counters through
zeus-apple-silicon ([Zeus Apple silicon]) and the system's input energy from the smart battery's
power telemetry in the I/O registry (`ioreg`), with checks of the one against the other and of
the battery's state. v1.1 is measured on CUDA only, so those sources, their checks and the
optional extra `energy` were removed (owner, 2026-12-31). Energy per character is the energy
above idle of a timed generation over the characters it generated: the GPU's energy is read for
the whole board, so a measurement subtracts the idle power measured just before and after it
(the mean of the two idle phases) and reports the energy above idle with the idle power beside
it. Where the counter cannot be read, its figure is null with the reason, never a default.

**On an NVIDIA GPU (CUDA; owner, 2026-12-03; section 26.12).** The main source is the GPU's
energy from NVML's cumulative energy counter (`nvmlDeviceGetTotalEnergyConsumption`, mJ since
the driver was loaded), read through Zeus ([Zeus]; `tools/energy.py: GpuEnergy`) at both ends of
each window, never instantaneous power: nvidia-smi's power readings cover part of the runtime
only, "on the A100 and H100 GPUs only 25% of the runtime is sampled for power consumption"
([Yang power]). Zeus's own monitor polls power on a GPU without the counter; here such a GPU
records null figures with the reason. The figure is the GPU's alone (board power, memory
included), recorded as `gpu_mj` per window. A rented GPU's host gives no reading of the system's
input energy, and none is recorded.

**The energy check** (`python -m tools.v11_budget energy-check D --device cuda`,
`tools/v11_budget/energy_check.py`), run first, before M1: after the wait for an idle GPU (as
`measure`), 5 minutes idle, 10 minutes of load and 5 minutes idle. The load is the heat soak's
workload, run by its own code (section 26.10): M1's training step at the largest setting of the
grid that fits in memory, in its own process. Per 30-s interval it records the GPU's energy and
its thermal state at the interval's end; it writes `energy_check.json` once, and its invocation
in `command.json` (argv, code fingerprint, the wait). Its checks, this project's conventions
(owner, 2026-12-02 and 2026-12-03): the GPU's mean power under load above its idle power (the
mean of the two idle phases), and the counter against the power:

- over the load phase, from the start of the workload's child process (its start-up included,
  before the GPU is busy) to its end, the check reads the counter twice, at the phase's start and
  at its end (one window of `GpuEnergy`; `tools/energy.py: CounterCheck`), and between them polls
  `nvmlDeviceGetPowerUsage` ("power usage for this GPU in milliwatts and its associated circuitry
  (e.g. memory)") every 0.1 s only, integrates it by the trapezoid rule over the polls and records
  the ratio of the counter's difference to that integral. The span is not all under load; the ratio
  is still valid, since both sides integrate the same span, whatever the GPU did in it. A poll
  that raises ends the check: its type and message are recorded as the reason and
  `counter_consistent` is false, never judged on a partial span. `counter_consistent` holds
  when the ratio is within the accuracy NVML documents for the power reading: "On Fermi and
  Kepler GPUs the reading is accurate to within +/- 5% of current power draw. On Ampere (except
  GA100) or newer GPUs, the API returns power averaged over 1 sec interval" ([NVML API]). NVML
  states no accuracy for later architectures, so the ±5% of its only statement is the tolerance;
  a counter that is not consistent fails the check's verdict.

The check establishes that the counter and the polled power agree with each other, an internal
consistency, not that either is accurate: a rented pod has no external meter. [Energy meters]
found, on one card, "With no other reader the counter reads 1.4-3.2% above the measured DC power
between 168 and 289 W; neither instrument is calibrated". The energy figures of v1.1 are the
counter's, with this limit stated.

The check reads the counter at the two ends only because reading it often makes it lose energy on
consumer GPUs. Until 1 January 2027 it read the counter with every power poll, and every 5 ms for
the first 5 s, and it failed on an RTX 4090 (driver 595.112.13): a ratio of 0.849 in the dry run
(load 52 W) and 0.894 in the full check (332 W). Three probes on the same GPU, each a 60-s window
of a steady load of matrix products, found the cause:

| Counter read | Power polled | Counter over integrated power |
|---|---|---|
| every 0.1 s | every 0.1 s | 0.8922 |
| at the window's two ends | every 0.1 s | 0.9997 |
| at the window's two ends | every 1 s | 1.0003 |

The first ratio is the same against `nvmlDeviceGetPowerUsage`, NVML_FI_DEV_POWER_AVERAGE and
NVML_FI_DEV_POWER_INSTANT, so it is the counter that falls short, not the power. The literature
finds the same: "On the RTX 4090 the counter's increment falls below integrated NVML power by
95.4% at 0.5 ms, 75.6% at 10 ms, 13.3% at 100 ms and 1.6% at 1 s; the RTX 5060 Ti behaves alike;
the A100 agrees within about 0.2% at every interval" (the measurements of [Dauner], as [Energy
meters] reports them), and "With no other reader, the increment of the NVML energy counter and the
integral of GetPowerUsage agree within 0.1% over 60 s windows" ([Energy meters], on an RTX 5080).
The loss also reaches a process that reads the counter only at its window's ends while another
polls it ([Energy meters]), so nothing else may poll the counter during a measurement. The
energy check's own windows do read it during the load phase, twice at the end of each 30-s interval
(the end of one window and the start of the next): at the 1.6 to 3.5 J per read that [Energy
meters] measured, at most 7 J of the about 10 000 J of an interval at 332 W, under 0.1%.

The counter's update period is not measured: finding it takes the fast polls that make the counter
lose energy. [Energy meters] reports that "The counter updates every 100.0 ms", and the check
before this change measured 0.098 s on the RTX 4090; every energy figure of v1.1 covers a window of
at least 30 s, of which 0.1 s is under 0.4%.

Zeus reaches the GPU through its daemon when ZEUSD_SOCK_PATH or ZEUSD_HOST_PORT is set ("Tries
`ZEUSD_SOCK_PATH` (UDS) first, then `ZEUSD_HOST_PORT` (TCP)", `zeus/utils/zeusd.py`, Zeus
0.17.0); the energy check refuses to start when either is set, so that the counter is always read
in this process through NVML. Item 23 stays fixed in part until the check has passed on the
platform the timings are made on. A phase with any interval whose
energy was not read has no mean power, and the first check then fails: incomplete energy data
stops the check and is never averaged over, since a mean over the intervals that happened to be
read covers another span than the phase (owner, 2027-01-01; until 31 December 2026 unread
intervals were left out of the mean). The record's `verdict` is "failed" when either check failed; the
command prints it and then exits 4, its record kept, so that a failed check never reads as a
complete run (`tools/v11_budget/__main__.py`; exit 0 when the verdict is "passed"). `--dry-run`
runs 30 s per phase into a scratch directory and is refused under `results/`.

### 26.12 v1.1 on an NVIDIA GPU (CUDA)

Stage 1 measured this Mac's GPU at about 1.0 to 1.4 TFLOP/s in strict float32 (M1's records of
3 December 2026). v1.1's training at the size of item 2 is planned on rented NVIDIA GeForce RTX
4090s (82.6 TFLOP/s float32 peak) on RunPod, after a benchmark of about 1.5 to 3 hours of a pod
(owner, 2026-12-03; docs/reproducing.md, "Running v1.1 on an NVIDIA GPU (RunPod)"), which has not
run yet; which of RunPod's clouds the training runs on is decided after it (owner, 2026-12-31). Every timing and energy measurement of v1.1 is made on that GPU model:
the Mac's Stage 1 timing records were archived out of the repository on 2026-12-03 (owner,
2026-12-03; docs/reproducing.md, "The timing units"), and only the computations M5 and M12,
which do not depend on the machine, stay in `results/v1.1-stage1/2026-11-29/`. v1.1 runs on CUDA
only (owner, 2026-12-31): its experiments and the Stage 1 tools take `--device cuda` and the CPU,
for the tests and the computations, and refuse MPS. Runs may move
between RTX 4090 hosts: the platform identity (below) is that of the GPU model, not of one
physical GPU. v1.0 stays on the CPU and
MPS (`--device cuda` is refused by its experiments), and v1.1 runs wholly on one GPU type:
"Completely reproducible results are not guaranteed across PyTorch releases, individual commits,
or different platforms" ([PyTorch reproducibility]), so no comparison mixes platforms. The
schema check refuses a Stage 1 directory whose timings come from two platforms, and M1b refuses
M1 records of two platforms.

**One place selects and configures the device** (`equipoise/runtime/device.py:
select_device`), every experiment and every Stage 1 process through it. There is no automatic
choice and no fallback: an unknown device is an error, and so is a backend that is not available.
On CUDA it applies, before any work on the device:

- deterministic algorithms, `torch.use_deterministic_algorithms(True)`: its docstring in the
  installed PyTorch 2.15 reads "When enabled, operations will use deterministic algorithms when
  available, and if only nondeterministic algorithms are available they will throw a
  :class:`RuntimeError` when called"; `warn_only` stays False, so an operation without a
  deterministic implementation stops the run, never runs silently. The same docstring lists, among
  the operations that throw on CUDA, `torch.nn.NLLLoss`, `torch.histc` and `torch.bincount` with
  weights; the cross-entropy here is computed on (N, C) logits, and the CUDA suite and the dry run
  show on the GPU whether any operation of a run throws;
- `torch.backends.cudnn.benchmark = False` ("Disabling the benchmarking feature with
  torch.backends.cudnn.benchmark = False causes cuDNN to deterministically select an algorithm,
  possibly at the cost of reduced performance") and `torch.backends.cudnn.deterministic = True`
  ([PyTorch reproducibility]);
- CUBLAS_WORKSPACE_CONFIG=:4096:8: "set a debug environment variable CUBLAS_WORKSPACE_CONFIG to
  :16:8 (may limit overall performance) or :4096:8 (will increase library footprint in GPU memory
  by approximately 24MiB)"; "Any of those settings will allow for deterministic behavior even
  with multiple concurrent streams sharing a single cuBLAS handle" ([cuBLAS reproducibility], the
  documentation of CUDA 13.2 Update 2, the toolkit of the pinned wheel; the PyTorch 2.15 notes no
  longer name the variable). PyTorch reads it once, at its first cuBLAS workspace allocation
  (`getChosenWorkspaceSize` in `aten/src/ATen/cuda/CublasHandlePool.cpp` at v2.15.0: "static
  size_t pool_size = parseChosenWorkspaceSize();"); `select_device` requires it before CUDA
  initializes, which is stricter: it sets it if it is absent and CUDA is not yet initialized, and
  another value, or CUDA initialized before it was set, is an error. The Stage 1 tools also set it
  in the environment of each measured child before Python starts;
- strict float32 (D14) through PyTorch 2.15's `fp32_precision` settings, every one "ieee":
  `torch.backends.fp32_precision`, `torch.backends.cuda.matmul.fp32_precision`,
  `torch.backends.cudnn.fp32_precision`, `torch.backends.cudnn.conv.fp32_precision` and
  `torch.backends.cudnn.rnn.fp32_precision` ("`ieee` uses FP32 for internal computation, while
  `tf32` allows TF32 for internal computation"; the cuDNN convolution and RNN settings default
  to "tf32" in the installed PyTorch 2.15). The older settings (`allow_tf32`,
  `set_float32_matmul_precision`) are never used, since "we do not support to use mix of old and
  new settings" ([PyTorch CUDA semantics]), and the settings are read back through the same
  attributes;
- TRITON_DEFAULT_FP_FUSION=1, set, required and recorded as CUBLAS_WORKSPACE_CONFIG is: Triton's
  implicit fusion of a multiply and an add into one FMA stays on, as the pinned Triton 3.9.0 has
  it by default. "Triton 3.10 will turn off implicit floating-point fusion (multiply-add to FMA) by
  default. In 3.9, fusion stays on, and Triton warns once per process when it compiles a kernel
  that does not set `enable_fp_fusion`. Set `TRITON_DEFAULT_FP_FUSION=0` to adopt the 3.10 default
  now, or `=1` to keep fusion and silence the warning" ([Triton 3.9]); unset, a numerical setting
  of a run would be unrecorded and would change with Triton's version. v1.1 compiles nothing
  itself: PyTorch 2.15 computes `aten::bmm` on CUDA with a Triton kernel of its own when it is an
  outer product, (B, M, 1) by (B, 1, N) (`torch/_native/ops/bmm_outer_product`). Such a product
  is the attention of the autoregressive model over a single position: the prefill of M6's
  one-character prompt. That kernel only multiplies, so fusion does not change its numbers;
- no environment override of these settings: `configure_cuda` refuses to run when
  TORCH_ALLOW_TF32_CUBLAS_OVERRIDE ("If set to `1`, forces TF32 enablement, overrides
  `set_float32_matmul_precision` setting") or NVIDIA_TF32_OVERRIDE ("If set to `0`, disables
  TF32 globally across all kernels, overriding all PyTorch settings"; [PyTorch CUDA semantics];
  cuBLAS: it "will override any defaults or programmatic configuration of NVIDIA libraries",
  [cuBLAS reproducibility]) or TRITON_FORCE_DISABLE_FP_FUSION (it "disables implicit fusion even
  for kernels that request it", [Triton 3.9]) is set, to any value, since either would make the recorded settings
  untrue;
- the device must be one the installed PyTorch has kernels for: `torch.cuda.get_arch_list()` is
  recorded with the architecture whose code the device runs, the highest sm_XY of its major
  revision at or below its minor ("a cubin object generated for compute capability X.y will only
  execute on devices of compute capability X.z where z≥y", CUDA C++ Programming Guide 13.2.2,
  section 6.1.2), and a device with none is refused. torch 2.15's CUDA 13.2 wheel for x86_64 is
  built for sm_75, 80, 86, 90, 100 and 120 (`PYTORCH_RELEASES_CODE_CC` in `torch/cuda/__init__.py`):
  an RTX 4090, compute capability 8.9, runs its sm_86 code (`device.kernel_architecture`).

`device_settings` reads every setting back and records it, with whether all are as configured,
the GPU's name, UUID, compute capability and number of SMs (`torch.cuda.get_device_properties`:
cuBLAS's results are bit-wise reproducible only "on GPUs with the same architecture and the same
number of SMs", [cuBLAS reproducibility]), the CUDA and cuDNN versions, the architectures of the
installed PyTorch, NVML's driver version, enforced power limit and total memory
(`equipoise/runtime/nvml.py`), the environment that bears on the run (CUDA_LAUNCH_BLOCKING,
PYTORCH_CUDA_ALLOC_CONF, PYTORCH_ALLOC_CONF, CUDA_VISIBLE_DEVICES, CUDA_DEVICE_ORDER) and
`torch.utils.deterministic.fill_uninitialized_memory`, in the `runtime` field of every v1.1 run
record and in the conditions of every Stage 1 timing. Every device's record, the CPU's too, holds
the host's CPU (`host_cpu`, owner, 2026-12-31): its model, the first "model name" of
/proc/cpuinfo, from which "The lscpu(1) command gathers its information" (proc_cpuinfo(5)), and
its number of logical CPUs (`os.cpu_count`); recorded, never compared, since on small models the
step time can depend on the CPU that launches the GPU's work. On a RunPod pod it also records
RUNPOD_POD_ID, RUNPOD_DC_ID, RUNPOD_GPU_COUNT and RUNPOD_CPU_COUNT where present (RunPod's
"Runpod-provided variables"), for the record only. The platform identity a record must share to
be reused or resumed (`platform_identity`; owner, 2026-12-03) is the torch version, the device
type, the settings and the GPU's identity (`gpu_identity`): its name, compute capability, SM
count and the CUDA and cuDNN versions torch runs. Runs may move between RTX 4090 hosts: "By
design, all cuBLAS API routines from a given toolkit version, generate the same bit-wise results
at every run when executed on GPUs with the same architecture and the same number of SMs"
(NVIDIA cuBLAS 13.2.2, section 2.1.4, "Results reproducibility", [cuBLAS reproducibility]); the
CUDA libraries come pinned inside the torch wheel (`requirements-cuda.txt`), and the RTX 4090
runs the wheel's precompiled sm_86 code, never code the driver compiles. The GPU's UUID and the
driver version are recorded in every record and never compared, so that a move to another host
shows in the records without refusing them. A null compared field (an SM count that could not
be read) never matches, not even another null. A Stage 1 invocation records the same identity
in `command.json`, read in a child process that exits before the work starts, since the SM
count and the compute capability need a CUDA context (`machine.invocation_platform`). An NVML
reading that cannot be made is null with its reason. NVML numbers
GPUs in PCI bus order and CUDA by default fastest first: with more than one GPU visible,
CUDA_DEVICE_ORDER=PCI_BUS_ID is required, so that both name the same GPU.

**Stage 1 on CUDA** (`tools/v11_budget/machine.py`). The parts that measured on macOS (the MPS
watermark ratios, macOS's free memory, the thermal pressure level, the I/O registry and
zeus-apple-silicon) were removed on 31 December 2026 (owner); v1.0's own budget tool keeps the
watermark ratios and macOS's free memory it measured with (`tools/text_budget.py`). On CUDA:

- memory: every timing (`metrics/latency.timed_calls`) and every training run first empties
  the caching allocator's unused memory (`torch.cuda.empty_cache`) and resets the peak statistics
  (`torch.cuda.reset_peak_memory_stats`); its snapshot records the peaks since that reset, the
  memory allocated to tensors (`torch.cuda.max_memory_allocated`) and the memory the caching
  allocator reserved (`torch.cuda.max_memory_reserved`), and its size is the reserved peak
  (`runtime/memory.py`), so that each timing and each run logs its own peak, not the process's;
  memory.json holds the GPU's memory by the one definition of the free memory (section 26.9),
  read without a CUDA context so that the parent leaves the GPU to its children; a directory of
  one device type is never resumed on another;
- every measured child starts through `tools/measured_child.py`, which ties it to its parent
  before the measuring module is imported: on Linux `prctl(PR_SET_PDEATHSIG, SIGKILL)`, "the
  signal that the calling process will get when its parent dies" (PR_SET_PDEATHSIG(2const)), set
  by the child itself, since `subprocess`'s `preexec_fn` "is NOT SAFE to use in the presence of
  threads" (Python 3.12, subprocess); and on every system a check that its parent is still the
  one it was started by, made first, since "If the parent thread and all ancestor subreapers have
  already terminated by the time of the PR_SET_PDEATHSIG operation, then no parent-death signal
  is sent", then every 0.5 s. Before, the check began only after the module's imports, so a
  child still importing torch from a slow volume outlived a parent ended by SIGKILL (on the pod,
  31 December 2026);
- the thermal state at the start and end of every timed setting and at the end of every heat-soak
  window: NVML's GPU temperature (`nvmlDeviceGetTemperatureV`; `nvmlDeviceGetTemperature` is
  deprecated, [NVML API]), SM clock and clocks event reasons, with `thermal_slowdown` (the
  software or hardware thermal slowdown) and `throttled` (any reason other than GpuIdle, 0x1:
  "Nothing is running on the GPU and the clocks are dropping to Idle state", [NVML API])
  (`gpu_thermal` in the conditions, in place of `thermal_pressure`); each field is read on its
  own, so that a field NVML does not support on this GPU is null with its reason and the others
  are kept; `compare-m1` shows the temperatures, a thermal slowdown marked "!";
- the wait before a timing waits for the GPU's utilization (`nvmlDeviceGetUtilizationRates`) at
  most 5%, for at most `--settle-minutes`; the compute processes on the GPU
  (`nvmlDeviceGetComputeRunningProcesses`) are read apart and recorded, never waited on: NVML
  documents nothing about PID namespaces, and in a container the list is not reliable; a failure
  of that read does not lose the utilization reading. The host's load average is recorded, not
  waited on;
- the heat soak and the per-setting steady state (section 26.10) are unchanged;
- the device is synchronized by `torch.cuda.synchronize` before every clock read;
- M1b on a pod (`project --dollars-per-hour`) prices every stage in hours and dollars, with no
  units of 7 hours, since a pod runs around the clock, and gives each family's achieved TFLOP/s.

**The CUDA suite** (pytest marker `cuda`, skipped without CUDA): the settings applied and
recorded; each timing's and each training run's own memory peak; deterministic mode raising on a nondeterministic operation; no TF32 (a float32 product
within float32 rounding of float64); the key-value cache against the uncached logits; the W1
checks with the MPS tolerance of section 27.3; the functions of the installed nvidia-ml-py that
this code calls; NVML and the energy counter read for real; one
short training run of each family repeated bitwise; and one M1 setting in its own process.

## 27. W1 of the text families (v1.1)

W1 asks whether each family is implemented faithfully to its paper and official code
([questions.md, level 2](questions.md#level-2-the-template-for-every-family)). The v1.1 checks
are in `tests/test_w1.py`, and the pytest marker `w1` selects them.

### 27.1 The autoregressive model

The reference is the Transformer++ recipe ([design.md section
2.1](design.md#21-autoregressive-transformer)). Four components are checked against values
computed by hand in scalar Python arithmetic:

- RMSNorm, x / √(mean(x²) + ε) · g, with ε = 1e-5;
- the pre-normalization order, h = x + W_o · attention(RMSNorm(x)) and then
  h + FFN(RMSNorm(h));
- SwiGLU, W_down (SiLU(W_gate n) ⊙ W_up n);
- rotary positions: each consecutive pair (x_2i, x_2i+1) is rotated by p · 10000^(−2i / d), where
  p is the position and d the head width.

Causal attention, scaled by 1 / √d, is checked with them. The block test covers RMSNorm,
pre-normalization, rotary positions, attention and SwiGLU at once. It uses a block of width 2 on
two positions.

The same components in the authors' code are in `model/ar_transformer.py` at commit 19420cb:

- `RMSNorm`, with ε = `norm_eps` = 1e-5;
- `TransformerBlock.forward`;
- `FeedForward`, computing w2(silu(w1(x)) · w3(x)), of hidden width 4D (D11);
- `precompute_freqs_cis` and `apply_rotary_emb`, which view consecutive pairs as complex numbers.

Cross-check against the authors' code, run on 28 November 2026 outside the test suite. The
authors' code is not part of this repository. The setup:

- their `Transformer`, with this project's weights copied into it;
- 2 blocks, width 128, 2 heads, 9 positions;
- float32 on the CPU.

The largest absolute differences:

| Component | Largest difference | Largest absolute value |
|---|---|---|
| Backbone output | 2.4e-6 | 4.3 |
| Rotary positions alone | 4.8e-7 | |
| RMSNorm alone | 0 | |

These differences are float32 rounding. The authors' code computes RMSNorm and rotary positions
in float32 (`x.float()`, complex64), and this project computes them in the dtype of the input.
The two agree in float32, the dtype of every training run.

### 27.2 The EBT

The v1.0 checks of [questions.md, G1](questions.md#g1-is-the-implementation-faithful-to-the-method)
are kept in their files.

The flags are checked against the configuration that a v1.1 run builds: `text8_setup.family_config`,
and through it `FamilyConfig.ebt_v1_1`, with the full protocol's fixed values. The worked example
of section 5.3 runs the thinking loop of that build (`built.loop`). Every flag of
both tables of section 22.1 is either checked or listed with the reason it is not. A test fails
if a flag is added to or removed from the tables without the same change in the test.

19 flags are checked. The checks look at values and at behaviour:

- `truncate_mcmc`: a three-step training call keeps one second-order graph, on the last step;
- `no_mcmc_detach`: the last candidate depends on the output of the first step;
- `randomize_mcmc_num_steps_min` and `randomize_mcmc_num_steps`: k is drawn from {2, 3, 4};
- `mcmc_replay_buffer`: 192 rows for 64 fresh rows, fraction 0.5;
- `norm_pred`: a learnable RMSNorm over the vocabulary with ε left to PyTorch, applied by
  `after_step`;
- `scale_alpha_with_energy`: α · exp(E / 9);
- `langevin_dynamics_noise`: σ = 3 in training and none in the evaluated inference;
- `randomize_mcmc_step_size_scale`: r = 2, with α / 2, 1.25 α and 2α at the draws 0, 0.5 and 1,
  as the authors' low + u · (high − low) (`model/nlp/ebt.py`, lines 82 to 84);
- `mcmc_step_size_learnable`: α fixed;
- `mcmc_num_steps` and `ebt_type`: one learned step-index embedding;
- `normalize_initial_condition`: the softmax;
- `denoising_initial_condition`: N(0, 1) logits;
- `mcmc_step_size`: α from the tuned trial;
- `context_length`: 256;
- `weight_decay` and `gradient_clip_val`: 0.01 and 1.0;
- `set_matmul_precision`: no file under `src/` lowers the float32 matrix-product precision: every
  `fp32_precision` it sets is "ieee" (the only ones are in `runtime/device.py: configure_cuda`,
  on CUDA; section 26.12), and none calls `set_float32_matmul_precision` or sets `allow_tf32`,
  the older settings PyTorch 2.15 does not support mixing with the new ([PyTorch CUDA
  semantics]).

18 flags are not checked, for these reasons:

- the learning rate, the warm-up and the step count wait on items 5 and 7;
- `max_scheduling_steps` and `min_lr_scale` set the cosine decay, which v1.1 replaces with the
  linear warm-up and the 1-sqrt cool-down of section 23.2, checked by
  `tests/test_engine.py: test_warm_up_in_steps_then_constant_and_the_rates_follow_the_position`
  and `test_the_1_sqrt_cool_down_at_hand_points_in_flops`;
- the batch waits on item 6;
- the tokenizer and data flags are replaced by the characters of text8;
- four flags are logging only.

The worked example of one thinking step is section 5.3.

### 27.3 W1 on this hardware

Item 20 of the v1.1 list (design.md section 4.9; owner, 28 November 2026, revised 1 January 2027).
Every W1 check runs on the CPU and on CUDA, where v1.1 runs. It also runs on MPS where it executes
code that v1.0 runs on MPS: RMSNorm, the rotary positions, the block, the worked example of
section 5.3, and the seven S2 flag checks that run the model's or the loop's code on the device
(v1.0's `text_lm` trains the S2 EBT, built by the same adapter, on MPS). The flag checks that only
read configuration values have no MPS variant. The tolerances:

| Run | Dtype | rtol | atol | Worked example of section 5.3 |
|---|---|---|---|---|
| CPU | float64 | 1e-13 | 1e-15 (float64 rounding only) | the loop and the scalar computation must print exactly the digits of the table |
| MPS | float32 | 1e-5 | 1e-6 | the loop must agree with the table within a relative tolerance of 1e-5 |
| CUDA | float32 (no TF32; section 26.12) | 1e-5 | 1e-6 | as on MPS |

The MPS tolerance of the worked example covers two errors:

- the table's own rounding to 6 significant digits, at most 5e-6 relative;
- float32 rounding, including the cancellation in the third component of s.

The MPS variants also carry the marker `mps`, and the CUDA variants the marker `cuda`. `pytest
-m "w1 and not mps and not cuda"` therefore runs the CPU checks, `pytest -m "w1 and mps"` the MPS
checks and `pytest -m "w1 and cuda"` the CUDA checks. Their times are in
[reproducing.md, Tests](reproducing.md#tests).
