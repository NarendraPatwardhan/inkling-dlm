# Inkling DLM, round 2: what the step-25,000 model is, what is wrong with it, and how to continue fine-tuning it

**Audience:** AI research scientist  
**Date:** 2026-12-07 (Europe/Rome, UTC+1)  
**Scope:**
- *Object of study:* the frozen-tower block-diffusion adaptation of Inkling 2 Mini in `/workspace/inkling-dlm`, checkpoint `outputs/ckpts/step-25000/state.pt` (W&B runs `gz95rmve` for training and `dw912drr` for sanity).
- *Question:* which auxiliary losses, masking changes and architecture additions should the next fine-tune from this checkpoint use, so that the model is good in every block and keeps its parent's quality?
- *Evidence admitted:* the repo code; the checkpoint tensors; W&B history, logs and tables; papers opened this pass or in earlier passes (PDFs on disk); the LAD training data. GPU experiments are **not** admitted, because this pass had no GPU.
- *Excluded:* new training, new evals, RL post-training, and serving/runtime work (the 512 MB cap applies to agent-os/WASM only, not to this training).
- *Deliverable:* a conversion account with exact parameter counts, a behavioural audit, a survey of auxiliary losses organised by failure mode, a verdict on zero-init dense residuals, and a run plan.

**Labels used throughout.** **[repo]** means the code or checkpoint does this; **[W&B]** means a logged number; **[paper]** means a cited paper reports it; **[infer]** means this document derives it and it has not been measured. No GPU number in this document is new: every measured number was read from an artifact listed in Sources.

## Abstract

The step-25,000 model is a good diffusion base.
- Held-out masked-token CE fell from 11.43 (the parent, run as a denoiser) to 1.441, and top-1 rose from 0.068 to 0.676 [W&B].
- Its few-step samples parse 6/8 at 32 NFE and 4/8 at 16 NFE [W&B].

It is **not** yet a faithful diffusion version of its parent, and the main reason is the training target, not missing capacity:
- **The data replaced the parent's style.** Every one of the 8 logged samples opens with LAD's answer template, and answers stop at the closing code fence. In the training data, 18.9% of all rows and 99.5% of code-fenced rows open with that template [repo + data].
- **The adapter is not capacity-bound.** The learned LoRA updates have stable rank ≈1.4 and 90% of their energy in 2–12 directions, with a dominant input direction that reads the `MASK` embedding [repo, measured from the checkpoint].
- **The objective has a variance bug.** The 1/t weight combined with the "at least one masked slot" rule puts about 10% of the expected loss weight on the 3% of blocks with t < 1/32, with per-block weights up to 31× [infer from `data.py` and `loss.py`]. Logged loss spikes run up to 5.2× the EMA [W&B].
- **Later blocks are barely trained.** Only 10.1% of training blocks have block index ≥4 (answer tokens past 128), and 0.4% have index ≥6 [repo + data].

The recommended continuation (revised after the 2026-12-07 code & plan review; see §6.9 for full reasoning):
1. **Front-load a cheap diagnostic session (~5–6 CU):** run the lite baseline (V1 per-block CE, V2 frontier KL, V3 right-context gain), a **batched parent-generation throughput pilot**, and a **sampler confidence-threshold sweep** on `step-25000` *before* spending CU on unbatched V4 references or LAD-only pilots.
2. **Promote parent-regenerated data (A3, SeqKD/SDFT) to the top of the decision tree** (50% parent + 50% LAD, `maxlen` 512) if the batched pilot shows 50k rows cost $\le 40$ CU. A3 fixes both P1 (style/length) and P7 (blocks $\ge 4$, contexts $> 256$) unbiasedly; frontier KD on LAD data alone cannot.
3. Take the parent's next-token distribution from the frozen tower as an **exact** distillation target on answer-region "frontier" slots (A1, proved in §3; pad slots excluded because the tower stops at `p + a`), with stabilized weighting so it neither dominates nor fights B1.
4. Replace the $1/t$ + forced-slot weighting with **B1** (clipped $t \in [0.05, 1]$, drop empty blocks rather than resampling, global per-token normalisation across micro-batches, and $w = 1$ on non-iid masks), paired with position-dependent and semi-AR masking (D1).
5. Test **sampler-side dynamic confidence-thresholded committing / remasking** (0 training CU) for P2 before moving to Stage 2 certainty forcing (C1).

Zero-init residual paths are the right way to add parameters without moving the starting point. But a depth-wise "DenseNet" residual does not add the sequence-axis (bidirectional) mixing the user wants, and the parent already has learned depth-wise dense residuals. They are an ablation, not the next run.

---

## 0. The problem in one paragraph

The user's goal is "a model that performs well across blocks and keeps the quality of its parent". In distribution terms, the denoiser p_θ(x_i | visible canvas, prefix) should equal the conditional that the *parent's* sequence distribution p_AR implies, for every block index b, every masking state, and every number of function evaluations (NFE) per block. The last run optimised a different target, the conditional implied by the *LAD dataset*, weighted towards early blocks and towards small t. The rest of this document makes that precise and fixes it.

---

## 1. How the parent was converted into a diffusion model (from the code)

### 1.1 One set of weights, two roles

Per update [repo `train.py`, `tower.py`, `patches.py`, `data.py`]:

```mermaid
flowchart LR
  P["prompt + answer (clean, ≤256 tok)"] -->|"LoRA OFF, causal"| T["Tower = parent<br/>writes per-visit K,V and conv seeds<br/>(48 visits: 24 layers, 6–17 looped 3×)"]
  T -->|read-only PrefixView| C
  A["anchor x_n + 32 slots<br/>(masked with token 147742)"] -->|"LoRA ON, canvas mask"| C["Denoiser = parent + LoRA(q,v) + proj_fwd"]
  C -->|"slot j predicts x_(n+j+1)"| L["masked CE × 1/t<br/>0.9·answer + 0.1·pad"]
```

- **Tower.** This is the parent with adapters disabled (`peft_model.disable_adapter()`). It runs causally over the clean prompt and answer, and records keys/values at every visit of the 48-visit looped stack, plus the short-convolution seeds. Because LoRA is off, the tower *is* the parent: it never drifts, and the prefix representation that later blocks read is exactly what the parent would compute [repo].
- **Denoiser ("canvas").** These are the same weights with LoRA on, run over 33 slots: the anchor (the last committed token, at position n) followed by the 32 block slots at positions n+1…n+32. Masked slots hold token id 147742, which is an ordinary vocabulary token ("MASK"), not a new embedding [repo `constants.py`].
- **Token shift.** The output at canvas index j predicts the token at position n+j+1. This keeps the parent's next-token head semantics (as in DiffuLLaMA, Dream and Fast-dLLM v2) [repo; prior doc].

### 1.2 The attention mask

For canvas query q at position n+q, key k:
- **Tower keys** at positions ≤ n are visible. They are subject to the 1024-token sliding window (all of our 256-token data falls inside it).
- **Canvas keys** are visible bidirectionally *within the canvas*, except the anchor's own canvas key, which is hidden because the tower already holds it.

There is **no right context beyond the current block**, so generation is semi-autoregressive with S = 32. With a *causal* canvas mask and LoRA off, the canvas reproduces the parent's logits exactly (gate G-exact) [repo `sanity.py`, prior doc]. The four short causal convolutions per layer (kernel 4) are seeded from the tower and stay causal inside the canvas. Convolution is therefore a *left-only* sequence mixer even in the denoiser, and all right-to-left information flows through attention.

### 1.3 Positions and the forward-distance bias

The parent has no RoPE. It uses a learned relative bias `proj` (16 heads × 1024 distances per layer) that is defined only for backward distances.

A bidirectional canvas needs forward distances, so `patches.py` adds **`proj_fwd`**:
- a second bank of the same shape (24 × 16 × 1024);
- FP32, initialised as a mirror copy of `proj`;
- trained at its own learning rate `lr_fwd = 1e-4`, ten times the LoRA rate;
- used only on 4-D (canvas) distance calls, so the tower is untouched [repo].

The trained bank has per-layer Frobenius norms of 27–47 [repo `lora_spectrum.txt`].

### 1.4 LoRA

- **Targets:** regex `.*\.self_attn\.(q_proj|v_proj)\.linear`, giving q and v projections in all 24 layers.
- **Size:** r = α = 1024, so the scale α/r = 1. Dropout 0. PEFT default initialisation, with B = 0, so the run started exactly at the parent.
- **Optimiser:** lr 1e-5, weight decay 0.01, warmup 100, cosine to 0, gradient clip 0.5, AdamW [repo `configs/a100.yaml`].
- **Loop sharing:** layers 6–17 are visited three times and share one adapter, so each token passes through 48 adapter applications per forward [repo `model.py`; prior doc].

### 1.5 The objective

For each 32-slot block of an example [repo `data.py` L204–207, `loss.py`]:

$$
t\sim\mathcal U[10^{-3},1],\qquad m_i\overset{iid}{\sim}\mathrm{Bernoulli}(t),\qquad \text{if } \textstyle\sum_i m_i=0:\ m_{u}\leftarrow 1,\ u\sim\mathcal U\{0..31\}.
$$

The block loss is

$$
\ell_{\text{blk}} = 0.9\,\frac{1}{n_{\text{ans}}}\sum_{i\in\text{ans}} \frac{m_i\,\mathrm{CE}_i}{t} \;+\; 0.1\,\frac{1}{n_{\text{pad}}}\sum_{i\in\text{pad}} \frac{m_i\,\mathrm{CE}_i}{t},
$$

and the update loss is the mean over blocks.

- **Pad region.** The "pad" region holds the EOS (200006) slots that fill the final block of an answer that ended. The answer ends with `<|end_message|>` (200010) and then EOS.
- **Truncated rows.** Rows truncated at 256 tokens (5.26%) contribute only full blocks [W&B, repo].
- **No time input.** The network gets no t or mask-ratio input. This is defensible for absorbing diffusion, because the optimal denoiser's conditional is time-independent (RADD: "a dedicated diffusion model without time-condition that characterizes the time-independent conditional probabilities") [paper RADD].

Without the forced slot, the bracketed sum is the standard MDLM/MD4 ELBO integrand. §2.3 shows that the forced slot is not harmless.

### 1.6 The sampler

Generation is block-wise. Each block gets K forward passes (32 or 16) and commits a fixed `k = per_step(block, K)` most confident masked slots each step regardless of confidence. Despite the module docstring ("low-confidence remasking"), there is no remasking and no confidence threshold. EOS and end-of-message are only allowed at the leftmost masked slot. A finished block is committed to the tower with adapters off [repo `sampler.py` L38–58].

### 1.7 Exact size of what was added

The counts come from the checkpoint's tensor shapes and from a meta-device instantiation of the parent's config at revision `b85c3cfa…` [repo `param_count.txt`].

| Group | Shape per layer | Count | Share |
|---|---|---:|---:|
| LoRA q: A | 1024×2304 | 56,623,104 | |
| LoRA q: B | 3072×1024 | 75,497,472 | |
| LoRA v: A | 1024×2304 | 56,623,104 | |
| LoRA v: B | 1024×1024 | 25,165,824 | |
| **LoRA total** | | **213,909,504** | |
| `proj_fwd` | 16×1024 | **393,216** | |
| **All trainable (120 FP32 tensors)** | | **214,302,720** | |
| Parent text model, all weights | | 26,068,156,416 | added = **0.822%** |
| Parent non-expert weights | | 1,606,975,488 | added = **13.3%** |
| Parent active per token (non-expert + 8/128 of experts, my count) | | 3,135,799,296 | added = **6.83%** |
| Base q+v weights being adapted | | 226,492,416 | LoRA = **94.4%** of them |

Notes on the table:
- The parent split: experts 24,461,180,928; embedding 463,161,600; LM head 460,933,632; attention 646,677,504; other 36,202,752.
- My active-per-token count (3.14B) does not reproduce the model card's 3.4B. The difference is not resolved here.

Per layer, the q adapter has 5,505,024 parameters against a 7,077,888-parameter q matrix (78%). The v adapter has 3,407,872 parameters against a 2,359,296-parameter v matrix (144%). With r = 1024 equal to v's output width, **the v adapter can represent any full-rank update; it is not low-rank at all.** Counting loop reuse (48 applications), the adapter acts like 427.8M parameters per token of compute.

On disk, `state.pt` is 2.57 GB, because it stores the FP32 trainables plus the two Adam moments (214.3M × 4 B × 3).

### 1.8 What the adapter actually learned

These measurements were taken on the checkpoint, in FP32, on CPU [repo `lora_spectrum.txt`, `mask_dir.txt`].

| | q (24 layers) | v (24 layers) |
|---|---|---|
| stable rank ‖ΔW‖²_F / ‖ΔW‖²₂, median | 1.39 | 1.45 |
| directions for 90% of energy, median (range 2–12) | 4 | 5 |
| directions for 99% of energy, median (max 255) | 65.5 | 67.5 |
| ‖ΔW‖_F range | 2.8–5.5 | 1.9–3.9 |

At layer 0, with input attn_norm(embed_norm(e)):

| | ‖ΔW x‖/‖x‖ for `MASK` | median over random tokens | \|cos(top right singular vector, `MASK`)\| | random median |
|---|---:|---:|---:|---:|
| v | 1.796 | 0.063 (≈28× smaller) | 0.733 | 0.019 |
| q | 2.169 | 0.268 (≈8× smaller) | 0.555 | 0.055 |

**Reading [infer].** The update is dominated by a near-rank-1 component whose input direction is the `MASK` embedding: the adapter's main job at layer 0 is "this slot is masked; route it differently". Rank-1024 capacity is far from binding, so more LoRA rank is not the lever. This matches "LoRA Learns Less and Forgets Less" [paper], which reports that full fine-tuning finds perturbations of rank 10–100× typical LoRA ranks. Our adapter found a perturbation of far *lower* rank than it was allowed. Only layer 0 was probed for the `MASK` direction. The spectra cover all layers.

---
## 2. Behavioural audit from the existing artifacts (no GPU)

### 2.1 The training and eval curves

Held-out canvas CE (no 1/t weighting) on the fixed t grid. These are the in-training evals [W&B `gz95rmve` history and `output.log`]:

| update | CE | top-1 | t=0.1 | 0.3 | 0.5 | 0.7 | 0.9 | LR at that update |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11.433 | 0.068 | 4.31 | 7.50 | 10.16 | 12.26 | 13.55 | 0 |
| 1,000 | 2.006 | 0.563 | 0.325 | 0.639 | 1.185 | 1.913 | 3.161 | ≈1e-5 |
| 5,000 | 1.648 | 0.634 | 0.249 | 0.410 | 0.877 | 1.474 | 2.766 | |
| 10,000 | 1.521 | 0.660 | 0.215 | 0.349 | 0.794 | 1.338 | 2.590 | 6.6e-6 |
| 15,000 | 1.476 | 0.672 | 0.215 | 0.338 | 0.756 | 1.263 | 2.548 | 3.5e-6 |
| 20,000 | 1.445 | 0.677 | 0.207 | 0.327 | 0.726 | 1.248 | 2.496 | 9.6e-7 |
| 22,000–25,000 (t columns at 25,000) | 1.443 → 1.440 → 1.436 → 1.441 | 0.674–0.678 | 0.202 | 0.329 | 0.728 | 1.243 | 2.487 | → 0 |

The independent sanity pass (`dw912drr`, 8 held-out groups) agrees. Parent-as-denoiser against trained:

| t | parent | trained |
|---|---:|---:|
| 0.1 | 4.42 | 0.208 |
| 0.3 | 7.72 | 0.388 |
| 0.5 | 10.22 | 0.741 |
| 0.7 | 12.18 | 1.281 |
| 0.9 | 13.59 | 2.480 |
| overall | 11.45 | 1.456 |

**Problem P4: is the plateau the learning rate or the model? (confidence: medium)**

Gains per 5k updates shrink from −0.358 to −0.127, −0.045, −0.030 and −0.004. The eval flattens from about 17k updates, which is where the cosine LR falls below about 2e-6. A geometric slowdown and a decayed LR predict the same curve, so the artifacts cannot separate them.

Two more facts matter here:
- The gradient norm was above the 0.5 clip on **99.996%** of updates (median 2.39; 3.3 early, 2.26 late) [W&B]. Training therefore ran as *normalised* gradient descent throughout.
- AdamW is nearly scale-invariant, so clipping mostly changes the ratio between the first and second moments. It is not the cause of the plateau, but it means "lr" is the only step-size knob.

**GPU test:** resume with a fresh warmup to 1e-5 under the *unchanged* loss for 1,000 updates (the control arm in §6.5). If held-out CE drops below about 1.43 quickly, the plateau was LR-limited.

**Training loss.** Window means are 2.48 (0–500), 1.34 (1k), 1.10 (5k), 1.03 (10k), 0.97 (14k), 0.95 (20k) and 0.98 (24k). Late per-update loss is noisy: standard deviation 0.33, with p10/median/p90 of 0.58/0.94/1.36 [W&B]. The answer-region loss sits at about 1.05–1.14 and the pad-region loss at about 0.04 late on.

**Throughput.** Per update: median 2.89 s, mean 3.34 s; 23.2 h total; blocks per update median 34, mean 42.1; peak memory 31.7 GB. The run cost **215.7 CU** for 25k updates [W&B, `extra.cu_spent` = 215.66]. The resumed segment's log also shows `causal_conv1d_fn` "falling back to its reference PyTorch implementation … much slower" [W&B `output.log`]. Installing `causal_conv1d` is a free speed-up of unmeasured size.

### 2.2 Loss and gradient spikes

After the resume at update 21,500, the log holds 232 `loss_spike` warnings (loss > 1.5× EMA) in 3,500 updates, about one every 15 updates. Their mean loss/EMA ratio is 1.75 and the maximum is 5.19. There are also 15 `grad_spike` warnings (gradient norm > 10× median, up to 55) [W&B `output.log`]. The pre-resume segment logged 1,255 loss spikes and 107 grad spikes before its counters were lost (§2.7).

One spike had loss 0.195 with a gradient of 31, which shows that the gradient can blow up even when the loss is small.

### 2.3 Problem P6: the 1/t weight plus the forced masked slot are a biased, heavy-tailed estimator (confidence: high for the bias, which is arithmetic; medium that it causes the spikes)

From `data.py` L204–207, t ~ U[1e-3, 1] and m_i ~ Bernoulli(t) iid over 32 slots. If no slot is masked, one slot is forced. The answer term of the block loss is (1/n_ans) Σ m_i CE_i / t.

- **The standard estimator is unbiased.** Without forcing, E[Σ m_i CE_i / t | t] = Σ_i CE_i(t), the MDLM integrand.
- **Forcing breaks this.** With probability (1−t)^32 the forced estimator becomes CE_u / t instead of 0. When t ≪ 1/32 that probability is close to 1, so the block contributes ≈ CE_u/(32 t)×32/n_ans. For a full block that is **CE_u/(32 t)**, against an unbiased contribution of ≈ CE(t).
- **The excess weight is large.** At t = 1e-3 the excess is 31×. Integrating over the uniform prior on t, the blocks with t < 1/32 are 3.0% of blocks but carry about **10%** of the total expected loss weight, since ∫₀.₀₀₁^{1/32} dt/(32t) = (1/32)·ln 31.25 ≈ 0.108, against ≈ 0.969 for the rest.
- **Those blocks teach almost nothing.** Each is a "one masked token among 31 clean ones" problem (CE ≈ 0.2), so they contribute little learning signal and much variance.
- **The last block adds more skew.** Region normalisation (÷n_ans) means an answer token in a final block with, say, 2 answer slots weighs 16× a token in a full block. Final, EOS-padded blocks are 36.0% of all blocks [repo `block_coverage.txt`]. The tokens at the end of answers (closing fences, `<|end_message|>`) are therefore up-weighted [infer].

**Fix.**
- Clip t to [t_min, 1] with t_min ≈ 0.05–0.1. BD3-LM shows clipped schedules cut gradient variance: at L′=16, U[0.3, 0.8] gives Var 3.58 against 7.62 for the linear schedule, with perplexity 31.12 against 31.72 [paper].
- Do not force a slot. Drop empty blocks and keep the ELBO normaliser.
- Optionally drop 1/t, as TwoTower does for stability [paper].
- Normalise answer terms per *token* across the batch rather than per block.

**GPU test:** none needed for the bias. To confirm that it causes the spikes, log min-t per update and correlate it with the spike flags.

### 2.4 Problem P1: style and length collapse onto the LAD template (confidence: high)

**Samples.** The sanity run logged 8 code prompts at 32 and 16 NFE, plus the parent's AR answers [W&B `dw912drr` `sanity/samples`].
- All 8 DLM answers begin with "Here is the code to solve this problem:", except 2 that begin "Here is the code for the Stack class:".
- They are code-only and stop right after the closing fence.
- The parent's AR answers explain, give examples, and run to the 256-token cap.

**Training data.** Measured on the 399,998-row LAD selection [repo `lad_style.txt`]:
- 18.9% of rows begin "Here is the code to solve this problem: ".
- 19.0% contain a ```python fence. Of those, **99.46%** begin with that phrase and **99.66%** end immediately after the closing fence.
- Other frequent openings are "Yes." (5,264), "I'm sorry, but I can't assist with that." (3,831) and "No." (3,445).
- The median answer is 55 tokens (p90 159); the median prompt is 65 tokens (p90 115) [repo `block_coverage.txt`].

**Reading.** The model learned the conditional distribution of LAD answers, which is what the objective asked for. It did not learn the parent's. Nothing in the loss refers to the parent's distribution, and the only parent-preserving forces are that LoRA starts at zero and the frozen tower.

This is the single biggest gap between the current model and "keeps the quality of its parent", and it is a **target** problem, not a diffusion problem. The early stop after the code fence is the same phenomenon. It is **not** evidence of EOS overflow (Rainbow Padding's failure mode), because the data ends there 99.66% of the time.

**GPU test:** sample about 100 held-out prompts from several domains and measure template rate, length against the parent, and parent-NLL of the DLM's output.

### 2.5 Problem P2: few-step factorisation errors (confidence: high that they exist; low on rates, since n=8)

The 16-NFE samples (2 tokens committed per step on average) contain adjacent **duplications** (`s[::::-1]`, `def def pop`, `push((self`, `from from`, `empty empty`, a doubled code fence) and **deletions** (`i = ` with no value, `if n 0:`, `.lower s`) [W&B samples].

The 32-NFE samples have one indentation error (`       def pop`) and one semantic error (`isinstance(xs) == list)`).

Parse rates are 6/8 at NFE 32 (Wilson 95% CI 0.41–0.93) and 4/8 at NFE 16 (CI 0.22–0.78). The AR baseline parses 8/8. With n=8 these intervals overlap; only the *kind* of error is solid evidence.

The duplication/deletion pattern is the textbook product-of-marginals failure. Two adjacent slots are committed in the same step from their marginals, and each marginal puts mass on the same token or on the token's absence. T3D calls this the factorisation error and targets it directly [paper].

### 2.6 Problem P3: the copy test does not measure right-context use (confidence: high; this corrects an earlier claim)

`sanity.py`'s copy test masks **only** slot a (the "clue" condition) or slots a and c (the "no clue" condition) of 32. Every other slot, on **both** sides, stays clean. Trained scores are 0.965 with clue and 0.95 without; the parent scores 0.605 and 0.545 [W&B].

A 1.5-point clue gap only says that a *specific* copied token adds little information *once 30 neighbours are visible*. It says nothing about how much the model relies on the right-hand side.

The earlier statement in chat that the model "barely uses context on both sides" was an over-reading of this test and is withdrawn here.

**Right-context use is currently unknown.**

**GPU test** (replace the copy test). For each masked slot i, compute CE under two canvases that differ only in whether slots > i are clean or masked, with the left side held fixed. The difference is the information gain from right context. Report it by block and by t.

### 2.7 Problem P7: coverage across blocks and beyond 256 tokens (confidence: high for coverage; unknown for quality)

Training-block counts by block index [repo `block_coverage.txt`; the total 1,052,252 matches W&B `data/blocks`]:

| block index b | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| blocks | 399,998 | 239,596 | 183,177 | 123,184 | 72,741 | 29,292 | 4,261 | 3 |

- 39.2% of blocks have b ≥ 2, **10.1%** have b ≥ 4, and **0.41%** have b ≥ 6.
- Pad slots are 19.6% of all slots.
- Tower positions beyond 256 were never seen in training.
- The held-out eval is not broken down by block, so **per-block quality is unmeasured**.

"Good across blocks" is therefore untested exactly where the training data is thin: answer tokens beyond about 128, and any prompt longer than LAD's 256-token cap.

The prior design doc already warns never to sample with a block larger than 32 [prior doc].

### 2.8 Problem P8: bookkeeping (confidence: high)

- **The Watch state was not checkpointed** (implemented 2026-12-07: `extra["watch"]`; the text below describes the states written before that change, `step-25000` and the since-deleted `step-21500`; `step-21500` was deleted on 2026-12-07 at the owner's request, so `step-25000` is the sole remaining snapshot, protected locally against deletion) [repo `train.py`, `checkpoint.py`]. Only `loss_ref`, `cu_spent` and `wandb_id` go into `extra`. The loss EMA, best-EMA, divergence counter, warning counters, the gradient-norm median window and the slow-update baseline all reset on resume. This was confirmed in the log: warning counts restart after the resume at 21,500 (232 against 1,255 before). After a resume, the divergence guard compares against a fresh EMA and fresh best, so it can neither see slow drift across a resume nor fire within its first 50 updates.
- **The sanity run crashed** (`dw912drr`, state "crashed", runtime 1,835 s) after logging its tables [W&B].
- The default sanity includes a LoopCD sweep that dominates its runtime [repo `sanity.py`].

### 2.9 Summary of problems

| # | Problem | Evidence | Confidence | Needs GPU to settle |
|---|---|---|---|---|
| P1 | Style and length collapse to LAD; parent behaviour not kept | 8/8 samples; 99.46%/99.66% template statistics in the data | high | template rate and parent-NLL on ≥100 multi-domain prompts |
| P2 | Factorisation errors at NFE 16 (duplications, deletions) | samples | high (type); low (rate) | NFE sweep {32,16,8} with parse rate and duplication rate |
| P3 | Right-context use unknown; the copy test is uninformative | test design | high | right-context ablation (§2.6) |
| P4 | Plateau possibly LR-limited | eval vs LR timing; 99.996% clipped | medium | 1k-update control arm |
| P5 | Adapter is low-rank and `MASK`-dominated, not capacity-bound | spectra; layer-0 probe | high (layer 0) / medium (other layers) | probe all layers (CPU-feasible) |
| P6 | Biased, heavy-tailed weighting at small t; final-block over-weighting | code + arithmetic; 232 spikes per 3.5k updates | high (bias), medium (cause of spikes) | log min-t against spikes |
| P7 | Later blocks barely trained (b ≥ 4: 10.1%); nothing beyond 256 | data counts | high (coverage) | per-block CE; OOD prompts over 256 tokens |
| P8 | Watch state lost on resume; sanity crash | code + log | high | none |

---

## 3. Theory: what the parent's quality means for a block denoiser, and when the parent is an exact teacher

### 3.1 Target

Let the parent define a sequence distribution p_AR(x) = Π_k p_AR(x_k | x_<k). For a block starting after position n, a canvas state is described by a visible set V ⊆ {0..31} (clean slots) and its complement M (masked).

The Bayes-optimal denoiser under the parent's distribution at a masked slot i ∈ M is the conditional marginal

$$
p^\star_i(\cdot \mid x_{\le n}, x_V) \;=\; \sum_{x_{M\setminus i}} p_{AR}(x_i, x_{M\setminus i}\mid x_{\le n}, x_V).
$$

"Keeps the parent's quality" means p_θ ≈ p⋆ for **all** V, not only those that appear in LAD. Training on LAD with masked CE estimates the LAD analogue of p⋆, with the LAD data distribution in place of p_AR. That is P1.

### 3.2 Proposition (frontier exactness)

If V = {0, …, i−1} (every slot left of i is clean) and M = {i, …, 31} (every slot from i rightward is masked), then

$$
p^\star_i(\cdot \mid x_{\le n}, x_{<i}) = p_{AR}(x_{n+1+i}\mid x_{\le n+i}),
$$

which is exactly the parent's next-token distribution at position n+i.

*Proof.* Summing out the masked suffix x_{M∖i} of a joint that factorises left to right gives Σ_{x_{>i}} p_AR(x_i | x_{<i}) Π_{k>i} p_AR(x_k | x_{<k}) = p_AR(x_i | x_{<i}), because each later conditional sums to one. ∎

The tower already computes this distribution. It runs the parent, with adapters off, over the clean example, and its hidden state at position n+i passed through `lm_head` and the softcap is p_AR(· | x_{≤n+i}). `tower_fill` currently discards the final hidden states [repo `tower.py` L26–37]. Keeping them, and the top-k teacher logits for the answer positions, costs one `lm_head` matmul per answer token under `no_grad`.

**Corollaries.**
1. Slot 0 of a fully masked block (t = 1) is a frontier slot. Distillation there directly sets the *opening* of every block, which is where the LAD template is chosen (P1).
2. The sampler's own regime is close to frontier canvases. With EOS restricted to the leftmost masked slot and low-confidence commits that drift left to right, many decoding states look like "clean prefix, masked suffix".
3. **For any other V the causal teacher is biased.** If some j > i is visible, p⋆ conditions on x_j and the teacher ignores it. If some j < i is masked, the teacher conditions on the true x_j, which the student cannot see, so the teacher is a privileged, over-sharp target. Applying the causal-prefix KL on iid-masked canvases, as OPDLM's Eq. 6 does [paper], therefore pushes the student towards *ignoring visible right context*.
4. **Prefix contamination on LAD (why A1 alone cannot fix P1).** Proposition 3.2 is exact *given the prefix* $(x_{\le n}, x_{<i})$. On LAD data, every prefix beyond `(block 0, slot 0)` already contains LAD's template and terse code-only style, so $p_{\text{AR}}(\cdot \mid x_{\le n+i})$ mostly continues in LAD's style. The *only* slot with an uncontaminated prompt-only prefix is `(block 0, slot 0)` on a fully masked canvas — which under 25% semi-AR ($i \sim \mathcal U\{0..31\}$) and 40% iid ($t^{32}$) occurs on only ~1–2% of block-0 canvases, while B1 actively trains LAD's one-hot boilerplate on the other ~98%. A1 is therefore strongest when paired with parent-generated data (A3), where prefixes are on-distribution for the parent; if staying on LAD, block 0 should explicitly over-sample fully-masked ($i = 0$) canvases.
5. **Pad-slot boundary [repo `data.py` L187–195].** `tower_fill` runs on `ids = p + a`, which stops at `[END_MSG_ID, EOS_ID]`. Trailing EOS pad slots in the final block (`region == 1`, 36% of blocks) sit at `PAD_ID` with `attn == 0` and have **no tower hidden state**. A1 and A2 must exclude `region == 1` slots.

CrossDLM's critique of causal-prefix supervision is this bias. Its fix estimates the conditional marginal with an embedding-gradient linearisation and importance sampling (K = 4), at 4.1% training overhead (87.15 h against 90.73 h), beating OPDLM on all 12 benchmarks at 4B (e.g. GSM8K 85.8 → 92.5) [paper]. It requires an input-gradient backward through the teacher.

### 3.3 Error decomposition used to organise the survey

The decoding error of a block denoiser splits into five sources:

- **(E1) Target mismatch.** Data ≠ parent. This is P1.
- **(E2) Marginal estimation error.** p_θ ≠ p⋆ on the training state distribution; this is what held-out CE measures. This is P4 and P6.
- **(E3) Factorisation error.** Committing several slots per step from a product of marginals (T3D's framing). This is P2.
- **(E4) State-distribution shift.** Training canvases are iid-masked; decoding canvases come from the model's own commit order (OPDLM's "training–inference divide"). This contributes to P2 and P3.
- **(E5) Coverage.** Block indices and lengths that are rare or absent in training. This is P7.

Each auxiliary loss below is filed under the error it reduces.

---
## 4. Auxiliary losses, organised by the problem they fix

### 4.0 Cost model used in this section [infer]

W&B logs only update totals: `sys/tower_tokens_per_s` and `sys/canvas_slots_per_s` are both token counts divided by the same update time [repo `train.py` L258–259]. The split between tower and canvas time is therefore not measured.

A FLOP-proportional estimate:
- The median update has 16 × 132 = 2,112 tower tokens (forward only, no grad) and 34 × 33 = 1,122 canvas slots.
- Canvas cost is forward + backward + gradient-checkpoint recompute, about 4× a forward.
- That gives a canvas-to-tower ratio of roughly 4,488 : 2,112, so the canvas is ≈ **2/3** of update time and the tower ≈ 1/3.

"+x% canvas" below therefore means about +0.67·x% wall-clock. Treat every cost figure as an estimate until a pilot measures it.

### 4.1 Target mismatch and parent retention (E1)

**A1. Frontier distillation: exact, almost free. Recommended.**

$$
\mathcal L_{\text{F-KD}} = \mathbb E\Big[\textstyle\sum_{i\in\mathcal F(V)} \mathrm{KL}\big(p_{AR}(\cdot\mid x_{\le n+i}) \,\|\, p_\theta(\cdot \mid x_{\le n}, x_V)\big)\Big],
$$

where 𝓕(V) is the set of frontier slots: those with every slot to the left clean and every slot from i rightward masked.

- **Fixes:** E1 at exactly the states that decide each block's opening and the left-to-right decoding path. Proposition 3.2 makes it unbiased.
- **Cost:**
  - teacher logits from the tower's hidden states: one `lm_head` per answer token, no backward, about +1–3% [infer];
  - top-k (k = 64) logits plus a tail bucket to bound memory.
- **Making frontiers frequent:** a fraction ρ of canvases is built as "clean prefix of random length i, masked suffix". These are semi-autoregressive canvases, as used by dParallel's semi-AR forward masking and BD3-style training. ρ must stay modest, because Efficient-DLM shows pure right-to-left masking collapses (38.21 against 60.27) [paper].
- **Evidence:** the target's exactness is proved here. No paper reports this exact restriction. OPDLM, GKD and Hinton supply the KD machinery [paper].
- **Risks:**
  - It supervises only about one slot per suffix canvas (≈10 slots per update at ρ = 0.25 and 42 blocks). Dividing by $N_{\mathcal F}$ with $\lambda_F = 1.0$ does *not* make it weak: it gives each frontier slot ~30–60× the gradient weight of a regular masked slot, which increases variance and can dominate the update (see §6.2 for stabilized weighting).
  - On LAD data, prefixes past `(block 0, slot 0)` are already LAD-styled (Corollary 4), so A1 alone cannot fix P1 or P7; it needs A3 (or explicit over-sampling of fully-masked block-0 canvases if A3 is no-go).
  - Pad slots (`region == 1`) have no tower hidden states (Corollary 5) and must be excluded.

**A2. Causal-prefix token distillation on all masked slots ("Off-Policy KD").**

$$
\mathcal L_{\text{P-KD}}=\mathbb E_{t,x_t}\Big[w(t)\textstyle\sum_{i\in M}\mathrm{KL}\big(p_{AR}(\cdot\mid x_{\le n+i})\,\|\,p_\theta(\cdot\mid x_t)\big)\Big].
$$

- **Origins:** OPDLM's Eq. 6 with w(t) = 1, and Hinton's soft targets [paper].
- **Fixes:** E1 everywhere, with dense signal: every masked slot gets the parent's whole distribution instead of LAD's one-hot.
- **Cost:** the same teacher logits as A1, so ≈ free.
- **Evidence:** OPDLM Table 4 (4B / 8B, one data epoch) compares "Off-Policy" KD, which uses "soft teacher distributions on offline teacher responses with random masking", against OPDLM_off and OPDLM [paper]. The paper concludes that "on-policy data is the primary driver", but the table is mixed. At 4B, HumanEval reads Off-Policy 48.8 / OPDLM_off 37.8 / OPDLM 56.1, and MBPP reads 54.5 / 56.4 / 57.7.
- **Risks:**
  - Biased off the frontier (Corollary 3). It trains the student to ignore visible right context and rewards privileged information.
  - CrossDLM attributes OPDLM's gap to exactly this bias [paper].
  - Use a small weight and watch the right-context gain metric (§2.6). This is a pilot arm, not a default.

**A3. Sequence-level distillation / self-distillation of the data (SeqKD, SDFT).** Replace LAD answers with the parent's own answers to the same prompts, and keep masked CE. Kim & Rush train on teacher outputs [paper]. SDFT rewrites task responses with the seed model to close the distribution gap and reduce forgetting [paper].

- **Fixes:** E1 at the data level for **every** canvas state. Unlike A2 it is unbiased, because the masked CE on parent samples estimates p⋆ under p_AR.
- **Cost:** parent generation. The sanity run's AR path took about 100 s per 256 tokens at batch 1 [W&B samples]. That path is unoptimised, and batched generation with the KV cache should be far faster, but this is unmeasured. Recommendation: a ≤ 3 CU throughput pilot before committing.
- **Evidence:** standard and robust in AR distillation; SDFT shows less forgetting [paper].
- **Risks:**
  - The parent's own errors and verbosity are inherited, which is intended.
  - Answers longer than 256 tokens raise memory (§6.3).
  - Mixing with LAD keeps some LAD skills.

**A4. On-policy distillation (GKD, OPDLM, JustOPD).** The student decodes, then teacher targets are computed on the student's own terminal sequence.

- **Fixes:** E1 and E4, the training–inference divide.
- **Cost:** a student rollout per sample (NFE ≈ 16–32 per block), which likely dominates the update. OPDLM reports 0.066–0.076B training tokens [paper].
- **Evidence:** OPDLM's ablation names on-policy data the main driver. GKD shows the benefit in AR distillation [paper].
- **Risks:** cost; feedback loops on a student that still makes factorisation errors. **Stage 3**, after A1 and A3.

**A5. Conditional-marginal teacher (CrossDLM).** This estimates p⋆ for arbitrary V: it linearises the teacher's dependence on the masked tokens through embedding gradients, then importance-samples with K = 4 [paper].

- **Fixes:** the bias of A2.
- **Evidence:** 4.1% overhead at their scale; it beats OPDLM on 12/12 benchmarks at 4B [paper].
- **Cost for us:** a backward through the 26B-parameter tower with respect to its input embeddings, which is memory-heavy on a 40 GB A100 with an MoE parent.
- **Risks:** implementation complexity in our looped, cached tower. **Later.**

**A6. Representation alignment (REPR-ALIGN, REPA).** L = λ Σ_l (1 − cos(h_l^θ(x_t), sg h_l^AR(x))): the teacher runs causally on clean x, the student on corrupted x_t.

- **Evidence:** the AR-to-DLM version reports up to 4× faster convergence with λ = 10, which degrades at λ = 20 [paper]. The context-tower paper's *in-place* arm used REPR-ALIGN (cosine, λ = 10, all layers) and scored 6.19 HumanEval pass@10, against 71.60 for the frozen tower [paper]. That result is confounded with the in-place design, so it is not a clean ablation.
- **Risks:**
  - On masked slots the teacher's hidden state encodes the clean token, a privileged target with the same flavour as A2's bias.
  - The frozen tower already supplies parent representations for the prefix.
- **Verdict:** not recommended. At most, test it on clean canvas slots with a small λ.

**A7. Causal-mode consistency.** Run the canvas with LoRA **on** and a **causal** canvas mask, and apply KL to the parent at all 32 slots. G-exact says the LoRA-off version matches exactly [repo].

- **Fixes:** it keeps the adapter from disturbing the model's behaviour on clean inputs. This preserves the parent in a regime the bidirectional sampler never uses, so its value is indirect.
- **Cost:** one extra canvas forward and backward, or apply it to a fraction of blocks.
- **Risk:** it over-constrains, because adapter effects on clean tokens may be needed bidirectionally. **Low priority.**

**A8. Weight-space anchoring** (L2 on ΔW, or larger weight decay). The "LoRA forgets less" result [paper] and our tiny stable rank suggest forgetting is mostly a target problem (A1–A3), not a drift problem. **Not recommended** beyond the existing weight decay of 0.01.

**Rejected: a joint AR loss with tied towers.** TwoTower found that adding an AR loss to a tied model cut AR decoding sharply (−26.2/−21.0/−26.4 against −6.2/−10.5/−11.3 for decoupled towers) [paper]. Our tower is already the exact parent, so there is nothing to gain.

### 4.2 Marginal-estimation variance and weighting (E2)

**B1. Unbiased, clipped-t estimator.** t ~ U[t_min, 1] with no forced slot (resample empty blocks); weight w(t) = 1/t capped at 1/t_min, or w ≡ 1 as in TwoTower; per-token normalisation across the batch.

- **Fixes:** P6.
- **Cost:** none.
- **Evidence:** BD3-LM's clipped schedules: at L′ = 16, U[0.3, 0.8] gives Var 3.58 against 7.62 for linear, and perplexity 31.12 against 31.72. Full masking at L′ = 1 cut variance from 1.52 to 0.11 [paper]. TwoTower omits 1/t for stability [paper].
- **Risks:**
  - Dropping 1/t changes the *relative* weighting of t levels: low-t states lose weight. A cap at 1/t_min keeps the ELBO shape over [t_min, 1].
  - The best t window for an SFT-style continuation is not established in the literature for our setting. The plan uses [0.05, 1].

**B2. Complementary masking.** Pair every canvas mask m with its complement 1−m on the same block, so every token is supervised exactly once per pair.

- **Origins:** LaViDa (disjoint spans), Fast-dLLM v2, dParallel, and LLaDA 2.0 in SFT [paper].
- **Math:** for a fixed block the two halves give an antithetic estimate of Σ_i CE_i, reducing the variance from which tokens happen to be sampled.
- **Cost:** 2× canvas passes, about +65% wall-clock under §4.0's estimate. The tower is shared.
- **Evidence:** LLaDA 2.0 uses it only in SFT, where corpora are under 100B tokens. dParallel uses it with β = 2 [paper].
- **Risk:** cost. **Pilot arm, or apply to a fraction of blocks.**

**B3. Antithetic t and mask sharing (VRPO).** VRPO shares timesteps and masks between paired estimates to cut variance [paper]. It is relevant mainly for preference optimisation. **Not now.**

**B4. Noise-dependent weighting (Dream's CART).** Its token weight w(t, x_t, n) = ½ Σ_i 1[x_t^i ≠ M]·Geo(p, |n−i|−1) up-weights masked tokens with nearby clean context [paper]. It is an alternative to region normalisation. **Low priority.**

### 4.3 Factorisation error and few-step quality (E3)

**C1. Certainty forcing / confidence loss (dParallel, LLaDA 2.0 CAP).** Entropy minimisation on masked tokens the model already predicts correctly:

$$
\mathcal L_{\text{cert}}=\textstyle\sum_{i\in M,\ \hat x_i = x_i} H\big(p_\theta(\cdot\mid x_t;T)\big),\quad T=0.5,
$$

added as L_consistency + β L_cert with β = 2 in dParallel. LLaDA 2.0 uses L_SFT + λ L_conf [paper].

- **Fixes:** E3. Sharper correct marginals let the sampler commit more slots per step without the duplication/deletion failure.
- **Evidence:** dParallel cut LLaDA's decoding steps from 256 to 30 on GSM8K (8.5×) and from 256 to 24 on MBPP [paper].
- **Cost:** ≈ free. It reuses the canvas logits.
- **Risks:** over-confidence and loss of calibration. Combining it with distillation is untested. It must not run before A1–A3 have fixed the target, or it sharpens the LAD style. **Stage 2.**

**C2. Trajectory self-distillation and consistency (SDTT, T3D, CDLM).**

- SDTT distils a many-step teacher into a few-step student and reports 32–64× fewer steps, with KLD best at preserving quality [paper].
- T3D trains on the model's own trajectories, plus a DDO target aimed at factorisation error [paper].
- CDLM combines distillation, consistency on still-masked positions with stop-grad, and the DLM loss, in a block-causal setting, for 3.6–14.5× lower latency [paper].

The negative evidence matters for us: in the context-tower paper, **SDTT did not reduce rounds** (4.91 → 4.94/4.99) [paper]. Adapting from S = 32 to S = 16 raised first-round commits from 21.6% to 42.5% at pass@10 69.66 [paper].

- **Cost:** a teacher forward per step pair, about +25% canvas or more.
- **Verdict:** **stage 2.** Try C1 and block-16 adaptation before C2.

**C3. Sampler-side remedies (no loss, 0 training CU).**
- **Dynamic confidence-thresholded committing & remasking (test immediately on `step-25000`).** In `sampler.py` L38–58, despite the docstring ("low-confidence remasking"), the sampler never remasks and forces a fixed `k = per_step(block, steps_per_block)` commits per step (2 tokens/step at NFE 16) regardless of confidence. Forcing two commits when the second slot is uncertain or adjacent to the first directly drives the `def def pop`, `from from`, and `s[::::-1]` errors in P2. Testing dynamic thresholded commits (commit all masked slots with confidence > τ, else top-1) or simple remasking at eval time costs 0 training CU and should be evaluated *before* Stage 2 certainty forcing (C1).
- CoDiLA addresses the same "syntactic inconsistencies" from independent marginals by delegating local decoding to a small auxiliary AR model [paper]. Here the parent itself is an AR model, but it is slow at batch 1. Keep sampler changes separate from training changes so effects remain attributable.

### 4.4 State-distribution shift (E4)

**D1. Position-dependent masking (Efficient-DLM).** Mask slots in a block with probabilities that grow to the right: w_i(t) = exp[β(1−t) i], with half-life λ (fraction of the block) giving β = ln 2/(λ L′).
- **Evidence:** λ = 0.1 gives +2.61 on average and +4.38 at 5.6 tokens per forward; pure right-to-left masking collapses (38.21 against 60.27) [paper]. For L′ = 32 and λ = 0.1, β = 0.217.
- **Fixes:** E4, by matching training canvases to left-to-right-ish decoding states. It also supplies frontier-like canvases for A1.
- **Cost:** free.
- **Risk:** under-training right-context use. Mix it with iid canvases.

**D2. Gumbel top-k with exactly k masks.** The context-tower frozen-tower arm used exactly k masks per block, weighted towards later positions [paper]. This is equivalent in spirit to D1. Choose one.

**D3. On-policy canvases.** See A4 (OPDLM).

### 4.5 Termination and EOS (E1/E5)

**E-a. Rainbow padding.** EOS overflow arises when EOS is both terminator and padding. Seven cyclic pad tokens fix it, and a one-epoch LoRA adaptation took LLaDA's GSM8K from 3% to 72% [paper].

Our sampler already confines EOS/END to the leftmost masked slot, and the early stops we saw match the data (P1). **Not needed now.** Keep it as a contingency if the length-against-parent eval shows premature EOS on parent-style data.

### 4.6 Coverage and blocks (E5)

**F1. Length-balanced or block-index-balanced sampling.** Up-weight or over-sample examples with b ≥ 4, and add longer, parent-generated answers (A3) to fill blocks 4–7 and contexts beyond 256 tokens.
- **Cost:** memory grows with tower width (§6.3).

**F2. Smaller training block (S = 16) as a later adaptation stage.** TwoTower reports smaller training blocks are better (S = 128 → 32 → 16) [paper]. Context-tower's S = 32 → 16 stage doubled first-round commits [paper]. The prior doc's ceiling (never sample above 32) stands.

**F3. Time conditioning.** See §5.4. Strictly an architecture change, though it is often grouped with losses.

### 4.7 Shortlist

| Rank | Loss / change | Fixes | Stage | Initial weight | Extra cost [infer] |
|---|---|---|---|---|---|
| 1 | **A3 parent-regenerated answers (SeqKD/SDFT) mixed with LAD** | E1 everywhere, unbiased; length and coverage (P1 + P7) | **1 (gated by ≤ 3 CU batched pilot run first)** | 50% of rows, `maxlen` 512 | generation pilot ≤ 3 CU; go if 50k rows ≤ 40 CU |
| 2 | **B1 unbiased clipped-t estimator**, drop empty blocks, global per-token normalisation, $w = 1$ on non-iid masks | P6 bias and variance | 1 | — | 0 |
| 3 | **A1 frontier KD (exact)**, answer-only (`region == 0`), from tower logits | E1 at block openings and decoding paths; regulariser on A3 | 1 | $\lambda_F = 0.2$ (or $N_{\text{tok}}$-normalised; see §6.2) | +1–3% |
| 4 | **D1 position-dependent + semi-AR canvases** (mixed with iid) | E4; supplies frontiers | 1 | mix 40% iid / 35% D1 / 25% semi-AR | 0 |
| 5 | **C3 sampler confidence-thresholded committing / remasking** | E3 (few-step duplications/deletions) | **0 / eval (before Stage 2)** | τ sweep on `step-25000` | 0 training CU |
| 6 | **C1 certainty forcing** | E3 (few-step) | 2 | β = 0.5 → 2 | ≈0 |

- **Pilot arms:** A2 (λ_P = 0.2) and B2 complementary masking.
- **Stage 3:** A4 on-policy, A5 CrossDLM, and C2 consistency.
- **Not recommended:** A6 representation alignment, joint AR loss, and Rainbow padding (contingency only).

---
## 5. Architecture additions: the zero-init dense residual idea

### 5.1 Zero-initialised paths

A zero-initialised path leaves the network's function unchanged at step 0. Fine-tuning from step 25,000 therefore starts exactly at the current model, which is the property we want. Precedents, all opened this pass:

| Mechanism | Form | What is zero | Source |
|---|---|---|---|
| LoRA | W + BA | B | our repo; PEFT default |
| ControlNet "zero convolution" | x + Z(F(x + Z(c))) | weights *and* bias of the 1×1 convs | [paper] |
| ReZero | x + αF(x) | scalar α ("initially the gradients for all parameters defining F vanish, but dynamically evolve") | [paper] |
| LLaMA-Adapter | zero-init attention gating | gate (1.2M trainable parameters) | [paper] |
| DiT adaLN-Zero | modulated residual, gate from a regressor | regressor output → gate = 0 | [paper] |
| Houlsby adapters | bottleneck MLP | near-identity init | [paper] |

**Gradient at zero.** Take y = x + U V h with U = 0. Then ∂L/∂U = g (V h)ᵀ, which is non-zero, while ∂L/∂V = Uᵀ g hᵀ = 0. Only one factor moves at first, the familiar LoRA asymmetry.

**The trap:** zero *both* factors, or a gate and its branch's last layer, and every gradient is zero for ever. Zero exactly one factor.

**The Adam corollary** [infer]. Adam's first steps move each coordinate by about the learning rate. A zero-initialised parameter at lr 1e-5 reaches a magnitude of about 1e-2 only after about 1,000 updates. New zero-init parameters should get their own, higher learning rate, the way `proj_fwd` got 1e-4.

### 5.2 Dense residuals already in the parent

Inkling 2 Mini already implements a learned DenseNet/DenseFormer-style depth connection.
- Every sublayer's input is an **attention over stacked block states**: the outputs of earlier blocks of layers (a block is every 6 layers), plus the current partial block.
- The query is a learned vector, initialised to zeros in `__init__` (`Inkling2BlockAttentionResidual.query`) [repo, transformers modeling code L833–858].
- The looped layers 6–17 also have message attention residuals.
- There are 126,720 block-residual query parameters and 110,592 loop-message query parameters [repo `param_count.txt`].

A zero query gives uniform averaging over block states, which is DenseFormer's depth-weighted average at its neutral point [paper DenseFormer]. The trained queries are sharper.

Adding "DenseNet-style residuals" therefore duplicates a mechanism the parent already has and has trained at scale.

### 5.3 Depth-wise residuals and bidirectional use

Bidirectionality is **sequence-axis** information flow: slot i reading slots j > i. In this model it flows only through canvas self-attention, because the four short convolutions are causal (§1.2).

A dense residual connects layer l to layers k < l **at the same position**, so it creates no new path between positions. It can only help indirectly, by letting a slot carry early-layer features (for example, "I am masked") to deeper layers. The existing block-attention residuals already do that, and §1.8 shows that the adapter's dominant direction already encodes the `MASK` feature at layer 0.

Two more pieces of evidence point the same way:
1. **Capacity is not binding.** The stable rank is about 1.4 [repo], so there is no sign that the adapter lacks expressive paths.
2. **More sequence mixing beyond attention did not help.** In TwoTower, a bidirectional Mamba scan did not improve results (72.96, with code and math down) [paper].

DenseFormer and hyper-connections report gains from changing depth connectivity when **pre-training from scratch** [paper]. Neither evaluates it as a fine-tuning adapter on a frozen model.

### 5.4 What to add instead, with parameter budgets

All counts are exact design arithmetic; none is a measurement. They use Inkling's shapes from `param_count.txt`.

| Option | Params | Sequence-axis effect | Evidence | Recommendation |
|---|---:|---|---|---|
| **Canvas-only `MASK` embedding** (a separate 2304-d vector, zero-init delta on embed[147742], used only for canvas slots) | 2,304 | none (input) | §1.8: the adapter's top direction reads `MASK`; the current token id 147742 is shared with real text, so a prompt containing "MASK" is ambiguous. **Implementation note:** gate the delta on the boolean `masked` tensor (not `canvas_ids == MASK_ID`), and track a boolean mask in `sampler.py` L47 instead of `x[0, 1:] == MASK_ID`, so a literal `"MASK"` token is never conflated with a masked slot. | **yes, main arm** (cheap; separates "masked" from the word "MASK") |
| **LoRA on k_proj**, r = 64–128 (5.1M–10.2M params; r = 256 is 20.4M) | 5.1M–10.2M (r = 64–128) | **yes**: keys of right-hand canvas tokens become addressable; today the keys are frozen, and only q, v and the `proj_fwd` bias adapt | open question in the prior doc; given stable rank ≈ 1.4 on q/v, r = 64–128 is plenty | **ablation arm** |
| LoRA on o_proj, r = 256 (in 3072, out 2304) | 33,030,144 (24 × 256 × 5,376) | none directly | — | later |
| Zero-init deltas on block-residual and loop-message queries (canvas only) | 237,312 | none (depth) | §5.2 | later ablation; this is the faithful "dense residual" variant |
| Narendra's dense residual: low-rank zero-init skip per layer from an aggregate of earlier states, U_l V_l (d → r → d), r = 64 | 7,077,888 (24 × 64 × 4,608) | none (depth) | §5.3 | **not now**; revisit only if per-block CE plateaus with the target fixed |
| adaLN-Zero time/mask-ratio conditioning (gate only; 16-d Fourier features of the canvas mask ratio → per-layer, per-sublayer gates) | 1,769,472 (24 × 2 × 2,304 × 16) | none | TwoTower: 72.94/68.64/80.57 → 74.12/69.61/81.30 with 1.5M parameters [paper]; RADD: the optimal denoiser does not need t [paper] | **ablation arm** (the mask ratio is visible in the canvas anyway) |
| Zero-init anti-causal canvas convolution (depthwise, kernel 4, one per layer) | 221,184 | **yes** (local right context) | TwoTower's bi-Mamba null result [paper] | low priority |
| More LoRA rank on q/v | — | — | stable rank ≈ 1.4 | **no** |

All of these must be **canvas-only**, active only when adapters are on, so the tower stays the exact parent. Implement them like `proj_fwd`, keyed on the 4-D canvas call or on the adapter context.

**Verdict.**
- Zero-init is the right principle for anything added to this model.
- A DenseNet-style depth residual is not the right *thing*: it adds no bidirectional path, duplicates the parent's learned block-attention residuals, and nothing indicates that capacity limits us.
- The next run should keep the architecture almost fixed: the canvas-only `MASK` embedding is the only addition. Spend the change budget on the target and the estimator (§4).
- Test k-LoRA, and separately adaLN-Zero gating, as ablation arms.
- Revisit dense residuals only if, with the target fixed, per-block CE (V1) plateaus while frontier KL (V2) stays high. That pattern would point at capacity.

---

## 6. The plan

### 6.1 Stage 0: CPU-only code changes (no GPU, no spend)

| File | Change |
|---|---|
| `train.py` | ~~Checkpoint the Watch~~ (done 2026-12-07). Add a `fresh_schedule` flag: new AdamW state, warmup 200, cosine to a 10% floor rather than 0, so the run can be continued. Add parameter groups: LoRA 1e-5; `proj_fwd` 1e-4; new zero-init parameters 1e-4. **Precompute global batch denominators** (`N_tok_total`, `N_F_total`) before the micro-batch loop (`train.py` L58–66 currently weights micro-batches by `len(idx)/Bc`, which breaks per-token and per-frontier normalisation; guard `N_F_total == 0`). Log every loss term, min-t per update, frontier count, and pre-clip gradient norm. |
| `data.py` | **New corruption sampler.** $t \sim \mathcal U[0.05, 1]$, **drop empty blocks** rather than resampling (resolves §2.3 vs §6.1: resampling at $t = 0.05$ still adds a $\approx 1.24\times$ bias since $(1-0.05)^{32} \approx 0.194$). Canvas modes: iid 40% / position-dependent (Efficient-DLM, $\beta = 0.217$ for $\lambda = 0.1$) 35% / semi-AR suffix (random split $i \sim \mathcal U\{0..31\}$) 25%. If staying on LAD without A3, over-sample fully-masked ($i = 0$) canvases on block 0. Emit answer-only frontier indices (`region == 0`) for every canvas. Mix parent-generated rows (§6.3). |
| `tower.py` | Keep `last_hidden_state` at answer positions from `tower_fill`. Add `teacher_topk(lm, h, k=64)`: `lm_head` + `logit_softcap`, top-64 log-probs plus tail mass, under `no_grad`. **Exclude `region == 1` (pad) slots** — `ids` stops at `p + a`, so pad slots have no tower hidden state. |
| `loss.py` | **Composite loss** (§6.2). Global per-token normalisation across the batch. Apply $w(t) = \min(1/t, 1/t_{\min})$ on **iid** canvases only; use $w = 1$ on D1 and semi-AR canvases. |
| `patches.py`, `sampler.py` | Canvas-only `MASK` embedding delta (2,304 parameters, zero-init), gated on the boolean `masked` tensor (and track a boolean mask in `sampler.py` L47 instead of `x[0, 1:] == MASK_ID`). Add **confidence-thresholded dynamic committing** (commit all slots $> \tau$, else top-1) and optional remasking to `sampler.py`. Add **batched AR generation** for the A3 pilot and V4 parent references. Optional `k_proj` LoRA (r = 64–128) and adaLN gates behind flags. |
| `evaluate.py`, `sanity.py` | Eval suite (§6.4). Report **answer-only and pad-only CE separately** in V1 (`evaluate.py` currently averages answer and pad slots equally). Replace the copy test with the right-context gain test (V3). LoopCD sweep off by default. |
| deps | `causal_conv1d` is installed best-effort and its use is logged (done 2026-12-07). Measure the speed-up in the first pilot. |

### 6.2 Composite loss for stage 1, with initial weights

For each canvas (block $b$, mask $M$, **answer-only** frontier set $\mathcal F \subseteq M \cap \{i:\text{region}_i = 0\}$, teacher top-$k$ distribution $q_i$ from the tower on `region == 0` slots):

$$
\mathcal L = \underbrace{\frac{1}{N_{\text{tok}}}\sum_{\text{blocks}}\sum_{i\in M\setminus\mathcal F} \rho_i\,w_b\,\mathrm{CE}(x_i, p_{\theta,i})}_{\text{B1: clipped, global per-token}}
\;+\;\lambda_F\,\underbrace{\frac{1}{\max(1, N_{\mathcal F})}\sum_{i\in\mathcal F}\mathrm{KL}_{\text{top-}k}(q_i\,\|\,p_{\theta,i})}_{\text{A1: exact frontier KD (answer-only)}}
\;+\;\lambda_P\,\underbrace{\frac{1}{\max(1, N_{M,\text{ans}})}\sum_{i\in (M\setminus\mathcal F)\cap\text{ans}}\mathrm{KL}_{\text{top-}k}(q_i\,\|\,p_{\theta,i})}_{\text{A2: pilot arm only}}
$$

- **Canvas weight $w_b$.** $w_b = \min(1/t, 1/t_{\min})$ with $t_{\min} = 0.05$ on **iid** canvases only; **$w_b = 1$** on D1 (per-position probability) and semi-AR suffix canvases, where a scalar $1/t$ is not an ELBO weight.
- **Pad slots excluded from A1/A2.** `tower_fill` stops at `p + a` (`data.py` L187–195), so `region == 1` slots have no tower hidden state. They receive B1 CE only ($\rho_i = 0.25$ vs $\rho_i = 1$ for answer slots).
- **Frontier weight $\lambda_F$.** Because $N_{\mathcal F} \approx 10$ per update against $N_{\text{tok}} \approx 500\text{–}700$, setting $\lambda_F = 1.0$ with $1/N_{\mathcal F}$ normalisation gives each frontier slot $\sim 30\text{–}60\times$ the gradient weight of a regular masked slot (high variance, and potentially dominating the update). Start with **$\lambda_F = 0.2$** (or normalise A1 by $N_{\text{tok}}$ instead of $N_{\mathcal F}$ if per-token parity is desired) and log A1's gradient norm separately. $\lambda_P = 0$ in the main arm; $\lambda_P = 0.2$ in the A2 arm. Top-$k = 64$.
- **Global micro-batch denominators.** `train.py` L58–66 must precompute $N_{\text{tok}}$, $N_{\mathcal F}$, and $N_{M,\text{ans}}$ across the full update *before* the micro-batch loop, and divide each micro-batch's summed terms by those global totals (replacing `w = len(idx) / Bc`).
- **Top-$k$ KL.** $\mathrm{KL}_{\text{top-}k}$ is computed over the teacher's top 64 tokens plus one tail bucket: $\sum_{v\in K} q(v)\log(q(v)/p(v)) + q(\text{tail})\log(q(\text{tail})/p(\text{tail}))$.
- **Stage 2** adds C1 certainty forcing, $\beta = 0.5$ rising to $2$ at $T = 0.5$ [dParallel's values], only if sampler-side dynamic thresholding (C3) does not already resolve P2 and once V2 and the style metrics show the target is fixed.

### 6.3 Data, masking and blocks

1. **Parent-data pilot** (≤ 3 CU). Batched AR generation by the parent on 512 LAD prompts plus 512 prompts from other domains, max 512 new tokens. Measure tokens/s and project the cost of 50k rows.
   - **Go** if 50k rows cost ≤ 40 CU. Then train on 50% parent-generated and 50% LAD rows, with maxlen 512.
   - **No-go:** stay on LAD and rely on A1 (and A2 if its arm wins).
2. **Block-index balance.** Over-sample rows with ≥ 4 answer blocks by 2× (F1).
3. **maxlen 512 memory.** The tower cache grows with width; peak was 31.7 GB at 256. Bucket long rows into updates of 8 examples. Gate this with the existing memory gate before the main run.
4. **Block size.** Keep S = 32. The S = 16 adaptation is a stage-3 option (F2), and the sampler block must stay ≤ 32.

### 6.4 Eval suite (identical for the step-25,000 baseline and every candidate)

| ID | Metric | How | Cost [infer] |
|---|---|---|---|
| V1 | Held-out canvas CE by t ∈ {0.1, 0.3, 0.5, 0.7, 0.9} **and by block index b = 0…7**; LAD held-out, plus parent-data held-out once it exists | teacher-forced | ≈1.5 CU ("lite") |
| V2 | **Frontier KL to the parent**, and frontier top-1 agreement with the parent's argmax, by block | teacher-forced, semi-AR canvases | in lite |
| V3 | **Right-context gain** ΔCE_i = CE(i \| left clean, right masked) − CE(i \| left clean, right clean), by block and t (replaces the copy test) | teacher-forced | in lite |
| V4 | Generation on 48 prompts (16 code including the existing 8; 16 general; **16 out-of-domain prompts over 256 tokens**), NFE ∈ {32, 16, 8}. Metrics: parse rate (code), parent NLL per token of the output, template rate, length ratio against the parent, adjacent-duplicate rate, premature-EOS rate, tokens per forward | sampling | ≈10 CU per checkpoint; parent references ≈12 CU **once** (cache them) |
| V5 | Optional: HumanEval pass@1 on a fixed 40-problem subset (the `openai_humaneval` test parquet is already in the box's HF cache), DLM at NFE 32 against parent AR | sampling | ≈6 CU per side |

**Statistics.** Report Wilson intervals for rates and a paired bootstrap over prompts for comparisons. With 48 prompts, differences below about 15 points in a rate are not resolvable; say so in the write-up.

### 6.5 Run order and arms

1. **First GPU session: cheap diagnostics (~5–6 CU total).** Run *before* V4 parent references or any training pilots:
   - **Lite baseline of `step-25000` (≈1.5 CU):** V1 (per-block, answer vs pad), V2 (frontier KL), V3 (right-context gain).
   - **Batched parent-generation throughput pilot (≤3 CU):** batch 16–32 AR generation on 512 LAD + 512 OOD prompts (`max_new_tokens=512`). Measure tokens/s and project the cost of 50k rows.
   - **Sampler confidence-threshold sweep on `step-25000` (≈1 CU):** test C3 dynamic thresholding ($\tau$ sweep) on the 8 code prompts at NFE 16/8 to see how much of P2 disappears at 0 training cost.
2. **Full V4 baseline references using batched parent generation (≈11–12 CU instead of ≈22 CU):** batching cuts the 48 parent AR references from ≈12 CU (batch 1, ~100 s/prompt) to ≈1–2 CU.
3. **Data decision (A3) *before* training pilots:**
   - **Go** if 50k parent-generated rows cost ≤ 40 CU: generate the 50% parent + 50% LAD (`maxlen` 512) dataset first, so all pilots train on the real target (where A1 and B1 agree rather than fight).
   - **No-go:** stay on LAD, over-sample fully-masked ($i = 0$) block-0 canvases for A1, and rely on A1 (+ A2 if V3 holds).
4. **Pilots**, 1,000 updates each from `step-25000`, with a fresh schedule (warmup 200, peak 1e-5). Unbundled so estimator and masking/KD effects stay attributable:
   - **(a) Control:** old loss, fresh LR (tests P4).
   - **(b1) Estimator only:** B1 (clipped $t$, drop empty, global per-token) + `MASK` embedding.
   - **(b2) Main:** B1 + D1/semi-AR + A1 ($\lambda_F = 0.2$) + `MASK` embedding.
   - **(c) Main + A2** ($\lambda_P = 0.2$).
   - **(d) Main + `k_proj` LoRA (r = 64–128).**
   - Optional **(e) Main + B2** complementary masking on 50% of blocks.
   - Pick by V2 first (parent retention), then V1 per-block (on parent held-out if A3 is active), with V3 as a guard. A2 is kept only if V3 does not drop.
5. **Main stage 1:** 8,000–10,000 updates of the winning configuration, with lite evals every 500 updates and a full V4 at the end.
6. **Stage 2:** add C1 certainty forcing (if C3 sampler thresholding left meaningful P2 errors), then evaluate the NFE sweep.
7. **Stage 3** (later): OPDLM-style on-policy rollouts with A1/A2 targets, CrossDLM marginals, and S = 16 adaptation.

### 6.6 Abort guards (lite evals every 500 updates; Watch every update)

| Guard | Rule |
|---|---|
| G1 divergence | loss EMA > 2× best for 50 updates (unchanged, now survives resume) |
| G2 no progress | EMA not below 0.99× the mean of the **new run's** first 200 updates by update 1,500 (the composite loss has a new scale) |
| G3 parent retention | V2 frontier KL more than 10% above its running best for 2 consecutive lite evals, or not below the step-25,000 value by update 1,000 |
| G4 denoising | **On parent-data held-out CE** (once A3 exists): > running best + 0.05 for 2 consecutive lite evals. **Do not abort on LAD CE > 1.49:** 19% of LAD validation rows start with the boilerplate template that `step-25000` predicts with near-zero CE, so successfully fixing P1 *will* raise LAD CE. Log LAD CE as monitor-only (or guard only high-context non-opening slots). |
| G5 right context | V3 gain < 80% of the step-25,000 value |
| G6 stability | > 5% of updates in a 500-update window flagged `grad_spike` → warn and halve LR once; a second time → abort |
| G7 budget | `cu_limit` per arm (pilot 12 CU; main 130 CU) |
| Final gate | V4 at NFE 32: parse rate not below baseline on the same prompts; duplicate rate and template rate not above baseline |

### 6.7 Compute estimate (all [infer], anchored to the last run)

The last run cost 215.7 CU for 25,000 updates, which is **0.00863 CU per update** including evals and overhead (mean 3.34 s per update at 8.88 CU/h) [W&B].

| Item | Multiplier against an old update | CU |
|---|---|---:|
| Diagnostic session: lite baseline (V1–V3) + batched gen pilot + C3 sampler sweep | — | ≈5.5 |
| Full V4 baseline (DLM ≈10 CU + **batched** parent references ≈1–2 CU) | — | ≈11–12 |
| Pilots (a), (b1), (b2), (c), (d), 1,000 updates each | 1.0 / 1.0 / 1.03 / 1.03 / ≈1.08 | ≈45 |
| Pilot (e), complementary masking on 50% of blocks | ≈1.33 | ≈11.5 |
| Main stage 1, 10,000 updates, LAD only | ≈1.05 | ≈91 |
| … with 50% parent data at maxlen 512 (more blocks per update) | ≈1.3–1.6 [infer] | ≈112–138 |
| Lite evals (20) + 2 full V4 | — | ≈30 + 20 |
| Parent data generation (50k rows) | from pilot | go if ≤40 |
| **Stage-1 programme total** | | **≈215–300 CU** (≈1.0–1.4× the last run) |

A cheaper path is about 175 CU: drop pilot (e) and either (c) or (d) based on V3, run main for 8k updates with 16 lite evals, and stay on LAD only if A3 is no-go. The `causal_conv1d` kernel may lower all of these figures; this is unmeasured.

### 6.8 What would change this plan

- **The control arm (a) matches the main arm on V2.** Then the gain was LR, not the loss. Keep the losses only if V4 improves.
- **V3 is already high at step 25,000.** Then the model uses right context well, and A2's bias risk becomes the main concern.
- **V2 is already small at step 25,000 while style still collapses.** Then the problem is chiefly the data (A3), not the objective at frontier slots.

### 6.9 Revision notes (2026-12-07 code & plan review)

This document was audited against `src/inkling_dlm/*.py` before Stage 0 implementation. The diagnosis (P1–P8), the retraction of the copy-test claim, and the rejection of zero-init dense residuals stand unchanged. Seven plan-level changes were folded into §3–§6 above:

1. **A3 promoted ahead of A1-on-LAD (Corollary 4, §4.7, §6.5).** Proposition 3.2 is exact *given the prefix*, but on LAD every prefix past `(block 0, slot 0)` is already LAD-styled, so $p_{\text{AR}}$ mostly continues in LAD style; meanwhile `(block 0, slot 0)` is a frontier slot on only ~1–2% of block-0 canvases while B1 trains LAD's boilerplate on the other ~98%. A1 also cannot fix P7 (blocks $\ge 4$, contexts $> 256$). Running the batched generation pilot first and generating A3 before the 1k-update pilots lets A1 and B1 agree on the same target.
2. **Guard G4 changed from `LAD CE > 1.49` to parent-data held-out CE (§6.6).** Because 19% of LAD validation rows open with the exact boilerplate template that `step-25000` predicts with near-zero CE, successfully undoing P1 *will* raise LAD CE and trigger a false abort. Also noted that `evaluate.py` currently averages answer and pad slots equally, so V1 should split them.
3. **Pad-slot tower boundary (§3.2 Corollary 5, §6.1, §6.2).** `data.py` L187–195 stops `ids` at `p + a`, so `tower_fill` produces no valid hidden states for `region == 1` (EOS pad) slots (36% of blocks). A1 and A2 must exclude `region == 1`.
4. **Composite-loss normalisation, micro-batching, and non-iid weighting (§6.1, §6.2).** Dividing A1 by $N_{\mathcal F} \approx 10$ with $\lambda_F = 1.0$ gives each frontier slot ~30–60× the gradient weight of a regular masked slot (high variance, not "weak"), so initial $\lambda_F$ is lowered to `0.2`. Global batch denominators ($N_{\text{tok}}, N_{\mathcal F}$) must be precomputed before `train.py`'s micro-batch loop (replacing `len(idx)/Bc`). Empty blocks are dropped rather than resampled (resolving §2.3 vs §6.1; resampling at $t = 0.05$ adds a $\approx 1.24\times$ bias), and scalar $\min(1/t, 1/t_{\min})$ is restricted to iid canvases ($w = 1$ on D1 and semi-AR).
5. **Run order & batched V4 references (§6.5, §6.7).** `sanity.py`'s 100 s/prompt AR speed was batch-1 memory-bandwidth-bound on packed experts. Running the batched generation pilot (≤3 CU) + lite baseline (V1–V3, ≈1.5 CU) *first* cuts V4 parent-reference cost from ≈12 CU to ≈1–2 CU and settles A3 before spending 36–47 CU on LAD-only pilots. Pilot (b) is also split into `(b1) B1 only` and `(b2) B1 + D1/semi-AR + A1` so estimator and masking/KD effects remain attributable.
6. **Zero-training-cost sampler check for P2 (§1.6, §4.3 C3, §6.5).** `sampler.py` L38–58 forces fixed `k = per_step(block, K)` commits per step with no confidence threshold and no remasking (despite its docstring). Testing confidence-thresholded dynamic committing ($\tau$ sweep) on `step-25000` costs ~1 CU and should precede Stage 2 certainty forcing (C1).
7. **Implementation details (§5.4, §6.1).** Gate the canvas-only `MASK` embedding delta on the boolean `masked` tensor (and track a boolean mask in `sampler.py` L47 instead of `== MASK_ID`) so literal `"MASK"` tokens are never conflated with masked slots. Size the `k_proj` LoRA ablation at $r = 64\text{–}128$ (5.1M–10.2M params) rather than $r = 256$ given the $\approx 1.4$ stable rank on $q/v$.

---
## 7. Evidence and limits

**Measured this pass** (CPU only, from the checkpoint and the data):
- parameter counts;
- LoRA spectra;
- the layer-0 `MASK` probe;
- LAD template statistics;
- block coverage.

**Read from W&B:** every training, eval, sanity, sample and warning number.

**Inferred and not measured:**
- that the forced-slot bias causes the spikes;
- the tower/canvas cost split and every CU projection;
- that the plateau is LR-limited;
- that A1 and A3 will fix the style collapse;
- that k-LoRA helps right-context use.

**The samples are n = 8, all code.** The behavioural picture outside code (chat, reasoning, long context) is unobserved. Nothing in this document shows that the model is *worse* than the parent on any benchmark, only that it is *different* in style and length, and imperfect at NFE 16.

Some papers cited are recent (2026) preprints, opened as PDFs but not peer-reviewed, notably OPDLM, CrossDLM, JustOPD and T3D. Their reported numbers are their own claims at their own scales, mostly on Qwen- or LLaDA-family models, not on looped MoE parents.

## 8. Research implications

- For frozen-tower block diffusion, **the parent's next-token distribution is an exact denoising target at frontier slots**, and it comes for free from the tower. This gives a principled, unbiased "keep the parent" signal that in-place conversions lack.
- **Data style dominates objective style.** A diffusion conversion trained on a narrow SFT corpus inherits that corpus's templates. Parent-quality claims need parent-referenced metrics (V2, parent-NLL), not masked-CE on the training corpus. The context-tower paper makes the same point: training loss varies by about 0.3 across arms whose HumanEval pass@10 spans 19.60–47.11 [paper].
- **The 1/t ELBO weight interacts badly with any "at least one mask" convention.** This is easy to miss and worth a unit test in any MDLM codebase.

## 9. Open questions

1. How much right context does the step-25,000 model use (V3)? This is the most decision-relevant unknown.
2. Is the adapter's `MASK` dominance present at all layers, or only at the input? (A CPU probe through the stack is feasible but slow on this box.)
3. Does frontier KD alone move style at all, given that it touches about 10 slots per update? Or is A3 necessary?
4. How fast is batched parent generation on the A100 with the looped MoE and the reference convolution kernel?
5. Can CrossDLM's marginal teacher be made memory-feasible through the cached, looped tower, for example by using only the canvas-visible slots' embedding gradients?

## 10. Glossary

- **Anchor:** the last committed token, at position n. It is slot 0 of the canvas, and its canvas key is hidden.
- **Canvas:** the 33-slot input (anchor plus 32 block slots) that the denoiser processes with LoRA on.
- **Frontier slot:** a masked slot with every slot to its left clean and every slot from it rightward masked. Here the parent's next-token distribution is the exact Bayes target.
- **Factorisation error:** the error from committing several slots in one step from independent marginals.
- **NFE:** number of function evaluations (forward passes) per 32-token block.
- **Semi-AR canvas:** a canvas whose masked set is a suffix.
- **Stable rank:** ‖ΔW‖²_F / ‖ΔW‖²₂, a soft count of significant singular directions.
- **Tower:** the parent with adapters off. It runs causally over clean context and exports KV caches and convolution seeds to the canvas.
- **Zero-init path:** an added branch whose contribution is exactly zero at initialisation, so the function is unchanged.

## 11. Sources

### Primary (opened this pass or in earlier passes; PDFs and text in `references/`)

| Short name | arXiv | Used for |
|---|---|---|
| Context tower (MoE) | 2610.02657 | frozen tower against in-place (71.60 vs 6.19); REPR-ALIGN arm; SDTT null; S = 32 → 16 stage; loss vs pass@10 |
| TwoTower | 2606.26493 | adaLN time conditioning; joint AR loss harm; bi-Mamba null; block size; no 1/t |
| OPDLM | 2606.06712 | Eq. 6 causal-prefix KD; Table 4 ablation |
| CrossDLM | 2612.03006 | conditional-marginal teacher; 4.1% overhead; GSM8K 85.8 → 92.5 |
| JustOPD | 2610.17397 | on-policy distillation context |
| REPR-ALIGN (AR → DLM alignment) | 2605.06885 | λ = 10 cosine alignment; up to 4× acceleration |
| REPA | 2410.06940 | representation alignment origin |
| dParallel | 2509.26488 | certainty forcing (T = 0.5, β = 2); 256 → 30 / 24 steps |
| LLaDA 2.0 | 2512.15745 | complementary masking in SFT; CAP confidence loss |
| Efficient-DLM | 2512.14067 | position-dependent masking; right-to-left collapse |
| BD3-LM | 2503.09573 | clipped schedules, variance |
| Dream | 2508.15487 | CART weighting |
| RADD | 2406.03736 | time-independent conditional |
| SDTT | 2410.21035 | step distillation |
| T3D | 2602.12262 | trajectory self-distillation; factorisation error |
| CDLM | 2511.19269 | consistency + distillation, block-causal |
| Di[M]O | 2503.15457 | one-step distillation (context only) |
| Rainbow padding | 2510.03680 | EOS overflow fix |
| LaViDa | 2505.16839 | complementary masks |
| LLaDA 1.5 VRPO | 2505.19223 | antithetic variance reduction |
| Hersche CoDiLA | 2603.20216 | local AR coherence for parallel decoding |
| Hinton KD | 1503.02531 | soft targets |
| SeqKD | 1606.07947 | sequence-level KD |
| GKD | 2306.13649 | on-policy KD |
| SDFT | 2402.13669 | self-distillation fine-tuning, forgetting |
| LoRA Learns Less and Forgets Less | 2405.09673 | rank of full-FT perturbations |
| ControlNet | 2302.05543 | zero convolutions |
| ReZero | 2003.04887 | zero-gated residual |
| LLaMA-Adapter | 2303.16199 | zero-init gating |
| DiT | 2212.09748 | adaLN-Zero |
| Houlsby adapters | 1902.00751 | near-identity adapters |
| DenseNet | 1608.06993 | dense connectivity |
| DenseFormer | 2402.02622 | depth-weighted averaging |
| Hyper-connections | 2409.19606 | learned depth connections |

### Artifacts

- Repo `/workspace/inkling-dlm`: `src/inkling_dlm/*.py`, `configs/a100.yaml`, `outputs/ckpts/step-25000/state.pt`.
- Transformers Inkling 2 modeling code: `references/inkling-2-mini-ar-to-dlm/code/tf-5.24.0/…/modeling_inkling2.py`.
- W&B `gz95rmve` (history 27,048 rows, `output.log`, summary) and `dw912drr` (sanity tables), project `inkling-dlm` on the CoreWeave W&B host.
- Measurements made this pass: `references/inkling-dlm-next-finetune/repo/{param_count,lora_spectrum,mask_dir,lad_style,block_coverage}.txt`.
- Prior design doc: `topics/inkling-2-mini-ar-to-dlm-colab-a100.md`.

### Secondary

None relied on.

### Rejected

- Joint AR loss with tied towers (TwoTower evidence).
- Representation alignment as a main loss (context-tower in-place evidence plus the privileged-target argument).
- More LoRA rank (spectrum evidence).
