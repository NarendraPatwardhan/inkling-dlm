# History and intent

**Date:** 2026-12-07 (Europe/Rome, UTC+1)  
**Sibling:** the plan for the next fine-tune is [next-finetune.md](next-finetune.md). This file is the account of the work so far and why it was done. It does not replace the runbook or the design derivations.

Numbers below are taken from the repository, from the training and sanity logs, from the measured checkpoint, or from the audit in `docs/next-finetune.md` (itself read from those artifacts and from W&B history). Figures that could not be verified are omitted rather than guessed.

## Intent

The project is an industrial reproduction of BYOD (arXiv 2610.41574): take a well-trained autoregressive language model and convert it into a block-diffusion model, at the lowest cost and wall time that still fit on one Colab A100.

The parent is Thinking Machines' **Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini`, revision `b85c3cfa615fc413cc9af3379f491b963f3b586a`), a looped mixture-of-experts model. The original aim, set in late November 2026, was the conversion itself plus sanity checks, not a general benchmark suite. The Git repository is public (`NarendraPatwardhan/inkling-dlm`). Every run is tracked on Weights & Biases (entity `narendra-patwardhan-independent`, project `inkling-dlm`, host `https://api.forge.coreweave.com`). Main training starts only with the owner's approval.

The first training run is now finished. It produced a working diffusion base, not yet a model that matches the parent across blocks and in style. The owner's judgment on 2026-12-07 was that the diffusion machinery is in place and that the next work is to fine-tune from the step-25,000 checkpoint so the model "performs good across blocks and maintains quality of its parent." That programme is in [next-finetune.md](next-finetune.md).

## How the parent became a diffusion model

One set of weights is used in two roles.

- **Tower.** The parent with LoRA off. It runs causally over the clean prompt and over already committed blocks, and exports its keys, values and short-convolution seeds. Those states are read-only.
- **Denoiser.** The same weights with LoRA on (`r = α = 1024` on `self_attn.(q_proj|v_proj).linear`) and a learned forward-distance copy of the position bias (`proj_fwd`, trained at learning rate \(10^{-4}\)). It runs on a 33-slot canvas: one anchor plus a block of \(S = 32\) tokens.

Attention is bidirectional only inside the current block. There is no right context beyond that block, so generation is semi-autoregressive with block size 32. `MASK` is ordinary vocabulary token 147742. There is no time-conditioning input. With a causal canvas mask and LoRA off, the canvas reproduces the parent's logits (gate G-exact).

Generation is block-wise: each block is filled in \(K\) forward passes (32 or 16 in the sanity sampler) by committing the most confident still-masked slots; there is no remasking. A finished block is committed to the tower with adapters off.

The routed experts stay in the checkpoint's packed NVFP4 (layers 0–19) and MXFP8 (layers 20–23) bytes, 15.67 GB, and are decoded per layer by Unsloth's kernels. Embeddings, attention, routers and the rest remain BF16/FP32 (3.22 GB). The resident packed model is about 18.9 GB, which is what makes a 40 GB A100 enough. Re-quantising to a second 4-bit code was rejected, because that would have moved every tower state off the parent.

## Size of what was added

Counts are from the checkpoint tensor shapes and from a meta-device instantiation of the parent config ([next-finetune.md](next-finetune.md) §1.7).

| Part | Parameters |
|---|---:|
| LoRA \(q\) | 132,120,576 |
| LoRA \(v\) | 81,788,928 |
| `proj_fwd` | 393,216 |
| **Total trainable** | **214,302,720** |

That is 0.822% of the parent's 26,068,156,416 parameters. On disk, `state.pt` is 2,571,770,603 bytes (2.57 GB), because it stores the FP32 trainables plus the two Adam moments. The learned LoRA updates have stable rank about 1.4, so capacity is not the limit; the dominant input direction at layer 0 is the `MASK` embedding.

## Data and loss

Training data is the exact 399,998-row BYOD selection of `Ruurd/LAD-training-1m-256`, pinned at revision `6041513b684d6ca627879ffdb547b8629bb8b8de`. Rows are tokenised with Inkling's own tokenizer and chat template (`reasoning_effort=0`); `checks/verify_template.py` checks that the handwritten wrapper in `data.py` matches `apply_chat_template` on text and ids.

The scheduled recipe is 25,000 updates of 16 examples, one pass over those rows, `maxlen` 256. For each 32-token block, \(t \sim U[10^{-3}, 1]\) and slots are masked i.i.d. Bernoulli(\(t\)), with one slot forced masked if the draw is empty. The objective is masked cross-entropy divided by \(t\), then weighted \(0.9\) on the answer region and \(0.1\) on the EOS pad, normalised per region. Only full blocks from truncated rows contribute.

## Timeline

Times are Europe/Rome (UTC+1). The published `git` history on `main` begins at `4e820dd` (2026-12-03), which imported the package; earlier design work and the first gate attempt are recorded in the Colab ledger and in the decisions below, not in that log.

| When | What |
|---|---|
| 2026-11-21 | Intent fixed: a BYOD-style conversion of a strong autoregressive parent, on one Colab A100, minimising cost and time. |
| 2026-11-22 | Public repository; implement the design guide; local checks, then A100 gates, then main training only with approval; W&B on every run. |
| 2026-11-23 | Standing rule: once a training-class GPU is assigned, do not unassign it without permission. First recorded A100 session (`NVIDIA A100-SXM4-40GB`) ran gates at 22:36 and was stopped at 22:40. |
| 2026-11-24 | After Unsloth published official Inkling 2 Mini fine-tuning support, the pipeline was to be rebuilt on those materials so the 40 GB card is used efficiently, without a second quantisation of the experts. |
| 2026-11-25 | LoopCD (arXiv 2610.02185) approved for the sampler, off by default, to be swept after training. Automatic A100 retries were revoked the same day: further cards only on request. |
| 2026-11-26 | Colab RTX PRO 6000 (96 GB) approved as acceptable alongside the 40 GB A100; that day's GPU attempts were then stopped. |
| 2026-12-01 | Retry until an A100 is assigned (40 GB or 80 GB accepted). |
| 2026-12-04 | W&B account is on the Free plan (5 GB artifact storage). An 80-update overfit job was launched at 22:02 on an A100. A box-side keepalive freeze at 22:31 was followed by Colab reclaiming the A100 at 22:53, mid-run; durable W&B states and a box keepalive were the response. |
| 2026-12-05 | Chat-template equality check landed (`5333467`). Durable states: a full checkpoint at update 0 must upload and download back before the first step, then a full resumable state every 250 updates; only the latest ~2.57 GB state is kept on W&B. Main training launched at 14:59 (`vm_main.sh`, `cu_limit=220`) after gates, on `NVIDIA A100-SXM4-40GB`. |
| 2026-12-06 | Training left the GPU shortly after the step-21,500 save (see below). The snapshot was kept (until its deletion on 2026-12-07, below). The owner accepted whatever CU total was needed to finish. Disk-cache guards and `cu_limit` 235 landed in `d4c471b`. A new A100 was assigned at 21:30; the run resumed at 21:44 from `ckpt-main:latest`. |
| 2026-12-07 | Update 25,000 completed; held-out eval `ce 1.4410`, `top1 0.6756`; `extra.cu_spent` 215.7. Sanity run `dw912drr` logged its tables and then crashed. The VM was stopped at 02:11–02:12. The next-fine-tune audit was written and committed as `docs/next-finetune.md` (`77bc26f`). |

## The first training run

- **Hardware:** Colab `NVIDIA A100-SXM4-40GB`. Config: `configs/a100.yaml` (25,000 updates, 16 examples, LoRA learning rate \(10^{-5}\), `proj_fwd` \(10^{-4}\), warmup 100, gradient clip 0.5, seed 42, `save_every` 250).
- **W&B:** training run `gz95rmve` (name `train-main-1c7e9fc` at the end); sanity run `dw912drr`.
- **Checkpoints:** final `outputs/ckpts/step-25000/state.pt`. The last snapshot from the interrupted first segment, `outputs/keep/step-21500/state.pt`, was kept until 2026-12-07, when the owner had it deleted along with the local step-24000–24750 states; step-25000 is the only state left, locally and as W&B `ckpt-main:step-25000`.

Held-out masked-token CE (no \(1/t\) weighting) on the fixed \(t\) grid, from the in-training evals:

| update | CE | top-1 |
|---:|---:|---:|
| 0 (parent as denoiser) | 11.433 | 0.068 |
| 1,000 | 2.006 | 0.563 |
| 5,000 | 1.648 | 0.634 |
| 10,000 | 1.521 | 0.660 |
| 15,000 | 1.476 | 0.672 |
| 20,000 | 1.445 | 0.677 |
| 25,000 | 1.441 | 0.676 |

The independent sanity pass agrees: parent-as-denoiser overall CE 11.45 versus 1.456 trained. Few-step samples parse 6/8 at 32 NFE and 4/8 at 16 NFE.

Throughput, from W&B: median 2.89 s/update, mean 3.34 s; 23.2 h total; blocks per update median 34, mean 42.1; peak memory 31.7 GB; **215.7 CU** for the 25,000 updates. Late training loss is noisy (window mean 0.98 at 24k; per-update p10/median/p90 of 0.58/0.94/1.36). The cosine learning rate falls below about \(2 \times 10^{-6}\) near the plateau after roughly 17,000 updates; the artifacts do not separate a decayed step size from a model-capacity limit. The gradient norm was above the 0.5 clip on 99.996% of updates, so training ran as normalised gradient descent throughout.

The run's logs report `causal_conv1d_fn` falling back to a reference PyTorch implementation, so the main run used the reference path. The package is now installed best-effort by `colab_ctl.py push` and the notebook, and every job logs which path is active (`src/inkling_dlm/conv.py`); the speed-up is not measured.

## Incidents and fixes

**Lost VM on 2026-12-04.** The box keepalive froze at 22:31 and Colab reclaimed the A100 at 22:53. The response was durable W&B artifacts, a heartbeat inside the kernel, and a box-side keepalive. Google Drive was not used: its mount needs a browser consent click, which a detached VM cannot give.

**Interruption after step 21,500, 2026-12-06.** `state.pt` for step 21,500 has mtime 12:00. The box keepalive still saw 31,710 MiB of GPU memory at 12:09, then 0 MiB from 12:15; the session itself disappeared at 14:46. The keepalive log does not record the process's own traceback, so the root cause of that exit is not asserted here. The same day, `d4c471b` stopped caching W&B artifacts on the VM disk, began wiping them after each committed upload, and refused to save a state with under 10 GB free; `cu_limit` was raised from 220 to 235. Resume attempts started at 15:01 and obtained a new A100 at 21:30.

**Kept snapshot.** After the resume, the loss EMA looked much higher than the pre-interruption EMA of 0.93, because the Watch state is not stored in the checkpoint (loss EMA, warning counters, gradient-norm window and related monitors reset). The owner asked that the last snapshot not be deleted. `outputs/keep/step-21500/state.pt` was hard-linked and protected from prune; on 2026-12-07 the owner asked for it to be deleted, and it was.

**Watch state and sanity crash.** Until the code change below, only `loss_ref`, `cu_spent` and `wandb_id` were saved in `extra`. After the resume at 21,500 the warning counters restart (232 loss spikes and 15 gradient spikes in the last 3,500 updates, against 1,255 and 107 before). The sanity run `dw912drr` reached W&B state `crashed` after 1,835 s, having already logged its tables. Cause, from `outputs/colab/finish.log`: `colab_ctl.py wait` raised `TimeoutExpired` on a status poll at 02:11:57, and its `finally` stopped the session, killing the sanity process, by its timing during the LoopCD sweep (no `loopcd/*` was logged, `sanity.json` is written last, and the tracker was never finished). No traceback from the sanity process itself was captured, so this is inferred from that log, the W&B keys and the timing. Fixed on 2026-12-07: `wait` retries failed polls and stops only a finished job, `sanity.json` is written before the sweep, and a failed sanity job marks its W&B run failed. The Watch state is now saved in `extra["watch"]` and restored on resume; `step-25000` predates it and resumes with fresh guards.

## Evaluation findings

The step-25,000 model is a good diffusion base and is not yet a faithful diffusion version of its parent. The audit in [next-finetune.md](next-finetune.md) §2, from artifacts only (no new GPU work), found:

- **Style collapse onto the LAD template.** Every one of the eight logged samples opens with "Here is the code…" and stops at the closing fence. In the training data, 18.9% of all rows and 99.5% of code-fenced rows open with that template.
- **Few-step factorisation errors.** At 16 steps per block the samples repeat and drop tokens (parse rate 4/8).
- **A biased, heavy-tailed loss.** The \(1/t\) weight together with the forced masked slot puts about 10% of the expected loss weight on the 3% of blocks with \(t < 1/32\). Logged spikes after the resume run up to 5.2× the EMA.
- **Later blocks are under-trained.** Only 10.1% of training blocks have block index \(\ge 4\) (answer tokens past 128); 0.4% have index \(\ge 6\). Nothing in the training set is longer than 256 tokens.
- **The copy test does not measure right-context use.** An earlier claim that the model barely uses right context is withdrawn (next section).
- **Bookkeeping.** The Watch state was not checkpointed (now it is, as above).

## Retracted claim

The bidirectional copy test used in sanity (clue versus no clue) cannot measure whether the denoiser uses tokens to the right of a masked slot. The earlier statement that the model "barely uses context on both sides" was an over-reading of that test and is withdrawn. Right-context use of the step-25,000 model is currently unknown. A replacement metric (right-context gain) is specified in [next-finetune.md](next-finetune.md) §2.6 and has not been run yet.

## Where things live

| What | Where |
|---|---|
| Implementation | `src/inkling_dlm/`, `configs/a100.yaml` |
| A100 procedure | [RUNBOOK.md](RUNBOOK.md) |
| Next fine-tune | [next-finetune.md](next-finetune.md) |
| Round-2 notebook and configs | `notebooks/finetune.ipynb`, `configs/ft/` (not yet run on GPU) |
| Final checkpoint | `outputs/ckpts/step-25000/state.pt` (not in git) |
| Earlier snapshot | `outputs/keep/step-21500/state.pt`, deleted on 2026-12-07 at the owner's request |
| Training / sanity W&B runs | `gz95rmve`, `dw912drr` |
| Out-of-domain long-form notebook | `notebooks/keep.ipynb` (not yet run on GPU) |
| Design guide (outside this repository) | *Inkling 2 Mini: AR → diffusion on a Colab A100* |

## What comes next

Fine-tune further from `step-25000`, with the composite objective and evals in [next-finetune.md](next-finetune.md): distillation from the frozen tower at frontier positions, a less biased masking estimator, mixed masking patterns, and, later, sequence-level distillation from the parent's own answers. Zero-init extra residuals are discussed there; zero init is the right start, but a DenseNet-style path is not the first architectural change to make.

No training or GPU eval starts without the owner's go. Applied on 2026-12-07 so the code matches how the run was done: `RunConfig` defaults equal `configs/a100.yaml`, the gates config uses the same 235 CU cap, the Watch state is checkpointed, the `causal_conv1d` path is installed best-effort and logged, `colab_ctl.py wait`/`pull` and the sanity job are hardened, and `notebooks/keep.ipynb` uses 8.88 CU/h. The changes proposed for the next stage (new masking, teacher logits, combined loss, new evals, thresholded sampler, batched parent generation) were implemented on 2026-12-07 as opt-in options driven by `notebooks/finetune.ipynb` and `configs/ft/`; they are verified on CPU only and no stage has run on a GPU. The out-of-domain notebook `notebooks/keep.ipynb` is likewise waiting on approval, at a cap of 8 CU on a uniquely named session.

## Sources and limits

- Repository at commit `77bc26f` and the configs, package, runbook and checks in it.
- Colab ledger `outputs/colab/ledger.jsonl` and keepalive `outputs/colab/keepalive.log` (session assign, launch, stop, and GPU-memory samples).
- Training log lines for update 25,000 and the final eval; checkpoint file size and mtime of `outputs/keep/step-21500/state.pt` (read before its deletion on 2026-12-07).
- [next-finetune.md](next-finetune.md), which cites W&B history for `gz95rmve` and `dw912drr` and measurements from the checkpoint tensors.
- The design and approval record summarised above (intent, LoopCD, GPU policy, durable checkpoints, the kept snapshot).

Not claimed here, because they were not verified from those sources: the exact cause of the 2026-12-06 process exit; numerical results of the 80-update overfit; whether a GGUF export of this adapter would run on a T4; and any CU total beyond the 215.7 spent on the 25,000 updates themselves.
