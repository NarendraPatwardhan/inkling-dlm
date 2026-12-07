#!/usr/bin/env python3
"""Regenerate notebooks/finetune.ipynb: the round-2 fine-tune of docs/next-finetune.md, in its run order (§6.5).
The notebook only drives the package (`python -m inkling_dlm diag | v4 | gen | finetune | pick`); no logic lives in
it. notebooks/inkling_dlm_a100.ipynb (scripts/build_notebook.py) is a separate notebook and is not touched."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md(r"""# Inkling DLM, round 2: fine-tune step-25,000 so it is good in every block and keeps its parent

This notebook carries out the plan in `docs/next-finetune.md` (revised 2026-12-07, §6.9), in the plan's own run order.
It drives the `inkling_dlm` package only. The first run's notebook (`inkling_dlm_a100.ipynb`) and its configs are
unchanged: every round-2 option defaults off in the package and is switched on only by `configs/ft/*.yaml`.

**Why a second round.** The 25,000-update model is a good diffusion base (held-out masked CE 11.43 → 1.441) but it
learned the conditional distribution of the LAD data, not of its parent (P1: every sample opens with LAD's template),
its objective is biased at small $t$ (P6), and blocks $b \ge 4$ were barely trained (P7). The fix is mostly the
*target* and the *estimator*, not capacity (stable rank of the learned update ≈ 1.4).

**Run order and approvals.** Nothing below spends GPU time unless its flag is `True`. Each stage is skipped (and
says so) when its flag is off; the last cell stops the runtime either way.

| Stage | What | Flag | CU (doc §6.7, [infer]) |
|---|---|---|---:|
| 1 | Diagnostics: parent-generation pilot, lite baseline V1–V3, C3 τ sweep on step-25,000 | `DIAG_APPROVED` | ≈5.5 |
| 2 | Full V4 baseline with batched parent references | `BASELINE_APPROVED` | ≈11–12 |
| 3 | A3 parent-regenerated data (only if stage 1 says *go*) | `DATA_APPROVED` | ≤40 |
| 4 | Pilots (a), (b1), (b2), (c), (d) [+ (e)], 1,000 updates each | `PILOTS_APPROVED` | ≈45 (+11.5) |
| 5 | Main stage 1 with the winning arm, 10,000 updates, final gate | `MAIN_APPROVED` | ≈91–138 + evals |

W&B: `narendra-patwardhan-independent/inkling-dlm` (key from the Colab secret `WANDB_API_KEY` or
`/content/wandb.key`, never printed). Every training state is uploaded as a W&B artifact `ckpt-ft-<arm>` (durable
sink); every stage result (diag.json, V4 references, parent-data shards) is uploaded too, so a lost VM loses at most
the stage in progress. The starting state comes from `ckpt-main:step-25000` and is never written to."""),
    code("""# Parameters: every approval flag starts False
REPO = "https://github.com/NarendraPatwardhan/inkling-dlm.git"
COMMIT = "main"                   # pin a commit SHA for a real session
J = "/content/inkling-dlm"
DIAG_APPROVED = False             # stage 1, ~5.5 CU
BASELINE_APPROVED = False         # stage 2, ~11-12 CU
DATA_APPROVED = False             # stage 3, <= 40 CU, and only if stage 1 says go
PILOTS_APPROVED = False           # stage 4, ~45 CU (+11.5 with pilot e)
MAIN_APPROVED = False             # stage 5, <= 130 CU training + evals
PILOT_ARMS = ["a", "b1", "b2", "c", "d"]   # add "e" for complementary masking (+11.5 CU)
FORCE_LAD = False                 # True: run pilots on LAD even if A3 is go (the doc says generate A3 first)
STOP_WHEN_DONE = True             # unassign the runtime in the last cell
"""),
    code("""# Hardware: any A100 (the packed model holds ~19 GB)
import subprocess
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                     capture_output=True, text=True).stdout.strip()
print(gpu)
name, mem = gpu.rsplit(",", 1)
assert "A100" in name and int(mem) > 39_000, f"need an A100 runtime, got {gpu}"
"""),
    code("""# Install the package at the pinned commit, Unsloth's kernels without their pins, causal-conv1d best-effort
import os
if not os.path.exists(J):
    !git clone -q {REPO} {J}
!cd {J} && git fetch -q origin && git checkout -q {COMMIT} && git log -1 --format='%H %s'
!pip install -q -e {J}
import sys; sys.path.insert(0, f"{J}/src")
from inkling_dlm.constants import UNSLOTH
!pip install -q --no-deps {" ".join(f'"{p}"' for p in UNSLOTH)}
!pip install -q packaging ninja && timeout 900 pip install -q --no-build-isolation --no-deps "causal-conv1d>=1.5" || echo "causal-conv1d unavailable: PyTorch reference path"
!python -c "from inkling_dlm.conv import log_conv_path; log_conv_path()"
"""),
    code("""# W&B key -> /content/wandb.key (chmod 600). Never printed.
import pathlib, getpass
key_file = pathlib.Path("/content/wandb.key")
if not key_file.exists():
    key = None
    try:
        from google.colab import userdata
        key = userdata.get("WANDB_API_KEY")
    except Exception:
        pass
    key = key or getpass.getpass("W&B API key (hidden): ")
    key_file.write_text(key.strip()); key_file.chmod(0o600); del key
os.environ["WANDB_KEY_FILE"] = str(key_file)
print("W&B key: available" if key_file.stat().st_size > 0 else "W&B key: MISSING")
"""),
    code("""# Helpers: foreground jobs, detached jobs that survive a dropped connection, and a waiting loop
import json, time
ENV = dict(os.environ, PYTHONUNBUFFERED="1")

def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(["bash", "-c", f"cd {J} && {cmd}"], env=ENV)
    if r.returncode:
        raise RuntimeError(f"exit {r.returncode}: {cmd}")

def detached(cmd, log):
    os.makedirs(os.path.dirname(log), exist_ok=True)
    pathlib.Path(log + ".exit").unlink(missing_ok=True)
    subprocess.Popen(["bash", "-c", f"cd {J} && ({cmd}) >> {log} 2>&1; echo $? > {log}.exit"], env=ENV,
                     start_new_session=True)
    print("launched (detached):", cmd, "->", log, flush=True)

def wait(log, every=600):
    while not os.path.exists(log + ".exit"):
        time.sleep(every)
        print("".join(open(log).readlines()[-5:]), flush=True)
    code = int(open(log + ".exit").read().strip() or 1)
    print(f"finished with exit {code}", flush=True)
    return code

def load(path):
    return json.load(open(path)) if os.path.exists(path) else None

ANY = DIAG_APPROVED or BASELINE_APPROVED or DATA_APPROVED or PILOTS_APPROVED or MAIN_APPROVED
"""),
    md(r"""## Stage 0 — the starting point

The model is one set of weights in two roles. The **tower** is the parent with adapters off: it runs causally over
the clean prompt and answer and exports keys, values and convolution seeds. The **denoiser** is the same weights with
LoRA on (q, v; $r = \alpha = 1024$) plus the forward-distance bias `proj_fwd`, run over a 33-slot canvas (anchor +
32 block slots, bidirectional inside the block). step-25,000 added **214,302,720** trainable parameters (0.822 % of
26.07 B).

Round 2 loads only those trainable tensors and starts a **fresh** AdamW with warm-up 200 and a cosine to 10 % of the
peak, so the run can continue later (§6.1). New zero-init tensors — the canvas-only `MASK` embedding delta
($2{,}304$ parameters) and, in arm (d), a `k_proj` LoRA with $B = 0$ — start at exactly zero, so the function at
update 0 *is* step-25,000; they train at $\eta = 10^{-4}$ because Adam moves a zero-initialised coordinate by about
$\eta$ per step (§5.1)."""),
    code("""# Fetch step-25,000 (W&B ckpt-main:step-25000, sha256-checked) into /content/init/step-25000
if ANY:
    sh("python -c \\"from inkling_dlm.config import load_config; from inkling_dlm.durable import fetch_init; "
       "print(fetch_init(load_config('configs/ft/base.yaml')))\\"")
else:
    print("no stage approved: nothing fetched")
"""),
    md(r"""## Stage 1 — diagnostics on step-25,000 (`DIAG_APPROVED`, ≈5.5 CU)

Three cheap measurements come first, because each one decides how the later CU are spent (§6.5 item 1).

**(i) Batched parent-generation pilot (≤ 3 CU).** The parent (adapters off) answers 512 LAD validation prompts and 512
out-of-domain prompts (Dolly-15k), greedy, at most 512 new tokens, batch 16 then 32. With measured throughput
$\tau_{\text{tok}}$ (new tokens/s) and mean answer length $\bar a$, the projected cost of the A3 dataset is

$$\text{CU}_{50k} = \frac{50{,}000\,\bar a}{\tau_{\text{tok}}}\cdot\frac{8.88}{3600},\qquad \text{go} \iff \text{CU}_{50k} \le 40 .$$

The pilot's rows are kept as the **parent-data held-out set** (V1 on parent data, guard G4).

**(ii) Lite baseline (V1–V3).** All teacher-forced on fixed held-out groups (LAD validation and parent data):

- **V1** masked CE by $t \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$ and by block index $b = 0\ldots7$, answer and pad slots
  reported separately (the first run's eval averaged them).
- **V2** frontier KL. For a semi-AR canvas (slots $< i$ clean, slots $\ge i$ masked) Proposition 3.2 gives the exact
  Bayes target $p^\star_i = p_{\text{AR}}(x_{n+1+i}\mid x_{\le n+i})$, which the tower computes. V2 reports
  $\mathrm{KL}(p_{\text{AR}}\,\|\,p_\theta)$ and top-1 agreement with the parent's argmax, by block.
- **V3** right-context gain $\Delta\mathrm{CE}_i = \mathrm{CE}(i\mid\text{right masked}) - \mathrm{CE}(i\mid\text{right clean})$
  with the left side held fixed (clean, or iid-masked at rate $t$), by block and $t$. It replaces the copy test,
  which cannot measure right-context use (§2.6).

**(iii) C3 τ sweep (≈1 CU, 0 training).** The first run's sampler commits a fixed $k$ slots per pass whatever their
confidence; at NFE 16 that forces two commits per pass and plausibly causes `def def` / `from from`. The opt-in
sampler commits every masked slot with confidence $> \tau$ (at least one, and at least enough to finish inside the
NFE budget). Swept on the 8 code prompts at NFE 16 and 8 against the fixed-$k$ baseline."""),
    code("""GO = None
if DIAG_APPROVED:
    sh("python -m inkling_dlm diag --config configs/ft/diag.yaml --approved")
    d = load("/content/runs/diag/diag.json")
    p = d["pilot"]
    GO = p["go"]
    print(f"pilot: {p['rows']} rows, {p['tokens_per_s']:.0f} new tokens/s, mean {p['mean_new_tokens']:.0f} new tokens; "
          f"50k rows ~{p['projected_cu']:.1f} CU -> {'GO' if GO else 'NO-GO'}")
    for k in ("lad/v1/ce_ans", "lad/v1/ce_pad", "lad/v2/kl_all", "lad/v2/agree_all", "lad/v3/gain_all",
              "parent/v1/ce_ans", "parent/v2/kl_all"):
        if k in d["lite"]:
            print(f"{k:22s} {d['lite'][k]:.4f}")
    for r in d["tau"]:
        print(f"NFE {r['nfe_budget']:2d} tau {str(r['tau']):5s} parse {r['parse_rate']:.2f} dup {r['dup']:.3f} "
              f"tokens/forward {r['tokens_per_forward']:.2f} NFE used {r['nfe_mean']:.1f}")
    print(f"diagnostic session: {d['cu_spent']:.2f} CU")
else:
    d = load("/content/runs/diag/diag.json")
    GO = d["pilot"]["go"] if d else None
    print("stage 1 skipped (DIAG_APPROVED is False)" + (f"; earlier result: go={GO}" if d else ""))
"""),
    md(r"""## Stage 2 — full V4 baseline (`BASELINE_APPROVED`, ≈11–12 CU)

Generation on 48 prompts (16 code, including the first run's 8; 16 general; 16 out-of-domain prompts **over 256
tokens**) at NFE 32, 16 and 8. Metrics: parse rate (code), the parent's NLL per output token, template rate, length
ratio to the parent, adjacent-duplicate rate, premature-EOS rate, tokens per forward; Wilson intervals for rates.
The 48 parent references are generated **batched** once (≈1–2 CU instead of ≈12 at batch 1) and cached in
`refs.json` (uploaded as `v4refs`). With 48 prompts, rate differences below about 15 points are not resolvable."""),
    code("""if BASELINE_APPROVED:
    sh("python -m inkling_dlm v4 --config configs/ft/v4.yaml --approved")
    s = load("/content/runs/v4/v4-step-25000.json")["summary"]
    for k in sorted(s):
        if k.startswith("all/") and not k.endswith("_ci"):
            print(f"{k:32s} {s[k]:.3f}")
else:
    print("stage 2 skipped (BASELINE_APPROVED is False)")
"""),
    md(r"""## Stage 3 — the data decision, A3 (`DATA_APPROVED`, ≤ 40 CU, only on *go*)

Proposition 3.2 is exact *given the prefix*. On LAD every prefix past (block 0, slot 0) already carries LAD's
template, so frontier distillation alone mostly teaches the parent's continuation *of LAD's style*, and the only clean
frontier slot appears on ~1–2 % of block-0 canvases (Corollary 4). Parent-regenerated answers (SeqKD / SDFT) make the
masked CE itself an unbiased estimate of the parent's conditionals for every canvas state, fill blocks $b \ge 4$ and
contexts beyond 256 tokens, and let A1 and B1 agree instead of fight.

- **Go:** generate 50,000 parent answers to LAD-selection prompts (≤ 512 new tokens, resumable shards uploaded as
  `pgen`), then train every pilot on 50 % parent + 50 % LAD rows at `maxlen` 512; rows longer than 256 tokens go
  into updates of 8 examples.
- **No-go:** stay on LAD and over-sample fully masked block-0 canvases (`block0_full = 0.25`, a fraction the doc does
  not fix) so A1 sees the uncontaminated prompt-only frontier more often."""),
    code("""DATA = []                                   # overrides every training stage applies
if GO and DATA_APPROVED:
    detached("python -m inkling_dlm gen --config configs/ft/gen.yaml --approved", "/content/runs/gen/gen.log")
    assert wait("/content/runs/gen/gen.log") == 0, "A3 generation did not complete (it resumes when re-run)"
if GO and os.path.exists("/content/runs/gen/data/manifest.json") and load("/content/runs/gen/data/manifest.json")["complete"]:
    DATA = ["data_mix=parent", "parent_data=/content/runs/gen/data", "maxlen=512"]
elif GO and not FORCE_LAD:
    print("A3 is go but its data is not generated: pilots will refuse to start (set DATA_APPROVED or FORCE_LAD)")
    DATA = None
else:
    DATA = ["block0_full=0.25"]
print("training data overrides:", DATA)
"""),
    md(r"""## Stage 4 — pilots (`PILOTS_APPROVED`, ≈45 CU; 1,000 updates each from step-25,000)

Each arm is its own config file in `configs/ft/`. For one canvas (block $b$, mask $M$, answer-only frontier set
$\mathcal F$, teacher top-64 distribution $q_i$ from the tower):

$$
\mathcal L = \frac{1}{N_{\text{tok}}}\sum_{\text{blocks}}\sum_{i\in M\setminus\mathcal F}\rho_i\,w_b\,\mathrm{CE}_i
\;+\;\lambda_F\,\frac{1}{\max(1,N_{\mathcal F})}\sum_{i\in\mathcal F}\mathrm{KL}_{\text{top-}k}(q_i\,\|\,p_{\theta,i})
\;+\;\lambda_P\,\frac{1}{\max(1,N_{M,\text{ans}})}\sum_{i\in(M\setminus\mathcal F)\cap\text{ans}}\mathrm{KL}_{\text{top-}k}(q_i\,\|\,p_{\theta,i})
$$

- **B1:** $t\sim\mathcal U[0.05,1]$; no forced slot — empty canvases are **dropped** (resampling would still add a
  ≈1.24× bias at $t = 0.05$, since $(0.95)^{32}\approx 0.194$); $w_b = \min(1/t, 1/t_{\min})$ on iid canvases and
  $w_b = 1$ on position-dependent and semi-AR canvases, where a scalar $1/t$ is not an ELBO weight;
  $\rho_i = 1$ on answer slots, $0.25$ on EOS pad slots; $N_{\text{tok}}, N_{\mathcal F}, N_{M,\text{ans}}$ are
  counted over the **whole update before the micro-batch loop**.
- **D1 / semi-AR:** canvas modes iid 40 % / position-dependent 35 % ($p_i \propto e^{\beta(1-t)i}$, mean $t$,
  $\beta = \ln 2/(0.1\cdot32) = 0.217$) / semi-AR suffix 25 % ($i\sim\mathcal U\{0..31\}$).
- **A1:** exact frontier KD, answer slots only (pad slots have no tower state: `tower_fill` stops at $p+a$),
  $\lambda_F = 0.2$ (at $\lambda_F = 1$ each of the ≈10 frontier slots would get 30–60× a regular slot's gradient);
  its own gradient norm is logged every 50 updates. **A2** ($\lambda_P = 0.2$) only in arm (c).

| Arm | File | Change |
|---|---|---|
| (a) control | `a.yaml` | first run's loss and canvases, fresh LR (is the plateau the LR? P4) |
| (b1) estimator | `b1.yaml` | B1 + `MASK` embedding |
| (b2) main | `b2.yaml` | B1 + D1 / semi-AR + A1 + `MASK` embedding |
| (c) | `c.yaml` | (b2) + A2 |
| (d) | `d.yaml` | (b2) + `k_proj` LoRA, $r = 64$ (5.1 M parameters) |
| (e) optional | `e.yaml` | (b2) + B2 complementary masks on 50 % of canvases |

**Guards** (lite evals every 500 updates, Watch every update): G1 loss EMA > 2× best for 50 updates; G2 EMA not
below 0.99× the new run's first-200 mean by update 1,500; G3 frontier KL > 1.1× its best twice, or not below
step-25,000's by update 1,000; G4 parent-data CE > best + 0.05 twice (LAD CE is monitor-only: undoing the template
*will* raise it); G5 V3 gain < 0.8× step-25,000's; G6 > 5 % grad spikes in 500 updates → halve LR once, then abort;
G7 12 CU per pilot. Each abort saves a state first.

**Pick** by V2 first (parent retention), then V1 per block (on parent data when A3 is active), with V3 as a guard;
A2 is kept only if V3 does not drop. If the control (a) matches the winner on V2, the gain was the LR, not the loss
(§6.8)."""),
    code("""if PILOTS_APPROVED:
    assert os.path.exists("/content/runs/diag/diag.json"), "run stage 1 first: the guards compare against its baseline"
    assert DATA is not None, "A3 is go but its data is missing (stage 3), or set FORCE_LAD = True"
    over = " ".join(DATA)
    cmds = [f"python -m inkling_dlm finetune --config configs/ft/{a}.yaml --approved {over}" for a in PILOT_ARMS]
    pa = "--parent-active" if "data_mix=parent" in DATA else ""
    detached(" ; ".join(cmds) + f" ; python -m inkling_dlm pick --pilots /content/runs {pa}", "/content/runs/pilots.log")
    wait("/content/runs/pilots.log")
if os.path.exists("/content/runs/pick.json"):
    print(json.dumps(load("/content/runs/pick.json"), indent=1))
elif not PILOTS_APPROVED:
    print("stage 4 skipped (PILOTS_APPROVED is False)")
"""),
    md(r"""## Stage 5 — main stage 1 (`MAIN_APPROVED`, 10,000 updates, G7 = 130 CU)

The winning arm's file plus `configs/ft/main.yaml` (10,000 updates, lite evals every 500, 130 CU cap), on the same
data as the pilots. At the end, a full V4 of the final state against the stage-2 baseline and the **final gate**: at
NFE 32 on the same prompts, the parse rate not below the baseline and the duplicate and template rates not above it
(with a paired bootstrap over prompts). Stage 2 (C1 certainty forcing) is a separate decision: only if the τ sweep
left meaningful P2 errors and V2 shows the target is fixed."""),
    code("""if MAIN_APPROVED:
    win = (load("/content/runs/pick.json") or {}).get("winner")
    assert win, "no pilot winner (stage 4)"
    assert DATA is not None, "A3 is go but its data is missing (stage 3), or set FORCE_LAD = True"
    detached(f"python -m inkling_dlm finetune --config configs/ft/{win}.yaml --config configs/ft/main.yaml --approved "
             + " ".join(DATA), "/content/runs/ft-main/main.log")
    assert wait("/content/runs/ft-main/main.log") == 0, "main run stopped early (see its log; it resumes when re-run)"
    import glob
    last = sorted(p for p in glob.glob("/content/runs/ft-main/state-*") if not p.endswith(".partial"))[-1]
    sh(f"python -m inkling_dlm v4 --config configs/ft/v4.yaml --approved --state {last} "
       "--baseline /content/runs/v4/v4-step-25000.json")
    print(json.dumps(load(f"/content/runs/v4/v4-{os.path.basename(last)}.json").get("gate"), indent=1))
else:
    print("stage 5 skipped (MAIN_APPROVED is False)")
"""),
    md("## Stop the runtime\n\nEverything above is in W&B (runs, tables, artifacts). A paid GPU is never left idle."),
    code("""if STOP_WHEN_DONE:
    from google.colab import runtime
    runtime.unassign()
"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []},
    "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}})
for i, c in enumerate(nb.cells):
    c.id = f"cell-{i:02d}"                          # deterministic ids: regeneration is byte-identical
out = Path(__file__).resolve().parents[1] / "notebooks" / "finetune.ipynb"
nbf.write(nb, out)
print("wrote", out)
