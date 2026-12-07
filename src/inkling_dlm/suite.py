"""Round-2 eval suite (docs/next-finetune.md §6.4), identical for the step-25,000 baseline and every candidate.

* `lite` (V1-V3), teacher-forced on fixed held-out groups:
  V1  masked CE by t in T_GRID and by block index b = 0..7, answer slots and pad slots reported separately
      (evaluate.heldout_ce averages them together);
  V2  frontier KL(parent || model) and top-1 agreement with the parent's argmax, by block, on semi-AR canvases
      (slots >= i masked, i ~ U over the block's answer slots); the parent distribution comes from the tower (exact,
      Proposition 3.2);
  V3  right-context gain dCE_i = CE(i | right masked) - CE(i | right clean), with the left side held fixed (clean for
      t = 0, iid-masked at rate t otherwise), by block and t. Replaces the copy test.
* `v4`: generation on 48 prompts (16 code, 16 general, 16 out-of-domain prompts over 256 tokens) at NFE 32/16/8
  against cached batched parent references: parse rate (code), parent NLL per output token, template rate, length
  ratio, adjacent-duplicate rate, premature-EOS rate, tokens per forward.
* `tau_sweep`: C3 confidence-thresholded committing on the 8 code prompts at NFE 16/8 (0 training CU).
* `wilson`, `paired_bootstrap`, `final_gate`: the statistics and the final gate of §6.4 / §6.6.
Masks and draws are pure functions of fixed seeds, so every checkpoint sees the same canvases."""
from __future__ import annotations

import math
import re
import time
from collections import defaultdict

import numpy as np
import torch

from .constants import MASK_ID, S
from .data import collate, encode, eval_batches
from .evaluate import T_GRID
from .masking import block_index
from .sampler import generate
from .tower import (canvas_ce, canvas_logits, compact_training_states, geometry, head_logits, tower_fill,
                    view_for_batch)

V3_T = (0.0,) + T_GRID
TEMPLATE = "Here is the code"
MAX_B = 8


def tower_with_hidden(pm, b):
    cache, hid = tower_fill(pm, b["ids"], b["attn"], record_past=True, hidden=True)
    k, v, s = compact_training_states(cache, b["rows"], b["anchors"], geometry(pm)["kernel"])
    return k, v, s, hid


def _chunks(n, micro):
    return [torch.arange(c, min(n, c + micro)) for c in range(0, n, micro)]


@torch.no_grad()
def lite(pm, cfg, groups, micro=None) -> dict:
    """V1, V2, V3 on fixed groups (lists of examples). Returns flat metrics (v1/..., v2/..., v3/...)."""
    was = pm.training
    pm.eval()
    dev = next(pm.parameters()).device
    micro = micro or cfg.loopcd_micro
    v1 = defaultdict(lambda: [0.0, 0])          # key -> [sum CE, count]
    v2 = defaultdict(lambda: [0.0, 0, 0])       # key -> [sum KL, agree, count]
    v3 = defaultdict(lambda: [0.0, 0])
    lm = pm.base_model.model
    for gi, ex in enumerate(groups):
        b = collate(ex, 30_000_000 + gi, cfg.seed, dev, cfg.block)
        bidx = torch.tensor(block_index(ex, cfg.block), device=dev).clamp(max=MAX_B - 1)
        k, v, s, hid = tower_with_hidden(pm, b)
        tgt, region, n_ans = b["tgt"], b["region"], b["n_ans"].long()
        Bc = tgt.shape[0]
        anchor = b["canvas"][:, :1]
        # V1: fixed iid masks on the t grid (empty canvases dropped, no forced slot)
        for tt in T_GRID:
            g = torch.Generator().manual_seed(int(tt * 100) + 1000 * gi + 7)
            m = (torch.rand(Bc, S, generator=g) < tt).to(dev)
            canvas = torch.cat([anchor, torch.where(m, MASK_ID, tgt)], 1)
            for idx in _chunks(Bc, micro):
                idx = idx.to(dev)
                mm = m[idx]
                if not mm.any():
                    continue
                ce = canvas_ce(pm, view_for_batch(pm, k, v, s, b, idx), canvas[idx], mm, tgt[idx][mm], masked=mm)
                reg = region[idx][mm]
                blk = bidx[idx][mm.nonzero()[:, 0]]
                for name, sel in (("ans", reg == 0), ("pad", reg == 1)):
                    v1[f"{name}_t{tt:.1f}"][0] += float(ce[sel].sum()); v1[f"{name}_t{tt:.1f}"][1] += int(sel.sum())
                    v1[name][0] += float(ce[sel].sum()); v1[name][1] += int(sel.sum())
                for bb in blk.unique().tolist():
                    sel = (blk == bb) & (reg == 0)
                    v1[f"ans_b{bb}"][0] += float(ce[sel].sum()); v1[f"ans_b{bb}"][1] += int(sel.sum())
        # V2: frontier canvases, two draws per block over the answer slots
        for r in range(2):
            g = torch.Generator().manual_seed(50_000 + 1000 * gi + r)
            i = (torch.rand(Bc, generator=g) * n_ans.cpu().float()).long().to(dev).clamp(max=S - 1)
            m = torch.arange(S, device=dev)[None] >= i[:, None]
            canvas = torch.cat([anchor, torch.where(m, MASK_ID, tgt)], 1)
            for idx in _chunks(Bc, micro):
                idx = idx.to(dev)
                sel = torch.zeros(len(idx), S, dtype=torch.bool, device=dev)
                sel[torch.arange(len(idx), device=dev), i[idx]] = True
                zs = canvas_logits(pm, view_for_batch(pm, k, v, s, b, idx), canvas[idx], sel, masked=m[idx])
                ht = hid[b["rows"][idx], b["anchors"][idx] + i[idx]]
                lt = head_logits(lm, ht).log_softmax(-1)
                ls = zs.log_softmax(-1)
                kl = (lt.exp() * (lt - ls)).sum(-1)
                agree = (zs.argmax(-1) == lt.argmax(-1))
                for j, bb in enumerate(bidx[idx].tolist()):
                    for key in ("all", f"b{bb}"):
                        v2[key][0] += float(kl[j]); v2[key][1] += int(agree[j]); v2[key][2] += 1
        # V3: right-context gain at one slot per block with right context (i <= n_ans - 2)
        g = torch.Generator().manual_seed(70_000 + 1000 * gi)
        ok = n_ans >= 2
        i = (torch.rand(Bc, generator=g) * (n_ans.cpu().float() - 1).clamp(min=1)).long().to(dev)
        for tt in V3_T:
            gl = torch.Generator().manual_seed(int(tt * 100) + 1000 * gi + 90_000)
            left = (torch.rand(Bc, S, generator=gl) < tt).to(dev) & (torch.arange(S, device=dev)[None] < i[:, None])
            at = torch.arange(S, device=dev)[None] == i[:, None]
            right = torch.arange(S, device=dev)[None] > i[:, None]
            ces = {}
            for cond, m in (("rmask", left | at | right), ("rclean", left | at)):
                canvas = torch.cat([anchor, torch.where(m, MASK_ID, tgt)], 1)
                out = []
                for idx in _chunks(Bc, micro):
                    idx = idx.to(dev)
                    out.append(canvas_ce(pm, view_for_batch(pm, k, v, s, b, idx), canvas[idx], at[idx],
                                         tgt[idx][at[idx]], masked=m[idx]))
                ces[cond] = torch.cat(out)
            gain = ces["rmask"] - ces["rclean"]
            for j in range(Bc):
                if not ok[j]:
                    continue
                for key in (f"t{tt:.1f}", f"t{tt:.1f}_b{int(bidx[j])}", "all" if tt == 0.0 else None):
                    if key:
                        v3[key][0] += float(gain[j]); v3[key][1] += 1
    pm.train(was)
    out = {f"v1/ce_{k}": c / n for k, (c, n) in v1.items() if n} | {f"v1/n_{k}": n for k, (c, n) in v1.items()}
    out |= {f"v2/kl_{k}": c / n for k, (c, a, n) in v2.items() if n} | {
        f"v2/agree_{k}": a / n for k, (c, a, n) in v2.items() if n}
    out |= {f"v3/gain_{k}": c / n for k, (c, n) in v3.items() if n}
    return out


def lite_groups(cfg, tok, n=None) -> list:
    """LAD validation groups for lite evals: ended rows with >= 1 block, length-sorted so groups are compact."""
    g = eval_batches(cfg, tok, n or cfg.lite_groups, first=4000, min_blocks=1)
    return g


def parent_groups(cfg, tok, rows, n=None) -> list:
    """Parent-data held-out groups from generated rows (parentgen rows with answer_ids)."""
    from .parentgen import encode_parent
    data = [d for d in encode_parent(tok, rows, cfg.maxlen) if d[2]]
    data.sort(key=lambda d: len(d[0]) + len(d[1]))
    G = cfg.examples_per_update
    groups = [data[i:i + G] for i in range(0, len(data) - G + 1, G)]
    if n and len(groups) > n:
        pick = np.linspace(0, len(groups) - 1, n).round().astype(int)
        groups = [groups[i] for i in pick]
    return groups


# ---------------------------------------------------------------------------------------------------------------
# Generation metrics
# ---------------------------------------------------------------------------------------------------------------
CODE_MORE = [
    "Write a Python function `two_sum(nums, target)` that returns the indices of the two numbers adding up to target.",
    "Write a Python function that reverses the words in a sentence.",
    "Write a Python function `binary_search(xs, x)` that returns the index of x in a sorted list or -1.",
    "Write a Python function that removes duplicates from a list while keeping the original order.",
    "Write a Python class `Queue` implemented with two stacks, with enqueue and dequeue methods.",
    "Write a Python function that validates whether a string of brackets is balanced.",
    "Write a Python function `transpose(m)` that transposes a matrix given as a list of lists.",
    "Write a Python function that computes the greatest common divisor of two integers.",
]
GENERAL = [
    "Explain why the sky is blue to a ten-year-old.",
    "What are three practical tips for improving sleep quality?",
    "Summarise the causes of the French Revolution in a short paragraph.",
    "Write a short, polite email declining a meeting invitation.",
    "What is the difference between weather and climate?",
    "Give me a simple recipe for a vegetarian pasta dinner.",
    "Explain what a hash table is and when to use one.",
    "Write a haiku about autumn leaves.",
    "What should I consider when choosing a laptop for programming?",
    "Explain compound interest with a numerical example.",
    "Translate 'Where is the train station?' into French, Spanish and Italian.",
    "What are the main differences between TCP and UDP?",
    "Give a brief overview of how vaccines train the immune system.",
    "Suggest a name and a one-line pitch for a coffee shop run by robots.",
    "How does a bill become law in the United States?",
    "List the planets of the solar system in order from the Sun with one fact each.",
]


def v4_prompts(cfg, tok) -> list[dict]:
    from .parentgen import ood_rows
    from .sanity import CODE_PROMPTS
    rows = [{"group": "code", "instruction": p, "input": ""} for p in CODE_PROMPTS + CODE_MORE]
    rows += [{"group": "general", "instruction": p, "input": ""} for p in GENERAL]
    rows += [{"group": "ood_long", "instruction": r["instruction"], "input": r["input"]}
             for r in ood_rows(cfg, 16, cfg.seed + 11, tok, min_prompt_tokens=256)]
    return rows


def ids_of(tok, r) -> list[int]:
    return encode(tok, {"instruction": r["instruction"], "input": r.get("input", ""), "output": "", "system": None},
                  100_000)[0]


def parses(text: str) -> bool:
    from .sanity import parses as p
    return p(text)


def dup_rate(text: str) -> float:
    """Adjacent duplicate words (`def def`, `from from`) per adjacent pair."""
    w = re.findall(r"\S+", text)
    return sum(a == b for a, b in zip(w, w[1:])) / max(1, len(w) - 1)


@torch.no_grad()
def parent_nll(pm, prompt, out) -> float:
    """Mean NLL per token of `out` under the parent (one tower pass over prompt + out)."""
    if not out:
        return float("nan")
    dev = next(pm.parameters()).device
    ids = torch.tensor([list(prompt) + list(out)], device=dev)
    _, hid = tower_fill(pm, ids, hidden=True)
    lp = head_logits(pm.base_model.model, hid[0, len(prompt) - 1:-1]).log_softmax(-1)
    return float(-lp.gather(-1, ids[0, len(prompt):, None]).mean())


def references(cfg, bundle, prompts, max_new=None) -> list[dict]:
    """Batched parent references for V4 (cache them: computed once)."""
    from .parentgen import ar_generate
    tok = bundle.tok
    max_new = max_new or cfg.sample_max_blocks * S
    ids = [ids_of(tok, r) for r in prompts]
    t0 = time.time()
    res = ar_generate(bundle.pm, ids, max_new, cfg.gen_batch)
    secs = time.time() - t0
    return [r | {"ar_ids": a, "ar_ended": e, "ar": tok.decode(a, skip_special_tokens=True), "ar_s": secs / len(ids)}
            for r, (a, e) in zip(prompts, res)]


def sample_metrics(pm, tok, r, out, nfe_spent, ref=None) -> dict:
    text = tok.decode(out, skip_special_tokens=True)
    ended = bool(out) and out[-1] in (200006, 200010)
    d = {"text": text, "tokens": len(out), "nfe": nfe_spent, "tokens_per_forward": len(out) / max(1, nfe_spent),
         "template": text.lstrip().startswith(TEMPLATE), "dup": dup_rate(text), "ended": ended}
    if r["group"] == "code":
        d["parses"] = parses(text)
    if ref is not None:
        d["length_ratio"] = len(out) / max(1, len(ref["ar_ids"]))
        d["premature_eos"] = ended and len(out) < 0.5 * len(ref["ar_ids"])
        d["parent_nll"] = parent_nll(pm, ids_of(tok, r), out)
    return d


@torch.no_grad()
def v4(pm, tok, cfg, refs, nfe=(32, 16, 8), tau=None, remask=None) -> dict:
    """Generation metrics per prompt and NFE; refs from `references`. Returns rows and per-(group, NFE) summaries."""
    was = pm.training
    pm.eval()
    rows = []
    for r in refs:
        ids = ids_of(tok, r)
        for k in nfe:
            tr = []
            out = generate(pm, ids, max_blocks=cfg.sample_max_blocks, steps_per_block=k, trace=tr, tau=tau,
                           remask=remask)
            rows.append({"group": r["group"], "prompt": r["instruction"][:200], "nfe_budget": k}
                        | sample_metrics(pm, tok, r, out, len(tr), r))
    pm.train(was)
    return {"rows": rows, "summary": summarise(rows)}


METRICS = ("parses", "template", "premature_eos", "dup", "length_ratio", "parent_nll", "tokens_per_forward")


def summarise(rows) -> dict:
    out = {}
    keys = sorted({(r["group"], r["nfe_budget"]) for r in rows}) + sorted({("all", r["nfe_budget"]) for r in rows})
    for g, k in keys:
        rs = [r for r in rows if r["nfe_budget"] == k and (g == "all" or r["group"] == g)]
        for m in METRICS:
            vals = [r[m] for r in rs if m in r and not (isinstance(r[m], float) and math.isnan(r[m]))]
            if not vals:
                continue
            if isinstance(vals[0], bool):
                lo, hi = wilson(sum(vals), len(vals))
                out[f"{g}/nfe{k}/{m}"] = sum(vals) / len(vals)
                out[f"{g}/nfe{k}/{m}_ci"] = [lo, hi]
            else:
                out[f"{g}/nfe{k}/{m}"] = float(np.mean(vals))
    return out


@torch.no_grad()
def tau_sweep(pm, tok, cfg, prompts=None, cu_left=None) -> list[dict]:
    """C3 on the step-25,000 model: fixed-k (tau None) and each tau in cfg.tau_grid at each NFE in cfg.tau_nfe, on the
    8 code prompts. Stops early when cu_left (CU) is spent."""
    from .sanity import CODE_PROMPTS
    prompts = prompts or CODE_PROMPTS
    was = pm.training
    pm.eval()
    t0, rows = time.time(), []
    for k in cfg.tau_nfe:
        for tau in [None] + list(cfg.tau_grid):
            if cu_left is not None and (time.time() - t0) / 3600 * cfg.cu_per_hour >= cu_left:
                pm.train(was)
                return rows
            per = []
            for p in prompts:
                r = {"group": "code", "instruction": p, "input": ""}
                tr = []
                out = generate(pm, ids_of(tok, r), max_blocks=cfg.sample_max_blocks, steps_per_block=k, trace=tr,
                               tau=tau)
                per.append(sample_metrics(pm, tok, r, out, len(tr)))
            rows.append({"nfe_budget": k, "tau": tau, "parse_rate": float(np.mean([x["parses"] for x in per])),
                         "dup": float(np.mean([x["dup"] for x in per])),
                         "template": float(np.mean([x["template"] for x in per])),
                         "tokens_per_forward": float(np.mean([x["tokens_per_forward"] for x in per])),
                         "nfe_mean": float(np.mean([x["nfe"] for x in per])),
                         "samples": [x["text"] for x in per]})
    pm.train(was)
    return rows


# ---------------------------------------------------------------------------------------------------------------
# Statistics and the final gate
# ---------------------------------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def paired_bootstrap(a, b, n: int = 10_000, seed: int = 0) -> dict:
    """Paired bootstrap over prompts of mean(b - a): mean difference, 95 % interval, P(diff <= 0)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return {"diff": float(d.mean()), "ci": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "p_le_0": float((boots <= 0).mean())}


def final_gate(base: dict, cand: dict, nfe: int = 32) -> dict:
    """§6.6: at NFE 32 on the same prompts, parse rate not below the baseline; duplicate and template rates not above."""
    s0, s1 = base["summary"], cand["summary"]
    k = f"nfe{nfe}"
    checks = {"parse_rate": s1.get(f"code/{k}/parses", 0) >= s0.get(f"code/{k}/parses", 0),
              "dup_rate": s1.get(f"all/{k}/dup", 1) <= s0.get(f"all/{k}/dup", 0),
              "template_rate": s1.get(f"all/{k}/template", 1) <= s0.get(f"all/{k}/template", 0)}
    pb = {}
    for m in ("parses", "dup", "template"):
        pa = [r for r in base["rows"] if r["nfe_budget"] == nfe and m in r]
        pc = [r for r in cand["rows"] if r["nfe_budget"] == nfe and m in r]
        if pa and len(pa) == len(pc):
            pb[m] = paired_bootstrap([float(r[m]) for r in pa], [float(r[m]) for r in pc])
    return {"passed": all(checks.values()), "checks": checks, "bootstrap": pb,
            "note": "48 prompts: rate differences under ~15 points are not resolvable"}
