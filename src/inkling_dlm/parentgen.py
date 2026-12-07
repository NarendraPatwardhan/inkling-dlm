"""A3: the parent's own answers as training data (SeqKD / SDFT; docs/next-finetune.md §4.1 A3, §6.3, §6.5).

* `ar_generate`: batched greedy decoding by the parent (adapters off), left-padded with an attention mask. On the tiny
  CPU model it reproduces batch-1 decoding token for token (checks/verify_finetune.py).
* `pilot`: the throughput pilot (<= cfg.gen_cu): 512 LAD validation prompts + 512 out-of-domain prompts, max 512 new
  tokens; measures new tokens/s and projects the CU of cfg.gen_rows rows. Go iff the projection <= cfg.gen_go_cu.
  Its rows are kept as the parent-data held-out set (guard G4, V1 on parent data).
* `generate_rows`: the A3 dataset, resumable in shards of `SHARD` rows (each shard uploaded to W&B as it completes).
* `load_mix`: parent rows + an equal-share subset of the LAD selection (cfg.parent_frac), at cfg.maxlen.
Answers are stored as token ids (ending <|end_message|><|content_model_end_sampling|> when the parent finished), so
training sees exactly the parent's tokens."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from . import constants as K
from .checkpoint import guard, rename
from .data import EncodedSet, encode_all, lad_rows, load_training_examples, prompt_text, selection_index

SHARD = 1000
ENDS = (K.EOS_ID, K.END_MSG_ID)


def ood_rows(cfg, n: int, seed: int, tok=None, min_prompt_tokens: int = 0) -> list[dict]:
    """Out-of-domain prompts (Dolly-15k at a pinned revision): instruction + context, no answer."""
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(cfg.ood_repo, "databricks-dolly-15k.jsonl", repo_type="dataset", revision=cfg.ood_revision)
    rows = [json.loads(l) for l in open(p)]
    rows = [{"instruction": r["instruction"], "input": r.get("context") or "", "output": "", "system": None,
             "source": f"dolly:{r.get('category', '')}"} for r in rows]
    order = np.random.default_rng(seed).permutation(len(rows))
    out = []
    for i in order:
        r = rows[int(i)]
        if min_prompt_tokens and len(prompt_ids_of(tok, r)) <= min_prompt_tokens:
            continue
        out.append(r)
        if len(out) == n:
            break
    return out


def prompt_ids_of(tok, r: dict) -> list[int]:
    return tok(prompt_text(r["instruction"], r.get("input"), r.get("system")), add_special_tokens=False)["input_ids"]


@torch.no_grad()
def ar_generate(pm, prompts: list[list[int]], max_new: int, batch: int, on_batch=None) -> list[tuple[list[int], bool]]:
    """Greedy parent continuations (adapters off) for token-id prompts, `batch` at a time, longest first.
    Returns [(answer ids up to and including the first end token, ended)] in input order."""
    lm = pm.base_model.model
    dev = next(pm.parameters()).device
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out: list = [None] * len(prompts)
    for c in range(0, len(order), batch):
        idx = order[c:c + batch]
        L = max(len(prompts[i]) for i in idx)
        ids = torch.tensor([[K.PAD_ID] * (L - len(prompts[i])) + prompts[i] for i in idx], device=dev)
        att = torch.tensor([[0] * (L - len(prompts[i])) + [1] * len(prompts[i]) for i in idx], device=dev)
        t0 = time.time()
        with pm.disable_adapter():
            gen = lm.generate(ids, attention_mask=att, max_new_tokens=max_new, do_sample=False,
                              eos_token_id=list(ENDS), pad_token_id=K.PAD_ID)[:, L:].tolist()
        new = 0
        for i, g in zip(idx, gen):
            stop = next((j for j, t in enumerate(g) if t in ENDS), None)
            a = g if stop is None else g[:stop + 1]
            if stop is not None and a[-1] == K.END_MSG_ID:
                a = a + [K.EOS_ID]                             # training answers end <|end_message|> + EOS
            elif stop is not None and a[-1] == K.EOS_ID and (len(a) < 2 or a[-2] != K.END_MSG_ID):
                a = a[:-1] + [K.END_MSG_ID, K.EOS_ID]
            out[i] = (a, stop is not None)
            new += len(g) if stop is None else stop + 1
        if on_batch is not None:
            on_batch(len(idx), new, time.time() - t0)
    return out


def _rows_out(rows, prompts, res):
    return [{"instruction": r["instruction"], "input": r.get("input") or "", "system": r.get("system"),
             "source": r.get("source", "lad"), "prompt_len": len(p), "answer_ids": a, "ended": e}
            for r, p, (a, e) in zip(rows, prompts, res)]


def write_jsonl(path, rows):
    path = Path(path)
    guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    rename(tmp, path)


def read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in open(path)]


def pilot(cfg, bundle, tracker=None, out=None) -> dict:
    """Throughput pilot: LAD validation prompts at batch cfg.gen_batch, then OOD prompts at 2x that batch (falling back
    to cfg.gen_batch on OOM), stopped at cfg.gen_cu. Returns the measurement and the go/no-go for cfg.gen_rows."""
    tok, pm = bundle.tok, bundle.pm
    lad = [r | {"source": "lad-val"} for r in lad_rows(cfg, "validation", list(range(cfg.gen_lad_prompts)))]
    ood = ood_rows(cfg, cfg.gen_ood_prompts, cfg.seed + 1)
    t_start, rows, stats = time.time(), [], {}
    spent = lambda: (time.time() - t_start) / 3600 * cfg.cu_per_hour

    def part(name, rs, batch):
        st = stats.setdefault(name, {"rows": 0, "new_tokens": 0, "s": 0.0, "batch": batch})
        prompts = [prompt_ids_of(tok, r) for r in rs]
        c = 0
        while c < len(rs):                                   # a cost check every 4 batches
            if spent() >= cfg.gen_cu:
                st["stopped"] = "gen_cu"
                return
            n = st["batch"] * 4

            def on_batch(k, new, sec):
                st["rows"] += k
                st["new_tokens"] += new
                st["s"] += sec
            try:
                res = ar_generate(pm, prompts[c:c + n], cfg.gen_max_new, st["batch"], on_batch)
            except torch.OutOfMemoryError:
                if st["batch"] <= cfg.gen_batch:
                    raise
                torch.cuda.empty_cache()
                st["batch"], st["oom_at"] = cfg.gen_batch, batch
                continue
            rows.extend(_rows_out(rs[c:c + n], prompts[c:c + n], res))
            c += n
            if tracker:
                tracker.log({f"gen/{name}_tokens_per_s": st["new_tokens"] / max(st["s"], 1e-9),
                             "gen/cu_spent": spent(), "gen/rows": len(rows)})

    part("lad", lad, cfg.gen_batch)
    part("ood", ood, 2 * cfg.gen_batch)
    new = sum(s["new_tokens"] for s in stats.values())
    secs = sum(s["s"] for s in stats.values())
    tps = new / max(secs, 1e-9)
    mean_new = new / max(1, sum(s["rows"] for s in stats.values()))
    proj_cu = cfg.gen_rows * mean_new / max(tps, 1e-9) / 3600 * cfg.cu_per_hour
    res = dict(rows=len(rows), new_tokens=new, gen_s=secs, tokens_per_s=tps, mean_new_tokens=mean_new,
               ended_frac=float(np.mean([r["ended"] for r in rows])) if rows else float("nan"),
               projected_cu=proj_cu, go=bool(rows) and proj_cu <= cfg.gen_go_cu, cu_spent=spent(), parts=stats)
    if out:
        write_jsonl(out, rows)
    return res


def generate_rows(cfg, bundle, out_dir, tracker=None, on_shard=None, cu_cap=None) -> dict:
    """The A3 dataset: cfg.gen_rows LAD-selection prompts (a seeded subset; `gen_index` in the manifest), answered by
    the parent. Resumable: finished shards are skipped. Stops (after a shard) once cu_cap is spent."""
    tok, pm = bundle.tok, bundle.pm
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = gen_index(cfg)
    t_start, done = time.time(), 0
    cap = cu_cap if cu_cap is not None else cfg.gen_go_cu
    for s in range(0, len(idx), SHARD):
        path = out_dir / f"shard-{s // SHARD:05d}.jsonl"
        if path.exists():
            done += SHARD
            continue
        spent = (time.time() - t_start) / 3600 * cfg.cu_per_hour
        if spent >= cap:
            return {"complete": False, "rows": done, "cu_spent": spent, "stopped": "cu_cap"}
        rs = [r | {"source": "lad"} for r in lad_rows(cfg, "train", idx[s:s + SHARD])]
        prompts = [prompt_ids_of(tok, r) for r in rs]
        write_jsonl(path, _rows_out(rs, prompts, ar_generate(pm, prompts, cfg.gen_max_new, cfg.gen_batch)))
        done += len(rs)
        if on_shard:
            on_shard(path)
        if tracker:
            tracker.log({"gen/rows": done, "gen/cu_spent": (time.time() - t_start) / 3600 * cfg.cu_per_hour})
    return {"complete": True, "rows": done, "cu_spent": (time.time() - t_start) / 3600 * cfg.cu_per_hour}


def gen_index(cfg) -> np.ndarray:
    """Train-file row indices whose prompts the parent answers (a seeded subset of the BYOD selection)."""
    sel = selection_index()
    pick = np.random.default_rng(cfg.seed + 2).permutation(len(sel))[:cfg.gen_rows]
    return np.sort(sel[pick])


def encode_parent(tok, rows, maxlen: int):
    """(prompt_ids, answer_ids, ended) like data.encode, with the parent's stored answer ids; truncated at maxlen."""
    P = tok([prompt_text(r["instruction"], r.get("input"), r.get("system")) for r in rows], add_special_tokens=False)
    out = []
    for p, r in zip(P["input_ids"], rows):
        a = list(r["answer_ids"])
        ended = bool(r["ended"]) and len(p) + len(a) <= maxlen
        a = a[: max(0, maxlen - len(p))]
        if a:
            out.append((p, a, ended))
    return out


def load_parent(cfg, tok, files) -> EncodedSet:
    rows = [r for f in sorted(files) for r in read_jsonl(f)]
    return EncodedSet.from_examples(encode_parent(tok, rows, cfg.maxlen))


def load_mix(cfg, tok) -> tuple[EncodedSet, dict]:
    """parent rows (cfg.parent_data/shard-*.jsonl) + LAD selection rows not used as parent prompts, in the ratio
    parent_frac : 1 - parent_frac (by rows)."""
    par = load_parent(cfg, tok, Path(cfg.parent_data).glob("shard-*.jsonl"))
    lad, info = load_training_examples(cfg, tok)
    used = set(gen_index(cfg).tolist())
    sel = selection_index()[: len(lad)]
    free = np.array([i for i, s in enumerate(sel) if int(s) not in used])
    n_lad = int(round(len(par) * (1 - cfg.parent_frac) / max(cfg.parent_frac, 1e-9)))
    pick = np.sort(np.random.default_rng(cfg.seed + 3).permutation(free)[:n_lad])
    lad_part = EncodedSet.from_examples([lad[int(i)] for i in pick])
    return EncodedSet.concat([par, lad_part]), info | {"parent_rows": len(par), "lad_rows": len(lad_part)}
