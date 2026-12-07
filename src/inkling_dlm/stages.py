"""Round-2 stages driven by notebooks/finetune.ipynb (docs/next-finetune.md §6.5): every stage writes its result
JSON in its run_dir and uploads it to W&B, so a lost VM loses at most the stage in progress.

* `diag`  (~5.5 CU): batched parent-generation throughput pilot (A3 go/no-go; its rows are the parent-data held-out
  set), lite baseline of step-25000 (V1-V3 on LAD and parent held-out), C3 tau sweep on step-25000.
* `v4`    full V4 of a state (step-25000 by default) against batched, cached parent references; with a baseline
  v4.json, also the final gate.
* `gen`   the A3 dataset (go only), resumable in shards.
* `pick`  the pilot winner (V2 first, then V1 per block, V3 as a guard; A2 kept only if V3 does not drop)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .checkpoint import completed_states, guard, load_weights, rename
from .durable import keep_dir, keep_files


def _save(path: Path, d: dict):
    guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(d, indent=1, default=str))
    rename(tmp, path)


def _load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _upload(tracker, name, files, wait=True):
    if tracker is None or tracker.run.settings.mode == "offline" or not files:
        return
    from .durable import put
    a = put(tracker, name, [f for f in files if Path(f).exists()])
    if wait:
        a.wait(timeout=1800)


def _keep(cfg, subdir, *files):
    keep_files(subdir, [f for f in files if f is not None], cfg)


def _start(cfg, bundle):
    from .durable import fetch_init
    p = fetch_init(cfg)
    if p is None:
        if cfg.tiny:
            return None
        raise SystemExit("init_from is required (the step-25000 state)")
    return load_weights(bundle.pm, p, bundle.new)


def run_diag(cfg, bundle, tracker) -> dict:
    """Resumable: a stage already present in diag.json is not repeated."""
    from .finetune import run_lite
    from .parentgen import pilot, read_jsonl
    from .suite import lite_groups, parent_groups, tau_sweep
    out_dir = Path(cfg.run_dir)
    path, pj = out_dir / "diag.json", out_dir / "pilot.jsonl"
    d = _load(path)
    t0, cu0 = time.time(), float(d.get("cu_spent", 0.0))
    spent = lambda: cu0 + (time.time() - t0) / 3600 * cfg.cu_per_hour
    if "pilot" not in d:
        print("[diag] batched parent-generation pilot", flush=True)
        d["pilot"] = pilot(cfg, bundle, tracker, out=pj)
        d["cu_spent"] = spent()
        _save(path, d)
        _upload(tracker, "diag", [path, pj])
        p = d["pilot"]
        print(f"[diag] pilot: {p['rows']} rows, {p['tokens_per_s']:.0f} new tokens/s, mean {p['mean_new_tokens']:.0f} "
              f"new tokens -> {cfg.gen_rows} rows ~{p['projected_cu']:.1f} CU: {'GO' if p['go'] else 'NO-GO'}",
              flush=True)
    init = _start(cfg, bundle)
    d["state"] = (init or {}).get("path")
    if "lite" not in d:
        print("[diag] lite baseline (V1-V3)", flush=True)
        sets = {"lad": lite_groups(cfg, bundle.tok)}
        if pj.exists():
            g = parent_groups(cfg, bundle.tok, read_jsonl(pj), cfg.lite_groups)
            if g:
                sets["parent"] = g
        d["lite"] = run_lite(bundle.pm, cfg, sets)
        d["cu_spent"] = spent()
        _save(path, d)
        _upload(tracker, "diag", [path, pj])
        if tracker:
            tracker.summary({f"diag/{k}": v for k, v in d["lite"].items()})
    if "tau" not in d:
        print("[diag] C3 tau sweep", flush=True)
        d["tau"] = tau_sweep(bundle.pm, bundle.tok, cfg, cu_left=max(0.0, cfg.cu_limit - spent()))
        d["cu_spent"] = spent()
        _save(path, d)
        _upload(tracker, "diag", [path, pj])
        if tracker:
            tracker.table("diag/tau", ["nfe_budget", "tau", "parse_rate", "dup", "template", "tokens_per_forward",
                                       "nfe_mean"], [[r[c] if c != "tau" else str(r[c]) for c in
                                                      ("nfe_budget", "tau", "parse_rate", "dup", "template",
                                                       "tokens_per_forward", "nfe_mean")] for r in d["tau"]])
    if tracker:
        tracker.summary({"diag/cu_spent": d["cu_spent"], "diag/gen_go": d["pilot"]["go"],
                         "diag/gen_projected_cu": d["pilot"]["projected_cu"]})
    _keep(cfg, "diag", path, pj)
    return d


def run_v4(cfg, bundle, tracker, state=None, baseline=None) -> dict:
    """V4 on `state` (a state directory; default cfg.init_from, i.e. step-25000). References are generated once
    (batched) into refs.json next to the result and reused."""
    from .checkpoint import load_state
    from .suite import final_gate, references, v4, v4_prompts
    from .durable import ensure
    out_dir = Path(cfg.run_dir)
    refs_path = out_dir / "refs.json"
    kept_refs = keep_dir(cfg) / "v4" / "refs.json"
    if not refs_path.exists() and kept_refs.exists():
        refs_path = kept_refs
    if not cfg.tiny:
        ensure(cfg, refs_path, "v4refs:latest")
        if baseline:
            ensure(cfg, baseline, f"{Path(baseline).stem}:latest")
        if not Path(baseline or "").exists() and baseline:
            kb = keep_dir(cfg) / "v4" / Path(baseline).name
            if kb.exists():
                baseline = kb
    refs = _load(refs_path).get("refs")
    if refs is None:
        print("[v4] batched parent references", flush=True)
        refs = references(cfg, bundle, v4_prompts(cfg, bundle.tok))
        _save(refs_path, {"refs": refs})
        _upload(tracker, "v4refs", [refs_path])
    if state:
        st = Path(state)
        if st.is_file() or (st / "weights.pt").exists():
            load_weights(bundle.pm, st)
            tag = st.stem if st.is_file() else st.name
        else:
            load_state(cfg, bundle.pm, path=state)
            tag = st.name
    else:
        tag = Path((_start(cfg, bundle) or {}).get("path") or "init").name
    res = v4(bundle.pm, bundle.tok, cfg, refs, tau=cfg.sampler_tau, remask=cfg.sampler_remask)
    res["state"] = tag
    if baseline and Path(baseline).exists():
        res["gate"] = final_gate(json.loads(Path(baseline).read_text()), res)
        print(f"[v4] final gate: {'PASS' if res['gate']['passed'] else 'FAIL'} {res['gate']['checks']}", flush=True)
    path = out_dir / f"v4-{tag}.json"
    _save(path, res)
    _upload(tracker, f"v4-{tag}", [path])
    if tracker:
        tracker.summary({f"v4/{k}": v for k, v in res["summary"].items() if not isinstance(v, list)})
    _keep(cfg, "v4", refs_path, path, Path(baseline) if baseline else None)
    return res


def run_gen(cfg, bundle, tracker) -> dict:
    """The A3 dataset into cfg.parent_data, resuming from local shards or from the W&B artifact `pgen`."""
    from .parentgen import generate_rows
    out = Path(cfg.parent_data)
    if not list(out.glob("shard-*.jsonl")) and tracker is not None and tracker.run.settings.mode != "offline":
        try:
            from .durable import fetch
            fetch(cfg, "pgen:latest", out, check_sha=False)
        except Exception as e:
            print(f"[gen] no uploaded shards to resume from ({type(e).__name__})", flush=True)
    res = generate_rows(cfg, bundle, out, tracker, on_shard=lambda p: _upload(
        tracker, "pgen", sorted(out.glob("shard-*.jsonl")), wait=False), cu_cap=cfg.cu_limit)
    _save(out / "manifest.json", res | {"gen_rows": cfg.gen_rows, "seed": cfg.seed, "maxlen": cfg.maxlen})
    shards = sorted(out.glob("shard-*.jsonl")) + [out / "manifest.json"]
    _upload(tracker, "pgen", shards)
    _keep(cfg, "gen", *shards)
    return res


def final_lite(run_dir) -> dict | None:
    fs = sorted(Path(run_dir).glob("lite-*.json"))
    return json.loads(fs[-1].read_text()) if fs else None


def pick(pilots: dict, baseline: dict | None, parent_active: bool) -> dict:
    """pilots: {arm: final lite dict or None (aborted / missing)}; arms b1, b2, c, d, e are candidates, a is the control.
    Order: V2 frontier KL (lower is better; within 2 % counts as a tie), then V1 answer CE averaged over blocks (on
    parent held-out when A3 is active), with V3 gain >= 0.8x the baseline as a guard and arm c (A2) only if its V3
    gain is not below b2's."""
    v1key = "parent/v1/ce_ans" if parent_active else "lad/v1/ce_ans"
    base_gain = (baseline or {}).get("lad/v3/gain_all")
    rows, out = [], {"excluded": {}}
    for arm, ev in pilots.items():
        if arm == "a":
            continue
        if not ev:
            out["excluded"][arm] = "no final lite eval (aborted or not run)"
            continue
        g = ev.get("lad/v3/gain_all")
        if base_gain is not None and base_gain > 0 and g is not None and g < 0.8 * base_gain:
            out["excluded"][arm] = f"V3 guard: gain {g:.4f} < 0.8x baseline {base_gain:.4f}"
            continue
        if arm == "c" and pilots.get("b2") and g is not None and g < pilots["b2"].get("lad/v3/gain_all", g):
            out["excluded"][arm] = "A2 dropped V3 relative to b2"
            continue
        rows.append((arm, ev["lad/v2/kl_all"], ev.get(v1key, ev.get("lad/v1/ce_ans"))))
    if not rows:
        return out | {"winner": None}
    best_kl = min(r[1] for r in rows)
    tied = [r for r in rows if r[1] <= 1.02 * best_kl]
    win = min(tied, key=lambda r: r[2])
    out |= {"winner": win[0], "ranking": sorted(rows, key=lambda r: (r[1], r[2])), "v1_key": v1key}
    if pilots.get("a") and pilots["a"].get("lad/v2/kl_all") is not None:
        a = pilots["a"]["lad/v2/kl_all"]
        out["control_matches_winner_on_v2"] = a <= 1.02 * win[1]      # §6.8: then the gain was the LR, not the loss
    return out


def has_state(run_dir) -> bool:
    return bool(completed_states(run_dir))
