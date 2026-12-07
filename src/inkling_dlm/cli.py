"""Command line: `python -m inkling_dlm <job> --config configs/a100.yaml [key=value ...]`.

Jobs: gates | train | sanity | loopcd (sweep only, on a saved state) | pipeline (gates -> train -> sanity) | data-stats.
Real training refuses to start unless the gates passed for this run_dir and `--approved` is given."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Before torch touches CUDA: expandable segments against fragmentation (what unsloth_zoo sets on import; set here
# explicitly so it holds whatever imports first). An explicit user setting wins.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

from .config import load_config


def _bundle(cfg):
    from .conv import log_conv_path
    from .model import build
    log_conv_path()
    return build(cfg)


def _tracker(cfg, job, resume_id=None, extra=None):
    from .tracking import Tracker
    return Tracker(cfg, job, resume_id=resume_id, extra_config=extra)


def job_gates(cfg, bundle=None) -> dict:
    from .gates import _finish, g_hardware, run_gates
    import time
    tr = _tracker(cfg, "gates")
    hw = g_hardware(cfg)
    if not hw["passed"]:                                     # stop before downloading 20 GB of weights
        out = _finish(cfg, tr, [hw], time.time())
        tr.finish(exit_code=1)
        return out
    bundle = bundle or _bundle(cfg)
    out = run_gates(cfg, bundle, tr, pre=[hw])
    tr.finish(exit_code=0 if out["passed"] else 1)
    return out


def apply_gate_setting(cfg) -> dict | None:
    p = Path(cfg.run_dir) / "gates.json"
    if not p.exists():
        return None
    g = json.loads(p.read_text())
    if g.get("passed"):
        cfg.grad_ckpt = g["setting"]["grad_ckpt"]
        cfg.micro_blocks = g["setting"]["micro_blocks"]
        cfg.dequant_chunk_mb = g["setting"].get("dequant_chunk_mb")
    return g


def job_train(cfg, approved: bool, bundle=None) -> dict:
    from .train import run_training
    g = apply_gate_setting(cfg)
    if not cfg.tiny:
        if not g or not g.get("passed"):
            raise SystemExit(f"refusing to train: gates have not passed for {cfg.run_dir} (run `gates` first)")
        if not approved:
            raise SystemExit("refusing to train: the main run needs explicit approval (--approved)")
    bundle = bundle or _bundle(cfg)
    extra = {"gates": g and {"projection": g.get("projection"), "setting": g.get("setting")}}
    return run_training(cfg, bundle, lambda rid: _tracker(cfg, "train", rid, extra))


def job_sanity(cfg, state=None, bundle=None) -> dict:
    from .sanity import run_sanity
    bundle = bundle or _bundle(cfg)
    tr = _tracker(cfg, "sanity")
    try:
        out = run_sanity(cfg, bundle, tr, state_path=state)
    except BaseException:                                    # a killed or crashed run is marked failed, not left running
        tr.finish(exit_code=1)
        raise
    tr.finish()
    return out


def job_loopcd(cfg, state=None, bundle=None) -> list[dict]:
    """cfg.loopcd_sweep on a trained state (sanity runs it too); W&B job `loopcd`, rows in run_dir/loopcd.json."""
    from .checkpoint import load_state
    from .data import eval_batches
    from .sanity import log_loopcd, loopcd_sweep
    bundle = bundle or _bundle(cfg)
    if load_state(cfg, bundle.pm, path=state) is None:
        raise SystemExit(f"no complete state in {cfg.run_dir}")
    bundle.pm.eval()
    tr = _tracker(cfg, "loopcd")
    rows = loopcd_sweep(bundle.pm, bundle.tok, cfg, eval_batches(cfg, bundle.tok, 8))
    log_loopcd(tr, rows)
    Path(cfg.run_dir).mkdir(parents=True, exist_ok=True)
    (Path(cfg.run_dir) / "loopcd.json").write_text(json.dumps(rows, indent=1))
    tr.finish()
    return rows


def job_data_stats(cfg) -> dict:
    from .data import data_stats, load_training_examples
    from .model import load_tokenizer
    data, info = load_training_examples(cfg, load_tokenizer(cfg))
    st = data_stats(data, cfg.block) | info
    print(json.dumps(st, indent=1))
    return st


def main(argv=None):
    ap = argparse.ArgumentParser(prog="inkling-dlm")
    ap.add_argument("job", choices=["gates", "train", "sanity", "loopcd", "pipeline", "data-stats"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--approved", action="store_true", help="the owner approved the main training run")
    ap.add_argument("--state", default=None, help="state directory for sanity/loopcd (default: newest)")
    ap.add_argument("overrides", nargs="*", help="key=value config overrides")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    if a.job == "gates":
        sys.exit(0 if job_gates(cfg)["passed"] else 1)
    if a.job == "train":
        job_train(cfg, a.approved)
    elif a.job == "sanity":
        job_sanity(cfg, a.state)
    elif a.job == "loopcd":
        job_loopcd(cfg, a.state)
    elif a.job == "data-stats":
        job_data_stats(cfg)
    elif a.job == "pipeline":
        bundle = _bundle(cfg)
        if not job_gates(cfg, bundle)["passed"]:
            sys.exit(1)
        if not a.approved:
            print("[pipeline] gates passed; training not approved, stopping here", flush=True)
            return
        job_train(cfg, True, bundle)
        job_sanity(cfg, None, bundle)


if __name__ == "__main__":
    main()
