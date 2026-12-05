#!/usr/bin/env python3
"""One-line health of a W&B training run, for the hourly check: state, heartbeat age, last update, loss EMA, newest
uploaded state. Exit 0 healthy, 1 unhealthy (not running, or no heartbeat for --stale minutes), 2 could not ask.

  .venv/bin/python scripts/run_health.py RUN_ID [--stale 10]

The W&B key is read from ~/.config/wandb/key at runtime and never printed."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

ENTITY, PROJECT = "narendra-patwardhan-independent", "inkling-dlm"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--stale", type=float, default=10.0)
    a = ap.parse_args()
    os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
    os.environ.setdefault("WANDB_API_KEY", Path("~/.config/wandb/key").expanduser().read_text().strip())
    import wandb
    try:
        api = wandb.Api(timeout=60)
        r = api.run(f"{ENTITY}/{PROJECT}/{a.run}")
    except Exception as e:
        print(json.dumps({"run": a.run, "error": f"{type(e).__name__}: {e}"[:300]}))
        sys.exit(2)
    hb = getattr(r, "heartbeat_at", None)
    age = None
    if hb:
        t = dt.datetime.fromisoformat(hb.replace("Z", "+00:00"))
        age = (dt.datetime.now(dt.timezone.utc) - t).total_seconds() / 60
    ckpt = None
    try:
        name = f"ckpt-{r.config.get('name', 'main')}"
        art = api.artifact(f"{ENTITY}/{PROJECT}/{name}:latest", type="checkpoint")
        ckpt = {"name": art.name, "step": art.metadata.get("step"), "bytes": art.metadata.get("bytes")}
    except Exception:
        pass
    s = r.summary
    out = {"run": a.run, "name": r.name, "state": r.state, "heartbeat_utc": hb,
           "heartbeat_age_min": None if age is None else round(age, 1), "update": s.get("update"),
           "loss_ema": s.get("train/loss_ema"), "cu_spent": s.get("sys/cu_spent"), "eta_h": s.get("sys/eta_h"),
           "abort": s.get("abort"), "durable_state": ckpt}
    out["healthy"] = r.state == "running" and age is not None and age < a.stale
    print(json.dumps(out, default=str))
    sys.exit(0 if out["healthy"] else 1)


if __name__ == "__main__":
    main()
