"""The training monitor's state round-trips through a checkpoint, states saved before it existed still load, and the
real checkpoints' layout is read (never changed)."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from inkling_dlm.train import Watch

ROOT = Path(__file__).resolve().parents[1]
# step-21500 (outputs/keep) was deleted on 2026-12-07 at the owner's request; whichever of these exist are read.
STATES = [ROOT / "outputs" / "ckpts" / "step-25000" / "state.pt", ROOT / "outputs" / "keep" / "step-21500" / "state.pt"]


def _fed(n=400):
    w = Watch(SimpleNamespace(warmup=5))
    for i in range(1, n + 1):
        w.update(i, 2.0 - i / n + (3.0 if i == 300 else 0.0), 1.0 + (50.0 if i == 250 else 0.0), 1.0 + (2.0 if i == 120 else 0.0),
                 10.0, 20.0)
    return w


def check_state_round_trips_and_continues_identically(tmp_path):
    a = _fed()
    assert a.warn["loss_spike"] and a.warn["grad_spike"] and a.warn["slow"] and a.ref is not None
    torch.save({"extra": {"watch": a.state_dict()}}, tmp_path / "s.pt")
    saved = torch.load(tmp_path / "s.pt", map_location="cpu", weights_only=True)["extra"]["watch"]   # plain data only
    json.dumps(saved)
    b = Watch(SimpleNamespace(warmup=5))
    b.load_state_dict(saved)
    for i in range(401, 450):
        ra, rb = a.update(i, 1.0, 1.0, 1.0, 10.0, 20.0), b.update(i, 1.0, 1.0, 1.0, 10.0, 20.0)
        assert ra == rb
    assert a.state_dict() == b.state_dict()


def check_a_state_without_it_leaves_the_monitor_fresh():
    extra = {"wandb_id": "x", "cu_spent": 1.0, "loss_ref": 1.5}      # the layout of the step-25000 / step-21500 states
    prev = copy.deepcopy(extra)
    w = Watch(SimpleNamespace(warmup=5), ref=prev.get("loss_ref"))
    if prev.get("watch"):
        w.load_state_dict(prev["watch"])
    assert w.ref == 1.5 and w.ema is None and w.best == float("inf") and w.warn == dict(loss_spike=0, grad_spike=0, slow=0, memory=0)


@pytest.mark.skipif(not any(p.exists() for p in STATES), reason="no real checkpoint is on this machine")
def check_real_states_load_without_the_keys():
    """Read only (memory-mapped, no tensor is touched): the layout the resume path indexes."""
    for p in [p for p in STATES if p.exists()]:
        before = p.stat()
        st = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
        assert set(st) == {"trainable", "opt", "sched", "step", "rng", "config", "extra"}, p
        assert "watch" not in st["extra"] and {"wandb_id", "cu_spent", "loss_ref"} <= set(st["extra"]), p
        assert st["step"] in (21500, 25000) and len(st["trainable"]) > 0
        after = p.stat()
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
