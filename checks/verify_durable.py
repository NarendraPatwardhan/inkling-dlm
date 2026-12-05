"""Lost VM: a run that saved (and uploaded) update 4 and then lost its whole disk resumes on a fresh run_dir from the
W&B artifact, continues the same W&B run and ends bit-identical to an uninterrupted run; only the newest state stays
stored. A sink that cannot be written makes training refuse before the first update. Online W&B (needs the key)."""
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
KEY = Path("~/.config/wandb/key").expanduser()
PROJECT = "inkling-dlm-verify"
pytestmark = pytest.mark.skipif(not KEY.is_file(), reason="no W&B key on this machine")


def _train(run_dir, name, *extra, online=True):
    env = {k: v for k, v in os.environ.items() if not (k.startswith("WANDB_SERVICE") or k.startswith("_WANDB"))}
    env.update(PYTHONUNBUFFERED="1", WANDB_MODE="online" if online else "offline")
    cmd = [sys.executable, "-m", "inkling_dlm", "train", "--config", str(ROOT / "configs" / "cpu-tiny.yaml"),
           f"run_dir={run_dir}", f"stage_dir={run_dir}/stage", "updates=8", "save_every=2", "eval_every=0",
           "max_examples=64", f"cache_dir={run_dir.parent}/cache", "warmup=2", f"name={name}",
           f"wandb_project={PROJECT}", f"wandb_mode={'online' if online else 'offline'}",
           f"data_local_dir={os.environ.get('INKLING_LAD_DIR') or 'none'}", *extra]
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1200)


def _final(run_dir):
    st = sorted(p for p in Path(run_dir).glob("state-*") if not p.name.endswith(".partial"))[-1]
    return torch.load(st / "state.pt", map_location="cpu", weights_only=False)


def check_lost_disk_resumes_from_wandb(tmp_path):
    name = f"durable-{uuid.uuid4().hex[:6]}"
    ref = _train(tmp_path / "ref", name + "-ref", online=False)
    assert ref.returncode == 0, ref.stdout[-3000:] + ref.stderr[-3000:]
    a = _train(tmp_path / "vm1", name, "durable_sink=wandb", "stop_after=4")
    assert a.returncode == 0, a.stdout[-3000:] + a.stderr[-3000:]
    assert "W&B artifact sink verified" in a.stdout
    assert "update-0 state ckpt-" in a.stdout and "downloaded back intact" in a.stdout, a.stdout[-3000:]
    wid = (tmp_path / "vm1" / "wandb_id").read_text()
    shutil.rmtree(tmp_path / "vm1")                            # the VM and its disk are gone
    b = _train(tmp_path / "vm2", name, "durable_sink=wandb")
    assert b.returncode == 0, b.stdout[-3000:] + b.stderr[-3000:]
    assert "restored ckpt-" in b.stdout and "start at update 4/8" in b.stdout, b.stdout[-3000:]
    assert (tmp_path / "vm2" / "wandb_id").read_text() == wid  # the same W&B run continues
    x, y = _final(tmp_path / "ref"), _final(tmp_path / "vm2")
    assert x["step"] == y["step"] == 8
    for n in x["trainable"]:
        assert torch.equal(x["trainable"][n], y["trainable"][n]), n
    os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
    os.environ["WANDB_API_KEY"] = KEY.read_text().strip()
    import wandb
    from inkling_dlm.config import RunConfig
    c = RunConfig()
    arts = list(wandb.Api().artifacts("checkpoint", f"{c.wandb_entity}/{PROJECT}/ckpt-{name}"))
    assert [a.metadata["step"] for a in arts] == [8], [(a.version, a.metadata, a.aliases) for a in arts]
    for art in arts:                                           # leave nothing stored
        art.delete(delete_aliases=True)


def check_unwritable_sink_refuses_to_train(tmp_path):
    # offline W&B: the run starts but nothing can leave the machine, so the probe cannot round-trip
    r = _train(tmp_path / "vm", f"durable-{uuid.uuid4().hex[:6]}", "durable_sink=wandb", online=False)
    assert r.returncode != 0
    out = r.stdout + r.stderr
    assert "refusing to train: durable sink not writable" in out, out[-3000:]
    assert not list((tmp_path / "vm").glob("state-*"))         # not one update ran
