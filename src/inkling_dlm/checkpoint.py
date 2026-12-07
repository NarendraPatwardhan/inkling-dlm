"""Preemption-safe state: trainable tensors, optimizer, scheduler, step, RNG, W&B id. A state directory is complete
only after the final rename; `.partial` directories are ignored and cleaned. The last `keep` states are kept."""
from __future__ import annotations

import random
import shutil
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PROTECTED = ("outputs/ckpts/step-25000",)               # the fine-tuning start: built in, whatever a config says
PROTECTED_ARTIFACTS = ("ckpt-main:step-25000",)         # W&B collection:alias, likewise


class Protected(RuntimeError):
    """A deletion or overwrite of the protected step-25000 state (local or W&B) was refused."""


def protected_paths(cfg=None) -> list[Path]:
    out = []
    for p in list(PROTECTED) + list(getattr(cfg, "protected_paths", None) or []):
        p = Path(p)
        out.append((p if p.is_absolute() else ROOT / p).resolve())
    return out


def guard(*paths, cfg=None):
    """Raise Protected if any path is, is inside, or contains (so removing it would remove) a protected path.
    Symlinks are resolved first. Every deletion, rename-over and overwrite in the package goes through this."""
    for path in paths:
        p = Path(path).resolve()
        for q in protected_paths(cfg):
            if p == q or q in p.parents or p in q.parents:
                raise Protected(f"refusing to touch {path}: it is, contains or lies inside the protected state {q}")


def rmtree(path, cfg=None, ignore_errors: bool = True):
    guard(path, cfg=cfg)
    shutil.rmtree(path, ignore_errors=ignore_errors)


def rename(src, dst, cfg=None):
    guard(src, dst, cfg=cfg)
    Path(src).rename(dst)


def artifact_protected(art, cfg=None) -> bool:
    """True for a W&B artifact version carrying a protected collection:alias (or step metadata of it)."""
    coll = str(getattr(art, "name", "")).split(":")[0]
    aliases = set(getattr(art, "aliases", None) or [])
    step = (getattr(art, "metadata", None) or {}).get("step")
    if step is not None:
        aliases.add(f"step-{step}")
    specs = list(PROTECTED_ARTIFACTS) + list(getattr(cfg, "protected_artifacts", None) or [])
    return any(s.split(":")[0] == coll and s.split(":")[1] in aliases for s in specs)


def delete_artifact(art, cfg=None):
    if artifact_protected(art, cfg):
        raise Protected(f"refusing to delete W&B artifact {art.name} (aliases {sorted(art.aliases)}): protected")
    art.delete(delete_aliases=True)


def trainable_state(pm) -> dict:
    return {n: p.detach().cpu().clone() for n, p in pm.named_parameters() if p.requires_grad}


def completed_states(run_dir) -> list[Path]:
    root = Path(run_dir)
    return sorted(p for p in root.glob("state-*") if p.is_dir() and not p.name.endswith(".partial"))


MIN_FREE_GB = 10


def check_free(*dirs, need_gb: float = MIN_FREE_GB):
    """Refuse to save (loudly, before anything is written) when a target disk has under `need_gb` free."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(d).free / 1e9
        if free < need_gb:
            raise OSError(f"refusing to save: {free:.1f} GB free under {d}, need {need_gb} GB "
                          f"(last durable state stays the newest complete one)")


def save_state(cfg, pm, opt, sched, step: int, extra: dict | None = None) -> Path:
    guard(cfg.stage_dir, cfg.run_dir, cfg=cfg)
    check_free(cfg.stage_dir, cfg.run_dir)
    stage = Path(cfg.stage_dir) / f"state-{step:06d}"
    rmtree(stage, cfg)
    stage.mkdir(parents=True, exist_ok=True)
    rng = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
               cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    torch.save({"trainable": trainable_state(pm), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "step": step, "rng": rng, "config": cfg.to_dict(), "extra": extra or {}}, stage / "state.pt")
    root = Path(cfg.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    part = root / f"state-{step:06d}.partial"
    rmtree(part, cfg)
    shutil.copytree(stage, part)
    final = root / f"state-{step:06d}"
    rmtree(final, cfg)
    rename(part, final, cfg)                                       # complete only after the rename
    rmtree(stage, cfg)
    for old in completed_states(root)[:-cfg.keep]:
        rmtree(old, cfg)
    for stale in root.glob("state-*.partial"):
        rmtree(stale, cfg)
    return final


def load_state(cfg, pm, opt=None, sched=None, path: str | Path | None = None) -> dict | None:
    """Restore the newest complete state (or `path`). Returns the state dict (minus tensors) or None."""
    if path is None:
        done = completed_states(cfg.run_dir)
        if not done:
            return None
        path = done[-1]
    st = torch.load(Path(path) / "state.pt", map_location="cpu", weights_only=False)
    params = dict(pm.named_parameters())
    missing = [n for n in st["trainable"] if n not in params]
    if missing:
        raise KeyError(f"state has tensors absent from the model: {missing[:3]}")
    absent = [n for n, p in params.items() if p.requires_grad and n not in st["trainable"]]
    if absent:
        raise KeyError(f"model has trainable tensors absent from the state: {absent[:3]}")
    with torch.no_grad():
        for n, v in st["trainable"].items():
            params[n].copy_(v.to(params[n].device, params[n].dtype))
    if opt is not None:
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        r = st["rng"]
        random.setstate(r["python"])
        np.random.set_state(r["numpy"])
        torch.set_rng_state(r["torch"])
        if r.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(r["cuda"])
    return {k: v for k, v in st.items() if k not in ("trainable", "opt", "sched", "rng")} | {"path": str(path)}


def load_weights(pm, path, new: list | None = None) -> dict:
    """Start a fresh run from a state's trainable tensors only (no optimizer, scheduler or RNG): round 2 starts from
    step-25000 with a new AdamW and schedule (docs/next-finetune.md §6.1). Tensors of `new` (zero-init parameters added
    since: MASK delta, k_proj LoRA) may be absent from the state and keep their initialisation; any other mismatch
    raises. Returns {"step", "path", "loaded", "kept_init"}."""
    st = torch.load(Path(path) / "state.pt", map_location="cpu", weights_only=False)
    params = dict(pm.named_parameters())
    new_ids = {id(p) for p in (new or [])}
    missing = [n for n in st["trainable"] if n not in params]
    if missing:
        raise KeyError(f"state has tensors absent from the model: {missing[:3]}")
    absent = [n for n, p in params.items() if p.requires_grad and n not in st["trainable"]]
    bad = [n for n in absent if id(params[n]) not in new_ids]
    if bad:
        raise KeyError(f"model has trainable tensors absent from the state: {bad[:3]}")
    with torch.no_grad():
        for n, v in st["trainable"].items():
            params[n].copy_(v.to(params[n].device, params[n].dtype))
    return {"step": st["step"], "path": str(path), "loaded": len(st["trainable"]), "kept_init": absent}
