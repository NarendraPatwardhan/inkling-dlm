"""Durable states off the VM, with no interactive consent: every complete state is uploaded as a W&B artifact
(`ckpt-<name>`, aliases latest + step-N) by the run's own W&B service, so training does not wait on the upload. Once a
newer version is committed the older ones are deleted, so about one state is stored (W&B Free: 5 GB averaged over 30
days; a main-run state is 2.4 GB). A fresh VM pulls the newest uploaded state into run_dir before training resumes.

`verify()` round-trips a probe artifact (upload, commit, download, compare, delete) before the first update; training
refuses to start if it fails. Uses only the W&B key the job already needs (Google Drive needs a consent click)."""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
from pathlib import Path

from .checkpoint import Protected, delete_artifact, guard, rename, rmtree


def _api(cfg):
    import wandb
    os.environ.setdefault("WANDB_BASE_URL", cfg.wandb_host)
    return wandb.Api(overrides={"entity": cfg.wandb_entity, "project": cfg.wandb_project}, timeout=120)


def _collection(cfg) -> str:
    return f"ckpt-{cfg.name}"


def _path(cfg, name: str) -> str:
    return f"{cfg.wandb_entity}/{cfg.wandb_project}/{name}"


def wipe_cache():
    """Delete W&B's local artifact cache. It keeps a full copy of every uploaded or downloaded state (87 x 2.57 GB filled
    the 236 GB disk of the first main run at update 21750); nothing here reads it back, so it is never kept."""
    from wandb import env
    shutil.rmtree(env.get_cache_dir() / "artifacts", ignore_errors=True)


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _missing(e: Exception) -> bool:
    s = str(e).lower()
    return any(k in s for k in ("not found", "does not exist", "could not find", "404"))


def restore(cfg) -> int | None:
    """If run_dir holds no complete state, download the newest uploaded one into it. Returns its step, or None when
    nothing was uploaded yet (a fresh run). Any other failure raises: training must not silently restart from 0."""
    from .checkpoint import completed_states
    if cfg.durable_sink != "wandb" or completed_states(cfg.run_dir):
        return None
    from .tracking import load_wandb_key
    load_wandb_key(cfg)
    try:
        art = _api(cfg).artifact(_path(cfg, f"{_collection(cfg)}:latest"), type="checkpoint")
    except Exception as e:
        if _missing(e):
            return None
        raise
    step = int(art.metadata["step"])
    root = Path(cfg.run_dir)
    guard(root, cfg=cfg)
    part, final = root / f"state-{step:06d}.partial", root / f"state-{step:06d}"
    rmtree(part, cfg)
    art.download(root=str(part), skip_cache=True)
    wipe_cache()
    if _sha(part / "state.pt") != art.metadata["sha256"]:
        raise RuntimeError(f"downloaded {art.name} does not match its recorded sha256")
    rename(part, final, cfg)
    print(f"[durable] restored {art.name} (update {step}) into {final}", flush=True)
    return step


class Sink:
    def __init__(self, cfg, tracker):
        self.cfg, self.tracker = cfg, tracker
        self.last = None                                     # the previous upload; settled before the next is queued

    def verify(self, nbytes: int = 1 << 20) -> float:
        """Upload, commit, download back, compare and delete a probe artifact. Returns seconds; raises on failure."""
        import wandb
        t0 = time.time()
        name = f"sinkprobe-{self.cfg.name}"
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "probe.bin"
            p.write_bytes(os.urandom(nbytes))
            art = wandb.Artifact(name, type="probe")
            art.add_file(str(p))
            self.tracker.run.log_artifact(art).wait(timeout=600)
            got = _api(self.cfg).artifact(_path(self.cfg, f"{name}:{art.version}"), type="probe")
            back = Path(got.download(root=str(Path(d) / "back"), skip_cache=True)) / "probe.bin"
            ok = back.read_bytes() == p.read_bytes()
            delete_artifact(got, self.cfg)
        if not ok:
            raise RuntimeError("durable sink probe came back different")
        return time.time() - t0

    def push(self, state_dir: Path, step: int):
        """Queue the upload of a complete state (async) and delete versions older than the newest committed one.
        Returns the artifact (`.wait()` blocks until it is committed). The previous upload is settled first and the
        artifact cache wiped, so the disk never holds more than the current upload's cache copy."""
        import wandb
        if self.last is not None:
            self.last.wait(timeout=3600)
        wipe_cache()
        f = Path(state_dir) / "state.pt"
        art = wandb.Artifact(_collection(self.cfg), type="checkpoint",
                             metadata={"step": step, "sha256": _sha(f), "bytes": f.stat().st_size,
                                       "wandb_id": self.tracker.id})
        art.add_file(str(f), policy="immutable", skip_cache=True)   # no staging or cache copy
        art = self.tracker.run.log_artifact(art, aliases=["latest", f"step-{step}"])
        self.last = art
        self.prune()
        return art

    def check(self, step: int) -> dict:
        """Upload of `step` committed and downloadable intact: fetch `latest`, compare step and sha256. Raises."""
        t0 = time.time()
        got = _api(self.cfg).artifact(_path(self.cfg, f"{_collection(self.cfg)}:latest"), type="checkpoint")
        if int(got.metadata["step"]) != step:
            raise RuntimeError(f"latest uploaded state is update {got.metadata['step']}, expected {step}")
        Path(self.cfg.stage_dir).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.cfg.stage_dir) as d:
            f = Path(got.download(root=d, skip_cache=True)) / "state.pt"
            if _sha(f) != got.metadata["sha256"]:
                raise RuntimeError(f"{got.name} downloaded with a different sha256")
        wipe_cache()
        return {"name": got.name, "bytes": got.metadata["bytes"], "download_s": time.time() - t0}

    def prune(self):
        """Keep only the newest committed version of this run's own collection (the one aliased latest) and delete the
        rest (best effort: a failure only costs storage). A protected version (ckpt-main:step-25000) is never deleted,
        and another run's collection is never touched."""
        try:
            arts = list(_api(self.cfg).artifacts("checkpoint", _path(self.cfg, _collection(self.cfg))))
        except Exception as e:
            if not _missing(e):
                print(f"[durable] prune skipped: {type(e).__name__}", flush=True)
            return
        for a in arts:
            if "latest" not in a.aliases:
                try:
                    delete_artifact(a, self.cfg)
                except Protected:
                    print(f"[durable] kept protected {a.name}", flush=True)
                except Exception as e:
                    print(f"[durable] could not delete {a.name}: {type(e).__name__}", flush=True)


def fetch(cfg, name: str, dest, check_sha: bool = True) -> Path:
    """Download artifact `name` (e.g. "ckpt-main:step-25000") into dest; checkpoint artifacts are verified against
    their recorded sha256. Returns dest. Used for the round-2 starting state and for result/data artifacts."""
    dest = Path(dest)
    guard(dest, cfg=cfg)
    from .tracking import load_wandb_key
    load_wandb_key(cfg)
    art = _api(cfg).artifact(_path(cfg, name))
    part = dest.with_name(dest.name + ".partial")
    rmtree(part, cfg)
    art.download(root=str(part), skip_cache=True)
    wipe_cache()
    if check_sha and "sha256" in (art.metadata or {}) and _sha(part / "state.pt") != art.metadata["sha256"]:
        raise RuntimeError(f"downloaded {art.name} does not match its recorded sha256")
    rmtree(dest, cfg)
    rename(part, dest, cfg)
    print(f"[durable] fetched {art.name} into {dest}", flush=True)
    return dest


def put(tracker, name: str, files, kind: str = "result", metadata: dict | None = None):
    """Upload files (diag.json, V4 references, parent-data shards) as a new version of artifact `name`; files already
    uploaded in an earlier version are deduplicated by W&B. Returns the logged artifact (`.wait()` to block)."""
    import wandb
    art = wandb.Artifact(name, type=kind, metadata=metadata or {})
    for f in files:
        art.add_file(str(f))
    return tracker.run.log_artifact(art, aliases=["latest"])


def fetch_init(cfg) -> Path | None:
    """cfg.init_from as a local state directory: used as is when it holds state.pt, else fetched from
    cfg.init_artifact. None when no starting state is configured."""
    if not cfg.init_from:
        return None
    p = Path(cfg.init_from)
    if (p / "state.pt").exists():
        return p
    if not cfg.init_artifact:
        raise FileNotFoundError(f"{p}/state.pt is absent and no init_artifact is configured")
    return fetch(cfg, cfg.init_artifact, p)


def ensure(cfg, path, name: str) -> bool:
    """Make `path` exist on a fresh VM: when absent, download artifact `name` (a stage result uploaded by an earlier
    session) and move its files that are missing locally into path's directory. Returns whether `path` exists."""
    path = Path(path)
    guard(path, cfg=cfg)
    if path.exists():
        return True
    if cfg.wandb_mode != "online":
        return False
    tmp = path.parent / f".fetch-{name.replace(':', '-')}"
    try:
        fetch(cfg, name, tmp, check_sha=False)
    except Exception as e:
        print(f"[durable] {name} not available ({type(e).__name__}); {path} stays absent", flush=True)
        return False
    for f in tmp.iterdir():
        if not (path.parent / f.name).exists():
            rename(f, path.parent / f.name, cfg)
    rmtree(tmp, cfg)
    return path.exists()
