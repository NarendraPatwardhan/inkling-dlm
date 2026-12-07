"""Durable states off the VM, with no interactive consent: every complete state is uploaded as a W&B artifact
(`ckpt-<name>`, aliases latest + step-N) by the run's own W&B service, so training does not wait on the upload. Once a
newer version is committed the older ones are deleted, so about one state is stored (W&B Free: 5 GB averaged over 30
days; a main-run state is 2.4 GB). A fresh VM pulls the newest uploaded state into run_dir before training resumes.

`verify()` round-trips a probe artifact (upload, commit, download, compare, delete) before the first update; training
refuses to start if it fails. Uses only the W&B key the job already needs (Google Drive needs a consent click)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

from .checkpoint import Protected, ROOT, artifact_protected, delete_artifact, guard, place, rename, rmtree, sha256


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
    return sha256(p)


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
    uploaded in an earlier version are deduplicated by W&B. Records per-file sha256 in metadata. Returns the logged
    artifact (`.wait()` to block)."""
    import wandb
    files = [Path(f) for f in files if Path(f).exists()]
    meta = dict(metadata or {})
    meta.setdefault("files", {f.name: {"sha256": _sha(f), "bytes": f.stat().st_size} for f in files})
    art = wandb.Artifact(name, type=kind, metadata=meta)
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


# ---------------------------------------------------------------------------------------------------------------
# Weights-only finalize (W&B) and the local keep directory (outputs/ft)
# ---------------------------------------------------------------------------------------------------------------

def keep_dir(cfg=None) -> Path:
    """Local directory that holds everything needed for final eval and pick. Created on first use; guarded."""
    rel = (getattr(cfg, "keep_dir", None) or "outputs/ft")
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def keep_files(subdir: str, files, cfg=None) -> Path:
    """Copy files into outputs/ft/<subdir>/, never overwriting a different existing file. Returns the dest dir."""
    dest = keep_dir(cfg) / subdir
    dest.mkdir(parents=True, exist_ok=True)
    incoming = ROOT / "outputs" / ".incoming" / subdir
    incoming.mkdir(parents=True, exist_ok=True)
    for f in files:
        f = Path(f)
        if not f.exists() or not f.is_file():
            continue
        tmp = incoming / f.name
        if tmp.exists():
            tmp.unlink()
        shutil.copy2(f, tmp)
        place(tmp, dest / f.name, cfg)
    return dest


def push_weights(tracker, cfg, weights_dir, step: int):
    """Upload a weights-only directory as artifact weights-<name> (type=weights), aliases latest and step-N."""
    import wandb
    weights_dir = Path(weights_dir)
    f = weights_dir / "weights.pt"
    meta = json.loads((weights_dir / "meta.json").read_text()) if (weights_dir / "meta.json").exists() else {}
    meta.update({"step": int(step), "sha256": _sha(f), "bytes": f.stat().st_size, "kind": "weights"})
    art = wandb.Artifact(f"weights-{cfg.name}", type="weights", metadata=meta)
    art.add_file(str(f), skip_cache=True)
    if (weights_dir / "meta.json").exists():
        art.add_file(str(weights_dir / "meta.json"))
    art = tracker.run.log_artifact(art, aliases=["latest", f"step-{step}"])
    art.wait(timeout=3600)
    return art


def push_final_state(tracker, cfg, state_dir, step: int):
    """The main run's last full state, as artifact final-<name> (type=checkpoint). Pilots do not keep one."""
    import wandb
    f = Path(state_dir) / "state.pt"
    art = wandb.Artifact(f"final-{cfg.name}", type="checkpoint",
                         metadata={"step": int(step), "sha256": _sha(f), "bytes": f.stat().st_size, "kind": "final"})
    art.add_file(str(f), policy="immutable", skip_cache=True)
    art = tracker.run.log_artifact(art, aliases=["latest", "final", f"step-{step}"])
    art.wait(timeout=3600)
    return art


def drop_full_states(cfg, keep_final: bool = False):
    """Delete this run's rolling full-state versions in ckpt-<name>. Never touches a protected artifact
    (ckpt-main:step-25000). If keep_final, versions aliased `final` are left (unused: the main run stores its last
    full state as final-<name> instead)."""
    try:
        arts = list(_api(cfg).artifacts("checkpoint", _path(cfg, _collection(cfg))))
    except Exception as e:
        if not _missing(e):
            print(f"[durable] drop_full_states skipped: {type(e).__name__}", flush=True)
        return
    for a in arts:
        if artifact_protected(a, cfg):
            print(f"[durable] kept protected {a.name}", flush=True)
            continue
        if keep_final and "final" in (a.aliases or []):
            continue
        try:
            delete_artifact(a, cfg)
        except Protected:
            print(f"[durable] kept protected {a.name}", flush=True)
        except Exception as e:
            print(f"[durable] could not delete {a.name}: {type(e).__name__}", flush=True)


def finalize_run(cfg, tracker, weights_dir, step: int, state_dir=None, is_main: bool = False):
    """A finished (or aborted) run: upload weights-only, for the main run also its last full state, then drop this
    run's rolling full-state versions on W&B. The starting ckpt-main:step-25000 is never touched."""
    if tracker is None or getattr(getattr(tracker, "run", None), "settings", None) is None:
        return
    if getattr(tracker.run.settings, "mode", "online") == "offline":
        return
    try:
        push_weights(tracker, cfg, weights_dir, step)
        if is_main and state_dir and (Path(state_dir) / "state.pt").exists():
            push_final_state(tracker, cfg, state_dir, step)
        drop_full_states(cfg, keep_final=False)
    except Exception as e:
        print(f"[durable] finalize_run: {type(e).__name__}: {e}", flush=True)


def _place_downloaded(src_dir, dest, cfg, files_meta=None):
    """Move files from a downloaded artifact directory into dest, verifying sha256 when metadata has it."""
    src_dir, dest = Path(src_dir), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    files_meta = files_meta or {}
    for f in src_dir.iterdir():
        if not f.is_file():
            continue
        rec = files_meta.get(f.name) or {}
        if rec.get("sha256") and _sha(f) != rec["sha256"]:
            raise RuntimeError(f"{f.name} sha256 does not match the artifact metadata")
        place(f, dest / f.name, cfg)


def collect(cfg=None) -> dict:
    """Pull everything needed for final eval and pick into outputs/ft/, sha256-checked against W&B metadata.
    Idempotent: existing kept files with the same digest are left alone. Missing artifacts are skipped.
    Returns {subdir: [files kept or skipped]}."""
    from .config import RunConfig
    from .tracking import load_wandb_key
    cfg = cfg or RunConfig()
    out, dest_root = {}, keep_dir(cfg)
    dest_root.mkdir(parents=True, exist_ok=True)
    if getattr(cfg, "wandb_mode", "online") != "online":
        return {"skipped": "offline"}
    try:
        load_wandb_key(cfg)
        api = _api(cfg)
    except Exception as e:
        print(f"[durable] collect: cannot reach W&B ({type(e).__name__})", flush=True)
        return {"skipped": type(e).__name__}

    def _one(name, subdir, want_sha_file=None):
        dest = dest_root / subdir
        tmp = ROOT / "outputs" / ".incoming" / f"collect-{subdir.replace('/', '-')}"
        try:
            art = api.artifact(_path(cfg, name if ":" in name else f"{name}:latest"))
        except Exception as e:
            print(f"[durable] collect: {name} not available ({type(e).__name__})", flush=True)
            return
        rmtree(tmp, cfg)
        tmp.mkdir(parents=True, exist_ok=True)
        art.download(root=str(tmp), skip_cache=True)
        wipe_cache()
        meta = art.metadata or {}
        if want_sha_file and meta.get("sha256"):
            f = tmp / want_sha_file
            if f.exists() and _sha(f) != meta["sha256"]:
                raise RuntimeError(f"downloaded {art.name} {want_sha_file} does not match its recorded sha256")
        _place_downloaded(tmp, dest, cfg, meta.get("files"))
        # weights / final state: also place the named file if metadata has a top-level sha256
        if want_sha_file and (tmp / want_sha_file).exists():
            place(tmp / want_sha_file, dest / want_sha_file, cfg)
        rmtree(tmp, cfg)
        out[subdir] = sorted(p.name for p in dest.iterdir() if p.is_file())
        print(f"[durable] kept {art.name} -> {dest}", flush=True)

    _one("diag", "diag")
    _one("v4refs", "v4")
    # any v4-<tag> result
    try:
        for c in api.artifact_type("result").collections():
            n = c.name
            if n.startswith("v4-") and n != "v4refs":
                _one(f"{n}:latest", "v4")
    except Exception:
        pass
    _one("pgen", "gen")
    for arm in ("a", "b1", "b2", "c", "d", "e"):
        _one(f"weights-ft-{arm}", f"ft-{arm}", "weights.pt")
    _one("weights-ft-main", "ft-main", "weights.pt")
    _one("final-ft-main", "ft-main", "state.pt")
    # pick.json if uploaded
    _one("pick", "pick")
    return out
