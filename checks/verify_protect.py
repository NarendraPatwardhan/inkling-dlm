"""The step-25000 state (the fine-tuning start) is never deleted or overwritten: every removal, rename-over and
overwrite goes through checkpoint.guard, and W&B pruning never deletes ckpt-main's step-25000. Proven on tmp copies
and fake artifacts; the real file is only stat'ed."""
import os
import shutil
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from conftest import tiny_cfg
from inkling_dlm import checkpoint as C
from inkling_dlm import durable as D

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "outputs" / "ckpts" / "step-25000"


def _copy(tmp_path):
    prot = tmp_path / "ckpts" / "step-25000"
    prot.mkdir(parents=True)
    (prot / "state.pt").write_bytes(os.urandom(4096))
    return prot, (prot / "state.pt").read_bytes()


def _intact(prot, data):
    assert (prot / "state.pt").read_bytes() == data


def check_the_built_in_list_covers_the_real_state_and_its_parents():
    for p in (REAL, REAL / "state.pt", REAL.parent, REAL.parent.parent, ROOT):
        with pytest.raises(C.Protected):
            C.guard(p)
    for ok in (REAL.parent / "step-25001", ROOT / "outputs" / "keep", Path("/content/runs/ft-b2"), ROOT / "outputs" / "x"):
        C.guard(ok)                                                       # siblings and run dirs are fine
    cfg = tiny_cfg(protected_paths=[])
    with pytest.raises(C.Protected):
        C.guard(REAL, cfg=cfg)                                            # a config cannot remove the built-in entry


def check_the_real_state_is_read_only():
    if not (REAL / "state.pt").exists():
        pytest.skip("the real checkpoint is not on this machine")
    for p in (REAL, REAL / "state.pt"):
        assert not (p.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)), p


def check_nothing_deletes_overwrites_or_renames_over_a_protected_copy(tmp_path):
    prot, data = _copy(tmp_path)
    cfg = tiny_cfg(protected_paths=[str(prot)], run_dir=str(tmp_path / "run"), stage_dir=str(tmp_path / "stage"))
    for fn in (lambda: C.rmtree(prot, cfg), lambda: C.rmtree(prot / "state.pt", cfg), lambda: C.rmtree(prot.parent, cfg),
               lambda: C.rename(prot, tmp_path / "moved", cfg), lambda: C.rename(tmp_path / "x", prot, cfg)):
        with pytest.raises(C.Protected):
            fn()
        _intact(prot, data)
    link = tmp_path / "link"
    link.symlink_to(prot)
    with pytest.raises(C.Protected):
        C.rmtree(link, cfg)                                               # a symlink to it is it
    _intact(prot, data)
    other = tmp_path / "other"
    other.mkdir()
    C.rmtree(other, cfg)                                                  # anything else is removed as before
    assert not other.exists()


def check_saving_into_a_protected_dir_is_refused_before_anything_is_written(tmp_path):
    prot, data = _copy(tmp_path)
    for bad in (prot, prot.parent):
        cfg = tiny_cfg(protected_paths=[str(prot)], run_dir=str(bad), stage_dir=str(tmp_path / "stage"))
        with pytest.raises(C.Protected):
            C.save_state(cfg, None, None, None, 1)
        _intact(prot, data)
        assert sorted(p.name for p in prot.iterdir()) == ["state.pt"]
        cfg = tiny_cfg(protected_paths=[str(prot)], run_dir=str(tmp_path / "run"), stage_dir=str(bad))
        with pytest.raises(C.Protected):
            C.save_state(cfg, None, None, None, 1)
    from inkling_dlm.finetune import run_finetune
    cfg = tiny_cfg(protected_paths=[str(prot)], run_dir=str(prot), name="ft-x")
    with pytest.raises(C.Protected):
        run_finetune(cfg, None, None)                                     # a fine-tune writes only to its own run_dir
    _intact(prot, data)


def check_save_state_prunes_only_its_own_run_dir(tmp_path):
    prot, data = _copy(tmp_path)
    run = tmp_path / "run"
    for i in (1, 2, 3):
        (run / f"state-{i:06d}").mkdir(parents=True)
        (run / f"state-{i:06d}" / "state.pt").write_bytes(b"x")
    (run / "state-000009.partial").mkdir()
    cfg = tiny_cfg(protected_paths=[str(prot)], run_dir=str(run), stage_dir=str(tmp_path / "stage"), keep=2)
    lin = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD(lin.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    pm = SimpleNamespace(named_parameters=lambda: lin.named_parameters())
    C.save_state(cfg, pm, opt, sched, 4)
    assert [p.name for p in C.completed_states(run)] == ["state-000003", "state-000004"]
    assert not (run / "state-000009.partial").exists()
    _intact(prot, data)


class _Art:
    def __init__(self, name, aliases, step=None):
        self.name, self.aliases, self.metadata, self.deleted = name, list(aliases), ({"step": step} if step is not None else {}), False

    def delete(self, delete_aliases=False):
        self.deleted = True


def check_the_wandb_step_25000_artifact_is_never_deleted():
    v = _Art("ckpt-main:v100", ["step-25000"], 25000)                     # even after `latest` moved to a newer version
    w = _Art("ckpt-main:v100", ["latest", "step-25000"], 25000)
    m = _Art("ckpt-main:v100", [], 25000)                                 # alias lost: the step metadata still identifies it
    for a in (v, w, m):
        with pytest.raises(C.Protected):
            C.delete_artifact(a)
        assert not a.deleted
    ok = [_Art("ckpt-main:v90", ["step-24000"], 24000), _Art("ckpt-ft-b2:v3", ["step-25000"], 25000)]
    for a in ok:
        C.delete_artifact(a)                                              # other steps and other collections are deletable
        assert a.deleted


def _sink(monkeypatch, name, arts):
    class Api:
        def artifacts(self, kind, path):
            assert path.endswith(f"/ckpt-{name}"), path
            return arts
    monkeypatch.setattr(D, "_api", lambda cfg: Api())
    return D.Sink(tiny_cfg(name=name), SimpleNamespace(id="x"))


def check_pruning_keeps_the_latest_per_pilot_collection_and_protects_main(monkeypatch):
    pilot = [_Art("ckpt-ft-b2:v0", ["step-250"], 250), _Art("ckpt-ft-b2:v1", ["step-500"], 500),
             _Art("ckpt-ft-b2:v2", ["latest", "step-750"], 750)]
    _sink(monkeypatch, "ft-b2", pilot).prune()
    assert [a.deleted for a in pilot] == [True, True, False]              # one version stays: the run's newest
    main = [_Art("ckpt-main:v100", ["step-25000"], 25000), _Art("ckpt-main:v101", ["latest", "step-25100"], 25100)]
    _sink(monkeypatch, "main", main).prune()                              # a resumed main run: the start is kept
    assert [a.deleted for a in main] == [False, False]


def check_fetching_into_a_protected_dir_is_refused_before_any_network(tmp_path):
    prot, data = _copy(tmp_path)
    cfg = tiny_cfg(protected_paths=[str(prot)])
    for dest in (prot, prot / "state.pt"):
        with pytest.raises(C.Protected):
            D.fetch(cfg, "ckpt-main:step-25000", dest)
    with pytest.raises(C.Protected):
        D.ensure(cfg, prot / "diag.json", "diag:latest")
    _intact(prot, data)
