"""Weights-only finalize, the local keep directory, and eval/pick from those files alone. The real step-25000 file
is only stat'ed; every write goes to tmp paths."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from conftest import tiny_cfg
from inkling_dlm import checkpoint as C
from inkling_dlm import durable as D
from inkling_dlm.checkpoint import load_weights, save_weights, sha256
from inkling_dlm.stages import final_lite, pick

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "outputs" / "ckpts" / "step-25000"


def _cfg(tmp, **over):
    keep = tmp / "ft"
    return tiny_cfg(keep_dir=str(keep), protected_paths=[str(REAL), str(keep)],
                    run_dir=str(tmp / "run"), stage_dir=str(tmp / "stage"), name="ft-b2", **over)


def _pm():
    return torch.nn.Linear(4, 4)


def check_save_and_load_weights_round_trip(tmp_path):
    cfg, pm = _cfg(tmp_path), _pm()
    with torch.no_grad():
        pm.weight.fill_(1.25)
    dest = save_weights(pm, tmp_path / "w", 1000, cfg, extra={"note": "x"})
    assert (dest / "weights.pt").exists() and json.loads((dest / "meta.json").read_text())["step"] == 1000
    assert json.loads((dest / "meta.json").read_text())["sha256"] == sha256(dest / "weights.pt")
    other = torch.nn.Linear(4, 4)
    with torch.no_grad():
        other.weight.zero_()
    out = load_weights(other, dest)
    assert out["step"] == 1000 and torch.equal(other.weight, pm.weight)
    out2 = load_weights(torch.nn.Linear(4, 4), dest / "weights.pt")
    assert out2["step"] == 1000


def check_load_weights_still_reads_a_full_state(tmp_path):
    pm, opt = _pm(), None
    lin = torch.nn.Linear(4, 4)
    with torch.no_grad():
        lin.weight.fill_(0.5)
    opt = torch.optim.SGD(lin.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    cfg = _cfg(tmp_path)
    C.save_state(cfg, SimpleNamespace(named_parameters=lambda: lin.named_parameters()), opt, sched, 7)
    dest = Path(cfg.run_dir) / "state-000007"
    other = torch.nn.Linear(4, 4)
    out = load_weights(other, dest)
    assert out["step"] == 7 and torch.equal(other.weight, lin.weight)


def check_keep_files_are_protected_and_not_overwritten(tmp_path):
    cfg = _cfg(tmp_path)
    src = tmp_path / "a.json"
    src.write_text('{"ok": 1}')
    dest = D.keep_files("diag", [src], cfg)
    kept = dest / "a.json"
    assert kept.read_text() == '{"ok": 1}'
    with pytest.raises(C.Protected):
        C.rmtree(dest, cfg)
    with pytest.raises(C.Protected):
        C.rmtree(kept, cfg)
    with pytest.raises(C.Protected):
        C.rmtree(Path(cfg.keep_dir), cfg)
    # same digest is left alone
    src2 = tmp_path / "b.json"
    src2.write_text('{"ok": 1}')
    src2 = src2.rename(tmp_path / "a.json") if False else src2
    (tmp_path / "a2.json").write_text('{"ok": 1}')
    D.keep_files("diag", [tmp_path / "a2.json"], cfg)
    assert kept.read_text() == '{"ok": 1}'
    # different bytes are refused
    (tmp_path / "a3.json").write_text('{"ok": 2}')
    # keep_files copies to dest/a3.json, not over a.json; to test overwrite, place onto kept
    incoming = tmp_path / "inc"
    incoming.mkdir()
    (incoming / "a.json").write_text('{"ok": 2}')
    with pytest.raises(C.Protected):
        C.place(incoming / "a.json", kept, cfg)
    assert kept.read_text() == '{"ok": 1}'


def check_drop_full_states_prunes_a_pilot_and_protects_main(monkeypatch):
    class Art:
        def __init__(self, name, aliases, step=None):
            self.name, self.aliases, self.metadata, self.deleted = name, list(aliases), {"step": step}, False

        def delete(self, delete_aliases=False):
            self.deleted = True

    pilot = [Art("ckpt-ft-b2:v0", ["step-250"], 250), Art("ckpt-ft-b2:v1", ["latest", "step-500"], 500)]
    main = [Art("ckpt-main:v100", ["step-25000", "latest"], 25000)]

    def api(cfg):
        class A:
            def artifacts(self, kind, path):
                return main if path.endswith("/ckpt-main") else pilot
        return A()
    monkeypatch.setattr(D, "_api", api)
    D.drop_full_states(tiny_cfg(name="ft-b2"))
    assert all(a.deleted for a in pilot)
    D.drop_full_states(tiny_cfg(name="main"))
    assert not any(a.deleted for a in main)


def check_pick_and_final_lite_run_from_the_keep_dir(tmp_path):
    cfg = _cfg(tmp_path)
    keep = Path(cfg.keep_dir)
    for arm, kl, ce, gain in (("b1", 0.04, 1.2, 0.9), ("b2", 0.02, 1.1, 0.95), ("c", 0.02, 1.05, 0.7)):
        d = keep / f"ft-{arm}"
        d.mkdir(parents=True)
        (d / "lite-000010.json").write_text(json.dumps(
            {"lad/v2/kl_all": kl, "lad/v1/ce_ans": ce, "lad/v3/gain_all": gain}))
    (keep / "diag").mkdir(parents=True)
    (keep / "diag" / "diag.json").write_text(json.dumps({"lite": {"lad/v3/gain_all": 1.0, "lad/v2/kl_all": 0.05}}))
    arms = {a: final_lite(keep / f"ft-{a}") for a in ("a", "b1", "b2", "c", "d", "e")}
    out = pick(arms, json.loads((keep / "diag" / "diag.json").read_text())["lite"], parent_active=False)
    assert out["winner"] == "b2"          # c is dropped: V3 below b2
    assert arms["b2"]["lad/v2/kl_all"] == 0.02


def check_the_real_step_25000_is_still_read_only_and_untouched():
    if not (REAL / "state.pt").exists():
        pytest.skip("the real checkpoint is not on this machine")
    import stat
    before = (REAL / "state.pt").stat()
    with pytest.raises(C.Protected):
        C.rmtree(REAL)
    after = (REAL / "state.pt").stat()
    assert (before.st_size, before.st_mtime_ns, before.st_mode) == (after.st_size, after.st_mtime_ns, after.st_mode)
    assert not (after.st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
