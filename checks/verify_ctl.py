"""scripts/colab_ctl.py `wait`: a failed or slow status poll never stops a running job's session; it is stopped only
once the job is over (or the wait deadline passed). The Colab CLI is replaced by stubs."""
import importlib.util
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "colab_ctl.py"


@pytest.fixture
def ctl(monkeypatch):
    spec = importlib.util.spec_from_file_location("colab_ctl", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.calls = []
    monkeypatch.setattr(m, "cmd_pull", lambda a=None: m.calls.append("pull"))
    monkeypatch.setattr(m, "cmd_stop", lambda a=None: m.calls.append("stop"))
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    return m


def _polls(ctl, monkeypatch, seq):
    it = iter(seq)

    def status(a=None):
        v = next(it)
        if isinstance(v, Exception):
            raise v
        return '{"state": "%s"}' % v
    monkeypatch.setattr(ctl, "cmd_status", status)


ARGS = dict(poll=1, max_hours=1, keep=False)
TIMEOUT = subprocess.TimeoutExpired("colab", 180)


def check_poll_errors_are_retried_then_the_finished_job_is_stopped(ctl, monkeypatch):
    _polls(ctl, monkeypatch, [TIMEOUT, RuntimeError("colab exec rc=1"), "ALIVE", TIMEOUT, "EXITED"])
    ctl.cmd_wait(Namespace(**ARGS))
    assert ctl.calls == ["pull", "stop"]


def check_a_poll_that_keeps_failing_leaves_the_session_running(ctl, monkeypatch):
    _polls(ctl, monkeypatch, [TIMEOUT] * ctl.POLL_FAILS)
    with pytest.raises(subprocess.TimeoutExpired):
        ctl.cmd_wait(Namespace(**ARGS))
    assert ctl.calls == []


def check_the_deadline_stops_and_keep_does_not(ctl, monkeypatch):
    _polls(ctl, monkeypatch, ["ALIVE", "ALIVE"])
    ctl.cmd_wait(Namespace(**ARGS, deadline_s=-1))
    assert ctl.calls == ["pull", "stop"]
    ctl.calls.clear()
    _polls(ctl, monkeypatch, ["EXITED"])
    ctl.cmd_wait(Namespace(**{**ARGS, "keep": True}))
    assert ctl.calls == ["pull"]
