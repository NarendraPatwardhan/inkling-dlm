#!/usr/bin/env python3
"""Run inkling-dlm jobs on a Colab GPU from a shell, detached, with the session stopped as soon as the job ends.

  python scripts/colab_ctl.py up                 # balance, then any A100 (40 GB is enough with packed experts)
  python scripts/colab_ctl.py push [--commit SHA]  # clone the public repo at SHA on the VM, install, upload the W&B key
  python scripts/colab_ctl.py launch gates [--config configs/a100-gates.yaml] [key=value ...]
  python scripts/colab_ctl.py status             # ALIVE/EXITED + GPU + log tail
  python scripts/colab_ctl.py wait               # poll until the job exits, pull logs/results, STOP, balance
  python scripts/colab_ctl.py stop               # stop the session now, balance
  python scripts/colab_ctl.py keepalive          # (re)start the kernel heartbeat + box keepalive (launch does this)
  python scripts/colab_ctl.py gates              # up -> push -> launch gates -> wait (the first A100 stage)

Secrets: the W&B key goes file -> file (`colab upload`), is read by the job at runtime, and is never printed or put in
exec'd code (the CLI keeps exec history). The main training run is launched only with `launch train --approved`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SID = os.environ.get("INKLING_SESSION", "inkling-a100")
J = "/content/inkling-dlm"                       # repo checkout on the VM
JOB = "/content/job"                             # logs and markers
REPO_URL = "https://github.com/NarendraPatwardhan/inkling-dlm.git"
COLAB = [os.path.expanduser("~/.local/bin/colab"), "--auth", "oauth2"]
WANDB_KEY = Path(os.environ.get("WANDB_KEY_FILE", "~/.config/wandb/key")).expanduser()
HF_TOKEN = Path("~/.cache/huggingface/token").expanduser()
OUT = ROOT / "outputs" / "colab"                 # gitignored


def colab(*a, timeout=None, capture=False):
    return subprocess.run(COLAB + list(a), timeout=timeout, capture_output=capture, text=True)


def exec_code(code: str, t: int = 120) -> str:
    """One `colab exec`, serialised with every other exec on the box (scripts/keepalive.sh takes the same lock): two
    clients on one kernel drop each other's websocket ("Connection was lost", 22:11 and 22:21 on 2026-12-04)."""
    import fcntl
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        name = f.name
    OUT.mkdir(parents=True, exist_ok=True)
    lock = open(OUT / "exec.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        r = colab("exec", "-s", SID, "-f", name, "--timeout", str(t), timeout=t + 90, capture=True)
        out = (r.stdout or "") + (r.stderr or "")
        if r.returncode:
            raise RuntimeError(f"colab exec rc={r.returncode}\n{out[-2000:]}")
        return out
    finally:
        lock.close()
        os.unlink(name)


# Colab reclaims a runtime ~22-24 min after the kernel's last activity, whatever runs under nohup (2026-12-04: the box
# froze at 22:31, its keepalive with it, and the A100 vanished at 22:53 mid-training). This thread lives in the
# kernel itself and prints every 60 s, so the kernel keeps producing output with no client attached. Idempotent.
HEARTBEAT = """
import threading, time
def _inkling_heartbeat():
    while True:
        time.sleep(60)
        print("[heartbeat]", time.strftime("%H:%M:%S"), flush=True)
if not any(t.name == "inkling-heartbeat" for t in threading.enumerate()):
    threading.Thread(target=_inkling_heartbeat, name="inkling-heartbeat", daemon=True).start()
print("heartbeat", [t.name for t in threading.enumerate() if t.name == "inkling-heartbeat"])
"""


def start_keepalive():
    """Kernel heartbeat thread + the box-side loop (scripts/keepalive.sh; a second copy exits at once)."""
    print(exec_code(HEARTBEAT, 60).strip(), flush=True)
    subprocess.Popen(["bash", str(ROOT / "scripts" / "keepalive.sh")], stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                     env=dict(os.environ, INKLING_SESSION=SID))


def _parse_push_poll(out: str) -> dict:
    for line in out.splitlines():
        if line.startswith("{") and '"exit"' in line:
            try:
                return json.loads(line)
            except ValueError:
                pass
    return {}


def _usage(field: str) -> float | None:
    r = colab("usage", capture=True)
    for line in (r.stdout or "").splitlines():
        if field in line.lower():
            try:
                return float(line.split(":")[1].split()[0].split("/")[0])
            except (IndexError, ValueError):
                pass
    return None


def balance() -> float | None:
    return _usage("balance")


def burn_rate() -> float | None:
    return _usage("usage rate")


def gpu_info() -> tuple[str, int]:
    out = exec_code("import subprocess;print('GPU=' + subprocess.run(['nvidia-smi','--query-gpu=name,memory.total',"
                    "'--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip())", 90)
    line = next((l for l in out.splitlines() if l.startswith("GPU=")), "GPU=unknown,0")[4:]
    name, _, mem = line.rpartition(",")
    try:
        return name.strip(), int(mem)
    except ValueError:
        return line, 0


def ledger(event: str, **kw):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "ledger.jsonl", "a") as f:
        f.write(json.dumps(dict(t=time.strftime("%Y-%m-%dT%H:%M:%S%z"), event=event, session=SID, **kw)) + "\n")


CANDIDATES = {                                   # tried in order: the standard shape, then high-RAM
    "A100": [("A100", False), ("A100", True)],
}
MIN_MIB = 39_000                                 # a 40 GB A100 reports 40960 MiB


CPY = os.environ.get("COLAB_PY", os.path.expanduser("~/.local/share/uv/tools/google-colab-cli/bin/python"))


def assign(gpu: str, hm: bool) -> int:
    """scripts/colab_assign.py: reuse/adopt/request, long read timeout, polls a timed-out POST (see its docstring)."""
    cmd = [CPY, str(ROOT / "scripts/colab_assign.py"), "--session", SID, "--gpu", gpu] + (["--high-mem"] if hm else [])
    try:
        return subprocess.run(cmd, timeout=1500).returncode       # its own bound: 600 s read + 600 s poll
    except subprocess.TimeoutExpired:
        return 5


def orphans(*flags) -> int:
    return subprocess.run([CPY, str(ROOT / "scripts/colab_orphans.py"), *flags], timeout=300).returncode


def cmd_up(a):
    """Get an A100 (40 or 80 GB). Anything smaller is released at once. A card a timed-out assign left is adopted."""
    b = balance()
    print(f"balance before: {b} CU", flush=True)
    ledger("up", balance=b)
    for gpu, hm in CANDIDATES[a.gpu]:
        if hm and not a.high_mem:
            continue
        print(f"=== trying {gpu}{' high-mem' if hm else ''} ===", flush=True)
        rc = assign(gpu, hm)
        if rc != 0:
            if SID in (colab("sessions", capture=True).stdout or ""):
                rc = 0                                            # landed anyway: use it
            else:
                ledger("assign_failed", gpu=gpu, high_mem=hm, rc=rc)
                if rc == 5:                                       # POST timed out: a card may still land; a second
                    break                                         # POST now could get two. Next try adopts it.
                continue
        orphans("--unassign", "--all")                            # we hold ours; release any extra card at once
        name, mem = gpu_info()
        rate = burn_rate()
        print(f"got {name} {mem} MiB, burn rate {rate} CU/h", flush=True)
        ledger("assigned", gpu=name, mem_mib=mem, rate=rate, high_mem=hm)
        if mem >= MIN_MIB:
            a.rate, a.gpu_name = rate, name
            return
        print(f"card under {MIN_MIB} MiB: releasing it", flush=True)
        colab("stop", "-s", SID, timeout=180)
    raise SystemExit("no A100 available")


def cmd_push(a):
    """Clone, install and prefetch on the VM without holding one long `colab exec`.

    google-colab-cli 0.8.0 has no keep-alive daemon (removed 2026-09-25). The backend
    reclaims CLI sessions after ~24 minutes unless there is fresh kernel activity
    (docs/01_session_management.md, discussion #219). A single 900s exec with captured
    output produced almost no activity and both A100s today were dropped at that mark,
    mid-push. Setup is started with nohup and polled every 30s by a short exec, which
    also streams /content/job/push.log.
    """
    sha = a.commit or subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                     text=True).stdout.strip()
    # Sequential steps: do not run snapshot_download next to pip/git (contention),
    # and never prompt on a headless git clone of the Unsloth pins.
    bash = f"""#!/bin/bash
set -eu
export GIT_TERMINAL_PROMPT=0 PIP_NO_INPUT=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
JOB={JOB}
J={J}
SHA={sha}
REPO={REPO_URL}
MODEL=thinkingmachines/Inkling-2-Mini
REV=b85c3cfa615fc413cc9af3379f491b963f3b586a
LOG=$JOB/push.log
mkdir -p "$JOB"
echo $$ > "$JOB/push.pid"
rm -f "$JOB/push.exit"
exec >>"$LOG" 2>&1
trap 'echo $? > "$JOB/push.exit"' EXIT
step() {{ printf '%s %s\\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }}
step "push start commit=$SHA"
if [ -f "$JOB/run.pid" ]; then
  kill -9 "-$(cat "$JOB/run.pid")" 2>/dev/null || kill -9 "$(cat "$JOB/run.pid")" 2>/dev/null || true
fi
step "clone"
rm -rf "$J"
git clone -q "$REPO" "$J"
git -C "$J" checkout -q "$SHA"
git -C "$J" rev-parse HEAD
step "pip install -e ."
python -m pip install -q -e "$J"
step "pip install unsloth pins --no-deps (keeps transformers 5.24)"
timeout 600 python - <<"PY"
import subprocess, sys
from inkling_dlm.constants import UNSLOTH
pins = [p for p in UNSLOTH if p.strip()]
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *pins])
print("unsloth", [p.rsplit("@", 1)[-1][:9] for p in pins], "->", r.returncode)
raise SystemExit(r.returncode)
PY
step "causal-conv1d (optional fused kernels; on failure the PyTorch reference path is used)"
{{ python -m pip install -q packaging ninja && timeout 900 python -m pip install -q --no-build-isolation --no-deps "causal-conv1d>=1.5"; }} \
  || echo "causal-conv1d unavailable -> PyTorch reference path"
python -c "from inkling_dlm.conv import log_conv_path; log_conv_path()"
step "import check"
python -c "import torch, transformers, peft, triton; print(torch.__version__, transformers.__version__, peft.__version__, triton.__version__)"
python -c "import inkling_dlm.quant as q; print(q.IMPL)"
step "prefetch $MODEL @$REV"
python -c "from huggingface_hub import snapshot_download as s; s('$MODEL', revision='$REV'); print('PREFETCH DONE')"
step "push done"
"""
    start = (
        "import os, stat, subprocess\n"
        f"job, script = {JOB!r}, {bash!r}\n"
        "os.makedirs(job, exist_ok=True)\n"
        "pidp = os.path.join(job, 'push.pid')\n"
        "try:\n"
        "    os.kill(int(open(pidp).read()), 9)\n"
        "except Exception:\n"
        "    pass\n"
        "for f in ('push.exit', 'push.pid'):\n"
        "    p = os.path.join(job, f)\n"
        "    os.path.exists(p) and os.remove(p)\n"
        "path = os.path.join(job, 'push.sh')\n"
        "open(path, 'w').write(script)\n"
        "os.chmod(path, stat.S_IRWXU)\n"
        "log = open(os.path.join(job, 'push.log'), 'a')\n"
        "subprocess.Popen(['nohup', 'bash', path], stdin=subprocess.DEVNULL, stdout=log,"
        " stderr=subprocess.STDOUT, start_new_session=True)\n"
        "print('push started')\n"
    )
    print(exec_code(start, 60), flush=True)
    poll = (
        "import json, os\n"
        f"job = {JOB!r}\n"
        "logp, exp, pidp = job + '/push.log', job + '/push.exit', job + '/push.pid'\n"
        "ex = open(exp).read().strip() if os.path.exists(exp) else None\n"
        "alive = False\n"
        "try:\n"
        "    os.kill(int(open(pidp).read()), 0)\n"
        "    alive = True\n"
        "except Exception:\n"
        "    pass\n"
        "n = os.path.getsize(logp) if os.path.exists(logp) else 0\n"
        "tail = ''\n"
        "if n:\n"
        "    tail = '\\n'.join(open(logp, errors='replace').read().splitlines()[-40:])\n"
        "print(json.dumps({'exit': ex, 'alive': alive, 'log_bytes': n}))\n"
        "print('--- log ---')\n"
        "print(tail)\n"
    )
    deadline, interval = time.time() + 5400, 30
    while True:
        time.sleep(interval)
        out = exec_code(poll, 45)
        print(out, flush=True)
        st = _parse_push_poll(out)
        ex = st.get("exit")
        if ex == "0" or ex == 0:
            break
        if ex not in (None, ""):
            raise SystemExit(f"push failed rc={ex}")
        if time.time() >= deadline:
            raise SystemExit("push timed out")
        if st.get("alive") is False and ex in (None, ""):
            raise SystemExit("push process died without an exit marker")
    if WANDB_KEY.is_file():
        colab("upload", "-s", SID, str(WANDB_KEY), "/content/wandb.key", timeout=120)
        print("W&B key uploaded file-to-file (not printed)", flush=True)
    else:
        raise SystemExit("no W&B key file on the box: set WANDB_KEY_FILE")
    if HF_TOKEN.is_file():
        colab("upload", "-s", SID, str(HF_TOKEN), "/content/hf.token", timeout=120)
    ledger("push", commit=sha)


def cmd_launch(a):
    if a.job == "main":                          # train -> sanity, states uploaded to W&B (scripts/vm_main.sh)
        if not a.approved:
            raise SystemExit("launch main needs --approved (the owner's go for the main run)")
        job = ["bash", "scripts/vm_main.sh", *a.overrides]
    else:
        job = ["python", "-m", "inkling_dlm", a.job, "--config", a.config]
        if a.approved:
            job.append("--approved")
        job += a.overrides
    code = f'''
import os, subprocess, shlex
J, JOB = {J!r}, {JOB!r}
os.makedirs(JOB, exist_ok=True)
for f in ("run.exit", "run.pid"):
    p = os.path.join(JOB, f)
    os.path.exists(p) and os.remove(p)
env = dict(os.environ, PYTHONUNBUFFERED="1", WANDB_KEY_FILE="/content/wandb.key", WANDB_DIR="/content/wandb",
           HF_HUB_ENABLE_HF_TRANSFER="0")
if os.path.exists("/content/hf.token"):
    env["HF_TOKEN_PATH"] = "/content/hf.token"
os.makedirs("/content/wandb", exist_ok=True)
cmd = {job!r}
script = f"echo $$ > {{JOB}}/run.pid; cd {{J}} && " + " ".join(shlex.quote(c) for c in cmd) + f" > {{JOB}}/run.log 2>&1; echo $? > {{JOB}}/run.exit"
subprocess.Popen(["nohup", "bash", "-c", script], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                 stderr=subprocess.DEVNULL, start_new_session=True)
print("launched", cmd)
'''
    print(exec_code(code, 60), flush=True)
    ledger("launch", job=job)
    start_keepalive()


STATUS = r'''
import json, os, subprocess
JOB = "%(JOB)s"
ex = open(JOB + "/run.exit").read().strip() if os.path.exists(JOB + "/run.exit") else None
alive = False
try:
    pid = int(open(JOB + "/run.pid").read()); os.kill(pid, 0); alive = True
except Exception:
    pass
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                      "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
print(json.dumps({"state": "EXITED" if ex is not None else ("ALIVE" if alive else "DEAD"), "exit": ex, "gpu": gpu}))
if os.path.exists(JOB + "/run.log"):
    print("--- log ---"); print("\n".join(open(JOB + "/run.log", errors="replace").read().splitlines()[-25:]))
'''


def cmd_status(a=None) -> str:
    out = exec_code(STATUS % {"JOB": JOB}, 90)
    print(out, flush=True)
    return out


def _state(out: str):
    for line in out.splitlines():
        if line.startswith("{") and '"state"' in line:
            try:
                return json.loads(line)["state"]
            except ValueError:
                pass
    return None


def cmd_pull(a=None):
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("run.log", "run.exit", "sanity.log", "sanity.exit", "train.exit"):     # the last three: vm_main.sh only
        colab("download", "-s", SID, f"{JOB}/{name}", str(OUT / name), timeout=180, capture=True)
    # run directories on the VM disk (configs/a100-gates.yaml, configs/a100.yaml). Full rolling states stay on W&B
    # while a run is in progress; when it finishes they are replaced by a weights-only artifact, and collect() below
    # copies everything needed for final eval into outputs/ft/.
    for rd in ("/content/inkling-dlm/runs/gates", "/content/runs/main"):
        for f in ("gates.json", "sanity.json", "loopcd.json"):
            colab("download", "-s", SID, f"{rd}/{f}", str(OUT / f"{Path(rd).name}-{f}"), timeout=120,
                  capture=True)
    # round-2 results already written on the VM keep dir (best effort; collect() is the sha256-checked source)
    keep_vm = f"{J}/outputs/ft"
    try:
        colab("download", "-s", SID, keep_vm, str(ROOT / "outputs" / "ft"), timeout=600, capture=True)
    except Exception as e:
        print(f"VM keep dir not downloaded ({type(e).__name__}); will collect from W&B", flush=True)
    try:
        if str(ROOT / "src") not in sys.path:
            sys.path.insert(0, str(ROOT / "src"))
        from inkling_dlm.durable import collect
        from inkling_dlm.config import load_config
        cfg = load_config(ROOT / "configs" / "a100.yaml")
        print("collect from W&B ->", collect(cfg), flush=True)
    except Exception as e:
        print(f"collect from W&B failed: {type(e).__name__}: {e}", flush=True)
    print(f"pulled -> {OUT}", flush=True)


def cmd_stop(a=None):
    colab("stop", "-s", SID, timeout=180)
    colab("sessions")
    b = balance()
    print(f"balance after: {b} CU", flush=True)
    ledger("stop", balance=b)


POLL_FAILS = 10                                  # consecutive failed status polls before wait gives up


def cmd_wait(a):
    """Poll until the job is over, then pull its files and (unless --keep) stop the session. The session is stopped
    only when the job is confirmed over or the wait deadline (the CU cap) passed: one slow or failed status poll
    killed the VM mid-sweep once (2026-12-07 02:11), so a poll error is retried, and if the poll keeps failing the
    session is left running (`colab_ctl.py stop` ends it)."""
    t0 = time.time()
    over, fails = False, 0
    try:
        while True:
            try:
                st = _state(cmd_status())
                fails = 0
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                fails += 1
                print(f"status poll failed ({fails}/{POLL_FAILS}): {str(e)[-300:]}", flush=True)
                if fails >= POLL_FAILS:
                    raise
                st = None
            if st in ("EXITED", "DEAD"):
                over = True
                break
            if time.time() - t0 > getattr(a, "deadline_s", a.max_hours * 3600):
                print("max wait reached", flush=True)
                over = True
                break
            time.sleep(a.poll)
        try:
            cmd_pull()
        except (RuntimeError, subprocess.TimeoutExpired) as e:        # the logs and results are also in W&B
            print(f"pull failed: {str(e)[-300:]}", flush=True)
    finally:
        if over and not a.keep:
            cmd_stop()
        elif not over:
            print(f"job not confirmed over: session {SID} left running (python scripts/colab_ctl.py stop)", flush=True)


def cmd_gates(a):
    """The first GPU stage: every gate. No training. The A100 session is kept afterwards, pass or fail."""
    t_up = time.time()
    cmd_up(a)
    a.keep = True
    try:
        cmd_push(a)
        rate = max(r for r in (a.rate, burn_rate(), 8.88) if r)          # 8.88: measured A100 80 GB rate
        end = t_up + a.cu_budget / rate * 3600 - 240                     # margin for pull + stop
        print(f"budget {a.cu_budget} CU at {rate} CU/h -> job must end within {(end - time.time()) / 60:.0f} min",
              flush=True)
        ledger("budget", rate=rate, cu_budget=a.cu_budget, minutes_left=(end - time.time()) / 60)
        if end - time.time() < 600:
            raise SystemExit("not enough budget left for the gates")
        gpu_tag = "a100-40gb" if "40GB" in a.gpu_name.replace(" ", "") else "a100"
        a.job, a.approved = "gates", False
        a.overrides = list(a.overrides) + [f"cu_per_hour={rate}", f"tags=gates,{gpu_tag}"]
        cmd_launch(a)
    except BaseException:
        ledger("kept", session=SID, note="gates setup failed; A100 held")
        raise
    a.deadline_s = max(60.0, end - time.time())
    cmd_wait(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["up", "push", "launch", "status", "wait", "pull", "stop", "gates", "keepalive"])
    ap.add_argument("job", nargs="?", default="gates")
    ap.add_argument("overrides", nargs="*")
    ap.add_argument("--gpu", default="A100", choices=sorted(CANDIDATES))
    ap.add_argument("--cu-budget", dest="cu_budget", type=float, default=5.0)
    ap.add_argument("--high-mem", dest="high_mem", action="store_true", default=True)
    ap.add_argument("--no-high-mem", dest="high_mem", action="store_false")
    ap.add_argument("--commit", default=None)
    ap.add_argument("--config", default="configs/a100-gates.yaml")
    ap.add_argument("--approved", action="store_true")
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--max-hours", dest="max_hours", type=float, default=1.0)
    ap.add_argument("--keep", action="store_true", help="do not stop the session after wait")
    a = ap.parse_args()
    {"up": cmd_up, "push": cmd_push, "launch": cmd_launch, "status": cmd_status, "wait": cmd_wait, "pull": cmd_pull,
     "stop": cmd_stop, "gates": cmd_gates, "keepalive": lambda a: start_keepalive()}[a.cmd](a)


if __name__ == "__main__":
    main()
