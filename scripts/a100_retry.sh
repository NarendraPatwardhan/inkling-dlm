#!/bin/bash
# Request a Colab A100 until one is held. Only A100 STANDARD (40 GB) and A100 HIGH_RAM (80 GB);
# never any other GPU. Never unassigns or stops a held A100.
# On acquire: write outputs/colab/a100-acquired.json and start the gates (no training) in
# tmux session inkling-a100-gates. W&B key is uploaded file-to-file and never printed.
#
#   scripts/a100_retry.sh             # retry loop (run in tmux inkling-a100-retry)
#   scripts/a100_retry.sh --run-gates # started automatically on acquire
set -u
export TZ=Europe/Rome
cd "$(dirname "$0")/.."

CPY=${COLAB_PY:-$HOME/.local/share/uv/tools/google-colab-cli/bin/python}
PY=${PYTHON:-.venv/bin/python}
ASSIGN=scripts/colab_assign.py
LOG=outputs/colab/a100-retry.log
MARKER=outputs/colab/a100-acquired.json
SESSION=inkling-a100
GATES_TMUX=inkling-a100-gates
GATES_COMMIT=${GATES_COMMIT:-4453478abc550e5dc4f3a6429c99009a793b31ab}
READ_S=${READ_S:-60}
POLL_S=${POLL_S:-90}
COOLDOWN=${COOLDOWN:-75}
COOLDOWN_STEP=15

mkdir -p outputs/colab

log() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$*" | tee -a "$LOG"; }

# 0 if an A100 is already assigned server-side (any shape). Prints endpoints.
a100_live() {
  "$CPY" - << 'PY'
from colab_cli.client import Accelerator
from colab_cli.common import state
live = [a for a in state.client.list_assignments() if a.accelerator == Accelerator.A100]
if not live:
    raise SystemExit(1)
for a in live:
    print(a.endpoint)
PY
}

# Adopt/reuse into SESSION without a new POST if an A100 is already assigned.
adopt_if_held() {
  if a100_live >/dev/null; then
    "$CPY" "$ASSIGN" --session "$SESSION" --gpu A100 --read-timeout 30 --poll 5
    return $?
  fi
  return 1
}

write_marker() {
  local how="$1" shape="$2" gpu_name="$3" mem_mib="$4"
  "$CPY" - "$MARKER" "$SESSION" "$how" "$shape" "$gpu_name" "$mem_mib" << 'PY'
import json, sys, datetime
path, session, how, shape, gpu_name, mem = sys.argv[1:]
doc = {
    "t": datetime.datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z"),
    "session": session,
    "accelerator": "A100",
    "shape": shape,
    "how": how,
    "gpu_name": gpu_name,
    "mem_mib": int(mem) if str(mem).isdigit() else mem,
}
open(path, "w").write(json.dumps(doc, indent=2) + "\n")
print(json.dumps(doc))
PY
}

gpu_smi() {
  # colab exec takes --timeout and -f; it does not accept a remote argv.
  local f
  f=$(mktemp /tmp/inkling-smi.XXXXXX.py)
  printf '%s\n' "import subprocess" "print(subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip())" >"$f"
  colab exec -s "$SESSION" --timeout 120 -f "$f"
  rm -f "$f"
}

# mem_limit_gb for gates: 36 on a 40 GB card (existing budget); 92% of device GB on 80 GB.
mem_limit_for() {
  local mem_mib="$1"
  "$CPY" -c "m=int('$mem_mib') or 40960; gb=m*1048576/1e9; print(36 if m < 70000 else round(0.92*gb, 2))"
}

run_gates() {
  # Runs in tmux inkling-a100-gates. The A100 is never stopped, even if this fails.
  local mem_mib="${1:-0}" shape="${2:-UNKNOWN}"
  export INKLING_SESSION="$SESSION"
  log "gates: nvidia-smi (shape=$shape mem_mib=$mem_mib)"
  local smi="" f
  f=$(mktemp /tmp/inkling-smi.XXXXXX.py)
  printf '%s\n' "import subprocess" "print(subprocess.run(['nvidia-smi'],capture_output=True,text=True).stdout)" >"$f"
  smi=$(colab exec -s "$SESSION" --timeout 120 -f "$f" 2>&1) || true
  rm -f "$f"
  printf '%s\n' "$smi" | tee -a "$LOG"
  if [ "$mem_mib" = "0" ] || [ -z "$mem_mib" ]; then
    local line
    line=$(gpu_smi 2>/dev/null | tail -1 || true)
    mem_mib=${line##*,}
    mem_mib=${mem_mib// /}
  fi
  local lim
  lim=$(mem_limit_for "${mem_mib:-40960}")
  # colab_ctl.py is read from disk here; a retry-loop that started earlier will
  # pick up push/keepalive fixes automatically on the next acquire.
  log "gates: push commit=$GATES_COMMIT mem_limit_gb=$lim (W&B key file-to-file, not printed)"
  if ! "$PY" scripts/colab_ctl.py push --commit "$GATES_COMMIT" >>"$LOG" 2>&1; then
    log "gates: push failed; A100 is still held (session $SESSION)"
    return 1
  fi
  log "gates: launch (no training)"
  if ! "$PY" scripts/colab_ctl.py launch gates --config configs/a100-gates.yaml --keep \
        "mem_limit_gb=$lim" "tags=gates,a100"; then
    log "gates: launch failed; A100 is still held (session $SESSION)"
    return 1
  fi
  log "gates: wait --keep (session will not be stopped)"
  "$PY" scripts/colab_ctl.py wait --keep --max-hours 2
  log "gates: wait finished; A100 still held"
}

on_acquired() {
  local how="$1" shape="$2"
  log "ACQUIRED A100 session=$SESSION how=$how shape=$shape"
  local gpu_name="A100" mem_mib="0" line
  line=$(gpu_smi 2>/dev/null | tail -1 || true)
  if [ -n "$line" ]; then
    gpu_name=${line%%,*}
    mem_mib=${line##*,}
    gpu_name=$(printf '%s' "$gpu_name" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
    mem_mib=${mem_mib// /}
  fi
  write_marker "$how" "$shape" "$gpu_name" "${mem_mib:-0}" | tee -a "$LOG"
  log "A100 held; starting $GATES_TMUX; retry loop will now exit"
  if tmux has-session -t "$GATES_TMUX" 2>/dev/null; then
    log "gates tmux $GATES_TMUX already running; not starting a second one"
  else
    tmux new-session -d -s "$GATES_TMUX" "export TZ=Europe/Rome; cd $(pwd) && exec $0 --run-gates ${mem_mib:-0} $shape"
    log "started tmux $GATES_TMUX"
  fi
}

# --- entry points ---
if [ "${1:-}" = "--run-gates" ]; then
  run_gates "${2:-0}" "${3:-UNKNOWN}"
  exit $?
fi

# Never unassign/stop an A100 if this loop is killed.
trap 'log "retry loop received signal; not touching any assignment"; exit 1' INT TERM HUP

log "=== A100 retry loop start pid=$$ read=${READ_S}s poll=${POLL_S}s cooldown=${COOLDOWN}s ==="
log "accelerators: A100 STANDARD (40 GB) and A100 HIGH_RAM (80 GB) only; session=$SESSION"
log "gates commit=$GATES_COMMIT"

if [ -f "$MARKER" ]; then
  log "marker already present: $MARKER"
  if adopt_if_held; then
    on_acquired "reused" "EXISTING"
    exit 0
  fi
  log "marker present but no live A100; continuing retries"
fi

if adopt_if_held; then
  on_acquired "adopted" "EXISTING"
  exit 0
fi

i=0
while true; do
  if adopt_if_held; then
    on_acquired "adopted" "EXISTING"
    exit 0
  fi
  i=$((i + 1))
  if [ $((i % 2)) -eq 1 ]; then
    shape=STANDARD
    hm=()
  else
    shape=HIGH_RAM
    hm=(--high-mem)
  fi
  log "=== attempt $i A100 $shape (read ${READ_S}s poll ${POLL_S}s) ==="
  set +e
  "$CPY" "$ASSIGN" --session "$SESSION" --gpu A100 "${hm[@]}" --read-timeout "$READ_S" --poll "$POLL_S" 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  log "attempt $i A100 $shape rc=$rc"
  if [ "$rc" -eq 0 ] || adopt_if_held; then
    how=new
    [ "$rc" -eq 0 ] || how=adopted
    on_acquired "$how" "$shape"
    exit 0
  fi
  # Cooldown, watching for a late assignment so we do not POST again while one may still land.
  end=$(( $(date +%s) + COOLDOWN ))
  log "cooldown ${COOLDOWN}s; watching for a late A100"
  while [ "$(date +%s)" -lt "$end" ]; do
    if adopt_if_held; then
      on_acquired "late" "$shape"
      exit 0
    fi
    sleep "$COOLDOWN_STEP"
  done
done
