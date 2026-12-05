#!/usr/bin/env bash
# Box-side keepalive for the Colab session: a short exec every 3 min (Colab reclaims a runtime ~22-24 min after the
# kernel's last activity). Second line of defence behind the kernel heartbeat thread (colab_ctl.py HEARTBEAT): the box
# itself can be frozen for hours, as on 2026-12-04 22:31, and this loop with it.
#   - one loop per session: flock on outputs/colab/keepalive-$SID.lock (a second copy exits at once)
#   - execs serialised with colab_ctl.py through outputs/colab/exec.lock (two clients drop each other's websocket)
#   - a failed exec is retried after 30 s, not 3 min; one-line log entries with date and zone
#   - stops when the session is gone; never assigns, adopts or stops anything
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$ROOT/outputs/colab
SID=${INKLING_SESSION:-inkling-a100}
COLAB=${COLAB:-$HOME/.local/bin/colab}
LOG=$OUT/keepalive.log
mkdir -p "$OUT"
exec 9>"$OUT/keepalive-$SID.lock"
flock -n 9 || { echo "$(date '+%F %T %Z') keepalive for $SID already running" >> "$LOG"; exit 0; }
echo $$ > "$OUT/keepalive.pid"
PY=$(mktemp --suffix .py)
trap 'rm -f "$PY"' EXIT
cat > "$PY" <<'P'
import subprocess
print("ka", subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv,noheader"],
                           capture_output=True, text=True).stdout.strip())
P
log() { echo "$(date '+%F %T %Z') $*" >> "$LOG"; }
log "start pid $$ session $SID"
fails=0
while true; do
  out=$(flock -w 300 "$OUT/exec.lock" timeout 150 "$COLAB" exec -s "$SID" --timeout 90 -f "$PY" 2>&1 9>&-)
  rc=$?
  ok=$(printf '%s\n' "$out" | grep '^ka ' | tail -1)
  if [ "$rc" -eq 0 ] && [ -n "$ok" ]; then
    log "OK ${ok#ka }"
    fails=0
    sleep 180 9>&-
    continue
  fi
  fails=$((fails + 1))
  if printf '%s' "$out" | grep -q "Session '$SID' not found\|appears to be lost"; then
    active=$("$COLAB" usage 2>&1 | grep -i "active" | tr -s ' ' | cut -c1-120)
    log "GONE: session $SID no longer exists locally; server says: ${active:-?}. Loop ends."
    exit 3
  fi
  log "FAIL $fails rc=$rc $(printf '%s\n' "$out" | grep -E 'Error|Exception|lost|Timeout' | tail -1 | tr -s ' ' | cut -c1-160)"
  sleep 30 9>&-
done
