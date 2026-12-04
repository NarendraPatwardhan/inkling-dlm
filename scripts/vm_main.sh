#!/usr/bin/env bash
# Main run on the Colab VM (launched detached by `colab_ctl.py launch main --approved`): train, resuming from the
# newest complete state in RUN, then sanity + the LoopCD sweep. States live on the VM disk and are mirrored to Drive
# every 2 min once /content/drive is mounted (`colab drivemount`), so a reclaim loses at most one save interval.
set -u
J=/content/inkling-dlm
JOB=/content/job
RUN=${RUN:-/content/runs/main}
DRIVE=/content/drive/MyDrive/inkling-dlm/runs/main
OV=(run_dir="$RUN" cache_dir=/content/cache "$@")
mkdir -p "$RUN" "$JOB"

mirror() {
  cp -f "$JOB/run.log" "$RUN/train.log" 2>/dev/null
  if mountpoint -q /content/drive; then
    mkdir -p "$DRIVE" && rsync -a --delete --exclude '*.partial' "$RUN/" "$DRIVE/" && date -u +%FT%TZ > "$JOB/mirror.ok"
  fi
}
( while true; do mirror; sleep 120; done ) &
MIRROR=$!

cd "$J"
python -m inkling_dlm train --config configs/a100.yaml --approved "${OV[@]}" 2>&1
rc=$?
echo "$rc" > "$JOB/train.exit"
if [ "$rc" -eq 0 ]; then
  python -m inkling_dlm sanity --config configs/a100.yaml "${OV[@]}" > "$JOB/sanity.log" 2>&1
  echo $? > "$JOB/sanity.exit"
fi
kill "$MIRROR" 2>/dev/null
mirror
exit "$rc"
