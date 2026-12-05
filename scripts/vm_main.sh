#!/usr/bin/env bash
# Main run on the Colab VM (launched detached by `colab_ctl.py launch main --approved`): train, resuming from the
# newest complete state (on a fresh VM: the newest one uploaded to W&B), then sanity + the LoopCD sweep. Every state
# is uploaded as a W&B artifact as soon as it is saved (durable_sink=wandb), so a lost VM loses at most one save
# interval; train refuses to start if that upload path does not round-trip. No Google Drive (its mount needs a consent
# click in a browser).
set -u
J=/content/inkling-dlm
JOB=/content/job
RUN=${RUN:-/content/runs/main}
GATES=$J/runs/gates/gates.json
OV=(run_dir="$RUN" cache_dir=/content/cache "$@")
mkdir -p "$RUN" "$JOB"
[ -f "$RUN/gates.json" ] || cp -f "$GATES" "$RUN/gates.json" 2>/dev/null   # this VM's gates (train checks they passed)

cd "$J"
python -m inkling_dlm train --config configs/a100.yaml --approved "${OV[@]}" 2>&1
rc=$?
echo "$rc" > "$JOB/train.exit"
if [ "$rc" -eq 0 ]; then
  python -m inkling_dlm sanity --config configs/a100.yaml "${OV[@]}" > "$JOB/sanity.log" 2>&1
  echo $? > "$JOB/sanity.exit"
fi
exit "$rc"
