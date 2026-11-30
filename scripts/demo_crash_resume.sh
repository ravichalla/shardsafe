#!/usr/bin/env bash
# Kill a worker mid-run and show the job resuming with an identical loss curve.
set -euo pipefail
cd "$(dirname "$0")/.."
STRATEGY="${1:-fsdp}"
NPROC="${NPROC:-4}"
ARGS=(--strategy "$STRATEGY" --steps 60 --ckpt-every 10 --global-batch 64)
rm -rf runs/demo_clean runs/demo_crash

echo "== uninterrupted run =="
python -m shardsafe.launch --nproc "$NPROC" -- "${ARGS[@]}" --run-dir runs/demo_clean

echo; echo "== same run, rank 1 hard-killed at step 37 =="
SHARDSAFE_FAULT=train_step:37:1 python -m shardsafe.launch --nproc "$NPROC" -- "${ARGS[@]}" --run-dir runs/demo_crash

python - <<'PY'
import json
def last(p):
    d = {}
    for line in open(p):
        r = json.loads(line); d[r["step"]] = r["loss"]
    return d
a, b = last("runs/demo_clean/metrics.jsonl"), last("runs/demo_crash/metrics.jsonl")
diff = max(abs(a[s] - b[s]) for s in a)
print(f"\nsteps compared: {len(a)}   max |loss diff|: {diff:.3e}   bit-identical: {a == b}")
PY
