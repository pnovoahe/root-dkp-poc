#!/usr/bin/env bash
# Run the two campaigns reported in the paper, back to back.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
JOBS="${JOBS:-19}"
RUNS="${RUNS:-20}"

echo "MAIN_START $(date -Is)"
$PY scripts/run_parallel.py --full --n-runs "$RUNS" --jobs "$JOBS" \
    --out-dir results/main_v2 > /tmp/main_v2.log 2>&1
echo "MAIN_DONE rc=$? $(date -Is)"

$PY scripts/run_parallel.py --margin --n-runs "$RUNS" --jobs "$JOBS" \
    --out-dir results/margin_v2 > /tmp/margin_v2.log 2>&1
echo "MARGIN_DONE rc=$? $(date -Is)"
