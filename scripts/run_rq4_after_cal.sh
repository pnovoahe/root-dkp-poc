#!/usr/bin/env bash
# Wait for RQ4 calibration to finish, then run independent eval + tables/plots.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
JOBS="${JOBS:-10}"
CAL_LOG="results/rq4_cal/run.log"
OUT_STATUS="results/rq4_cal/STATUS.md"

echo "[$(date)] Waiting for calibration DONE marker in $CAL_LOG"
while ! grep -q 'RQ4 cal DONE' "$CAL_LOG" 2>/dev/null; do
  sleep 60
done
echo "[$(date)] Calibration finished; selecting (idempotent) and launching test"

"$PY" scripts/calibrate_rq4.py --out-dir results/rq4_cal
JOBS="$JOBS" bash scripts/run_rq4_test_n100.sh

echo "[$(date)] Regenerating literature tables/figures from Stest"
"$PY" scripts/make_appendix_tables.py || true
"$PY" scripts/plot_literature_wr_bars.py --seeds stest || true

{
  echo ""
  echo "## Post-cal hook finished $(date)"
  "$PY" -c "import json; print('- selected.json complete:', json.load(open('results/rq4_cal/selected.json')).get('complete'))"
} >>"$OUT_STATUS"

echo "[$(date)] RQ4 after-cal pipeline DONE"
