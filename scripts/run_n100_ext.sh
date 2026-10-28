#!/usr/bin/env bash
# n=100 extension: fill H=6 noise ρ∈{1,1.5} for the diagnostic, then resume
# margin_n100 so SMA+SM and HW+SM complete the four-method safety-margin ladder.
set -euo pipefail
trap '' HUP

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${ROOT}/.venv/bin/python"
JOBS="${JOBS:-10}"
N=100
LOG_DIR="${ROOT}/results/overnight_logs_n100_ext"
MAIN_DIR="${ROOT}/results/main_n100"
MARGIN_DIR="${ROOT}/results/margin_n100"
mkdir -p "$LOG_DIR" "$MAIN_DIR" "$MARGIN_DIR"

NOISE_LOG="${LOG_DIR}/noise_h6_fill.log"
MARGIN_LOG="${LOG_DIR}/margin_sma_hw.log"
STATUS="${LOG_DIR}/status.txt"
CAMPAIGN_LOG="${LOG_DIR}/campaign.log"

{
  echo "started_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "hostname=$(hostname)"
  echo "jobs=${JOBS}"
  echo "n=${N}"
  echo "pid=$$"
} | tee "$STATUS" | tee "$CAMPAIGN_LOG"

NOISE_EC=0
MARGIN_EC=0

echo "[$(date)] NOISE_H6_FILL n=${N} Hs=6 sigma=1,1.5 → ${MAIN_DIR} (workers=${JOBS})" \
  | tee -a "$NOISE_LOG" | tee -a "$STATUS" | tee -a "$CAMPAIGN_LOG"
set +e
caffeinate -dims "$PY" -u scripts/run_parallel.py --noise --n "$N" --n-runs 20 \
  --jobs "$JOBS" --seed-base 42 --Hs 6 --sigma-ratios 1,1.5 \
  --out-dir "$MAIN_DIR" \
  >>"$NOISE_LOG" 2>&1
NOISE_EC=$?
set -e
echo "[$(date)] NOISE_H6_FILL exit=${NOISE_EC}" \
  | tee -a "$NOISE_LOG" | tee -a "$STATUS" | tee -a "$CAMPAIGN_LOG"

echo "[$(date)] MARGIN_SMA_HW n=${N} → ${MARGIN_DIR} (workers=${JOBS})" \
  | tee -a "$MARGIN_LOG" | tee -a "$STATUS" | tee -a "$CAMPAIGN_LOG"
set +e
caffeinate -dims "$PY" -u scripts/run_parallel.py --margin --n "$N" --n-runs 20 \
  --jobs "$JOBS" --seed-base 42 \
  --out-dir "$MARGIN_DIR" \
  >>"$MARGIN_LOG" 2>&1
MARGIN_EC=$?
set -e
echo "[$(date)] MARGIN_SMA_HW exit=${MARGIN_EC}" \
  | tee -a "$MARGIN_LOG" | tee -a "$STATUS" | tee -a "$CAMPAIGN_LOG"

{
  echo "finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "noise_h6_exit=${NOISE_EC}"
  echo "margin_exit=${MARGIN_EC}"
} | tee -a "$STATUS" | tee -a "$CAMPAIGN_LOG"

if [[ "$NOISE_EC" -ne 0 ]]; then exit "$NOISE_EC"; fi
exit "$MARGIN_EC"
