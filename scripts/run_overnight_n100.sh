#!/usr/bin/env bash
# Overnight ROOT-DKP campaign at n=100: full factorial + RQ slices + margin.
# Mirrors the n=50 campaign (main_v2 / margin_v2) under results/main_n100 and
# results/margin_n100. Resume skips existing fragments.
set -euo pipefail
trap '' HUP

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${ROOT}/.venv/bin/python"
JOBS="${JOBS:-10}"
N="${N:-100}"
LOG_DIR="${ROOT}/results/overnight_logs_n${N}"
MAIN_DIR="${ROOT}/results/main_n${N}"
MARGIN_DIR="${ROOT}/results/margin_n${N}"
mkdir -p "$LOG_DIR" "$MAIN_DIR" "$MARGIN_DIR"

FULL_LOG="${LOG_DIR}/full.log"
NOISE_LOG="${LOG_DIR}/noise.log"
FREQ_LOG="${LOG_DIR}/frequency.log"
HORIZ_LOG="${LOG_DIR}/horizon.log"
MARGIN_LOG="${LOG_DIR}/margin.log"
STATUS="${LOG_DIR}/status.txt"

{
  echo "started_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "hostname=$(hostname)"
  echo "jobs=${JOBS}"
  echo "n=${N}"
  echo "pid=$$"
} >"$STATUS"

run_slice() {
  local flag="$1"
  local log="$2"
  local out="$3"
  local name="$4"
  echo "[$(date)] ${name} n=${N} → ${out} (workers=${JOBS})" | tee -a "$log" | tee -a "$STATUS"
  set +e
  caffeinate -dims "$PY" -u scripts/run_parallel.py "$flag" --n "$N" --n-runs 20 --jobs "$JOBS" \
    --seed-base 42 \
    --out-dir "$out" \
    >>"$log" 2>&1
  local ec=$?
  set -e
  echo "[$(date)] ${name} exit=${ec}" | tee -a "$log" | tee -a "$STATUS"
  return "$ec"
}

FULL_EC=0
NOISE_EC=0
FREQ_EC=0
HORIZ_EC=0
MARGIN_EC=0

# Full factorial first (H∈{2,6,10}, τ∈{10,30,50}, ρ∈{0,0.5,2}, all Φ)
run_slice --full "$FULL_LOG" "$MAIN_DIR" "FULL" || FULL_EC=$?
# Expanded default-slice levels (ρ, Δe, W) on Φ_comb
run_slice --noise "$NOISE_LOG" "$MAIN_DIR" "NOISE" || NOISE_EC=$?
run_slice --frequency "$FREQ_LOG" "$MAIN_DIR" "FREQUENCY" || FREQ_EC=$?
run_slice --horizon "$HORIZ_LOG" "$MAIN_DIR" "HORIZON" || HORIZ_EC=$?
# Safety margin on Φ_w, Φ_C, Φ_comb
run_slice --margin "$MARGIN_LOG" "$MARGIN_DIR" "MARGIN" || MARGIN_EC=$?

{
  echo "finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "full_exit=${FULL_EC}"
  echo "noise_exit=${NOISE_EC}"
  echo "frequency_exit=${FREQ_EC}"
  echo "horizon_exit=${HORIZ_EC}"
  echo "margin_exit=${MARGIN_EC}"
} >>"$STATUS"

if [[ "$FULL_EC" -ne 0 ]]; then exit "$FULL_EC"; fi
if [[ "$NOISE_EC" -ne 0 ]]; then exit "$NOISE_EC"; fi
if [[ "$FREQ_EC" -ne 0 ]]; then exit "$FREQ_EC"; fi
if [[ "$HORIZ_EC" -ne 0 ]]; then exit "$HORIZ_EC"; fi
exit "$MARGIN_EC"
