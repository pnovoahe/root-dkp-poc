#!/usr/bin/env bash
# Overnight ROOT-DKP factor slices (noise / frequency / horizon) + margin resume.
# Writes into results/main_v2 and results/margin_v2 so existing fragments are reused.
# Uses caffeinate so macOS idle sleep does not suspend the workers.
set -euo pipefail
trap '' HUP

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${ROOT}/.venv/bin/python"
JOBS="${JOBS:-10}"
LOG_DIR="${ROOT}/results/overnight_logs"
MAIN_DIR="${ROOT}/results/main_v2"
MARGIN_DIR="${ROOT}/results/margin_v2"
mkdir -p "$LOG_DIR" "$MAIN_DIR" "$MARGIN_DIR"

NOISE_LOG="${LOG_DIR}/noise_v2.log"
FREQ_LOG="${LOG_DIR}/frequency_v2.log"
HORIZ_LOG="${LOG_DIR}/horizon_v2.log"
MARGIN_LOG="${LOG_DIR}/margin_v2.log"
STATUS="${LOG_DIR}/status.txt"

{
  echo "started_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "hostname=$(hostname)"
  echo "jobs=${JOBS}"
  echo "pid=$$"
} >"$STATUS"

run_slice() {
  local flag="$1"
  local log="$2"
  local out="$3"
  local name="$4"
  echo "[$(date)] ${name} → ${out} (workers=${JOBS})" | tee -a "$log" | tee -a "$STATUS"
  # -dims: prevent display/idle/system sleep while the pipeline runs
  set +e
  caffeinate -dims "$PY" -u scripts/run_parallel.py "$flag" --n-runs 20 --jobs "$JOBS" \
    --seed-base 42 \
    --out-dir "$out" \
    >>"$log" 2>&1
  local ec=$?
  set -e
  echo "[$(date)] ${name} exit=${ec}" | tee -a "$log" | tee -a "$STATUS"
  return "$ec"
}

NOISE_EC=0
FREQ_EC=0
HORIZ_EC=0
MARGIN_EC=0

run_slice --noise "$NOISE_LOG" "$MAIN_DIR" "NOISE" || NOISE_EC=$?
run_slice --frequency "$FREQ_LOG" "$MAIN_DIR" "FREQUENCY" || FREQ_EC=$?
run_slice --horizon "$HORIZ_LOG" "$MAIN_DIR" "HORIZON" || HORIZ_EC=$?
run_slice --margin "$MARGIN_LOG" "$MARGIN_DIR" "MARGIN" || MARGIN_EC=$?

{
  echo "finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "noise_exit=${NOISE_EC}"
  echo "frequency_exit=${FREQ_EC}"
  echo "horizon_exit=${HORIZ_EC}"
  echo "margin_exit=${MARGIN_EC}"
} >>"$STATUS"

if [[ "$NOISE_EC" -ne 0 ]]; then exit "$NOISE_EC"; fi
if [[ "$FREQ_EC" -ne 0 ]]; then exit "$FREQ_EC"; fi
if [[ "$HORIZ_EC" -ne 0 ]]; then exit "$HORIZ_EC"; fi
exit "$MARGIN_EC"
