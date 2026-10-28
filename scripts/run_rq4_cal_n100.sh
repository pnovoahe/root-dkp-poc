#!/usr/bin/env bash
# RQ4 calibration campaign (Scal = seeds 42-51).
# Fills missing fragments for:
#   - SM lambda ladder on rho in {0,1}, W in {2,6,10}
#   - SP gamma in {1,10,100} on the 9 (W,rho) cells
#   - ESC (K,alpha) other than (20,0.1) on the 9 cells
# Existing fragments in margin_n100 / literature_n100 / literature_tune are
# reused by calibrate_rq4.py; this script only writes to results/rq4_cal/.
set -euo pipefail

cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
JOBS="${JOBS:-10}"
OUT="results/rq4_cal"
mkdir -p "$OUT/margin" "$OUT/literature" "$OUT/.mplconfig"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/$OUT/.mplconfig}"
export MPLBACKEND=Agg
LOG="$OUT/run.log"
# Avoid tqdm/multiprocessing issues when stdout is fully redirected.
export PYTHONUNBUFFERED=1

COMMON=(--n 100 --n-runs 10 --seed-base 42 --taus 50 --targets comb --jobs "$JOBS")

{
echo "[$(date)] RQ4 cal start | jobs=$JOBS | out=$OUT"

echo "[$(date)] 1/3 margin lambda ladder | rho in {0,1} | W in {2,6,10}"
"$PY" scripts/run_parallel.py --margin "${COMMON[@]}" \
  --Hs 2,6,10 --sigma-ratios 0,1 \
  --predictors myopic,sma,seasonal,holt \
  --margins 0,0.5,1,1.5,2,2.5,3 \
  --out-dir "$OUT/margin"

echo "[$(date)] 2/3 SP gamma grid (1,10,100); gamma=50 reused from literature_n100"
for g in 1 10 100; do
  echo "[$(date)]   soft_penalty gamma=$g"
  "$PY" scripts/run_parallel.py --literature "${COMMON[@]}" \
    --Hs 2,6,10 --sigma-ratios 0,1,2 \
    --fitness-modes soft_penalty --soft-gamma "$g" \
    --out-dir "$OUT/literature"
done

echo "[$(date)] 3/3 ESC (K,alpha) grid except (20,0.1) reused from literature_n100"
for spec in 20:0.2 30:0.1 30:0.2 50:0.1 50:0.2; do
  IFS=: read -r K A <<<"$spec"
  echo "[$(date)]   scenario K=$K alpha=$A"
  "$PY" scripts/run_parallel.py --literature "${COMMON[@]}" \
    --Hs 2,6,10 --sigma-ratios 0,1,2 \
    --fitness-modes scenario --scenario-K "$K" --scenario-alpha "$A" \
    --out-dir "$OUT/literature"
done

echo "[$(date)] Selecting hyperparameters via calibrate_rq4.py"
"$PY" scripts/calibrate_rq4.py --out-dir "$OUT" || true

echo "[$(date)] RQ4 cal DONE"
} >>"$LOG" 2>&1
