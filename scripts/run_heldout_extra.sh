#!/usr/bin/env bash
# Sensitivity check on the held-out seeds: SEASONAL+SM with the margin level that is
# best at rho=2 on seeds 42-61 (lambda=0.5 for W in {2,6,10}) instead of the frozen
# lambda*(SEASONAL, W) calibrated at rho=0.5.
set -euo pipefail

cd "$(dirname "$0")/.."
PY=".venv/bin/python"
OUT="results/heldout_n100"

for w in 2 6 10; do
  "$PY" scripts/run_parallel.py --margin --n 100 --n-runs 20 --seed-base 62 \
    --taus 50 --targets comb --sigma-ratios 2 --jobs "${JOBS:-10}" \
    --Hs "$w" --predictors seasonal --margins 0.5 --out-dir "$OUT/margin_rho2"
done
echo "[$(date)] DONE extra"
