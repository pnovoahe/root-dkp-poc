#!/usr/bin/env bash
# Held-out confirmation of the literature comparison (Sec. "Out-of-sample confirmation").
# Fresh seeds 62-81; all tuned/selected parameters (lambda*(method, W), SRP gamma,
# ESC K and alpha) are frozen to the values selected on seeds 42-61 / 42-44.
# Grid: Phi_comb, n=100, De=50, W in {2,6,10}, rho in {0,1,2}.
set -euo pipefail

cd "$(dirname "$0")/.."
PY=".venv/bin/python"
JOBS="${JOBS:-10}"
SEED_BASE=62
OUT="results/heldout_n100"
COMMON=(--n 100 --n-runs 20 --seed-base "$SEED_BASE" --taus 50 --targets comb \
        --sigma-ratios 0,1,2 --jobs "$JOBS")

echo "[$(date)] 1/3 baselines (EXACT, ORACLE, TMO, SMA, SEASONAL, HW)"
"$PY" scripts/run_parallel.py --full "${COMMON[@]}" --Hs 2,6,10 \
  --out-dir "$OUT/main"

echo "[$(date)] 2/3 safety-margin arms at frozen lambda*(method, W)"
# method:W:lambda  (LAMBDA_STAR in scripts/plot_literature_wr_bars.py)
for spec in \
  myopic:2:2 sma:2:1.5 seasonal:2:1 holt:2:1.5 \
  myopic:6:3 sma:6:3 seasonal:6:1 holt:6:1.5 \
  myopic:10:3 sma:10:3 seasonal:10:2 holt:10:1.5; do
  IFS=: read -r method w lam <<<"$spec"
  echo "  $method W=$w lambda=$lam"
  "$PY" scripts/run_parallel.py --margin "${COMMON[@]}" --Hs "$w" \
    --predictors "$method" --margins "$lam" --out-dir "$OUT/margin"
done

echo "[$(date)] 3/3 literature mechanisms (SRP gamma=50, MO, ESC K=20 alpha=0.1)"
"$PY" scripts/run_parallel.py --literature "${COMMON[@]}" --Hs 2,6,10 \
  --out-dir "$OUT/literature"

echo "[$(date)] DONE"
