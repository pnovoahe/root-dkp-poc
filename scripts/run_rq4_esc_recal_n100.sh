#!/usr/bin/env bash
# Re-run RQ4 ESC only after sample_scenario_forecasts stopped perturbing h=0.
# Full (K,alpha) grid on Scal, then calibrate, then Stest ESC at frozen theta*.
set -euo pipefail

cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
JOBS="${JOBS:-10}"
OUT="results/rq4_cal"
TEST="results/rq4_test"
mkdir -p "$OUT/literature" "$TEST/literature" "$OUT/.mplconfig"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/$OUT/.mplconfig}"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
LOG="$OUT/esc_recal.log"

COMMON_CAL=(--n 100 --n-runs 10 --seed-base 42 --taus 50 --targets comb --jobs "$JOBS")
COMMON_TEST=(--n 100 --n-runs 20 --seed-base 52 --taus 50 --targets comb \
  --sigma-ratios 0,1,2 --Hs 2,6,10 --jobs "$JOBS")

{
echo "[$(date)] ESC recal start | jobs=$JOBS | preserve forecasts[0]"

echo "[$(date)] 1/3 ESC Scal grid K x alpha full"
for spec in 20:0.1 20:0.2 30:0.1 30:0.2 50:0.1 50:0.2; do
  IFS=: read -r K A <<<"$spec"
  echo "[$(date)]   scenario K=$K alpha=$A"
  "$PY" scripts/run_parallel.py --literature "${COMMON_CAL[@]}" \
    --Hs 2,6,10 --sigma-ratios 0,1,2 \
    --fitness-modes scenario --scenario-K "$K" --scenario-alpha "$A" \
    --out-dir "$OUT/literature"
done

echo "[$(date)] 2/3 calibrate_rq4.py"
"$PY" scripts/calibrate_rq4.py --out-dir "$OUT"

read -r COMPLETE K ALPHA < <("$PY" - <<'PY'
import json
from pathlib import Path
s = json.loads(Path("results/rq4_cal/selected.json").read_text())
print(
    "1" if s.get("complete") else "0",
    s.get("scenario_K") if s.get("scenario_K") is not None else "None",
    s.get("scenario_alpha") if s.get("scenario_alpha") is not None else "None",
)
PY
)
if [[ "$COMPLETE" != "1" ]]; then
  echo "ERROR: selected.json incomplete after ESC recal" >&2
  exit 1
fi

echo "[$(date)] 3/3 Stest ESC at K=$K alpha=$ALPHA"
"$PY" scripts/run_parallel.py --literature "${COMMON_TEST[@]}" \
  --fitness-modes scenario --scenario-K "$K" --scenario-alpha "$ALPHA" \
  --out-dir "$TEST/literature"

echo "[$(date)] ESC recal DONE | K*=$K alpha*=$ALPHA"
} >>"$LOG" 2>&1
