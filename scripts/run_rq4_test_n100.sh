#!/usr/bin/env bash
# RQ4 independent evaluation on Stest = seeds 52-71 with frozen theta*.
# Requires results/rq4_cal/selected.json from calibrate_rq4.py.
# Reuses fragments already present under main_n100 / literature_n100 /
# heldout_n100 / rq4_cal when the frozen config matches; new writes go to
# results/rq4_test/.
set -euo pipefail

cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
JOBS="${JOBS:-10}"
OUT="results/rq4_test"
CAL="results/rq4_cal/selected.json"
mkdir -p "$OUT/main" "$OUT/margin" "$OUT/literature"
LOG="$OUT/run.log"

if [[ ! -f "$CAL" ]]; then
  echo "ERROR: missing $CAL — run calibrate_rq4.py first" >&2
  exit 1
fi

# Parse frozen params with Python (robust JSON).
read -r COMPLETE GAMMA K ALPHA < <("$PY" - <<'PY'
import json
from pathlib import Path
s = json.loads(Path("results/rq4_cal/selected.json").read_text())
print(
    "1" if s.get("complete") else "0",
    s.get("soft_gamma") if s.get("soft_gamma") is not None else "None",
    s.get("scenario_K") if s.get("scenario_K") is not None else "None",
    s.get("scenario_alpha") if s.get("scenario_alpha") is not None else "None",
)
PY
)

if [[ "$COMPLETE" != "1" ]]; then
  echo "ERROR: selected.json is incomplete; calibration coverage not finished" >&2
  exit 1
fi

{
echo "[$(date)] RQ4 test start | Stest=52..71 | gamma=$GAMMA K=$K alpha=$ALPHA"

echo "[$(date)] Pre-linking reusable Stest fragments into $OUT"
"$PY" scripts/link_rq4_test_reuse.py --out-dir "$OUT"

COMMON=(--n 100 --n-runs 20 --seed-base 52 --taus 50 --targets comb \
        --sigma-ratios 0,1,2 --Hs 2,6,10 --jobs "$JOBS")

echo "[$(date)] 1/3 baselines (EXACT, ORACLE, TMO, SMA, SEASONAL, HW)"
"$PY" scripts/run_parallel.py --full "${COMMON[@]}" \
  --predictors exact,oracle,myopic,sma,seasonal,holt \
  --out-dir "$OUT/main"

echo "[$(date)] 2/3 SM arms at global lambda* (per method)"
JOBS="$JOBS" PY="$PY" "$PY" - <<'PY'
import json, subprocess, os
from pathlib import Path
s = json.loads(Path("results/rq4_cal/selected.json").read_text())
jobs = os.environ.get("JOBS", "10")
py = os.environ.get("PY", ".venv/bin/python")
for method, lam in s["lambda_star"].items():
    if float(lam) <= 0:
        print(f"  skip {method}: lambda*=0 (use base from main)")
        continue
    cmd = [
        py, "scripts/run_parallel.py", "--margin",
        "--n", "100", "--n-runs", "20", "--seed-base", "52",
        "--taus", "50", "--targets", "comb",
        "--sigma-ratios", "0,1,2", "--Hs", "2,6,10",
        "--predictors", method, "--margins", f"{lam:g}",
        "--jobs", jobs, "--out-dir", "results/rq4_test/margin",
    ]
    print("[run]", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)
PY

echo "[$(date)] 3/3 literature mechanisms (SP, MO, ESC) at frozen params"
"$PY" scripts/run_parallel.py --literature "${COMMON[@]}" \
  --fitness-modes soft_penalty --soft-gamma "$GAMMA" \
  --out-dir "$OUT/literature"
"$PY" scripts/run_parallel.py --literature "${COMMON[@]}" \
  --fitness-modes biobj \
  --out-dir "$OUT/literature"
"$PY" scripts/run_parallel.py --literature "${COMMON[@]}" \
  --fitness-modes scenario --scenario-K "$K" --scenario-alpha "$ALPHA" \
  --out-dir "$OUT/literature"

echo "[$(date)] RQ4 test DONE"
} >>"$LOG" 2>&1
