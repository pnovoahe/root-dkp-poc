#!/usr/bin/env bash
# Parallel ROOT-DKP factorial with tqdm progress (via Python).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
JOBS="${JOBS:-$(( $(sysctl -n hw.ncpu 2>/dev/null || nproc) - 1 ))}"
N_RUNS="${N_RUNS:-5}"
exec .venv/bin/python scripts/run_parallel.py --full --n-runs "$N_RUNS" --jobs "$JOBS" "$@"
