#!/usr/bin/env python3
"""Validate ROOT-DKP predictors on scalar Fu-style dynamics (no EA)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.forecasting_eval.evaluate import evaluate_all
from root_dkp_poc.forecasting_eval.report import (
    friedman_reports,
    plot_example_forecasts,
    plot_mae_vs_sigma,
    results_to_frame,
    robustness_table,
    summary_table,
    write_markdown_summary,
)
from root_dkp_poc.forecasting_eval.series import SIGMA_RATIOS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scalar predictor validation (no EA)")
    p.add_argument("--n-runs", type=int, default=30)
    p.add_argument("--T", type=int, default=100)
    p.add_argument("--period", type=float, default=4.0)
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument(
        "--jobs",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="Parallel workers (default: CPU count - 1)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "predictor_validation",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_jobs_total = args.n_runs * len(SIGMA_RATIOS) * 3 * 5  # H×predictors approx
    print(
        f"Evaluating predictors: T={args.T}, n_runs={args.n_runs}, "
        f"σ/A∈{SIGMA_RATIOS}, H∈(1,3,5), jobs={args.jobs} "
        f"(~{n_jobs_total} tasks) → {out_dir}",
        flush=True,
    )
    results = evaluate_all(
        T=args.T,
        n_runs=args.n_runs,
        period=args.period,
        seed_base=args.seed_base,
        n_jobs=args.jobs,
        show_progress=True,
    )
    df = results_to_frame(results)
    df.to_csv(out_dir / "raw_errors.csv", index=False)
    summary_table(df).to_csv(out_dir / "summary_mae.csv", index=False)
    robustness_table(df).to_csv(out_dir / "robustness.csv", index=False)

    print("Computing Friedman tables and plots...", flush=True)
    friedman = friedman_reports(df)
    md_path = write_markdown_summary(df, out_dir, friedman)
    plot_mae_vs_sigma(df, out_dir / "error_vs_sigma")
    plot_example_forecasts(out_dir / "example_forecasts", T=args.T, period=args.period)

    print(md_path.read_text(), flush=True)
    print(f"Done. Wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
