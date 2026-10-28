#!/usr/bin/env python3
"""Isolated Roostapour-style DKP calibration: RIGA vs EXACT offline error."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.roostapour_comparison.experiment import (  # noqa: E402
    DEFAULTS,
    aggregate_hamming,
    aggregate_runs,
    hamming_series_frame,
    run_opt_hamming_parallel,
    run_parallel,
    series_frame,
)
from root_dkp_poc.roostapour_comparison.plot import (  # noqa: E402
    plot_offline_error,
    plot_offline_error_overlay,
    plot_opt_hamming,
)


def _parse_int_list(raw: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in str(raw).split(",") if x.strip())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=DEFAULTS["n"])
    p.add_argument("--n-deploy", type=int, default=DEFAULTS["n_deploy"])
    p.add_argument("--tau", type=int, default=DEFAULTS["tau"])
    p.add_argument(
        "--taus",
        type=str,
        default=None,
        help="Comma-separated generations between changes, e.g. 10,20,30",
    )
    p.add_argument("--r", type=float, default=DEFAULTS["r"])
    p.add_argument("--n-runs", type=int, default=DEFAULTS["n_runs"])
    p.add_argument("--seed-base", type=int, default=DEFAULTS["seed_base"])
    p.add_argument(
        "--jobs",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="Parallel workers (one seed per process)",
    )
    p.add_argument(
        "--opt-hamming",
        action="store_true",
        help="Only consecutive-OPT Hamming distances (no RIGA; tau-independent)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "roostapour_comparison",
    )
    return p.parse_args()


def _run_opt_hamming(args: argparse.Namespace, out_dir: Path) -> None:
    runs = run_opt_hamming_parallel(
        n_jobs=args.jobs,
        n_runs=args.n_runs,
        seed_base=args.seed_base,
        n=args.n,
        n_deploy=args.n_deploy,
        r=args.r,
    )
    series = hamming_series_frame(runs)
    summary = aggregate_hamming(series)
    series_path = out_dir / "opt_hamming_series.csv"
    summary_path = out_dir / "opt_hamming_summary.csv"
    series.to_csv(series_path, index=False)
    summary.to_csv(summary_path, index=False)
    written = plot_opt_hamming(
        summary,
        out_stem=out_dir / "opt_hamming_vs_environment",
        n_runs=args.n_runs,
    )
    print(f"Wrote {series_path}")
    print(f"Wrote {summary_path}")
    for path in written:
        print(f"Wrote {path}")
    print(
        "mean Hamming over envs: "
        f"{float(summary['mean_hamming'].mean()):.2f}  "
        f"max mean: {float(summary['mean_hamming'].max()):.2f}"
    )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.opt_hamming:
        _run_opt_hamming(args, out_dir)
        return
    taus = _parse_int_list(args.taus) if args.taus else (int(args.tau),)
    meta = {
        "n": args.n,
        "n_deploy": args.n_deploy,
        "taus": list(taus),
        "r": args.r,
        "instance_class": DEFAULTS["instance_class"],
        "pop_size": DEFAULTS["pop_size"],
        "immigrant_frac": DEFAULTS["immigrant_frac"],
        "n_runs": args.n_runs,
        "seed_base": args.seed_base,
        "jobs": args.jobs,
    }
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2) + "\n")

    runs = run_parallel(
        n_jobs=args.jobs,
        n_runs=args.n_runs,
        seed_base=args.seed_base,
        taus=taus,
        n=args.n,
        n_deploy=args.n_deploy,
        r=args.r,
    )
    series = series_frame(runs)
    summary = aggregate_runs(series)
    series_path = out_dir / "series.csv"
    summary_path = out_dir / "summary.csv"
    series.to_csv(series_path, index=False)
    summary.to_csv(summary_path, index=False)

    written: list[Path] = []
    if len(taus) == 1:
        tau = taus[0]
        written += plot_offline_error(
            summary,
            tau=tau,
            n_deploy=args.n_deploy,
            out_stem=out_dir / "offline_error_vs_generation",
            n_runs=args.n_runs,
        )
        written += plot_offline_error(
            summary,
            tau=tau,
            n_deploy=args.n_deploy,
            out_stem=out_dir / "offline_error_vs_generation_log",
            n_runs=args.n_runs,
            yscale="log",
        )
    else:
        stem = "offline_error_vs_generation_tau" + "_".join(str(t) for t in taus)
        written += plot_offline_error_overlay(
            summary,
            out_stem=out_dir / stem,
            n_runs=args.n_runs,
        )
        written += plot_offline_error_overlay(
            summary,
            out_stem=out_dir / f"{stem}_first10",
            n_runs=args.n_runs,
            n_envs=10,
        )

    print(f"Wrote {series_path}")
    print(f"Wrote {summary_path}")
    for path in written:
        print(f"Wrote {path}")
    by_tau = summary.groupby("tau")["mean_offline_error"].mean()
    for tau, val in by_tau.items():
        print(f"tau={int(tau)}  mean offline error over gens: {float(val):.2f}")


if __name__ == "__main__":
    main()
