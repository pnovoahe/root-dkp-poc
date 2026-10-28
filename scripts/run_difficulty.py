#!/usr/bin/env python3
"""Parallel ROOT-DKP intrinsic difficulty study (EXACT + ORACLE)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.experiment.config import difficulty_pilot_sweep, difficulty_sweep
from root_dkp_poc.experiment.difficulty import run_difficulty_parallel


def _parse_int_list(raw: str | None) -> tuple[int, ...] | None:
    if raw is None or not str(raw).strip():
        return None
    return tuple(int(x.strip()) for x in str(raw).split(",") if x.strip())


def _parse_float_list(raw: str | None) -> tuple[float, ...] | None:
    if raw is None or not str(raw).strip():
        return None
    return tuple(float(x.strip()) for x in str(raw).split(",") if x.strip())


def _parse_str_list(raw: str | None) -> tuple[str, ...] | None:
    if raw is None or not str(raw).strip():
        return None
    return tuple(x.strip() for x in str(raw).split(",") if x.strip())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ROOT-DKP difficulty study")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--full",
        action="store_true",
        help="Full 108-cell campaign (default)",
    )
    mode.add_argument(
        "--pilot",
        action="store_true",
        help="Pilot: Φ∈{p,w}×ρ∈{0,2}×Δe∈{10,50,90}×W∈{2,10}, 2 seeds",
    )
    p.add_argument("--n-runs", type=int, default=None, help="Override paired seeds")
    p.add_argument(
        "--jobs",
        type=int,
        default=10,
        help="Parallel workers (default: 10)",
    )
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--Hs", type=str, default=None)
    p.add_argument("--taus", type=str, default=None)
    p.add_argument("--targets", type=str, default=None)
    p.add_argument("--sigma-ratios", type=str, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument(
        "--record-traj",
        action="store_true",
        help="Store per-generation R and d_H trajectories (large)",
    )
    p.add_argument(
        "--skip-accessibility",
        action="store_true",
        help="Skip offline ZeroDensity/path/mutation (faster smoke)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    kwargs: dict = {"seed_base": args.seed_base}
    if args.n_runs is not None:
        kwargs["n_runs"] = args.n_runs
    hs = _parse_int_list(args.Hs)
    taus = _parse_int_list(args.taus)
    targets = _parse_str_list(args.targets)
    sigmas = _parse_float_list(args.sigma_ratios)
    if hs is not None:
        kwargs["Hs"] = hs
    if taus is not None:
        kwargs["taus"] = taus
    if targets is not None:
        kwargs["targets"] = targets
    if sigmas is not None:
        kwargs["sigma_ratios"] = sigmas

    if args.pilot:
        sweep = difficulty_pilot_sweep(**kwargs)
        label = f"difficulty_pilot{sweep.n_runs}"
    else:
        sweep = difficulty_sweep(**kwargs)
        label = f"difficulty{sweep.n_runs}"

    out_dir = args.out_dir or (ROOT / "results" / label)
    n_jobs_total = len(sweep) * sweep.n_runs
    print(
        f"Difficulty sweep={label}: {len(sweep)} cells × {sweep.n_runs} seeds "
        f"= {n_jobs_total} jobs | workers={args.jobs} → {out_dir}",
        flush=True,
    )
    print(
        f"  n={sweep.n}, n_deploy={sweep.n_deploy}, W={sweep.Hs}, "
        f"Δe={sweep.taus}, Φ={sweep.targets}, ρ={sweep.sigma_ratios}",
        flush=True,
    )

    results = run_difficulty_parallel(
        sweep,
        out_dir,
        n_jobs=args.jobs,
        resume=not args.no_resume,
        show_progress=True,
        record_traj=args.record_traj,
        skip_accessibility=args.skip_accessibility,
    )

    complete = sum(
        1
        for cfg in sweep.iter_runs()
        if sum(1 for r in results if r["cell"] == cfg.label()) == cfg.n_runs
    )
    print(
        f"\nDone. {len(results)}/{n_jobs_total} jobs, "
        f"{complete}/{len(sweep)} complete cells → {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
