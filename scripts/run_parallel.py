#!/usr/bin/env python3
"""Parallel ROOT-DKP factorial experiments with tqdm progress."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.experiment.config import (
    ceiling_smoke_sweep,
    frequency_sweep,
    full_sweep,
    horizon_sweep,
    literature_sweep,
    margin_sweep,
    noise_sweep,
    pilot_sweep,
)
from root_dkp_poc.experiment.runner import run_sweep_parallel
from root_dkp_poc.experiment.stats import (
    format_latex_table,
    format_markdown_table,
    friedman_wilcoxon_holm,
)
from root_dkp_poc.viz.boxes import plot_fa_boxplots
from root_dkp_poc.viz.performance import plot_performance_curves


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
    p = argparse.ArgumentParser(description="Parallel ROOT-DKP experiments")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="Full factorial (default)")
    mode.add_argument("--pilot", action="store_true", help="Smaller C-only pilot grid")
    mode.add_argument(
        "--ceiling-smoke",
        action="store_true",
        help="Ceiling validation smoke (H=2,6; C,w; σ=0,0.5; 5 seeds)",
    )
    mode.add_argument(
        "--margin",
        action="store_true",
        help="Safety-margin ladder on constraint-driven operators",
    )
    mode.add_argument(
        "--noise",
        action="store_true",
        help="RQ2 noise slice: Φ_comb, W=2, Δe=50, ρ∈{0,0.5,1,1.5,2}",
    )
    mode.add_argument(
        "--frequency",
        action="store_true",
        help="RQ3 frequency slice: Φ_comb, W=2, ρ=0, Δe∈{10,30,50,70,90}",
    )
    mode.add_argument(
        "--horizon",
        action="store_true",
        help="RQ4 horizon slice: Φ_comb, ρ=0, Δe=50, W∈{2,4,6,8,10}",
    )
    mode.add_argument(
        "--literature",
        action="store_true",
        help="RQ4 literature mechanisms (SEASONAL + soft/biobj/scenario)",
    )
    p.add_argument("--n-runs", type=int, default=5, help="Paired seeds (default: 5)")
    p.add_argument(
        "--soft-gamma",
        type=float,
        default=None,
        help="Soft-penalty γ (literature / soft_penalty mode)",
    )
    p.add_argument(
        "--scenario-K",
        type=int,
        default=None,
        help="Scenario sample size K",
    )
    p.add_argument(
        "--scenario-alpha",
        type=float,
        default=None,
        help="Scenario chance level α",
    )
    p.add_argument(
        "--fitness-modes",
        type=str,
        default=None,
        help="Comma-separated fitness modes, e.g. soft_penalty,biobj,scenario",
    )
    p.add_argument(
        "--n",
        type=int,
        default=None,
        help="Problem size n (overrides sweep default, e.g. 50 or 100)",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="Parallel workers",
    )
    p.add_argument("--seed-base", type=int, default=42)
    p.add_argument(
        "--Hs",
        type=str,
        default=None,
        help="Comma-separated horizons, e.g. 10 or 6,10 (overrides sweep default)",
    )
    p.add_argument(
        "--taus",
        type=str,
        default=None,
        help="Comma-separated τ values (overrides sweep default)",
    )
    p.add_argument(
        "--targets",
        type=str,
        default=None,
        help="Comma-separated targets, e.g. p,w,C (overrides sweep default)",
    )
    p.add_argument(
        "--sigma-ratios",
        type=str,
        default=None,
        help="Comma-separated σ/A values, e.g. 0.5 (overrides sweep default)",
    )
    p.add_argument(
        "--margins",
        type=str,
        default=None,
        help="Comma-separated safety margins, e.g. 2.5 (overrides sweep default)",
    )
    p.add_argument(
        "--predictors",
        type=str,
        default=None,
        help="Comma-separated predictors/schemes, e.g. myopic,sma (overrides sweep default)",
    )
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--no-resume", action="store_true", help="Ignore cached fragments")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    kwargs: dict = {"n_runs": args.n_runs, "seed_base": args.seed_base}
    if args.n is not None:
        kwargs["n"] = int(args.n)
    hs = _parse_int_list(args.Hs)
    taus = _parse_int_list(args.taus)
    targets = _parse_str_list(args.targets)
    sigmas = _parse_float_list(args.sigma_ratios)
    margins = _parse_float_list(args.margins)
    if hs is not None:
        kwargs["Hs"] = hs
    if taus is not None:
        kwargs["taus"] = taus
    if targets is not None:
        kwargs["targets"] = targets
    if sigmas is not None:
        kwargs["sigma_ratios"] = sigmas
    if margins is not None:
        kwargs["margins"] = margins
    modes = _parse_str_list(args.fitness_modes)
    if modes is not None:
        kwargs["fitness_modes"] = modes
    preds = _parse_str_list(args.predictors)
    if preds is not None:
        kwargs["predictors"] = preds
    if args.soft_gamma is not None:
        kwargs["soft_gamma"] = float(args.soft_gamma)
    if args.scenario_K is not None:
        kwargs["scenario_K"] = int(args.scenario_K)
    if args.scenario_alpha is not None:
        kwargs["scenario_alpha"] = float(args.scenario_alpha)
    if args.ceiling_smoke:
        # n_runs default for ceiling smoke is 5 unless overridden explicitly
        if "--n-runs" not in sys.argv:
            kwargs.pop("n_runs", None)
        sweep = ceiling_smoke_sweep(**kwargs)
        label = f"ceiling_smoke{sweep.n_runs}"
    elif args.margin:
        sweep = margin_sweep(**kwargs)
        label = f"margin{sweep.n_runs}"
    elif args.noise:
        sweep = noise_sweep(**kwargs)
        label = f"noise{sweep.n_runs}"
    elif args.frequency:
        sweep = frequency_sweep(**kwargs)
        label = f"frequency{sweep.n_runs}"
    elif args.horizon:
        sweep = horizon_sweep(**kwargs)
        label = f"horizon{sweep.n_runs}"
    elif args.literature:
        sweep = literature_sweep(**kwargs)
        label = f"literature{sweep.n_runs}"
    elif args.pilot:
        sweep = pilot_sweep(**kwargs)
        label = f"pilot{args.n_runs}"
    else:
        sweep = full_sweep(**kwargs)
        label = f"full{args.n_runs}"

    out_dir = args.out_dir or (ROOT / "results" / label)
    n_jobs_total = len(sweep) * sweep.n_runs * len(sweep.predictors)
    print(
        f"Sweep={label}: {len(sweep)} cells × {sweep.n_runs} seeds × "
        f"{len(sweep.predictors)} methods = {n_jobs_total} jobs | "
        f"workers={args.jobs} → {out_dir}",
        flush=True,
    )
    print(
        f"  n={sweep.n}, n_deploy={sweep.n_deploy}, H={sweep.Hs}, "
        f"τ={sweep.taus}, targets={sweep.targets}, σ/A={sweep.sigma_ratios}, "
        f"methods={sweep.predictors}",
        flush=True,
    )

    cells = run_sweep_parallel(
        sweep,
        out_dir,
        n_jobs=args.jobs,
        resume=not args.no_resume,
        show_progress=True,
    )

    print("Aggregating stats and plots...", flush=True)
    md_chunks = []
    for cell in cells:
        if not all(
            len(cell.results_by_predictor[n]) == cell.config.n_runs
            for n in cell.config.predictors
        ):
            print(f"  skip incomplete cell {cell.config.label()}", flush=True)
            continue
        names, mat = cell.mean_fa_matrix()
        report = friedman_wilcoxon_holm(mat, names)
        md = format_markdown_table(report)
        tex = format_latex_table(report, caption=cell.config.label())
        cell_dir = out_dir / cell.config.label()
        cell_dir.mkdir(parents=True, exist_ok=True)
        (cell_dir / "stats.md").write_text(md + "\n")
        (cell_dir / "stats.tex").write_text(tex + "\n")
        try:
            plot_performance_curves(cell, cell_dir / "performance")
            plot_fa_boxplots(cell, cell_dir / "boxplot")
        except Exception as exc:  # pragma: no cover
            print(f"  plot warning {cell.config.label()}: {exc}", flush=True)
        md_chunks.append(f"## {cell.config.label()}\n\n{md}\n")

    summary = "\n".join(md_chunks)
    (out_dir / "summary.md").write_text(summary + "\n")
    print(summary[:3000] if summary else "(no complete cells yet)", flush=True)
    print(f"\nDone. Results in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
