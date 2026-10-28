#!/usr/bin/env python3
"""Pilot / full ROOT-DKP experimental entrypoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.experiment.config import full_sweep, pilot_sweep
from root_dkp_poc.experiment.io import save_cell_results
from root_dkp_poc.experiment.runner import run_sweep
from root_dkp_poc.experiment.stats import (
    format_latex_table,
    format_markdown_table,
    friedman_wilcoxon_holm,
)
from root_dkp_poc.viz.boxes import plot_fa_boxplots
from root_dkp_poc.viz.performance import plot_performance_curves


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ROOT-DKP predictor comparison experiments")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--pilot",
        action="store_true",
        help="Pilot sweep (default if no mode flag)",
    )
    mode.add_argument("--full", action="store_true", help="Full factorial sweep")
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny smoke test (2 seeds, short horizon) to verify the pipeline",
    )
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--n-runs", type=int, default=None, help="Override number of paired seeds")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.smoke:
        sweep = pilot_sweep(
            n=10,
            n_envs=4,
            Hs=(1, 3),
            taus=(5,),
            targets=("C",),
            sigma_ratios=(0.0,),
            pop_size=12,
            n_runs=args.n_runs if args.n_runs is not None else 2,
            seed_base=args.seed_base,
        )
        label = "smoke"
    elif args.full:
        kwargs = {"seed_base": args.seed_base}
        if args.n_runs is not None:
            kwargs["n_runs"] = args.n_runs
        sweep = full_sweep(**kwargs)
        label = "full"
    else:
        kwargs = {"seed_base": args.seed_base}
        if args.n_runs is not None:
            kwargs["n_runs"] = args.n_runs
        sweep = pilot_sweep(**kwargs)
        label = "pilot"

    out_dir = Path(args.out_dir) / label
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running {label} sweep: {len(sweep)} cells → {out_dir}", flush=True)

    cells = run_sweep(sweep, out_dir=str(out_dir), verbose=not args.quiet)

    md_chunks = []
    for cell in cells:
        save_cell_results(cell, out_dir)
        names, mat = cell.mean_fa_matrix()
        report = friedman_wilcoxon_holm(mat, names)
        md = format_markdown_table(report)
        tex = format_latex_table(report, caption=cell.config.label())
        cell_dir = out_dir / cell.config.label()
        cell_dir.mkdir(parents=True, exist_ok=True)
        (cell_dir / "stats.md").write_text(md + "\n")
        (cell_dir / "stats.tex").write_text(tex + "\n")
        plot_performance_curves(cell, cell_dir / "performance")
        plot_fa_boxplots(cell, cell_dir / "boxplot")
        md_chunks.append(f"## {cell.config.label()}\n\n{md}\n")

    summary = "\n".join(md_chunks)
    (out_dir / "summary.md").write_text(summary + "\n")
    print("\n" + summary, flush=True)
    print(f"\nDone. Results in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
