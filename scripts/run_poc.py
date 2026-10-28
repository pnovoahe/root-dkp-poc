#!/usr/bin/env python3
"""Generate ROOT-DKP PoC landscape figures (n=5, 5 environments)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Allow running without installing the package
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.dynamics import ChangeTarget
from root_dkp_poc.instance import sample_instance
from root_dkp_poc.plot_landscapes import plot_landscape_grid, plot_optimum_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=5, help="number of items / bits")
    parser.add_argument("--n-envs", type=int, default=5, help="environments for landscape figures")
    parser.add_argument(
        "--metrics-n-envs",
        type=int,
        default=30,
        help="environments for optimum-metrics figure only",
    )
    parser.add_argument("--period", type=float, default=4.0, help="sinusoid period P")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument(
        "--instance-class",
        choices=["uncorr", "bou-s-c"],
        default="bou-s-c",
        help="Roostapour-style base instance class",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "figures",
        help="output directory for figures",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    base = sample_instance(args.n, rng, instance_class=args.instance_class)

    print(f"Base instance (n={args.n}, seed={args.seed}, class={args.instance_class})")
    print(f"  profits  = {base.profits.astype(int).tolist()}")
    print(f"  weights  = {base.weights.astype(int).tolist()}")
    print(f"  capacity = {base.capacity:.1f}  (sum w = {base.weights.sum():.1f})")

    targets: list[ChangeTarget] = ["C", "p", "w"]
    for target in targets:
        pdf, png = plot_landscape_grid(
            base=base,
            target=target,
            n_envs=args.n_envs,
            period=args.period,
            seed=args.seed,
            out_dir=args.out_dir,
        )
        print(f"Wrote {pdf.name} and {png.name}")

    pdf, png = plot_optimum_metrics(
        base=base,
        n_envs=args.metrics_n_envs,
        period=args.period,
        seed=args.seed,
        out_dir=args.out_dir,
    )
    print(f"Wrote {pdf.name} and {png.name} (n_envs={args.metrics_n_envs})")


if __name__ == "__main__":
    main()
