#!/usr/bin/env python3
"""Backward-compatible wrapper: noise-response 2×2 (see plot_factor_response)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from plot_factor_response import FACTORS, plot_factor_curves  # noqa: E402

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    factor = FACTORS["noise"]
    results_dir = args.results_dir or (
        ROOT / "results" / ("main_v2" if args.n == 50 else f"main_n{args.n}")
    )
    out = args.out or (FIGURE_DIR / factor.out_stem.format(n=args.n))
    for p in plot_factor_curves(results_dir, factor, out, n=args.n):
        print(f"Wrote {p}", flush=True)


if __name__ == "__main__":
    main()
