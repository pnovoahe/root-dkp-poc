#!/usr/bin/env python3
"""3×3 change-dynamics facet grid at the default Φ_comb slice.

Rows (factor on x-axis; symbol on the right):
  ρ   noise ratio           (hold W=2, Δe=50)
  Δe  change interval       (hold W=2, ρ=0)
  W   deployment horizon    (hold Δe=50, ρ=0)

Columns:
  R̄_strict / R_strict^EXACT
  R̄_soft   / R_soft^EXACT
  π̄_win

Means ± 95% Student-t CI; methods ORACLE/TMO/SMA/SEASONAL/HW.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from plot_factor_response import (  # noqa: E402
    FACTORS,
    METHODS,
    load_panel_series,
    _draw_series,
    _style_axes,
)

sys.path.insert(0, str(ROOT / "src"))
from root_dkp_poc.viz.style import (  # noqa: E402
    METHOD_LABELS,
    apply_paper_style,
    helvetica,
    save_figure,
)

# Columns: (kind, metric, title)
COLUMNS = (
    ("ratio", "mean_fa", r"mean $r=\overline{R}_{\mathrm{strict}}"
     r"/\overline{R}_{\mathrm{strict}}^{\mathrm{EXACT}}$"),
    ("ratio", "mean_fa_soft", r"mean $\overline{R}_{\mathrm{soft}}"
     r"/\overline{R}_{\mathrm{soft}}^{\mathrm{EXACT}}$"),
    ("rate", "window_feasible_rate", r"$\overline{\pi}_{\mathrm{win}}$"),
)

# Rows: (factor key, right-hand symbol)
ROWS = (
    ("noise", r"$\rho$"),
    ("frequency", r"$\Delta e$"),
    ("horizon", r"$W$"),
)

HELV_TICK = helvetica(8)
HELV_LABEL = helvetica(9)
HELV_COL = helvetica(10, weight="bold")
HELV_ROW = helvetica(12, weight="bold")
HELV_LEG = helvetica(8)

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"


def plot_dynamics_facets(
    results_dir: Path,
    out_stem: Path,
    *,
    n: int = 100,
) -> list[Path]:
    apply_paper_style(9)
    n_rows, n_cols = len(ROWS), len(COLUMNS)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(7.8, 8.2), sharey=True, squeeze=False
    )
    fig.subplots_adjust(
        wspace=0.28, hspace=0.42, left=0.08, right=0.88, top=0.92, bottom=0.10
    )

    for r, (fkey, row_sym) in enumerate(ROWS):
        factor = FACTORS[fkey]
        xs = np.asarray(factor.levels, dtype=float)
        for c, (kind, metric, col_title) in enumerate(COLUMNS):
            ax = axes[r, c]
            series = load_panel_series(
                results_dir, factor, kind, metric, n=n
            )
            _draw_series(ax, series, xs)
            _style_axes(ax)
            ax.set_ylim(-0.02, 1.05)
            ax.set_box_aspect(1)
            ax.set_xticks(xs)
            if factor.tick_fmt == "d":
                ax.set_xticklabels([f"{int(v)}" for v in factor.levels])
            else:
                ax.set_xticklabels([f"{v:g}" for v in factor.levels])
            for lab in ax.get_yticklabels():
                lab.set_fontproperties(HELV_TICK)
            for lab in ax.get_xticklabels():
                lab.set_fontproperties(HELV_TICK)

            if r == 0:
                ax.set_title(col_title, fontproperties=HELV_COL, pad=8)
            if c == 1:
                ax.set_xlabel(factor.xlabel, fontproperties=HELV_LABEL)

            if c == n_cols - 1:
                ax.text(
                    1.10,
                    0.5,
                    row_sym,
                    transform=ax.transAxes,
                    ha="left",
                    va="center",
                    fontproperties=HELV_ROW,
                    clip_on=False,
                )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.48, 0.01),
        ncol=len(METHODS),
        frameon=False,
        prop=HELV_LEG,
        handlelength=1.6,
        columnspacing=1.2,
    )
    return save_figure(fig, out_stem)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    results_dir = args.results_dir or (
        ROOT / "results" / ("main_v2" if args.n == 50 else f"main_n{args.n}")
    )
    out = args.out or (
        FIGURE_DIR / f"dynamics_facets_n{args.n}_comb"
    )
    for p in plot_dynamics_facets(results_dir, out, n=args.n):
        print(f"Wrote {p}", flush=True)


if __name__ == "__main__":
    main()
