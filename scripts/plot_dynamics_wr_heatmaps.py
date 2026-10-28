#!/usr/bin/env python3
"""1×4 heatmaps of R̄_strict / R_strict^EXACT over (W, ρ).

One tile per deployable method (TMO, SMA, SEASONAL, HW) under Φ_comb,
n=100, Δe=50. Shared colour scale on [0, 1] (Okabe–Ito sky blue→yellow).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.viz.style import (  # noqa: E402
    METHOD_LABELS,
    OKABE_ITO,
    apply_paper_style,
    helvetica,
    save_figure,
)

METHODS = ("myopic", "sma", "seasonal", "holt")
W_LEVELS = (2, 4, 6, 8, 10)
RHO_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0)
N = 100
TAU = 50
TARGET = "comb"
SEEDS = tuple(range(42, 62))

# Low (≈0) → sky blue; high (≈1) → yellow (Okabe–Ito, two stops)
CMAP = LinearSegmentedColormap.from_list(
    "okabe_sky_yellow",
    [OKABE_ITO[1], OKABE_ITO[3]],  # #56B4E9 → #F0E442
)

HELV_TICK = helvetica(8.5)
HELV_LABEL = helvetica(9.5)
HELV_TITLE = helvetica(10.5, weight="bold")
HELV_CBAR = helvetica(8)
HELV_CELL = helvetica(7.5)

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"


def _load_ratio(frag: Path, method: str, seed: int) -> float:
    meth_p = frag / f"seed{seed}_{method}.json"
    exact_p = frag / f"seed{seed}_exact.json"
    if not meth_p.is_file() or not exact_p.is_file():
        return float("nan")
    meth = json.loads(meth_p.read_text())
    exact = json.loads(exact_p.read_text())
    if float(meth.get("config", {}).get("margin", 0.0) or 0.0) != 0.0:
        return float("nan")
    r_ex = float(exact["mean_fa"])
    if r_ex <= 0:
        return float("nan")
    return float(meth["mean_fa"]) / r_ex


def collect(results_dir: Path) -> dict[str, np.ndarray]:
    """method -> matrix shape (n_rho, n_W) of mean ratios; NaN if missing."""
    out: dict[str, np.ndarray] = {}
    for method in METHODS:
        mat = np.full((len(RHO_LEVELS), len(W_LEVELS)), np.nan)
        for wi, w in enumerate(W_LEVELS):
            for ri, rho in enumerate(RHO_LEVELS):
                frag = (
                    results_dir
                    / f"n{N}_H{w}_tau{TAU}_{TARGET}_sig{rho:g}_P4"
                    / "fragments"
                )
                if not frag.is_dir():
                    continue
                vals = [_load_ratio(frag, method, s) for s in SEEDS]
                vals = [v for v in vals if np.isfinite(v)]
                if vals:
                    mat[ri, wi] = float(np.mean(vals))
        out[method] = mat
        print(f"{METHOD_LABELS[method]}: finite={np.isfinite(mat).sum()}/{mat.size}", flush=True)
    return out


def plot_heatmaps(results_dir: Path, out_stem: Path) -> list[Path]:
    data = collect(results_dir)
    apply_paper_style(9)
    fig, axes = plt.subplots(1, 4, figsize=(8.6, 2.95), sharey=True, squeeze=True)
    fig.subplots_adjust(
        wspace=0.06, left=0.07, right=0.99, top=0.80, bottom=0.16
    )
    letters = ("a", "b", "c", "d")
    im = None
    for ax, method, letter in zip(axes, METHODS, letters):
        mat = data[method]
        im = ax.imshow(
            mat,
            origin="lower",
            aspect="equal",
            cmap=CMAP,
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        # Hatch / light mask for missing cells
        missing = np.isnan(mat)
        if missing.any():
            overlay = np.ma.masked_where(~missing, np.ones_like(mat))
            ax.imshow(
                overlay,
                origin="lower",
                aspect="equal",
                cmap=ListedColormap(["#e8e8e8"]),
                vmin=0,
                vmax=1,
                interpolation="nearest",
                zorder=2,
            )
        # Numeric labels (two decimals); dark text on light cells, white on dark.
        for ri in range(mat.shape[0]):
            for wi in range(mat.shape[1]):
                val = mat[ri, wi]
                if not np.isfinite(val):
                    continue
                # Both stops are light; keep dark labels throughout
                txt_color = "black"
                ax.text(
                    wi,
                    ri,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontproperties=HELV_CELL,
                    zorder=3,
                )
        ax.set_xticks(np.arange(len(W_LEVELS)))
        ax.set_xticklabels([str(w) for w in W_LEVELS])
        ax.set_yticks(np.arange(len(RHO_LEVELS)))
        ax.set_yticklabels([f"{r:g}" for r in RHO_LEVELS])
        ax.set_xlabel(r"$W$", fontproperties=HELV_LABEL)
        ax.set_title(
            f"({letter}) {METHOD_LABELS[method]}",
            fontproperties=HELV_TITLE,
            pad=5,
        )
        ax.tick_params(direction="out", length=3, width=0.8, colors="black")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("black")
            spine.set_linewidth(0.9)
        ax.set_box_aspect(1)
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_fontproperties(HELV_TICK)

    axes[0].set_ylabel(r"Noise ratio $\rho$", fontproperties=HELV_LABEL)

    # Compact horizontal colour scale, top-right; title at the left (start).
    cax = fig.add_axes([0.78, 0.91, 0.19, 0.032])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.tick_params(labelsize=7, length=2, pad=1)
    for lab in cb.ax.get_xticklabels():
        lab.set_fontproperties(HELV_TICK)
    cb.ax.text(
        -0.04,
        0.5,
        r"mean $r=\overline{R}_{\mathrm{strict}}"
        r"/\overline{R}_{\mathrm{strict}}^{\mathrm{EXACT}}$",
        transform=cb.ax.transAxes,
        ha="right",
        va="center",
        fontproperties=HELV_CBAR,
    )

    return save_figure(fig, out_stem)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--results-dir", type=Path, default=ROOT / "results" / "main_n100"
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=FIGURE_DIR / "dynamics_wr_heatmaps_n100_comb",
    )
    args = ap.parse_args()
    for path in plot_heatmaps(args.results_dir, args.out):
        print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
