#!/usr/bin/env python3
"""Safety-margin recovery at the default holding horizon W=2.

Columns are the constraint-driven operators. Rows report paired strict
robustness relative to ORACLE and realized window feasibility. Curves compare
TMO+SM, SMA+SM, SEASONAL+SM, and HW+SM at rho in {0.5, 2}; whiskers are 95%
Student-t CIs over the twenty paired seeds.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.analysis.load import load_campaign  # noqa: E402
from root_dkp_poc.viz.style import (  # noqa: E402
    METHOD_COLORS,
    apply_paper_style,
    helvetica,
    save_figure,
    style_square_box,
)

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"
MARGIN_RESULTS = ROOT / "results" / "margin_n100"
MAIN_RESULTS = ROOT / "results" / "main_n100"

TARGETS = ("w", "C", "comb")
TARGET_LABELS = {
    "w": r"$\Phi_w$",
    "C": r"$\Phi_C$",
    "comb": r"$\Phi_{\mathrm{comb}}$",
}
SIGMAS = (0.5, 2.0)
H = 2
METHODS = ("myopic", "sma", "seasonal", "holt")
METHOD_LABELS = {
    "myopic": "TMO+SM",
    "sma": "SMA+SM",
    "seasonal": "SEASONAL+SM",
    "holt": "HW+SM",
}
METHOD_MARKERS = {
    "myopic": "s",
    "sma": "D",
    "seasonal": "o",
    "holt": "^",
}
SIGMA_STYLES = {0.5: "-", 2.0: "--"}

HELV = helvetica(9)
HELV_S = helvetica(7.5)
HELV_B = helvetica(10, weight="bold")


def _mean_ci(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, 0.0
    se = float(np.std(values, ddof=1) / np.sqrt(len(values)))
    return mean, float(stats.t.ppf(0.975, len(values) - 1) * se)


def oracle_by_seed(
    main_df, target: str, sigma: float, H: int = H, tau: int = 50
) -> dict[int, float]:
    sel = main_df[
        (main_df["target"] == target)
        & (main_df["sigma_ratio"] == sigma)
        & (main_df["H"] == H)
        & (main_df["tau"] == tau)
        & (main_df["predictor"] == "oracle")
    ]
    return {
        int(row.seed): float(row.mean_fa)
        for row in sel[["seed", "mean_fa"]].itertuples(index=False)
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin-dir", type=Path, default=MARGIN_RESULTS)
    ap.add_argument("--main-dir", type=Path, default=MAIN_RESULTS)
    ap.add_argument("--out", type=Path, default=FIGURE_DIR / "margin_recovery")
    args = ap.parse_args()

    mdf = load_campaign(args.margin_dir)
    main_df = load_campaign(args.main_dir)
    lams = sorted(mdf["margin"].unique())

    apply_paper_style(9)
    fig, axes = plt.subplots(2, len(TARGETS), figsize=(7.7, 5.8), squeeze=False)
    fig.subplots_adjust(
        hspace=0.34, wspace=0.30, left=0.09, right=0.98, top=0.91, bottom=0.20
    )

    for c, target in enumerate(TARGETS):
        for r, metric in enumerate(("mean_fa", "window_feasible_rate")):
            ax = axes[r, c]
            for method in METHODS:
                for sigma in SIGMAS:
                    sub = mdf[
                        (mdf["target"] == target)
                        & (mdf["sigma_ratio"] == sigma)
                        & (mdf["H"] == H)
                        & (mdf["tau"] == 50)
                        & (mdf["predictor"] == method)
                    ]
                    oracle = oracle_by_seed(main_df, target, sigma)
                    means, halfs = [], []
                    for lam in lams:
                        cell = sub[sub["margin"] == lam]
                        if metric == "mean_fa":
                            vals = np.asarray(
                                [
                                    float(row.mean_fa) / oracle[int(row.seed)]
                                    for row in cell.itertuples(index=False)
                                    if int(row.seed) in oracle
                                    and oracle[int(row.seed)] > 0
                                ]
                            )
                        else:
                            vals = cell[metric].to_numpy(dtype=float)
                        mean, half = _mean_ci(vals)
                        means.append(mean)
                        halfs.append(half)
                    color = METHOD_COLORS[method]
                    ax.errorbar(
                        lams,
                        means,
                        yerr=halfs,
                        fmt=METHOD_MARKERS[method],
                        ls=SIGMA_STYLES[sigma],
                        color=color,
                        ecolor=color,
                        lw=1.35,
                        elinewidth=0.85,
                        capsize=2.2,
                        capthick=0.85,
                        ms=4.0,
                        markeredgecolor="black",
                        markeredgewidth=0.35,
                        zorder=3,
                    )

            if metric == "mean_fa":
                ax.axhline(1.0, color="black", lw=0.8, ls=":", zorder=1)
            style_square_box(ax, square=True)
            ax.set_ylim(-0.03, 1.08)
            ax.set_xticks(lams)
            ax.set_xlim(-0.15, max(lams) + 0.15)
            for lab in ax.get_xticklabels() + ax.get_yticklabels():
                lab.set_fontproperties(HELV_S)
            if r == 0:
                ax.set_title(TARGET_LABELS[target], fontproperties=HELV_B, pad=6)
            if r == 1:
                ax.set_xlabel(
                    r"margin coefficient $\lambda$", fontproperties=HELV
                )
            if c == 0:
                ylabel = (
                    r"$\overline{R}_{\mathrm{strict}}"
                    r"/R_{\mathrm{ORACLE}}$"
                    if r == 0
                    else r"$\overline{\pi}_{\mathrm{win}}$"
                )
                ax.set_ylabel(ylabel, fontproperties=HELV)

    handles = [
        Line2D(
            [],
            [],
            color=METHOD_COLORS[m],
            marker=METHOD_MARKERS[m],
            lw=1.4,
            ms=4,
            label=METHOD_LABELS[m],
        )
        for m in METHODS
    ]
    handles += [
        Line2D(
            [],
            [],
            color="black",
            ls=SIGMA_STYLES[s],
            lw=1.3,
            label=rf"$\rho={s:g}$",
        )
        for s in SIGMAS
    ]
    handles.append(
        Line2D([], [], color="black", lw=0.8, ls=":", label="ORACLE ceiling")
    )
    fig.legend(
        handles=handles,
        prop=HELV_S,
        frameon=False,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.02),
        handlelength=1.8,
        columnspacing=1.0,
    )

    out = save_figure(fig, args.out)
    print("Wrote", *out, sep="\n  ")


if __name__ == "__main__":
    main()
