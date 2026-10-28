#!/usr/bin/env python3
"""
Anatomy of the feasibility cliff.

Row 1: mean strict robustness R (solid) and mean soft robustness R_soft
       (open markers, dashed) against the noise ratio, per method.
Row 2: window-feasibility rate against the noise ratio, per method.
Columns: the four dynamic operators. H and tau are fixed.

A large gap between the two curves in row 1, together with a collapsing curve
in row 2, identifies a loss of admissibility rather than a loss of value.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.analysis.load import load_campaign  # noqa: E402
from root_dkp_poc.viz.style import (  # noqa: E402
    METHOD_COLORS,
    METHOD_LABELS,
    apply_paper_style,
    helvetica,
    save_figure,
    style_square_box,
)

FIGURE_DIR = ROOT.parent / "paper" / "figures"
DEFAULT_RESULTS = ROOT / "results" / "main_v2"

TARGETS = ("p", "w", "C", "comb")
TARGET_LABELS = {
    "p": r"$\Phi_p$",
    "w": r"$\Phi_w$",
    "C": r"$\Phi_C$",
    "comb": r"$\Phi_{\mathrm{comb}}$",
}
METHODS = ("oracle", "myopic", "sma", "seasonal", "holt")
SIGMAS = (0.0, 0.5, 2.0)

HELV = helvetica(9)
HELV_S = helvetica(7.5)
HELV_B = helvetica(10, weight="bold")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--H", type=int, default=6)
    ap.add_argument("--tau", type=int, default=50)
    ap.add_argument("--out", type=Path, default=FIGURE_DIR / "cliff_decomposition")
    args = ap.parse_args()

    df = load_campaign(args.results_dir)
    df = df[(df["H"] == args.H) & (df["tau"] == args.tau) & (df["margin"] == 0.0)]

    apply_paper_style(9)
    fig, axes = plt.subplots(2, 4, figsize=(7.3, 4.35), sharey="row")
    fig.subplots_adjust(hspace=0.32, wspace=0.16, bottom=0.22)

    xs = np.arange(len(SIGMAS))

    for c, target in enumerate(TARGETS):
        sub = df[df["target"] == target]
        ax_top, ax_bot = axes[0, c], axes[1, c]

        for m in METHODS:
            g = sub[sub["predictor"] == m].groupby("sigma_ratio")
            if not len(g):
                continue
            strict = np.array([g.get_group(s)["mean_fa"].mean()
                               if s in g.groups else np.nan for s in SIGMAS])
            soft = np.array([g.get_group(s)["mean_fa_soft"].mean()
                             if s in g.groups else np.nan for s in SIGMAS])
            win = np.array([g.get_group(s)["window_feasible_rate"].mean()
                            if s in g.groups else np.nan for s in SIGMAS])
            col = METHOD_COLORS[m]
            lw = 1.8 if m == "oracle" else 1.3
            ax_top.plot(xs, strict, "-o", color=col, lw=lw, ms=3.6, zorder=3)
            if m != "oracle":
                ax_top.plot(xs, soft, "--", color=col, lw=1.0, alpha=0.85,
                            zorder=2)
                ax_top.plot(xs, soft, "o", color="white", mec=col, mew=1.1,
                            ms=3.8, zorder=2)
            ax_bot.plot(xs, win, "-o", color=col, lw=lw, ms=3.6)

        for ax in (ax_top, ax_bot):
            style_square_box(ax, square=False)
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{s:g}" for s in SIGMAS])
            ax.set_xlim(-0.25, len(SIGMAS) - 0.75)
            for lab in ax.get_xticklabels() + ax.get_yticklabels():
                lab.set_fontproperties(HELV_S)

        ax_top.set_title(TARGET_LABELS[target], fontproperties=HELV_B, pad=4)
        ax_top.set_ylim(bottom=0)
        ax_bot.set_ylim(-0.04, 1.06)
        ax_bot.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        if c == 0:
            ax_top.set_ylabel(r"$R$  and  $R_{\mathrm{soft}}$",
                              fontproperties=HELV)
            ax_bot.set_ylabel(r"$\pi_{\mathrm{win}}$", fontproperties=HELV)

    handles = [
        Line2D([], [], color=METHOD_COLORS[m], lw=1.6, marker="o", ms=3.6,
               label=METHOD_LABELS[m])
        for m in METHODS
    ]
    handles += [
        Line2D([], [], color="black", lw=1.4, marker="o", ms=3.6,
               label=r"strict $R$"),
        Line2D([], [], color="black", lw=1.0, ls="--", marker="o",
               mfc="white", ms=3.8, label=r"soft $R_{\mathrm{soft}}$"),
    ]
    fig.text(0.5, 0.105, r"$\sigma/A$", ha="center", fontproperties=HELV)
    fig.legend(handles=handles, prop=HELV_S, frameon=False, ncol=7,
               loc="lower center", bbox_to_anchor=(0.5, -0.02),
               handlelength=1.8, columnspacing=1.1)

    out = save_figure(fig, args.out)
    print("Wrote", *out, sep="\n  ")


if __name__ == "__main__":
    main()
