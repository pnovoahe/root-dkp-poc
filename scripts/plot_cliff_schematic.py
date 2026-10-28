#!/usr/bin/env python3
"""
Schematic of the ROOT-DKP feasibility cliff (no campaign data).

Panel (a): capacity trajectory shaped as a smooth M, with the load of a single
           packing x under true, underestimated, and overestimated weights.
Panel (b): R_soft (light gray, behind) and R_strict (white, gray edge) for
           all 16 packings of an n=4 instance, with the cliff annotated.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.viz.style import (  # noqa: E402
    OKABE_ITO,
    apply_paper_style,
    helvetica,
    save_figure,
)

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"

C_CURVE = "#000000"
C_TRUE = OKABE_ITO[4]
C_UNDER = OKABE_ITO[2]
C_OVER = OKABE_ITO[5]
C_SOFT_FACE = "white"
C_SOFT_EDGE = "#000000"
C_STRICT = OKABE_ITO[4]
C_WIN = "#eeeeee"

T = np.arange(1, 9)
C = np.array([8.0, 10.0, 5.2, 4.0, 8.5, 10.0, 8.0, 6.5])
W_ITEMS = np.array([1.5, 2.0, 2.5, 3.5])
P_ITEMS = W_ITEMS + 1.0
X_STAR = np.array([0, 1, 0, 1], dtype=int)
SCALE_U = 0.60
SCALE_O = 1.60
T_DEP = 2
W_LEN = 6
WIN = np.arange(T_DEP, T_DEP + W_LEN)

HELV = helvetica(9)
HELV_S = helvetica(7.5)
HELV_B = helvetica(9.5, weight="bold")
HELV_ANN = helvetica(8)


def _smooth_capacity(t: np.ndarray, c: np.ndarray, n: int = 240) -> tuple[np.ndarray, np.ndarray]:
    t_fine = np.linspace(t[0], t[-1], n)
    try:
        from scipy.interpolate import CubicSpline

        c_fine = CubicSpline(t, c, bc_type="natural")(t_fine)
    except Exception:
        c_fine = np.interp(t_fine, t, c)
    return t_fine, c_fine


def _all_packings(n: int = 4) -> np.ndarray:
    idx = np.arange(2**n)
    bits = ((idx[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(int)
    return bits


def _fitness(load: float, profit: float, caps: np.ndarray) -> np.ndarray:
    return np.where(load <= caps, profit, 0.0)


def _robustness(fit: np.ndarray, profit: float, win: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    window = fit[np.isin(t, win)]
    r_soft = float(window.mean())
    if profit <= 0.0:
        return 0.0, 0.0
    r_strict = float(profit) if bool(np.all(window > 0.0)) else 0.0
    return r_soft, r_strict


def _cliff_runs(is_cliff: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    i = 0
    n = len(is_cliff)
    while i < n:
        if not is_cliff[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and is_cliff[j + 1]:
            j += 1
        runs.append((i, j))
        i = j + 1
    return runs


def _open_square(ax) -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(True)
    ax.spines["left"].set_edgecolor("black")
    ax.spines["bottom"].set_edgecolor("black")
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.set_box_aspect(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=FIGURE_DIR / "cliff_schematic")
    args = ap.parse_args()

    apply_paper_style(9)

    load_true = float(W_ITEMS @ X_STAR)
    load_u = float((SCALE_U * W_ITEMS) @ X_STAR)
    load_o = float((SCALE_O * W_ITEMS) @ X_STAR)

    packings = _all_packings(4)
    loads = packings @ W_ITEMS
    profits = packings @ P_ITEMS
    r_soft = np.zeros(len(packings))
    r_strict = np.zeros(len(packings))
    for k, (ld, pr) in enumerate(zip(loads, profits)):
        fit = _fitness(float(ld), float(pr), C)
        r_soft[k], r_strict[k] = _robustness(fit, float(pr), WIN, T)

    is_cliff = (r_soft > 1e-9) & (r_strict < 1e-9)
    runs = _cliff_runs(is_cliff)

    t_fine, c_fine = _smooth_capacity(T, C)

    fig, axes = plt.subplots(1, 2, figsize=(6.15, 3.35))
    fig.subplots_adjust(wspace=0.32, bottom=0.22, top=0.93, left=0.10, right=0.98)

    # ------------------------- (a) -------------------------
    ax = axes[0]
    ax.add_patch(Rectangle(
        (WIN[0], 1.0), WIN[-1] - WIN[0], 10.0,
        facecolor=C_WIN, edgecolor="none", zorder=0, clip_on=True,
    ))
    ax.plot(t_fine, c_fine, "-", color=C_CURVE, lw=1.35, zorder=2)
    ax.plot(T, C, "-o", color=C_CURVE, ms=3.4, lw=0.0, zorder=3, label=r"$C^{(t)}$")
    ax.axhline(load_u, color=C_UNDER, lw=1.25, ls="-.", zorder=4,
              label=r"$\mathbf{w}_{u}^{\top}\mathbf{x}$")
    ax.axhline(load_true, color=C_TRUE, lw=1.35, ls="--", zorder=4,
              label=r"$\mathbf{w}^{\top}\mathbf{x}$")
    ax.axhline(load_o, color=C_OVER, lw=1.25, ls=":", zorder=4,
              label=r"$\mathbf{w}_{o}^{\top}\mathbf{x}$")
    win_mask = np.isin(T, WIN)
    for load, col in ((load_u, C_UNDER), (load_true, C_TRUE), (load_o, C_OVER)):
        inf = T[win_mask & (load > C)]
        if inf.size:
            ax.plot(inf, np.full(inf.shape, load), "x", color=col, ms=7.2,
                    mew=2.0, zorder=6)
    ax.set_xlim(0.6, 8.4)
    ax.set_ylim(1.0, 11.6)
    ax.annotate(
        "",
        xy=(WIN[-1], 2.0),
        xytext=(WIN[0], 2.0),
        arrowprops={
            "arrowstyle": "<->",
            "color": "black",
            "lw": 0.95,
            "shrinkA": 0,
            "shrinkB": 0,
        },
        zorder=7,
    )
    ax.text(
        0.5 * (WIN[0] + WIN[-1]),
        2.55,
        r"$\mathcal{W}^{(2)}$",
        ha="center",
        va="center",
        fontproperties=HELV_ANN,
        color="black",
        zorder=8,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 1.0},
    )
    leg_a = ax.legend(
        prop=HELV_S, loc="upper left", ncol=4,
        bbox_to_anchor=(0.04, 1.0),
        frameon=True, fancybox=False, edgecolor="black",
        facecolor="white", framealpha=1.0,
        handlelength=1.25, borderaxespad=0.0, labelspacing=0.18,
        handletextpad=0.35, borderpad=0.3, columnspacing=0.7,
    )
    leg_a.get_frame().set_linewidth(0.55)
    ax.set_xticks(T)
    ax.set_xlabel(r"$t$", fontproperties=HELV)
    ax.set_ylabel(r"$C^{(t)}$ / $\mathbf{w}^{\top}\mathbf{x}$", fontproperties=HELV)
    ax.set_title("(a)", fontproperties=HELV_B, pad=8)

    # ------------------------- (b) -------------------------
    ax = axes[1]
    xs = np.arange(len(packings))
    soft_on = r_soft > 1e-9
    ax.bar(
        xs[soft_on], r_soft[soft_on], width=1.0, color=C_SOFT_FACE,
        edgecolor=C_SOFT_EDGE, linewidth=0.65, linestyle=":", zorder=2,
        label=r"$R_{\mathrm{soft}}$",
    )
    strict_on = r_strict > 1e-9
    ax.bar(
        xs[strict_on], r_strict[strict_on], width=1.0,
        color=C_STRICT, edgecolor="none", zorder=3,
        label=r"$R_{\mathrm{strict}}$",
    )

    label_x, label_y = 10.2, 9.55
    ax.text(
        label_x, label_y, "Cliff effect",
        ha="center", va="bottom", fontproperties=HELV_ANN, zorder=7,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 1.0},
    )
    for i0, i1 in runs:
        xc = 0.5 * (i0 + i1)
        ic = int(round(xc))
        yc = float(r_soft[ic]) + 0.10
        ax.annotate(
            "",
            xy=(xc, yc),
            xytext=(label_x, label_y - 0.02),
            arrowprops={
                "arrowstyle": "->",
                "color": "black",
                "lw": 0.95,
                "shrinkA": 2.0,
                "shrinkB": 1.0,
            },
            zorder=6,
        )

    labels = ["".join(map(str, row)) for row in packings]
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=90, fontproperties=helvetica(6.5))
    ax.set_xlim(-0.7, len(packings) - 0.3)
    ax.set_ylim(0.0, 11.2)
    ax.set_xlabel(r"$\mathbf{x}$", fontproperties=HELV)
    ax.set_ylabel(r"$R_{\mathrm{soft}}^{(2)}$, $R_{\mathrm{strict}}^{(2)}$",
                  fontproperties=HELV)
    ax.set_title("(b)", fontproperties=HELV_B, pad=8)
    leg_b = ax.legend(
        prop=HELV_S, frameon=True, fancybox=False, loc="upper left", ncol=2,
        bbox_to_anchor=(0.04, 1.0),
        edgecolor="black", facecolor="white", framealpha=1.0,
        handlelength=1.0, borderaxespad=0.0, labelspacing=0.2,
        columnspacing=0.9, handletextpad=0.4, borderpad=0.35,
    )
    leg_b.get_frame().set_linewidth(0.55)

    for a in axes:
        _open_square(a)
        for lab in a.get_xticklabels() + a.get_yticklabels():
            if a is not axes[1] or lab not in a.get_xticklabels():
                lab.set_fontproperties(HELV_S)

    out = save_figure(fig, args.out)
    print("Wrote", *out, sep="\n  ")


if __name__ == "__main__":
    main()
