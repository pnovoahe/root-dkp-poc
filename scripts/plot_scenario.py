#!/usr/bin/env python3
"""
Illustrative ROOT-DKP figure (no campaign data required).

Panel (a): capacity trajectory under Phi_C, with the total weight of a packing
chosen myopically at one deployment time overlaid, showing where the committed
packing leaves the feasible region.

Panel (b): the same deployment scored per environment, contrasting the strict
and soft criteria.

Panel (c): why forecast error on a constraint parameter is asymmetric, and what
the safety margin does about it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.knapsack import is_feasible, profit  # noqa: E402
from root_dkp_poc.problem.environment import DynamicKnapsackEnvironment  # noqa: E402
from root_dkp_poc.search.exact import _knapsack_dp  # noqa: E402
from root_dkp_poc.viz.style import (  # noqa: E402
    OKABE_ITO,
    apply_paper_style,
    helvetica,
    save_figure,
)

FIGURE_DIR = ROOT.parent / "paper" / "figures"

C_CLEAN = "#9a9a9a"
C_NOISY = OKABE_ITO[4]   # blue
C_WEIGHT = "#000000"
C_OK = OKABE_ITO[2]      # green
C_BAD = OKABE_ITO[5]     # vermillion

HELV = helvetica(9)
HELV_S = helvetica(7.5)
HELV_B = helvetica(9, weight="bold")


def _env(sigma: float, seed: int, n_envs: int) -> DynamicKnapsackEnvironment:
    return DynamicKnapsackEnvironment(
        n=50,
        n_deploy=n_envs,
        n_envs=n_envs,
        target="C",
        period=4.0,
        sigma_ratio=sigma,
        instance_class="bou-s-c",
        seed=seed,
    )


def _myopic_packing(env: DynamicKnapsackEnvironment, t: int) -> np.ndarray:
    """Optimal packing for the single environment at index t (the TMO decision)."""
    e = env.sequence[t]
    return _knapsack_dp(e.profits, e.weights, e.capacity)


def main() -> None:
    apply_paper_style(9)
    n_envs = 14
    t_dep = 4
    H = 6

    env0 = _env(0.0, seed=3, n_envs=n_envs)
    env1 = _env(0.5, seed=3, n_envs=n_envs)

    caps0 = np.array([e.capacity for e in env0.sequence], dtype=float)
    caps1 = np.array([e.capacity for e in env1.sequence], dtype=float)

    x = _myopic_packing(env1, t_dep)
    load = float(np.dot(env1.sequence[t_dep].weights, x))

    t = np.arange(n_envs)
    win = np.arange(t_dep, t_dep + H)
    feas = np.array([is_feasible(x, env1.sequence[i]) for i in win])

    # Top: (a) full-width plot + right legend. Bottom: square (b)|(c) + (c) legend.
    fig = plt.figure(figsize=(7.2, 5.15))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.42)
    top = outer[0].subgridspec(1, 2, width_ratios=[5.2, 1.45], wspace=0.04)
    bot = outer[1].subgridspec(1, 3, width_ratios=[1.0, 1.0, 0.58], wspace=0.40)

    ax_a = fig.add_subplot(top[0, 0])
    ax_a_leg = fig.add_subplot(top[0, 1])
    ax_a_leg.axis("off")

    ax_b = fig.add_subplot(bot[0, 0])
    ax_c = fig.add_subplot(bot[0, 1])
    ax_c_leg = fig.add_subplot(bot[0, 2])
    ax_c_leg.axis("off")
    ax_b.set_box_aspect(1)
    ax_c.set_box_aspect(1)

    # ------------------------- panel (a) -------------------------
    ax = ax_a
    ax.axvspan(t_dep - 0.45, t_dep + H - 0.55, color="#eeeeee", zorder=0,
               lw=0)
    for i, ok in zip(win, feas):
        if not ok:
            ax.axvspan(i - 0.42, i + 0.42, color=C_BAD, alpha=0.16, lw=0,
                       zorder=1)
    ax.plot(t, caps0, "-", color=C_CLEAN, lw=1.0, zorder=2,
            label=r"$C(t)$, $\sigma/A=0$")
    ax.plot(t, caps1, "-o", color=C_NOISY, ms=3.0, lw=1.3, zorder=3,
            label=r"$C(t)$, $\sigma/A=0.5$")
    ax.axhline(load, color=C_WEIGHT, lw=1.4, ls="--", zorder=4,
               label=r"load of deployed $\mathbf{x}$")
    ax.plot(win[~feas], np.full((~feas).sum(), load), "X", color=C_BAD,
            ms=6.5, mec="black", mew=0.6, zorder=6)
    ax.axvline(t_dep, color="black", lw=0.8, ls=":", zorder=5)
    ax.set_xlim(-0.6, n_envs - 0.4)
    ax.set_ylim(caps1.min() - 1400, caps1.max() + 2600)
    ax.annotate("deploy at $t$", xy=(t_dep, ax.get_ylim()[1]), xytext=(3, -3),
                textcoords="offset points", fontproperties=HELV_S,
                ha="left", va="top")
    ax.set_xlabel("environment", fontproperties=HELV)
    ax.set_ylabel("capacity / load", fontproperties=HELV)
    ax.set_title("(a) Committed packing vs. moving bound",
                 fontproperties=HELV_B, fontsize=8.0, pad=4)
    handles_a, labels_a = ax.get_legend_handles_labels()
    ax_a_leg.legend(
        handles_a,
        labels_a,
        prop=HELV_S,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(0.0, 0.5),
        handlelength=1.5,
        borderaxespad=0.0,
        labelspacing=0.35,
    )

    # ------------------------- panel (b) -------------------------
    ax = ax_b
    per_step = np.array(
        [profit(x, env1.sequence[i]) if is_feasible(x, env1.sequence[i]) else 0.0
         for i in win],
        dtype=float,
    )
    cols = [C_OK if v > 0 else C_BAD for v in per_step]
    ax.bar(np.arange(H), per_step, color=cols, edgecolor="black", lw=0.7,
           width=0.66, zorder=3)
    soft = per_step.mean()
    top_val = per_step.max()
    ax.set_ylim(0, top_val * 1.34)
    ax.axhline(soft, color=C_NOISY, lw=1.4, ls="--", zorder=4)
    ax.annotate(r"$F^{a}_{\mathrm{soft}}$", xy=(2.5, soft), xytext=(0, 4),
                textcoords="offset points", color=C_NOISY,
                fontproperties=HELV_S, ha="center", va="bottom")
    ax.annotate(r"$F^{a}=0$  (window not survived)",
                xy=(H / 2 - 0.5, top_val * 1.20), fontproperties=HELV_S,
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor=C_BAD, lw=0.8))
    ax.set_xticks(np.arange(H))
    ax.set_xticklabels([str(h) for h in range(H)])
    ax.set_xlabel("offset $h$ within window", fontproperties=HELV)
    ax.set_ylabel(r"$f(\mathbf{x},t+h)$", fontproperties=HELV)
    ax.set_title("(b) Strict scoring of one deployment",
                 fontproperties=HELV_B, fontsize=8.0, pad=4)

    # ------------------------- panel (c) -------------------------
    ax = ax_c
    grid = np.linspace(-3.4, 3.4, 500)
    dens = np.exp(-0.5 * grid**2) / np.sqrt(2 * np.pi)
    ax.plot(grid, dens, color="black", lw=1.2, zorder=4)
    ax.fill_between(grid, dens, where=grid >= 0, color=C_OK, alpha=0.35,
                    lw=0, zorder=2, label="conservative: some profit forgone")
    ax.fill_between(grid, dens, where=grid <= 0, color=C_BAD, alpha=0.45,
                    lw=0, zorder=2, label=r"optimistic: $F^{a}=0$")
    ax.axvline(0.0, color="black", lw=0.9, ls=":", zorder=5)
    ax.set_xlim(-3.4, 3.4)
    ax.set_ylim(0, dens.max() * 1.62)
    y_ar = dens.max() * 1.05
    ax.annotate("", xy=(1.5, y_ar), xytext=(0.0, y_ar),
                arrowprops=dict(arrowstyle="->", lw=1.1, color="black"))
    ax.annotate(r"margin $\lambda\hat{s}$", xy=(0.75, y_ar), xytext=(0, 4),
                textcoords="offset points", fontproperties=HELV_S,
                ha="center", va="bottom")
    ax.set_yticks([])
    ax.set_xticks([-2, 0, 2])
    ax.set_xticklabels([r"$-2\hat{s}$", "0", r"$+2\hat{s}$"])
    ax.set_xlabel(r"$C(t+h)-\widehat{C}(t+h)$", fontproperties=HELV)
    ax.set_ylabel("density", fontproperties=HELV)
    ax.set_title("(c) Asymmetric cost of forecast error",
                 fontproperties=HELV_B, fontsize=8.0, pad=4)
    handles_c, labels_c = ax.get_legend_handles_labels()
    ax_c_leg.legend(
        handles_c,
        labels_c,
        prop=HELV_S,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(0.0, 0.5),
        handlelength=1.1,
        borderaxespad=0.0,
        labelspacing=0.35,
        handletextpad=0.5,
    )

    for a in (ax_a, ax_b, ax_c):
        for lab in a.get_xticklabels() + a.get_yticklabels():
            lab.set_fontproperties(HELV_S)

    out = save_figure(fig, FIGURE_DIR / "scenario_illustration")
    print("Wrote", *out, sep="\n  ")


if __name__ == "__main__":
    main()
