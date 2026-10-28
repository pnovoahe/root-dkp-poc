#!/usr/bin/env python3
"""
Pedagogical example of recurrent-with-noise dynamics for a scalar series y_t.

Shows rho in {0, 0.5, 2} with the same Gaussian draws, and marks timesteps
where the noisy value is projected (clipped) onto [ell, u]. Resampling is
omitted so that clipping remains visible (unlike the experimental generator).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.viz.style import (  # noqa: E402
    OKABE_ITO,
    apply_paper_style,
    helvetica,
    save_figure,
)

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"

Y_BAR = 100.0
A_Y = 25.0
PERIOD = 4
PHI = 0.0
ELL, U = 60.0, 140.0
N_T = 24
SEED = 7
RHOS = (0.0, 0.5, 2.0)

C_MU = "#000000"
C_RHO = {
    0.0: OKABE_ITO[2],
    0.5: OKABE_ITO[4],
    2.0: OKABE_ITO[5],
}
LS = {
    0.0: "-",
    0.5: "--",
    2.0: "-.",
}

HELV = helvetica(9)
HELV_S = helvetica(7.5)
HELV_B = helvetica(9.5, weight="bold")
HELV_ANN = helvetica(8)


def _mu(t: np.ndarray) -> np.ndarray:
    return Y_BAR + A_Y * np.sin(2.0 * np.pi * (t % PERIOD) / PERIOD + PHI)


def _clip(z: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.minimum(hi, np.maximum(lo, z))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=FIGURE_DIR / "change_dynamics_example")
    args = ap.parse_args()

    apply_paper_style(9)

    t = np.arange(N_T)
    mu = _mu(t)
    rng = np.random.default_rng(SEED)
    eps = rng.normal(size=N_T)

    fig, ax = plt.subplots(figsize=(5.6, 2.55))
    fig.subplots_adjust(bottom=0.22, top=0.90, left=0.11, right=0.98)

    ax.axhline(ELL, color="#888888", lw=0.8, ls=":", zorder=1)
    ax.axhline(U, color="#888888", lw=0.8, ls=":", zorder=1)

    ax.text(
        N_T - 0.4, U + 2.2, rf"$u_y={U:g}$",
        ha="right", va="bottom", fontproperties=HELV_ANN, color="#555555",
    )
    ax.text(
        N_T - 0.4, ELL - 5.0, rf"$\ell_y={ELL:g}$",
        ha="right", va="top", fontproperties=HELV_ANN, color="#555555",
    )

    for rho in RHOS:
        sigma = rho * A_Y
        z = mu + sigma * eps
        y = _clip(z, ELL, U)
        clipped = (z < ELL) | (z > U)
        label = rf"$\rho={rho:g}$"
        ax.plot(
            t, y, LS[rho], color=C_RHO[rho], lw=1.35 if rho else 1.5,
            zorder=3 + int(rho > 0), label=label,
        )
        if np.any(clipped):
            ax.plot(
                t[clipped], y[clipped], "x",
                color=C_RHO[rho], ms=6.5, mew=1.6, zorder=6,
            )

    ax.set_xlim(-0.5, N_T - 0.5)
    ax.set_ylim(ELL - 18, U + 18)
    ax.set_xlabel(r"$t$", fontproperties=HELV)
    ax.set_ylabel(r"$y_t$", fontproperties=HELV)
    ax.set_xticks(np.arange(0, N_T, 4))
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontproperties(HELV_S)

    leg = ax.legend(
        prop=HELV_S, loc="upper left", ncol=3,
        bbox_to_anchor=(0.02, 1.02),
        frameon=True, fancybox=False, edgecolor="black",
        facecolor="white", framealpha=1.0,
        handlelength=1.4, borderaxespad=0.0, labelspacing=0.2,
        handletextpad=0.35, borderpad=0.3, columnspacing=0.85,
    )
    leg.get_frame().set_linewidth(0.55)

    out = save_figure(fig, args.out)
    print("Wrote", *out, sep="\n  ")


if __name__ == "__main__":
    main()
