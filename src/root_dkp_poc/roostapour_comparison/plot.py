"""Mean ± SE offline-error curve for the Roostapour calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from ..viz.style import OKABE_ITO, apply_paper_style, save_figure, style_square_box

# Floor so a log axis can show generations where the mean error is exactly 0.
LOG_Y_FLOOR = 0.5


def plot_offline_error(
    summary: pd.DataFrame,
    *,
    tau: int,
    n_deploy: int,
    out_stem: Path,
    n_runs: int,
    yscale: str = "linear",
    n_envs: int | None = None,
) -> list[Path]:
    apply_paper_style(10)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    if n_envs is not None:
        n_deploy = int(n_envs)
        summary = summary.loc[summary["generation"] < n_deploy * int(tau)].copy()
    g = summary["generation"].to_numpy()
    mean = summary["mean_offline_error"].to_numpy(dtype=float)
    se = summary["se_offline_error"].to_numpy(dtype=float)
    lo = mean - se
    hi = mean + se
    if yscale == "log":
        mean = np.maximum(mean, LOG_Y_FLOOR)
        lo = np.maximum(lo, LOG_Y_FLOOR)
        hi = np.maximum(hi, LOG_Y_FLOOR)
    color = OKABE_ITO[4]
    ax.fill_between(g, lo, hi, color=color, alpha=0.25, linewidth=0)
    ax.plot(g, mean, color=color, lw=1.4, label=rf"mean $\pm$ SE ($n={n_runs}$)")
    for k in range(1, int(n_deploy)):
        ax.axvline(k * int(tau), color="#888888", lw=0.6, alpha=0.45, zorder=0)
    ax.set_xlabel("generation")
    ax.set_ylabel("offline error")
    ax.set_xlim(0, int(g[-1]) if g.size else 0)
    if yscale == "log":
        ax.set_yscale("log")
        ax.set_ylim(bottom=LOG_Y_FLOOR)
    else:
        ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper right")
    style_square_box(ax, square=False)
    fig.tight_layout()
    return save_figure(fig, Path(out_stem))


TAU_COLORS = {
    10: OKABE_ITO[5],
    20: OKABE_ITO[0],
    30: OKABE_ITO[4],
    50: OKABE_ITO[2],
    100: OKABE_ITO[1],
}


def plot_offline_error_overlay(
    summary: pd.DataFrame,
    *,
    out_stem: Path,
    n_runs: int,
    n_envs: int | None = None,
    yscale: str = "linear",
) -> list[Path]:
    """One mean ± SE curve per tau, linear (default) or log y-axis."""
    apply_paper_style(10)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    data = summary.copy()
    if n_envs is not None:
        tau_ref = int(data["tau"].min())
        data = data.loc[data["generation"] < int(n_envs) * tau_ref].copy()
    taus = [int(t) for t in sorted(data["tau"].unique())]
    xmax = 0
    for tau in taus:
        sub = data.loc[data["tau"] == tau]
        g = sub["generation"].to_numpy()
        mean = sub["mean_offline_error"].to_numpy(dtype=float)
        se = sub["se_offline_error"].to_numpy(dtype=float)
        lo = mean - se
        hi = mean + se
        if yscale == "log":
            mean = np.maximum(mean, LOG_Y_FLOOR)
            lo = np.maximum(lo, LOG_Y_FLOOR)
            hi = np.maximum(hi, LOG_Y_FLOOR)
        color = TAU_COLORS.get(tau, OKABE_ITO[tau % len(OKABE_ITO)])
        ax.fill_between(g, lo, hi, color=color, alpha=0.22, linewidth=0)
        ax.plot(g, mean, color=color, lw=1.4, label=rf"$\tau={tau}$")
        if g.size:
            xmax = max(xmax, int(g[-1]))
    ax.set_xlabel("generation")
    ax.set_ylabel("offline error")
    ax.set_xlim(0, xmax)
    if yscale == "log":
        ax.set_yscale("log")
        ax.set_ylim(bottom=LOG_Y_FLOOR)
    else:
        ax.set_ylim(bottom=0)
    ax.legend(
        frameon=False,
        loc="upper right",
        title=rf"mean $\pm$ SE ($n={n_runs}$)",
    )
    style_square_box(ax, square=False)
    fig.tight_layout()
    return save_figure(fig, Path(out_stem))


def plot_opt_hamming(
    summary: pd.DataFrame,
    *,
    out_stem: Path,
    n_runs: int,
) -> list[Path]:
    """Mean Hamming(OPT_t, OPT_{t-1}) vs environment, 95% percentile band."""
    apply_paper_style(10)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = summary["env"].to_numpy()
    mean = summary["mean_hamming"].to_numpy(dtype=float)
    lo = summary["p025_hamming"].to_numpy(dtype=float)
    hi = summary["p975_hamming"].to_numpy(dtype=float)
    color = OKABE_ITO[4]
    ax.fill_between(
        x, lo, hi, color=color, alpha=0.25, linewidth=0, label="95% percentile"
    )
    ax.plot(x, mean, color=color, lw=1.4, marker="o", ms=3.5, label="mean")
    ax.set_xlabel("environment")
    ax.set_ylabel(r"Hamming($x^\star_t, x^\star_{t-1}$)")
    ax.set_xlim(int(x[0]), int(x[-1]))
    ax.set_ylim(bottom=0)
    ax.legend(
        frameon=False,
        loc="upper right",
        title=rf"$n={n_runs}$ runs",
    )
    style_square_box(ax, square=False)
    fig.tight_layout()
    return save_figure(fig, Path(out_stem))
