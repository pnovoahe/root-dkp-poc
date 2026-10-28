#!/usr/bin/env python3
"""Empirical false-feasible rate vs Prop. 2 benchmark 1-2^{-(W-1)}.

Slice: Φ_comb, n=100, Δe=50, ρ=0.5. Deployable methods only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.viz.style import (  # noqa: E402
    METHOD_COLORS,
    METHOD_LABELS,
    apply_paper_style,
    helvetica,
    save_figure,
)

METHODS = ("myopic", "sma", "seasonal", "holt")
W_LEVELS = (2, 4, 6, 8, 10)
RHO = 0.5
N = 100
TAU = 50
TARGET = "comb"
SEEDS = tuple(range(42, 62))

HELV_TICK = helvetica(8)
HELV_LABEL = helvetica(9)
HELV_LEG = helvetica(8)

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"


def _false_feasible(path: Path) -> float:
    data = json.loads(path.read_text())
    if float(data.get("config", {}).get("margin", 0.0) or 0.0) != 0.0:
        return float("nan")
    extras = data["extras"]
    pred = np.asarray(
        extras["pred_window_feasible_per_deployment"], dtype=float
    )
    real = np.asarray(
        extras["window_feasible_per_deployment"], dtype=float
    )
    if len(pred) != len(real):
        raise ValueError(f"Mismatched deployment series in {path}")
    return float(np.mean((pred > 0.5) & (real < 0.5)))


def _mean_ci(vals: np.ndarray) -> tuple[float, float]:
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan"), 0.0
    mean = float(np.mean(vals))
    if len(vals) < 2:
        return mean, 0.0
    se = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
    half = float(stats.t.ppf(0.975, len(vals) - 1) * se)
    return mean, half


def collect(results_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """method -> (means over W, CI half-widths)."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    xs = np.asarray(W_LEVELS, dtype=float)
    for method in METHODS:
        means, halfs = [], []
        for w in W_LEVELS:
            cell = (
                results_dir
                / f"n{N}_H{w}_tau{TAU}_{TARGET}_sig{RHO:g}_P4"
                / "fragments"
            )
            if not cell.is_dir():
                raise FileNotFoundError(cell)
            vals = []
            for seed in SEEDS:
                path = cell / f"seed{seed}_{method}.json"
                if path.is_file():
                    vals.append(_false_feasible(path))
            mu, half = _mean_ci(np.asarray(vals, dtype=float))
            means.append(mu)
            halfs.append(half)
        out[method] = (np.asarray(means), np.asarray(halfs))
        print(
            f"{METHOD_LABELS[method]}: "
            + ", ".join(
                f"W={w}→{m:.3f}" for w, m in zip(W_LEVELS, means)
            ),
            flush=True,
        )
    return out


def plot_theory_vs_emp(results_dir: Path, out_stem: Path) -> list[Path]:
    series = collect(results_dir)
    apply_paper_style(9)
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.96, bottom=0.14)

    xs = np.asarray(W_LEVELS, dtype=float)
    for method in METHODS:
        means, halfs = series[method]
        col = METHOD_COLORS[method]
        ax.errorbar(
            xs,
            means,
            yerr=halfs,
            fmt="-o",
            color=col,
            ecolor=col,
            lw=1.4,
            elinewidth=0.9,
            capsize=2.5,
            capthick=0.9,
            ms=5.0,
            markerfacecolor=col,
            markeredgecolor="black",
            markeredgewidth=0.4,
            label=METHOD_LABELS[method],
            zorder=3,
        )

    # Theoretical Prop. 2 benchmark / upper bound under symmetry
    theory = 1.0 - 2.0 ** (-(xs - 1.0))
    ax.plot(
        xs,
        theory,
        linestyle="--",
        color="black",
        lw=2.2,
        marker="None",
        label="Límite Teórico (Prop 2)",
        zorder=4,
    )

    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_edgecolor("black")
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(direction="out", length=3, width=0.8, colors="black")

    ax.set_xlim(min(W_LEVELS) - 0.5, max(W_LEVELS) + 0.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(int(w)) for w in W_LEVELS])
    ax.set_xlabel(r"Deployment horizon $W$", fontproperties=HELV_LABEL)
    ax.set_ylabel("False-feasible rate", fontproperties=HELV_LABEL)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontproperties(HELV_TICK)

    ax.legend(
        loc="lower right",
        frameon=False,
        prop=HELV_LEG,
        handlelength=1.8,
        borderaxespad=0.2,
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
        default=FIGURE_DIR / "forecast_cliff_theory_vs_emp_n100_comb_sig05",
    )
    args = ap.parse_args()
    for path in plot_theory_vs_emp(args.results_dir, args.out):
        print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
