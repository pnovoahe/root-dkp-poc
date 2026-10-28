#!/usr/bin/env python3
"""2×2 factor-response curves at the default Φ_comb slice.

Factors
-------
noise      : vs ρ   (hold W=2, Δe=50)
frequency  : vs Δe  (hold W=2, ρ=0)
horizon    : vs W   (hold Δe=50, ρ=0)

Panels
------
(a) R̄_strict / R_strict^EXACT
(b) R̄_soft   / R_soft^EXACT
(c) π̄_win
(d) π̄_step

Means ± 95% Student-t CI; methods ORACLE/TMO/SMA/SEASONAL/HW
(EXACT only as reward normalizer).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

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
    style_square_box,
)

METHODS = ("oracle", "myopic", "sma", "seasonal", "holt")
SEED_RE = re.compile(r"seed(\d+)_")
CI_LEVEL = 0.95

PANELS = (
    ("a", "ratio", "mean_fa", r"mean $r=\overline{R}_{\mathrm{strict}}"
     r"/\overline{R}_{\mathrm{strict}}^{\mathrm{EXACT}}$"),
    ("b", "ratio", "mean_fa_soft", r"mean $\overline{R}_{\mathrm{soft}}"
     r"/\overline{R}_{\mathrm{soft}}^{\mathrm{EXACT}}$"),
    ("c", "rate", "window_feasible_rate", r"$\overline{\pi}_{\mathrm{win}}$"),
    ("d", "rate", "feasibility_rate", r"$\overline{\pi}_{\mathrm{step}}$"),
)

HELV_TICK = helvetica(8)
HELV_LABEL = helvetica(9)
HELV_LEG = helvetica(8)
HELV_PANEL = helvetica(10, weight="bold")

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"


@dataclass(frozen=True)
class FactorSpec:
    name: str
    levels: Sequence[float | int]
    xlabel: str
    out_stem: str
    tick_fmt: str = "g"

    def cell_label(self, n: int, level: float | int) -> str:
        raise NotImplementedError


class NoiseFactor(FactorSpec):
    def cell_label(self, n: int, level: float | int) -> str:
        return f"n{n}_H2_tau50_comb_sig{float(level):g}_P4"


class FrequencyFactor(FactorSpec):
    def cell_label(self, n: int, level: float | int) -> str:
        return f"n{n}_H2_tau{int(level)}_comb_sig0_P4"


class HorizonFactor(FactorSpec):
    def cell_label(self, n: int, level: float | int) -> str:
        return f"n{n}_H{int(level)}_tau50_comb_sig0_P4"


FACTORS: dict[str, FactorSpec] = {
    "noise": NoiseFactor(
        name="noise",
        levels=(0.0, 0.5, 1.0, 1.5, 2.0),
        xlabel=r"Noise ratio $\rho$",
        out_stem="noise_response_n{n}_comb_H2_tau50",
        tick_fmt="g",
    ),
    "frequency": FrequencyFactor(
        name="frequency",
        levels=(10, 30, 50, 70, 90),
        xlabel=r"Change interval $\Delta e$",
        out_stem="frequency_response_n{n}_comb_H2_sig0",
        tick_fmt="d",
    ),
    "horizon": HorizonFactor(
        name="horizon",
        levels=(2, 4, 6, 8, 10),
        xlabel=r"Deployment horizon $W$",
        out_stem="horizon_response_n{n}_comb_tau50_sig0",
        tick_fmt="d",
    ),
}


def _style_axes(ax) -> None:
    style_square_box(ax, square=True)
    ax.tick_params(direction="out", length=3, width=0.8, colors="black")


def _mean_ci(vals: np.ndarray, level: float = CI_LEVEL) -> tuple[float, float]:
    if len(vals) == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(vals))
    if len(vals) < 2:
        return mean, 0.0
    se = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
    tcrit = float(stats.t.ppf(0.5 + level / 2.0, df=len(vals) - 1))
    return mean, tcrit * se


def _load_seed_metric(
    frag: Path, method: str, metric: str
) -> dict[int, float]:
    out: dict[int, float] = {}
    for path in frag.glob(f"seed*_{method}.json"):
        data = json.loads(path.read_text())
        if float(data.get("config", {}).get("margin", 0.0) or 0.0) != 0.0:
            continue
        m = SEED_RE.search(path.name)
        seed = int(m.group(1)) if m else int(data["seed"])
        out[seed] = float(data[metric])
    return out


def load_panel_series(
    results_dir: Path,
    factor: FactorSpec,
    kind: str,
    metric: str,
    *,
    n: int = 100,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for method in METHODS:
        means, halfs = [], []
        for level in factor.levels:
            frag = results_dir / factor.cell_label(n, level) / "fragments"
            if kind == "ratio":
                exact = _load_seed_metric(frag, "exact", metric)
                other = _load_seed_metric(frag, method, metric)
                seeds = sorted(set(exact) & set(other))
                vals = np.asarray(
                    [other[s] / exact[s] for s in seeds if exact[s] > 0],
                    dtype=float,
                )
            else:
                vals = np.asarray(
                    list(_load_seed_metric(frag, method, metric).values()),
                    dtype=float,
                )
            mu, half = _mean_ci(vals)
            means.append(mu)
            halfs.append(half)
        out[method] = (np.asarray(means), np.asarray(halfs))
    return out


def _draw_series(ax, series: dict[str, tuple[np.ndarray, np.ndarray]], xs) -> None:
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
            elinewidth=0.9,
            capsize=2.5,
            capthick=0.9,
            lw=1.4,
            ms=4.5,
            markerfacecolor=col,
            markeredgecolor="black",
            markeredgewidth=0.4,
            label=METHOD_LABELS[method],
            zorder=3,
        )


def plot_factor_curves(
    results_dir: Path,
    factor: FactorSpec,
    out_stem: Path,
    *,
    n: int = 100,
) -> list[Path]:
    apply_paper_style(9)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True)
    fig.subplots_adjust(
        wspace=0.30, hspace=0.28, left=0.10, right=0.82, top=0.94, bottom=0.10
    )
    xs = np.asarray(factor.levels, dtype=float)

    for ax, (letter, kind, metric, ylabel) in zip(axes.ravel(), PANELS):
        series = load_panel_series(results_dir, factor, kind, metric, n=n)
        _draw_series(ax, series, xs)
        _style_axes(ax)
        ax.set_title(f"({letter})", fontproperties=HELV_PANEL, loc="left", pad=4)
        ax.set_ylabel(ylabel, fontproperties=HELV_LABEL)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xticks(xs)
        if factor.tick_fmt == "d":
            ax.set_xticklabels([f"{int(v)}" for v in factor.levels])
        else:
            ax.set_xticklabels([f"{v:g}" for v in factor.levels])
        for lab in ax.get_yticklabels():
            lab.set_fontproperties(HELV_TICK)
        for lab in ax.get_xticklabels():
            lab.set_fontproperties(HELV_TICK)
        if ax in axes[1]:
            ax.set_xlabel(factor.xlabel, fontproperties=HELV_LABEL)

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(0.84, 0.52),
        frameon=False,
        prop=HELV_LEG,
        handlelength=1.6,
        borderaxespad=0.0,
    )
    return save_figure(fig, out_stem)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--factor",
        choices=tuple(FACTORS),
        required=True,
        help="Which experimental factor to plot on the x-axis",
    )
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    factor = FACTORS[args.factor]
    results_dir = args.results_dir or (
        ROOT / "results" / ("main_v2" if args.n == 50 else f"main_n{args.n}")
    )
    out = args.out or (FIGURE_DIR / factor.out_stem.format(n=args.n))
    for p in plot_factor_curves(results_dir, factor, out, n=args.n):
        print(f"Wrote {p}", flush=True)


if __name__ == "__main__":
    main()
