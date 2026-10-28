#!/usr/bin/env python3
"""Forecast-side diagnosis of the feasibility cliff.

Representative slice: n=100, Phi_comb, W=2 (default), Delta e=50.
Panels report constraint nMAE, optimistic and conservative directional error
rates, and the false-feasible deployment rate for the four deployable point
forecast schemes. All summaries are computed per seed before mean and 95%
Student-t confidence intervals are formed.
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

from root_dkp_poc.dynamics import realized_amplitudes  # noqa: E402
from root_dkp_poc.forecasting.registry import create_predictor  # noqa: E402
from root_dkp_poc.problem.environment import DynamicKnapsackEnvironment  # noqa: E402
from root_dkp_poc.viz.style import (  # noqa: E402
    METHOD_COLORS,
    METHOD_LABELS,
    apply_paper_style,
    helvetica,
    save_figure,
    style_square_box,
)

METHODS = ("myopic", "sma", "seasonal", "holt")
# Same ρ ladder as the change-dynamics noise slice.
SIGMAS = (0.0, 0.5, 1.0, 1.5, 2.0)
N = 100
H = 2
N_DEPLOY = 50
TARGET = "comb"
PERIOD = 4.0
SEEDS = tuple(range(42, 62))
TOL = 1e-12

PANELS = (
    ("nmae", "(a)", "Constraint nMAE"),
    ("optimistic", "(b)", r"Optimistic rate $q$"),
    ("conservative", "(c)", "Conservative rate"),
    ("false_feasible", "(d)", "False-feasible rate"),
)

HELV_TICK = helvetica(8)
HELV_LABEL = helvetica(9)
HELV_TITLE = helvetica(10, weight="bold")
HELV_LEG = helvetica(8)

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"


def _mean_ci(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column-wise mean and 95% Student-t half-width."""
    mean = np.nanmean(values, axis=0)
    n = np.sum(np.isfinite(values), axis=0)
    sd = np.nanstd(values, axis=0, ddof=1)
    se = sd / np.sqrt(n)
    crit = stats.t.ppf(0.975, np.maximum(n - 1, 1))
    half = np.where(n > 1, crit * se, 0.0)
    return mean, half


def _style_axes(ax) -> None:
    style_square_box(ax, square=True)
    ax.tick_params(direction="out", length=3, width=0.8, colors="black")


def _forecast_metrics(method: str, sigma: float, seed: int) -> dict[str, float]:
    """Replay one campaign trajectory without running the optimizer."""
    env = DynamicKnapsackEnvironment(
        n=N,
        n_deploy=N_DEPLOY,
        n_envs=N_DEPLOY + H - 1,
        target=TARGET,
        period=PERIOD,
        sigma_ratio=sigma,
        instance_class="bou-s-c",
        seed=seed,
        H_pad=H,
    )
    env.reset(seed)
    predictor = create_predictor(method, period=PERIOD)
    assert env.base is not None
    amps = realized_amplitudes(TARGET, env.base)
    amp_w = np.maximum(np.asarray(amps["w"], dtype=float), 1e-9)
    amp_c = max(float(amps["C"]), 1e-9)

    nmae_w: list[float] = []
    nmae_c: list[float] = []
    opt_w: list[float] = []
    opt_c: list[float] = []
    cons_w: list[float] = []
    cons_c: list[float] = []

    for t in range(N_DEPLOY):
        forecasts = predictor.predict(env.history, H, env.changing_components)
        truth = env.future_environments(H)
        for h in range(1, min(H, len(forecasts), len(truth))):
            f, real = forecasts[h], truth[h]
            dw = np.asarray(f.weights, dtype=float) - np.asarray(
                real.weights, dtype=float
            )
            dc = float(f.capacity) - float(real.capacity)
            nmae_w.append(float(np.mean(np.abs(dw) / amp_w)))
            nmae_c.append(abs(dc) / amp_c)
            opt_w.append(float(np.mean(dw < -TOL)))
            opt_c.append(float(dc > TOL))
            cons_w.append(float(np.mean(dw > TOL)))
            cons_c.append(float(dc < -TOL))
        if t < N_DEPLOY - 1:
            env.advance()

    # Equal component weighting prevents 100 item weights from swamping C.
    return {
        "nmae": 0.5 * (float(np.mean(nmae_w)) + float(np.mean(nmae_c))),
        "optimistic": 0.5 * (float(np.mean(opt_w)) + float(np.mean(opt_c))),
        "conservative": 0.5 * (float(np.mean(cons_w)) + float(np.mean(cons_c))),
    }


def _false_feasible(
    results_dir: Path, method: str, sigma: float, seed: int
) -> float:
    label = f"n{N}_H{H}_tau50_{TARGET}_sig{sigma:g}_P4"
    path = results_dir / label / "fragments" / f"seed{seed}_{method}.json"
    if not path.is_file():
        return float("nan")
    data = json.loads(path.read_text())
    extras = data["extras"]
    pred = np.asarray(
        extras["pred_window_feasible_per_deployment"], dtype=float
    )
    real = np.asarray(extras["window_feasible_per_deployment"], dtype=float)
    if len(pred) != len(real):
        raise ValueError(f"Mismatched deployment series in {path}")
    return float(np.mean((pred > 0.5) & (real < 0.5)))


def collect(results_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    """Return metric -> method -> matrix [seed, sigma]."""
    out = {
        metric: {
            method: np.full((len(SEEDS), len(SIGMAS)), np.nan)
            for method in METHODS
        }
        for metric, _, _ in PANELS
    }
    for mi, method in enumerate(METHODS):
        for si, sigma in enumerate(SIGMAS):
            for ri, seed in enumerate(SEEDS):
                vals = _forecast_metrics(method, sigma, seed)
                for metric, value in vals.items():
                    out[metric][method][ri, si] = value
                out["false_feasible"][method][ri, si] = _false_feasible(
                    results_dir, method, sigma, seed
                )
            print(
                f"Loaded {METHOD_LABELS[method]} at rho={sigma:g}",
                flush=True,
            )
    return out


def plot_diagnostic(
    results_dir: Path, out_stem: Path
) -> tuple[list[Path], dict[str, dict[str, np.ndarray]]]:
    values = collect(results_dir)
    apply_paper_style(9)
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 6.2), squeeze=False)
    fig.subplots_adjust(
        wspace=0.30, hspace=0.34, left=0.11, right=0.96, top=0.92, bottom=0.16
    )
    xs = np.asarray(SIGMAS, dtype=float)

    for ax, (metric, letter, title) in zip(axes.ravel(), PANELS):
        for method in METHODS:
            mean, half = _mean_ci(values[metric][method])
            color = METHOD_COLORS[method]
            ax.errorbar(
                xs,
                mean,
                yerr=half,
                fmt="-o",
                color=color,
                ecolor=color,
                lw=1.4,
                elinewidth=0.9,
                capsize=2.5,
                capthick=0.9,
                ms=4.5,
                markeredgecolor="black",
                markeredgewidth=0.4,
                label=METHOD_LABELS[method],
                zorder=3,
            )
        _style_axes(ax)
        ax.set_title(
            f"{letter} {title}", loc="left", fontproperties=HELV_TITLE, pad=5
        )
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{x:g}" for x in xs])
        ax.set_xlabel(r"Noise ratio $\rho$", fontproperties=HELV_LABEL)
        if metric != "nmae":
            ax.set_ylim(-0.02, 1.02)
        if metric == "optimistic":
            ax.axhline(0.5, color="black", ls=":", lw=0.8, zorder=1)
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_fontproperties(HELV_TICK)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.02),
        ncol=len(METHODS),
        frameon=False,
        prop=HELV_LEG,
        columnspacing=1.3,
        handlelength=1.7,
    )
    return save_figure(fig, out_stem), values


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--results-dir", type=Path, default=ROOT / "results" / "main_n100"
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=FIGURE_DIR / "forecast_cliff_diagnostic_n100_comb_H2_tau50",
    )
    args = ap.parse_args()
    paths, _ = plot_diagnostic(args.results_dir, args.out)
    for path in paths:
        print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
