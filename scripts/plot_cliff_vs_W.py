#!/usr/bin/env python3
"""1×3 cliff diagnostics vs W at ρ=0.5 (one series per deployable method).

Panels: constraint nMAE, optimistic rate q, false-feasible rate.
False-feasible panel adds Theoretical bound (Prop. 2): 1-2^{-(W-1)}.

nMAE and q are derived from extras.forecasts already stored in main_n100
fragments (no experiment replay). Amplitudes for nMAE come from a cheap
per-seed base-instance lookup.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.dynamics import realized_amplitudes  # noqa: E402
from root_dkp_poc.problem.environment import DynamicKnapsackEnvironment  # noqa: E402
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
N_DEPLOY = 50
TARGET = "comb"
PERIOD = 4.0
SEEDS = tuple(range(42, 62))

HELV_TICK = helvetica(8)
HELV_LABEL = helvetica(9)
HELV_TITLE = helvetica(10, weight="bold")
HELV_LEG = helvetica(7.5)

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"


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


@lru_cache(maxsize=None)
def _amplitudes(seed: int) -> tuple[float, float]:
    """Mean weight amplitude and capacity amplitude for one seed's base."""
    env = DynamicKnapsackEnvironment(
        n=N,
        n_deploy=N_DEPLOY,
        n_envs=N_DEPLOY,
        target=TARGET,
        period=PERIOD,
        sigma_ratio=RHO,
        instance_class="bou-s-c",
        seed=seed,
        H_pad=2,
    )
    env.reset(seed)
    assert env.base is not None
    amps = realized_amplitudes(TARGET, env.base)
    amp_w = float(np.mean(np.maximum(np.asarray(amps["w"], dtype=float), 1e-9)))
    amp_c = max(float(amps["C"]), 1e-9)
    return amp_w, amp_c


def _frag_path(results_dir: Path, method: str, seed: int, *, H: int) -> Path:
    return (
        results_dir
        / f"n{N}_H{H}_tau{TAU}_{TARGET}_sig{RHO:g}_P4"
        / "fragments"
        / f"seed{seed}_{method}.json"
    )


def forecast_metrics(results_dir: Path, method: str, seed: int, *, H: int) -> dict[str, float]:
    """nMAE and q from stored extras.forecasts (+ cheap amplitude lookup)."""
    path = _frag_path(results_dir, method, seed, H=H)
    if not path.is_file():
        return {"nmae": float("nan"), "optimistic": float("nan")}
    data = json.loads(path.read_text())
    if float(data.get("config", {}).get("margin", 0.0) or 0.0) != 0.0:
        return {"nmae": float("nan"), "optimistic": float("nan")}
    rows = data.get("extras", {}).get("forecasts")
    if not rows:
        return {"nmae": float("nan"), "optimistic": float("nan")}

    amp_w, amp_c = _amplitudes(seed)
    nmae_w: list[float] = []
    nmae_c: list[float] = []
    opt_w: list[float] = []
    opt_c: list[float] = []
    for row in rows:
        comp = row.get("component")
        if comp == "C":
            nmae_c.append(float(row["abs_err"]) / amp_c)
            opt_c.append(float(row["unsafe"]))
        elif comp == "w":
            # Stored mae is mean_i |Δw_i|; divide by mean amplitude (same scale).
            nmae_w.append(float(row["mae"]) / amp_w)
            opt_w.append(float(row["unsafe_frac"]))

    if not nmae_w or not nmae_c:
        return {"nmae": float("nan"), "optimistic": float("nan")}
    return {
        "nmae": 0.5 * (float(np.mean(nmae_w)) + float(np.mean(nmae_c))),
        "optimistic": 0.5 * (float(np.mean(opt_w)) + float(np.mean(opt_c))),
    }


def false_feasible(results_dir: Path, method: str, seed: int, *, H: int) -> float:
    path = _frag_path(results_dir, method, seed, H=H)
    if not path.is_file():
        return float("nan")
    data = json.loads(path.read_text())
    if float(data.get("config", {}).get("margin", 0.0) or 0.0) != 0.0:
        return float("nan")
    extras = data["extras"]
    pred = np.asarray(extras["pred_window_feasible_per_deployment"], dtype=float)
    real = np.asarray(extras["window_feasible_per_deployment"], dtype=float)
    return float(np.mean((pred > 0.5) & (real < 0.5)))


def collect(
    results_dir: Path,
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """metric -> method -> (means over W, CI half-widths)."""
    metrics = ("nmae", "optimistic", "false_feasible")
    out: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {
        m: {} for m in metrics
    }
    for method in METHODS:
        for metric in metrics:
            means, halfs = [], []
            for w in W_LEVELS:
                seed_vals = []
                for seed in SEEDS:
                    if metric == "false_feasible":
                        v = false_feasible(results_dir, method, seed, H=w)
                    else:
                        v = forecast_metrics(results_dir, method, seed, H=w)[metric]
                    if np.isfinite(v):
                        seed_vals.append(v)
                mu, half = _mean_ci(np.asarray(seed_vals, dtype=float))
                means.append(mu)
                halfs.append(half)
            out[metric][method] = (np.asarray(means), np.asarray(halfs))
            print(
                f"  {METHOD_LABELS[method]} {metric}: "
                + " ".join(f"W={w}:{mu:.3f}" for w, mu in zip(W_LEVELS, means)),
                flush=True,
            )
    return out


def _open_axes(ax) -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_edgecolor("black")
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(direction="out", length=3, width=0.8, colors="black")


def plot_cliff_vs_w(results_dir: Path, out_stem: Path) -> list[Path]:
    print("Collecting per-method deployable metrics from stored fragments…", flush=True)
    data = collect(results_dir)
    apply_paper_style(9)
    # Square panel boxes: size figure so each axes is square (only x/y spines).
    n_cols = 3
    fig_w = 8.6
    spacing = 0.28
    left, right, bottom, top = 0.10, 0.98, 0.14, 0.82
    denom_c = n_cols + (n_cols - 1) * spacing
    fig_h = fig_w * (right - left) / ((top - bottom) * denom_c)
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        1,
        n_cols,
        left=left,
        right=right,
        top=top,
        bottom=bottom,
        wspace=spacing,
        width_ratios=[1.0] * n_cols,
    )
    axes = [fig.add_subplot(gs[0, i]) for i in range(n_cols)]

    xs = np.asarray(W_LEVELS, dtype=float)
    # Zoom panel (b) around observed q so series separate visually
    q_lo, q_hi = float("inf"), float("-inf")
    for method in METHODS:
        means, halfs = data["optimistic"][method]
        q_lo = min(q_lo, float(np.nanmin(means - halfs)))
        q_hi = max(q_hi, float(np.nanmax(means + halfs)))
    q_pad = max(0.004, 0.35 * (q_hi - q_lo))
    q_ylim = (q_lo - q_pad, q_hi + q_pad)

    panels = (
        ("nmae", "(a)", "Constraint nMAE", None),
        ("optimistic", "(b)", r"Optimistic rate $q$", q_ylim),
        ("false_feasible", "(c)", "False-feasible rate", (0.2, 1.18)),
    )

    for ax, (metric, letter, title, ylim) in zip(axes, panels):
        for method in METHODS:
            means, halfs = data[metric][method]
            color = METHOD_COLORS[method]
            ax.errorbar(
                xs,
                means,
                yerr=halfs,
                fmt="-o",
                color=color,
                ecolor=color,
                lw=1.3,
                elinewidth=0.85,
                capsize=2.0,
                capthick=0.85,
                ms=4.5,
                markerfacecolor=color,
                markeredgecolor="black",
                markeredgewidth=0.35,
                label=METHOD_LABELS[method],
                zorder=3,
            )
        if metric == "optimistic":
            ax.axhline(
                0.5,
                color="black",
                linestyle=":",
                linewidth=1.0,
                zorder=2,
            )
        if metric == "false_feasible":
            theory = 1.0 - 2.0 ** (-(xs - 1.0))
            ax.plot(
                xs,
                theory,
                linestyle="--",
                color="black",
                lw=1.0,
                zorder=4,
            )
            x_ptr, y_ptr = 4.0, float(1.0 - 2.0 ** (-(4.0 - 1.0)))
            ax.annotate(
                "Theoretical bound\n(Proposition 2)",
                xy=(x_ptr, y_ptr),
                xytext=(4.15, 1.02),
                textcoords="data",
                ha="center",
                va="bottom",
                fontproperties=HELV_LEG,
                color="black",
                linespacing=1.15,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": "black",
                    "lw": 0.7,
                    "mutation_scale": 8,
                    "shrinkA": 1,
                    "shrinkB": 2,
                },
                annotation_clip=False,
                zorder=5,
            )
        _open_axes(ax)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(int(w)) for w in W_LEVELS])
        ax.set_xlabel(r"Deployment horizon $W$", fontproperties=HELV_LABEL)
        ax.set_ylabel(title, fontproperties=HELV_LABEL)
        ax.set_title(letter, fontproperties=HELV_TITLE, loc="left", pad=4)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if metric == "optimistic":
            # Keep 0.5 among ticks; fill with a few neighbours in the zoomed range
            y0, y1 = ax.get_ylim()
            ticks = np.unique(
                np.round(
                    np.concatenate(
                        [
                            np.linspace(y0, y1, 5),
                            [0.5],
                        ]
                    ),
                    3,
                )
            )
            ticks = ticks[(ticks >= y0 - 1e-9) & (ticks <= y1 + 1e-9)]
            ax.set_yticks(ticks)
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_fontproperties(HELV_TICK)
        ax.set_box_aspect(1)  # square data box; spines remain bottom+left only

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        prop=HELV_LEG,
        bbox_to_anchor=(0.5, 0.99),
        columnspacing=1.2,
        handlelength=2.0,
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
        default=FIGURE_DIR / "forecast_cliff_vs_W_n100_comb_sig05",
    )
    args = ap.parse_args()
    for path in plot_cliff_vs_w(args.results_dir, args.out):
        print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
