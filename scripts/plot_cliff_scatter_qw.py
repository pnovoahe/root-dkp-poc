#!/usr/bin/env python3
"""2×2 cliff diagnosis: optimistic rate q vs false-feasible rate.

One subplot per deployable method (TMO, SMA, SEASONAL, HW).
Each point is one independent run (seed × available (W, ρ) cell) under
Φ_comb, Δe=50, n=100. Colour encodes R_strict / R_strict^EXACT.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.dynamics import realized_amplitudes  # noqa: E402
from root_dkp_poc.forecasting.registry import create_predictor  # noqa: E402
from root_dkp_poc.problem.environment import DynamicKnapsackEnvironment  # noqa: E402
from root_dkp_poc.viz.style import (  # noqa: E402
    METHOD_LABELS,
    apply_paper_style,
    helvetica,
    save_figure,
)

METHODS = ("myopic", "sma", "seasonal", "holt")
W_LEVELS = (2, 4, 6, 8, 10)
RHO_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0)
N = 100
TAU = 50
N_DEPLOY = 50
TARGET = "comb"
PERIOD = 4.0
SEEDS = tuple(range(42, 62))
TOL = 1e-12
CELL_RE = re.compile(
    rf"n{N}_H(\d+)_tau{TAU}_{TARGET}_sig([0-9.]+)_P4"
)

HELV_TICK = helvetica(8)
HELV_LABEL = helvetica(9)
HELV_TITLE = helvetica(10, weight="bold")
HELV_CBAR = helvetica(8)

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"
CMAP = "RdYlBu"  # low≈0 warm/red → high≈1 cool/blue


def discover_cells(results_dir: Path) -> list[tuple[int, float, Path]]:
    """Available (W, ρ) cells intersecting the dynamics experiment levels."""
    out: list[tuple[int, float, Path]] = []
    for path in sorted(results_dir.iterdir()):
        m = CELL_RE.fullmatch(path.name)
        if not m or not (path / "fragments").is_dir():
            continue
        w, rho = int(m.group(1)), float(m.group(2))
        if w in W_LEVELS and rho in RHO_LEVELS:
            out.append((w, rho, path))
    if not out:
        raise RuntimeError(f"No W×ρ cells under {results_dir}")
    return out


def optimistic_rate(method: str, sigma: float, seed: int, *, H: int) -> float:
    """Replay one campaign trajectory; return equal-weight constraint q."""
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

    opt_w: list[float] = []
    opt_c: list[float] = []
    for t in range(N_DEPLOY):
        forecasts = predictor.predict(env.history, H, env.changing_components)
        truth = env.future_environments(H)
        for h in range(1, min(H, len(forecasts), len(truth))):
            f, real = forecasts[h], truth[h]
            dw = np.asarray(f.weights, dtype=float) - np.asarray(
                real.weights, dtype=float
            )
            dc = float(f.capacity) - float(real.capacity)
            opt_w.append(float(np.mean(dw < -TOL)))
            opt_c.append(float(dc > TOL))
        if t < N_DEPLOY - 1:
            env.advance()
    return 0.5 * (float(np.mean(opt_w)) + float(np.mean(opt_c)))


def _load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    if float(data.get("config", {}).get("margin", 0.0) or 0.0) != 0.0:
        return None
    return data


def false_feasible_and_ratio(
    cell_dir: Path, method: str, seed: int
) -> tuple[float, float] | None:
    """Return (false-feasible rate, R_strict / R_strict^EXACT) or None."""
    frag = cell_dir / "fragments"
    meth = _load_json(frag / f"seed{seed}_{method}.json")
    exact = _load_json(frag / f"seed{seed}_exact.json")
    if meth is None or exact is None:
        return None
    extras = meth["extras"]
    pred = np.asarray(
        extras["pred_window_feasible_per_deployment"], dtype=float
    )
    real = np.asarray(
        extras["window_feasible_per_deployment"], dtype=float
    )
    if len(pred) != len(real):
        raise ValueError(f"Mismatched deployment series in {meth}")
    ff = float(np.mean((pred > 0.5) & (real < 0.5)))
    r_ex = float(exact["mean_fa"])
    if r_ex <= 0:
        return None
    ratio = float(meth["mean_fa"]) / r_ex
    return ff, ratio


def collect(
    results_dir: Path,
) -> dict[str, dict[str, np.ndarray]]:
    """Per method: arrays q, false_feasible, ratio (one entry per run)."""
    cells = discover_cells(results_dir)
    print(f"Using {len(cells)} cells:", flush=True)
    for w, rho, p in cells:
        print(f"  W={w}  rho={rho:g}  {p.name}", flush=True)

    out = {
        m: {"q": [], "ff": [], "ratio": []} for m in METHODS
    }
    for w, rho, cell_dir in cells:
        for method in METHODS:
            for seed in SEEDS:
                pair = false_feasible_and_ratio(cell_dir, method, seed)
                if pair is None:
                    continue
                ff, ratio = pair
                q = optimistic_rate(method, rho, seed, H=w)
                out[method]["q"].append(q)
                out[method]["ff"].append(ff)
                out[method]["ratio"].append(ratio)
            print(
                f"  done {METHOD_LABELS[method]}  W={w} rho={rho:g} "
                f"(n={len(out[method]['q'])})",
                flush=True,
            )
    for method in METHODS:
        for key in ("q", "ff", "ratio"):
            out[method][key] = np.asarray(out[method][key], dtype=float)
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


def plot_scatter(results_dir: Path, out_stem: Path) -> list[Path]:
    data = collect(results_dir)
    apply_paper_style(9)
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 6.0), squeeze=False)
    fig.subplots_adjust(
        wspace=0.28, hspace=0.32, left=0.10, right=0.86, top=0.93, bottom=0.08
    )
    norm = Normalize(vmin=0.0, vmax=1.0)
    letters = ("a", "b", "c", "d")
    sc = None

    for ax, method, letter in zip(axes.ravel(), METHODS, letters):
        q = data[method]["q"]
        ff = data[method]["ff"]
        ratio = data[method]["ratio"]
        sc = ax.scatter(
            q,
            ff,
            c=ratio,
            cmap=CMAP,
            norm=norm,
            s=22,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.25,
            zorder=3,
        )
        _open_axes(ax)
        ax.set_xlim(0.0, 1.05)
        ax.set_ylim(0.0, 1.05)
        ax.set_box_aspect(1)
        ax.set_title(
            f"({letter}) {METHOD_LABELS[method]}",
            fontproperties=HELV_TITLE,
            pad=6,
        )
        ax.set_xlabel(r"Optimistic rate $q$", fontproperties=HELV_LABEL)
        ax.set_ylabel("False-feasible rate", fontproperties=HELV_LABEL)
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_fontproperties(HELV_TICK)

    # Global colorbar to the right of the 2×2 grid
    cax = fig.add_axes([0.88, 0.18, 0.025, 0.62])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label(
        r"$R_{\mathrm{strict}}/R_{\mathrm{strict}}^{\mathrm{EXACT}}$",
        fontproperties=HELV_CBAR,
    )
    cb.ax.tick_params(labelsize=8)
    for lab in cb.ax.get_yticklabels():
        lab.set_fontproperties(HELV_TICK)

    return save_figure(fig, out_stem)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--results-dir", type=Path, default=ROOT / "results" / "main_n100"
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=FIGURE_DIR / "forecast_cliff_scatter_n100_comb",
    )
    args = ap.parse_args()
    for path in plot_scatter(args.results_dir, args.out):
        print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
