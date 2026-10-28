#!/usr/bin/env python3
"""Figure 3 (levels) + separate relative-gap figure.

Figure 3 — faceted metrics × Φ mean bars ± 95% Student-t CI:
  rows R_strict, R_soft, π_win; columns Φ_p, Φ_w, Φ_C, Φ_comb.

Relative-gap figure — 2×3 Δ_rel panels for the pairwise chain
  (a)–(f), R_strict only.

At default holding levels W=2, ρ=0.5, Δe=50.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.viz.style import (  # noqa: E402
    METHOD_COLORS,
    METHOD_LABELS,
    METHOD_ORDER,
    OKABE_ITO,
    apply_paper_style,
    helvetica,
    save_figure,
    style_square_box,
)

TARGETS = ("p", "w", "C", "comb")
TARGET_LABELS = {
    "p": r"$\Phi_p$",
    "w": r"$\Phi_w$",
    "C": r"$\Phi_C$",
    "comb": r"$\Phi_{\mathrm{comb}}$",
}
TARGET_COLORS = {
    "p": OKABE_ITO[4],
    "w": OKABE_ITO[5],
    "C": OKABE_ITO[2],
    "comb": OKABE_ITO[0],
}

# Absolute-level panels for Figure 3
LEVEL_PANELS = (
    ("mean_fa", "a", r"Strict robustness", r"$R_{\mathrm{strict}}$"),
    ("mean_fa_soft", "b", r"Soft robustness", r"$R_{\mathrm{soft}}$"),
    ("window_feasible_rate", "c", r"Window feasibility", r"$\pi_{\mathrm{win}}$"),
)

# Relative-gap panels (independent figure); B is the reference
GAP_PANELS = (
    ("oracle", "exact", "a", "Search loss", "ORACLE vs. EXACT"),
    ("myopic", "oracle", "b", "Myopic loss", "TMO vs. ORACLE"),
    ("sma", "oracle", "c", "Forecasting loss", "SMA vs. ORACLE"),
    ("sma", "myopic", "d", "Temporal-objective gain", "SMA vs. TMO"),
    ("seasonal", "sma", "e", "Dynamics-information gain", "SEASONAL vs. SMA"),
    ("holt", "seasonal", "f", "Dynamics-modeling trade-off", "HW vs. SEASONAL"),
)

NEEDED = METHOD_ORDER
METRIC_KEYS = tuple(k for k, _, _, _ in LEVEL_PANELS)

H_DEFAULT = 2
TAU_DEFAULT = 50
SIGMA_DEFAULT = 0.5
N_GAP_ROWS = 2
N_GAP_COLS = 3
UNDEF_FACE = (0.55, 0.55, 0.55, 0.28)
UNDEF_EDGE = (0.35, 0.35, 0.35, 0.65)

HELV_BOLD = helvetica(10, weight="bold")
HELV_SUB = helvetica(8)
HELV_TICK = helvetica(8)
HELV_YLAB = helvetica(9)
HELV_ANN = helvetica(7)
HELV_LEG = helvetica(7)

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"


def load_metrics(
    out_dir: Path,
    target: str,
    *,
    n: int = 50,
    H: int = H_DEFAULT,
    tau: int = TAU_DEFAULT,
    sigma: float = SIGMA_DEFAULT,
) -> dict[str, dict[str, np.ndarray]]:
    """Return {metric_key: {predictor: paired array}}."""
    sig_tag = f"{sigma:g}"
    label = f"n{n}_H{H}_tau{tau}_{target}_sig{sig_tag}_P4"
    frag = out_dir / label / "fragments"
    if not frag.is_dir():
        raise FileNotFoundError(frag)

    by: dict[str, dict[str, dict[int, float]]] = {
        mk: defaultdict(dict) for mk in METRIC_KEYS
    }
    for path in frag.glob("seed*.json"):
        data = json.loads(path.read_text())
        if float(data.get("config", {}).get("margin", 0.0) or 0.0) != 0.0:
            continue
        pred = data["predictor"]
        if pred not in NEEDED:
            continue
        seed = int(data["seed"])
        for mk in METRIC_KEYS:
            by[mk][pred][seed] = float(data[mk])

    seeds = sorted(
        set.intersection(*(set(by[mk][m]) for mk in METRIC_KEYS for m in NEEDED))
    )
    if not seeds:
        raise RuntimeError(f"No paired seeds in {frag}")
    return {
        mk: {
            m: np.asarray([by[mk][m][s] for s in seeds], dtype=float) for m in NEEDED
        }
        for mk in METRIC_KEYS
    }


def _seed_delta_rel(a: float, b: float) -> float:
    """Piecewise Δ_rel(A,B) in percent."""
    if b > 0.0:
        return 100.0 * (a - b) / b
    if a == 0.0 and b == 0.0:
        return 0.0
    if b == 0.0 and a > 0.0:
        return math.inf
    return float("nan")


def mean_ci(
    values: np.ndarray, *, level: float = 0.95
) -> tuple[float, float]:
    """Mean and half-width of Student-t CI."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return float("nan"), float("nan")
    n = len(finite)
    mean = float(np.mean(finite))
    if n < 2:
        return mean, 0.0
    se = float(np.std(finite, ddof=1) / np.sqrt(n))
    tcrit = float(stats.t.ppf(0.5 + level / 2.0, df=n - 1))
    return mean, tcrit * se


def paired_delta_rel(
    a: np.ndarray, b: np.ndarray, *, level: float = 0.95
) -> tuple[float, float]:
    """Mean and half-width of Student-t CI for Δ_rel(A,B) in percent."""
    d = np.asarray([_seed_delta_rel(float(ai), float(bi)) for ai, bi in zip(a, b)])
    if np.any(np.isposinf(d)):
        return math.inf, float("nan")
    return mean_ci(d, level=level)


def _fmt_pct(pct: float) -> str:
    if np.isposinf(pct):
        return "undefined"
    if not np.isfinite(pct):
        return "—"
    if abs(pct) < 1.0:
        return f"{pct:.2f}%"
    if abs(pct) < 10.0:
        return f"{pct:.1f}%"
    return f"{pct:.0f}%"


def _style_axes(ax, *, square: bool = True) -> None:
    style_square_box(ax, square=square)
    # Keep only the x and y axes (bottom + left)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3, width=0.8, colors="black")


def _method_legend_handles():
    return [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=METHOD_COLORS[m],
            edgecolor="black",
            linewidth=0.6,
            alpha=0.75,
        )
        for m in METHOD_ORDER
    ]


def _draw_facet_bars(
    ax,
    method_data: dict[str, np.ndarray],
    *,
    y_lim: tuple[float, float] | None = None,
    show_xticks: bool = False,
) -> None:
    """Mean bars ± 95% Student-t CI for one Φ facet."""
    positions = np.arange(len(METHOD_ORDER), dtype=float)
    means, halfs = [], []
    for m in METHOD_ORDER:
        mu, hw = mean_ci(method_data[m])
        means.append(mu)
        halfs.append(hw)
    means_a = np.asarray(means, dtype=float)
    halfs_a = np.asarray(halfs, dtype=float)

    ax.bar(
        positions,
        means_a,
        width=0.85,
        color=[METHOD_COLORS[m] for m in METHOD_ORDER],
        edgecolor="none",
        linewidth=0,
        zorder=2,
    )
    ax.errorbar(
        positions,
        means_a,
        yerr=halfs_a,
        fmt="none",
        ecolor="black",
        elinewidth=0.9,
        capsize=2.5,
        capthick=0.9,
        zorder=3,
    )

    # Fill the (square) GridSpec cell; do not use set_box_aspect, which
    # shrinks axes inside the cell and makes row/column gaps unequal.
    _style_axes(ax, square=False)
    ax.set_xticks(positions)
    if show_xticks:
        ax.tick_params(axis="x", length=3, labelbottom=True)
    else:
        ax.set_xticklabels([])
        ax.tick_params(axis="x", length=0, bottom=False, labelbottom=False)
    for lab in ax.get_yticklabels():
        lab.set_fontproperties(HELV_TICK)
    ax.set_xlim(positions[0] - 0.7, positions[-1] + 0.7)
    if y_lim is not None:
        ax.set_ylim(*y_lim)
    # Pin the x-axis (bottom spine) to y=0
    ax.spines["bottom"].set_position(("data", 0.0))
    ax.yaxis.set_tick_params(pad=2)


def _set_method_xticklabels(ax) -> None:
    ax.set_xticks(np.arange(len(METHOD_ORDER)))
    ax.set_xticklabels(
        [METHOD_LABELS[m] for m in METHOD_ORDER],
        rotation=45,
        ha="right",
    )
    for lab in ax.get_xticklabels():
        lab.set_fontproperties(HELV_TICK)


def _draw_gap_panel(ax, means_a: np.ndarray, ses_a: np.ndarray, x: np.ndarray) -> None:
    width = 0.72
    finite_idx = np.isfinite(means_a) & ~np.isposinf(means_a)
    finite = means_a[finite_idx]
    if len(finite) == 0:
        y_lo, y_hi = -1.0, 1.0
    else:
        tops = finite + np.nan_to_num(ses_a[finite_idx], nan=0.0)
        bots = finite - np.nan_to_num(ses_a[finite_idx], nan=0.0)
        y_hi = float(np.max(tops))
        y_lo = float(np.min(bots))
        if y_hi <= 0.0:
            y_hi = max(1.0, abs(y_lo) * 0.1)
        if y_lo >= 0.0:
            y_lo = 0.0
    span = max(y_hi - y_lo, 1.0)
    pad = 0.28 * span
    y_lo_lim = y_lo - (pad if y_lo < 0 else 0.0)
    y_hi_lim = y_hi + pad
    ax.set_ylim(y_lo_lim, y_hi_lim)

    plot_means = np.array(
        [0.0 if np.isposinf(m) else m for m in means_a], dtype=float
    )
    plot_ses = np.array(
        [
            0.0 if (not np.isfinite(s) or np.isposinf(m)) else s
            for m, s in zip(means_a, ses_a)
        ],
        dtype=float,
    )

    for xi, mu in zip(x, means_a):
        if np.isposinf(mu):
            ax.bar(
                xi,
                y_hi_lim,
                width=width,
                bottom=0.0,
                color=UNDEF_FACE,
                edgecolor=UNDEF_EDGE,
                linewidth=0.8,
                zorder=1.5,
            )

    ax.bar(
        x,
        plot_means,
        width=width,
        color=[TARGET_COLORS[t] for t in TARGETS],
        edgecolor="none",
        linewidth=0,
        zorder=2,
    )
    ax.errorbar(
        x,
        plot_means,
        yerr=plot_ses,
        fmt="none",
        ecolor="black",
        elinewidth=0.9,
        capsize=2.5,
        capthick=0.9,
        zorder=3,
    )
    _style_axes(ax, square=True)
    ax.set_xticks(x)
    ax.axhline(0.0, color="black", linewidth=0.8, zorder=1)
    ax.set_xlim(-0.55, len(TARGETS) - 0.45)
    ax.set_box_aspect(1)

    y0, y1 = ax.get_ylim()
    y_span = y1 - y0
    for xi, t, mu, se in zip(x, TARGETS, means_a, ses_a):
        txt = _fmt_pct(float(mu))
        if np.isposinf(mu):
            ax.text(
                xi,
                0.55 * y1,
                txt,
                ha="center",
                va="center",
                color="black",
                fontproperties=HELV_ANN,
                zorder=4,
                rotation=90,
            )
            continue
        if not np.isfinite(mu):
            continue
        se_f = float(se) if np.isfinite(se) else 0.0
        tip_hi = float(mu) + se_f
        tip_lo = float(mu) - se_f
        if float(mu) >= 0.0:
            ax.text(
                xi,
                tip_hi + 0.035 * y_span,
                txt,
                ha="center",
                va="bottom",
                color="black",
                fontproperties=HELV_ANN,
                zorder=4,
            )
        else:
            ax.text(
                xi,
                tip_lo - 0.035 * y_span,
                txt,
                ha="center",
                va="top",
                color="black",
                fontproperties=HELV_ANN,
                zorder=4,
            )


def plot_level_boxplots(
    results_dir: Path,
    out_stem: Path,
    *,
    n: int = 50,
) -> list[Path]:
    """Figure 3: faceted metrics × Φ, mean bars ± 95% CI, legend on top."""
    apply_paper_style(9)
    cells: dict[str, dict[str, dict[str, np.ndarray]]] = {
        t: load_metrics(results_dir, t, n=n) for t in TARGETS
    }

    n_rows = len(LEVEL_PANELS)
    n_cols = len(TARGETS)
    # Square panels with equal gaps: size the figure so each GridSpec cell is
    # square and use the same fractional spacing for rows and columns.
    fig_w = 7.6
    spacing = 0.10
    left, right, bottom, top = 0.12, 0.98, 0.15, 0.92
    denom_c = n_cols + (n_cols - 1) * spacing
    denom_r = n_rows + (n_rows - 1) * spacing
    fig_h = fig_w * (right - left) / (top - bottom) * denom_r / denom_c
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = GridSpec(
        n_rows,
        n_cols,
        figure=fig,
        height_ratios=[1.0] * n_rows,
        width_ratios=[1.0] * n_cols,
        hspace=spacing,
        wspace=spacing,
        left=left,
        right=right,
        top=top,
        bottom=bottom,
    )

    # Shared y-limits per metric row; floor at 0 so the x-axis sits on y=0
    row_ylims: list[tuple[float, float]] = []
    for mk, _, _, _ in LEVEL_PANELS:
        if mk == "window_feasible_rate":
            row_ylims.append((0.0, 1.05))
            continue
        tips = []
        for t in TARGETS:
            for m in METHOD_ORDER:
                mu, hw = mean_ci(cells[t][mk][m])
                if np.isfinite(mu):
                    tips.append(mu + (hw if np.isfinite(hw) else 0.0))
        y_hi = float(np.max(tips)) if tips else 1.0
        pad = 0.08 * max(y_hi, 1.0)
        row_ylims.append((0.0, y_hi + pad))

    for r, (mk, _letter, _title, ylabel) in enumerate(LEVEL_PANELS):
        for c, t in enumerate(TARGETS):
            ax = fig.add_subplot(gs[r, c])
            is_bottom = r == n_rows - 1
            _draw_facet_bars(
                ax, cells[t][mk], y_lim=row_ylims[r], show_xticks=is_bottom
            )
            if r == 0:
                ax.set_title(TARGET_LABELS[t], fontproperties=HELV_BOLD, pad=4)
            if c == 0:
                ax.set_ylabel(ylabel, fontproperties=HELV_YLAB)
            else:
                ax.tick_params(axis="y", labelleft=False)
            if is_bottom:
                _set_method_xticklabels(ax)

    return save_figure(fig, out_stem)


def plot_relative_gaps(
    results_dir: Path,
    out_stem: Path,
    *,
    n: int = 50,
) -> list[Path]:
    """Independent 2×3 figure of R_strict relative gaps."""
    apply_paper_style(9)
    cells: dict[str, dict[str, dict[str, np.ndarray]]] = {
        t: load_metrics(results_dir, t, n=n) for t in TARGETS
    }
    # Gap metric uses only mean_fa
    strict = {t: cells[t]["mean_fa"] for t in TARGETS}

    fig = plt.figure(figsize=(7.6, 5.6))
    gs = GridSpec(
        N_GAP_ROWS,
        N_GAP_COLS,
        figure=fig,
        height_ratios=[1.0, 1.0],
        hspace=0.28,
        wspace=0.30,
        left=0.12,
        right=0.98,
        top=0.90,
        bottom=0.08,
    )

    x = np.arange(len(TARGETS))
    for i, (a_m, b_m, letter, main_title, subtitle) in enumerate(GAP_PANELS):
        r, c = divmod(i, N_GAP_COLS)
        ax = fig.add_subplot(gs[r, c])
        means, ses = [], []
        for t in TARGETS:
            g = strict[t]
            mu, se = paired_delta_rel(g[a_m], g[b_m])
            means.append(mu)
            ses.append(se)
        _draw_gap_panel(
            ax, np.asarray(means, dtype=float), np.asarray(ses, dtype=float), x
        )

        ax.set_title(f"({letter}) {main_title}", fontproperties=HELV_BOLD, pad=14)
        ax.text(
            0.5,
            1.02,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontproperties=HELV_SUB,
            clip_on=False,
        )
        ax.set_xticklabels([TARGET_LABELS[t] for t in TARGETS])
        for lab in ax.get_xticklabels():
            lab.set_fontproperties(HELV_TICK)
        for lab in ax.get_yticklabels():
            lab.set_fontproperties(HELV_TICK)
        if c == 0:
            ax.set_ylabel(
                r"$R_{\mathrm{strict}}$ (relative gap)",
                fontproperties=HELV_YLAB,
            )

    return save_figure(fig, out_stem)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=50, help="Problem size (cell label prefix)")
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--out-levels", type=Path, default=None)
    ap.add_argument("--out-gaps", type=Path, default=None)
    args = ap.parse_args()
    results_dir = args.results_dir
    if results_dir is None:
        results_dir = ROOT / "results" / ("main_v2" if args.n == 50 else f"main_n{args.n}")
    out_levels = args.out_levels
    if out_levels is None:
        out_levels = FIGURE_DIR / f"component_loss_n{args.n}_H2_tau50_sig05_bars"
    out_gaps = args.out_gaps
    if out_gaps is None:
        out_gaps = FIGURE_DIR / f"component_relative_gaps_n{args.n}_H2_tau50_sig05"
    for p in plot_level_boxplots(results_dir, out_levels, n=args.n):
        print(f"Wrote {p}", flush=True)
    for p in plot_relative_gaps(results_dir, out_gaps, n=args.n):
        print(f"Wrote {p}", flush=True)


if __name__ == "__main__":
    main()
