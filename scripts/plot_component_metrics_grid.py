#!/usr/bin/env python3
"""4×3 boxplot grid: Φ rows × (R_strict, R_soft, π_win) at default slice.

Default holding levels: W=2, ρ=0.5, Δe=50.
EXACT is plotted for reference but excluded from Friedman and pairwise brackets.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.viz.style import (  # noqa: E402
    METHOD_COLORS,
    METHOD_LABELS,
    METHOD_ORDER,
    apply_paper_style,
    helvetica,
    save_figure,
    style_square_box,
)

SHOW_METHODS = tuple(METHOD_ORDER)  # include EXACT visually
STAT_METHODS = tuple(m for m in METHOD_ORDER if m != "exact")
ALPHA = 0.05
TARGETS = ("p", "w", "C", "comb")
TARGET_LABELS = {
    "p": r"$\Phi_p$",
    "w": r"$\Phi_w$",
    "C": r"$\Phi_C$",
    "comb": r"$\Phi_{\mathrm{comb}}$",
}
METRICS = (
    ("mean_fa", r"$R_{\mathrm{strict}}$"),
    ("mean_fa_soft", r"$R_{\mathrm{soft}}$"),
    ("window_feasible_rate", r"$\pi_{\mathrm{win}}$"),
)

H_DEFAULT = 2
TAU_DEFAULT = 50
SIGMA_DEFAULT = 0.5

HELV = helvetica(9)
HELV_BOLD = helvetica(11, weight="bold")
HELV_TICK = helvetica(8)
HELV_LABEL = helvetica(9)
HELV_BADGE = helvetica(7)

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"
DEFAULT_RESULTS = ROOT / "results" / "main_v2"


@dataclass
class CellStats:
    omnibus_stat: float
    omnibus_p: float
    significant: bool
    pairs: list[tuple[str, str, float]]


def _star(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj.tolist()


def analyze_friedman(groups: dict[str, np.ndarray]) -> CellStats:
    """Friedman + Holm–Wilcoxon among STAT_METHODS (EXACT excluded)."""
    names = [m for m in STAT_METHODS if m in groups]
    data = [groups[n] for n in names]
    if len(names) < 2:
        return CellStats(0.0, 1.0, False, [])
    stacked = np.column_stack(data)
    # Degenerate: all methods identical on every seed → χ²_F = 0, p = 1.
    if np.allclose(stacked, stacked[:, :1]):
        return CellStats(0.0, 1.0, False, [])
    with np.errstate(invalid="ignore", divide="ignore"):
        stat, p = stats.friedmanchisquare(*data)
    omnibus_stat = float(stat)
    omnibus_p = float(p)
    if not np.isfinite(omnibus_stat) or not np.isfinite(omnibus_p):
        return CellStats(0.0, 1.0, False, [])
    sig = omnibus_p < ALPHA
    pairs: list[tuple[str, str, float]] = []
    if sig:
        raw: list[tuple[str, str, float]] = []
        for a, b in combinations(names, 2):
            # Paired by seed order (arrays already aligned)
            try:
                _, pw = stats.wilcoxon(
                    groups[a], groups[b], zero_method="wilcox", alternative="two-sided"
                )
            except ValueError:
                pw = 1.0
            raw.append((a, b, float(pw)))
        adj = _holm([x[2] for x in raw])
        pairs = [
            (a, b, ap)
            for (a, b, _), ap in zip(raw, adj)
            if ap < ALPHA
        ]
    return CellStats(omnibus_stat, omnibus_p, sig, pairs)


def load_cell_metrics(
    out_dir: Path,
    target: str,
    *,
    H: int = H_DEFAULT,
    tau: int = TAU_DEFAULT,
    sigma: float = SIGMA_DEFAULT,
) -> dict[str, dict[str, np.ndarray]]:
    """Return {metric_key: {method: array over paired seeds}}."""
    sig_tag = f"{sigma:g}"
    label = f"n50_H{H}_tau{tau}_{target}_sig{sig_tag}_P4"
    frag = out_dir / label / "fragments"
    if not frag.is_dir():
        raise FileNotFoundError(frag)

    by: dict[str, dict[str, dict[int, float]]] = {
        mk: defaultdict(dict) for mk, _ in METRICS
    }
    for path in frag.glob("seed*.json"):
        data = json.loads(path.read_text())
        if float(data.get("config", {}).get("margin", 0.0) or 0.0) != 0.0:
            continue
        pred = data["predictor"]
        seed = int(data["seed"])
        by["mean_fa"][pred][seed] = float(data["mean_fa"])
        by["mean_fa_soft"][pred][seed] = float(data["mean_fa_soft"])
        by["window_feasible_rate"][pred][seed] = float(data["window_feasible_rate"])

    # Paired seeds present for all shown methods
    seed_sets = [
        set(by[mk][m]) for mk, _ in METRICS for m in SHOW_METHODS if m in by[mk]
    ]
    seeds = sorted(set.intersection(*seed_sets)) if seed_sets else []
    out: dict[str, dict[str, np.ndarray]] = {}
    for mk, _ in METRICS:
        out[mk] = {
            m: np.asarray([by[mk][m][s] for s in seeds], dtype=float)
            for m in SHOW_METHODS
            if m in by[mk]
        }
    return out


def _col_ylim(
    panels: list[tuple[list[np.ndarray], list[str], CellStats]],
    *,
    rate: bool = False,
) -> tuple[float, float]:
    """Shared y-limits for one metric column (data + bracket headroom)."""
    y_bot = min(float(np.min(g)) for data, _, _ in panels for g in data)
    if rate:
        y_bot = min(y_bot, 0.0)
    tops: list[float] = []
    for data, order, st in panels:
        data_top = max(float(np.max(g)) for g in data)
        if rate:
            data_top = max(data_top, 1.0)
            span = max(data_top - y_bot, 0.25)
        else:
            span = max(data_top - y_bot, 1e-6 if y_bot >= 0 else 1.0)
        top = data_top
        if st.pairs:
            step = (0.045 if rate else 0.078) * span
            level = data_top + (0.02 if rate else 0.04) * span
            for _, _, p in st.pairs:
                if _star(p) == "ns":
                    continue
                level += step * 1.35
            top = level + (0.03 if rate else 0.06) * span
        tops.append(top + (0.02 if rate else 0.06) * span)
    y_top = max(tops)
    if rate:
        y_top = min(y_top, 1.45)
    margin = 0.02 * max(y_top - y_bot, 1e-6)
    return y_bot - margin, y_top


def _annotate_friedman(ax, st: CellStats) -> None:
    # Plain Helvetica (Unicode chi-square); avoid mathtext for the badge.
    txt = f"χ²F={st.omnibus_stat:.2f}\np={st.omnibus_p:.2g}"
    ax.text(
        0.97,
        0.97,
        txt,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        fontproperties=HELV_BADGE,
        clip_on=True,
        zorder=10,
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor="#e8e8e8",
            edgecolor="none",
            alpha=0.95,
        ),
    )


def _draw_brackets(
    ax,
    order: list[str],
    pairs: list[tuple[str, str, float]],
    y_data_max: float,
    y0: float,
    *,
    rate: bool = False,
) -> None:
    if not pairs:
        return
    idx = {m: i for i, m in enumerate(order)}
    pairs_sorted = sorted(
        pairs, key=lambda t: (abs(idx[t[0]] - idx[t[1]]), min(idx[t[0]], idx[t[1]]))
    )
    span = max(y_data_max - y0, 1e-6)
    step = (0.045 if rate else 0.078) * span
    level = y_data_max + (0.02 if rate else 0.04) * span
    for a, b, p in pairs_sorted:
        star = _star(p)
        if star == "ns":
            continue
        i, j = idx[a], idx[b]
        if i > j:
            i, j = j, i
        ax.plot([i, i, j, j], [level, level + 0.35 * step, level + 0.35 * step, level],
                color="black", lw=0.8, clip_on=False)
        ax.text(
            0.5 * (i + j),
            level + 0.4 * step,
            star,
            ha="center",
            va="bottom",
            fontsize=7,
            fontproperties=HELV_BADGE,
            clip_on=False,
        )
        level += step * 1.35


def plot_component_grid(results_dir: Path, out_stem: Path) -> list[Path]:
    apply_paper_style(9)
    n_rows = len(TARGETS)
    n_cols = len(METRICS)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(7.6, 9.2), constrained_layout=False
    )
    fig.subplots_adjust(
        wspace=0.12, hspace=0.08, left=0.10, right=0.90, top=0.95, bottom=0.09
    )

    # Load all panels first
    loaded: dict[tuple[int, int], tuple[dict[str, np.ndarray], list[str], list[np.ndarray], CellStats]] = {}
    for r, target in enumerate(TARGETS):
        metrics = load_cell_metrics(results_dir, target)
        for c, (mk, _) in enumerate(METRICS):
            groups = metrics[mk]
            order = [m for m in SHOW_METHODS if m in groups]
            data = [groups[m] for m in order]
            st = analyze_friedman(groups)
            loaded[r, c] = (groups, order, data, st)

    # Shared y-limits per column
    col_ylims: list[tuple[float, float]] = []
    for c, (mk, _) in enumerate(METRICS):
        panels = [(loaded[r, c][2], loaded[r, c][1], loaded[r, c][3]) for r in range(n_rows)]
        col_ylims.append(_col_ylim(panels, rate=(mk == "window_feasible_rate")))

    rng = np.random.default_rng(0)
    for r, target in enumerate(TARGETS):
        for c, (mk, col_label) in enumerate(METRICS):
            ax = axes[r, c]
            groups, order, data, st = loaded[r, c]
            y0, y1 = col_ylims[c]
            is_rate = mk == "window_feasible_rate"

            bp = ax.boxplot(
                data,
                positions=np.arange(len(order)),
                widths=0.62,
                patch_artist=True,
                showfliers=False,
                medianprops=dict(color="black", linewidth=1.0),
                whiskerprops=dict(color="black", linewidth=0.8),
                capprops=dict(color="black", linewidth=0.8),
                boxprops=dict(linewidth=0.8, edgecolor="black"),
            )
            for patch, m in zip(bp["boxes"], order):
                patch.set_facecolor(METHOD_COLORS[m])
                patch.set_alpha(0.75)

            for i, m in enumerate(order):
                y = groups[m]
                x = i + rng.uniform(-0.08, 0.08, size=len(y))
                ax.scatter(x, y, s=8, color="#222222", alpha=0.55, zorder=3, linewidths=0)

            style_square_box(ax, square=True)
            ax.set_xticks(np.arange(len(order)))
            if r == n_rows - 1:
                ax.tick_params(axis="x", labelbottom=True, length=3)
                ax.set_xticklabels(
                    [METHOD_LABELS[m] for m in order],
                    rotation=45,
                    ha="right",
                )
                for lab in ax.get_xticklabels():
                    lab.set_fontproperties(HELV_TICK)
            else:
                ax.tick_params(axis="x", labelbottom=False, length=3)
                ax.set_xticklabels([])

            ax.set_ylim(y0, y1)
            ax.tick_params(
                axis="y",
                which="both",
                left=True,
                right=False,
                labelleft=True,
                labelright=False,
                length=3,
            )
            for lab in ax.get_yticklabels():
                lab.set_fontproperties(HELV_TICK)

            data_top = max(float(np.max(g)) for g in data)
            if is_rate:
                data_top = max(data_top, 1.0)
            _draw_brackets(ax, order, st.pairs, data_top, y0, rate=is_rate)
            _annotate_friedman(ax, st)

            if r == 0:
                ax.set_title(col_label, fontproperties=HELV_BOLD, pad=6)
            if c == n_cols - 1:
                ax.text(
                    1.06,
                    0.5,
                    TARGET_LABELS[target],
                    transform=ax.transAxes,
                    va="center",
                    ha="left",
                    fontsize=11,
                    fontproperties=HELV_BOLD,
                    clip_on=False,
                )

    return save_figure(fig, out_stem)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument(
        "--out",
        type=Path,
        default=FIGURE_DIR / "component_metrics_H2_tau50_sig05_boxgrid",
    )
    args = ap.parse_args()
    paths = plot_component_grid(args.results_dir, args.out)
    for p in paths:
        print(f"Wrote {p}", flush=True)


if __name__ == "__main__":
    main()
