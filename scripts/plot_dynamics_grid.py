#!/usr/bin/env python3
"""3×3 violin grids for ROOT-DKP results (adaptive post-hoc).

Modes:
  dynamics  — columns σ/A, fixed H=6, τ=50
  horizon   — columns H, fixed τ=50, σ/A=0.5
  frequency — columns τ∈{10,30,50}, fixed H=6, σ/A=0.5
Rows are always Φp, Φw, ΦC.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Callable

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
    style_square_box,
)

# EXACT is redundant with ORACLE (validated separately) and is omitted here.
# ORACLE stays in the violins but is excluded from the pairwise brackets.
PLOT_METHODS = tuple(m for m in METHOD_ORDER if m != "exact")
BRACKET_METHODS = tuple(m for m in PLOT_METHODS if m not in {"exact", "oracle"})

ALPHA = 0.05
TARGETS = ("p", "w", "C", "comb")
# Plain Unicode (no mathtext / no fake subscripts) so Helvetica is actually used.
TARGET_LABELS = {
    "p": r"$\Phi_p$",
    "w": r"$\Phi_w$",
    "C": r"$\Phi_C$",
    "comb": r"$\Phi_{\mathrm{comb}}$",
}
HS = (2, 6, 10)
TAUS = (10, 30, 50)
SIGMAS = (0.0, 0.5, 2.0)
SIGMA_LABELS = {0.0: "σ/A = 0", 0.5: "σ/A = 0.5", 2.0: "σ/A = 2"}
HELV = helvetica(9)
HELV_BOLD = helvetica(11, weight="bold")
HELV_TICK = helvetica(8)
HELV_LABEL = helvetica(9)

FIGURE_DIR = ROOT.parent / "paper" / "figures"
DEFAULT_RESULTS = ROOT / "results" / "main_v2"


@dataclass
class CellStats:
    omnibus_name: str
    omnibus_stat: float
    omnibus_p: float
    significant: bool
    pairs: list[tuple[str, str, float]]


@dataclass(frozen=True)
class GridSpec:
    name: str
    col_labels: tuple[str, ...]
    cell_args: Callable[[str, int], tuple[int, int, str, float]]
    out_stem: Path
    # Optional fixed y-max by row index (e.g. Φw in the dynamics grid).
    row_ymax: dict[int, float]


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


def _tukey_hsd(groups: dict[str, np.ndarray]) -> list[tuple[str, str, float]]:
    names = list(groups)
    k = len(names)
    ns = np.array([len(groups[n]) for n in names], dtype=float)
    means = np.array([groups[n].mean() for n in names], dtype=float)
    df_within = float(sum(ns) - k)
    ss = sum(((groups[n] - means[i]) ** 2).sum() for i, n in enumerate(names))
    mse = ss / df_within if df_within > 0 else np.nan
    out: list[tuple[str, str, float]] = []
    for i, j in combinations(range(k), 2):
        se = np.sqrt(mse * (1.0 / ns[i] + 1.0 / ns[j]))
        if not np.isfinite(se) or se == 0:
            out.append((names[i], names[j], 1.0))
            continue
        q = abs(means[i] - means[j]) / se
        try:
            p = float(stats.studentized_range.sf(q * np.sqrt(2.0), k, df_within))
        except Exception:
            p = 1.0
        out.append((names[i], names[j], p))
    return out


def _games_howell(groups: dict[str, np.ndarray]) -> list[tuple[str, str, float]]:
    names = list(groups)
    out: list[tuple[str, str, float]] = []
    for a, b in combinations(names, 2):
        x, y = groups[a], groups[b]
        nx, ny = len(x), len(y)
        vx, vy = x.var(ddof=1), y.var(ddof=1)
        se = np.sqrt(vx / nx + vy / ny)
        if se == 0 or not np.isfinite(se):
            out.append((a, b, 1.0))
            continue
        t = abs(x.mean() - y.mean()) / se
        df_num = (vx / nx + vy / ny) ** 2
        df_den = (vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1)
        df = df_num / df_den if df_den > 0 else 1.0
        p = float(2 * stats.t.sf(t, df))
        out.append((a, b, p))
    return out


def analyze_cell(groups: dict[str, np.ndarray]) -> CellStats:
    names = [m for m in PLOT_METHODS if m in groups]
    data = [groups[n] for n in names]
    normal = all(stats.shapiro(d).pvalue >= ALPHA for d in data if len(d) >= 3)
    _, p_levene = stats.levene(*data, center="median") if len(data) >= 2 else (0.0, 1.0)
    equal_var = p_levene >= ALPHA

    if normal and equal_var:
        omnibus_name = "F"
        omnibus_stat, omnibus_p = stats.f_oneway(*data)
        raw_pairs = _tukey_hsd({n: groups[n] for n in names})
    elif normal and not equal_var:
        omnibus_name = "W"
        try:
            omnibus_stat, omnibus_p = stats.alexandergovern(*data)
        except Exception:
            omnibus_name = "F"
            omnibus_stat, omnibus_p = stats.f_oneway(*data)
        raw_pairs = _games_howell({n: groups[n] for n in names})
    else:
        omnibus_name = "H"
        omnibus_stat, omnibus_p = stats.kruskal(*data)
        raw: list[tuple[str, str, float]] = []
        for a, b in combinations(names, 2):
            _, p = stats.mannwhitneyu(groups[a], groups[b], alternative="two-sided")
            raw.append((a, b, float(p)))
        adj = _holm([p for _, _, p in raw])
        raw_pairs = [(a, b, p) for (a, b, _), p in zip(raw, adj)]

    omnibus_stat = float(omnibus_stat)
    omnibus_p = float(omnibus_p)
    sig = omnibus_p < ALPHA
    pairs = [
        (a, b, p)
        for a, b, p in raw_pairs
        if sig
        and p < ALPHA
        and a in BRACKET_METHODS
        and b in BRACKET_METHODS
    ]
    return CellStats(omnibus_name, omnibus_stat, omnibus_p, sig, pairs)


def load_cell(
    out_dir: Path, H: int, tau: int, target: str, sigma: float
) -> dict[str, np.ndarray]:
    sig_tag = f"{sigma:g}"
    label = f"n50_H{H}_tau{tau}_{target}_sig{sig_tag}_P4"
    frag = out_dir / label / "fragments"
    if not frag.is_dir():
        raise FileNotFoundError(frag)
    by: dict[str, dict[int, float]] = defaultdict(dict)
    for path in frag.glob("seed*.json"):
        data = json.loads(path.read_text())
        if float(data.get("config", {}).get("margin", 0.0) or 0.0) != 0.0:
            continue
        by[data["predictor"]][int(data["seed"])] = float(data["mean_fa"])
    seeds = sorted(set.intersection(*(set(d) for d in by.values())))
    return {k: np.asarray([by[k][s] for s in seeds], dtype=float) for k in by}


def _factor_labels(ax, *, r: int, c: int, target: str, col_label: str) -> None:
    if r == 0:
        ax.set_title(col_label, fontproperties=HELV_BOLD, pad=6)
    if c == 2:
        ax.text(
            1.06,
            0.5,
            TARGET_LABELS[target],
            transform=ax.transAxes,
            va="center",
            ha="left",
            fontsize=11,
            clip_on=False,
        )


def _row_ylim(
    cells: list[tuple[list[np.ndarray], list[str], CellStats]],
    *,
    extra_pad_cells: set[int],
) -> tuple[float, float]:
    """Common y-limits for one row (data + bracket headroom)."""
    y_bot = min(float(np.min(g)) for data, _, _ in cells for g in data)
    tops: list[float] = []
    for c, (data, order, st) in enumerate(cells):
        data_top = max(float(np.max(g)) for g in data)
        span = max(data_top - y_bot, 1.0)
        top = data_top
        if st.pairs:
            step = 0.078 * span
            level = data_top + 0.032 * span
            for _, _, p in st.pairs:
                if _star(p) == "ns":
                    continue
                level += step * 1.42
            top = level + 0.05 * span
        pad_frac = 0.16 if c in extra_pad_cells else 0.04
        tops.append(top + pad_frac * (top - y_bot))
    y_top = max(tops)
    margin = 0.02 * max(y_top - y_bot, 1.0)
    return y_bot - margin, y_top


def _annotate_omnibus_inside(ax, st: CellStats) -> None:
    """Omnibus note: top-left inside axes, clear of the EXACT violin."""
    txt = f"{st.omnibus_name}={st.omnibus_stat:.2f}\np={st.omnibus_p:.2g}"
    ax.text(
        0.03,
        0.97,
        txt,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
        fontproperties=HELV,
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
) -> None:
    """Draw pairwise brackets above violins on a shared row scale."""
    if not pairs:
        return
    idx = {m: i for i, m in enumerate(order)}
    pairs_sorted = sorted(
        pairs, key=lambda t: (abs(idx[t[0]] - idx[t[1]]), min(idx[t[0]], idx[t[1]]))
    )
    span = max(y_data_max - y0, 1.0)
    step = 0.078 * span
    level = y_data_max + 0.032 * span
    for a, b, p in pairs_sorted:
        star = _star(p)
        if star == "ns":
            continue
        i, j = sorted((idx[a], idx[b]))
        tick = step * 0.24
        ax.plot(
            [i, i, j, j],
            [level, level + tick, level + tick, level],
            color="black",
            lw=0.85,
            clip_on=False,
        )
        ax.annotate(
            star,
            xy=((i + j) / 2, level + tick),
            xytext=(0, -4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontproperties=HELV,
            clip_on=False,
        )
        level += step * 1.42


def plot_violin_grid(out_dir: Path, spec: GridSpec) -> Path:
    apply_paper_style(9)
    n_rows = len(TARGETS)
    n_cols = len(spec.col_labels)
    # Taller figure for four Φ-rows; width kept for square panels.
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(7.6, 9.2), constrained_layout=False
    )
    fig.subplots_adjust(wspace=0.08, hspace=0.06, left=0.10, right=0.90, top=0.95, bottom=0.09)
    if n_cols == 1:
        axes = np.asarray(axes).reshape(n_rows, 1)
    elif n_rows == 1:
        axes = np.asarray(axes).reshape(1, n_cols)

    loaded: dict[
        tuple[int, int],
        tuple[dict[str, np.ndarray], list[str], list[np.ndarray], CellStats],
    ] = {}
    for r, target in enumerate(TARGETS):
        for c in range(n_cols):
            H, tau, tgt, sigma = spec.cell_args(target, c)
            groups_all = load_cell(out_dir, H, tau, tgt, sigma)
            groups = {m: groups_all[m] for m in PLOT_METHODS if m in groups_all}
            order = [m for m in PLOT_METHODS if m in groups]
            data = [groups[m] for m in order]
            loaded[r, c] = (groups, order, data, analyze_cell(groups))

    for r, target in enumerate(TARGETS):
        row_cells = [(loaded[r, c][2], loaded[r, c][1], loaded[r, c][3]) for c in range(n_cols)]
        # Extra headroom where a violin would reach the omnibus badge.
        extra = {c for c in range(n_cols) if (r, c) in {(0, 0), (1, 1), (1, 2)}}
        y0, y1 = _row_ylim(row_cells, extra_pad_cells=extra)
        if r in spec.row_ymax:
            y1 = spec.row_ymax[r]

        for c in range(n_cols):
            ax = axes[r, c]
            groups, order, data, st = loaded[r, c]

            parts = ax.violinplot(
                data,
                positions=np.arange(len(order)),
                widths=0.75,
                showmeans=False,
                showmedians=True,
                showextrema=True,
            )
            for body, m in zip(parts["bodies"], order):
                body.set_facecolor(METHOD_COLORS[m])
                body.set_edgecolor("black")
                body.set_alpha(0.75)
                body.set_linewidth(0.8)
            for key in ("cbars", "cmins", "cmaxes", "cmedians"):
                if key in parts:
                    parts[key].set_color("black")
                    parts[key].set_linewidth(0.9)

            rng = np.random.default_rng(0)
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
                labelleft=(c == 0),
                labelright=False,
                length=3,
            )
            if c == 0:
                ax.set_ylabel("R", fontproperties=HELV_LABEL)
                for lab in ax.get_yticklabels():
                    lab.set_fontproperties(HELV_TICK)
            else:
                ax.set_ylabel("")

            data_top = max(float(np.max(g)) for g in data)
            _draw_brackets(ax, order, st.pairs, data_top, y0)
            _annotate_omnibus_inside(ax, st)
            _factor_labels(
                ax, r=r, c=c, target=target, col_label=spec.col_labels[c]
            )

    out_stem = Path(spec.out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        fig.savefig(out_stem.with_suffix(ext), dpi=300, bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)
    return out_stem.with_suffix(".pdf")


def grid_specs() -> dict[str, GridSpec]:
    return {
        "dynamics": GridSpec(
            name="dynamics",
            col_labels=tuple(SIGMA_LABELS[s] for s in SIGMAS),
            cell_args=lambda target, c: (6, 50, target, SIGMAS[c]),
            out_stem=FIGURE_DIR / "dynamics_H6_tau50_boxgrid",
            row_ymax={1: 30000.0},
        ),
        "horizon": GridSpec(
            name="horizon",
            col_labels=tuple(f"H = {h}" for h in HS),
            cell_args=lambda target, c: (HS[c], 50, target, 0.5),
            out_stem=FIGURE_DIR / "horizon_tau50_sig05_boxgrid",
            row_ymax={},
        ),
        "frequency": GridSpec(
            name="frequency",
            col_labels=tuple(f"τ = {t}" for t in TAUS),
            cell_args=lambda target, c: (6, TAUS[c], target, 0.5),
            out_stem=FIGURE_DIR / "frequency_H6_sig05_boxgrid",
            row_ymax={},
        ),
    }


def main() -> None:
    specs = grid_specs()
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS,
    )
    ap.add_argument(
        "--mode",
        choices=["dynamics", "horizon", "frequency", "all"],
        default="all",
    )
    ap.add_argument("--out", type=Path, default=None, help="Override output stem (single mode)")
    args = ap.parse_args()
    modes = list(specs) if args.mode == "all" else [args.mode]
    for mode in modes:
        spec = specs[mode]
        if args.out is not None and args.mode != "all":
            spec = GridSpec(
                name=spec.name,
                col_labels=spec.col_labels,
                cell_args=spec.cell_args,
                out_stem=args.out,
                row_ymax=spec.row_ymax,
            )
        path = plot_violin_grid(args.results_dir, spec)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
