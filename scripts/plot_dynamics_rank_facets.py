#!/usr/bin/env python3
"""2×3 change-dynamics figure under Φ_comb.

Row 1: paired R̄_strict / R_strict^EXACT vs factor level
       (ORACLE/TMO/SMA/SEASONAL/HW; EXACT as normaliser).
Row 2: mean Friedman ranks of factor levels among deployable solvers
       (TMO/SMA/SEASONAL/HW), fixed level order, NS cliques (Fig.~11 style).

Columns: ρ | Δe | W  (one-factor slices; Δe and W held at ρ=0).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from plot_factor_response import (  # noqa: E402
    FACTORS,
    METHODS,
    FactorSpec,
    _draw_series,
    _load_seed_metric,
    load_panel_series,
)
from plot_factor_difficulty_stats import (  # noqa: E402
    DEPLOYABLE,
    draw_rank_sig_panel,
)
from root_dkp_poc.experiment.stats import friedman_wilcoxon_holm  # noqa: E402
from root_dkp_poc.viz.style import (  # noqa: E402
    METHOD_LABELS,
    OKABE_ITO,
    apply_paper_style,
    helvetica,
    save_figure,
)

COLUMNS = (
    ("noise", r"$\rho$"),
    ("frequency", r"$\Delta e$"),
    ("horizon", r"$W$"),
)

# Distinct colours for up to five factor levels (index order).
LEVEL_COLORS = (
    OKABE_ITO[4],
    OKABE_ITO[0],
    OKABE_ITO[2],
    OKABE_ITO[5],
    OKABE_ITO[1],
)

HELV_TICK = helvetica(8)
HELV_LABEL = helvetica(9)
HELV_COL = helvetica(10, weight="bold")
HELV_YLAB = helvetica(9)
HELV_LEG = helvetica(8)

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"


def _level_key(factor: FactorSpec, level: float | int) -> str:
    if factor.tick_fmt == "d":
        return str(int(level))
    return f"{float(level):g}"


def _level_label(factor: FactorSpec, level: float | int) -> str:
    return _level_key(factor, level)


def load_dynamics_level_matrix(
    results_dir: Path,
    factor: FactorSpec,
    *,
    n: int = 100,
    metric: str = "mean_fa",
) -> tuple[np.ndarray, list[str]]:
    """Blocks = (seed × deployable method); columns = factor levels."""
    levels = list(factor.levels)
    names = [_level_key(factor, lv) for lv in levels]

    # per level: method -> seed -> value
    by_level: list[dict[str, dict[int, float]]] = []
    for lv in levels:
        frag = results_dir / factor.cell_label(n, lv) / "fragments"
        by_method: dict[str, dict[int, float]] = {}
        for method in DEPLOYABLE:
            by_method[method] = _load_seed_metric(frag, method, metric)
        by_level.append(by_method)

    rows: list[list[float]] = []
    for method in DEPLOYABLE:
        seeds = None
        for by_method in by_level:
            s = set(by_method[method])
            seeds = s if seeds is None else (seeds & s)
        if not seeds:
            continue
        for seed in sorted(seeds):
            rows.append([bl[method][seed] for bl in by_level])

    if not rows:
        raise RuntimeError(
            f"No complete (seed, method) blocks for dynamics factor {factor.name}"
        )
    return np.asarray(rows, dtype=float), names


def plot_dynamics_rank_facets(
    results_dir: Path,
    out_stem: Path,
    *,
    n: int = 100,
) -> list[Path]:
    apply_paper_style(9)
    fig = plt.figure(figsize=(7.8, 5.8))
    gs = GridSpec(
        2,
        3,
        figure=fig,
        wspace=0.28,
        hspace=0.38,
        left=0.08,
        right=0.98,
        top=0.86,
        bottom=0.08,
    )

    for c, (fkey, col_sym) in enumerate(COLUMNS):
        factor = FACTORS[fkey]
        xs = np.asarray(factor.levels, dtype=float)
        letter_top = "abc"[c]
        letter_bot = "def"[c]

        # --- top: relative R_strict ---
        ax_top = fig.add_subplot(gs[0, c])
        series = load_panel_series(
            results_dir, factor, "ratio", "mean_fa", n=n
        )
        _draw_series(ax_top, series, xs)
        # Open L-axes (no box): keep only bottom/left spines.
        ax_top.set_facecolor("white")
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)
        for side in ("bottom", "left"):
            ax_top.spines[side].set_visible(True)
            ax_top.spines[side].set_edgecolor("black")
            ax_top.spines[side].set_linewidth(1.0)
        ax_top.tick_params(direction="out", length=3, width=0.8, colors="black")
        ax_top.set_ylim(-0.02, 1.05)
        ax_top.set_box_aspect(1)
        ax_top.set_xticks(xs)
        if factor.tick_fmt == "d":
            ax_top.set_xticklabels([f"{int(v)}" for v in factor.levels])
        else:
            ax_top.set_xticklabels([f"{v:g}" for v in factor.levels])
        for lab in ax_top.get_yticklabels():
            lab.set_fontproperties(HELV_TICK)
        for lab in ax_top.get_xticklabels():
            lab.set_fontproperties(HELV_TICK)
        ax_top.set_title(
            f"({letter_top}) {col_sym}", fontproperties=HELV_COL, pad=8
        )
        if c == 0:
            ax_top.set_ylabel(
                r"mean $r=\overline{R}_{\mathrm{strict}}"
                r"/\overline{R}_{\mathrm{strict}}^{\mathrm{EXACT}}$",
                fontproperties=HELV_YLAB,
            )
        ax_top.set_xlabel(factor.xlabel, fontproperties=HELV_LABEL)

        # --- bottom: Friedman ranks of levels (fixed order) ---
        X, names = load_dynamics_level_matrix(results_dir, factor, n=n)
        report = friedman_wilcoxon_holm(X, names)
        colors = {nm: LEVEL_COLORS[i % len(LEVEL_COLORS)] for i, nm in enumerate(names)}
        labels = {nm: nm for nm in names}
        ax_bot = fig.add_subplot(gs[1, c])
        draw_rank_sig_panel(
            ax_bot,
            report.ranks,
            report.names,
            colors,
            labels,
            report.pairwise,
            report.friedman_stat,
            report.friedman_p,
            order=names,  # fixed exploration order
            mark="ns",
            show_ylabel=(c == 0),
            title=f"({letter_bot}) {col_sym}",
            stats_loc="right" if c == 1 else "left",
        )
        if c == 2:
            # A little headroom so the Friedman inset clears the tallest bar.
            _, y1 = ax_bot.get_ylim()
            ax_bot.set_ylim(0.0, y1 * 1.08)
        ax_bot.set_xlabel(factor.xlabel, fontproperties=HELV_LABEL)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    label_to_handle = dict(zip(labels, handles))
    handles_ord = []
    labels_ord = []
    for m in METHODS:
        lab = METHOD_LABELS[m]
        if lab in label_to_handle:
            handles_ord.append(label_to_handle[lab])
            labels_ord.append(lab)
    fig.legend(
        handles_ord,
        labels_ord,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.91),
        ncol=len(handles_ord),
        frameon=False,
        prop=HELV_LEG,
        handlelength=1.6,
        columnspacing=1.2,
    )
    return save_figure(fig, out_stem)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    results_dir = args.results_dir or (
        ROOT / "results" / ("main_v2" if args.n == 50 else f"main_n{args.n}")
    )
    out = args.out or (FIGURE_DIR / f"dynamics_rank_facets_n{args.n}_comb")
    for p in plot_dynamics_rank_facets(results_dir, out, n=args.n):
        print(f"Wrote {p}", flush=True)


if __name__ == "__main__":
    main()
