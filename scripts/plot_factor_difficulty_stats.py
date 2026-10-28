#!/usr/bin/env python3
"""Factor-difficulty comparison among deployable solvers (two figure variants).

Treatments: Φ_p, Φ_w, Φ_C, Φ_comb
Blocks: (seed × deployable method) — EXACT and ORACLE excluded
Metrics: R_strict, R_soft, π_win

Omnibus: Friedman. Post-hoc: paired Wilcoxon + Holm.
Variant A: 1×3 mean-rank bars with significance brackets (*, **, ***).
Variant B: 1×3 Demšar critical-difference (Nemenyi) diagrams.

Default slice: n=100, W=2, ρ=0.5, Δe=50.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.experiment.stats import (  # noqa: E402
    friedman_wilcoxon_holm,
)
from root_dkp_poc.viz.style import (  # noqa: E402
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


def _label_color_on(bg: str) -> str:
    """White or black text for contrast on a hex (or named) face colour."""
    r, g, b, _ = plt.matplotlib.colors.to_rgba(bg)
    # Relative luminance (sRGB approx.)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.55 else "black"


def _draw_sig_ball(ax, x: float, y: float, p: float | None = None, *, zorder: int = 6) -> None:
    """Filled ball; optional outer ring(s) for ** / *** (Holm p)."""
    ms = 5.0
    ax.plot(
        x,
        y,
        "o",
        color="black",
        ms=ms,
        zorder=zorder,
        markeredgewidth=0,
    )
    if p is None:
        return
    star = _star(p)
    if star in ("**", "***"):
        ax.plot(
            x,
            y,
            "o",
            ms=ms + 4.0,
            markerfacecolor="none",
            markeredgecolor="black",
            markeredgewidth=1.05,
            zorder=zorder,
        )
    if star == "***":
        ax.plot(
            x,
            y,
            "o",
            ms=ms + 8.0,
            markerfacecolor="none",
            markeredgecolor="black",
            markeredgewidth=1.05,
            zorder=zorder,
        )


def _draw_sig_asterisks(
    ax, x: float, y: float, p: float | None = None, *, zorder: int = 6
) -> None:
    """Lane markers as matplotlib star glyphs: *, ** or *** side by side."""
    ms = 7.0
    if p is None:
        ax.plot(
            x,
            y,
            marker="*",
            color="black",
            ms=ms,
            linestyle="none",
            zorder=zorder,
        )
        return
    star = _star(p)
    if star == "ns":
        return
    n = {"*": 1, "**": 2, "***": 3}[star]
    dx = 0.16
    xs = [x + dx * (k - (n - 1) / 2) for k in range(n)]
    for xi in xs:
        ax.plot(
            xi,
            y,
            marker="*",
            color="black",
            ms=ms,
            linestyle="none",
            zorder=zorder,
        )

DEPLOYABLE = ("myopic", "sma", "seasonal", "holt")
METRICS = (
    ("mean_fa", "a", r"$R_{\mathrm{strict}}$"),
    ("mean_fa_soft", "b", r"$R_{\mathrm{soft}}$"),
    ("window_feasible_rate", "c", r"$\pi_{\mathrm{win}}$"),
)

H_DEFAULT = 2
TAU_DEFAULT = 50
SIGMA_DEFAULT = 0.5
ALPHA = 0.05

# Nemenyi critical values q_α (two-tailed) for α=0.05, k treatments
# Source: Demšar (2006) / standard studentized range /√2 tables
NEMENYI_Q05 = {
    2: 1.960,
    3: 2.343,
    4: 2.569,
    5: 2.728,
    6: 2.850,
    7: 2.949,
    8: 3.031,
    9: 3.102,
    10: 3.164,
}

HELV_BOLD = helvetica(10, weight="bold")
HELV_TICK = helvetica(8)
HELV_YLAB = helvetica(9)
HELV_ANN = helvetica(8)
HELV_RANK_LAB = helvetica(9)
HELV_SUB = helvetica(7.5)

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"


def _star(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def load_factor_matrix(
    results_dir: Path,
    metric: str,
    *,
    n: int = 100,
    H: int = H_DEFAULT,
    tau: int = TAU_DEFAULT,
    sigma: float = SIGMA_DEFAULT,
) -> tuple[np.ndarray, list[str]]:
    """Return (n_blocks × n_factors) matrix and factor names.

    Blocks are (seed, deployable method); higher metric is better.
    """
    sig_tag = f"{sigma:g}"
    by_target: dict[str, dict[tuple[int, str], float]] = {t: {} for t in TARGETS}
    for t in TARGETS:
        label = f"n{n}_H{H}_tau{tau}_{t}_sig{sig_tag}_P4"
        frag = results_dir / label / "fragments"
        if not frag.is_dir():
            raise FileNotFoundError(frag)
        for path in frag.glob("seed*.json"):
            data = json.loads(path.read_text())
            if float(data.get("config", {}).get("margin", 0.0) or 0.0) != 0.0:
                continue
            pred = data["predictor"]
            if pred not in DEPLOYABLE:
                continue
            seed = int(data["seed"])
            by_target[t][(seed, pred)] = float(data[metric])

    keys = sorted(
        set.intersection(*(set(by_target[t]) for t in TARGETS))
    )
    if not keys:
        raise RuntimeError(f"No paired (seed, method) blocks for {metric}")
    names = list(TARGETS)
    X = np.asarray(
        [[by_target[t][k] for t in TARGETS] for k in keys], dtype=float
    )
    return X, names


def _draw_brackets(
    ax,
    order: list[str],
    pairs: list[tuple[str, str, float]],
    y_max: float,
) -> None:
    if not pairs:
        return
    idx = {m: i for i, m in enumerate(order)}
    pairs_sorted = sorted(
        pairs, key=lambda t: (abs(idx[t[0]] - idx[t[1]]), min(idx[t[0]], idx[t[1]]))
    )
    # Slightly more vertical spacing between brackets; bars occupy less
    # of the axis so the stack remains readable.
    step = 0.095 * max(y_max, 1.0)
    level = y_max + 0.020 * max(y_max, 1.0)
    for a, b, p in pairs_sorted:
        star = _star(p)
        if star == "ns":
            continue
        i, j = sorted((idx[a], idx[b]))
        tick = step * 0.20
        ax.plot(
            [i, i, j, j],
            [level, level + tick, level + tick, level],
            color="black",
            lw=0.85,
            clip_on=False,
        )
        # Asterisks flush against the bracket (no offset gap)
        ax.text(
            (i + j) / 2,
            level + tick,
            star,
            ha="center",
            va="bottom",
            fontproperties=HELV_ANN,
            clip_on=False,
            linespacing=0.85,
        )
        level += step * 1.05
    # Extra headroom so brackets clear the p_F annotation
    ax.set_ylim(0.0, level + 0.28 * max(y_max, 1.0))


def plot_rank_bars(
    results_dir: Path,
    out_stem: Path,
    *,
    n: int = 100,
) -> list[Path]:
    """Variant A: mean Friedman ranks + Holm–Wilcoxon brackets."""
    apply_paper_style(9)
    fig = plt.figure(figsize=(7.6, 2.8))
    gs = GridSpec(
        1,
        3,
        figure=fig,
        wspace=0.28,
        left=0.08,
        right=0.98,
        top=0.82,
        bottom=0.18,
    )

    reports = []
    for c, (mk, letter, title) in enumerate(METRICS):
        X, names = load_factor_matrix(results_dir, mk, n=n)
        report = friedman_wilcoxon_holm(X, names)
        reports.append(report)

        # Order factors by mean rank (best / easiest on the left)
        order_idx = np.argsort(report.ranks)
        order = [names[i] for i in order_idx]
        ranks_ord = report.ranks[order_idx]
        x = np.arange(len(order))

        ax = fig.add_subplot(gs[0, c])
        ax.bar(
            x,
            ranks_ord,
            width=0.72,
            color=[TARGET_COLORS[t] for t in order],
            edgecolor="none",
            zorder=2,
        )
        # Inverted (contrasting) mean-rank labels inside bars
        for xi, t, rnk in zip(x, order, ranks_ord):
            txt_color = "black" if t == "comb" else "white"
            ax.text(
                xi,
                0.5 * float(rnk),
                f"{float(rnk):.2f}",
                ha="center",
                va="center",
                color=txt_color,
                fontproperties=HELV_ANN,
                zorder=4,
            )
        style_square_box(ax, square=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels([TARGET_LABELS[t] for t in order])
        for lab in ax.get_xticklabels():
            lab.set_fontproperties(HELV_TICK)
        for lab in ax.get_yticklabels():
            lab.set_fontproperties(HELV_TICK)
        if c == 0:
            ax.set_ylabel("Mean Friedman rank", fontproperties=HELV_YLAB)
        ax.set_title(f"({letter}) {title}", fontproperties=HELV_BOLD, pad=8)
        ax.set_xlim(-0.55, len(order) - 0.45)
        ax.set_ylim(0.0, max(float(np.max(ranks_ord)) * 1.05, 1.0))

        sig_pairs = [
            (pr.a, pr.b, pr.p_holm)
            for pr in report.pairwise
            if pr.significant_05
        ]
        _draw_brackets(ax, order, sig_pairs, float(np.max(ranks_ord)))

        ax.text(
            0.02,
            0.98,
            rf"$p_{{\mathrm{{F}}}}={report.friedman_p:.3g}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontproperties=HELV_SUB,
        )

    return save_figure(fig, out_stem)


def _maximal_ns_cliques(
    order: list[str], ns_pairs: set[frozenset[str]]
) -> list[tuple[int, int]]:
    """Maximal contiguous intervals where every pairwise test is non-significant."""
    k = len(order)

    def _all_ns(i: int, j: int) -> bool:
        for a in range(i, j + 1):
            for b in range(a + 1, j + 1):
                if frozenset((order[a], order[b])) not in ns_pairs:
                    return False
        return True

    candidates: list[tuple[int, int]] = []
    for i in range(k):
        j = i
        while j + 1 < k and _all_ns(i, j + 1):
            j += 1
        if j > i:
            candidates.append((i, j))
    out: list[tuple[int, int]] = []
    for a, b in candidates:
        if any(a2 <= a and b <= b2 and (a2, b2) != (a, b) for a2, b2 in candidates):
            continue
        out.append((a, b))
    return out


def draw_rank_sig_panel(
    ax,
    ranks: np.ndarray,
    names: list[str],
    colors: dict[str, str],
    labels: dict[str, str],
    pairwise,
    friedman_stat: float,
    friedman_p: float,
    *,
    order: list[str] | None = None,
    mark: str = "rings",
    show_ylabel: bool = False,
    title: str | None = None,
    stats_loc: str = "left",
    lane_gap_scale: float = 1.0,
    lane_from: str = "left",
) -> None:
    """Draw one mean-rank bar panel with Holm lanes.

    ``mark``:
      - ``rings`` / ``stars``: significant pairwise partners (Fig.~4 style)
      - ``ns``: maximal contiguous non-significant cliques (Fig.~11 style)

    If ``order`` is None, bars are sorted easiest→hardest (lowest mean rank
    first). Otherwise ``order`` fixes the left→right treatment sequence.

    ``lane_from`` (sig modes only):
      - ``left``: lanes start at each bar and mark later (rightward) partners
      - ``right``: lanes start at each bar and mark earlier (leftward) partners,
        stacking from the rightmost bar upward
    """
    if mark not in ("rings", "stars", "ns"):
        raise ValueError(f"unknown mark={mark!r}")
    if lane_from not in ("left", "right"):
        raise ValueError(f"unknown lane_from={lane_from!r}")
    draw_mark = _draw_sig_ball if mark == "rings" else _draw_sig_asterisks

    name_to_i = {n: i for i, n in enumerate(names)}
    if order is None:
        order_idx = np.argsort(ranks)
        order = [names[i] for i in order_idx]
    else:
        order = list(order)
    ranks_ord = np.asarray([float(ranks[name_to_i[n]]) for n in order], dtype=float)
    x = np.arange(len(order))
    k = len(order)

    ax.bar(
        x,
        ranks_ord,
        width=0.82,
        color=[colors[t] for t in order],
        edgecolor="none",
        zorder=2,
    )

    y_max = float(np.max(ranks_ord))
    y_min_bar = float(np.min(ranks_ord))
    y_lane0 = 0.32 * y_min_bar
    lane_gap = 0.40 * y_min_bar * float(lane_gap_scale)

    if mark == "ns":
        ns_pairs = {
            frozenset((pr.a, pr.b))
            for pr in pairwise
            if not pr.significant_05
        }
        for lane_i, (i, j) in enumerate(_maximal_ns_cliques(order, ns_pairs)):
            y = y_lane0 + lane_i * lane_gap
            bar_cap = min(float(ranks_ord[t]) for t in range(i, j + 1)) - 0.08
            if y > bar_cap:
                y = max(0.12, bar_cap)
            ax.plot(
                [float(i), float(j)],
                [y, y],
                color="black",
                lw=1.15,
                zorder=5,
                solid_capstyle="round",
            )
            for t in range(i, j + 1):
                _draw_sig_ball(ax, float(t), y)
    else:
        sig_p = {
            frozenset((pr.a, pr.b)): float(pr.p_holm)
            for pr in pairwise
            if pr.significant_05
        }
        # Sources: left→right (exclude last) or right→left (exclude first).
        sources = range(k - 1) if lane_from == "left" else range(k - 1, 0, -1)
        lane_i = 0
        for i in sources:
            if lane_from == "left":
                partners = [
                    j
                    for j in range(i + 1, k)
                    if frozenset((order[i], order[j])) in sig_p
                ]
                x_end = float(partners[-1]) if partners else None
            else:
                partners = [
                    j
                    for j in range(i)  # leftward
                    if frozenset((order[i], order[j])) in sig_p
                ]
                x_end = float(min(partners)) if partners else None
            if not partners:
                continue
            y = y_lane0 + lane_i * lane_gap
            lane_i += 1
            ax.plot(
                [float(i), x_end],
                [y, y],
                color="black",
                lw=1.05,
                zorder=5,
                solid_capstyle="round",
            )
            _draw_sig_ball(ax, float(i), y)
            for j in partners:
                draw_mark(
                    ax,
                    float(j),
                    y,
                    sig_p[frozenset((order[i], order[j]))],
                )

    for xi, rnk, tgt in zip(x, ranks_ord, order):
        ax.text(
            xi,
            float(rnk) - 0.06,
            f"{float(rnk):.2f}",
            ha="center",
            va="top",
            color=_label_color_on(colors[tgt]),
            fontproperties=HELV_RANK_LAB,
            zorder=4,
        )

    style_square_box(ax, square=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[t] for t in order])
    for lab in ax.get_xticklabels():
        lab.set_fontproperties(HELV_TICK)
    for lab in ax.get_yticklabels():
        lab.set_fontproperties(HELV_TICK)
    if show_ylabel:
        ax.set_ylabel("Mean Friedman rank", fontproperties=HELV_YLAB)
    if title is not None:
        ax.set_title(title, fontproperties=HELV_BOLD, pad=8)
    ax.set_xlim(-0.55, k - 0.45)
    ax.set_ylim(0.0, y_max * 1.05)

    if stats_loc not in ("left", "right"):
        raise ValueError(f"unknown stats_loc={stats_loc!r}")
    ax.text(
        0.02 if stats_loc == "left" else 0.98,
        0.98,
        (
            rf"$\chi^2_{{\mathrm{{F}}}}={friedman_stat:.2f}$"
            + "\n"
            + rf"$p_{{\mathrm{{F}}}}={friedman_p:.3g}$"
        ),
        transform=ax.transAxes,
        ha="left" if stats_loc == "left" else "right",
        va="top",
        fontproperties=HELV_SUB,
        linespacing=1.15,
    )


def plot_rank_sig_lines(
    results_dir: Path,
    out_stem: Path,
    *,
    n: int = 100,
    mark: str = "rings",
) -> list[Path]:
    """Horizontal significance lanes per bar (left→right), easiest→hardest."""
    apply_paper_style(9)
    fig = plt.figure(figsize=(7.6, 2.8))
    gs = GridSpec(
        1,
        3,
        figure=fig,
        wspace=0.28,
        left=0.08,
        right=0.98,
        top=0.82,
        bottom=0.18,
    )

    for c, (mk, letter, title) in enumerate(METRICS):
        X, names = load_factor_matrix(results_dir, mk, n=n)
        report = friedman_wilcoxon_holm(X, names)
        ax = fig.add_subplot(gs[0, c])
        draw_rank_sig_panel(
            ax,
            report.ranks,
            report.names,
            TARGET_COLORS,
            TARGET_LABELS,
            report.pairwise,
            report.friedman_stat,
            report.friedman_p,
            order=None,
            mark=mark,
            show_ylabel=(c == 0),
            title=f"({letter}) {title}",
        )

    return save_figure(fig, out_stem)


def _nemenyi_cd(k: int, n_blocks: int, alpha: float = 0.05) -> float:
    if alpha != 0.05 or k not in NEMENYI_Q05:
        raise ValueError(f"Nemenyi q not tabulated for k={k}, alpha={alpha}")
    q = NEMENYI_Q05[k]
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n_blocks)))


def _draw_cd_diagram(
    ax,
    ranks: np.ndarray,
    names: list[str],
    cd: float,
    *,
    title: str,
) -> None:
    """Demšar CD diagram with maximal non-significant cliques under Nemenyi CD."""
    k = len(names)
    order = np.argsort(ranks)
    ranks_o = ranks[order]
    names_o = [names[i] for i in order]

    ax.set_axis_off()
    ax.set_xlim(0.75, k + 0.25)
    ax.set_ylim(-0.15, 1.45)
    ax.set_title(title, fontproperties=HELV_BOLD, pad=4)

    ax.plot([1, k], [1.05, 1.05], color="black", lw=1.0, clip_on=False)
    for r in range(1, k + 1):
        ax.plot([r, r], [1.01, 1.09], color="black", lw=0.9, clip_on=False)
        ax.text(r, 1.16, str(r), ha="center", va="bottom", fontproperties=HELV_TICK)

    cd_x0 = 1.0
    ax.plot([cd_x0, cd_x0 + cd], [1.38, 1.38], color="black", lw=1.5)
    ax.plot([cd_x0, cd_x0], [1.34, 1.42], color="black", lw=1.0)
    ax.plot([cd_x0 + cd, cd_x0 + cd], [1.34, 1.42], color="black", lw=1.0)
    ax.text(
        cd_x0 + 0.5 * cd,
        1.44,
        f"CD = {cd:.2f}",
        ha="center",
        va="bottom",
        fontproperties=HELV_SUB,
    )

    for i, (name, rnk) in enumerate(zip(names_o, ranks_o)):
        above = i % 2 == 0
        y_lab = 0.78 if above else 0.22
        ax.plot([rnk, rnk], [1.05, y_lab], color="0.25", lw=0.75, clip_on=False)
        ax.plot([rnk], [1.05], "o", color=TARGET_COLORS[name], ms=4.5, zorder=3)
        ax.text(
            rnk,
            y_lab + (0.04 if above else -0.04),
            TARGET_LABELS[name],
            ha="center",
            va="bottom" if above else "top",
            fontproperties=HELV_TICK,
        )

    # Maximal contiguous cliques: start at each unused index, extend while
    # ranks_o[j] - ranks_o[i] <= CD, then jump to j+1.
    y_levels = [0.92, 0.84, 0.76]
    clique_level = 0
    i = 0
    while i < k:
        j = i
        while j + 1 < k and (ranks_o[j + 1] - ranks_o[i]) <= cd + 1e-12:
            j += 1
        if j > i:
            yb = y_levels[min(clique_level, len(y_levels) - 1)]
            ax.plot(
                [ranks_o[i], ranks_o[j]],
                [yb, yb],
                color="black",
                lw=2.6,
                solid_capstyle="butt",
                clip_on=False,
            )
            clique_level += 1
            i = j + 1
        else:
            i += 1


def plot_cd_diagrams(
    results_dir: Path,
    out_stem: Path,
    *,
    n: int = 100,
) -> list[Path]:
    """Variant B: Demšar critical-difference diagrams (Nemenyi CD)."""
    apply_paper_style(9)
    fig = plt.figure(figsize=(7.6, 2.9))
    gs = GridSpec(
        1,
        3,
        figure=fig,
        wspace=0.22,
        left=0.04,
        right=0.98,
        top=0.78,
        bottom=0.08,
    )

    for c, (mk, letter, title) in enumerate(METRICS):
        X, names = load_factor_matrix(results_dir, mk, n=n)
        report = friedman_wilcoxon_holm(X, names)
        cd = _nemenyi_cd(len(names), X.shape[0], alpha=ALPHA)
        ax = fig.add_subplot(gs[0, c])
        _draw_cd_diagram(
            ax,
            report.ranks,
            report.names,
            cd,
            title=f"({letter}) {title}",
        )
        ax.text(
            0.0,
            -0.08,
            rf"$p_{{\mathrm{{F}}}}={report.friedman_p:.3g}$, "
            rf"$N={X.shape[0]}$ blocks",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontproperties=HELV_SUB,
        )

    fig.suptitle(
        "Factor difficulty (deployable solvers): Demsar CD (Nemenyi)",
        fontproperties=HELV_BOLD,
        y=0.98,
    )
    return save_figure(fig, out_stem)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--out-bars", type=Path, default=None)
    ap.add_argument("--out-lines", type=Path, default=None)
    ap.add_argument("--out-cd", type=Path, default=None)
    args = ap.parse_args()
    results_dir = args.results_dir
    if results_dir is None:
        results_dir = ROOT / "results" / f"main_n{args.n}"
    out_bars = args.out_bars or (
        FIGURE_DIR / f"factor_difficulty_rank_bars_n{args.n}_H2_tau50_sig05"
    )
    out_lines = args.out_lines or (
        FIGURE_DIR / f"factor_difficulty_rank_lines_n{args.n}_H2_tau50_sig05"
    )
    out_cd = args.out_cd or (
        FIGURE_DIR / f"factor_difficulty_cd_n{args.n}_H2_tau50_sig05"
    )

    # Print summary for the user
    for mk, letter, title in METRICS:
        X, names = load_factor_matrix(results_dir, mk, n=args.n)
        report = friedman_wilcoxon_holm(X, names)
        cd = _nemenyi_cd(len(names), X.shape[0])
        print(f"\n=== ({letter}) {title}  (N={X.shape[0]} blocks) ===", flush=True)
        print(
            f"Friedman χ²={report.friedman_stat:.3f}, p={report.friedman_p:.4g}; "
            f"Nemenyi CD={cd:.3f}",
            flush=True,
        )
        for name, rnk, mu in zip(report.names, report.ranks, report.means):
            print(f"  {name:4s}  mean_rank={rnk:.3f}  mean={mu:.4g}", flush=True)
        for pr in report.pairwise:
            print(
                f"  {pr.a} vs {pr.b}: p_holm={pr.p_holm:.4g} {_star(pr.p_holm)}",
                flush=True,
            )

    for p in plot_rank_bars(results_dir, out_bars, n=args.n):
        print(f"Wrote {p}", flush=True)
    for p in plot_rank_sig_lines(results_dir, out_lines, n=args.n, mark="ns"):
        print(f"Wrote {p}", flush=True)
    for p in plot_cd_diagrams(results_dir, out_cd, n=args.n):
        print(f"Wrote {p}", flush=True)


if __name__ == "__main__":
    main()
