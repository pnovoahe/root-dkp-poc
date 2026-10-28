#!/usr/bin/env python3
"""Literature comparison: (i) 3×3 relative-R bars; (ii) aggregate Friedman ranks.

(i) Faceted performance only (no ranks / Friedman / NS marks).
(ii) Mean Friedman ranks over all (W, ρ, seed) blocks of the facet grid,
    ordered best→worst, with Fig.~4-style Holm significance lanes on bars.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex, to_rgba
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.experiment.stats import friedman_wilcoxon_holm  # noqa: E402
from root_dkp_poc.viz.style import (  # noqa: E402
    OKABE_ITO,
    apply_paper_style,
    helvetica,
    save_figure,
)

W_LEVELS = (2, 6, 10)
RHO_LEVELS = (0.0, 1.0, 2.0)
N = 100
TAU = 50
TARGET = "comb"
# Default display seeds: independent eval (Stest). Override via --seeds.
SEEDS = tuple(range(52, 72))

# RQ3 legacy per-(method, W) lambda* (kept for reference / fallback only).
LAMBDA_STAR_RQ3: dict[tuple[str, int], float] = {
    ("myopic", 2): 2.0,
    ("myopic", 6): 3.0,
    ("myopic", 10): 3.0,
    ("sma", 2): 1.5,
    ("sma", 6): 3.0,
    ("sma", 10): 3.0,
    ("seasonal", 2): 1.0,
    ("seasonal", 6): 1.0,
    ("seasonal", 10): 2.0,
    ("holt", 2): 1.5,
    ("holt", 6): 1.5,
    ("holt", 10): 1.5,
}

# RQ4: one global lambda* per base method (loaded from selected.json when present).
LAMBDA_STAR_GLOBAL: dict[str, float] = {
    "myopic": 2.0,
    "sma": 1.5,
    "seasonal": 1.0,
    "holt": 1.5,
}

SOFT_GAMMA = 50.0
SCEN_K = 20
SCEN_A = 0.1


def _load_rq4_selected() -> None:
    """Prefer frozen RQ4 globals from results/rq4_cal/selected.json."""
    global LAMBDA_STAR_GLOBAL, SOFT_GAMMA, SCEN_K, SCEN_A
    path = ROOT / "results" / "rq4_cal" / "selected.json"
    if not path.is_file():
        return
    sel = json.loads(path.read_text())
    if sel.get("lambda_star"):
        LAMBDA_STAR_GLOBAL = {str(k): float(v) for k, v in sel["lambda_star"].items()}
    if sel.get("soft_gamma") is not None:
        SOFT_GAMMA = float(sel["soft_gamma"])
    if sel.get("scenario_K") is not None:
        SCEN_K = int(sel["scenario_K"])
    if sel.get("scenario_alpha") is not None:
        SCEN_A = float(sel["scenario_alpha"])


_load_rq4_selected()


def lambda_for(method: str, w: int | None = None) -> float:
    """RQ4 global lambda*; falls back to RQ3 per-W only if method absent."""
    if method in LAMBDA_STAR_GLOBAL:
        return float(LAMBDA_STAR_GLOBAL[method])
    if w is not None and (method, w) in LAMBDA_STAR_RQ3:
        return float(LAMBDA_STAR_RQ3[(method, w)])
    raise KeyError(method)

ARMS = (
    "tmo",
    "tmo_sm",
    "sma",
    "sma_sm",
    "seas",
    "seas_sm",
    "hw",
    "hw_sm",
    "seas_sp",
    "seas_mo",
    "seas_esc",
)
ARM_LABELS = {
    "tmo": "TMO",
    "tmo_sm": "TMO + SM",
    "sma": "SMA",
    "sma_sm": "SMA + SM",
    "seas": "SEASONAL",
    "seas_sm": "SEAS. + SM",
    "seas_sp": "SEAS. + SP",
    "seas_mo": "SEAS. + MO",
    "seas_esc": "SEAS. + ESC",
    "hw": "HW",
    "hw_sm": "HW + SM",
}


def _family_colors() -> dict[str, str]:
    tmo, sma, seas, hw = OKABE_ITO[5], OKABE_ITO[0], OKABE_ITO[2], OKABE_ITO[1]
    return {
        "tmo": to_hex(to_rgba(tmo, 0.45), keep_alpha=False),
        "tmo_sm": tmo,
        "sma": to_hex(to_rgba(sma, 0.45), keep_alpha=False),
        "sma_sm": sma,
        "seas": to_hex(to_rgba(seas, 0.45), keep_alpha=False),
        "seas_sm": seas,
        "seas_sp": OKABE_ITO[4],
        "seas_mo": OKABE_ITO[6],
        "seas_esc": OKABE_ITO[3],
        "hw": to_hex(to_rgba(hw, 0.45), keep_alpha=False),
        "hw_sm": hw,
    }


# Keep alpha in face colours for bars via rgba in plotting
def _bar_rgba(arm: str):
    tmo, sma, seas, hw = OKABE_ITO[5], OKABE_ITO[0], OKABE_ITO[2], OKABE_ITO[1]
    table = {
        "tmo": to_rgba(tmo, 0.45),
        "tmo_sm": to_rgba(tmo, 1.0),
        "sma": to_rgba(sma, 0.45),
        "sma_sm": to_rgba(sma, 1.0),
        "seas": to_rgba(seas, 0.45),
        "seas_sm": to_rgba(seas, 1.0),
        "seas_sp": to_rgba(OKABE_ITO[4], 1.0),
        "seas_mo": to_rgba(OKABE_ITO[6], 1.0),
        "seas_esc": to_rgba(OKABE_ITO[3], 1.0),
        "hw": to_rgba(hw, 0.45),
        "hw_sm": to_rgba(hw, 1.0),
    }
    return table[arm]


COLORS_HEX = _family_colors()

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"
HELV_TICK = helvetica(8)
HELV_TICK_BOLD = helvetica(8, weight="bold")
HELV_LABEL = helvetica(10)
HELV_TITLE = helvetica(11, weight="bold")
HELV_RHO = helvetica(10.5, weight="bold")
NEW_ARMS = frozenset({"seas_sp", "seas_mo", "seas_esc"})
HELV_RANK_LAB = helvetica(8)
HELV_YLAB = helvetica(9)
HELV_SUB = helvetica(7.5)
HELV_BOLD = helvetica(10, weight="bold")
# Larger type for the aggregate-rank panel
HELV_RANK_TICK = helvetica(9)
HELV_RANK_TICK_BOLD = helvetica(9, weight="bold")
HELV_RANK_VAL = helvetica(9.5)
HELV_RANK_YLAB = helvetica(10.5)
HELV_RANK_TITLE = helvetica(11.5, weight="bold")
HELV_RANK_SUB = helvetica(8.5)


def _mean_fa(path: Path) -> float:
    return float(json.loads(path.read_text())["mean_fa"])


def _find_sm_frag(
    method: str, w: int, rho: float, sm_dirs: list[Path]
) -> Path | None:
    lam = lambda_for(method, w)
    if lam <= 0:
        return None
    stem = f"n{N}_H{w}_tau{TAU}_{TARGET}_sig{rho:g}_P4_m{lam:g}"
    for base in sm_dirs:
        frag = base / stem / "fragments"
        # Accept directory if any requested seed exists (Stest may be partial).
        if any((frag / f"seed{s}_{method}.json").is_file() for s in SEEDS) or (
            frag.is_dir() and any(frag.glob(f"seed*_{method}.json"))
        ):
            return frag
    return None


def _path_for_arm(
    arm: str,
    w: int,
    rho: float,
    seed: int,
    main_dir: Path,
    lit_dir: Path,
    sm_dirs: list[Path],
) -> Path | None:
    main_frag = main_dir / f"n{N}_H{w}_tau{TAU}_{TARGET}_sig{rho:g}_P4" / "fragments"
    if arm == "tmo":
        return main_frag / f"seed{seed}_myopic.json"
    if arm == "sma":
        return main_frag / f"seed{seed}_sma.json"
    if arm == "seas":
        return main_frag / f"seed{seed}_seasonal.json"
    if arm == "hw":
        return main_frag / f"seed{seed}_holt.json"
    method = {
        "tmo_sm": "myopic",
        "sma_sm": "sma",
        "seas_sm": "seasonal",
        "hw_sm": "holt",
    }.get(arm)
    if method is not None:
        frag = _find_sm_frag(method, w, rho, sm_dirs)
        return None if frag is None else frag / f"seed{seed}_{method}.json"
    if arm == "seas_sp":
        stem = (
            f"n{N}_H{w}_tau{TAU}_{TARGET}_sig{rho:g}_P4"
            f"_fmsoft_penalty_g{SOFT_GAMMA:g}"
        )
        return lit_dir / stem / "fragments" / f"seed{seed}_seasonal.json"
    if arm == "seas_mo":
        stem = f"n{N}_H{w}_tau{TAU}_{TARGET}_sig{rho:g}_P4_fmbiobj"
        return lit_dir / stem / "fragments" / f"seed{seed}_seasonal.json"
    if arm == "seas_esc":
        stem = (
            f"n{N}_H{w}_tau{TAU}_{TARGET}_sig{rho:g}_P4"
            f"_fmscenario_K{SCEN_K}_a{SCEN_A:g}"
        )
        return lit_dir / stem / "fragments" / f"seed{seed}_seasonal.json"
    return None


def load_ratio_matrix(
    w: int,
    rho: float,
    main_dir: Path,
    lit_dir: Path,
    sm_dirs: list[Path],
) -> np.ndarray:
    """(n_seeds, n_arms) paired ratios."""
    exact_frag = (
        main_dir / f"n{N}_H{w}_tau{TAU}_{TARGET}_sig{rho:g}_P4" / "fragments"
    )
    rows: list[list[float]] = []
    for seed in SEEDS:
        exact_p = exact_frag / f"seed{seed}_exact.json"
        if not exact_p.is_file():
            continue
        r_ex = _mean_fa(exact_p)
        if r_ex <= 0:
            continue
        row: list[float] = []
        ok = True
        for arm in ARMS:
            p = _path_for_arm(arm, w, rho, seed, main_dir, lit_dir, sm_dirs)
            if p is None or not p.is_file():
                ok = False
                break
            row.append(_mean_fa(p) / r_ex)
        if ok:
            rows.append(row)
    return np.asarray(rows, dtype=float) if rows else np.zeros((0, len(ARMS)))


def load_all_blocks(
    main_dir: Path, lit_dir: Path, sm_dirs: list[Path]
) -> np.ndarray:
    """Stack all (W, ρ, seed) blocks → shape (n_blocks, n_arms)."""
    blocks: list[np.ndarray] = []
    for w in W_LEVELS:
        for rho in RHO_LEVELS:
            mat = load_ratio_matrix(w, rho, main_dir, lit_dir, sm_dirs)
            if mat.shape[0]:
                blocks.append(mat)
    if not blocks:
        return np.zeros((0, len(ARMS)))
    return np.vstack(blocks)


def _star(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def _draw_sig_ball(ax, x: float, y: float, p: float | None = None, *, zorder: int = 6) -> None:
    ms = 5.0
    ax.plot(x, y, "o", color="black", ms=ms, zorder=zorder, markeredgewidth=0)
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


def _label_color_on_rgba(rgba) -> str:
    """Pick black/white text for contrast against the *drawn* bar face.

    Bars use translucent RGBA over white; luminance must be computed after
    compositing onto white, otherwise pale TMO/SMA/... bars keep a dark
    pigment RGB and incorrectly get white labels.
    """
    r, g, b = float(rgba[0]), float(rgba[1]), float(rgba[2])
    a = float(rgba[3]) if len(rgba) > 3 else 1.0
    r = a * r + (1.0 - a) * 1.0
    g = a * g + (1.0 - a) * 1.0
    b = a * b + (1.0 - a) * 1.0
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.55 else "black"


# ---------------------------------------------------------------------------
# (i) Performance facets
# ---------------------------------------------------------------------------


def plot_performance_facets(
    main_dir: Path, lit_dir: Path, sm_dirs: list[Path], out_stem: Path
) -> list[Path]:
    apply_paper_style(9)
    n_r, n_w = len(RHO_LEVELS), len(W_LEVELS)
    # Wider than tall panels (not square) to keep a compact figure height.
    left, right, bottom, top = 0.11, 0.91, 0.16, 0.93
    hspace = 0.10
    wspace = 0.05
    panel_w, panel_h = 2.35, 1.72
    fig_w = panel_w * (n_w + (n_w - 1) * wspace) / (right - left)
    fig_h = panel_h * (n_r + (n_r - 1) * hspace) / (top - bottom)
    fig, axes = plt.subplots(
        n_r,
        n_w,
        figsize=(fig_w, fig_h),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    fig.subplots_adjust(
        wspace=wspace,
        hspace=hspace,
        left=left,
        right=right,
        top=top,
        bottom=bottom,
    )
    n_arms = len(ARMS)
    x = np.arange(n_arms, dtype=float)

    for ri, rho in enumerate(RHO_LEVELS):
        for wi, w in enumerate(W_LEVELS):
            ax = axes[ri, wi]
            mat = load_ratio_matrix(w, rho, main_dir, lit_dir, sm_dirs)
            print(f"perf W={w} ρ={rho:g}: seeds={mat.shape[0]}", flush=True)
            if mat.shape[0] < 2:
                ax.set_axis_off()
                continue
            means = mat.mean(axis=0)
            se = stats.sem(mat, axis=0)
            hw = stats.t.ppf(0.975, df=mat.shape[0] - 1) * se
            ax.bar(
                x,
                means,
                width=0.78,
                color=[_bar_rgba(a) for a in ARMS],
                edgecolor="none",
                yerr=hw,
                capsize=1.6,
                error_kw={"elinewidth": 0.7, "ecolor": "0.2"},
                zorder=2,
            )
            ax.set_ylim(0.0, 1.05)
            ax.set_xlim(-0.42, n_arms - 0.58)
            ax.margins(x=0.0)
            ax.set_xticks(x)
            show_x = ri == n_r - 1
            if show_x:
                ax.set_xticklabels([ARM_LABELS[a] for a in ARMS])
                ax.tick_params(axis="x", labelrotation=90, labelsize=8, pad=1, labelbottom=True)
                for lab, arm in zip(ax.get_xticklabels(), ARMS):
                    lab.set_fontproperties(
                        HELV_TICK_BOLD if arm in NEW_ARMS else HELV_TICK
                    )
                    lab.set_rotation(90)
                    lab.set_ha("center")
                    lab.set_va("top")
            else:
                ax.set_xticklabels([])
                ax.tick_params(axis="x", labelbottom=False, length=2)
            ax.tick_params(axis="y", labelsize=8, labelleft=(wi == 0))
            for lab in ax.get_yticklabels():
                lab.set_fontproperties(HELV_TICK)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if wi == 0:
                ax.set_ylabel(
                    r"mean $r=\overline{R}_{\mathrm{strict}}"
                    r"/\overline{R}_{\mathrm{strict}}^{\mathrm{EXACT}}$",
                    fontproperties=HELV_LABEL,
                )
            else:
                ax.set_ylabel("")
            if ri == 0:
                ax.set_title(f"W = {w}", fontproperties=HELV_TITLE, pad=3)
            if wi == n_w - 1:
                ax.text(
                    1.05,
                    0.5,
                    f"ρ = {rho:g}",
                    transform=ax.transAxes,
                    ha="left",
                    va="center",
                    rotation=90,
                    fontproperties=HELV_RHO,
                    clip_on=False,
                    fontweight="bold",
                )

    return save_figure(fig, out_stem)


# ---------------------------------------------------------------------------
# (ii) Aggregate Friedman ranks
# ---------------------------------------------------------------------------


def _maximal_ns_cliques(order: list[str], ns_pairs: set[frozenset[str]]) -> list[tuple[int, int]]:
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


def plot_aggregate_ranks(
    main_dir: Path,
    lit_dir: Path,
    sm_dirs: list[Path],
    out_stem: Path,
    *,
    mark: str = "sig",
) -> list[Path]:
    """``mark='sig'``: Fig.~4-style significant pairs; ``mark='ns'``: NS cliques."""
    if mark not in ("sig", "ns"):
        raise ValueError(f"unknown mark={mark!r}")

    apply_paper_style(9)
    X = load_all_blocks(main_dir, lit_dir, sm_dirs)
    print(f"rank[{mark}] blocks={X.shape[0]} arms={X.shape[1]}", flush=True)
    if X.shape[0] < 3:
        raise RuntimeError("Not enough blocks for Friedman ranks")

    names = list(ARMS)
    report = friedman_wilcoxon_holm(X, names)

    # Best (lowest mean rank) on the left
    order_idx = np.argsort(report.ranks)
    order = [names[i] for i in order_idx]
    ranks_ord = report.ranks[order_idx]
    x = np.arange(len(order), dtype=float)
    k = len(order)

    fig, ax = plt.subplots(figsize=(7.0, 3.85))
    fig.subplots_adjust(left=0.11, right=0.99, top=0.86, bottom=0.28)

    face = [_bar_rgba(a) for a in order]
    ax.bar(x, ranks_ord, width=0.82, color=face, edgecolor="none", zorder=2)

    y_min_bar = float(np.min(ranks_ord))
    y_max = float(np.max(ranks_ord))
    y_lane0 = 0.28 * y_min_bar
    lane_gap = 0.36 * y_min_bar

    if mark == "sig":
        sig_p = {
            frozenset((pr.a, pr.b)): float(pr.p_holm)
            for pr in report.pairwise
            if pr.significant_05
        }
        lane_i = 0
        for i in range(k - 1):
            partners = [
                j
                for j in range(i + 1, k)
                if frozenset((order[i], order[j])) in sig_p
            ]
            if not partners:
                continue
            y = y_lane0 + lane_i * lane_gap
            bar_cap = min(float(ranks_ord[i]), float(ranks_ord[partners[-1]])) - 0.08
            if y > bar_cap:
                y = max(0.12, bar_cap)
            lane_i += 1
            ax.plot(
                [float(i), float(partners[-1])],
                [y, y],
                color="black",
                lw=1.05,
                zorder=5,
                solid_capstyle="round",
            )
            _draw_sig_ball(ax, float(i), y)
            for j in partners:
                _draw_sig_ball(ax, float(j), y, sig_p[frozenset((order[i], order[j]))])
    else:
        ns_pairs = {
            frozenset((pr.a, pr.b))
            for pr in report.pairwise
            if not pr.significant_05
        }
        cliques = _maximal_ns_cliques(order, ns_pairs)
        print(f"rank[ns] cliques={cliques}", flush=True)
        for lane_i, (i, j) in enumerate(cliques):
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

    for xi, rnk, arm in zip(x, ranks_ord, order):
        ax.text(
            xi,
            float(rnk) - 0.38,
            f"{float(rnk):.2f}",
            ha="center",
            va="top",
            color=_label_color_on_rgba(_bar_rgba(arm)),
            fontproperties=HELV_RANK_VAL,
            zorder=4,
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xticks(x)
    ax.set_xticklabels([ARM_LABELS[a] for a in order])
    ax.tick_params(axis="x", labelrotation=90, pad=2, labelsize=9)
    for lab, arm in zip(ax.get_xticklabels(), order):
        lab.set_fontproperties(
            HELV_RANK_TICK_BOLD if arm in NEW_ARMS else HELV_RANK_TICK
        )
        lab.set_rotation(90)
        lab.set_ha("center")
        lab.set_va("top")
    for lab in ax.get_yticklabels():
        lab.set_fontproperties(HELV_RANK_TICK)
    ax.set_ylabel("Mean Friedman rank", fontproperties=HELV_RANK_YLAB)
    ax.set_xlim(-0.55, k - 0.45)
    ax.set_ylim(0.0, y_max * 1.08)
    ax.set_title(
        r"Aggregate ranks over $W\times\rho$ cells ($\Phi_{\mathrm{comb}}$)",
        fontproperties=HELV_RANK_TITLE,
        pad=8,
    )
    ax.text(
        0.02,
        0.98,
        (
            rf"$\chi^2_{{\mathrm{{F}}}}={report.friedman_stat:.2f}$"
            + "\n"
            + rf"$p_{{\mathrm{{F}}}}={report.friedman_p:.3g}$"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontproperties=HELV_RANK_SUB,
        linespacing=1.15,
    )

    return save_figure(fig, out_stem)


def main() -> None:
    global SEEDS
    p = argparse.ArgumentParser()
    p.add_argument("--main-dir", type=Path, default=ROOT / "results" / "rq4_test" / "main")
    p.add_argument(
        "--lit-dir", type=Path, default=ROOT / "results" / "rq4_test" / "literature"
    )
    p.add_argument("--sm-dirs", type=str, default="")
    p.add_argument(
        "--seeds",
        type=str,
        default="stest",
        help="stest (52-71), scal (42-51), legacy (42-61), or lo,hi",
    )
    p.add_argument(
        "--out-bars",
        type=Path,
        default=ROOT.parent / "paper-elsevier" / "figures" / "literature_wr_bars_n100_comb",
    )
    p.add_argument(
        "--out-ranks",
        type=Path,
        default=ROOT.parent / "paper-elsevier" / "figures" / "literature_wr_ranks_n100_comb",
    )
    p.add_argument("--bars-only", action="store_true")
    p.add_argument("--ranks-only", action="store_true")
    args = p.parse_args()
    if args.seeds == "stest":
        SEEDS = tuple(range(52, 72))
    elif args.seeds == "scal":
        SEEDS = tuple(range(42, 52))
    elif args.seeds == "legacy":
        SEEDS = tuple(range(42, 62))
    else:
        lo, hi = (int(x) for x in args.seeds.split(","))
        SEEDS = tuple(range(lo, hi + 1))
    sm_dirs = [
        Path(s.strip()) for s in (args.sm_dirs or "").split(",") if s.strip()
    ]
    if not sm_dirs:
        sm_dirs = [
            ROOT / "results" / "rq4_test" / "margin",
            ROOT / "results" / "rq4_cal" / "margin",
            ROOT / "results" / "margin_n100",
            ROOT / "results" / "literature_sm_n100",
            ROOT / "results" / "literature_sm_fill",
            ROOT / "results" / "heldout_n100" / "margin",
        ]
    # Prefer rq4_test when present; fall back to legacy dirs for partial runs.
    if not args.main_dir.is_dir():
        args.main_dir = ROOT / "results" / "main_n100"
    if not args.lit_dir.is_dir():
        args.lit_dir = ROOT / "results" / "literature_n100"
    if not args.ranks_only:
        for path in plot_performance_facets(
            args.main_dir, args.lit_dir, sm_dirs, args.out_bars
        ):
            print(path)
    if not args.bars_only:
        for path in plot_aggregate_ranks(
            args.main_dir, args.lit_dir, sm_dirs, args.out_ranks, mark="ns"
        ):
            print(path)


if __name__ == "__main__":
    main()
