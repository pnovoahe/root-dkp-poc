#!/usr/bin/env python3
"""2×4 λ×W: relative R̄_strict heatmaps + SM vs no-SM % gap bars.

Top row: mean_fa / mean_fa_EXACT under Φ_comb, ρ=0.5, n=100
         (Fig. 7 Okabe–Ito stops reversed: blue → yellow).
Bottom row: Δ_rel % bar charts (best λ>0 vs λ=0), styled like relative-gap figs.
λ=0 cells reuse main_n100; λ>0 from margin_n100. EXACT always from main_n100.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Ellipse
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.viz.style import (  # noqa: E402
    METHOD_COLORS,
    METHOD_LABELS,
    OKABE_ITO,
    apply_paper_style,
    helvetica,
    save_figure,
)

METHODS = ("myopic", "sma", "seasonal", "holt")
W_LEVELS = (2, 4, 6, 8, 10)
LAM_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
N = 100
TAU = 50
TARGET = "comb"
RHO = 0.5
SEEDS = tuple(range(42, 62))

# Same two Okabe–Ito stops as Fig. 7: low → sky blue, high → yellow
CMAP = LinearSegmentedColormap.from_list(
    "okabe_sky_yellow",
    [OKABE_ITO[1], OKABE_ITO[3]],  # #56B4E9 → #F0E442
)

HELV_TICK = helvetica(8.5)
HELV_LABEL = helvetica(9.5)
HELV_TITLE = helvetica(10.5, weight="bold")
HELV_CBAR = helvetica(8)
HELV_CELL = helvetica(7.5)
HELV_PCT = helvetica(7)

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"


def _cell_dir(base: Path, w: int, lam: float) -> Path:
    stem = f"n{N}_H{w}_tau{TAU}_{TARGET}_sig{RHO:g}_P4"
    if lam > 0:
        stem = f"{stem}_m{lam:g}"
    return base / stem / "fragments"


def _load_mean_fa(frag: Path, method: str, seed: int) -> float:
    path = frag / f"seed{seed}_{method}.json"
    if not path.is_file():
        return float("nan")
    data = json.loads(path.read_text())
    return float(data["mean_fa"])


def _load_exact(main_dir: Path, w: int, seed: int) -> float:
    path = (
        main_dir
        / f"n{N}_H{w}_tau{TAU}_{TARGET}_sig{RHO:g}_P4"
        / "fragments"
        / f"seed{seed}_exact.json"
    )
    if not path.is_file():
        return float("nan")
    return float(json.loads(path.read_text())["mean_fa"])


def _ratio_for_cell(
    main_dir: Path,
    margin_dir: Path,
    method: str,
    w: int,
    lam: float,
    seed: int,
) -> float:
    if lam <= 0:
        frag = _cell_dir(main_dir, w, 0.0)
        if not (frag / f"seed{seed}_{method}.json").is_file():
            frag = _cell_dir(margin_dir, w, 0.0)
    else:
        frag = _cell_dir(margin_dir, w, lam)
    r = _load_mean_fa(frag, method, seed)
    r_ex = _load_exact(main_dir, w, seed)
    if not (np.isfinite(r) and np.isfinite(r_ex)) or r_ex <= 0:
        return float("nan")
    return r / r_ex


def collect_ratios(main_dir: Path, margin_dir: Path) -> dict[str, np.ndarray]:
    """method -> matrix (n_λ, n_W) of mean relative R̄_strict."""
    out: dict[str, np.ndarray] = {}
    for method in METHODS:
        mat = np.full((len(LAM_LEVELS), len(W_LEVELS)), np.nan)
        for wi, w in enumerate(W_LEVELS):
            for li, lam in enumerate(LAM_LEVELS):
                vals = [
                    _ratio_for_cell(main_dir, margin_dir, method, w, lam, s)
                    for s in SEEDS
                ]
                vals = [v for v in vals if np.isfinite(v)]
                if vals:
                    mat[li, wi] = float(np.mean(vals))
        out[method] = mat
        print(
            f"{METHOD_LABELS[method]} ratios: "
            f"finite={np.isfinite(mat).sum()}/{mat.size}",
            flush=True,
        )
    return out


def _holm_adjust(pvals: list[float]) -> list[float]:
    """Holm step-down; input may contain NaN (passed through)."""
    out = [float("nan")] * len(pvals)
    order = sorted(
        (i for i, p in enumerate(pvals) if np.isfinite(p)),
        key=lambda i: pvals[i],
    )
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * float(pvals[i]))
        out[i] = min(1.0, running)
    return out


def collect_sig_vs_baseline(
    main_dir: Path, margin_dir: Path, *, alpha: float = 0.05
) -> dict[str, np.ndarray]:
    """method -> bool matrix (n_λ, n_W): True if λ>0 differs from λ=0.

    Per column W: paired Wilcoxon on seed ratios for each λ>0 vs λ=0, then
    Holm adjustment over the six positive margins in that column.
    """
    out: dict[str, np.ndarray] = {}
    for method in METHODS:
        sig = np.zeros((len(LAM_LEVELS), len(W_LEVELS)), dtype=bool)
        n_sig = 0
        for wi, w in enumerate(W_LEVELS):
            r0 = np.asarray(
                [
                    _ratio_for_cell(main_dir, margin_dir, method, w, 0.0, s)
                    for s in SEEDS
                ],
                dtype=float,
            )
            raw_p: list[float] = []
            for lam in LAM_LEVELS[1:]:
                r_lam = np.asarray(
                    [
                        _ratio_for_cell(main_dir, margin_dir, method, w, lam, s)
                        for s in SEEDS
                    ],
                    dtype=float,
                )
                mask = np.isfinite(r0) & np.isfinite(r_lam)
                diff = r_lam[mask] - r0[mask]
                if len(diff) < 2:
                    raw_p.append(float("nan"))
                elif np.allclose(diff, 0.0):
                    raw_p.append(1.0)
                else:
                    raw_p.append(
                        float(
                            stats.wilcoxon(
                                r0[mask], r_lam[mask], zero_method="wilcox"
                            ).pvalue
                        )
                    )
            adj = _holm_adjust(raw_p)
            for j, p_h in enumerate(adj):
                if np.isfinite(p_h) and p_h < alpha:
                    sig[j + 1, wi] = True
                    n_sig += 1
        out[method] = sig
        print(
            f"{METHOD_LABELS[method]} sig vs λ=0 (Holm α={alpha:g}): "
            f"{n_sig} tiles",
            flush=True,
        )
    return out


def collect_gaps(
    main_dir: Path,
    margin_dir: Path,
    ratios: dict[str, np.ndarray],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per (method, W): mean % gap ± 95% Student-t half-width.

    λ* is chosen from the seed-averaged ratio grid (argmax over λ>0), matching
    the black frames on the heatmaps when the best cell has λ>0. Per-seed gaps
    use that fixed λ*: 100 · (r(λ*) − r(0)) / r(0).
    """
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for method in METHODS:
        mat = ratios[method]
        means = np.full(len(W_LEVELS), np.nan)
        halfs = np.full(len(W_LEVELS), np.nan)
        for wi, w in enumerate(W_LEVELS):
            r_sm = mat[1:, wi]
            if not np.any(np.isfinite(r_sm)):
                continue
            li_star = 1 + int(np.nanargmax(r_sm))
            lam_star = LAM_LEVELS[li_star]
            seed_gaps: list[float] = []
            for seed in SEEDS:
                r0 = _ratio_for_cell(main_dir, margin_dir, method, w, 0.0, seed)
                r_star = _ratio_for_cell(
                    main_dir, margin_dir, method, w, lam_star, seed
                )
                if (
                    np.isfinite(r0)
                    and np.isfinite(r_star)
                    and r0 > 0
                ):
                    seed_gaps.append(100.0 * (r_star - r0) / r0)
            if not seed_gaps:
                continue
            arr = np.asarray(seed_gaps, dtype=float)
            means[wi] = float(np.mean(arr))
            if len(arr) >= 2:
                se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
                halfs[wi] = float(stats.t.ppf(0.975, len(arr) - 1) * se)
            else:
                halfs[wi] = 0.0
        out[method] = (means, halfs)
        print(
            f"{METHOD_LABELS[method]} gaps % (95% CI): "
            + " ".join(
                f"W={w}:{m:+.1f}±{h:.1f}" if np.isfinite(m) else f"W={w}:—"
                for w, m, h in zip(W_LEVELS, means, halfs)
            ),
            flush=True,
        )
    return out


def _fmt_pct(pct: float) -> str:
    if not np.isfinite(pct):
        return "—"
    if abs(pct) < 1.0:
        return f"{pct:.2f}%"
    if abs(pct) < 10.0:
        return f"{pct:.1f}%"
    return f"{pct:.0f}%"


def _draw_sig_nonsig_separators(
    ax,
    mat: np.ndarray,
    sig: np.ndarray,
) -> None:
    """Vermillion contour isolating the significant region (incl. plot perimeter).

    For each significant tile, stroke any side that touches a non-significant
    neighbour or the outer plot border. Drawn above optimum black frames.
    """
    n_r, n_w = mat.shape
    s = np.asarray(sig, dtype=bool) & np.isfinite(mat)

    def _seg(x0: float, y0: float, x1: float, y1: float) -> None:
        ax.plot(
            [x0, x1],
            [y0, y1],
            color="black",
            linewidth=1.6,
            solid_capstyle="butt",
            zorder=5,
            clip_on=False,
        )

    def _is_sig(ri: int, wi: int) -> bool:
        if ri < 0 or ri >= n_r or wi < 0 or wi >= n_w:
            return False
        return bool(s[ri, wi])

    for ri in range(n_r):
        for wi in range(n_w):
            if not s[ri, wi]:
                continue
            x0, x1 = wi - 0.5, wi + 0.5
            y0, y1 = ri - 0.5, ri + 0.5
            # Bottom: plot border or non-sig neighbour
            if ri == 0 or not _is_sig(ri - 1, wi):
                _seg(x0, y0, x1, y0)
            # Top
            if ri == n_r - 1 or not _is_sig(ri + 1, wi):
                _seg(x0, y1, x1, y1)
            # Left
            if wi == 0 or not _is_sig(ri, wi - 1):
                _seg(x0, y0, x0, y1)
            # Right
            if wi == n_w - 1 or not _is_sig(ri, wi + 1):
                _seg(x1, y0, x1, y1)


def _draw_matrix(
    ax,
    mat: np.ndarray,
    *,
    sig: np.ndarray | None = None,
    vmin: float,
    vmax: float,
    fmt: str,
) -> object:
    # aspect="auto" + set_box_aspect(1) → square axes even if grid is 7×5
    im = ax.imshow(
        mat,
        origin="lower",
        aspect="auto",
        cmap=CMAP,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    missing = np.isnan(mat)
    if missing.any():
        overlay = np.ma.masked_where(~missing, np.ones_like(mat))
        ax.imshow(
            overlay,
            origin="lower",
            aspect="auto",
            cmap=ListedColormap(["#e8e8e8"]),
            vmin=0,
            vmax=1,
            interpolation="nearest",
            zorder=2,
        )
    for ri in range(mat.shape[0]):
        for wi in range(mat.shape[1]):
            val = mat[ri, wi]
            if not np.isfinite(val):
                continue
            # Both stops are light; keep dark labels throughout
            txt_color = "black"
            # Bold only for λ>0 tiles significantly different from λ=0
            is_sig = bool(sig is not None and sig[ri, wi] and ri > 0)
            fp = helvetica(7.5, weight="bold") if is_sig else HELV_CELL
            ax.text(
                wi,
                ri,
                format(val, fmt),
                ha="center",
                va="center",
                color=txt_color,
                fontproperties=fp,
                zorder=3,
            )

    # Black contour isolating the significant region
    if sig is not None:
        _draw_sig_nonsig_separators(ax, mat, sig)
    # Black oval inside the best-λ tile of each W column
    for wi in range(mat.shape[1]):
        col = mat[:, wi]
        if not np.any(np.isfinite(col)):
            continue
        ri_best = int(np.nanargmax(col))
        ax.add_patch(
            Ellipse(
                (wi, ri_best),
                width=0.82,
                height=0.82,
                fill=False,
                edgecolor="black",
                linewidth=1.5,
                zorder=6,
            )
        )
    return im


def _draw_gap_bars(
    ax, means: np.ndarray, halfs: np.ndarray, *, color: str
) -> None:
    x = np.arange(len(W_LEVELS), dtype=float)
    finite = np.isfinite(means)
    if not finite.any():
        y_lo, y_hi = 0.0, 1.0
    else:
        tops = means[finite] + np.nan_to_num(halfs[finite], nan=0.0)
        bots = means[finite] - np.nan_to_num(halfs[finite], nan=0.0)
        y_hi = float(np.max(tops))
        y_lo = float(np.min(bots))
        if y_lo >= 0.0:
            y_lo = 0.0
        if y_hi <= 0.0:
            y_hi = max(1.0, abs(y_lo) * 0.1)
    span = max(y_hi - y_lo, 1.0)
    pad = 0.32 * span
    y_lo_lim = y_lo - (pad if y_lo < 0 else 0.0)
    y_hi_lim = y_hi + pad
    ax.set_ylim(y_lo_lim, y_hi_lim)

    plot = np.nan_to_num(means, nan=0.0)
    err = np.nan_to_num(halfs, nan=0.0)
    ax.bar(
        x,
        plot,
        width=0.72,
        color=color,
        edgecolor="none",
        linewidth=0,
        zorder=2,
    )
    ax.errorbar(
        x,
        plot,
        yerr=err,
        fmt="none",
        ecolor="black",
        elinewidth=0.9,
        capsize=2.5,
        capthick=0.9,
        zorder=3,
    )
    ax.axhline(0.0, color="black", linewidth=0.8, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([str(w) for w in W_LEVELS])
    ax.set_xlim(-0.55, len(W_LEVELS) - 0.45)

    y0, y1 = ax.get_ylim()
    y_span = y1 - y0
    for xi, val, half in zip(x, means, halfs):
        if not np.isfinite(val):
            continue
        txt = _fmt_pct(float(val))
        tip = val + (half if np.isfinite(half) else 0.0)
        if val >= 0:
            y_txt = tip + 0.04 * y_span
            va = "bottom"
        else:
            y_txt = tip - 0.04 * y_span
            va = "top"
        ax.text(
            xi,
            y_txt,
            txt,
            ha="center",
            va=va,
            color="black",
            fontproperties=HELV_PCT,
            zorder=4,
        )

    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_edgecolor("black")
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(direction="out", length=3, width=0.8, colors="black")
    ax.set_box_aspect(1)


def plot_heatmaps(
    main_dir: Path, margin_dir: Path, out_stem: Path
) -> list[Path]:
    ratios = collect_ratios(main_dir, margin_dir)
    sig = collect_sig_vs_baseline(main_dir, margin_dir)
    gaps = collect_gaps(main_dir, margin_dir, ratios)

    apply_paper_style(9)
    # Size figure so each GridSpec cell is square (same recipe as fig. 5).
    n_rows, n_cols = 2, 4
    fig_w = 8.6
    spacing = 0.18
    left, right, bottom, top = 0.08, 0.99, 0.08, 0.80
    denom_c = n_cols + (n_cols - 1) * spacing
    denom_r = n_rows + (n_rows - 1) * spacing
    fig_h = fig_w * (right - left) / (top - bottom) * denom_r / denom_c
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        n_rows,
        n_cols,
        left=left,
        right=right,
        top=top,
        bottom=bottom,
        wspace=spacing,
        hspace=spacing + 0.10,
        width_ratios=[1.0] * n_cols,
        height_ratios=[1.0] * n_rows,
    )
    axes = np.empty((n_rows, n_cols), dtype=object)
    for r in range(n_rows):
        for c in range(n_cols):
            axes[r, c] = fig.add_subplot(gs[r, c])
    letters_top = ("a", "b", "c", "d")
    letters_bot = ("e", "f", "g", "h")

    vmin_r, vmax_r = 0.0, 1.0
    im_top = None
    for col, method in enumerate(METHODS):
        ax = axes[0, col]
        im_top = _draw_matrix(
            ax,
            ratios[method],
            sig=sig[method],
            vmin=vmin_r,
            vmax=vmax_r,
            fmt=".2f",
        )
        ax.set_xticks(np.arange(len(W_LEVELS)))
        ax.set_xticklabels([str(w) for w in W_LEVELS])
        ax.set_yticks(np.arange(len(LAM_LEVELS)))
        ax.set_yticklabels([f"{lam:.1f}" for lam in LAM_LEVELS])
        ax.set_title(
            f"({letters_top[col]}) {METHOD_LABELS[method]}",
            fontproperties=HELV_TITLE,
            pad=6,
        )
        ax.tick_params(direction="out", length=3, width=0.8, colors="black")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_box_aspect(1)
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_fontproperties(HELV_TICK)
        if col == 0:
            ax.set_ylabel(r"Safety margin $\lambda$", fontproperties=HELV_LABEL)

    for col, method in enumerate(METHODS):
        ax = axes[1, col]
        means, halfs = gaps[method]
        _draw_gap_bars(ax, means, halfs, color=METHOD_COLORS[method])
        ax.set_title(
            f"({letters_bot[col]}) {METHOD_LABELS[method]}",
            fontproperties=HELV_TITLE,
            pad=6,
        )
        ax.set_xlabel(r"$W$", fontproperties=HELV_LABEL)
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_fontproperties(HELV_TICK)
        if col == 0:
            ax.set_ylabel(
                r"SM vs no-SM $\Delta_{\mathrm{rel}}$ (%)",
                fontproperties=HELV_LABEL,
            )

    # Colourbar above the top row with clear gap from panel titles (top=0.80)
    cax_t = fig.add_axes([0.70, 0.91, 0.27, 0.025])
    cb_t = fig.colorbar(im_top, cax=cax_t, orientation="horizontal")
    cb_t.ax.xaxis.set_ticks_position("top")
    cb_t.ax.tick_params(labelsize=7, length=2, pad=1)
    for lab in cb_t.ax.get_xticklabels():
        lab.set_fontproperties(HELV_TICK)
    cb_t.ax.text(
        -0.03,
        0.5,
        r"mean $r=\overline{R}_{\mathrm{strict}}"
        r"/\overline{R}_{\mathrm{strict}}^{\mathrm{EXACT}}$",
        transform=cb_t.ax.transAxes,
        ha="right",
        va="center",
        fontproperties=HELV_CBAR,
    )

    return save_figure(fig, out_stem)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--main-dir", type=Path, default=ROOT / "results" / "main_n100"
    )
    ap.add_argument(
        "--margin-dir", type=Path, default=ROOT / "results" / "margin_n100"
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=FIGURE_DIR / "margin_wr_heatmaps_n100_comb_sig05",
    )
    args = ap.parse_args()
    for path in plot_heatmaps(args.main_dir, args.margin_dir, args.out):
        print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
