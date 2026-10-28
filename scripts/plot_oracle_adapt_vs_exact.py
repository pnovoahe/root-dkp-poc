#!/usr/bin/env python3
"""ORACLE adaptation vs EXACT over the full run (global generations).

X-axis: global generation index across all deployments t=0..T-1
(blocks of Δe generations). Vertical marks at each environmental change.

Y-axis: R_strict^(g)[ORACLE] / R_strict^(t)[EXACT] for the active window t.
Solid line = median over seeds; band = ±1 SE (std/√n_seeds) at each g.

Default holding: n=100, W=2, ρ=0.5, Δe=50. Layout: 2×2 by Φ.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.viz.style import (  # noqa: E402
    OKABE_ITO,
    apply_paper_style,
    helvetica,
    save_figure,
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

HELV_BOLD = helvetica(11, weight="bold")
HELV_TICK = helvetica(8)
HELV_LABEL = helvetica(9)
HELV_ANN = helvetica(8)

FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"


def _style_axes(ax) -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("black")
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(direction="out", length=3, width=0.8, colors="black")


def load_global_ratio_matrix(
    results_dir: Path,
    target: str,
    *,
    n: int = 100,
    H: int = 2,
    tau: int = 50,
    sigma: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return (global_gens, ratio[n_runs, G], env_t[G], delta_e)."""
    sig_tag = f"{sigma:g}"
    label = f"n{n}_H{H}_tau{tau}_{target}_sig{sig_tag}_P4"
    frag = results_dir / label / "fragments"
    if not frag.is_dir():
        raise FileNotFoundError(frag)

    exact_fa: dict[int, np.ndarray] = {}
    for path in frag.glob("seed*_exact.json"):
        data = json.loads(path.read_text())
        if float(data.get("config", {}).get("margin", 0.0) or 0.0) != 0.0:
            continue
        exact_fa[int(data["seed"])] = np.asarray(
            data["fa_per_deployment"], dtype=float
        )

    run_rows: list[np.ndarray] = []
    global_gens: np.ndarray | None = None
    env_t: np.ndarray | None = None
    delta_e = int(tau)

    for path in sorted(frag.glob("seed*_oracle.json")):
        data = json.loads(path.read_text())
        if float(data.get("config", {}).get("margin", 0.0) or 0.0) != 0.0:
            continue
        seed = int(data["seed"])
        if seed not in exact_fa:
            continue
        gen = (data.get("extras") or {}).get("gen")
        if not gen:
            continue
        t_arr = np.asarray(gen["t"], dtype=int)
        g_loc = np.asarray(gen["g"], dtype=int)
        if "global_gen" in gen and gen["global_gen"]:
            g_glob = np.asarray(gen["global_gen"], dtype=int)
        else:
            g_glob = t_arr * delta_e + g_loc
        r_arr = np.asarray(gen["R_strict"], dtype=float)
        fa_ex = exact_fa[seed]

        order = np.argsort(g_glob, kind="mergesort")
        g_glob = g_glob[order]
        t_arr = t_arr[order]
        r_arr = r_arr[order]

        ratios = np.full(len(g_glob), np.nan, dtype=float)
        for i, (t, r) in enumerate(zip(t_arr, r_arr)):
            if 0 <= int(t) < len(fa_ex) and fa_ex[int(t)] > 0:
                ratios[i] = float(r) / float(fa_ex[int(t)])

        if global_gens is None:
            global_gens = g_glob.astype(int)
            env_t = t_arr.astype(int)
            block = g_loc[t_arr == t_arr[0]]
            if len(block):
                delta_e = int(np.max(block))
        if len(ratios) != len(global_gens) or not np.array_equal(
            g_glob.astype(int), global_gens
        ):
            ref = {int(g): i for i, g in enumerate(global_gens)}
            aligned = np.full(len(global_gens), np.nan, dtype=float)
            for g, val in zip(g_glob.astype(int), ratios):
                if int(g) in ref:
                    aligned[ref[int(g)]] = val
            ratios = aligned
        run_rows.append(ratios)

    if not run_rows or global_gens is None or env_t is None:
        raise RuntimeError(f"No ORACLE/EXACT gen pairs in {frag}")

    return global_gens, np.vstack(run_rows), env_t, delta_e


def plot_oracle_adapt(
    results_dir: Path,
    out_stem: Path,
    *,
    n: int = 100,
    n_changes: int = 25,
) -> list[Path]:
    apply_paper_style(9)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True, sharey=True)
    fig.subplots_adjust(
        wspace=0.10, hspace=0.28, left=0.11, right=0.98, top=0.94, bottom=0.10
    )
    axes_flat = axes.ravel()

    panels = []
    y_lo, y_hi = 1.0, 1.0
    for target in TARGETS:
        gens, mat, env_t, delta_e = load_global_ratio_matrix(
            results_dir, target, n=n
        )
        # First n_changes complete environments: t = 0 .. n_changes-1.
        keep = env_t < int(n_changes)
        gens = gens[keep]
        mat = mat[:, keep]
        env_t = env_t[keep]
        median = np.nanmedian(mat, axis=0)
        std = np.nanstd(mat, axis=0, ddof=1)
        n_eff = np.sum(np.isfinite(mat), axis=0).astype(float)
        se = np.divide(
            std,
            np.sqrt(np.maximum(n_eff, 1.0)),
            out=np.zeros_like(std),
            where=n_eff > 1,
        )
        panels.append((target, gens, median, se, delta_e, env_t))
        y_lo = min(y_lo, float(np.nanmin(median - se)))
        y_hi = max(y_hi, float(np.nanmax(median + se)))

    for ax, (target, gens, median, se, delta_e, env_t) in zip(axes_flat, panels):
        col = TARGET_COLORS[target]
        # Vertical marks at the first generation of each kept environment.
        for t in sorted(set(int(x) for x in env_t)):
            xs = gens[env_t == t]
            if len(xs):
                ax.axvline(int(xs[0]), color="#bbbbbb", lw=0.5, zorder=1)

        ax.fill_between(
            gens,
            median - se,
            median + se,
            color=col,
            alpha=0.28,
            linewidth=0,
            zorder=2,
        )
        ax.plot(gens, median, color=col, lw=1.35, zorder=3)
        ax.axhline(1.0, color="#666666", lw=0.8, ls="--", zorder=1)

        _style_axes(ax)
        ax.set_title(TARGET_LABELS[target], fontproperties=HELV_BOLD, pad=6)
        ax.set_xlim(int(gens.min()), int(gens.max()))
        for lab in ax.get_xticklabels():
            lab.set_fontproperties(HELV_TICK)
        for lab in ax.get_yticklabels():
            lab.set_fontproperties(HELV_TICK)

        final = float(median[-1])
        ax.text(
            0.98,
            0.06,
            f"end={100.0 * final:.1f}%",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontproperties=HELV_ANN,
            color="#222222",
            zorder=5,
        )

    for ax in axes[1, :]:
        ax.set_xlabel(r"Global generation", fontproperties=HELV_LABEL)
    for ax in axes[:, 0]:
        ax.set_ylabel(
            r"$R_{\mathrm{strict}}^{(g)}/R_{\mathrm{strict}}^{\mathrm{EXACT}}$",
            fontproperties=HELV_LABEL,
        )

    pad = 0.04 * max(y_hi - y_lo, 0.05)
    for ax in axes_flat:
        ax.set_ylim(max(0.0, y_lo - pad), min(1.08, y_hi + pad))

    return save_figure(fig, out_stem)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument(
        "--n-changes",
        type=int,
        default=25,
        help="Number of leading environments (changes) to show",
    )
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    results_dir = args.results_dir or (
        ROOT / "results" / ("main_v2" if args.n == 50 else f"main_n{args.n}")
    )
    out = args.out or (FIGURE_DIR / f"oracle_adapt_n{args.n}_H2_tau50_sig05")
    for p in plot_oracle_adapt(
        results_dir, out, n=args.n, n_changes=args.n_changes
    ):
        print(f"Wrote {p}", flush=True)


if __name__ == "__main__":
    main()
