#!/usr/bin/env python3
"""
Publication figures for the ROOT-DKP intrinsic difficulty study (F1–F6).

Reads results/difficulty20/{run_summary,cell_summary,changes}.csv and optional
per-seed fragments for exemplar trajectories.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.viz.style import (  # noqa: E402
    OKABE_ITO,
    apply_paper_style,
    helvetica,
    save_figure,
    style_square_box,
)

DEFAULT_RESULTS = ROOT / "results" / "difficulty20"
FIGURE_DIR = ROOT.parent / "paper_springer" / "figures"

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
    "comb": OKABE_ITO[6],
}
SIGMAS = (0.0, 0.5, 2.0)
SIGMA_LABELS = {0.0: r"$\rho=0$", 0.5: r"$\rho=0.5$", 2.0: r"$\rho=2$"}
N_ITEMS = 50

HELV = helvetica(9)
HELV_S = helvetica(7.5)
HELV_B = helvetica(10, weight="bold")


def _load(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    run = pd.read_csv(results_dir / "run_summary.csv")
    cell = pd.read_csv(results_dir / "cell_summary.csv")
    chg = pd.read_csv(results_dir / "changes.csv")
    run["d_R_norm"] = run["mean_d_R"] / N_ITEMS
    run["d_opt_norm"] = run["mean_d_opt"] / N_ITEMS
    cell["d_R_norm"] = cell["mean_d_R_mean"] / N_ITEMS
    cell["d_opt_norm"] = cell["mean_d_opt_mean"] / N_ITEMS
    chg["d_R_norm"] = chg["d_R"] / N_ITEMS
    return run, cell, chg


# ---------------------------------------------------------------------------
# F1 — Violin of normalised displacements by Φ × ρ
# ---------------------------------------------------------------------------
def plot_f1(run: pd.DataFrame, out: Path) -> list[Path]:
    apply_paper_style(9)
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.2), sharey="row")
    fig.subplots_adjust(hspace=0.28, wspace=0.12, bottom=0.16)

    for c, tgt in enumerate(TARGETS):
        sub = run[run["target"] == tgt]
        for r, (col, ylabel) in enumerate(
            (
                ("d_R_norm", r"$\tilde{d}_R$"),
                ("d_opt_norm", r"$\tilde{d}_{\mathrm{opt}}$"),
            )
        ):
            ax = axes[r, c]
            data = [sub.loc[sub["sigma_ratio"] == s, col].to_numpy() for s in SIGMAS]
            parts = ax.violinplot(
                data,
                positions=np.arange(len(SIGMAS)),
                showmeans=False,
                showmedians=True,
                showextrema=False,
                widths=0.75,
            )
            for body in parts["bodies"]:
                body.set_facecolor(TARGET_COLORS[tgt])
                body.set_alpha(0.55)
                body.set_edgecolor("black")
                body.set_linewidth(0.6)
            parts["cmedians"].set_color("black")
            parts["cmedians"].set_linewidth(1.0)
            for i, s in enumerate(SIGMAS):
                y = sub.loc[sub["sigma_ratio"] == s, col].to_numpy()
                jitter = np.random.default_rng(0).uniform(-0.12, 0.12, size=len(y))
                ax.scatter(
                    np.full(len(y), i) + jitter,
                    y,
                    s=4,
                    c="black",
                    alpha=0.25,
                    linewidths=0,
                    zorder=3,
                )
            ax.set_xticks(np.arange(len(SIGMAS)))
            ax.set_xticklabels([r"$0$", r"$0.5$", r"$2$"], fontproperties=HELV_S)
            if r == 0:
                ax.set_title(TARGET_LABELS[tgt], fontproperties=HELV_B)
            if c == 0:
                ax.set_ylabel(ylabel, fontproperties=HELV)
            if r == 1 and c == 1:
                ax.set_xlabel(r"Noise ratio $\rho=\sigma/A$", fontproperties=HELV)
            style_square_box(ax, square=False)
            ax.set_ylim(bottom=0)

    written = save_figure(fig, out)
    return written


# ---------------------------------------------------------------------------
# F2 — Scatter d̃_R vs τ_adapt
# ---------------------------------------------------------------------------
def plot_f2(run: pd.DataFrame, out: Path) -> list[Path]:
    apply_paper_style(9)
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    for tgt in TARGETS:
        sub = run[run["target"] == tgt]
        ax.scatter(
            sub["d_R_norm"],
            sub["mean_tau_adapt"],
            s=14,
            c=TARGET_COLORS[tgt],
            alpha=0.55,
            edgecolors="none",
            label=TARGET_LABELS[tgt],
        )
    ax.set_xlabel(r"Mean $\tilde{d}_R$", fontproperties=HELV)
    ax.set_ylabel(r"Mean $\tau_{\mathrm{adapt}}$ (gens)", fontproperties=HELV)
    ax.legend(frameon=False, prop=HELV_S, loc="upper left")
    style_square_box(ax)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    return save_figure(fig, out)


# ---------------------------------------------------------------------------
# F3 — Scatter cliff vs τ_adapt (size ∝ d̃_R)
# ---------------------------------------------------------------------------
def plot_f3(run: pd.DataFrame, out: Path) -> list[Path]:
    apply_paper_style(9)
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    sizes = 8 + 120 * run["d_R_norm"].to_numpy()
    for tgt in TARGETS:
        m = run["target"] == tgt
        ax.scatter(
            run.loc[m, "mean_cliff_exposure"],
            run.loc[m, "mean_tau_adapt"],
            s=sizes[m.to_numpy()],
            c=TARGET_COLORS[tgt],
            alpha=0.5,
            edgecolors="black",
            linewidths=0.25,
            label=TARGET_LABELS[tgt],
        )
    ax.set_xlabel(r"Mean cliff exposure", fontproperties=HELV)
    ax.set_ylabel(r"Mean $\tau_{\mathrm{adapt}}$ (gens)", fontproperties=HELV)
    ax.legend(frameon=False, prop=HELV_S, loc="upper left")
    # size legend
    for dnorm, lab in ((0.05, r"$\tilde{d}_R=0.05$"), (0.3, r"$\tilde{d}_R=0.3$")):
        ax.scatter(
            [],
            [],
            s=8 + 120 * dnorm,
            c="none",
            edgecolors="black",
            linewidths=0.6,
            label=lab,
        )
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, frameon=False, prop=HELV_S, loc="upper left")
    style_square_box(ax)
    ax.set_ylim(bottom=0)
    return save_figure(fig, out)


# ---------------------------------------------------------------------------
# F4 — Heatmap of cliff exposure over Φ × ρ, panels by W
# ---------------------------------------------------------------------------
def plot_f4(cell: pd.DataFrame, out: Path) -> list[Path]:
    apply_paper_style(9)
    Hs = sorted(cell["H"].unique())
    fig, axes = plt.subplots(1, len(Hs), figsize=(7.4, 2.6), sharey=True)
    if len(Hs) == 1:
        axes = [axes]
    fig.subplots_adjust(wspace=0.18, right=0.88)

    # shared colour scale
    vals = []
    mats = {}
    for H in Hs:
        mat = np.full((len(TARGETS), len(SIGMAS)), np.nan)
        for i, tgt in enumerate(TARGETS):
            for j, s in enumerate(SIGMAS):
                row = cell[
                    (cell["H"] == H)
                    & (cell["target"] == tgt)
                    & (cell["sigma_ratio"] == s)
                ]
                if len(row):
                    mat[i, j] = float(row["mean_cliff_exposure_mean"].mean())
        mats[H] = mat
        vals.append(mat[~np.isnan(mat)])
    vmin = float(np.min(np.concatenate(vals)))
    vmax = float(np.max(np.concatenate(vals)))

    im = None
    for ax, H in zip(axes, Hs):
        mat = mats[H]
        im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(SIGMAS)))
        ax.set_xticklabels([r"$0$", r"$0.5$", r"$2$"], fontproperties=HELV_S)
        ax.set_yticks(np.arange(len(TARGETS)))
        ax.set_yticklabels([TARGET_LABELS[t] for t in TARGETS], fontproperties=HELV)
        ax.set_title(rf"$W={H}$", fontproperties=HELV_B)
        ax.set_xlabel(r"$\rho$", fontproperties=HELV)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if np.isnan(mat[i, j]):
                    continue
                ax.text(
                    j,
                    i,
                    f"{mat[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontproperties=HELV_S,
                    color="black" if mat[i, j] < (vmin + vmax) / 2 else "white",
                )
        style_square_box(ax, square=False)

    cax = fig.add_axes([0.90, 0.18, 0.02, 0.65])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Mean cliff exposure", fontproperties=HELV)
    cb.ax.tick_params(labelsize=7.5)
    return save_figure(fig, out)


# ---------------------------------------------------------------------------
# F5 — Three exemplar deployment trajectories
# ---------------------------------------------------------------------------
EXEMPLARS = (
    {
        "cell": "n50_H6_tau50_C_sig0_P4",
        "seed": 0,
        "title": r"Easy: $\Phi_C$, $\rho=0$, $W=6$",
    },
    {
        "cell": "n50_H2_tau50_p_sig0_P4",
        "seed": 0,
        "title": r"Large / accessible: $\Phi_p$, $\rho=0$, $W=2$",
    },
    {
        "cell": "n50_H6_tau50_comb_sig2_P4",
        "seed": 0,
        "title": r"Barrier: $\Phi_{\mathrm{comb}}$, $\rho=2$, $W=6$",
    },
)


def _load_fragment(results_dir: Path, cell: str, seed: int) -> dict:
    path = results_dir / cell / "fragments" / f"seed{seed}_difficulty.json"
    return json.loads(path.read_text())


def plot_f5(results_dir: Path, out: Path) -> list[Path]:
    apply_paper_style(9)
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.0), sharex="col")
    fig.subplots_adjust(hspace=0.18, wspace=0.28, bottom=0.14)

    for c, ex in enumerate(EXEMPLARS):
        frag = _load_fragment(results_dir, ex["cell"], ex["seed"])
        R_star = np.asarray(frag["exact"]["R_strict"], dtype=float)
        R_orc = np.asarray(frag["oracle"]["fa_per_deployment"], dtype=float)
        d_to_R = np.asarray(frag["oracle"]["d_to_R"], dtype=float)
        t = np.arange(len(R_star))

        ax_r = axes[0, c]
        ax_d = axes[1, c]
        ax_r.plot(t, R_star, color="black", lw=1.2, label=r"$R^\star$")
        ax_r.plot(t, R_orc, color=OKABE_ITO[4], lw=1.2, label="ORACLE")
        ax_r.set_title(ex["title"], fontproperties=HELV_S)
        if c == 0:
            ax_r.set_ylabel(r"$R_{\mathrm{strict}}$", fontproperties=HELV)
        style_square_box(ax_r, square=False)

        ax_d.plot(t, d_to_R / N_ITEMS, color=OKABE_ITO[5], lw=1.2)
        ax_d.set_xlabel(r"Deployment $t$", fontproperties=HELV)
        if c == 0:
            ax_d.set_ylabel(r"$d_H(\mathbf{x}_{\mathrm{depl}},\mathbf{x}_{R^\star})/n$", fontproperties=HELV)
        style_square_box(ax_d, square=False)
        ax_d.set_ylim(bottom=0)

    handles = [
        Line2D([0], [0], color="black", lw=1.2, label=r"$R^\star_{\mathrm{strict}}$"),
        Line2D([0], [0], color=OKABE_ITO[4], lw=1.2, label="ORACLE"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        prop=HELV_S,
        bbox_to_anchor=(0.5, 0.01),
    )
    return save_figure(fig, out)


# ---------------------------------------------------------------------------
# F6 — ZeroDensity_1 vs mutation p̂₊ (diagnostic; p̂₊ may be degenerate)
# ---------------------------------------------------------------------------
def plot_f6(chg: pd.DataFrame, out: Path) -> list[Path]:
    apply_paper_style(9)
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    # sample for readability
    sample = chg.sample(n=min(4000, len(chg)), random_state=0)
    for tgt in TARGETS:
        sub = sample[sample["target"] == tgt]
        ax.scatter(
            sub["zero_density_1"],
            sub["mut_p_positive"],
            s=8,
            c=TARGET_COLORS[tgt],
            alpha=0.35,
            edgecolors="none",
            label=TARGET_LABELS[tgt],
        )
    ax.set_xlabel(r"ZeroDensity$_1(\mathbf{x}_{R^\star})$", fontproperties=HELV)
    ax.set_ylabel(r"Mutation $\hat{p}_{+}$ (repaired)", fontproperties=HELV)
    ax.legend(frameon=False, prop=HELV_S, loc="lower left")
    style_square_box(ax)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.05)
    # annotate degeneracy if constant
    if chg["mut_p_positive"].nunique() <= 1:
        ax.text(
            0.5,
            0.5,
            r"$\hat{p}_{+}\equiv 1$ (repaired probes)",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontproperties=HELV_S,
            color="0.35",
        )
    return save_figure(fig, out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot difficulty-study figures F1–F6")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--out-dir", type=Path, default=FIGURE_DIR)
    args = ap.parse_args()

    run, cell, chg = _load(args.results_dir)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("difficulty_f1_displacement", lambda: plot_f1(run, out_dir / "difficulty_f1_displacement")),
        ("difficulty_f2_dR_vs_adapt", lambda: plot_f2(run, out_dir / "difficulty_f2_dR_vs_adapt")),
        ("difficulty_f3_cliff_vs_adapt", lambda: plot_f3(run, out_dir / "difficulty_f3_cliff_vs_adapt")),
        ("difficulty_f4_cliff_heatmap", lambda: plot_f4(cell, out_dir / "difficulty_f4_cliff_heatmap")),
        ("difficulty_f5_trajectories", lambda: plot_f5(args.results_dir, out_dir / "difficulty_f5_trajectories")),
        ("difficulty_f6_zerodensity_vs_mut", lambda: plot_f6(chg, out_dir / "difficulty_f6_zerodensity_vs_mut")),
    ]

    # also mirror under poc-root-dkp/figures/difficulty
    mirror = ROOT / "figures" / "difficulty"
    mirror.mkdir(parents=True, exist_ok=True)

    for name, fn in specs:
        print(f"Plotting {name} ...", flush=True)
        written = fn()
        # copy stems to mirror
        for p in written:
            dest = mirror / p.name
            dest.write_bytes(p.read_bytes())
            print(f"  → {p}")
            print(f"  → {dest}")


if __name__ == "__main__":
    main()
