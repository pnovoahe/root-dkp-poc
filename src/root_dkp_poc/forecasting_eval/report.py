"""Reporting and plots for scalar predictor validation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ..experiment.stats import friedman_wilcoxon_holm
from ..forecasting.registry import create_predictor
from .evaluate import (
    RollingResult,
    _extend_history,
    _predict_capacities,
    history_from_series,
)
from .series import generate_scalar_series


def results_to_frame(results: list[RollingResult]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "predictor": r.predictor,
                "sigma_ratio": r.sigma_ratio,
                "H": r.H,
                "seed": r.seed,
                "mae": r.mae,
                "rmse": r.rmse,
                "n_origins": r.n_origins,
            }
            for r in results
        ]
    )


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    g = (
        df.groupby(["sigma_ratio", "H", "predictor"], as_index=False)
        .agg(mae_mean=("mae", "mean"), mae_std=("mae", "std"), rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"))
    )
    return g.sort_values(["sigma_ratio", "H", "mae_mean"])


def friedman_reports(df: pd.DataFrame) -> dict[tuple[float, int], str]:
    """Friedman + Wilcoxon–Holm on MAE (lower is better), keyed by (σ, H)."""
    reports: dict[tuple[float, int], str] = {}
    names = list(dict.fromkeys(df["predictor"].tolist()))
    for sigma in sorted(df["sigma_ratio"].unique()):
        for H in sorted(df["H"].unique()):
            cell = df[(df["sigma_ratio"] == sigma) & (df["H"] == H)]
            seeds = sorted(cell["seed"].unique())
            mat = np.column_stack(
                [
                    [
                        float(
                            cell[(cell["predictor"] == name) & (cell["seed"] == s)][
                                "mae"
                            ].iloc[0]
                        )
                        for s in seeds
                    ]
                    for name in names
                ]
            )
            # friedman_wilcoxon_holm assumes higher-is-better → pass -MAE
            report = friedman_wilcoxon_holm(-mat, names)
            means = -report.means
            stds = report.stds  # same scale as MAE
            best = names[int(np.argmin(means))]
            lines = [
                f"Friedman χ²={report.friedman_stat:.4f}, p={report.friedman_p:.4g}",
                "",
                "| Predictor | Mean MAE | Std | Friedman rank |",
                "|---|---:|---:|---:|",
            ]
            for i, name in enumerate(names):
                mark = report.stars(name, best)
                lines.append(
                    f"| {name}{mark} | {means[i]:.4f} | {stds[i]:.4f} | {report.ranks[i]:.3f} |"
                )
            lines.append("")
            lines.append("Pairwise Wilcoxon on MAE (Holm-adjusted):")
            for pr in report.pairwise:
                sig = "**" if pr.significant_01 else ("*" if pr.significant_05 else "ns")
                lines.append(
                    f"- {pr.a} vs {pr.b}: p_raw={pr.p_raw:.4g}, p_holm={pr.p_holm:.4g} ({sig})"
                )
            reports[(float(sigma), int(H))] = "\n".join(lines)
    return reports


def robustness_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Noise robustness per predictor and H.

    Uses absolute degradation Δ = MAE(σ=2A) − MAE(σ=0) (finite even if MAE0=0)
    and ratio when MAE0 > ε.
    """
    rows = []
    for H in sorted(df["H"].unique()):
        sub = df[df["H"] == H]
        for name in sorted(sub["predictor"].unique()):
            if name == "oracle":
                continue
            m0 = float(sub[(sub["predictor"] == name) & (sub["sigma_ratio"] == 0.0)]["mae"].mean())
            m2 = float(
                sub[(sub["predictor"] == name) & (np.isclose(sub["sigma_ratio"], 2.0))]["mae"].mean()
            )
            delta = m2 - m0
            ratio = (m2 / m0) if m0 > 1e-8 else float("nan")
            rows.append(
                {
                    "H": H,
                    "predictor": name,
                    "mae_sigma0": m0,
                    "mae_sigma2A": m2,
                    "delta_mae": delta,
                    "ratio_2A_over_0": ratio,
                }
            )
    out = pd.DataFrame(rows)
    return out.sort_values(["H", "mae_sigma2A", "delta_mae"])


def plot_mae_vs_sigma(df: pd.DataFrame, out_path: Path) -> Path:
    sns.set_theme(style="whitegrid", font="Helvetica")
    Hs = sorted(df["H"].unique())
    fig, axes = plt.subplots(1, len(Hs), figsize=(4.2 * len(Hs), 4.0), sharey=True)
    if len(Hs) == 1:
        axes = [axes]
    palette = sns.color_palette("deep", n_colors=df["predictor"].nunique())
    predictors = list(dict.fromkeys(df["predictor"].tolist()))
    color_map = dict(zip(predictors, palette))

    for ax, H in zip(axes, Hs):
        sub = df[df["H"] == H]
        for name in predictors:
            g = (
                sub[sub["predictor"] == name]
                .groupby("sigma_ratio")["mae"]
                .agg(["mean", "std", "count"])
                .reset_index()
            )
            g["se"] = g["std"] / np.sqrt(g["count"].clip(lower=1))
            g["lo"] = g["mean"] - 1.96 * g["se"].fillna(0.0)
            g["hi"] = g["mean"] + 1.96 * g["se"].fillna(0.0)
            ax.plot(g["sigma_ratio"], g["mean"], marker="o", label=name, color=color_map[name])
            ax.fill_between(g["sigma_ratio"], g["lo"], g["hi"], color=color_map[name], alpha=0.15)
        ax.set_title(f"$H={H}$")
        ax.set_xlabel(r"$\sigma / A$")
        ax.set_xticks(sorted(df["sigma_ratio"].unique()))
    axes[0].set_ylabel("MAE")
    axes[-1].legend(title="Predictor", frameon=False, loc="best")
    fig.suptitle("Scalar forecast MAE vs noise level")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"))
    fig.savefig(out_path.with_suffix(".png"), dpi=150)
    plt.close(fig)
    return out_path.with_suffix(".pdf")


def plot_example_forecasts(
    out_path: Path,
    *,
    T: int = 100,
    period: float = 4.0,
    seed: int = 0,
) -> Path:
    """True φ(t) + one-step forecasts for myopic / seasonal / holt at σ=0 and σ=2A."""
    sns.set_theme(style="whitegrid", font="Helvetica")
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    names = ("myopic", "seasonal", "holt")
    colors = {"myopic": "#e69f00", "seasonal": "#009e73", "holt": "#0072b2", "truth": "#333333"}

    for ax, sigma_ratio, title in zip(
        axes,
        (0.0, 2.0),
        (r"$\sigma=0$ (predictable)", r"$\sigma=2A$ (noisy)"),
    ):
        series = generate_scalar_series(T=T, period=period, sigma_ratio=sigma_ratio, seed=seed)
        ax.plot(series, color=colors["truth"], lw=1.8, label=r"true $\varphi(t)$")
        burn_in = max(2 * int(round(period)), 8)
        for name in names:
            pred = create_predictor(name, period=period)
            one_step = np.full(T, np.nan)
            hist = history_from_series(series, burn_in)
            for t in range(burn_in, T - 1):
                if t > burn_in:
                    _extend_history(hist, series, t)
                hats = _predict_capacities(pred, hist, series, t, 2)
                one_step[t + 1] = hats[1]
            ax.plot(one_step, lw=1.2, label=name, color=colors[name], alpha=0.9)
        ax.set_ylabel(r"$\varphi(t)$")
        ax.set_title(title)
        ax.legend(frameon=False, ncol=4, loc="upper right")

    axes[-1].set_xlabel(r"$t$")
    fig.suptitle("One-step-ahead forecasts on scalar recurrent dynamics")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"))
    fig.savefig(out_path.with_suffix(".png"), dpi=150)
    plt.close(fig)
    return out_path.with_suffix(".pdf")


def _df_to_markdown(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append(format(float(v), floatfmt))
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def write_markdown_summary(
    df: pd.DataFrame,
    out_dir: Path,
    friedman: dict[tuple[float, int], str],
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summ = summary_table(df)
    rob = robustness_table(df)

    lines = [
        "# Scalar predictor validation",
        "",
        "Fu-style recurrent + noise on a scalar series (no EA).",
        "",
        "## Mean MAE / RMSE",
        "",
        _df_to_markdown(summ),
        "",
        "## Robustness (lower MAE at σ=2A is better; Δ = MAE₂ₐ − MAE₀)",
        "",
        _df_to_markdown(rob),
        "",
        "## Friedman + Wilcoxon–Holm on MAE (by σ, H)",
        "",
    ]
    for (sigma, H), text in sorted(friedman.items()):
        lines.append(f"### σ/A={sigma:g}, H={H}")
        lines.append("")
        lines.append(text)
        lines.append("")

    path = out_dir / "summary.md"
    path.write_text("\n".join(lines) + "\n")
    return path
