"""Dynamic performance curves with confidence bands."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as scipy_stats

from ..experiment.runner import PairedCellResult


def plot_performance_curves(
    cell: PairedCellResult,
    out_path: str | Path,
    ci: float = 0.95,
) -> Path:
    """
    Mean true R(x*, t) over generations with 95% CI band across paired seeds.
    """
    rows = []
    for name, runs in cell.results_by_predictor.items():
        for run in runs:
            for g, val in enumerate(run.best_true_r_per_gen):
                rows.append(
                    {
                        "predictor": name,
                        "generation": g,
                        "true_R": val,
                        "seed": run.seed,
                    }
                )
    df = pd.DataFrame(rows)
    z = float(scipy_stats.norm.ppf(0.5 + ci / 2.0))

    agg = (
        df.groupby(["predictor", "generation"])["true_R"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    agg["se"] = agg["std"] / np.sqrt(agg["count"].clip(lower=1))
    agg["lo"] = agg["mean"] - z * agg["se"].fillna(0.0)
    agg["hi"] = agg["mean"] + z * agg["se"].fillna(0.0)

    sns.set_theme(style="whitegrid", font="Helvetica")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    palette = sns.color_palette("deep", n_colors=len(cell.config.predictors))
    for color, name in zip(palette, cell.config.predictors):
        sub = agg[agg["predictor"] == name]
        ax.plot(sub["generation"], sub["mean"], label=name, color=color, lw=1.8)
        ax.fill_between(sub["generation"], sub["lo"], sub["hi"], color=color, alpha=0.2)

    ax.set_xlabel("Deployment" if max(sub["generation"]) < 500 else "Generation")
    ax.set_ylabel(r"True $R(x^\star, t)$")
    ax.set_title(cell.config.label())
    ax.legend(title="Predictor", frameon=False)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"))
    fig.savefig(out_path.with_suffix(".png"), dpi=150)
    plt.close(fig)
    return out_path.with_suffix(".pdf")
