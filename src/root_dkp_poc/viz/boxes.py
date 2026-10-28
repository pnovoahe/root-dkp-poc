"""Boxplots of run-mean average fitness by predictor."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from ..experiment.runner import PairedCellResult


def plot_fa_boxplots(cell: PairedCellResult, out_path: str | Path) -> Path:
    rows = []
    for name, runs in cell.results_by_predictor.items():
        for run in runs:
            rows.append({"predictor": name, "mean_fa": run.mean_fa, "seed": run.seed})
    df = pd.DataFrame(rows)

    sns.set_theme(style="whitegrid", font="Helvetica")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    order = list(cell.config.predictors)
    sns.boxplot(
        data=df,
        x="predictor",
        y="mean_fa",
        order=order,
        ax=ax,
        color="#cfd8dc",
        fliersize=0,
    )
    sns.stripplot(
        data=df,
        x="predictor",
        y="mean_fa",
        order=order,
        ax=ax,
        color="#37474f",
        size=4,
        jitter=0.2,
        alpha=0.75,
    )
    ax.set_xlabel("Predictor")
    ax.set_ylabel(r"Mean true $F^a$")
    ax.set_title(cell.config.label())
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"))
    fig.savefig(out_path.with_suffix(".png"), dpi=150)
    plt.close(fig)
    return out_path.with_suffix(".pdf")
