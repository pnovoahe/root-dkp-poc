"""Persist and reload experiment results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import RunConfig
from .runner import PairedCellResult


def _cell_dir(out_dir: str | Path, config: RunConfig) -> Path:
    path = Path(out_dir) / config.label()
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_cell_results(cell: PairedCellResult, out_dir: str | Path) -> Path:
    root = _cell_dir(out_dir, cell.config)
    (root / "config.json").write_text(json.dumps(cell.config.to_dict(), indent=2))

    rows: list[dict[str, Any]] = []
    series_rows: list[dict[str, Any]] = []
    for name, runs in cell.results_by_predictor.items():
        for run in runs:
            rows.append(
                {
                    "predictor": name,
                    "seed": run.seed,
                    "mean_fa": run.mean_fa,
                    "feasibility_rate": run.feasibility_rate,
                    "n_deployments": run.n_deployments,
                }
            )
            for g, val in enumerate(run.best_true_r_per_gen):
                series_rows.append(
                    {
                        "predictor": name,
                        "seed": run.seed,
                        "generation": g,
                        "true_R": val,
                    }
                )

    pd.DataFrame(rows).to_csv(root / "summary.csv", index=False)
    pd.DataFrame(series_rows).to_csv(root / "series.csv", index=False)

    # Compact JSON for stats reload
    payload = {
        "config": cell.config.to_dict(),
        "mean_fa": {
            name: [r.mean_fa for r in runs]
            for name, runs in cell.results_by_predictor.items()
        },
    }
    (root / "mean_fa.json").write_text(json.dumps(payload, indent=2))
    return root


def load_mean_fa_matrix(cell_dir: str | Path) -> tuple[list[str], np.ndarray]:
    payload = json.loads(Path(cell_dir).joinpath("mean_fa.json").read_text())
    names = list(payload["config"]["predictors"])
    mat = np.column_stack([payload["mean_fa"][n] for n in names])
    return names, mat
