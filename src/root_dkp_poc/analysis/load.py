"""Load per-run JSON fragments of a campaign into a tidy table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

METRICS = (
    "mean_fa",
    "mean_fa_soft",
    "feasibility_rate",
    "window_feasible_rate",
    "mean_fa_hat",
)

FACTORS = ("H", "tau", "target", "sigma_ratio", "margin", "n", "n_deploy", "period")


def _iter_fragments(out_dir: Path) -> Iterable[dict[str, Any]]:
    for path in sorted(out_dir.glob("*/fragments/seed*.json")):
        try:
            yield json.loads(path.read_text())
        except json.JSONDecodeError:
            continue


def load_campaign(out_dir: str | Path) -> pd.DataFrame:
    """
    Return one row per (cell, seed, method) with factors and metrics as columns.

    ``method`` is the label used in the paper; ``margin`` is the safety-margin
    coefficient of the run (0 for the plain point forecasts).
    """
    out_dir = Path(out_dir)
    rows: list[dict[str, Any]] = []
    for frag in _iter_fragments(out_dir):
        cfg = frag.get("config", {})
        row: dict[str, Any] = {
            "cell": frag.get("cell"),
            "predictor": frag.get("predictor"),
            "seed": int(frag.get("seed", -1)),
        }
        for key in FACTORS:
            row[key] = cfg.get(key)
        for key in METRICS:
            val = frag.get(key)
            row[key] = float(val) if val is not None else np.nan
        rows.append(row)

    if not rows:
        raise FileNotFoundError(f"No result fragments found under {out_dir}")

    df = pd.DataFrame(rows)
    df["margin"] = df["margin"].fillna(0.0).astype(float)
    df["sigma_ratio"] = df["sigma_ratio"].astype(float)
    for key in ("H", "tau", "seed"):
        df[key] = df[key].astype(int)
    return df


def pivot_metric(
    df: pd.DataFrame,
    metric: str = "mean_fa",
    *,
    index: Iterable[str] = ("target", "sigma_ratio", "H", "tau"),
    columns: str = "predictor",
) -> pd.DataFrame:
    """Cell means of ``metric``, one row per factor combination."""
    return df.pivot_table(
        values=metric, index=list(index), columns=columns, aggfunc="mean"
    )


def complete_cells(df: pd.DataFrame, n_runs: int = 20) -> pd.DataFrame:
    """Drop (cell, method) groups that do not have all ``n_runs`` seeds."""
    counts = df.groupby(["cell", "predictor"])["seed"].transform("nunique")
    return df[counts == n_runs].copy()
