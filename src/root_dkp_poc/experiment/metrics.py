"""ROOT-DKP evaluation helpers (re-exported for clarity)."""

from __future__ import annotations

import numpy as np

from ..problem.environment import DynamicKnapsackEnvironment


def summarize_run_fa(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()) if arr.size else 0.0,
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()) if arr.size else 0.0,
        "max": float(arr.max()) if arr.size else 0.0,
    }


def true_fa(env: DynamicKnapsackEnvironment, x: np.ndarray, H: int) -> float:
    return env.true_average_fitness(x, H)
