"""Safety-margin wrapper turning a point forecast into a conservative one.

Under the strict window criterion a single under-estimated weight (or
over-estimated capacity) anywhere in the horizon nullifies the whole
deployment. A point forecast is therefore mis-aligned with the objective: it
minimizes squared error symmetrically, while the loss is highly asymmetric.

This wrapper keeps the base point forecast for the objective (profits) and
shifts only the constraint parameters by ``lam`` times an estimated noise
scale, which is the deterministic analogue of the tail-bound / chance
constraint formulations used for stochastic knapsack problems.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..instance import WEIGHT_MAX, WEIGHT_MIN
from .base import BasePredictor, ForecastEnv

if TYPE_CHECKING:
    from ..problem.environment import EnvironmentHistory


def seasonal_noise_scale(series: np.ndarray, k: int) -> np.ndarray:
    """
    Estimate the per-series noise standard deviation from seasonal differences.

    For an additive period-``k`` signal plus i.i.d. noise, ``y_t - y_{t-k}``
    cancels the deterministic component and has variance ``2 * sigma^2``.
    ``series`` has shape ``(T,)`` or ``(T, n)``; the estimate is returned with
    the trailing shape of one observation.
    """
    arr = np.asarray(series, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
        squeeze = True
    else:
        squeeze = False
    T = arr.shape[0]
    if T <= k:
        out = np.zeros(arr.shape[1], dtype=float)
    else:
        diffs = arr[k:] - arr[:-k]
        out = np.std(diffs, axis=0, ddof=0) / np.sqrt(2.0)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return float(out[0]) if squeeze else out  # type: ignore[return-value]


class MarginPredictor(BasePredictor):
    """Inflate forecast weights and deflate forecast capacity by ``lam * sigma``."""

    def __init__(self, base: BasePredictor, lam: float) -> None:
        super().__init__(period=base.period)
        self.base = base
        self.lam = float(lam)
        self.name = f"{base.name}_m{self.lam:g}"

    def predict(
        self,
        history: EnvironmentHistory,
        H: int,
        changing: frozenset[str],
    ) -> list[ForecastEnv]:
        forecasts = self.base.predict(history, H, changing)
        if self.lam <= 0.0 or not forecasts:
            return forecasts

        k = self.k
        s_w = (
            seasonal_noise_scale(np.stack(history.weights, axis=0), k)
            if "w" in changing
            else None
        )
        s_c = (
            seasonal_noise_scale(np.asarray(history.capacities, dtype=float), k)
            if "C" in changing
            else None
        )
        if s_w is None and s_c is None:
            return forecasts

        out: list[ForecastEnv] = [forecasts[0]]  # h = 0 is observed exactly
        for f in forecasts[1:]:
            weights = f.weights
            capacity = f.capacity
            if s_w is not None:
                weights = np.clip(
                    weights + self.lam * np.asarray(s_w, dtype=float),
                    float(WEIGHT_MIN),
                    float(WEIGHT_MAX),
                )
            if s_c is not None:
                capacity = max(0.0, capacity - self.lam * float(s_c))
            out.append(
                ForecastEnv(
                    profits=f.profits,
                    weights=np.asarray(weights, dtype=float),
                    capacity=float(capacity),
                )
            )
        return out
