"""Seasonal naive predictor."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import BasePredictor

if TYPE_CHECKING:
    from ..problem.environment import EnvironmentHistory


class SeasonalNaivePredictor(BasePredictor):
    """hat y_{t+h} = y_{t+h-k} with fallback to the last observation."""

    name = "seasonal"

    def predict(
        self,
        history: EnvironmentHistory,
        H: int,
        changing: frozenset[str],
    ) -> list[ForecastEnv]:
        k = self.k
        T = len(history)
        p0, w0, c0 = self._base_from_last(history)

        caps: list[float] = []
        profits: list[np.ndarray] = []
        weights: list[np.ndarray] = []

        for h in range(H):
            if h == 0:
                caps.append(c0)
                profits.append(p0.copy())
                weights.append(w0.copy())
                continue
            # Forecast for t+h uses y_{t+h-k}.
            # When h >= k, the seasonal pattern repeats: offset in period is (h % k)
            offset = h % k
            src = (T - 1) if offset == 0 else (T - 1) + offset - k
            if src < 0:
                caps.append(c0)
                profits.append(p0.copy())
                weights.append(w0.copy())
            else:
                caps.append(float(history.capacities[src]))
                profits.append(history.profits[src].copy())
                weights.append(history.weights[src].copy())

        return self._fill_static(history, H, changing, caps, profits, weights)
