"""Simple moving-average predictor."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import BasePredictor

if TYPE_CHECKING:
    from ..problem.environment import EnvironmentHistory


class SMAPredictor(BasePredictor):
    """Average of the last k observed periods, repeated for each horizon."""

    name = "sma"

    def predict(
        self,
        history: EnvironmentHistory,
        H: int,
        changing: frozenset[str],
    ) -> list[ForecastEnv]:
        k = min(self.k, len(history))
        p0, w0, c0 = self._base_from_last(history)

        if "C" in changing:
            c_hat = float(np.mean(history.capacities[-k:]))
        else:
            c_hat = c0

        if "p" in changing:
            p_hat = np.mean(np.stack(history.profits[-k:], axis=0), axis=0)
        else:
            p_hat = p0

        if "w" in changing:
            w_hat = np.mean(np.stack(history.weights[-k:], axis=0), axis=0)
        else:
            w_hat = w0

        # h=0 is the observed current environment; forecasts apply to h>=1.
        caps = [c0] + [c_hat] * (H - 1) if H else []
        profits = [p0.copy()] + [p_hat.copy() for _ in range(H - 1)] if H else []
        weights = [w0.copy()] + [w_hat.copy() for _ in range(H - 1)] if H else []
        if H == 1:
            caps, profits, weights = [c0], [p0.copy()], [w0.copy()]
        return self._fill_static(history, H, changing, caps, profits, weights)
