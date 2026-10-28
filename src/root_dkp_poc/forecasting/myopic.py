"""Myopic / persistence predictor."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import BasePredictor, ForecastEnv

if TYPE_CHECKING:
    from ..problem.environment import EnvironmentHistory


class MyopicPredictor(BasePredictor):
    """Persistence: hat y_{t+h} = y_t for all h."""

    name = "myopic"

    def predict(
        self,
        history: EnvironmentHistory,
        H: int,
        changing: frozenset[str],
    ) -> list[ForecastEnv]:
        p0, w0, c0 = self._base_from_last(history)
        caps = [c0] * H
        profits = [p0.copy() for _ in range(H)]
        weights = [w0.copy() for _ in range(H)]
        return self._fill_static(history, H, changing, caps, profits, weights)
