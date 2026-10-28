"""Predictor interface and forecast container."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..knapsack import KnapsackEnvironment

if TYPE_CHECKING:
    from ..problem.environment import EnvironmentHistory


@dataclass(frozen=True)
class ForecastEnv:
    """Predicted knapsack parameters for one future time index."""

    profits: np.ndarray
    weights: np.ndarray
    capacity: float

    def as_environment(self) -> KnapsackEnvironment:
        return KnapsackEnvironment(
            profits=self.profits.copy(),
            weights=self.weights.copy(),
            capacity=float(self.capacity),
        )


class BasePredictor(ABC):
    """White-box parameter predictor: only ``changing`` series are forecast."""

    name: str = "base"

    def __init__(self, period: float = 4.0) -> None:
        self.period = float(period)

    @property
    def k(self) -> int:
        return max(1, int(round(self.period)))

    @abstractmethod
    def predict(
        self,
        history: EnvironmentHistory,
        H: int,
        changing: frozenset[str],
    ) -> list[ForecastEnv]:
        """Return H forecasts for indices t, t+1, ..., t+H-1 relative to history end."""

    def _base_from_last(self, history: EnvironmentHistory) -> tuple[np.ndarray, np.ndarray, float]:
        if len(history) == 0:
            raise ValueError("Cannot predict with empty history.")
        return (
            history.profits[-1].copy(),
            history.weights[-1].copy(),
            float(history.capacities[-1]),
        )

    def _fill_static(
        self,
        history: EnvironmentHistory,
        H: int,
        changing: frozenset[str],
        caps: list[float],
        profits: list[np.ndarray],
        weights: list[np.ndarray],
    ) -> list[ForecastEnv]:
        p0, w0, c0 = self._base_from_last(history)
        out: list[ForecastEnv] = []
        for h in range(H):
            p = profits[h] if "p" in changing else p0
            w = weights[h] if "w" in changing else w0
            c = caps[h] if "C" in changing else c0
            out.append(ForecastEnv(profits=np.asarray(p, dtype=float), weights=np.asarray(w, dtype=float), capacity=float(c)))
        return out
