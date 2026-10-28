"""Additive Holt-Winters exponential smoothing predictor (vectorized).

The recursions are the standard additive-seasonal ones. Smoothing parameters
are selected per series by minimizing the one-step-ahead squared error over a
fixed grid, which is evaluated for all series simultaneously. This is
equivalent in form to fitting one Holt-Winters model per parameter series, but
avoids running a separate numerical optimizer for each of the ``n`` item
series at every deployment, which dominates the cost of a run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import BasePredictor, ForecastEnv
from .sma import SMAPredictor

if TYPE_CHECKING:
    from ..problem.environment import EnvironmentHistory

# Smoothing-parameter grid searched independently for every series.
ALPHAS = (0.1, 0.3, 0.5, 0.7, 0.9)
BETAS = (0.05, 0.2, 0.5)
GAMMAS = (0.1, 0.3, 0.6, 0.9)


def _min_history(m: int) -> int:
    return max(2 * m, m + 2)


def _run_recursion(
    Y: np.ndarray,
    m: int,
    H: int,
    alpha: float,
    beta: float,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Additive Holt-Winters over all series at once.

    ``Y`` has shape ``(T, n)``. Returns the per-series one-step SSE (shape
    ``(n,)``) and the ``H``-step forecast (shape ``(H, n)``).
    """
    T = Y.shape[0]
    level = Y[:m].mean(axis=0)
    trend = (Y[m : 2 * m].mean(axis=0) - Y[:m].mean(axis=0)) / float(m)
    seasonal = Y[:m] - level  # (m, n)

    sse = np.zeros(Y.shape[1], dtype=float)
    for t in range(T):
        phase = t % m
        s_t = seasonal[phase]
        resid = Y[t] - (level + trend + s_t)
        sse += resid * resid
        level_new = alpha * (Y[t] - s_t) + (1.0 - alpha) * (level + trend)
        trend_new = beta * (level_new - level) + (1.0 - beta) * trend
        seasonal[phase] = gamma * (Y[t] - level - trend) + (1.0 - gamma) * s_t
        level, trend = level_new, trend_new

    steps = np.arange(1, H + 1, dtype=float)[:, None]
    season_fc = np.stack([seasonal[(T + h - 1) % m] for h in range(1, H + 1)], axis=0)
    forecast = level[None, :] + steps * trend[None, :] + season_fc
    return sse, forecast


def hw_forecast_matrix(Y: np.ndarray, m: int, H: int) -> np.ndarray | None:
    """
    Per-series additive Holt-Winters forecast, shape ``(H, n)``.

    Returns ``None`` when the history is too short for seasonal initialization.
    """
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.shape[0] < _min_history(m):
        return None

    best_sse: np.ndarray | None = None
    best_fc: np.ndarray | None = None
    for alpha in ALPHAS:
        for beta in BETAS:
            for gamma in GAMMAS:
                sse, fc = _run_recursion(Y.copy(), m, H, alpha, beta, gamma)
                if best_sse is None:
                    best_sse, best_fc = sse, fc
                    continue
                better = sse < best_sse
                if np.any(better):
                    best_sse = np.where(better, sse, best_sse)
                    best_fc = np.where(better[None, :], fc, best_fc)
    if best_fc is None:
        return None
    return np.asarray(best_fc, dtype=float)


class HoltWintersPredictor(BasePredictor):
    """
    Additive Holt-Winters with seasonal period ``k``, one model per series.

    Falls back to SMA when the observed history is too short for seasonal
    initialization.
    """

    name = "holt"

    def predict(
        self,
        history: EnvironmentHistory,
        H: int,
        changing: frozenset[str],
    ) -> list[ForecastEnv]:
        fallback = SMAPredictor(period=self.period).predict(history, H, changing)
        if H <= 1:
            return fallback

        k = self.k
        p0, w0, c0 = self._base_from_last(history)
        caps = [float(e.capacity) for e in fallback]
        profits = [e.profits.copy() for e in fallback]
        weights = [e.weights.copy() for e in fallback]

        if "C" in changing:
            fc = hw_forecast_matrix(
                np.asarray(history.capacities, dtype=float), k, H - 1
            )
            caps[0] = c0
            if fc is not None:
                for h in range(1, H):
                    caps[h] = float(fc[h - 1, 0])

        if "p" in changing:
            fc = hw_forecast_matrix(np.stack(history.profits, axis=0), k, H - 1)
            profits[0] = p0.copy()
            if fc is not None:
                for h in range(1, H):
                    profits[h] = fc[h - 1].copy()

        if "w" in changing:
            fc = hw_forecast_matrix(np.stack(history.weights, axis=0), k, H - 1)
            weights[0] = w0.copy()
            if fc is not None:
                for h in range(1, H):
                    weights[h] = fc[h - 1].copy()

        return self._fill_static(history, H, changing, caps, profits, weights)
