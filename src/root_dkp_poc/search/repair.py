"""Multi-horizon greedy repair for predicted knapsack environments."""

from __future__ import annotations

import numpy as np

from ..forecasting.base import ForecastEnv
from ..knapsack import KnapsackEnvironment, is_feasible, profit  # noqa: F401


def _mean_params(forecasts: list[ForecastEnv]) -> tuple[np.ndarray, np.ndarray]:
    profits = np.mean([f.profits for f in forecasts], axis=0)
    weights = np.mean([f.weights for f in forecasts], axis=0)
    weights = np.maximum(weights, 1e-12)
    return profits.astype(float), weights.astype(float)


def _feasible_all_forecasts(x: np.ndarray, forecasts: list[ForecastEnv]) -> bool:
    for f in forecasts:
        if float(np.dot(f.weights, x)) > f.capacity + 1e-12:
            return False
    return True


def _feasible_all_envs(x: np.ndarray, envs: list[KnapsackEnvironment]) -> bool:
    return all(is_feasible(x, e) for e in envs)


def greedy_repair(x: np.ndarray, forecasts: list[ForecastEnv]) -> np.ndarray:
    """
    Drop selected items with lowest mean predicted p/w until feasible in all H forecasts.
    """
    if not forecasts:
        return x.astype(np.int8).copy()

    y = x.astype(np.int8).copy()
    p_bar, w_bar = _mean_params(forecasts)
    ratios = p_bar / w_bar

    while not _feasible_all_forecasts(y, forecasts):
        selected = np.flatnonzero(y)
        if selected.size == 0:
            break
        worst = selected[np.argmin(ratios[selected])]
        y[worst] = 0
    return y


def _as_environments(
    envs: list[KnapsackEnvironment] | list[ForecastEnv],
) -> list[KnapsackEnvironment]:
    """Normalize ForecastEnv → KnapsackEnvironment."""
    real: list[KnapsackEnvironment] = []
    for e in envs:
        if isinstance(e, ForecastEnv):
            real.append(e.as_environment())
        else:
            real.append(e)
    return real


def strict_average_fitness(
    x: np.ndarray,
    envs: list[KnapsackEnvironment] | list[ForecastEnv],
) -> float:
    """
    Strict ROOT robustness: mean profit if feasible in all environments, else 0.
    """
    if not envs:
        return 0.0
    real = _as_environments(envs)
    if not _feasible_all_envs(x, real):
        return 0.0
    return float(np.mean([profit(x, e) for e in real]))


def soft_average_fitness(
    x: np.ndarray,
    envs: list[KnapsackEnvironment] | list[ForecastEnv],
) -> float:
    """
    Soft ROOT robustness: mean of per-environment fitness, infeasible steps score 0.

    Reported alongside :func:`strict_average_fitness` to separate the cost of
    the all-or-nothing window criterion from the loss of profit itself.
    """
    if not envs:
        return 0.0
    real = _as_environments(envs)
    return float(np.mean([profit(x, e) if is_feasible(x, e) else 0.0 for e in real]))


def estimated_robustness(x: np.ndarray, forecasts: list[ForecastEnv]) -> float:
    """Strict estimated average fitness on forecast environments."""
    return strict_average_fitness(x, forecasts)
