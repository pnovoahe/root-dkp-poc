"""Literature-inspired estimated-robustness surrogates for ROOT-DKP."""

from __future__ import annotations

from typing import Literal

import numpy as np

from ..forecasting.base import ForecastEnv
from ..knapsack import profit
from .repair import soft_average_fitness, strict_average_fitness

FitnessMode = Literal["strict", "soft_penalty", "biobj", "scenario"]


def soft_penalty_fitness(
    x: np.ndarray,
    forecasts: list[ForecastEnv],
    gamma: float,
) -> float:
    """
    Soft risk penalty (SRP): mean predicted profit minus graded overload.

    R_SRP(x) = (1/W) Σ_h p̂_hᵀx − γ Σ_h max(0, ŵ_hᵀx − Ĉ_h).
    Does not hard-zero on infeasibility (unlike R̂_strict).
    """
    if not forecasts:
        return 0.0
    g = float(gamma)
    mean_profit = float(np.mean([float(np.dot(f.profits, x)) for f in forecasts]))
    overload = 0.0
    for f in forecasts:
        overload += max(0.0, float(np.dot(f.weights, x)) - float(f.capacity))
    return mean_profit - g * overload


def biobj_objectives(
    x: np.ndarray,
    forecasts: list[ForecastEnv],
) -> tuple[float, float]:
    """
    Multi-objectivization: (soft mean profit, feasibility count) on forecasts.

    f1 = soft average profit (infeasible steps score 0);
    f2 = number of forecast environments in which x is feasible.
    """
    if not forecasts:
        return 0.0, 0.0
    f1 = soft_average_fitness(x, forecasts)
    f2 = 0.0
    for f in forecasts:
        if float(np.dot(f.weights, x)) <= float(f.capacity) + 1e-12:
            f2 += 1.0
    return float(f1), float(f2)


def _dominates(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Pareto dominance for maximisation of both objectives."""
    return (a[0] >= b[0] and a[1] >= b[1]) and (a[0] > b[0] or a[1] > b[1])


def biobj_tournament_better(
    fa: tuple[float, float],
    fb: tuple[float, float],
) -> bool:
    """True if fa is preferred to fb (dominates, else higher f2, else higher f1)."""
    if _dominates(fa, fb):
        return True
    if _dominates(fb, fa):
        return False
    if fa[1] != fb[1]:
        return fa[1] > fb[1]
    return fa[0] > fb[0]


def residual_scales(
    history_profits: list[np.ndarray],
    history_weights: list[np.ndarray],
    history_caps: list[float],
    changing: frozenset[str],
    floor_rel: float = 0.02,
) -> tuple[float, float, float]:
    """
    Scalar residual scales from successive differences in history.

    Returns (σ_p, σ_w, σ_C) used as i.i.d. Gaussian noise std for scenarios.
    """
    L = len(history_caps)
    if L < 2:
        p0 = history_profits[-1] if history_profits else np.ones(1)
        w0 = history_weights[-1] if history_weights else np.ones(1)
        c0 = float(history_caps[-1]) if history_caps else 1.0
        return (
            max(floor_rel * float(np.mean(np.abs(p0))), 1e-6),
            max(floor_rel * float(np.mean(np.abs(w0))), 1e-6),
            max(floor_rel * abs(c0), 1e-6),
        )

    def _std_diff_vecs(seq: list[np.ndarray]) -> float:
        diffs = [np.asarray(seq[i], float) - np.asarray(seq[i - 1], float) for i in range(1, len(seq))]
        stacked = np.stack(diffs, axis=0)
        return float(np.std(stacked))

    def _std_diff_scalar(seq: list[float]) -> float:
        d = np.diff(np.asarray(seq, dtype=float))
        return float(np.std(d)) if d.size else 0.0

    p0 = history_profits[-1]
    w0 = history_weights[-1]
    c0 = float(history_caps[-1])
    sig_p = _std_diff_vecs(history_profits) if "p" in changing else 0.0
    sig_w = _std_diff_vecs(history_weights) if "w" in changing else 0.0
    sig_c = _std_diff_scalar(history_caps) if "C" in changing else 0.0
    sig_p = max(sig_p, floor_rel * float(np.mean(np.abs(p0))))
    sig_w = max(sig_w, floor_rel * float(np.mean(np.abs(w0))))
    sig_c = max(sig_c, floor_rel * abs(c0))
    return sig_p, sig_w, sig_c


def sample_scenario_forecasts(
    forecasts: list[ForecastEnv],
    sig_p: float,
    sig_w: float,
    sig_c: float,
    rng: np.random.Generator,
) -> list[ForecastEnv]:
    """One residual perturbation of a point-forecast window.

    The current environment (``forecasts[0]``, horizon ``h=0``) is kept exact
    and is not perturbed, matching the safety-margin convention. Independent
    Gaussian residual noise is applied only to future steps ``h >= 1``.
    """
    if not forecasts:
        return []
    f0 = forecasts[0]
    out: list[ForecastEnv] = [
        ForecastEnv(
            profits=np.asarray(f0.profits, dtype=float).copy(),
            weights=np.asarray(f0.weights, dtype=float).copy(),
            capacity=float(f0.capacity),
        )
    ]
    for f in forecasts[1:]:
        p = np.maximum(
            np.asarray(f.profits, dtype=float) + rng.normal(0.0, sig_p, size=f.profits.shape),
            1e-8,
        )
        w = np.maximum(
            np.asarray(f.weights, dtype=float) + rng.normal(0.0, sig_w, size=f.weights.shape),
            1e-8,
        )
        c = max(float(f.capacity) + float(rng.normal(0.0, sig_c)), 1e-8)
        out.append(ForecastEnv(profits=p, weights=w, capacity=c))
    return out


def scenario_fitness(
    x: np.ndarray,
    forecasts: list[ForecastEnv],
    *,
    K: int,
    alpha: float,
    sig_p: float,
    sig_w: float,
    sig_c: float,
    rng: np.random.Generator,
) -> float:
    """
    Chance-style scenario fitness on residual futures around the point forecast.

    Accept if at least (1−α)K scenarios are fully window-feasible; then return
    the mean over feasible scenarios of mean window profit; else 0.
    """
    if not forecasts or K <= 0:
        return 0.0
    need = int(np.ceil((1.0 - float(alpha)) * int(K)))
    need = max(1, min(need, int(K)))
    feasible_profits: list[float] = []
    for _ in range(int(K)):
        scen = sample_scenario_forecasts(forecasts, sig_p, sig_w, sig_c, rng)
        if strict_average_fitness(x, scen) > 0.0:
            feasible_profits.append(
                float(np.mean([profit(x, s.as_environment()) for s in scen]))
            )
    if len(feasible_profits) < need:
        return 0.0
    return float(np.mean(feasible_profits))
