"""Rolling forecast evaluation on scalar series via capacity-only history."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from tqdm import tqdm

from ..forecasting.base import BasePredictor
from ..forecasting.oracle import OraclePredictor
from ..forecasting.registry import PREDICTOR_NAMES, create_predictor
from ..knapsack import KnapsackEnvironment
from ..problem.environment import EnvironmentHistory
from .series import SIGMA_RATIOS, generate_scalar_series


def _dummy_item_vectors(n_items: int = 2) -> tuple[np.ndarray, np.ndarray]:
    profits = np.full(n_items, 10.0, dtype=float)
    weights = np.full(n_items, 1.0, dtype=float)
    return profits, weights


def history_from_series(series: np.ndarray, end_inclusive: int) -> EnvironmentHistory:
    """Build capacity-only history from φ[0 .. end_inclusive]."""
    profits, weights = _dummy_item_vectors()
    hist = EnvironmentHistory()
    for t in range(end_inclusive + 1):
        hist.append(
            KnapsackEnvironment(
                profits=profits.copy(),
                weights=weights.copy(),
                capacity=float(series[t]),
            )
        )
    return hist


def _extend_history(hist: EnvironmentHistory, series: np.ndarray, t: int) -> None:
    """Append φ[t] onto an existing history that already holds φ[0..t-1]."""
    profits, weights = _dummy_item_vectors()
    hist.append(
        KnapsackEnvironment(
            profits=profits.copy(),
            weights=weights.copy(),
            capacity=float(series[t]),
        )
    )


class _ScalarOracleEnv:
    """Minimal env duck-type so OraclePredictor can peek true φ futures."""

    def __init__(self, series: np.ndarray, t: int) -> None:
        self.series = series
        self.t = t
        profits, weights = _dummy_item_vectors()
        self._pw = (profits, weights)

    def future_environments(self, H: int) -> list[KnapsackEnvironment]:
        profits, weights = self._pw
        out: list[KnapsackEnvironment] = []
        for h in range(H):
            idx = self.t + h
            if idx >= len(self.series):
                idx = len(self.series) - 1
            out.append(
                KnapsackEnvironment(
                    profits=profits.copy(),
                    weights=weights.copy(),
                    capacity=float(self.series[idx]),
                )
            )
        return out


@dataclass
class RollingResult:
    predictor: str
    sigma_ratio: float
    H: int
    seed: int
    mae: float
    rmse: float
    n_origins: int


def _predict_capacities(
    predictor: BasePredictor,
    hist: EnvironmentHistory,
    series: np.ndarray,
    t: int,
    H: int,
) -> np.ndarray:
    """Return forecast capacities for indices t .. t+H-1."""
    changing = frozenset({"C"})
    if isinstance(predictor, OraclePredictor):
        predictor.bind(_ScalarOracleEnv(series, t))  # type: ignore[arg-type]
    forecasts = predictor.predict(hist, H, changing)
    return np.asarray([f.capacity for f in forecasts], dtype=float)


def rolling_errors(
    series: np.ndarray,
    predictor: BasePredictor,
    H: int,
    *,
    burn_in: int | None = None,
    period: float = 4.0,
) -> tuple[float, float, int]:
    """
    Rolling MAE / RMSE of predictive skill.

    Predictors return hats for (t .. t+H-1) with h=0 = current.
    We score future steps only:
      - H == 1: call predict(H=2) and score h=1 (one-step ahead)
      - H  > 1: score h=1 .. H-1 against true φ_{t+h}
    """
    k = max(1, int(round(period)))
    if burn_in is None:
        burn_in = max(2 * k, 8)

    score_H = 2 if H == 1 else H
    max_h = 1 if H == 1 else (H - 1)
    T = len(series)
    abs_err: list[float] = []
    sq_err: list[float] = []
    n_origins = 0

    last_t = T - 1 - max_h
    if burn_in > last_t:
        return float("nan"), float("nan"), 0

    # Incremental history: start at burn_in
    hist = history_from_series(series, burn_in)
    for t in range(burn_in, last_t + 1):
        if t > burn_in:
            _extend_history(hist, series, t)
        hats = _predict_capacities(predictor, hist, series, t, score_H)
        for h in range(1, max_h + 1):
            truth = float(series[t + h])
            pred = float(hats[h])
            e = pred - truth
            abs_err.append(abs(e))
            sq_err.append(e * e)
        n_origins += 1

    if not abs_err:
        return float("nan"), float("nan"), 0
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(sq_err)))
    return mae, rmse, n_origins


def _eval_job(payload: tuple) -> RollingResult:
    """Worker: one (sigma, seed, H, predictor) cell."""
    sigma_ratio, seed, H, name, T, period = payload
    series = generate_scalar_series(
        T=T,
        period=period,
        sigma_ratio=sigma_ratio,
        seed=seed,
    )
    pred = create_predictor(name, period=period)
    mae, rmse, n_origins = rolling_errors(series, pred, H, period=period)
    return RollingResult(
        predictor=name,
        sigma_ratio=float(sigma_ratio),
        H=int(H),
        seed=int(seed),
        mae=mae,
        rmse=rmse,
        n_origins=n_origins,
    )


def _job_list(
    *,
    T: int,
    n_runs: int,
    Hs: tuple[int, ...],
    sigma_ratios: tuple[float, ...],
    period: float,
    seed_base: int,
    predictors: tuple[str, ...],
) -> list[tuple]:
    jobs: list[tuple] = []
    for sigma_ratio in sigma_ratios:
        for seed_offset in range(n_runs):
            seed = seed_base + seed_offset
            for H in Hs:
                for name in predictors:
                    jobs.append((float(sigma_ratio), int(seed), int(H), name, int(T), float(period)))
    return jobs


def evaluate_all(
    *,
    T: int = 100,
    n_runs: int = 30,
    Hs: tuple[int, ...] = (1, 3, 5),
    sigma_ratios: tuple[float, ...] = SIGMA_RATIOS,
    period: float = 4.0,
    seed_base: int = 0,
    predictors: tuple[str, ...] = PREDICTOR_NAMES,
    n_jobs: int | None = None,
    show_progress: bool = True,
) -> list[RollingResult]:
    """
    Paired evaluation (same series seed across predictors).

    Parallelized over (σ, seed, H, predictor) with a tqdm progress bar.
    """
    import os

    jobs = _job_list(
        T=T,
        n_runs=n_runs,
        Hs=Hs,
        sigma_ratios=sigma_ratios,
        period=period,
        seed_base=seed_base,
        predictors=predictors,
    )
    if n_jobs is None:
        n_jobs = max(1, (os.cpu_count() or 2) - 1)
    n_jobs = max(1, int(n_jobs))

    results: list[RollingResult] = []
    if n_jobs == 1:
        iterator: Iterable = jobs
        if show_progress:
            iterator = tqdm(jobs, desc="forecast eval", unit="job")
        for payload in iterator:
            results.append(_eval_job(payload))
        return results

    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        futures = [pool.submit(_eval_job, job) for job in jobs]
        iterator = as_completed(futures)
        if show_progress:
            iterator = tqdm(
                iterator,
                total=len(futures),
                desc=f"forecast eval ({n_jobs} workers)",
                unit="job",
            )
        for fut in iterator:
            results.append(fut.result())
    return results
