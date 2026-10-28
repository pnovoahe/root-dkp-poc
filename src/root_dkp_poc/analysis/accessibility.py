"""Offline accessibility of the robust-feasible region around ROOT targets."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np

from ..knapsack import KnapsackEnvironment
from ..search.repair import greedy_repair, strict_average_fitness


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.sum(np.asarray(a, dtype=np.int8) != np.asarray(b, dtype=np.int8)))


def zero_density(
    x_star: np.ndarray,
    envs: list[KnapsackEnvironment],
    k: int,
) -> float:
    """
    Fraction of Hamming-k neighbours of ``x_star`` with R_strict = 0.

    Full enumeration for small k (k=1 → n, k=2 → n(n-1)/2).
    """
    x = np.asarray(x_star, dtype=np.int8)
    n = int(x.shape[0])
    if k < 1 or k > n or not envs:
        return float("nan")
    zeros = 0
    total = 0
    for idxs in combinations(range(n), k):
        y = x.copy()
        for i in idxs:
            y[i] = 1 - y[i]
        total += 1
        if strict_average_fitness(y, envs) <= 0.0:
            zeros += 1
    return float(zeros / total) if total else float("nan")


def _path_stats(
    x_from: np.ndarray,
    x_to: np.ndarray,
    envs: list[KnapsackEnvironment],
    bit_order: np.ndarray,
) -> dict[str, float]:
    """Walk a shortest Hamming path; record zero/positive structure."""
    y = np.asarray(x_from, dtype=np.int8).copy()
    target = np.asarray(x_to, dtype=np.int8)
    zeros = 0
    positives = 0
    best_r = 0.0
    longest_zero = 0
    cur_zero = 0
    improving = 0
    prev_r = strict_average_fitness(y, envs)
    for i in bit_order:
        if y[i] == target[i]:
            continue
        y[i] = target[i]
        r = strict_average_fitness(y, envs)
        if r <= 0.0:
            zeros += 1
            cur_zero += 1
            longest_zero = max(longest_zero, cur_zero)
        else:
            positives += 1
            cur_zero = 0
            best_r = max(best_r, r)
        if r > prev_r + 1e-12:
            improving += 1
        prev_r = r
    steps = zeros + positives
    return {
        "zero_frac": float(zeros / steps) if steps else 0.0,
        "positive_frac": float(positives / steps) if steps else 0.0,
        "best_r": float(best_r),
        "longest_zero_run": float(longest_zero),
        "improving_steps": float(improving),
        "path_accessible": 1.0 if positives > 0 else 0.0,
    }


def path_accessibility(
    x_prev: np.ndarray,
    x_curr: np.ndarray,
    envs: list[KnapsackEnvironment],
    *,
    n_paths: int = 50,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Sample random shortest Hamming paths between consecutive robust targets."""
    rng = rng or np.random.default_rng()
    a = np.asarray(x_prev, dtype=np.int8)
    b = np.asarray(x_curr, dtype=np.int8)
    diff = np.flatnonzero(a != b)
    d = int(diff.size)
    if d == 0:
        return {
            "mean_zero_frac": 0.0,
            "mean_positive_frac": 1.0,
            "mean_best_r": float(strict_average_fitness(b, envs)),
            "mean_longest_zero_run": 0.0,
            "mean_improving_steps": 0.0,
            "path_accessible_rate": 1.0,
            "d_R": 0.0,
        }
    rows: list[dict[str, float]] = []
    for _ in range(int(n_paths)):
        order = diff.copy()
        rng.shuffle(order)
        rows.append(_path_stats(a, b, envs, order))
    return {
        "mean_zero_frac": float(np.mean([r["zero_frac"] for r in rows])),
        "mean_positive_frac": float(np.mean([r["positive_frac"] for r in rows])),
        "mean_best_r": float(np.mean([r["best_r"] for r in rows])),
        "mean_longest_zero_run": float(np.mean([r["longest_zero_run"] for r in rows])),
        "mean_improving_steps": float(np.mean([r["improving_steps"] for r in rows])),
        "path_accessible_rate": float(np.mean([r["path_accessible"] for r in rows])),
        "d_R": float(d),
    }


def mutation_accessibility(
    x_prev: np.ndarray,
    x_curr: np.ndarray,
    envs: list[KnapsackEnvironment],
    *,
    n_mut: int = 500,
    pm: float | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """
    Bit-flip offspring from previous robust target, repaired on the new window.

    Estimates Pr(R_strict > 0) and Pr(distance to current target decreases).
    """
    from ..forecasting.base import ForecastEnv

    rng = rng or np.random.default_rng()
    parent = np.asarray(x_prev, dtype=np.int8)
    target = np.asarray(x_curr, dtype=np.int8)
    n = int(parent.shape[0])
    rate = float(1.0 / n if pm is None else pm)
    d0 = hamming(parent, target)
    forecasts = [
        ForecastEnv(
            profits=e.profits.copy(),
            weights=e.weights.copy(),
            capacity=float(e.capacity),
        )
        for e in envs
    ]

    pos = 0
    closer = 0
    for _ in range(int(n_mut)):
        y = parent.copy()
        flips = rng.random(n) < rate
        y[flips] = 1 - y[flips]
        y = greedy_repair(y, forecasts)
        r = strict_average_fitness(y, envs)
        if r > 0.0:
            pos += 1
        if hamming(y, target) < d0:
            closer += 1
    return {
        "p_positive": float(pos / n_mut) if n_mut else float("nan"),
        "p_closer": float(closer / n_mut) if n_mut else float("nan"),
        "d0": float(d0),
    }


def cliff_exposure(zero_density_1: float, mean_path_zero_frac: float) -> float:
    return 0.5 * float(zero_density_1) + 0.5 * float(mean_path_zero_frac)


def analyse_change(
    x_prev: np.ndarray,
    x_curr: np.ndarray,
    envs: list[KnapsackEnvironment],
    *,
    n_paths: int = 50,
    n_mut: int = 500,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Full accessibility bundle for one deployment change t-1 → t."""
    rng = rng or np.random.default_rng()
    zd1 = zero_density(x_curr, envs, k=1)
    zd2 = zero_density(x_curr, envs, k=2)
    paths = path_accessibility(x_prev, x_curr, envs, n_paths=n_paths, rng=rng)
    mut = mutation_accessibility(x_prev, x_curr, envs, n_mut=n_mut, rng=rng)
    ce = cliff_exposure(zd1, paths["mean_zero_frac"])
    return {
        "zero_density_1": zd1,
        "zero_density_2": zd2,
        "cliff_exposure": ce,
        **{f"path_{k}": v for k, v in paths.items()},
        **{f"mut_{k}": v for k, v in mut.items()},
    }
