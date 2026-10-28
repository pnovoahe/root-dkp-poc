"""Exact / near-exact solvers for strict multi-horizon ROOT-DKP average fitness."""

from __future__ import annotations

import numpy as np

from ..knapsack import KnapsackEnvironment
from .repair import strict_average_fitness


def _weights_equal(envs: list[KnapsackEnvironment], tol: float = 1e-9) -> bool:
    if len(envs) <= 1:
        return True
    w0 = envs[0].weights
    return all(np.allclose(e.weights, w0, atol=tol, rtol=0.0) for e in envs[1:])


def _knapsack_dp(
    profits: np.ndarray,
    weights: np.ndarray,
    capacity: float,
) -> np.ndarray:
    """Classic 0-1 DP; returns binary packing. Weights/capacity floored to ints."""
    n = int(profits.shape[0])
    w_int = np.maximum(0, np.floor(weights + 1e-12).astype(int))
    C = int(max(0, np.floor(capacity + 1e-12)))
    x = np.zeros(n, dtype=np.int8)
    if C <= 0 or n == 0:
        return x

    dp = np.zeros(C + 1, dtype=float)
    keep = np.zeros((n, C + 1), dtype=np.int8)

    for i in range(n):
        wi = int(w_int[i])
        pi = float(profits[i])
        if wi <= 0:
            if pi > 0:
                keep[i, :] = 1
                dp = dp + pi
            continue
        for c in range(C, wi - 1, -1):
            cand = dp[c - wi] + pi
            if cand > dp[c]:
                dp[c] = cand
                keep[i, c] = 1

    c = C
    for i in range(n - 1, -1, -1):
        wi = int(w_int[i])
        if keep[i, c]:
            x[i] = 1
            if wi > 0:
                c -= wi
    return x


def _greedy_multi(envs: list[KnapsackEnvironment]) -> np.ndarray:
    """Feasible packing by mean p / mean w density under all H constraints."""
    n = envs[0].n
    W = np.stack([e.weights for e in envs], axis=0)
    rem = np.array([e.capacity for e in envs], dtype=float)
    p_bar = np.mean([e.profits for e in envs], axis=0)
    mw = np.maximum(W.mean(axis=0), 1e-12)
    order = np.argsort(-(p_bar / mw))
    x = np.zeros(n, dtype=np.int8)
    for i in order:
        wi = W[:, i]
        if np.all(wi <= rem + 1e-12):
            x[i] = 1
            rem = rem - wi
    return x


def _knapsack_milp(envs: list[KnapsackEnvironment], time_limit: float = 1.0) -> np.ndarray:
    """HiGHS MILP; returns best feasible found within time_limit (near-exact)."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    n = envs[0].n
    p_bar = np.mean([e.profits for e in envs], axis=0)
    A = np.vstack([e.weights for e in envs])
    b = np.array([e.capacity for e in envs], dtype=float)
    greedy = _greedy_multi(envs)
    res = milp(
        c=-p_bar,
        constraints=LinearConstraint(A, -np.inf, b),
        bounds=Bounds(0, 1),
        integrality=np.ones(n, dtype=int),
        options={"time_limit": float(time_limit)},
    )
    if res.x is not None:
        x_milp = (np.asarray(res.x) >= 0.5).astype(np.int8)
        fa_m = strict_average_fitness(x_milp, envs)
        fa_g = strict_average_fitness(greedy, envs)
        return x_milp if fa_m >= fa_g else greedy
    return greedy


def solve_strict_root(
    envs: list[KnapsackEnvironment],
    *,
    milp_time_limit: float = 0.25,
) -> tuple[np.ndarray, float]:
    """
    Maximizer of strict multi-horizon average fitness.

    Exact DP when item weights are constant across the horizon; otherwise
    HiGHS MILP with a short time limit (near-exact; always ≥ greedy).
    """
    if not envs:
        return np.zeros(0, dtype=np.int8), 0.0

    if _weights_equal(envs):
        p_bar = np.mean([e.profits for e in envs], axis=0)
        w = envs[0].weights.astype(float)
        c_min = float(min(e.capacity for e in envs))
        x = _knapsack_dp(p_bar, w, c_min)
    else:
        x = _knapsack_milp(envs, time_limit=float(milp_time_limit))

    fa = strict_average_fitness(x, envs)
    return x.astype(np.int8), float(fa)
