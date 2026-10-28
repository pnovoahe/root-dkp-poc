"""Additive uniform capacity paths as in Roostapour et al. (2022)."""

from __future__ import annotations

import numpy as np

from ..instance import BaseInstance
from ..knapsack import KnapsackEnvironment


def generate_roostapour_capacity_sequence(
    base: BaseInstance,
    n_envs: int,
    r: float,
    rng: np.random.Generator,
) -> list[KnapsackEnvironment]:
    """
    Keep profits and weights fixed; add U[-r, r] to C every environment.

    Capacity is clipped to [0, sum w] and rounded to an integer so the
    0-1 DP optimum is well-defined.
    """
    n_envs = int(n_envs)
    if n_envs < 1:
        raise ValueError("n_envs must be >= 1")
    total_w = float(np.sum(base.weights))
    lo, hi = 0.0, total_w
    c = float(np.clip(np.rint(base.capacity), lo, hi))
    profits = base.profits.astype(float)
    weights = base.weights.astype(float)
    out: list[KnapsackEnvironment] = []
    for t in range(n_envs):
        out.append(
            KnapsackEnvironment(
                profits=profits.copy(),
                weights=weights.copy(),
                capacity=float(c),
            )
        )
        if t + 1 < n_envs:
            delta = float(rng.uniform(-float(r), float(r)))
            c = float(np.clip(np.rint(c + delta), lo, hi))
    return out
