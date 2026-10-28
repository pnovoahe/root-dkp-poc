"""Base knapsack instances using Roostapour-style generators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .knapsack import KnapsackEnvironment

# Roostapour et al. (2022) ranges
PROFIT_MIN, PROFIT_MAX = 1, 1000
WEIGHT_MIN, WEIGHT_MAX = 1, 1000
# bou-s-c profits are weight + 100, so they can reach 1100
BOU_SC_PROFIT_MAX = 1100

InstanceClass = Literal["uncorr", "bou-s-c"]


@dataclass(frozen=True)
class BaseInstance:
    profits: np.ndarray
    weights: np.ndarray
    capacity: float
    instance_class: InstanceClass = "uncorr"

    def as_environment(self) -> KnapsackEnvironment:
        return KnapsackEnvironment(
            profits=self.profits.copy(),
            weights=self.weights.copy(),
            capacity=float(self.capacity),
        )


def _half_capacity(weights: np.ndarray) -> float:
    total_w = float(np.sum(weights))
    capacity = float(np.floor(0.5 * total_w))
    return float(np.clip(capacity, 0.0, total_w))


def sample_uncorr_instance(n: int, rng: np.random.Generator) -> BaseInstance:
    """Uncorrelated: profits and weights independent U{1,...,1000}."""
    profits = rng.integers(PROFIT_MIN, PROFIT_MAX + 1, size=n).astype(float)
    weights = rng.integers(WEIGHT_MIN, WEIGHT_MAX + 1, size=n).astype(float)
    return BaseInstance(
        profits=profits,
        weights=weights,
        capacity=_half_capacity(weights),
        instance_class="uncorr",
    )


def sample_bou_sc_instance(n: int, rng: np.random.Generator) -> BaseInstance:
    """
    Bounded strongly correlated (Roostapour bou-s-c):

    weights ~ U{1,...,1000}, profits = weights + 100.
    """
    weights = rng.integers(WEIGHT_MIN, WEIGHT_MAX + 1, size=n).astype(float)
    profits = weights + 100.0
    return BaseInstance(
        profits=profits,
        weights=weights,
        capacity=_half_capacity(weights),
        instance_class="bou-s-c",
    )


def sample_instance(
    n: int,
    rng: np.random.Generator,
    instance_class: InstanceClass = "bou-s-c",
) -> BaseInstance:
    if instance_class == "uncorr":
        return sample_uncorr_instance(n, rng)
    if instance_class == "bou-s-c":
        return sample_bou_sc_instance(n, rng)
    raise ValueError(f"Unknown instance class: {instance_class}")


def profit_bounds(instance_class: InstanceClass) -> tuple[float, float]:
    if instance_class == "bou-s-c":
        return float(PROFIT_MIN), float(BOU_SC_PROFIT_MAX)
    return float(PROFIT_MIN), float(PROFIT_MAX)
