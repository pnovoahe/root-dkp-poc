"""0-1 knapsack evaluation over enumerated bitstrings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KnapsackEnvironment:
    """One static knapsack instance (environment)."""

    profits: np.ndarray  # shape (n,)
    weights: np.ndarray  # shape (n,)
    capacity: float

    @property
    def n(self) -> int:
        return int(self.profits.shape[0])


def enumerate_solutions(n: int) -> np.ndarray:
    """Return all bitstrings as an array of shape (2^n, n), row i = binary digits of i."""
    n_sol = 1 << n
    idx = np.arange(n_sol, dtype=np.uint32)[:, None]
    shifts = np.arange(n - 1, -1, -1, dtype=np.uint32)
    return ((idx >> shifts) & 1).astype(np.int8)


def bitstring_label(x: np.ndarray) -> str:
    return "".join(str(int(b)) for b in x)


def profit(x: np.ndarray, env: KnapsackEnvironment) -> float:
    return float(np.dot(env.profits, x))


def is_feasible(x: np.ndarray, env: KnapsackEnvironment) -> bool:
    return float(np.dot(env.weights, x)) <= env.capacity + 1e-12


def fitness(x: np.ndarray, env: KnapsackEnvironment) -> float:
    """ROOT-DKP evaluation: profit if feasible, else 0."""
    return profit(x, env) if is_feasible(x, env) else 0.0


def fitness_landscape(env: KnapsackEnvironment) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Evaluate f(x, t) for all packings.

    Returns
    -------
    solutions : (2^n, n)
    values : (2^n,)
    opt_index : int
        Index of the maximum fitness (ties broken by smallest index).
    """
    solutions = enumerate_solutions(env.n)
    values = np.array([fitness(x, env) for x in solutions], dtype=float)
    opt_index = int(np.argmax(values))
    return solutions, values, opt_index
