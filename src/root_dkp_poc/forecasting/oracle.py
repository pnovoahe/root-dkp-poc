"""Oracle predictor with perfect future knowledge."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import BasePredictor, ForecastEnv

if TYPE_CHECKING:
    from ..problem.environment import DynamicKnapsackEnvironment, EnvironmentHistory


class OraclePredictor(BasePredictor):
    """Deterministic access to true future environments (theoretical ceiling)."""

    name = "oracle"

    def __init__(self, period: float = 4.0, env: DynamicKnapsackEnvironment | None = None) -> None:
        super().__init__(period=period)
        self._env = env

    def bind(self, env: DynamicKnapsackEnvironment) -> None:
        self._env = env

    def predict(
        self,
        history: EnvironmentHistory,
        H: int,
        changing: frozenset[str],
    ) -> list[ForecastEnv]:
        if self._env is None:
            raise RuntimeError("OraclePredictor requires bind(env) before predict().")
        # Ignore history/changing: return true E_t .. E_{t+H-1} (clipped).
        envs = self._env.future_environments(H)
        # If sequence ends early, pad with last available env.
        if not envs:
            raise RuntimeError("Oracle has no environments to return.")
        while len(envs) < H:
            envs.append(envs[-1])
        return [
            ForecastEnv(profits=e.profits.copy(), weights=e.weights.copy(), capacity=float(e.capacity))
            for e in envs[:H]
        ]
