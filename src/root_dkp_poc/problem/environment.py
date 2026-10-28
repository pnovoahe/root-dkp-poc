"""Online Dynamic Knapsack environment with white-box change masks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..dynamics import (
    CHANGING_COMPONENTS,
    ChangeTarget,
    component_amplitudes,
    default_amplitude,
    generate_environment_sequence,
)
from ..instance import BaseInstance, InstanceClass, sample_instance
from ..knapsack import KnapsackEnvironment, fitness


@dataclass
class EnvironmentHistory:
    """Observed environments up to (and including) the current time index."""

    capacities: list[float] = field(default_factory=list)
    profits: list[np.ndarray] = field(default_factory=list)
    weights: list[np.ndarray] = field(default_factory=list)

    def append(self, env: KnapsackEnvironment) -> None:
        self.capacities.append(float(env.capacity))
        self.profits.append(env.profits.copy())
        self.weights.append(env.weights.copy())

    def __len__(self) -> int:
        return len(self.capacities)


class DynamicKnapsackEnvironment:
    """
    Pre-generated seasonal + noise trajectory with online stepping.

    ``n_deploy`` environments are used for optimization/deployment.
    ``n_envs = n_deploy + H_pad - 1`` (or explicit ``n_envs``) may include
    trailing padding so true average fitness at the last deployment has a
    full horizon of real futures.
    """

    def __init__(
        self,
        n: int = 50,
        n_envs: int | None = None,
        n_deploy: int | None = None,
        target: ChangeTarget = "C",
        period: float = 4.0,
        sigma_ratio: float = 0.0,
        instance_class: InstanceClass = "bou-s-c",
        seed: int = 0,
        H_pad: int = 1,
    ) -> None:
        self.n = int(n)
        if n_deploy is None and n_envs is None:
            n_deploy = 50
            n_envs = n_deploy + max(1, int(H_pad)) - 1
        elif n_deploy is None:
            n_envs = int(n_envs)  # type: ignore[arg-type]
            n_deploy = n_envs
        elif n_envs is None:
            n_deploy = int(n_deploy)
            n_envs = n_deploy + max(1, int(H_pad)) - 1
        else:
            n_deploy = int(n_deploy)
            n_envs = int(n_envs)
            if n_envs < n_deploy:
                raise ValueError("n_envs must be >= n_deploy")

        self.n_deploy = n_deploy
        self.n_envs = n_envs
        self.target: ChangeTarget = target
        self.period = float(period)
        self.sigma_ratio = float(sigma_ratio)
        self.instance_class = instance_class
        self.seed = int(seed)

        self.changing_components: frozenset[str] = CHANGING_COMPONENTS[target]
        self.base: BaseInstance | None = None
        self.sequence: list[KnapsackEnvironment] = []
        self.t: int = 0
        self.history = EnvironmentHistory()
        self._reset(seed)

    def _reset(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.base = sample_instance(self.n, rng, self.instance_class)
        amps = component_amplitudes(self.target, self.base)
        ref_amp = default_amplitude(self.target, self.base)
        self.sequence = generate_environment_sequence(
            base=self.base,
            target=self.target,
            n_envs=self.n_envs,
            sigma=self.sigma_ratio * ref_amp,
            amplitude=ref_amp,
            period=self.period,
            rng=rng,
            sigma_ratio=self.sigma_ratio,
        )
        self.t = 0
        self.history = EnvironmentHistory()
        self.history.append(self.sequence[0])
        self._amps = amps

    def reset(self, seed: int | None = None) -> KnapsackEnvironment:
        if seed is not None:
            self.seed = int(seed)
        self._reset(self.seed)
        return self.current

    @property
    def current(self) -> KnapsackEnvironment:
        return self.sequence[self.t]

    @property
    def done(self) -> bool:
        """True once the last *deployment* environment has been reached."""
        return self.t >= self.n_deploy - 1

    def advance(self) -> KnapsackEnvironment:
        """Move to the next deployment environment and append it to history."""
        if self.done:
            raise RuntimeError("No further deployment environments.")
        self.t += 1
        self.history.append(self.sequence[self.t])
        return self.current

    def peek_future(self, h: int) -> KnapsackEnvironment:
        """Absolute environment at index ``self.t + h`` (Oracle only)."""
        idx = self.t + h
        if idx < 0 or idx >= self.n_envs:
            raise IndexError(f"Future index {idx} out of range [0, {self.n_envs}).")
        return self.sequence[idx]

    def future_environments(self, H: int) -> list[KnapsackEnvironment]:
        """Real environments ``E_t, ..., E_{t+H-1}`` (may use padding past n_deploy)."""
        end = min(self.t + H, self.n_envs)
        return self.sequence[self.t : end]

    def true_average_fitness(self, x: np.ndarray, H: int) -> float:
        """
        Strict multi-horizon average fitness on real futures.

        Returns mean profit if ``x`` is feasible in all H environments, else 0.
        """
        from ..search.repair import strict_average_fitness

        envs = self.future_environments(H)
        return strict_average_fitness(x, envs)

    def true_soft_average_fitness(self, x: np.ndarray, H: int) -> float:
        """Soft multi-horizon average fitness: infeasible steps score 0."""
        from ..search.repair import soft_average_fitness

        return soft_average_fitness(x, self.future_environments(H))

    def window_feasible(self, x: np.ndarray, H: int) -> bool:
        """True iff ``x`` is feasible in every environment of the real window."""
        from ..knapsack import is_feasible

        envs = self.future_environments(H)
        return bool(envs) and all(is_feasible(x, e) for e in envs)

    def feasibility_rate(self, x: np.ndarray, H: int) -> float:
        from ..knapsack import is_feasible

        envs = self.future_environments(H)
        if not envs:
            return 0.0
        return float(np.mean([1.0 if is_feasible(x, e) else 0.0 for e in envs]))
