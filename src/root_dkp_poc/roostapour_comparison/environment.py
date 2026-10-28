"""Capacity-only DKP environment that does not touch the Fu-style generator."""

from __future__ import annotations

import numpy as np

from ..instance import InstanceClass, sample_instance
from ..problem.environment import DynamicKnapsackEnvironment, EnvironmentHistory
from .capacity import generate_roostapour_capacity_sequence


class RoostapourCapacityEnvironment(DynamicKnapsackEnvironment):
    """Same online API as DynamicKnapsackEnvironment; C-path is Roostapour."""

    def __init__(
        self,
        n: int = 100,
        n_deploy: int = 20,
        r: float = 2000.0,
        instance_class: InstanceClass = "bou-s-c",
        seed: int = 0,
    ) -> None:
        self.r = float(r)
        super().__init__(
            n=n,
            n_deploy=n_deploy,
            n_envs=n_deploy,
            target="C",
            period=4.0,
            sigma_ratio=0.0,
            instance_class=instance_class,
            seed=seed,
            H_pad=1,
        )

    def _reset(self, seed: int) -> None:
        rng = np.random.default_rng(int(seed))
        self.base = sample_instance(self.n, rng, self.instance_class)
        self.sequence = generate_roostapour_capacity_sequence(
            self.base, n_envs=self.n_envs, r=self.r, rng=rng
        )
        self.t = 0
        self.history = EnvironmentHistory()
        self.history.append(self.sequence[0])
        self._amps = {}
