"""Declarative experiment configs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from typing import Any, Iterator

from ..dynamics import ChangeTarget
from ..forecasting.registry import PREDICTOR_NAMES
from ..instance import InstanceClass


@dataclass(frozen=True)
class RunConfig:
    """One experimental cell (shared across predictors in a paired run)."""

    n: int = 50
    n_deploy: int = 50
    H: int = 2
    tau: int = 500
    target: ChangeTarget = "C"
    sigma_ratio: float = 0.0
    period: float = 4.0
    instance_class: InstanceClass = "bou-s-c"
    pop_size: int = 50
    immigrant_frac: float = 0.2
    n_runs: int = 20
    seed_base: int = 42
    predictors: tuple[str, ...] = PREDICTOR_NAMES
    margin: float = 0.0
    fitness_mode: str = "strict"
    soft_gamma: float = 50.0
    scenario_K: int = 20
    scenario_alpha: float = 0.1
    record_gen_metrics: bool = False
    record_forecasts: bool = False

    @property
    def n_envs(self) -> int:
        """Sequence length including H-padding after the last deployment."""
        return int(self.n_deploy) + int(self.H) - 1

    def seeds(self) -> list[int]:
        return [self.seed_base + i for i in range(self.n_runs)]

    def label(self) -> str:
        stem = (
            f"n{self.n}_H{self.H}_tau{self.tau}_{self.target}"
            f"_sig{self.sigma_ratio:g}_P{self.period:g}"
        )
        if self.margin > 0:
            stem = f"{stem}_m{self.margin:g}"
        mode = str(self.fitness_mode or "strict")
        if mode != "strict":
            stem = f"{stem}_fm{mode}"
            if mode == "soft_penalty":
                stem = f"{stem}_g{self.soft_gamma:g}"
            elif mode == "scenario":
                stem = (
                    f"{stem}_K{int(self.scenario_K)}"
                    f"_a{self.scenario_alpha:g}"
                )
        return stem

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["predictors"] = list(self.predictors)
        d["n_envs"] = self.n_envs
        return d


@dataclass(frozen=True)
class SweepConfig:
    """Cartesian product of experimental factors."""

    n: int = 50
    n_deploy: int = 50
    Hs: tuple[int, ...] = (2, 6, 10)
    taus: tuple[int, ...] = (10, 30, 50)
    targets: tuple[ChangeTarget, ...] = ("C", "p", "w", "comb")
    sigma_ratios: tuple[float, ...] = (0.0, 0.5, 2.0)
    period: float = 4.0
    instance_class: InstanceClass = "bou-s-c"
    pop_size: int = 50
    immigrant_frac: float = 0.2
    n_runs: int = 20
    seed_base: int = 42
    predictors: tuple[str, ...] = PREDICTOR_NAMES
    margins: tuple[float, ...] = (0.0,)
    fitness_modes: tuple[str, ...] = ("strict",)
    soft_gamma: float = 50.0
    scenario_K: int = 20
    scenario_alpha: float = 0.1
    record_gen_metrics: bool = False
    record_forecasts: bool = False

    def iter_runs(self) -> Iterator[RunConfig]:
        for H, tau, target, sigma, margin, mode in product(
            self.Hs,
            self.taus,
            self.targets,
            self.sigma_ratios,
            self.margins,
            self.fitness_modes,
        ):
            yield RunConfig(
                n=self.n,
                n_deploy=self.n_deploy,
                H=H,
                tau=tau,
                target=target,
                sigma_ratio=sigma,
                period=self.period,
                instance_class=self.instance_class,
                pop_size=self.pop_size,
                immigrant_frac=self.immigrant_frac,
                n_runs=self.n_runs,
                seed_base=self.seed_base,
                predictors=self.predictors,
                margin=margin,
                fitness_mode=mode,
                soft_gamma=self.soft_gamma,
                scenario_K=self.scenario_K,
                scenario_alpha=self.scenario_alpha,
                record_gen_metrics=self.record_gen_metrics,
                record_forecasts=self.record_forecasts,
            )

    def __len__(self) -> int:
        return (
            len(self.Hs)
            * len(self.taus)
            * len(self.targets)
            * len(self.sigma_ratios)
            * len(self.margins)
            * len(self.fitness_modes)
        )


def pilot_sweep(**overrides: Any) -> SweepConfig:
    """Smaller grid for quick checks."""
    base = dict(
        n=50,
        n_deploy=50,
        Hs=(2, 6, 10),
        taus=(50,),
        targets=("C",),
        sigma_ratios=(0.0, 2.0),
        period=4.0,
        pop_size=50,
        n_runs=3,
    )
    base.update(overrides)
    return SweepConfig(**base)  # type: ignore[arg-type]


def full_sweep(**overrides: Any) -> SweepConfig:
    """Full factorial: n=50, 50 deployments, H∈{2,6,10}, τ∈{10,30,50}, 20 runs."""
    base = dict(
        n=50,
        n_deploy=50,
        Hs=(2, 6, 10),
        taus=(10, 30, 50),
        targets=("C", "p", "w", "comb"),
        sigma_ratios=(0.0, 0.5, 2.0),
        period=4.0,
        pop_size=50,
        n_runs=20,
        seed_base=42,
        record_gen_metrics=True,
        record_forecasts=True,
    )
    base.update(overrides)
    return SweepConfig(**base)  # type: ignore[arg-type]


def margin_sweep(**overrides: Any) -> SweepConfig:
    """
    Safety-margin ladder on the constraint-driven operators.

    All four deployable point forecasts are wrapped with the margin so that
    recovery can be compared across forecast families on the same λ ladder.
    """
    base = dict(
        n=50,
        n_deploy=50,
        Hs=(2, 6, 10),
        taus=(50,),
        targets=("w", "comb", "C"),
        sigma_ratios=(0.5, 2.0),
        period=4.0,
        pop_size=50,
        n_runs=20,
        seed_base=42,
        predictors=("myopic", "sma", "seasonal", "holt"),
        margins=(0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
        record_gen_metrics=True,
        record_forecasts=True,
    )
    base.update(overrides)
    return SweepConfig(**base)  # type: ignore[arg-type]


def noise_sweep(**overrides: Any) -> SweepConfig:
    """RQ2: effect of noise ratio ρ at default holding levels (Φ_comb)."""
    base = dict(
        n=50,
        n_deploy=50,
        Hs=(2,),
        taus=(50,),
        targets=("comb",),
        sigma_ratios=(0.0, 0.5, 1.0, 1.5, 2.0),
        period=4.0,
        pop_size=50,
        n_runs=20,
        seed_base=42,
        record_gen_metrics=True,
        record_forecasts=True,
    )
    base.update(overrides)
    return SweepConfig(**base)  # type: ignore[arg-type]


def frequency_sweep(**overrides: Any) -> SweepConfig:
    """RQ3: effect of change frequency Δe at default holding levels (Φ_comb)."""
    base = dict(
        n=50,
        n_deploy=50,
        Hs=(2,),
        taus=(10, 30, 50, 70, 90),
        targets=("comb",),
        sigma_ratios=(0.0,),
        period=4.0,
        pop_size=50,
        n_runs=20,
        seed_base=42,
        record_gen_metrics=True,
        record_forecasts=True,
    )
    base.update(overrides)
    return SweepConfig(**base)  # type: ignore[arg-type]


def horizon_sweep(**overrides: Any) -> SweepConfig:
    """RQ4: effect of deployment horizon W at default holding levels (Φ_comb)."""
    base = dict(
        n=50,
        n_deploy=50,
        Hs=(2, 4, 6, 8, 10),
        taus=(50,),
        targets=("comb",),
        sigma_ratios=(0.0,),
        period=4.0,
        pop_size=50,
        n_runs=20,
        seed_base=42,
        record_gen_metrics=True,
        record_forecasts=True,
    )
    base.update(overrides)
    return SweepConfig(**base)  # type: ignore[arg-type]


def ceiling_smoke_sweep(**overrides: Any) -> SweepConfig:
    """Small grid to validate exact/oracle ceilings under Fa_strict."""
    base = dict(
        n=50,
        n_deploy=50,
        Hs=(2, 6),
        taus=(50,),
        targets=("C", "w"),
        sigma_ratios=(0.0, 0.5),
        period=4.0,
        pop_size=50,
        n_runs=5,
    )
    base.update(overrides)
    return SweepConfig(**base)  # type: ignore[arg-type]


def difficulty_sweep(**overrides: Any) -> SweepConfig:
    """
    Intrinsic difficulty study: EXACT + ORACLE only.

    Factors: Φ∈{p,w,C,comb}, ρ∈{0,0.5,2}, Δe∈{10,50,90}, W∈{2,6,10}.
    One job per (cell, seed) computes targets, ORACLE adaptation, and accessibility.
    """
    base = dict(
        n=50,
        n_deploy=50,
        Hs=(2, 6, 10),
        taus=(10, 50, 90),
        targets=("p", "w", "C", "comb"),
        sigma_ratios=(0.0, 0.5, 2.0),
        period=4.0,
        pop_size=50,
        immigrant_frac=0.2,
        n_runs=20,
        predictors=("exact", "oracle"),
        margins=(0.0,),
    )
    base.update(overrides)
    return SweepConfig(**base)  # type: ignore[arg-type]


def difficulty_pilot_sweep(**overrides: Any) -> SweepConfig:
    """Small pilot before the full difficulty campaign."""
    base = dict(
        n=50,
        n_deploy=50,
        Hs=(2, 10),
        taus=(10, 50, 90),
        targets=("p", "w"),
        sigma_ratios=(0.0, 2.0),
        period=4.0,
        pop_size=50,
        immigrant_frac=0.2,
        n_runs=2,
        predictors=("exact", "oracle"),
        margins=(0.0,),
    )
    base.update(overrides)
    return SweepConfig(**base)  # type: ignore[arg-type]


def literature_sweep(**overrides: Any) -> SweepConfig:
    """
    RQ4 literature mechanisms under SEASONAL point forecasts.

    Grid: Φ_comb, Δe=50, W∈{2,6,10}, ρ∈{0,1,2}; fitness modes soft_penalty,
    biobj, and scenario (strict SEASONAL / +SM / EXACT reused from main/margin).
    """
    base = dict(
        n=100,
        n_deploy=50,
        Hs=(2, 6, 10),
        taus=(50,),
        targets=("comb",),
        sigma_ratios=(0.0, 1.0, 2.0),
        period=4.0,
        pop_size=50,
        n_runs=20,
        seed_base=42,
        predictors=("seasonal",),
        margins=(0.0,),
        fitness_modes=("soft_penalty", "biobj", "scenario"),
        soft_gamma=50.0,
        scenario_K=20,
        scenario_alpha=0.1,
        record_gen_metrics=False,
        record_forecasts=False,
    )
    base.update(overrides)
    return SweepConfig(**base)  # type: ignore[arg-type]
