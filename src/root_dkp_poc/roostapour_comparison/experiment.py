"""Paired RIGA vs EXACT offline-error runs for the Roostapour calibration."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..forecasting.myopic import MyopicPredictor
from ..search.exact import solve_strict_root
from ..search.riga import RIGA, RIGAConfig
from .environment import RoostapourCapacityEnvironment

DEFAULTS = dict(
    n=100,
    n_deploy=20,
    tau=100,
    r=2000.0,
    instance_class="bou-s-c",
    pop_size=50,
    immigrant_frac=0.2,
    n_runs=10,
    seed_base=0,
)


@dataclass(frozen=True)
class SeedConfig:
    n: int
    n_deploy: int
    tau: int
    r: float
    instance_class: str
    pop_size: int
    immigrant_frac: float
    seed: int


def run_one_seed(cfg: SeedConfig | dict[str, Any]) -> dict[str, Any]:
    """One independent run: RIGA (H=1, current knapsack) vs DP OPT(C)."""
    if not isinstance(cfg, SeedConfig):
        cfg = SeedConfig(**cfg)
    env = RoostapourCapacityEnvironment(
        n=cfg.n,
        n_deploy=cfg.n_deploy,
        r=cfg.r,
        instance_class=cfg.instance_class,  # type: ignore[arg-type]
        seed=cfg.seed,
    )
    algo = RIGA(
        env=env,
        predictor=MyopicPredictor(period=1.0),
        H=1,
        tau=cfg.tau,
        config=RIGAConfig(
            pop_size=cfg.pop_size,
            immigrant_frac=cfg.immigrant_frac,
        ),
        rng=np.random.default_rng(cfg.seed + 10_000),
    )
    result = algo.run(record_every_gen=True)
    p_best = np.asarray(result.best_true_r_per_gen, dtype=float)
    n_gens = int(p_best.size)
    expected = int(cfg.tau) * int(cfg.n_deploy)
    if n_gens != expected:
        raise RuntimeError(f"expected {expected} generations, got {n_gens}")

    opts_env = np.array(
        [solve_strict_root([e])[1] for e in env.sequence[: cfg.n_deploy]],
        dtype=float,
    )
    env_idx = np.arange(n_gens) // int(cfg.tau)
    opt = opts_env[env_idx]
    error = np.maximum(opt - p_best, 0.0)
    return {
        "seed": int(cfg.seed),
        "tau": int(cfg.tau),
        "generation": np.arange(n_gens, dtype=int).tolist(),
        "env": env_idx.astype(int).tolist(),
        "opt": opt.tolist(),
        "p_best": p_best.tolist(),
        "offline_error": error.tolist(),
        "n_gens": n_gens,
        "mean_offline_error": float(error.mean()),
    }


def _seed_payload(overrides: dict[str, Any], seed: int) -> dict[str, Any]:
    cfg = {**DEFAULTS, **overrides}
    return {
        "n": int(cfg["n"]),
        "n_deploy": int(cfg["n_deploy"]),
        "tau": int(cfg["tau"]),
        "r": float(cfg["r"]),
        "instance_class": str(cfg["instance_class"]),
        "pop_size": int(cfg["pop_size"]),
        "immigrant_frac": float(cfg["immigrant_frac"]),
        "seed": int(seed),
    }


def run_parallel(
    *,
    n_jobs: int | None = None,
    n_runs: int | None = None,
    seed_base: int | None = None,
    taus: tuple[int, ...] | list[int] | None = None,
    show_progress: bool = True,
    **overrides: Any,
) -> list[dict[str, Any]]:
    """Run independent (tau, seed) jobs in a process pool."""
    cfg = {**DEFAULTS, **overrides}
    n_runs = int(n_runs if n_runs is not None else cfg["n_runs"])
    seed_base = int(seed_base if seed_base is not None else cfg["seed_base"])
    seeds = [seed_base + i for i in range(n_runs)]
    if taus is None:
        taus = (int(cfg["tau"]),)
    taus = tuple(int(t) for t in taus)
    payloads = [
        _seed_payload({**overrides, "tau": tau}, seed)
        for tau in taus
        for seed in seeds
    ]
    if n_jobs is None:
        n_jobs = max(1, (os.cpu_count() or 2) - 1)
    n_jobs = max(1, min(int(n_jobs), len(payloads)))

    results: list[dict[str, Any] | None] = [None] * len(payloads)
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        futures = {pool.submit(run_one_seed, p): i for i, p in enumerate(payloads)}
        iterator = as_completed(futures)
        if show_progress:
            iterator = tqdm(
                iterator,
                total=len(futures),
                desc=f"roostapour_comparison ({n_jobs} workers)",
                unit="run",
            )
        for fut in iterator:
            i = futures[fut]
            results[i] = fut.result()
    return [r for r in results if r is not None]


def series_frame(runs: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run in runs:
        for g, env_i, opt, p_best, err in zip(
            run["generation"],
            run["env"],
            run["opt"],
            run["p_best"],
            run["offline_error"],
            strict=True,
        ):
            rows.append(
                {
                    "seed": run["seed"],
                    "tau": int(run.get("tau", DEFAULTS["tau"])),
                    "generation": int(g),
                    "env": int(env_i),
                    "opt": float(opt),
                    "p_best": float(p_best),
                    "offline_error": float(err),
                }
            )
    return pd.DataFrame(rows)


def aggregate_runs(series: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard error of the offline error across seeds, per tau and generation."""
    grouped = series.groupby(["tau", "generation"], sort=True)
    n = grouped["offline_error"].count().astype(int)
    mean = grouped["offline_error"].mean()
    std = grouped["offline_error"].std(ddof=1).fillna(0.0)
    env = grouped["env"].first()
    se = std / np.sqrt(n.clip(lower=1))
    out = pd.DataFrame(
        {
            "tau": mean.index.get_level_values("tau").astype(int),
            "generation": mean.index.get_level_values("generation").astype(int),
            "env": env.to_numpy(),
            "n": n.to_numpy(),
            "mean_offline_error": mean.to_numpy(),
            "std_offline_error": std.to_numpy(),
            "se_offline_error": se.to_numpy(),
        }
    )
    return out.reset_index(drop=True)


def opt_hamming_one_seed(cfg: SeedConfig | dict[str, Any]) -> dict[str, Any]:
    """Hamming distance between consecutive DP optima along the C-path (no RIGA)."""
    if not isinstance(cfg, SeedConfig):
        cfg = SeedConfig(**{k: cfg[k] for k in SeedConfig.__dataclass_fields__})
    env = RoostapourCapacityEnvironment(
        n=cfg.n,
        n_deploy=cfg.n_deploy,
        r=cfg.r,
        instance_class=cfg.instance_class,  # type: ignore[arg-type]
        seed=cfg.seed,
    )
    xs: list[np.ndarray] = []
    for e in env.sequence[: cfg.n_deploy]:
        x, _ = solve_strict_root([e])
        xs.append(x.astype(np.int8))
    env_idx = list(range(1, len(xs)))
    ham = [float(np.count_nonzero(xs[t] != xs[t - 1])) for t in env_idx]
    return {"seed": int(cfg.seed), "env": env_idx, "hamming": ham}


def run_opt_hamming_parallel(
    *,
    n_jobs: int | None = None,
    n_runs: int | None = None,
    seed_base: int | None = None,
    show_progress: bool = True,
    **overrides: Any,
) -> list[dict[str, Any]]:
    cfg = {**DEFAULTS, **overrides}
    n_runs = int(n_runs if n_runs is not None else cfg["n_runs"])
    seed_base = int(seed_base if seed_base is not None else cfg["seed_base"])
    seeds = [seed_base + i for i in range(n_runs)]
    payloads = [_seed_payload(overrides, seed) for seed in seeds]
    if n_jobs is None:
        n_jobs = max(1, (os.cpu_count() or 2) - 1)
    n_jobs = max(1, min(int(n_jobs), len(payloads)))

    results: list[dict[str, Any] | None] = [None] * len(payloads)
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        futures = {
            pool.submit(opt_hamming_one_seed, p): i for i, p in enumerate(payloads)
        }
        iterator = as_completed(futures)
        if show_progress:
            iterator = tqdm(
                iterator,
                total=len(futures),
                desc=f"opt Hamming ({n_jobs} workers)",
                unit="run",
            )
        for fut in iterator:
            i = futures[fut]
            results[i] = fut.result()
    return [r for r in results if r is not None]


def hamming_series_frame(runs: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run in runs:
        for env_i, ham in zip(run["env"], run["hamming"], strict=True):
            rows.append(
                {
                    "seed": int(run["seed"]),
                    "env": int(env_i),
                    "hamming": float(ham),
                }
            )
    return pd.DataFrame(rows)


def aggregate_hamming(series: pd.DataFrame) -> pd.DataFrame:
    """Mean Hamming distance per environment with a 95% percentile band."""
    grouped = series.groupby("env")["hamming"]
    n = grouped.count().astype(int)
    mean = grouped.mean()
    lo = grouped.quantile(0.025)
    hi = grouped.quantile(0.975)
    return pd.DataFrame(
        {
            "env": mean.index.astype(int),
            "n": n.to_numpy(),
            "mean_hamming": mean.to_numpy(),
            "p025_hamming": lo.to_numpy(),
            "p975_hamming": hi.to_numpy(),
        }
    ).reset_index(drop=True)
