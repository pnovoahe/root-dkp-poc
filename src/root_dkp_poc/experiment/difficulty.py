"""Intrinsic difficulty study: EXACT targets + ORACLE adaptation + accessibility."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from ..analysis.accessibility import analyse_change, hamming
from ..forecasting.oracle import OraclePredictor
from ..problem.environment import DynamicKnapsackEnvironment
from ..search.exact import solve_strict_root
from ..search.riga import RIGA, RIGAConfig
from .config import RunConfig, SweepConfig


MILP_TIME_LIMIT = 2.0
N_PATHS = 50
N_MUT = 500
ADAPT_FRAC = 0.95


def _config_payload(cfg: RunConfig) -> dict[str, Any]:
    d = cfg.to_dict()
    d["label"] = cfg.label()
    return d


def _make_env(cfg: dict[str, Any], seed: int) -> DynamicKnapsackEnvironment:
    n_deploy = int(cfg["n_deploy"])
    H = int(cfg["H"])
    return DynamicKnapsackEnvironment(
        n=int(cfg["n"]),
        n_deploy=n_deploy,
        n_envs=n_deploy + H - 1,
        target=cfg["target"],
        period=float(cfg["period"]),
        sigma_ratio=float(cfg["sigma_ratio"]),
        instance_class=cfg["instance_class"],
        seed=seed,
        H_pad=H,
    )


def compute_exact_targets(
    env: DynamicKnapsackEnvironment,
    H: int,
    *,
    milp_time_limit: float = MILP_TIME_LIMIT,
) -> dict[str, Any]:
    """Walk all deployments; persist current-opt and strict-ROOT packings."""
    n_deploy = env.n_deploy
    n = env.n
    env.reset(env.seed)

    x_opt: list[np.ndarray] = []
    f_opt: list[float] = []
    x_R: list[np.ndarray] = []
    R_strict: list[float] = []
    R_soft: list[float] = []
    d_opt: list[float] = [float("nan")]
    d_R: list[float] = [float("nan")]
    d_opt_R: list[float] = []

    for t in range(n_deploy):
        cur = env.current
        xo, fo = solve_strict_root([cur], milp_time_limit=milp_time_limit)
        envs = env.future_environments(H)
        xr, rs = solve_strict_root(envs, milp_time_limit=milp_time_limit)
        soft = env.true_soft_average_fitness(xr, H)

        if t >= 1:
            d_opt.append(float(hamming(x_opt[-1], xo)))
            d_R.append(float(hamming(x_R[-1], xr)))
        d_opt_R.append(float(hamming(xo, xr)))

        x_opt.append(xo)
        f_opt.append(float(fo))
        x_R.append(xr)
        R_strict.append(float(rs))
        R_soft.append(float(soft))

        if t < n_deploy - 1:
            env.advance()

    return {
        "x_opt": [x.astype(int).tolist() for x in x_opt],
        "f_opt": f_opt,
        "x_R": [x.astype(int).tolist() for x in x_R],
        "R_strict": R_strict,
        "R_soft": R_soft,
        "d_opt": d_opt,
        "d_R": d_R,
        "d_opt_R": d_opt_R,
        "d_opt_norm": [d / n if d == d else float("nan") for d in d_opt],
        "d_R_norm": [d / n if d == d else float("nan") for d in d_R],
        "mean_d_R": float(np.nanmean(d_R[1:])) if n_deploy > 1 else float("nan"),
        "mean_d_opt": float(np.nanmean(d_opt[1:])) if n_deploy > 1 else float("nan"),
        "mean_R_strict": float(np.mean(R_strict)) if R_strict else 0.0,
    }


def compute_accessibility(
    env: DynamicKnapsackEnvironment,
    H: int,
    x_R: list[list[int]],
    *,
    n_paths: int = N_PATHS,
    n_mut: int = N_MUT,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Offline accessibility for each change t>=1."""
    rng = np.random.default_rng(seed + 20_000)
    env.reset(env.seed)
    rows: list[dict[str, Any]] = []
    n_deploy = env.n_deploy
    for t in range(n_deploy):
        if t >= 1:
            envs = env.future_environments(H)
            row = analyse_change(
                np.asarray(x_R[t - 1], dtype=np.int8),
                np.asarray(x_R[t], dtype=np.int8),
                envs,
                n_paths=n_paths,
                n_mut=n_mut,
                rng=rng,
            )
            row["t"] = t
            rows.append(row)
        if t < n_deploy - 1:
            env.advance()
    return rows


def run_oracle_with_targets(
    cfg: dict[str, Any],
    seed: int,
    x_opt: list[list[int]],
    x_R: list[list[int]],
    R_strict: list[float],
    *,
    record_traj: bool = False,
) -> dict[str, Any]:
    env = _make_env(cfg, seed)
    predictor = OraclePredictor(period=float(cfg["period"]))
    ea_rng = np.random.default_rng(seed + 10_000)
    algo = RIGA(
        env=env,
        predictor=predictor,
        H=int(cfg["H"]),
        tau=int(cfg["tau"]),
        config=RIGAConfig(
            pop_size=int(cfg["pop_size"]),
            immigrant_frac=float(cfg["immigrant_frac"]),
        ),
        rng=ea_rng,
    )
    result = algo.run(
        x_opt_targets=[np.asarray(x, dtype=np.int8) for x in x_opt],
        x_R_targets=[np.asarray(x, dtype=np.int8) for x in x_R],
        R_star=list(R_strict),
        adapt_frac=ADAPT_FRAC,
        record_traj=record_traj,
    )
    return {
        "mean_fa": result.mean_fa,
        "mean_fa_hat": result.mean_fa_hat,
        "feasibility_rate": result.feasibility_rate,
        "mean_fa_soft": result.mean_fa_soft,
        "window_feasible_rate": result.window_feasible_rate,
        "fa_per_deployment": result.fa_per_deployment,
        "fa_hat_per_deployment": result.fa_hat_per_deployment,
        "best_true_r_per_gen": result.best_true_r_per_gen,
        "generations": result.generations,
        "n_deployments": result.n_deployments,
        **result.extras,
    }


def _run_difficulty_job(payload: dict[str, Any]) -> dict[str, Any]:
    """One (cell, seed): EXACT → ORACLE → accessibility."""
    cfg = payload["config"]
    seed = int(payload["seed"])
    record_traj = bool(payload.get("record_traj", False))
    skip_access = bool(payload.get("skip_accessibility", False))

    env = _make_env(cfg, seed)
    exact = compute_exact_targets(env, int(cfg["H"]))
    oracle = run_oracle_with_targets(
        cfg,
        seed,
        exact["x_opt"],
        exact["x_R"],
        exact["R_strict"],
        record_traj=record_traj,
    )

    access_rows: list[dict[str, Any]] = []
    if not skip_access:
        env2 = _make_env(cfg, seed)
        access_rows = compute_accessibility(
            env2, int(cfg["H"]), exact["x_R"], seed=seed
        )

    # Change-level join (t >= 1)
    changes: list[dict[str, Any]] = []
    n_deploy = int(cfg["n_deploy"])
    access_by_t = {int(r["t"]): r for r in access_rows}
    for t in range(1, n_deploy):
        row: dict[str, Any] = {
            "t": t,
            "d_opt": exact["d_opt"][t],
            "d_R": exact["d_R"][t],
            "d_opt_norm": exact["d_opt_norm"][t],
            "d_R_norm": exact["d_R_norm"][t],
            "d_opt_R": exact["d_opt_R"][t],
            "R_strict_star": exact["R_strict"][t],
            "R_soft_star": exact["R_soft"][t],
            "f_opt": exact["f_opt"][t],
            "tau_adapt": oracle["tau_adapt"][t],
            "d_to_R": oracle["d_to_R"][t],
            "d_to_opt": oracle["d_to_opt"][t],
            "recovery": oracle["recovery"][t],
            "hit": oracle["hit"][t],
            "fa_oracle": oracle["fa_per_deployment"][t],
        }
        if t in access_by_t:
            for k, v in access_by_t[t].items():
                if k != "t":
                    row[k] = v
        changes.append(row)

    def _nanmean(vals: list[float]) -> float:
        arr = np.asarray(vals, dtype=float)
        if arr.size == 0 or np.all(np.isnan(arr)):
            return float("nan")
        return float(np.nanmean(arr))

    mean_cliff = _nanmean([c.get("cliff_exposure", np.nan) for c in changes])
    mean_p_pos = _nanmean([c.get("mut_p_positive", np.nan) for c in changes])

    return {
        "cell": cfg["label"],
        "config": cfg,
        "seed": seed,
        "exact": {
            "mean_fa": exact["mean_R_strict"],
            "mean_d_R": exact["mean_d_R"],
            "mean_d_opt": exact["mean_d_opt"],
            "R_strict": exact["R_strict"],
            "R_soft": exact["R_soft"],
            "f_opt": exact["f_opt"],
            "d_opt": exact["d_opt"],
            "d_R": exact["d_R"],
            "d_opt_R": exact["d_opt_R"],
            "x_opt": exact["x_opt"],
            "x_R": exact["x_R"],
        },
        "oracle": {
            "mean_fa": oracle["mean_fa"],
            "mean_fa_soft": oracle["mean_fa_soft"],
            "feasibility_rate": oracle["feasibility_rate"],
            "window_feasible_rate": oracle["window_feasible_rate"],
            "mean_tau_adapt": oracle["mean_tau_adapt"],
            "mean_recovery": oracle["mean_recovery"],
            "fa_per_deployment": oracle["fa_per_deployment"],
            "tau_adapt": oracle["tau_adapt"],
            "d_to_R": oracle["d_to_R"],
            "recovery": oracle["recovery"],
            "hit": oracle["hit"],
            "x_depl": oracle.get("x_depl"),
            "traj_r": oracle.get("traj_r"),
            "traj_dR": oracle.get("traj_dR"),
        },
        "changes": changes,
        "summary": {
            "mean_d_R": exact["mean_d_R"],
            "mean_d_opt": exact["mean_d_opt"],
            "mean_tau_adapt": oracle["mean_tau_adapt"],
            "mean_recovery": oracle["mean_recovery"],
            "mean_cliff_exposure": mean_cliff,
            "mean_mut_p_positive": mean_p_pos,
            "exact_mean_fa": exact["mean_R_strict"],
            "oracle_mean_fa": oracle["mean_fa"],
        },
    }


def _fragment_path(out_dir: Path, cell_label: str, seed: int) -> Path:
    d = out_dir / cell_label / "fragments"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"seed{seed}_difficulty.json"


def _job_list(sweep: SweepConfig, **job_opts: Any) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for cfg in sweep.iter_runs():
        payload_cfg = _config_payload(cfg)
        for seed in cfg.seeds():
            jobs.append({"config": payload_cfg, "seed": seed, **job_opts})
    return jobs


def run_difficulty_parallel(
    sweep: SweepConfig,
    out_dir: str | Path,
    *,
    n_jobs: int | None = None,
    resume: bool = True,
    show_progress: bool = True,
    record_traj: bool = False,
    skip_accessibility: bool = False,
) -> list[dict[str, Any]]:
    """
    Parallel difficulty study: one process per (cell, seed).

    Each job computes EXACT targets, ORACLE adaptation, and accessibility.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = _job_list(
        sweep,
        record_traj=record_traj,
        skip_accessibility=skip_accessibility,
    )

    pending: list[dict[str, Any]] = []
    cached: list[dict[str, Any]] = []
    for job in jobs:
        frag = _fragment_path(out_dir, job["config"]["label"], job["seed"])
        if resume and frag.exists():
            cached.append(json.loads(frag.read_text()))
        else:
            pending.append(job)

    if n_jobs is None:
        n_jobs = max(1, (os.cpu_count() or 2) - 1)
    n_jobs = max(1, int(n_jobs))

    results: list[dict[str, Any]] = list(cached)
    if pending:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            futures = {pool.submit(_run_difficulty_job, job): job for job in pending}
            iterator = as_completed(futures)
            if show_progress:
                iterator = tqdm(
                    iterator,
                    total=len(futures),
                    desc=f"Difficulty ({n_jobs} workers, {len(cached)} cached)",
                    unit="job",
                )
            for fut in iterator:
                job = futures[fut]
                try:
                    out = fut.result()
                except Exception as exc:
                    print(
                        f"\n[JOB ERROR] cell={job['config'].get('label')} "
                        f"seed={job.get('seed')}: {exc}",
                        flush=True,
                    )
                    continue
                frag = _fragment_path(out_dir, out["cell"], out["seed"])
                frag.write_text(json.dumps(out))
                results.append(out)

    _write_campaign_summaries(sweep, out_dir, results)
    return results


def _write_campaign_summaries(
    sweep: SweepConfig,
    out_dir: Path,
    results: list[dict[str, Any]],
) -> None:
    """Cell-level CSV + campaign-level change table."""
    import pandas as pd

    by_cell: dict[str, list[dict[str, Any]]] = {}
    for out in results:
        by_cell.setdefault(out["cell"], []).append(out)

    run_rows: list[dict[str, Any]] = []
    change_rows: list[dict[str, Any]] = []
    cell_rows: list[dict[str, Any]] = []

    for cfg in sweep.iter_runs():
        label = cfg.label()
        runs = by_cell.get(label, [])
        cell_dir = out_dir / label
        cell_dir.mkdir(parents=True, exist_ok=True)
        (cell_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

        for out in runs:
            s = out["summary"]
            run_rows.append(
                {
                    "cell": label,
                    "seed": out["seed"],
                    "H": cfg.H,
                    "tau": cfg.tau,
                    "target": cfg.target,
                    "sigma_ratio": cfg.sigma_ratio,
                    **s,
                }
            )
            for ch in out.get("changes", []):
                change_rows.append(
                    {
                        "cell": label,
                        "seed": out["seed"],
                        "H": cfg.H,
                        "tau": cfg.tau,
                        "target": cfg.target,
                        "sigma_ratio": cfg.sigma_ratio,
                        **ch,
                    }
                )

        if len(runs) == cfg.n_runs:
            keys = [
                "mean_d_R",
                "mean_d_opt",
                "mean_tau_adapt",
                "mean_recovery",
                "mean_cliff_exposure",
                "mean_mut_p_positive",
                "exact_mean_fa",
                "oracle_mean_fa",
            ]
            row: dict[str, Any] = {
                "cell": label,
                "H": cfg.H,
                "tau": cfg.tau,
                "target": cfg.target,
                "sigma_ratio": cfg.sigma_ratio,
                "n_seeds": len(runs),
            }
            for k in keys:
                vals = [r["summary"][k] for r in runs]
                arr = np.asarray(vals, dtype=float)
                if arr.size == 0 or np.all(np.isnan(arr)):
                    row[f"{k}_mean"] = float("nan")
                    row[f"{k}_sd"] = float("nan")
                else:
                    row[f"{k}_mean"] = float(np.nanmean(arr))
                    finite = arr[~np.isnan(arr)]
                    row[f"{k}_sd"] = (
                        float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
                    )
            cell_rows.append(row)

    if run_rows:
        pd.DataFrame(run_rows).to_csv(out_dir / "run_summary.csv", index=False)
    if change_rows:
        pd.DataFrame(change_rows).to_csv(out_dir / "changes.csv", index=False)
    if cell_rows:
        pd.DataFrame(cell_rows).to_csv(out_dir / "cell_summary.csv", index=False)
        # Per-cell copies
        for cfg in sweep.iter_runs():
            label = cfg.label()
            sub = [r for r in cell_rows if r["cell"] == label]
            if sub:
                pd.DataFrame(sub).to_csv(
                    out_dir / label / "cell_summary.csv", index=False
                )
