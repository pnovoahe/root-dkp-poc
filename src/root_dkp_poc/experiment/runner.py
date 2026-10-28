"""Paired multi-seed experiment runner (sequential and parallel)."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from ..forecasting.registry import create_predictor
from ..problem.environment import DynamicKnapsackEnvironment
from ..search.exact import solve_strict_root
from ..search.riga import RIGA, RIGAConfig, RunResult
from .config import RunConfig, SweepConfig


@dataclass
class PairedCellResult:
    config: RunConfig
    results_by_predictor: dict[str, list[RunResult]] = field(default_factory=dict)

    def mean_fa_matrix(self) -> tuple[list[str], np.ndarray]:
        """Return (predictor_names, matrix shape (n_runs, n_predictors))."""
        names = list(self.config.predictors)
        mat = np.column_stack(
            [
                [r.mean_fa for r in self.results_by_predictor[name]]
                for name in names
            ]
        )
        return names, mat


def _run_exact_baseline(cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    """Non-EA path: exact Fa_strict at each deployment."""
    n_deploy = int(cfg["n_deploy"])
    H = int(cfg["H"])
    env = DynamicKnapsackEnvironment(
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
    env.reset(seed)
    fa_deploy: list[float] = []
    feas_deploy: list[float] = []
    fa_soft_deploy: list[float] = []
    win_feas_deploy: list[float] = []
    for d in range(n_deploy):
        envs = env.future_environments(H)
        x, fa = solve_strict_root(envs)
        fa_deploy.append(float(fa))
        feas_deploy.append(env.feasibility_rate(x, H))
        fa_soft_deploy.append(env.true_soft_average_fitness(x, H))
        win_feas_deploy.append(1.0 if env.window_feasible(x, H) else 0.0)
        if d < n_deploy - 1:
            env.advance()
    mean_fa = float(np.mean(fa_deploy)) if fa_deploy else 0.0
    return {
        "cell": cfg["label"],
        "config": cfg,
        "predictor": "exact",
        "seed": seed,
        "mean_fa": mean_fa,
        "mean_fa_hat": mean_fa,
        "feasibility_rate": float(np.mean(feas_deploy)) if feas_deploy else 0.0,
        "mean_fa_soft": float(np.mean(fa_soft_deploy)) if fa_soft_deploy else 0.0,
        "window_feasible_rate": (
            float(np.mean(win_feas_deploy)) if win_feas_deploy else 0.0
        ),
        "fa_per_deployment": fa_deploy,
        "fa_hat_per_deployment": list(fa_deploy),
        "best_true_r_per_gen": list(fa_deploy),
        "generations": 0,
        "n_deployments": len(fa_deploy),
    }


def _run_one_job(payload: dict[str, Any]) -> dict[str, Any]:
    """Worker: one (cell config dict, seed, predictor) run."""
    cfg = payload["config"]
    seed = int(payload["seed"])
    name = str(payload["predictor"])
    if name == "exact":
        return _run_exact_baseline(cfg, seed)

    n_deploy = int(cfg["n_deploy"])
    H = int(cfg["H"])
    env = DynamicKnapsackEnvironment(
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
    predictor = create_predictor(
        name, period=float(cfg["period"]), margin=float(cfg.get("margin", 0.0) or 0.0)
    )
    ea_rng = np.random.default_rng(seed + 10_000)
    algo = RIGA(
        env=env,
        predictor=predictor,
        H=H,
        tau=int(cfg["tau"]),
        config=RIGAConfig(
            pop_size=int(cfg["pop_size"]),
            immigrant_frac=float(cfg["immigrant_frac"]),
            fitness_mode=str(cfg.get("fitness_mode", "strict") or "strict"),  # type: ignore[arg-type]
            soft_gamma=float(cfg.get("soft_gamma", 10.0) or 10.0),
            scenario_K=int(cfg.get("scenario_K", 30) or 30),
            scenario_alpha=float(cfg.get("scenario_alpha", 0.1) or 0.1),
        ),
        rng=ea_rng,
    )
    result = algo.run(
        record_gen_metrics=bool(cfg.get("record_gen_metrics", False)),
        record_forecasts=bool(cfg.get("record_forecasts", False)),
    )
    out = {
        "cell": cfg["label"],
        "config": cfg,
        "predictor": name,
        "seed": seed,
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
    }
    if result.extras:
        out["extras"] = result.extras
    return out


def _config_payload(cfg: RunConfig) -> dict[str, Any]:
    d = cfg.to_dict()
    d["label"] = cfg.label()
    return d


def _job_list(sweep: SweepConfig) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for cfg in sweep.iter_runs():
        payload_cfg = _config_payload(cfg)
        for seed in cfg.seeds():
            for name in cfg.predictors:
                jobs.append({"config": payload_cfg, "seed": seed, "predictor": name})
    return jobs


def _result_from_out(name: str, seed: int, out: dict[str, Any]) -> RunResult:
    return RunResult(
        predictor_name=name,
        seed=seed,
        mean_fa=float(out["mean_fa"]),
        mean_fa_hat=float(out.get("mean_fa_hat", out["mean_fa"])),
        feasibility_rate=float(out["feasibility_rate"]),
        mean_fa_soft=float(out.get("mean_fa_soft", out["mean_fa"])),
        window_feasible_rate=float(out.get("window_feasible_rate", 0.0)),
        fa_per_deployment=list(out["fa_per_deployment"]),
        fa_hat_per_deployment=list(
            out.get("fa_hat_per_deployment", out["fa_per_deployment"])
        ),
        best_true_r_per_gen=list(out["best_true_r_per_gen"]),
        generations=int(out["generations"]),
        n_deployments=int(out["n_deployments"]),
    )


def run_paired(config: RunConfig, verbose: bool = True) -> PairedCellResult:
    """Sequential paired run for one cell (debug / small sweeps)."""
    cell = PairedCellResult(config=config)
    for name in config.predictors:
        cell.results_by_predictor[name] = []

    for seed in config.seeds():
        if verbose:
            print(f"  seed={seed} ...", flush=True)
        for name in config.predictors:
            out = _run_one_job(
                {"config": _config_payload(config), "seed": seed, "predictor": name}
            )
            cell.results_by_predictor[name].append(_result_from_out(name, seed, out))
    return cell


def run_sweep(
    sweep: SweepConfig,
    out_dir: str | None = None,
    verbose: bool = True,
) -> list[PairedCellResult]:
    cells: list[PairedCellResult] = []
    for i, cfg in enumerate(sweep.iter_runs(), start=1):
        if verbose:
            print(f"[{i}/{len(sweep)}] {cfg.label()}", flush=True)
        cell = run_paired(cfg, verbose=verbose)
        cells.append(cell)
        if out_dir is not None:
            from .io import save_cell_results

            save_cell_results(cell, out_dir)
    return cells


def _fragment_path(out_dir: Path, cell_label: str, seed: int, predictor: str) -> Path:
    d = out_dir / cell_label / "fragments"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"seed{seed}_{predictor}.json"


def _allow_process_pool() -> None:
    """Work around sandboxed hosts that deny os.sysconf(SC_SEM_NSEMS_MAX)."""
    try:
        os.sysconf("SC_SEM_NSEMS_MAX")
        return
    except (PermissionError, ValueError, OSError):
        pass

    _orig = os.sysconf

    def _sysconf(name: str | int) -> int:
        try:
            return int(_orig(name))
        except (PermissionError, ValueError, OSError):
            # ProcessPoolExecutor treats negative values as "unlimited".
            if name in ("SC_SEM_NSEMS_MAX", 30):
                return -1
            raise

    os.sysconf = _sysconf  # type: ignore[method-assign]


def run_sweep_parallel(
    sweep: SweepConfig,
    out_dir: str | Path,
    *,
    n_jobs: int | None = None,
    resume: bool = True,
    show_progress: bool = True,
) -> list[PairedCellResult]:
    """
    Parallel factorial: one process per (cell, seed, predictor).

    Shows a tqdm bar over jobs. Writes JSON fragments; merges into cell results.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = _job_list(sweep)

    pending: list[dict[str, Any]] = []
    cached: list[dict[str, Any]] = []
    for job in jobs:
        frag = _fragment_path(
            out_dir, job["config"]["label"], job["seed"], job["predictor"]
        )
        if resume and frag.exists():
            cached.append(json.loads(frag.read_text()))
        else:
            pending.append(job)

    if n_jobs is None:
        n_jobs = max(1, (os.cpu_count() or 2) - 1)
    n_jobs = max(1, int(n_jobs))

    results_raw: list[dict[str, Any]] = list(cached)
    if pending:
        _allow_process_pool()
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            futures = {pool.submit(_run_one_job, job): job for job in pending}
            iterator = as_completed(futures)
            if show_progress:
                iterator = tqdm(
                    iterator,
                    total=len(futures),
                    initial=0,
                    desc=f"ROOT-DKP ({n_jobs} workers, {len(cached)} cached)",
                    unit="job",
                )
            for fut in iterator:
                job = futures[fut]
                try:
                    out = fut.result()
                except Exception as exc:
                    print(
                        f"\n[JOB ERROR] cell={job['config'].get('label')} "
                        f"seed={job.get('seed')} pred={job.get('predictor')}: {exc}",
                        flush=True,
                    )
                    continue
                frag = _fragment_path(
                    out_dir, out["cell"], out["seed"], out["predictor"]
                )
                frag.write_text(json.dumps(out))
                results_raw.append(out)

    by_label: dict[str, PairedCellResult] = {}
    for cfg in sweep.iter_runs():
        cell = PairedCellResult(config=cfg)
        for name in cfg.predictors:
            cell.results_by_predictor[name] = []
        by_label[cfg.label()] = cell

    grouped: dict[str, dict[str, dict[int, dict]]] = {}
    for out in results_raw:
        label = out["cell"]
        grouped.setdefault(label, {}).setdefault(out["predictor"], {})[out["seed"]] = out

    cells: list[PairedCellResult] = []
    for cfg in sweep.iter_runs():
        cell = by_label[cfg.label()]
        g = grouped.get(cfg.label(), {})
        for name in cfg.predictors:
            for seed in cfg.seeds():
                out = g.get(name, {}).get(seed)
                if out is None:
                    continue
                cell.results_by_predictor[name].append(_result_from_out(name, seed, out))
        cells.append(cell)
        from .io import save_cell_results

        save_cell_results(cell, out_dir)

    return cells
