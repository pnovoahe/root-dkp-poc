"""Binary GA with random immigrants (RIGA) for ROOT-DKP."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..forecasting.base import BasePredictor
from ..forecasting.oracle import OraclePredictor
from ..problem.environment import DynamicKnapsackEnvironment
from .fitness_modes import (
    FitnessMode,
    biobj_objectives,
    biobj_tournament_better,
    residual_scales,
    scenario_fitness,
    soft_penalty_fitness,
)
from .repair import estimated_robustness, greedy_repair


def _forecast_window_feasible(x: np.ndarray, forecasts: list) -> bool:
    for f in forecasts:
        if float(np.dot(f.weights, x)) > float(f.capacity) + 1e-12:
            return False
    return True


def _snapshot_forecasts(
    env: DynamicKnapsackEnvironment,
    forecasts: list,
    H: int,
) -> list[dict[str, Any]]:
    """
    Compact env-level forecast vs realized summary for nMAE/q.

    Vector components store mean abs / signed error over items (not per-item
    rows) to keep overnight I/O tractable.
    """
    rows: list[dict[str, Any]] = []
    changing = env.changing_components
    real = env.future_environments(H)
    for h in range(1, min(H, len(forecasts), len(real))):
        f = forecasts[h]
        e = real[h]
        if "C" in changing:
            y_hat = float(f.capacity)
            y_true = float(e.capacity)
            rows.append(
                {
                    "h": h,
                    "component": "C",
                    "y_hat": y_hat,
                    "y_true": y_true,
                    "abs_err": abs(y_hat - y_true),
                    "signed_err": y_hat - y_true,
                    "unsafe": 1.0 if y_hat > y_true + 1e-12 else 0.0,
                }
            )
        if "p" in changing:
            diff = np.asarray(f.profits, dtype=float) - np.asarray(e.profits, dtype=float)
            rows.append(
                {
                    "h": h,
                    "component": "p",
                    "mae": float(np.mean(np.abs(diff))),
                    "mean_signed_err": float(np.mean(diff)),
                    "n_items": int(env.n),
                }
            )
        if "w" in changing:
            diff = np.asarray(f.weights, dtype=float) - np.asarray(e.weights, dtype=float)
            rows.append(
                {
                    "h": h,
                    "component": "w",
                    "mae": float(np.mean(np.abs(diff))),
                    "mean_signed_err": float(np.mean(diff)),
                    "unsafe_frac": float(np.mean(diff < -1e-12)),
                    "n_items": int(env.n),
                }
            )
    return rows


@dataclass
class RIGAConfig:
    pop_size: int = 50
    immigrant_frac: float = 0.2
    tournament_k: int = 2
    crossover_rate: float = 0.9
    mutation_rate: float | None = None  # default 1/n
    elite: int = 1
    fitness_mode: FitnessMode = "strict"
    soft_gamma: float = 50.0
    scenario_K: int = 20
    scenario_alpha: float = 0.1


@dataclass
class RunResult:
    predictor_name: str
    seed: int
    mean_fa: float
    feasibility_rate: float
    fa_per_deployment: list[float]
    fa_hat_per_deployment: list[float]
    best_true_r_per_gen: list[float]
    generations: int
    n_deployments: int
    mean_fa_hat: float = 0.0
    # Soft criterion (per-step zeros) and the fraction of deployments whose
    # whole H-window was feasible; used to decompose the strict-criterion loss.
    mean_fa_soft: float = 0.0
    window_feasible_rate: float = 0.0
    extras: dict[str, Any] = field(default_factory=dict)


class RIGA:
    """Generational binary GA with random immigrants on environmental change."""

    def __init__(
        self,
        env: DynamicKnapsackEnvironment,
        predictor: BasePredictor,
        H: int,
        tau: int,
        config: RIGAConfig | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.env = env
        self.predictor = predictor
        self.H = int(H)
        self.tau = int(tau)
        self.config = config or RIGAConfig()
        self.rng = rng or np.random.default_rng()

        if isinstance(self.predictor, OraclePredictor):
            self.predictor.bind(env)

        self.n = env.n
        self.pm = (
            self.config.mutation_rate
            if self.config.mutation_rate is not None
            else 1.0 / self.n
        )
        self.population: np.ndarray | None = None
        self.fitnesses: np.ndarray | None = None
        # For biobj mode: (pop_size, 2) objectives; fitnesses holds scalar rank proxy.
        self._biobj: np.ndarray | None = None
        self._forecasts = None
        self._sig_p = 0.0
        self._sig_w = 0.0
        self._sig_c = 0.0

    def _random_individual(self) -> np.ndarray:
        return self.rng.integers(0, 2, size=self.n, dtype=np.int8)

    def _predict(self):
        self._forecasts = self.predictor.predict(
            self.env.history,
            self.H,
            self.env.changing_components,
        )
        if self.config.fitness_mode == "scenario":
            hist = self.env.history
            self._sig_p, self._sig_w, self._sig_c = residual_scales(
                list(hist.profits),
                list(hist.weights),
                list(hist.capacities),
                self.env.changing_components,
            )

    def _scalarize_biobj(self, f1: float, f2: float) -> float:
        """Deploy / elite proxy: prioritize feasibility count, then profit."""
        return float(f2) * 1.0e6 + float(f1)

    def _evaluate(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        assert self._forecasts is not None
        mode = self.config.fitness_mode
        if mode == "strict":
            y = greedy_repair(x, self._forecasts)
            return y, estimated_robustness(y, self._forecasts)
        if mode == "soft_penalty":
            # No hard repair: overload must remain visible to the penalty.
            y = x.astype(np.int8).copy()
            return y, soft_penalty_fitness(y, self._forecasts, self.config.soft_gamma)
        if mode == "biobj":
            y = x.astype(np.int8).copy()
            f1, f2 = biobj_objectives(y, self._forecasts)
            return y, self._scalarize_biobj(f1, f2)
        if mode == "scenario":
            y = greedy_repair(x, self._forecasts)
            return y, scenario_fitness(
                y,
                self._forecasts,
                K=self.config.scenario_K,
                alpha=self.config.scenario_alpha,
                sig_p=self._sig_p,
                sig_w=self._sig_w,
                sig_c=self._sig_c,
                rng=self.rng,
            )
        raise ValueError(f"Unknown fitness_mode {mode!r}")

    def _evaluate_biobj_pair(self, x: np.ndarray) -> tuple[np.ndarray, float, float]:
        assert self._forecasts is not None
        y = x.astype(np.int8).copy()
        f1, f2 = biobj_objectives(y, self._forecasts)
        return y, f1, f2

    def _init_population(self) -> None:
        self._predict()
        pop = []
        fits = []
        biobjs: list[tuple[float, float]] = []
        for _ in range(self.config.pop_size):
            x = self._random_individual()
            if self.config.fitness_mode == "biobj":
                y, f1, f2 = self._evaluate_biobj_pair(x)
                pop.append(y)
                biobjs.append((f1, f2))
                fits.append(self._scalarize_biobj(f1, f2))
            else:
                y, r = self._evaluate(x)
                pop.append(y)
                fits.append(r)
        self.population = np.stack(pop, axis=0)
        self.fitnesses = np.asarray(fits, dtype=float)
        self._biobj = (
            np.asarray(biobjs, dtype=float)
            if self.config.fitness_mode == "biobj"
            else None
        )

    def _tournament(self) -> np.ndarray:
        assert self.population is not None and self.fitnesses is not None
        idx = self.rng.integers(0, self.config.pop_size, size=self.config.tournament_k)
        if self.config.fitness_mode == "biobj" and self._biobj is not None:
            best = int(idx[0])
            for j in idx[1:]:
                if biobj_tournament_better(
                    (float(self._biobj[j, 0]), float(self._biobj[j, 1])),
                    (float(self._biobj[best, 0]), float(self._biobj[best, 1])),
                ):
                    best = int(j)
            return self.population[best].copy()
        best = idx[np.argmax(self.fitnesses[idx])]
        return self.population[best].copy()

    def _crossover(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.rng.random() > self.config.crossover_rate:
            return a.copy(), b.copy()
        mask = self.rng.random(self.n) < 0.5
        c1 = np.where(mask, a, b).astype(np.int8)
        c2 = np.where(mask, b, a).astype(np.int8)
        return c1, c2

    def _mutate(self, x: np.ndarray) -> np.ndarray:
        flips = self.rng.random(self.n) < self.pm
        y = x.copy()
        y[flips] = 1 - y[flips]
        return y

    def _reevaluate_population(self) -> None:
        assert self.population is not None
        self._predict()
        new_pop = []
        new_fit = []
        biobjs: list[tuple[float, float]] = []
        for x in self.population:
            if self.config.fitness_mode == "biobj":
                y, f1, f2 = self._evaluate_biobj_pair(x)
                new_pop.append(y)
                biobjs.append((f1, f2))
                new_fit.append(self._scalarize_biobj(f1, f2))
            else:
                y, r = self._evaluate(x)
                new_pop.append(y)
                new_fit.append(r)
        self.population = np.stack(new_pop, axis=0)
        self.fitnesses = np.asarray(new_fit, dtype=float)
        self._biobj = (
            np.asarray(biobjs, dtype=float)
            if self.config.fitness_mode == "biobj"
            else None
        )

    def _inject_immigrants(self) -> None:
        assert self.population is not None and self.fitnesses is not None
        n_imm = max(1, int(round(self.config.immigrant_frac * self.config.pop_size)))
        order = np.argsort(self.fitnesses)
        for i in order[:n_imm]:
            x = self._random_individual()
            if self.config.fitness_mode == "biobj":
                y, f1, f2 = self._evaluate_biobj_pair(x)
                self.population[i] = y
                self.fitnesses[i] = self._scalarize_biobj(f1, f2)
                if self._biobj is not None:
                    self._biobj[i, 0] = f1
                    self._biobj[i, 1] = f2
            else:
                y, r = self._evaluate(x)
                self.population[i] = y
                self.fitnesses[i] = r

    def _on_change(self) -> None:
        self.env.advance()
        self._reevaluate_population()
        self._inject_immigrants()

    def _best_index(self) -> int:
        assert self.fitnesses is not None
        return int(np.argmax(self.fitnesses))

    def run(
        self,
        *,
        record_every_gen: bool = False,
        record_gen_metrics: bool = False,
        record_forecasts: bool = False,
        x_opt_targets: list[np.ndarray] | None = None,
        x_R_targets: list[np.ndarray] | None = None,
        R_star: list[float] | None = None,
        adapt_frac: float = 0.95,
        record_traj: bool = False,
    ) -> RunResult:
        """
        Run RIGA for ``tau * n_deploy`` generations.

        When ``x_R_targets`` / ``R_star`` are provided, records adaptation-time
        and Hamming distances to EXACT robust targets (difficulty study).
        When ``record_gen_metrics`` is True, stores per-generation realized
        R_strict / R_soft / pi_step and estimated R for the population best.
        """
        self.env.reset(self.env.seed)
        if isinstance(self.predictor, OraclePredictor):
            self.predictor.bind(self.env)

        self._init_population()
        total_gens = self.tau * self.env.n_deploy
        best_true_r: list[float] = []
        fa_deploy: list[float] = []
        fa_hat_deploy: list[float] = []
        feas_deploy: list[float] = []
        fa_soft_deploy: list[float] = []
        win_feas_deploy: list[float] = []
        pred_win_feas_deploy: list[float] = []

        track = x_R_targets is not None and R_star is not None
        need_true_each_gen = track or record_every_gen or record_gen_metrics
        tau_adapt: list[float] = []
        d_to_R: list[float] = []
        d_to_opt: list[float] = []
        recovery: list[float] = []
        hit: list[float] = []
        x_depl: list[list[int]] = []
        traj_r: list[float] = []
        traj_dR: list[float] = []
        traj_frac_pos: list[float] = []

        # Compact generation-level logs for the main campaign
        gen_t: list[int] = []
        gen_g: list[int] = []
        gen_global: list[int] = []
        gen_r_strict: list[float] = []
        gen_r_soft: list[float] = []
        gen_pi_step: list[float] = []
        gen_r_hat: list[float] = []
        forecast_rows: list[dict[str, Any]] = []

        deploy_idx = 0
        gens_in_block = 0
        adapted = False
        adapt_gen = float(self.tau)

        if record_forecasts and self._forecasts is not None:
            for row in _snapshot_forecasts(self.env, self._forecasts, self.H):
                row = dict(row)
                row["t"] = deploy_idx
                forecast_rows.append(row)

        for g in range(total_gens):
            bi = self._best_index()
            assert self.population is not None and self.fitnesses is not None
            x_best = self.population[bi]
            assert self._forecasts is not None
            r_hat = float(self.fitnesses[bi])

            r_true: float | None = None
            r_soft: float | None = None
            pi_step: float | None = None
            if need_true_each_gen:
                r_true = self.env.true_average_fitness(x_best, self.H)
                if record_every_gen:
                    best_true_r.append(r_true)
                if record_gen_metrics:
                    r_soft = self.env.true_soft_average_fitness(x_best, self.H)
                    pi_step = self.env.feasibility_rate(x_best, self.H)
                    gen_t.append(deploy_idx)
                    gen_g.append(gens_in_block + 1)
                    gen_global.append(g)
                    gen_r_strict.append(float(r_true))
                    gen_r_soft.append(float(r_soft))
                    gen_pi_step.append(float(pi_step))
                    gen_r_hat.append(r_hat)

            if track:
                assert x_R_targets is not None and R_star is not None
                assert r_true is not None
                xR = x_R_targets[deploy_idx]
                r_star = float(R_star[deploy_idx])
                dR = float(np.sum(x_best != xR))
                if record_traj:
                    traj_r.append(float(r_true))
                    traj_dR.append(dR)
                    traj_frac_pos.append(
                        float(np.mean(np.asarray(self.fitnesses) > 0.0))
                    )
                if (
                    not adapted
                    and r_star > 0
                    and r_true >= adapt_frac * r_star - 1e-12
                ):
                    adapted = True
                    adapt_gen = float(gens_in_block + 1)

            if (g + 1) % self.tau == 0:
                if r_true is None:
                    r_true = self.env.true_average_fitness(x_best, self.H)
                fa_true = r_true
                fa_hat = estimated_robustness(x_best, self._forecasts)
                feas = (
                    float(pi_step)
                    if pi_step is not None
                    else self.env.feasibility_rate(x_best, self.H)
                )
                fa_deploy.append(fa_true)
                fa_hat_deploy.append(fa_hat)
                feas_deploy.append(feas)
                fa_soft_deploy.append(
                    float(r_soft)
                    if r_soft is not None
                    else self.env.true_soft_average_fitness(x_best, self.H)
                )
                win_feas_deploy.append(
                    1.0 if self.env.window_feasible(x_best, self.H) else 0.0
                )
                pred_win_feas_deploy.append(
                    1.0 if _forecast_window_feasible(x_best, self._forecasts) else 0.0
                )
                if not record_every_gen and not record_gen_metrics:
                    best_true_r.append(fa_true)

                if track:
                    assert x_R_targets is not None and R_star is not None
                    xR = x_R_targets[deploy_idx]
                    r_star = float(R_star[deploy_idx])
                    d_final = float(np.sum(x_best != xR))
                    tau_adapt.append(adapt_gen if adapted else float(self.tau))
                    d_to_R.append(d_final)
                    if x_opt_targets is not None:
                        d_to_opt.append(
                            float(np.sum(x_best != x_opt_targets[deploy_idx]))
                        )
                    else:
                        d_to_opt.append(float("nan"))
                    if r_star > 0:
                        recovery.append(float(fa_true / r_star))
                    else:
                        recovery.append(float("nan"))
                    hit.append(1.0 if d_final == 0 else 0.0)
                    x_depl.append(x_best.astype(int).tolist())

                if not self.env.done:
                    self._on_change()
                    deploy_idx += 1
                    gens_in_block = 0
                    adapted = False
                    adapt_gen = float(self.tau)
                    if record_forecasts and self._forecasts is not None:
                        for row in _snapshot_forecasts(
                            self.env, self._forecasts, self.H
                        ):
                            row = dict(row)
                            row["t"] = deploy_idx
                            forecast_rows.append(row)
                continue

            gens_in_block += 1
            elite_n = max(0, min(self.config.elite, self.config.pop_size))
            elite_idx = list(np.argsort(self.fitnesses)[-elite_n:]) if elite_n else []
            new_pop: list[np.ndarray] = [self.population[i].copy() for i in elite_idx]
            new_fit: list[float] = [float(self.fitnesses[i]) for i in elite_idx]
            new_bi: list[tuple[float, float]] = []
            if self.config.fitness_mode == "biobj" and self._biobj is not None:
                new_bi = [
                    (float(self._biobj[i, 0]), float(self._biobj[i, 1]))
                    for i in elite_idx
                ]
            while len(new_pop) < self.config.pop_size:
                p1 = self._tournament()
                p2 = self._tournament()
                c1, c2 = self._crossover(p1, p2)
                if self.config.fitness_mode == "biobj":
                    y1, f11, f12 = self._evaluate_biobj_pair(self._mutate(c1))
                    new_pop.append(y1)
                    new_fit.append(self._scalarize_biobj(f11, f12))
                    new_bi.append((f11, f12))
                    if len(new_pop) < self.config.pop_size:
                        y2, f21, f22 = self._evaluate_biobj_pair(self._mutate(c2))
                        new_pop.append(y2)
                        new_fit.append(self._scalarize_biobj(f21, f22))
                        new_bi.append((f21, f22))
                else:
                    y1, r1 = self._evaluate(self._mutate(c1))
                    new_pop.append(y1)
                    new_fit.append(r1)
                    if len(new_pop) < self.config.pop_size:
                        y2, r2 = self._evaluate(self._mutate(c2))
                        new_pop.append(y2)
                        new_fit.append(r2)
            self.population = np.stack(new_pop[: self.config.pop_size], axis=0)
            self.fitnesses = np.asarray(new_fit[: self.config.pop_size], dtype=float)
            if self.config.fitness_mode == "biobj":
                self._biobj = np.asarray(
                    new_bi[: self.config.pop_size], dtype=float
                )
            else:
                self._biobj = None

        mean_fa = float(np.mean(fa_deploy)) if fa_deploy else 0.0
        mean_fa_hat = float(np.mean(fa_hat_deploy)) if fa_hat_deploy else 0.0
        mean_feas = float(np.mean(feas_deploy)) if feas_deploy else 0.0
        mean_fa_soft = float(np.mean(fa_soft_deploy)) if fa_soft_deploy else 0.0
        win_feas = float(np.mean(win_feas_deploy)) if win_feas_deploy else 0.0
        extras: dict[str, Any] = {
            "pred_window_feasible_rate": (
                float(np.mean(pred_win_feas_deploy)) if pred_win_feas_deploy else 0.0
            ),
            "pred_window_feasible_per_deployment": pred_win_feas_deploy,
            "window_feasible_per_deployment": win_feas_deploy,
            "pi_step_per_deployment": feas_deploy,
            "fa_soft_per_deployment": fa_soft_deploy,
        }
        if track:
            extras.update(
                {
                    "tau_adapt": tau_adapt,
                    "d_to_R": d_to_R,
                    "d_to_opt": d_to_opt,
                    "recovery": recovery,
                    "hit": hit,
                    "x_depl": x_depl,
                    "mean_tau_adapt": (
                        float(np.nanmean(tau_adapt)) if tau_adapt else float("nan")
                    ),
                    "mean_recovery": (
                        float(np.nanmean(recovery)) if recovery else float("nan")
                    ),
                }
            )
            if record_traj:
                extras["traj_r"] = traj_r
                extras["traj_dR"] = traj_dR
                extras["traj_frac_pos"] = traj_frac_pos
        if record_gen_metrics:
            extras["gen"] = {
                "t": gen_t,
                "g": gen_g,
                "global_gen": gen_global,
                "R_strict": gen_r_strict,
                "R_soft": gen_r_soft,
                "pi_step": gen_pi_step,
                "R_hat": gen_r_hat,
            }
        if record_forecasts:
            extras["forecasts"] = forecast_rows
        return RunResult(
            predictor_name=getattr(self.predictor, "name", "unknown"),
            seed=self.env.seed,
            mean_fa=mean_fa,
            mean_fa_hat=mean_fa_hat,
            feasibility_rate=mean_feas,
            fa_per_deployment=fa_deploy,
            fa_hat_per_deployment=fa_hat_deploy,
            best_true_r_per_gen=best_true_r,
            generations=total_gens,
            n_deployments=len(fa_deploy),
            mean_fa_soft=mean_fa_soft,
            window_feasible_rate=win_feas,
            extras=extras,
        )
