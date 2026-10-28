#!/usr/bin/env python3
"""
Forecast quality of the white-box predictors, independently of any search.

For every (operator, noise ratio, predictor) we replay the environment
sequences that the campaign uses, ask each predictor for its H-step forecast at
every deployment, and measure

  nMAE  normalized mean absolute error of the changing component over h >= 1,
        expressed as a fraction of the signal amplitude A;
  q     the optimism rate, i.e. the fraction of forecast entries that err on
        the unsafe side of the constraint (an under-forecast weight or an
        over-forecast capacity). For an unbiased point forecast q ~ 0.5.

q is what governs window feasibility: if a deployed packing selects k items and
the window has H-1 forecast steps, the probability that no constraint entry is
optimistic is roughly (1-q) raised to the number of independent entries, which
collapses quickly. Writes paper/tables/forecast_accuracy.tex.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.dynamics import realized_amplitudes  # noqa: E402
from root_dkp_poc.forecasting.registry import create_predictor  # noqa: E402
from root_dkp_poc.problem.environment import DynamicKnapsackEnvironment  # noqa: E402

TABLE_DIR = ROOT.parent / "paper" / "tables"

TARGETS = ("p", "w", "C", "comb")
TL = {"p": r"$\Phi_p$", "w": r"$\Phi_w$", "C": r"$\Phi_C$",
      "comb": r"$\Phi_{\mathrm{comb}}$"}
METHODS = ("myopic", "sma", "seasonal", "holt")
ML = {"myopic": "TMO", "sma": "SMA", "seasonal": "SEASONAL", "holt": "HW"}
SIGMAS = (0.0, 0.5, 2.0)


def evaluate(target: str, sigma: float, H: int, n_seeds: int,
             n_deploy: int) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for name in METHODS:
        errs_c, errs_w, errs_p = [], [], []
        opt_c, opt_w = [], []
        for seed in range(n_seeds):
            env = DynamicKnapsackEnvironment(
                n=50, n_deploy=n_deploy, n_envs=n_deploy + H - 1,
                target=target, period=4.0, sigma_ratio=sigma,
                instance_class="bou-s-c", seed=seed, H_pad=H,
            )
            env.reset(seed)
            pred = create_predictor(name, period=4.0)
            # Errors are normalized by the amplitude actually realized by the
            # generator, which is per item for the weight and profit vectors.
            amps = {
                k: np.maximum(np.asarray(v, dtype=float), 1e-9)
                for k, v in realized_amplitudes(target, env.base).items()
            }
            for d in range(n_deploy):
                fc = pred.predict(env.history, H, env.changing_components)
                truth = env.future_environments(H)
                for h in range(1, min(H, len(truth))):
                    if "C" in env.changing_components:
                        e = fc[h].capacity - truth[h].capacity
                        errs_c.append(abs(e) / float(amps["C"]))
                        opt_c.append(1.0 if e > 0 else 0.0)
                    if "w" in env.changing_components:
                        e = fc[h].weights - truth[h].weights
                        errs_w.append(float(np.mean(np.abs(e) / amps["w"])))
                        opt_w.append(np.mean(e < 0))
                    if "p" in env.changing_components:
                        e = fc[h].profits - truth[h].profits
                        errs_p.append(float(np.mean(np.abs(e) / amps["p"])))
                if d < n_deploy - 1:
                    env.advance()
        out[name] = {
            "nmae_C": float(np.mean(errs_c)) if errs_c else np.nan,
            "nmae_w": float(np.mean(errs_w)) if errs_w else np.nan,
            "nmae_p": float(np.mean(errs_p)) if errs_p else np.nan,
            "q_C": float(np.mean(opt_c)) if opt_c else np.nan,
            "q_w": float(np.mean(opt_w)) if opt_w else np.nan,
        }
    return out


def _f(v: float, nd: int = 3) -> str:
    return "--" if not np.isfinite(v) else f"{v:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-deploy", type=int, default=50)
    args = ap.parse_args()

    rows: list[str] = []
    print(f"{'op':6s} {'sig':5s} {'method':9s} "
          f"{'nMAE_p':>8s} {'nMAE_w':>8s} {'nMAE_C':>8s} {'q_w':>6s} {'q_C':>6s}")
    for target in TARGETS:
        for sigma in SIGMAS:
            res = evaluate(target, sigma, args.H, args.seeds, args.n_deploy)
            for m in METHODS:
                r = res[m]
                print(f"{target:6s} {sigma:<5g} {ML[m]:9s} "
                      f"{_f(r['nmae_p']):>8s} {_f(r['nmae_w']):>8s} "
                      f"{_f(r['nmae_C']):>8s} {_f(r['q_w'],2):>6s} "
                      f"{_f(r['q_C'],2):>6s}", flush=True)
                # aggregate a single constraint-side nMAE / q for the table
                nmae_con = np.nanmean([r["nmae_w"], r["nmae_C"]])
                q_con = np.nanmean([r["q_w"], r["q_C"]])
                lab = TL[target] if (sigma == SIGMAS[0] and m == METHODS[0]) else ""
                sg = f"{sigma:g}" if m == METHODS[0] else ""
                rows.append(
                    f"{lab} & {sg} & {ML[m]} & {_f(r['nmae_p'])} & "
                    f"{_f(nmae_con)} & {_f(q_con, 2)} \\\\"
                )
            rows.append(r"\addlinespace")
        rows.append(r"\midrule")

    body = "\n".join(rows)
    for tail in (r"\midrule", r"\addlinespace"):
        body = body.rstrip("\n").removesuffix(tail).rstrip("\n")
    tex = (
        "% auto-generated by scripts/forecast_accuracy.py\n"
        r"\begin{tabularx}{\fulllength}{lllrrr}" "\n"
        r"\toprule" "\n"
        r"\textbf{Operator} & \textbf{$\sigma/A$} & \textbf{Method} & "
        r"\textbf{nMAE (profits)} & \textbf{nMAE (constraint)} & "
        r"\textbf{$q$} \\" "\n"
        r"\midrule" "\n" + body + "\n"
        r"\bottomrule" "\n"
        r"\end{tabularx}" "\n"
    )
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / "forecast_accuracy.tex").write_text(tex)
    print(f"\nWrote {TABLE_DIR/'forecast_accuracy.tex'}")


if __name__ == "__main__":
    main()
