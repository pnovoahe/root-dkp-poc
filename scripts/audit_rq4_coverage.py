#!/usr/bin/env python3
"""Audit Scal/Stest fragment coverage for the RQ4 calibration protocol."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rq4_protocol as P  # noqa: E402


def _count(
    kind: str,
    stem_fn,
    seeds: tuple[int, ...],
    dirs,
    predictor: str,
    **kwargs,
) -> dict:
    present = 0
    missing: list[str] = []
    exact_zero = 0
    for w in P.W_LEVELS:
        for rho in P.RHO_LEVELS:
            stem = stem_fn(w, rho, **kwargs) if kwargs else stem_fn(w, rho)
            for seed in seeds:
                frag = P.find_frag(dirs, stem, seed, predictor)
                if frag is None:
                    missing.append(f"{stem}/seed{seed}_{predictor}")
                    continue
                present += 1
                if predictor == "exact" and P.mean_fa(frag) <= 0:
                    exact_zero += 1
    total = len(P.W_LEVELS) * len(P.RHO_LEVELS) * len(seeds)
    return {
        "kind": kind,
        "predictor": predictor,
        "present": present,
        "total": total,
        "missing": len(missing),
        "missing_examples": missing[:8],
        "exact_zero": exact_zero,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "rq4_cal" / "coverage_audit.json",
    )
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "scal_seeds": list(P.SCAL_SEEDS),
        "stest_seeds": list(P.STEST_SEEDS),
        "scenarios": [
            {"W": w, "rho": rho} for w in P.W_LEVELS for rho in P.RHO_LEVELS
        ],
        "scal": {},
        "stest": {},
        "gaps_for_calibration": [],
    }

    # EXACT baselines
    for label, seeds in (("scal", P.SCAL_SEEDS), ("stest", P.STEST_SEEDS)):
        report[label]["exact"] = _count(
            "exact", P.cell_stem, seeds, P.DEFAULT_MAIN_DIRS, "exact"
        )

    # Point forecasts (lambda=0)
    for method in P.BASE_METHODS:
        report["scal"][f"base_{method}"] = _count(
            f"base_{method}", P.cell_stem, P.SCAL_SEEDS, P.DEFAULT_MAIN_DIRS, method
        )

    # Margin ladder on Scal (needed for lambda* selection)
    for lam in P.LAM_LEVELS:
        for method in P.BASE_METHODS:
            key = f"sm_{method}_m{lam:g}"
            dirs = P.DEFAULT_MARGIN_DIRS if lam > 0 else P.DEFAULT_MAIN_DIRS
            # lambda=0 lives in main; lambda>0 in margin dirs (stem includes _m)
            def stem_fn(w, rho, _lam=lam):
                return P.cell_stem(w, rho, margin=_lam if _lam > 0 else None)

            row = _count(key, stem_fn, P.SCAL_SEEDS, dirs, method)
            report["scal"][key] = row
            # Missing for rho in {0,1} is the main overnight gap when lam>0
            if lam > 0 and row["missing"] > 0:
                report["gaps_for_calibration"].append(
                    {
                        "family": "margin",
                        "method": method,
                        "lambda": lam,
                        "missing": row["missing"],
                        "total": row["total"],
                    }
                )

    # SP / ESC / MO candidates
    for g in P.SOFT_GAMMAS:
        key = f"sp_g{g:g}"
        row = _count(
            key,
            lambda w, rho, _g=g: P.soft_stem(w, rho, _g),
            P.SCAL_SEEDS,
            P.DEFAULT_LIT_DIRS,
            "seasonal",
        )
        report["scal"][key] = row
        if row["missing"] > 0:
            report["gaps_for_calibration"].append(
                {
                    "family": "soft_penalty",
                    "gamma": g,
                    "missing": row["missing"],
                    "total": row["total"],
                }
            )

    report["scal"]["mo"] = _count(
        "mo", P.biobj_stem, P.SCAL_SEEDS, P.DEFAULT_LIT_DIRS, "seasonal"
    )

    for k, a in P.SCENARIO_GRID:
        key = f"esc_K{k}_a{a:g}"
        row = _count(
            key,
            lambda w, rho, _k=k, _a=a: P.scenario_stem(w, rho, _k, _a),
            P.SCAL_SEEDS,
            P.DEFAULT_LIT_DIRS,
            "seasonal",
        )
        report["scal"][key] = row
        if row["missing"] > 0:
            report["gaps_for_calibration"].append(
                {
                    "family": "scenario",
                    "K": k,
                    "alpha": a,
                    "missing": row["missing"],
                    "total": row["total"],
                }
            )

    # Summarize missing by family
    gap_sum: dict[str, int] = defaultdict(int)
    for g in report["gaps_for_calibration"]:
        gap_sum[g["family"]] += int(g["missing"])
    report["gap_totals"] = dict(gap_sum)

    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"out": str(args.out), "gap_totals": report["gap_totals"],
                      "scal_exact": report["scal"]["exact"],
                      "stest_exact": report["stest"]["exact"]}, indent=2))


if __name__ == "__main__":
    main()
