#!/usr/bin/env python3
"""Select RQ4 global hyperparameters by mean paired EXACT ratio on Scal.

J(M, theta) = (1/9) sum_p (1/|S_p|) sum_{s in S_p} R(M,theta,p,s) / R(EXACT,p,s)

where S_p is the Scal seeds with EXACT > 0 and a present method fragment.
Each of the nine (W, rho) scenarios has equal weight. Seeds with EXACT <= 0
are skipped (same convention as plot_literature_wr_bars.load_ratio_matrix).

Writes:
  results/rq4_cal/selected.json
  results/rq4_cal/tables/tab_rq4_cal_selected.tex
  results/rq4_cal/tables/tab_rq4_cal_by_scenario.tex
  results/rq4_cal/tables/tab_rq4_cal_aggregate.tex
  results/rq4_cal/calibration_detail.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rq4_protocol as P  # noqa: E402


def _parse_wr(stem: str) -> tuple[int, float]:
    import re

    mh = re.search(r"_H(\d+)_", stem)
    ms = re.search(r"_sig([0-9.]+)_", stem)
    assert mh and ms
    return int(mh.group(1)), float(ms.group(1))


def _scenario_mean_ratio(
    stem: str,
    predictor: str,
    seeds: tuple[int, ...],
    main_dirs,
    method_dirs,
) -> tuple[float | None, int, int]:
    """Return (mean ratio, n_used, n_exact_zero) for one scenario."""
    ratios: list[float] = []
    n_zero = 0
    w, rho = _parse_wr(stem)
    for seed in seeds:
        exact_p = P.find_frag(main_dirs, P.cell_stem(w, rho), seed, "exact")
        meth_p = P.find_frag(method_dirs, stem, seed, predictor)
        if exact_p is None or meth_p is None:
            continue
        r_ex = P.mean_fa(exact_p)
        if r_ex <= 0:
            n_zero += 1
            continue
        ratios.append(P.mean_fa(meth_p) / r_ex)
    if not ratios:
        return None, 0, n_zero
    return float(np.mean(ratios)), len(ratios), n_zero


def _j_over_grid(
    stem_builder,
    predictor: str,
    seeds: tuple[int, ...],
    main_dirs,
    method_dirs,
) -> dict:
    """Require all 9 scenarios with at least half of Scal seeds usable."""
    per_scen: list[dict] = []
    vals: list[float] = []
    min_seeds = max(1, len(seeds) // 2)
    for w in P.W_LEVELS:
        for rho in P.RHO_LEVELS:
            stem = stem_builder(w, rho)
            mean_r, n_used, n_zero = _scenario_mean_ratio(
                stem, predictor, seeds, main_dirs, method_dirs
            )
            per_scen.append(
                {
                    "W": w,
                    "rho": rho,
                    "stem": stem,
                    "mean_ratio": mean_r,
                    "n_seeds": n_used,
                    "n_exact_zero": n_zero,
                }
            )
            if mean_r is not None and n_used >= min_seeds:
                vals.append(mean_r)
    j = float(np.mean(vals)) if len(vals) == 9 else None
    return {"J": j, "per_scenario": per_scen, "complete": j is not None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "rq4_cal")
    ap.add_argument("--seeds", type=str, default="scal", choices=("scal", "custom"))
    args = ap.parse_args()
    out = args.out_dir
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    seeds = P.SCAL_SEEDS

    main_dirs = list(P.DEFAULT_MAIN_DIRS)
    margin_dirs = list(P.DEFAULT_MARGIN_DIRS)
    lit_dirs = list(P.DEFAULT_LIT_DIRS)

    detail: dict = {"seeds": list(seeds), "candidates": {}}

    # ---- SM: per-method global lambda* ----
    lambda_star: dict[str, float] = {}
    lambda_j: dict[str, float] = {}
    for method in P.BASE_METHODS:
        best_lam = None
        best_j = -1.0
        rows = []
        for lam in P.LAM_LEVELS:
            dirs = main_dirs if lam == 0 else margin_dirs

            def builder(w, rho, _lam=lam):
                return P.cell_stem(w, rho, margin=_lam if _lam > 0 else None)

            res = _j_over_grid(builder, method, seeds, main_dirs, dirs)
            rows.append({"lambda": lam, **{k: res[k] for k in ("J", "complete")}})
            detail["candidates"].setdefault(f"sm_{method}", []).append(
                {"lambda": lam, **res}
            )
            if res["complete"] and res["J"] is not None and res["J"] > best_j:
                best_j = res["J"]
                best_lam = lam
        if best_lam is None:
            print(f"[warn] incomplete SM grid for {method}; no lambda* yet", flush=True)
        else:
            lambda_star[method] = float(best_lam)
            lambda_j[method] = float(best_j)
        detail[f"sm_{method}_summary"] = rows

    # ---- SP: global gamma* ----
    best_g = None
    best_gj = -1.0
    for g in P.SOFT_GAMMAS:
        res = _j_over_grid(
            lambda w, rho, _g=g: P.soft_stem(w, rho, _g),
            "seasonal",
            seeds,
            main_dirs,
            lit_dirs,
        )
        detail["candidates"].setdefault("sp", []).append({"gamma": g, **res})
        if res["complete"] and res["J"] is not None and res["J"] > best_gj:
            best_gj = res["J"]
            best_g = g
    if best_g is None:
        print("[warn] incomplete SP grid; no gamma* yet", flush=True)

    # ---- ESC: global (K, alpha)* ----
    best_ka = None
    best_kj = -1.0
    for k, a in P.SCENARIO_GRID:
        res = _j_over_grid(
            lambda w, rho, _k=k, _a=a: P.scenario_stem(w, rho, _k, _a),
            "seasonal",
            seeds,
            main_dirs,
            lit_dirs,
        )
        detail["candidates"].setdefault("esc", []).append(
            {"K": k, "alpha": a, **res}
        )
        if res["complete"] and res["J"] is not None and res["J"] > best_kj:
            best_kj = res["J"]
            best_ka = (k, a)
    if best_ka is None:
        print("[warn] incomplete ESC grid; no (K,alpha)* yet", flush=True)

    # ---- MO: no free params (report J if complete) ----
    mo = _j_over_grid(P.biobj_stem, "seasonal", seeds, main_dirs, lit_dirs)
    detail["mo"] = mo

    # Freeze only when every candidate on each grid has a complete 9-scenario J.
    # Otherwise a partially covered grid would pick whichever theta already exists
    # (e.g. only gamma=50 / lambda present in legacy dirs).
    sm_grids_complete = all(
        all(row.get("complete") for row in detail.get(f"sm_{m}_summary", []))
        for m in P.BASE_METHODS
    )
    sp_grid_complete = all(
        c.get("complete") for c in detail.get("candidates", {}).get("sp", [])
    ) and len(detail.get("candidates", {}).get("sp", [])) == len(P.SOFT_GAMMAS)
    esc_grid_complete = all(
        c.get("complete") for c in detail.get("candidates", {}).get("esc", [])
    ) and len(detail.get("candidates", {}).get("esc", [])) == len(P.SCENARIO_GRID)

    selected = {
        "protocol": {
            "scal_seeds": list(seeds),
            "stest_seeds": list(P.STEST_SEEDS),
            "W": list(P.W_LEVELS),
            "rho": list(P.RHO_LEVELS),
            "criterion": (
                "mean over 9 scenarios of mean Scal paired R_strict / R_strict(EXACT); "
                "seeds with EXACT<=0 skipped"
            ),
            "lambda_scope": "one global lambda* per base method (RQ4 only)",
        },
        "lambda_star": lambda_star,
        "lambda_star_J": lambda_j,
        "soft_gamma": best_g,
        "soft_gamma_J": None if best_g is None else best_gj,
        "scenario_K": None if best_ka is None else best_ka[0],
        "scenario_alpha": None if best_ka is None else best_ka[1],
        "scenario_J": None if best_ka is None else best_kj,
        "mo_J": mo.get("J"),
        "grid_complete": {
            "sm": sm_grids_complete,
            "sp": sp_grid_complete,
            "esc": esc_grid_complete,
            "mo": bool(mo.get("complete")),
        },
        "complete": bool(lambda_star)
        and len(lambda_star) == 4
        and best_g is not None
        and best_ka is not None
        and sm_grids_complete
        and sp_grid_complete
        and esc_grid_complete,
    }
    (out / "selected.json").write_text(json.dumps(selected, indent=2) + "\n")
    (out / "calibration_detail.json").write_text(json.dumps(detail, indent=2) + "\n")

    # ---- LaTeX: selected configs ----
    lines = [
        r"\begin{tabular}{llll}",
        r"\toprule",
        r"Method & Candidates & Selected & Mean $r$\\",
        r"\midrule",
    ]
    for method in P.BASE_METHODS:
        arm = {"myopic": "TMO", "sma": "SMA", "seasonal": "SEASONAL", "holt": "HW"}[
            method
        ]
        lam = lambda_star.get(method)
        jv = lambda_j.get(method)
        sel = "--" if lam is None else f"$\\lambda^\\star={lam:g}$"
        jj = "--" if jv is None else f"{jv:.3f}"
        lines.append(
            f"{arm}+SM & $\\lambda\\in\\{{0,0.5,\\ldots,3\\}}$ & {sel} & {jj}\\\\"
        )
    gsel = "--" if best_g is None else f"$\\gamma^\\star={best_g:g}$"
    gj = "--" if best_g is None else f"{best_gj:.3f}"
    lines.append(
        f"SEAS.+SP & $\\gamma\\in\\{{1,10,50,100\\}}$ & {gsel} & {gj}\\\\"
    )
    if best_ka is None:
        ksel, kj = "--", "--"
    else:
        ksel = f"$(K,\\alpha)^\\star=({best_ka[0]},{best_ka[1]:g})$"
        kj = f"{best_kj:.3f}"
    lines.append(
        "SEAS.+ESC & "
        "$K\\in\\{20,30,50\\}$, $\\alpha\\in\\{0.1,0.2\\}$ & "
        f"{ksel} & {kj}\\\\"
    )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (tables / "tab_rq4_cal_selected.tex").write_text("\n".join(lines))

    # Aggregate J summary
    agg = [
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"Configuration & $J$\\",
        r"\midrule",
    ]
    for method, lam in lambda_star.items():
        arm = {"myopic": "TMO", "sma": "SMA", "seasonal": "SEASONAL", "holt": "HW"}[
            method
        ]
        agg.append(f"{arm}+SM ($\\lambda={lam:g}$) & {lambda_j[method]:.3f}\\\\")
    if best_g is not None:
        agg.append(f"SEAS.+SP ($\\gamma={best_g:g}$) & {best_gj:.3f}\\\\")
    if best_ka is not None:
        agg.append(
            f"SEAS.+ESC ($K={best_ka[0]}$, $\\alpha={best_ka[1]:g}$) & {best_kj:.3f}\\\\"
        )
    if mo.get("J") is not None:
        agg.append(f"SEAS.+MO & {mo['J']:.3f}\\\\")
    agg += [r"\bottomrule", r"\end{tabular}", ""]
    (tables / "tab_rq4_cal_aggregate.tex").write_text("\n".join(agg))

    # By-scenario table for selected configs (if complete)
    by = [
        r"\begin{tabular}{ll" + "c" * 4 + "}",
        r"\toprule",
        r"$W$ & $\rho$ & TMO+SM & SMA+SM & SEAS.+SM & HW+SM\\",
        r"\midrule",
    ]
    if selected["complete"]:
        for w in P.W_LEVELS:
            for rho in P.RHO_LEVELS:
                cells = []
                for method in P.BASE_METHODS:
                    lam = lambda_star[method]
                    stem = P.cell_stem(w, rho, margin=lam if lam > 0 else None)
                    dirs = main_dirs if lam == 0 else margin_dirs
                    mean_r, _, _ = _scenario_mean_ratio(
                        stem, method, seeds, main_dirs, dirs
                    )
                    cells.append("--" if mean_r is None else f"{mean_r:.3f}")
                by.append(f"{w} & {rho:g} & " + " & ".join(cells) + r"\\")
    else:
        by.append(
            r"\multicolumn{6}{l}{Incomplete Scal coverage; rerun after calibration jobs.}\\"
        )
    by += [r"\bottomrule", r"\end{tabular}", ""]
    (tables / "tab_rq4_cal_by_scenario.tex").write_text("\n".join(by))

    # Also copy selected table into paper-elsevier/tables when complete
    paper_tables = ROOT.parent / "paper-elsevier" / "tables"
    if paper_tables.is_dir():
        for name in (
            "tab_rq4_cal_selected.tex",
            "tab_rq4_cal_aggregate.tex",
            "tab_rq4_cal_by_scenario.tex",
        ):
            (paper_tables / name).write_text((tables / name).read_text())

    print(json.dumps(selected, indent=2), flush=True)
    if not selected["complete"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
