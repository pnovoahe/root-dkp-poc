#!/usr/bin/env python3
"""LaTeX tables for the Elsevier manuscript (aggregate comparison + Appendix A).

Reads fragment JSONs only; no simulation is run.

Writes into ``--out`` (default ``../paper-elsevier/tables``):
    tab_lit_aggregate.tex   Sec. 5.4 table (ratio, rank, original and held-out seeds)
    tab_A1_baselines.tex    absolute R_strict, baselines, Phi_comb
    tab_A2_margin.tex       absolute R_strict, lambda = 0 vs frozen lambda*
    tab_A3_literature.tex   absolute R_strict, 11 arms + EXACT (+ held-out block)
    literature_stats.json   Friedman / NS-clique summary used in the text
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import plot_literature_wr_bars as plb  # noqa: E402
from root_dkp_poc.experiment.stats import friedman_wilcoxon_holm  # noqa: E402

N, TAU, TARGET = plb.N, plb.TAU, plb.TARGET
W_LEVELS, RHO_LEVELS = plb.W_LEVELS, plb.RHO_LEVELS
ARMS, LABEL = plb.ARMS, plb.ARM_LABELS

# RQ4 protocol: Scal = calibration, Stest = independent evaluation.
SCAL_SEEDS = tuple(range(42, 52))
STEST_SEEDS = tuple(range(52, 72))
# RQ3 appendix tables (A1/A2): twenty seeds used in the main factor study.
RQ3_SEEDS = tuple(range(42, 62))
# Legacy aliases.
ORIG_SEEDS = RQ3_SEEDS
HELD_SEEDS = STEST_SEEDS


def _cell(w: int, rho: float) -> str:
    return f"n{N}_H{w}_tau{TAU}_{TARGET}_sig{rho:g}_P4"


def _fa(path: Path) -> float:
    return float(json.loads(path.read_text())["mean_fa"])


def _main_vals(main: Path, w: int, rho: float, pred: str, seeds) -> np.ndarray:
    frag = main / _cell(w, rho) / "fragments"
    return np.array([_fa(frag / f"seed{s}_{pred}.json") for s in seeds])


def _arm_vals(arm, w, rho, seeds, main, lit, sm_dirs) -> np.ndarray | None:
    out = []
    for s in seeds:
        p = plb._path_for_arm(arm, w, rho, s, main, lit, sm_dirs)
        if p is None or not p.is_file():
            return None
        out.append(_fa(p))
    return np.array(out)


def _fmt(v: np.ndarray, sd: bool = True) -> str:
    if v is None:
        return "--"
    if sd:
        return f"{v.mean():,.0f} ({v.std(ddof=1):,.0f})".replace(",", "")
    return f"{v.mean():,.0f}".replace(",", "")


def _stats_for(seeds, main, lit, sm_dirs):
    plb.SEEDS = tuple(seeds)
    X = plb.load_all_blocks(main, lit, sm_dirs)
    if X.shape[0] < 3:
        return None
    rep = friedman_wilcoxon_holm(X, list(ARMS))
    order = list(np.argsort(rep.ranks))
    names = [ARMS[i] for i in order]
    ns_pairs = {
        frozenset((pr.a, pr.b)) for pr in rep.pairwise if not pr.significant_05
    }
    cliques = plb._maximal_ns_cliques(names, ns_pairs)
    # per-cell best arm by mean ratio
    best = {a: 0 for a in ARMS}
    for w in W_LEVELS:
        for rho in RHO_LEVELS:
            M = plb.load_ratio_matrix(w, rho, main, lit, sm_dirs)
            if M.shape[0]:
                best[ARMS[int(np.argmax(M.mean(axis=0)))]] += 1
    return {
        "n_blocks": int(X.shape[0]),
        "ratio_mean": {a: float(X[:, i].mean()) for i, a in enumerate(ARMS)},
        "rank": {a: float(rep.ranks[i]) for i, a in enumerate(ARMS)},
        "best_cells": best,
        "friedman_chi2": rep.friedman_stat,
        "friedman_p": rep.friedman_p,
        "order": names,
        "ns_cliques": [[names[i] for i in range(a, b + 1)] for a, b in cliques],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT.parent / "paper-elsevier" / "tables")
    ap.add_argument(
        "--main-dir",
        type=Path,
        default=ROOT / "results" / "rq4_test" / "main",
    )
    ap.add_argument(
        "--lit-dir",
        type=Path,
        default=ROOT / "results" / "rq4_test" / "literature",
    )
    ap.add_argument(
        "--cal-main",
        type=Path,
        default=ROOT / "results" / "main_n100",
    )
    ap.add_argument(
        "--cal-lit",
        type=Path,
        default=ROOT / "results" / "literature_n100",
    )
    ap.add_argument(
        "--heldout",
        type=Path,
        default=ROOT / "results" / "rq4_test",
        help="Independent-eval root (expects main/, literature/, margin/)",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # Fall back to legacy dirs until rq4_test is populated.
    main_dir = args.main_dir if args.main_dir.is_dir() else ROOT / "results" / "main_n100"
    lit_dir = args.lit_dir if args.lit_dir.is_dir() else ROOT / "results" / "literature_n100"
    sm_dirs = [
        ROOT / "results" / "rq4_test" / "margin",
        ROOT / "results" / "rq4_cal" / "margin",
        ROOT / "results" / "margin_n100",
        ROOT / "results" / "literature_sm_n100",
        ROOT / "results" / "literature_sm_fill",
        ROOT / "results" / "heldout_n100" / "margin",
    ]
    cal_main = args.cal_main
    cal_lit = args.cal_lit
    cal_sm = sm_dirs
    ho_main = args.heldout / "main"
    ho_lit = args.heldout / "literature"
    ho_sm = [args.heldout / "margin"]
    have_ho = ho_main.is_dir() and ho_lit.is_dir() and ho_sm[0].is_dir()

    # ---------------- aggregate (Sec. 5.4) ----------------
    # Calibration block = Scal (reporting only); primary ranks = Stest.
    st_o = _stats_for(SCAL_SEEDS, cal_main, cal_lit, cal_sm)
    st_h = _stats_for(STEST_SEEDS, ho_main if have_ho else main_dir,
                      ho_lit if have_ho else lit_dir,
                      ho_sm if have_ho else sm_dirs)
    (args.out / "literature_stats.json").write_text(
        json.dumps({"calibration_scal": st_o, "independent_stest": st_h,
                    "original": st_o, "heldout": st_h}, indent=2)
    )
    if st_h is None and st_o is None:
        print("WARNING: no complete Scal/Stest blocks yet; writing placeholder aggregate")
        (args.out / "tab_lit_aggregate.tex").write_text(
            "% RQ4 aggregate pending independent evaluation\n"
        )
    else:
        order = (st_h or st_o)["order"]
        rows = []
        for a in order:
            if st_o:
                r = (
                    f"{LABEL[a]} & {st_o['ratio_mean'][a]:.3f} & "
                    f"{st_o['rank'][a]:.2f} & {st_o['best_cells'][a]}"
                )
            else:
                r = f"{LABEL[a]} & -- & -- & --"
            if st_h:
                r += f" & {st_h['ratio_mean'][a]:.3f} & {st_h['rank'][a]:.2f}"
                r += f" & {st_h['order'].index(a) + 1}"
            rows.append(r + r" \\")
        if st_h:
            head = (
                r"\begin{tabular}{lcccccc}" "\n" r"\toprule" "\n"
                r" & \multicolumn{3}{c}{Seeds 42--51 (calibration)} "
                r"& \multicolumn{3}{c}{Seeds 52--71 (independent)}\\" "\n"
                r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" "\n"
                r"Scheme & Ratio & Rank & Best in & Ratio & Rank & Pos.\\" "\n"
                r"\midrule"
            )
        else:
            head = (
                r"\begin{tabular}{lccc}" "\n" r"\toprule" "\n"
                r"Scheme & Ratio & Rank & Best in\\" "\n" r"\midrule"
            )
        (args.out / "tab_lit_aggregate.tex").write_text(
            head + "\n" + "\n".join(rows) + "\n" + r"\bottomrule" "\n" r"\end{tabular}" "\n"
        )

    # ---------------- A1: baselines (RQ3 seeds; always mean (sd)) ----------------
    preds = ("exact", "oracle", "myopic", "sma", "seasonal", "holt")
    a1_main = cal_main if cal_main.is_dir() else main_dir
    a1 = [
        r"\begin{tabular}{llcccccc}", r"\toprule",
        r"$W$ & $\rho$ & EXACT & ORACLE & TMO & SMA & SEASONAL & HW\\", r"\midrule",
    ]
    for w in W_LEVELS:
        for k, rho in enumerate((0.0, 0.5, 1.0, 2.0)):
            try:
                cells = [_fmt(_main_vals(a1_main, w, rho, p, RQ3_SEEDS)) for p in preds]
            except FileNotFoundError:
                continue
            wl = str(w) if k == 0 else ""
            a1.append(f"{wl} & {rho:g} & " + " & ".join(cells) + r" \\")
        a1.append(r"\addlinespace")
    a1[-1] = r"\bottomrule"
    a1.append(r"\end{tabular}")
    (args.out / "tab_A1_baselines.tex").write_text("\n".join(a1) + "\n")

    # ---------------- A2: margin (RQ3 lambda*(scheme,W); always mean (sd)) ----------------
    methods = ("myopic", "sma", "seasonal", "holt")
    a2_sm = [
        ROOT / "results" / "margin_n100",
        ROOT / "results" / "literature_sm_n100",
        ROOT / "results" / "literature_sm_fill",
        *sm_dirs,
    ]

    def _rq3_sm_frag(method: str, w: int, rho: float) -> Path | None:
        lam = float(plb.LAMBDA_STAR_RQ3[(method, w)])
        stem = f"n{N}_H{w}_tau{TAU}_{TARGET}_sig{rho:g}_P4_m{lam:g}"
        for base in a2_sm:
            frag = base / stem / "fragments"
            if any((frag / f"seed{s}_{method}.json").is_file() for s in RQ3_SEEDS):
                return frag
        return None

    a2 = [
        r"\begin{tabular}{llcccccccc}", r"\toprule",
        r" & & \multicolumn{2}{c}{TMO} & \multicolumn{2}{c}{SMA} & \multicolumn{2}{c}{SEASONAL} & \multicolumn{2}{c}{HW}\\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
        r"$W$ & $\rho$ & $\lambda{=}0$ & $\lambda^\star$ & $\lambda{=}0$ & $\lambda^\star$ & $\lambda{=}0$ & $\lambda^\star$ & $\lambda{=}0$ & $\lambda^\star$\\",
        r"\midrule",
    ]
    for w in W_LEVELS:
        for k, rho in enumerate((0.0, 0.5, 1.0, 2.0)):
            cells = []
            for m in methods:
                try:
                    v0 = _main_vals(a1_main, w, rho, m, RQ3_SEEDS)
                except FileNotFoundError:
                    v0 = None
                # At rho=0 the margin vanishes: report the same absolute value.
                if rho == 0.0:
                    v1 = v0
                else:
                    frag = _rq3_sm_frag(m, w, rho)
                    if frag is None:
                        v1 = None
                    else:
                        vals = []
                        for s in RQ3_SEEDS:
                            fp = frag / f"seed{s}_{m}.json"
                            if not fp.is_file():
                                vals = None
                                break
                            vals.append(_fa(fp))
                        v1 = None if vals is None else np.array(vals)
                cells += [_fmt(v0), _fmt(v1)]
            wl = str(w) if k == 0 else ""
            a2.append(f"{wl} & {rho:g} & " + " & ".join(cells) + r" \\")
        a2.append(r"\addlinespace")
    a2[-1] = r"\bottomrule"
    a2.append(r"\end{tabular}")
    (args.out / "tab_A2_margin.tex").write_text("\n".join(a2) + "\n")

    # ---------------- A3: literature (always mean (sd)) ----------------
    def lit_block(seeds, main, lit, sms) -> list[str]:
        plb.SEEDS = tuple(seeds)
        out = []
        try:
            ex = [
                _fmt(_main_vals(main, w, rho, "exact", seeds))
                for w in W_LEVELS for rho in RHO_LEVELS
            ]
        except FileNotFoundError:
            ex = ["--"] * (len(W_LEVELS) * len(RHO_LEVELS))
        out.append("EXACT & " + " & ".join(ex) + r" \\")
        try:
            ora = [
                _fmt(_main_vals(main, w, rho, "oracle", seeds))
                for w in W_LEVELS for rho in RHO_LEVELS
            ]
        except FileNotFoundError:
            ora = ["--"] * (len(W_LEVELS) * len(RHO_LEVELS))
        out.append(r"ORACLE & " + " & ".join(ora) + r" \\")
        for a in ARMS:
            cells = [
                _fmt(_arm_vals(a, w, rho, seeds, main, lit, sms))
                for w in W_LEVELS for rho in RHO_LEVELS
            ]
            out.append(f"{LABEL[a]} & " + " & ".join(cells) + r" \\")
        return out

    head3 = [
        r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
        r" & \multicolumn{3}{c}{$W=2$} & \multicolumn{3}{c}{$W=6$} & \multicolumn{3}{c}{$W=10$}\\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"Scheme & $\rho{=}0$ & $1$ & $2$ & $\rho{=}0$ & $1$ & $2$ & $\rho{=}0$ & $1$ & $2$\\",
    ]
    a3 = head3 + [
        r"\midrule",
        r"\multicolumn{10}{l}{\emph{Seeds 42--51 (calibration)}}\\",
    ]
    a3 += lit_block(SCAL_SEEDS, cal_main, cal_lit, cal_sm)
    if have_ho:
        a3 += [
            r"\midrule",
            r"\multicolumn{10}{l}{\emph{Seeds 52--71 (independent)}}\\",
        ]
        a3 += lit_block(STEST_SEEDS, ho_main, ho_lit, ho_sm)
    a3 += [r"\bottomrule", r"\end{tabular}"]
    (args.out / "tab_A3_literature.tex").write_text("\n".join(a3) + "\n")

    print(json.dumps({"original": st_o, "heldout": st_h}, indent=2))


if __name__ == "__main__":
    main()
