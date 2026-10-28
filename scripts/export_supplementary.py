#!/usr/bin/env python3
"""Export compact per-seed and per-cell results for the supplementary material.

Walks the fragment JSONs written by ``run_parallel.py`` and writes

* ``supplementary/rstrict_per_seed.csv``   one row per (block, cell, scheme, seed)
* ``supplementary/rstrict_cell_summary.csv`` mean / sd / 95% CI per (block, cell, scheme)
* ``supplementary/README.md``              schema and reproduction commands

Columns of the per-seed file
    block                 results folder the fragment came from
    n, phi, W, delta_e, rho, margin, fitness_mode
    scheme                EXACT, ORACLE, myopic (TMO), sma, seasonal, holt
    seed                  seed (instance + dynamics + search stream)
    R_strict              mean over T deployments of the true strict robustness
    R_soft                mean over T deployments of the true soft robustness
    step_feasibility      fraction of window steps in which the deployed packing is feasible
    window_feasible_rate  fraction of deployments feasible in every step of the window
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_BLOCKS = (
    "main_n100",
    "margin_n100",
    "literature_n100",
    "literature_sm_n100",
    "literature_sm_fill",
    "heldout_n100/main",
    "heldout_n100/margin",
    "heldout_n100/literature",
    "heldout_n100/margin_rho2",
)

SCHEME_LABEL = {
    "exact": "EXACT",
    "oracle": "ORACLE",
    "myopic": "TMO",
    "sma": "SMA",
    "seasonal": "SEASONAL",
    "holt": "HW",
}


def _iter_fragments(block_dir: Path):
    for frag_dir in sorted(block_dir.glob("*/fragments")):
        for path in sorted(frag_dir.glob("seed*_*.json")):
            yield path


def _row(block: str, path: Path) -> dict | None:
    d = json.loads(path.read_text())
    cfg = d["config"]
    mode = str(cfg.get("fitness_mode") or "strict")
    return {
        "block": block,
        "n": cfg["n"],
        "phi": cfg["target"],
        "W": cfg["H"],
        "delta_e": cfg["tau"],
        "rho": cfg["sigma_ratio"],
        "margin": cfg.get("margin", 0.0),
        "fitness_mode": mode,
        "soft_gamma": cfg.get("soft_gamma") if mode == "soft_penalty" else "",
        "scenario_K": cfg.get("scenario_K") if mode == "scenario" else "",
        "scenario_alpha": cfg.get("scenario_alpha") if mode == "scenario" else "",
        "scheme": d["predictor"],
        "seed": d["seed"],
        "R_strict": d["mean_fa"],
        "R_soft": d.get("mean_fa_soft", ""),
        "step_feasibility": d.get("feasibility_rate", ""),
        "window_feasible_rate": d.get("window_feasible_rate", ""),
    }


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:  # pragma: no cover
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "supplementary")
    ap.add_argument("--blocks", type=str, default=",".join(DEFAULT_BLOCKS))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for block in [b.strip() for b in args.blocks.split(",") if b.strip()]:
        bdir = args.results / block
        if not bdir.is_dir():
            print(f"skip missing block {block}", file=sys.stderr)
            continue
        n0 = len(rows)
        for path in _iter_fragments(bdir):
            rows.append(_row(block, path))
        print(f"{block}: {len(rows) - n0} fragments", flush=True)

    fields = list(rows[0].keys())
    per_seed = args.out / "rstrict_per_seed.csv"
    with per_seed.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(
            sorted(
                rows,
                key=lambda r: (
                    r["block"], r["phi"], r["W"], r["delta_e"], r["rho"],
                    r["fitness_mode"], r["margin"], r["scheme"], r["seed"],
                ),
            )
        )

    groups: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        key = (
            r["block"], r["n"], r["phi"], r["W"], r["delta_e"], r["rho"],
            r["margin"], r["fitness_mode"], r["soft_gamma"], r["scenario_K"],
            r["scenario_alpha"], r["scheme"],
        )
        groups[key].append(float(r["R_strict"]))

    summ = args.out / "rstrict_cell_summary.csv"
    with summ.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "block", "n", "phi", "W", "delta_e", "rho", "margin",
                "fitness_mode", "soft_gamma", "scenario_K", "scenario_alpha",
                "scheme", "n_seeds", "R_strict_mean", "R_strict_sd",
                "R_strict_ci95_half",
            ]
        )
        for key in sorted(groups):
            v = np.asarray(groups[key], float)
            n = len(v)
            sd = float(np.std(v, ddof=1)) if n > 1 else 0.0
            half = (
                float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if n > 1 else 0.0
            )
            w.writerow([*key, n, f"{v.mean():.4f}", f"{sd:.4f}", f"{half:.4f}"])

    readme = args.out / "README.md"
    readme.write_text(
        f"""# Supplementary data: absolute R_strict

Generated by `scripts/export_supplementary.py` (commit `{_git_hash()}`,
Python {platform.python_version()}, {platform.platform()}).

* `rstrict_per_seed.csv`: one row per (block, cell, scheme, seed); {len(rows)} rows.
* `rstrict_cell_summary.csv`: mean, sample sd and Student-t 95% CI half-width over seeds.

`R_strict` is the mean over the T=50 deployments of the true strict robustness
(profit averaged over the W-step window if the packing is feasible in every
step, 0 otherwise). `R_soft` is the soft counterpart (infeasible steps score 0).
`step_feasibility` is the fraction of window steps in which the deployed packing
is feasible; `window_feasible_rate` is the fraction of deployments feasible in
all W steps.

Schemes: `exact` (EXACT), `oracle` (ORACLE), `myopic` (TMO), `sma` (SMA),
`seasonal` (SEASONAL), `holt` (HW). `margin` > 0 denotes the safety-margin
variant (+SM) of the scheme. `fitness_mode` is `strict` (default),
`soft_penalty` (SRP), `biobj` (MO) or `scenario` (ESC); mechanisms from the
literature are always run on top of `seasonal`.

Blocks and seeds
* `main_n100`, `margin_n100`: seeds 42-61.
* `literature_n100` (SRP/MO/ESC), `literature_sm_n100`, `literature_sm_fill`
  (additional margins): seeds 42-61.
* `heldout_n100/*`: seeds 62-81, parameters frozen from the seeds 42-61 runs.
* `heldout_n100/margin_rho2`: sensitivity check on seeds 62-81 (SEASONAL, lambda=0.5, rho=2).

Reproduction: see `scripts/run_parallel.py` (`--full`, `--noise`, `--frequency`,
`--horizon`, `--margin`, `--literature`), `scripts/run_heldout_n100.sh` for the
held-out seeds, and `scripts/make_appendix_tables.py` for the tables in
Appendix A of the paper.
"""
    )
    print(f"wrote {per_seed}\nwrote {summ}\nwrote {readme}")


if __name__ == "__main__":
    main()
