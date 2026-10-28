#!/usr/bin/env python3
"""Symlink reusable Stest fragments into results/rq4_test for resume.

Only links fragments whose config matches frozen theta* in selected.json.
Sources: main_n100 (52-61), heldout_n100 (62-71), literature_*, margin_*.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rq4_protocol as P  # noqa: E402


def _link(src: Path, dst: Path) -> bool:
    if dst.is_file() or dst.is_symlink():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst.symlink_to(src.resolve())
        return True
    except OSError:
        dst.write_bytes(src.read_bytes())
        return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "rq4_test")
    args = ap.parse_args()
    sel_path = P.SELECTED_PATH
    if not sel_path.is_file():
        raise SystemExit(f"missing {sel_path}")
    sel = json.loads(sel_path.read_text())
    if not sel.get("complete"):
        raise SystemExit("selected.json incomplete")

    lambda_star = {k: float(v) for k, v in sel["lambda_star"].items()}
    gamma = float(sel["soft_gamma"])
    k = int(sel["scenario_K"])
    alpha = float(sel["scenario_alpha"])

    n_linked = 0
    for seed in P.STEST_SEEDS:
        for w in P.W_LEVELS:
            for rho in P.RHO_LEVELS:
                # baselines
                for pred in ("exact", "oracle", "myopic", "sma", "seasonal", "holt"):
                    src = P.find_frag(
                        P.DEFAULT_MAIN_DIRS, P.cell_stem(w, rho), seed, pred
                    )
                    if src is None:
                        continue
                    dst = (
                        args.out_dir
                        / "main"
                        / P.cell_stem(w, rho)
                        / "fragments"
                        / f"seed{seed}_{pred}.json"
                    )
                    if _link(src, dst):
                        n_linked += 1

                # SM at global lambda*
                for method, lam in lambda_star.items():
                    if lam <= 0:
                        continue
                    stem = P.cell_stem(w, rho, margin=lam)
                    src = P.find_frag(P.DEFAULT_MARGIN_DIRS, stem, seed, method)
                    if src is None:
                        continue
                    dst = (
                        args.out_dir
                        / "margin"
                        / stem
                        / "fragments"
                        / f"seed{seed}_{method}.json"
                    )
                    if _link(src, dst):
                        n_linked += 1

                # SP / MO / ESC
                for stem, pred in (
                    (P.soft_stem(w, rho, gamma), "seasonal"),
                    (P.biobj_stem(w, rho), "seasonal"),
                    (P.scenario_stem(w, rho, k, alpha), "seasonal"),
                ):
                    src = P.find_frag(P.DEFAULT_LIT_DIRS, stem, seed, pred)
                    if src is None:
                        continue
                    dst = (
                        args.out_dir
                        / "literature"
                        / stem
                        / "fragments"
                        / f"seed{seed}_{pred}.json"
                    )
                    if _link(src, dst):
                        n_linked += 1

    print(f"linked_or_copied={n_linked} into {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
