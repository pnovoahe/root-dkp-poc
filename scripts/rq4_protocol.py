"""Shared RQ4 calibration / independent-evaluation protocol constants.

Scal = {42..51} selects global hyperparameters by mean paired EXACT ratio
over nine (W, rho) cells. Stest = {52..71} is the frozen independent eval.
RQ3 (rho=0.5 margin ladders, per-(method,W) lambda*) is untouched.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

N = 100
TAU = 50
TARGET = "comb"
W_LEVELS = (2, 6, 10)
RHO_LEVELS = (0.0, 1.0, 2.0)
SCAL_SEEDS = tuple(range(42, 52))
STEST_SEEDS = tuple(range(52, 72))

LAM_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
SOFT_GAMMAS = (1.0, 10.0, 50.0, 100.0)
SCENARIO_GRID = (
    (20, 0.1),
    (20, 0.2),
    (30, 0.1),
    (30, 0.2),
    (50, 0.1),
    (50, 0.2),
)

BASE_METHODS = ("myopic", "sma", "seasonal", "holt")
METHOD_TO_ARM = {
    "myopic": "tmo",
    "sma": "sma",
    "seasonal": "seas",
    "holt": "hw",
}

SELECTED_PATH = ROOT / "results" / "rq4_cal" / "selected.json"

# Default search roots (order matters: first hit wins for a given fragment).
DEFAULT_MAIN_DIRS = (
    ROOT / "results" / "main_n100",
    ROOT / "results" / "heldout_n100" / "main",
    ROOT / "results" / "rq4_test" / "main",
)
DEFAULT_MARGIN_DIRS = (
    ROOT / "results" / "rq4_cal" / "margin",
    ROOT / "results" / "margin_n100",
    ROOT / "results" / "literature_sm_n100",
    ROOT / "results" / "literature_sm_fill",
    ROOT / "results" / "heldout_n100" / "margin",
    ROOT / "results" / "rq4_test" / "margin",
)
DEFAULT_LIT_DIRS = (
    ROOT / "results" / "rq4_cal" / "literature",
    ROOT / "results" / "literature_n100",
    ROOT / "results" / "literature_tune",
    ROOT / "results" / "heldout_n100" / "literature",
    ROOT / "results" / "rq4_test" / "literature",
)


def cell_stem(w: int, rho: float, *, margin: float | None = None) -> str:
    stem = f"n{N}_H{w}_tau{TAU}_{TARGET}_sig{rho:g}_P4"
    if margin is not None and float(margin) > 0:
        stem = f"{stem}_m{float(margin):g}"
    return stem


def soft_stem(w: int, rho: float, gamma: float) -> str:
    return f"{cell_stem(w, rho)}_fmsoft_penalty_g{float(gamma):g}"


def biobj_stem(w: int, rho: float) -> str:
    return f"{cell_stem(w, rho)}_fmbiobj"


def scenario_stem(w: int, rho: float, k: int, alpha: float) -> str:
    return f"{cell_stem(w, rho)}_fmscenario_K{int(k)}_a{float(alpha):g}"


def find_frag(
    dirs: tuple[Path, ...] | list[Path],
    stem: str,
    seed: int,
    predictor: str,
) -> Path | None:
    """Return first existing fragment path under any root (supports one-level nest)."""
    name = f"seed{seed}_{predictor}.json"
    for base in dirs:
        if not base.is_dir():
            continue
        direct = base / stem / "fragments" / name
        if direct.is_file():
            return direct
        # literature_tune/<tag>/<stem>/fragments/...
        try:
            children = list(base.iterdir())
        except OSError:
            continue
        for child in children:
            if not child.is_dir():
                continue
            cand = child / stem / "fragments" / name
            if cand.is_file():
                return cand
    return None


def mean_fa(path: Path) -> float:
    return float(json.loads(path.read_text())["mean_fa"])


def paired_ratio(method_fa: float, exact_fa: float) -> float | None:
    """Seed-level paired ratio; None when EXACT baseline is non-positive."""
    if exact_fa <= 0:
        return None
    return float(method_fa) / float(exact_fa)


def load_selected(path: Path | None = None) -> dict:
    p = path or SELECTED_PATH
    if not p.is_file():
        return {}
    return json.loads(p.read_text())


def lambda_star_global(selected: dict | None = None) -> dict[str, float]:
    """Per-base-method global lambda* for RQ4 (not per-W)."""
    sel = selected if selected is not None else load_selected()
    raw = sel.get("lambda_star", {})
    return {str(k): float(v) for k, v in raw.items()}
