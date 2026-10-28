#!/usr/bin/env python3
"""Evaluate ceiling / predictability gates on a completed results directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ONLINE = ("myopic", "sma", "seasonal", "holt")
STRUCTURED = ("seasonal", "holt")


def _load_cell_means(cell_dir: Path) -> dict[str, float] | None:
    mean_path = cell_dir / "mean_fa.json"
    if not mean_path.exists():
        return None
    payload = json.loads(mean_path.read_text())
    out = {}
    for name, vals in payload.get("mean_fa", {}).items():
        if not vals:
            return None
        out[name] = float(np.mean(vals))
    return out


def evaluate_gates(out_dir: Path, tol: float = 1e-6) -> tuple[bool, str]:
    lines: list[str] = []
    cells = sorted(
        d for d in out_dir.iterdir() if d.is_dir() and (d / "mean_fa.json").exists()
    )
    if not cells:
        return False, "No complete cells found."

    exact_ok = True
    oracle_ok = True
    clean_structured_wins = 0
    clean_total = 0
    clean_seasonal_holt = []
    clean_myopic = []
    clean_sma = []

    lines.append(f"Cells: {len(cells)}")
    for cell_dir in cells:
        means = _load_cell_means(cell_dir)
        if means is None or "exact" not in means:
            lines.append(f"  SKIP {cell_dir.name} (incomplete)")
            continue
        label = cell_dir.name
        exact = means["exact"]
        others = {k: v for k, v in means.items() if k != "exact"}
        beat = [k for k, v in others.items() if v > exact + tol]
        if beat:
            exact_ok = False
            lines.append(f"  FAIL exact ceiling {label}: beaten by {beat}")
        else:
            lines.append(
                f"  OK exact {label}: exact={exact:.2f} best_other="
                f"{max(others.values()):.2f}"
            )

        if "oracle" in means:
            oracle = means["oracle"]
            online_beat = [
                k for k in ONLINE if k in means and means[k] > oracle + tol
            ]
            if online_beat:
                oracle_ok = False
                lines.append(f"  FAIL oracle ceiling {label}: beaten by {online_beat}")

        # Predictability on clean cells (sig0)
        if "_sig0_" in label or label.endswith("_sig0_P4"):
            if all(k in means for k in ONLINE):
                clean_total += 1
                best_online = max(ONLINE, key=lambda k: means[k])
                if best_online in STRUCTURED:
                    clean_structured_wins += 1
                clean_seasonal_holt.append(
                    0.5 * (means["seasonal"] + means["holt"])
                )
                clean_myopic.append(means["myopic"])
                clean_sma.append(means["sma"])

    pred_ok = True
    if clean_total == 0:
        pred_ok = False
        lines.append("FAIL predictability: no clean (σ=0) cells")
    else:
        maj = clean_structured_wins / clean_total
        avg_sh = float(np.mean(clean_seasonal_holt))
        avg_m = float(np.mean(clean_myopic))
        avg_s = float(np.mean(clean_sma))
        lines.append(
            f"Predictability clean cells: structured best in "
            f"{clean_structured_wins}/{clean_total} ({maj:.0%}); "
            f"avg seasonal/holt={avg_sh:.2f} myopic={avg_m:.2f} sma={avg_s:.2f}"
        )
        if maj < 0.5 or not (avg_sh > avg_m and avg_sh > avg_s):
            pred_ok = False
            lines.append("FAIL predictability gate")
        else:
            lines.append("OK predictability gate")

    ok = exact_ok and oracle_ok and pred_ok
    lines.append(
        f"\nGATES: exact={'PASS' if exact_ok else 'FAIL'} "
        f"oracle={'PASS' if oracle_ok else 'FAIL'} "
        f"predict={'PASS' if pred_ok else 'FAIL'} → "
        f"{'ALL PASS' if ok else 'STOP'}"
    )
    return ok, "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Ceiling / predictability gate check")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    ok, report = evaluate_gates(args.out_dir)
    print(report)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
