#!/usr/bin/env python3
"""Aggregate completed full20 cells into stats, plots, and a paper snippet."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from root_dkp_poc.experiment.config import RunConfig, full_sweep
from root_dkp_poc.experiment.stats import (
    format_latex_table,
    format_markdown_table,
    friedman_wilcoxon_holm,
)
from root_dkp_poc.experiment.runner import PairedCellResult
from root_dkp_poc.search.riga import RunResult
from root_dkp_poc.viz.boxes import plot_fa_boxplots
from root_dkp_poc.viz.performance import plot_performance_curves

PREDICTORS = ("oracle", "myopic", "sma", "seasonal", "holt")
LABEL_RE = re.compile(
    r"n(?P<n>\d+)_H(?P<H>\d+)_tau(?P<tau>\d+)_(?P<target>C|p|w|comb)_sig(?P<sig>[0-9.]+)_P(?P<P>[0-9.]+)"
)


def parse_label(label: str) -> dict:
    m = LABEL_RE.fullmatch(label)
    if not m:
        raise ValueError(f"Unrecognized cell label: {label}")
    d = m.groupdict()
    return {
        "n": int(d["n"]),
        "H": int(d["H"]),
        "tau": int(d["tau"]),
        "target": d["target"],
        "sigma_ratio": float(d["sig"]),
        "period": float(d["P"]),
    }


def load_complete_cells(out_dir: Path, n_runs: int = 20) -> list[PairedCellResult]:
    cells: list[PairedCellResult] = []
    need = n_runs * len(PREDICTORS)
    for cell_dir in sorted(out_dir.iterdir()):
        frag_dir = cell_dir / "fragments"
        if not frag_dir.is_dir():
            continue
        frags = list(frag_dir.glob("seed*.json"))
        if len(frags) < need:
            continue
        meta = parse_label(cell_dir.name)
        cfg = RunConfig(
            n=meta["n"],
            n_deploy=50,
            H=meta["H"],
            tau=meta["tau"],
            target=meta["target"],  # type: ignore[arg-type]
            sigma_ratio=meta["sigma_ratio"],
            period=meta["period"],
            n_runs=n_runs,
            predictors=PREDICTORS,
        )
        by_pred: dict[str, dict[int, dict]] = defaultdict(dict)
        for path in frags:
            data = json.loads(path.read_text())
            by_pred[data["predictor"]][int(data["seed"])] = data
        if any(len(by_pred[p]) < n_runs for p in PREDICTORS):
            continue
        cell = PairedCellResult(config=cfg)
        for name in PREDICTORS:
            cell.results_by_predictor[name] = []
            for seed in cfg.seeds():
                out = by_pred[name][seed]
                cell.results_by_predictor[name].append(
                    RunResult(
                        predictor_name=name,
                        seed=seed,
                        mean_fa=float(out["mean_fa"]),
                        feasibility_rate=float(out["feasibility_rate"]),
                        fa_per_deployment=list(out["fa_per_deployment"]),
                        best_true_r_per_gen=list(out.get("best_true_r_per_gen", [])),
                        generations=int(out["generations"]),
                        n_deployments=int(out["n_deployments"]),
                    )
                )
        cells.append(cell)
    return cells


def factor_means(cells: list[PairedCellResult], factor: str) -> dict[str, dict[str, float]]:
    """Mean Fa by factor level and predictor across completed cells."""
    bucket: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for cell in cells:
        cfg = cell.config
        key = str(getattr(cfg, factor))
        for name in PREDICTORS:
            vals = [r.mean_fa for r in cell.results_by_predictor[name]]
            bucket[key][name].append(float(np.mean(vals)))
    out: dict[str, dict[str, float]] = {}
    for key, preds in bucket.items():
        out[key] = {p: float(np.mean(vs)) for p, vs in preds.items()}
    return out


def paper_snippet(cells: list[PairedCellResult]) -> str:
    lines = [
        "% Auto-generated from completed full20 cells. Do not edit by hand.",
        f"% Completed cells: {len(cells)} / {len(full_sweep(n_runs=20))}",
        "",
    ]
    if not cells:
        lines.append("% (no complete cells yet)")
        return "\n".join(lines)

    # Representative table: first completed cell
    cell0 = cells[0]
    names, mat = cell0.mean_fa_matrix()
    report = friedman_wilcoxon_holm(mat, names)
    lines.append(format_latex_table(report, caption=cell0.config.label()))
    lines.append("")

    # Compact overview across completed cells
    lines.append("% Factor means over completed cells (cell-level averages):")
    for factor in ("target", "H", "tau", "sigma_ratio"):
        means = factor_means(cells, factor)
        lines.append(f"% --- by {factor} ---")
        for level in sorted(means.keys(), key=lambda x: (float(x) if x.replace(".", "", 1).isdigit() else x)):
            row = means[level]
            ord_ = sorted(row.items(), key=lambda kv: -kv[1])
            summary = ", ".join(f"{n}={v:.1f}" for n, v in ord_)
            lines.append(f"% {factor}={level}: {summary}")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "full20_H2610_D50",
    )
    p.add_argument("--n-runs", type=int, default=20)
    p.add_argument("--paper-snippet", type=Path, default=None)
    args = p.parse_args()

    cells = load_complete_cells(args.out_dir, n_runs=args.n_runs)
    print(f"Complete cells: {len(cells)}", flush=True)

    md_chunks = []
    for cell in cells:
        names, mat = cell.mean_fa_matrix()
        report = friedman_wilcoxon_holm(mat, names)
        md = format_markdown_table(report)
        tex = format_latex_table(report, caption=cell.config.label())
        cell_dir = args.out_dir / cell.config.label()
        cell_dir.mkdir(parents=True, exist_ok=True)
        (cell_dir / "stats.md").write_text(md + "\n")
        (cell_dir / "stats.tex").write_text(tex + "\n")
        try:
            plot_performance_curves(cell, cell_dir / "performance")
            plot_fa_boxplots(cell, cell_dir / "boxplot")
        except Exception as exc:  # pragma: no cover
            print(f"  plot warning {cell.config.label()}: {exc}", flush=True)
        md_chunks.append(f"## {cell.config.label()}\n\n{md}\n")
        print(f"  {cell.config.label()}: best={report.names[int(np.argmax(report.means))]} "
              f"Fa={report.means.max():.2f} Friedman p={report.friedman_p:.3g}", flush=True)

    summary = "\n".join(md_chunks)
    (args.out_dir / "summary_partial.md").write_text(summary + "\n")
    snippet_path = args.paper_snippet or (args.out_dir / "paper_snippet.tex")
    snippet_path.write_text(paper_snippet(cells))
    print(f"Wrote {args.out_dir / 'summary_partial.md'} and {snippet_path}", flush=True)


if __name__ == "__main__":
    main()
