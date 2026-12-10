# ROOT-DKP: code companion

Code, scripts, and per-seed result summaries for the manuscript

**Robust Optimization over Time in Discrete Search Spaces: Formulation, Feasibility Dynamics, and Empirical Analysis,**

submitted to *Applied Soft Computing*.

Authors: Pavel Novoa-Hernández, Belén Melián-Batista, J. Marcos Moreno-Vega, and David A. Pelta.

The manuscript studies robust optimization over time for the dynamic binary knapsack problem: seasonal environments with noise, white-box predictors, a random-immigrants genetic algorithm with multi-horizon greedy repair, safety margins on constraint forecasts, and uncertainty-handling mechanisms adapted from the literature.

## What is in this repository

- `src/root_dkp_poc/`: the Python package.
- `scripts/`: experiment runners, calibration, and the scripts that build the figures and appendix tables.
- `supplementary/`: per-seed strict-robustness summaries (`rstrict_per_seed.csv`, `rstrict_cell_summary.csv`) and a description of the columns and seed blocks. Aggregated tables are also reported in Appendix A of the manuscript.

Campaign dumps and generated figures stay on disk under `results/` and `figures/`. Those directories are not part of this repository.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src:scripts
```

## Quick checks

```bash
# Pipeline smoke test
python scripts/main.py --smoke

# Landscape PoC figures (writes under figures/ locally)
python scripts/run_poc.py
```

## Package layout (`src/root_dkp_poc/`)

| Layer | Role |
|---|---|
| `problem/` | Dynamic knapsack environments and white-box masks |
| `forecasting/` | Oracle, Myopic, SMA, Seasonal, Holt–Winters, margins |
| `search/` | Repair, RIGA, fitness modes (SP / MO / ESC) |
| `experiment/` | Configs, paired runner, statistics, IO |
| `viz/` | Plotting helpers |

Experiment orchestration and plotting live under `scripts/`.

## Reproducing the manuscript analyses

Large factorial campaigns write JSON and CSV under a local `results/` directory. After those runs, the appendix tables and the files in `supplementary/` can be rebuilt with `scripts/make_appendix_tables.py` and `scripts/export_supplementary.py`. The released summaries and their seed blocks are described in `supplementary/README.md`.

## License

MIT. See `LICENSE`.
