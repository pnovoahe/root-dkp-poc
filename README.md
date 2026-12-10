# ROOT-DKP: code companion

Code, scripts, and per-seed result summaries for the manuscript

**Robust Optimization over Time in Discrete Search Spaces: Formulation, Feasibility Dynamics, and Empirical Analysis,**

submitted to *Applied Soft Computing*.

Authors: Pavel Novoa-Hernández, Belén Melián-Batista, J. Marcos Moreno-Vega, and David A. Pelta.

This repository contains only the code used to run the experiments in that manuscript and to build its figures and appendix tables. Exploratory studies that do not appear in the manuscript are not included.

## What is in this repository

- `src/root_dkp_poc/`: environments, forecasters, repair, RIGA, and the paired experiment runner.
- `scripts/`: the campaigns that produce the results, and the scripts that draw the manuscript figures and appendix tables.
- `supplementary/`: per-seed strict-robustness summaries (`rstrict_per_seed.csv`, `rstrict_cell_summary.csv`). Aggregated tables are also reported in Appendix A of the manuscript.

Campaign dumps and generated figures stay on disk under `results/` and `figures/`. Those directories are not part of this repository.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src:scripts
```

## Package layout (`src/root_dkp_poc/`)

| Layer | Role |
|---|---|
| `problem/` | Dynamic knapsack environments |
| `forecasting/` | Oracle, Myopic, SMA, Seasonal, Holt–Winters, margins |
| `search/` | Repair, RIGA, exact solver, fitness modes (SP / MO / ESC) |
| `experiment/` | Configs, paired runner, statistics, IO |
| `viz/` | Styles and diagnostic plots written by the runner |

## Reproducing the manuscript

Results for the changing-component, dynamics, and safety-margin sections:

```bash
bash scripts/run_overnight_n100.sh
bash scripts/run_n100_ext.sh
```

Held-out runs and the comparison with the literature mechanisms:

```bash
bash scripts/run_heldout_n100.sh
bash scripts/run_heldout_extra.sh
bash scripts/run_rq4_cal_n100.sh
bash scripts/run_rq4_test_n100.sh
```

`scripts/run_parallel.py` is the runner those scripts call. After the results exist, the manuscript figures and tables are built with:

| Artifact | Script |
|---|---|
| Feasibility-cliff schematic | `scripts/plot_cliff_schematic.py` |
| Change-dynamics example | `scripts/plot_change_dynamics_example.py` |
| Component-loss bars and relative gaps | `scripts/plot_component_loss_bars.py` |
| Operator difficulty ranks | `scripts/plot_factor_difficulty_stats.py` |
| Dynamics facets | `scripts/plot_dynamics_rank_facets.py` |
| Noise–horizon heatmaps | `scripts/plot_dynamics_wr_heatmaps.py` |
| Forecast cliff versus horizon | `scripts/plot_cliff_vs_W.py` |
| Safety-margin heatmaps | `scripts/plot_margin_wr_heatmaps.py` |
| Literature comparison bars and ranks | `scripts/plot_literature_wr_bars.py` |
| Appendix tables | `scripts/make_appendix_tables.py` |
| Calibration tables | `scripts/calibrate_rq4.py` |
| Per-seed summaries | `scripts/export_supplementary.py` |

`scripts/plot_factor_response.py` is not a figure in the manuscript. The dynamics-facet script imports its data loaders. Column definitions for the released summaries are in `supplementary/README.md`.

## License

MIT. See `LICENSE`.
