# ROOT-DKP: code companion

Python package and scripts for **Robust Optimization Over Time** on the
Dynamic Binary Knapsack Problem (ROOT-DKP): Fu-style seasonal environments,
white-box parameter predictors, RIGA with multi-horizon greedy repair, safety
margins, and literature-inspired uncertainty-handling mechanisms.

This repository contains **source code only** (no raw experiment dumps).
Per-seed result summaries used in the paper are provided as journal
supplementary material (`rstrict_per_seed.csv`, `rstrict_cell_summary.csv`).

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

## Reproducing paper analyses

Large factorial campaigns write JSON/CSV under a local `results/` directory
(ignored by git). After runs, appendix and supplementary tables can be built
with scripts such as `make_appendix_tables.py` and `export_supplementary.py`.

## License

MIT — see `LICENSE`.
