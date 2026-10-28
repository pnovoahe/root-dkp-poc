"""Experiment configuration, paired runner, and statistics."""

from .config import (
    RunConfig,
    SweepConfig,
    difficulty_pilot_sweep,
    difficulty_sweep,
    frequency_sweep,
    full_sweep,
    horizon_sweep,
    literature_sweep,
    noise_sweep,
    pilot_sweep,
)
from .runner import run_paired, run_sweep, run_sweep_parallel
from .stats import friedman_wilcoxon_holm, format_markdown_table, format_latex_table

__all__ = [
    "RunConfig",
    "SweepConfig",
    "pilot_sweep",
    "full_sweep",
    "noise_sweep",
    "frequency_sweep",
    "horizon_sweep",
    "literature_sweep",
    "difficulty_sweep",
    "difficulty_pilot_sweep",
    "run_paired",
    "run_sweep",
    "run_sweep_parallel",
    "friedman_wilcoxon_holm",
    "format_markdown_table",
    "format_latex_table",
]
