"""Scalar time-series validation of ROOT-DKP predictors (no EA)."""

from .evaluate import evaluate_all, rolling_errors
from .series import SIGMA_RATIOS, generate_scalar_series

__all__ = [
    "SIGMA_RATIOS",
    "generate_scalar_series",
    "rolling_errors",
    "evaluate_all",
]
