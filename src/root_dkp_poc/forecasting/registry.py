"""Predictor / method registry."""

from __future__ import annotations

from typing import Callable

from .base import BasePredictor
from .holt_winters import HoltWintersPredictor
from .myopic import MyopicPredictor
from .oracle import OraclePredictor
from .seasonal import SeasonalNaivePredictor
from .sma import SMAPredictor

# ``exact`` is a non-EA baseline handled in the runner, not a BasePredictor.
METHOD_NAMES: tuple[str, ...] = (
    "exact",
    "oracle",
    "myopic",
    "sma",
    "seasonal",
    "holt",
)
PREDICTOR_NAMES: tuple[str, ...] = METHOD_NAMES

_FACTORIES: dict[str, Callable[[float], BasePredictor]] = {
    "oracle": lambda period: OraclePredictor(period=period),
    "myopic": lambda period: MyopicPredictor(period=period),
    "sma": lambda period: SMAPredictor(period=period),
    "seasonal": lambda period: SeasonalNaivePredictor(period=period),
    "holt": lambda period: HoltWintersPredictor(period=period),
}


def create_predictor(
    name: str, period: float = 4.0, margin: float = 0.0
) -> BasePredictor:
    """
    Build a predictor by name.

    ``margin > 0`` wraps the point forecast in a safety margin on the
    constraint parameters (see :mod:`root_dkp_poc.forecasting.margin`).
    The oracle observes true futures and is never wrapped.
    """
    key = name.lower().strip()
    if key == "exact":
        raise KeyError(
            "Method 'exact' is not a predictor; it is handled as a non-EA baseline."
        )
    if key not in _FACTORIES:
        raise KeyError(f"Unknown predictor '{name}'. Choose from {METHOD_NAMES}.")
    base = _FACTORIES[key](period)
    if margin > 0.0 and key != "oracle":
        from .margin import MarginPredictor

        return MarginPredictor(base, margin)
    return base


def list_predictors() -> tuple[str, ...]:
    return METHOD_NAMES
