"""Recurrent + noise dynamics (Fu-style) on knapsack parameters."""

from __future__ import annotations

from typing import Literal

import numpy as np

from .instance import (
    WEIGHT_MAX,
    WEIGHT_MIN,
    BaseInstance,
    profit_bounds,
)
from .knapsack import KnapsackEnvironment

ChangeTarget = Literal["C", "p", "w", "comb"]

# Soft capacity band: avoid empty / full knapsack plateaus under large A
CAPACITY_SOFT_ALPHA = 0.20

# Change intensity: the nominal amplitude of a parameter is this fraction of its
# base value, so that a given sigma / A ratio means the same relative amount of
# unpredictable change for the capacity and for every item.
CHANGE_INTENSITY = 0.25

# The recurrent signal may consume at most this share of the distance from the
# base value to the admissible bounds; the rest is headroom for the noise, which
# would otherwise be truncated away near the bounds.
AMPLITUDE_ROOM_SHARE = 0.5

# Components that evolve under each scenario (white-box mask).
CHANGING_COMPONENTS: dict[ChangeTarget, frozenset[str]] = {
    "C": frozenset({"C"}),
    "p": frozenset({"p"}),
    "w": frozenset({"w"}),
    "comb": frozenset({"C", "p", "w"}),
}


def clamp(value: np.ndarray | float, lo: float, hi: float) -> np.ndarray | float:
    return np.clip(value, lo, hi)


def soft_capacity_bounds(total_w: float, alpha: float = CAPACITY_SOFT_ALPHA) -> tuple[float, float]:
    """Keep C in [alpha * sum w, (1-alpha) * sum w]."""
    lo = alpha * total_w
    hi = (1.0 - alpha) * total_w
    if hi < lo:
        lo, hi = 0.0, total_w
    return float(lo), float(hi)


def soft_component_bounds(
    base: np.ndarray,
    amplitude: float,
    global_lo: float,
    global_hi: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-component soft band around the base value.

    Limits wall-hitting at global [1,1000] under large A, while still
    allowing the full sinusoidal swing base +/- A (and modest noise).
    """
    margin = 1.25 * amplitude
    lo = np.maximum(global_lo, base - margin)
    hi = np.minimum(global_hi, base + margin)
    # Guarantee a non-empty interval
    hi = np.maximum(hi, lo + 1.0)
    return lo.astype(float), hi.astype(float)


def recurrent_noise_scalar(
    t: int,
    base: float,
    amplitude: float,
    period: float,
    phase: float,
    sigma: float,
    noise: float,
    lo: float,
    hi: float,
) -> float:
    """phi(t) = clamp(base + A sin(2 pi t / P + phi) + sigma * eta, [lo, hi])."""
    signal = amplitude * np.sin(2.0 * np.pi * t / period + phase)
    raw = base + signal + sigma * noise
    return float(clamp(raw, lo, hi))


def recurrent_noise_vector(
    t: int,
    base: np.ndarray,
    amplitude: float,
    period: float,
    phases: np.ndarray,
    sigma: float,
    noise: np.ndarray,
    lo: np.ndarray | float,
    hi: np.ndarray | float,
) -> np.ndarray:
    signal = amplitude * np.sin(2.0 * np.pi * t / period + phases)
    raw = base + signal + sigma * noise
    return clamp(raw, lo, hi).astype(float)


def default_amplitude(target: ChangeTarget, base: BaseInstance) -> float:
    """
    Scalar reference amplitude of a scenario, independent of sigma.

    Used where a single number is needed (legacy absolute-sigma callers and the
    landscape plots). For ``comb`` it is the capacity amplitude.
    """
    if target in ("C", "comb"):
        return max(1.0, CHANGE_INTENSITY * float(base.capacity))
    if target == "p":
        return max(1.0, CHANGE_INTENSITY * float(np.mean(base.profits)))
    return max(1.0, CHANGE_INTENSITY * float(np.mean(base.weights)))


def component_amplitudes(
    target: ChangeTarget, base: BaseInstance
) -> dict[str, np.ndarray | float]:
    """
    Nominal amplitude of each evolving component: ``CHANGE_INTENSITY`` times its
    base value, element-wise for the item vectors and scalar for the capacity.
    """
    a_c = max(1.0, CHANGE_INTENSITY * float(base.capacity))
    a_p = CHANGE_INTENSITY * base.profits.astype(float)
    a_w = CHANGE_INTENSITY * base.weights.astype(float)
    if target == "C":
        return {"C": a_c}
    if target == "p":
        return {"p": a_p}
    if target == "w":
        return {"w": a_w}
    if target == "comb":
        return {"C": a_c, "p": a_p, "w": a_w}
    raise ValueError(f"Unknown target: {target}")


def realized_amplitudes(
    target: ChangeTarget, base: BaseInstance
) -> dict[str, np.ndarray | float]:
    """
    Amplitudes actually used by :func:`generate_environment_sequence`.

    The nominal intensities of :func:`component_amplitudes` are capped
    component-wise by the room left inside the soft bands, so the realized
    amplitude of the vector components is generally smaller than the nominal
    one. Reporting errors relative to these values keeps the noise ratio
    $\\sigma/A$ interpretable across operators.
    """
    amps = component_amplitudes(target, base)
    n = base.profits.shape[0]
    out: dict[str, np.ndarray | float] = {}
    if "p" in amps:
        p_lo_g, p_hi_g = profit_bounds(base.instance_class)
        out["p"] = _fit_amplitude_vector(
            base.profits, amps["p"], np.full(n, p_lo_g), np.full(n, p_hi_g)
        )
    if "w" in amps:
        out["w"] = _fit_amplitude_vector(
            base.weights,
            amps["w"],
            np.full(n, float(WEIGHT_MIN)),
            np.full(n, float(WEIGHT_MAX)),
        )
    if "C" in amps:
        c_lo, c_hi = soft_capacity_bounds(float(np.sum(base.weights)))
        out["C"] = _fit_amplitude_scalar(
            float(base.capacity), amps["C"], c_lo, c_hi
        )
    return out


def sigma_levels(amplitude: float) -> list[tuple[str, float]]:
    """Predictability ladder: none / medium / high noise relative to A."""
    return [
        (r"$\sigma=0$ (predictable)", 0.0),
        (r"$\sigma=0.5A$", 0.5 * amplitude),
        (r"$\sigma=2A$ (noisy)", 2.0 * amplitude),
    ]


def sigma_ratios() -> list[tuple[str, float]]:
    """Named sigma / A ratios for sweeps (scale applied per component)."""
    return [
        (r"$\sigma=0$ (predictable)", 0.0),
        (r"$\sigma=0.5A$", 0.5),
        (r"$\sigma=2A$ (noisy)", 2.0),
    ]


def _fit_amplitude_scalar(base: float, amplitude: float, lo: float, hi: float) -> float:
    """Shrink A so base ± A stays strictly inside [lo, hi] (no clamp on the signal)."""
    room = min(base - lo, hi - base)
    if room <= 0:
        return 0.0
    return float(max(0.0, min(amplitude, AMPLITUDE_ROOM_SHARE * room)))


def _fit_amplitude_vector(
    base: np.ndarray, amplitude: np.ndarray | float, lo: np.ndarray, hi: np.ndarray
) -> np.ndarray:
    """
    Per-item amplitude: the nominal ``A`` capped by the item's own room.

    A single scalar amplitude would have to respect the tightest item, and with
    weights drawn from $U\\{1,\\dots,1000\\}$ one item near a bound would collapse
    the recurrent signal of the whole vector to a couple of units. Fitting the
    amplitude item-wise keeps the intended change intensity for every item whose
    base value is not itself close to a bound, and never clamps the sinusoid.
    """
    room = np.minimum(base - lo, hi - base)
    cap = AMPLITUDE_ROOM_SHARE * np.maximum(room, 0.0)
    return np.minimum(np.asarray(amplitude, dtype=float) * np.ones_like(base), cap)


def _project_scalar(value: float, lo: float, hi: float) -> float:
    return float(clamp(value, lo, hi))


def _project_vector(
    value: np.ndarray,
    lo: np.ndarray | float,
    hi: np.ndarray | float,
    *,
    integer: bool,
) -> np.ndarray:
    out = clamp(value, lo, hi).astype(float)
    if integer:
        out = np.rint(out).astype(float)
        out = clamp(out, lo, hi).astype(float)
    return out


def _resample_or_project_scalar(
    center: float,
    sigma: float,
    eta: float,
    lo: float,
    hi: float,
    rng: np.random.Generator,
    *,
    max_tries: int = 16,
) -> float:
    """Additive noise; resample if outside bounds, clamp only as last resort."""
    if sigma <= 0:
        return float(center)
    cand = center + sigma * eta
    if lo <= cand <= hi:
        return float(cand)
    for _ in range(max_tries - 1):
        cand = center + sigma * float(rng.normal())
        if lo <= cand <= hi:
            return float(cand)
    return _project_scalar(cand, lo, hi)


def _resample_or_project_vector(
    center: np.ndarray,
    sigma: np.ndarray | float,
    eta: np.ndarray,
    lo: np.ndarray | float,
    hi: np.ndarray | float,
    rng: np.random.Generator,
    *,
    integer: bool,
    max_tries: int = 16,
) -> np.ndarray:
    if np.all(np.asarray(sigma) <= 0):
        return _project_vector(center, lo, hi, integer=integer)
    lo_a = np.broadcast_to(np.asarray(lo, dtype=float), center.shape)
    hi_a = np.broadcast_to(np.asarray(hi, dtype=float), center.shape)
    cand = center + sigma * eta
    # Resample entry-wise: a single out-of-band component must not force the
    # whole vector to be redrawn (or clamped) with it.
    for _ in range(max_tries - 1):
        bad = (cand < lo_a) | (cand > hi_a)
        if not np.any(bad):
            break
        redraw = center + sigma * rng.normal(size=center.shape)
        cand = np.where(bad, redraw, cand)
    return _project_vector(cand, lo, hi, integer=integer)


def generate_environment_sequence(
    base: BaseInstance,
    target: ChangeTarget,
    n_envs: int,
    sigma: float,
    amplitude: float,
    period: float,
    rng: np.random.Generator,
    phases: np.ndarray | None = None,
    capacity_phase: float = 0.0,
    sigma_ratio: float | None = None,
) -> list[KnapsackEnvironment]:
    """
    Build n_envs environments with an exactly period-``k`` Fu signal.

    Pipeline
    --------
    1. Build one noise-free period of length ``k = round(period)`` from
       ``base + A sin(...)``, shrinking ``A`` if needed so the sinusoid never
       hits soft bounds, then quantize once (integer profits/weights).
    2. Tile that period for all ``t``.
    3. If ``sigma > 0``, add i.i.d. Gaussian noise on evolving components and
       resample/project gently into soft bands (hard clamp only as fallback).

    This isolates predictor cold-start / noise effects from clamp–rounding
    artifacts that would otherwise break exact seasonality at ``σ = 0``.
    """
    n = base.profits.shape[0]
    k = max(1, int(round(period)))
    if phases is None:
        phases = rng.uniform(0.0, 2.0 * np.pi, size=n)

    amps = component_amplitudes(target, base)
    if sigma_ratio is None:
        if target == "comb":
            ratio = (sigma / amplitude) if amplitude > 0 else 0.0
        else:
            ratio = None
    else:
        ratio = float(sigma_ratio)

    p_lo_g, p_hi_g = profit_bounds(base.instance_class)
    p_phases = phases
    w_phases = phases + 0.7

    evolve_c = target in ("C", "comb")
    evolve_p = target in ("p", "comb")
    evolve_w = target in ("w", "comb")
    if not (evolve_c or evolve_p or evolve_w):
        raise ValueError(f"Unknown target: {target}")

    # Admissible bands: the physical parameter ranges for the item vectors, and a
    # soft band for the capacity so that neither an empty nor an all-inclusive
    # knapsack becomes optimal. They are fixed from the static base and do not
    # couple to the instantaneous w(t).
    base_total_w = float(np.sum(base.weights))
    c_lo, c_hi = soft_capacity_bounds(base_total_w)
    p_lo, p_hi = np.full(n, p_lo_g), np.full(n, p_hi_g)
    w_lo, w_hi = np.full(n, float(WEIGHT_MIN)), np.full(n, float(WEIGHT_MAX))

    a_p_nom = amps.get("p", 0.0) if sigma_ratio is not None else (
        amplitude if evolve_p else 0.0
    )
    a_w_nom = amps.get("w", 0.0) if sigma_ratio is not None else (
        amplitude if evolve_w else 0.0
    )
    a_c_nom = amps.get("C", 0.0) if sigma_ratio is not None else (
        amplitude if evolve_c else 0.0
    )

    a_p = _fit_amplitude_vector(base.profits, a_p_nom, p_lo, p_hi) if evolve_p else 0.0
    a_w = _fit_amplitude_vector(base.weights, a_w_nom, w_lo, w_hi) if evolve_w else 0.0
    a_c = _fit_amplitude_scalar(float(base.capacity), a_c_nom, c_lo, c_hi) if evolve_c else 0.0

    def _signal_env(t_mod: int) -> KnapsackEnvironment:
        profits = base.profits.copy()
        weights = base.weights.copy()
        capacity = float(base.capacity)
        if evolve_p:
            signal = a_p * np.sin(2.0 * np.pi * t_mod / period + p_phases)
            profits = _project_vector(profits + signal, p_lo, p_hi, integer=True)
        if evolve_w:
            signal = a_w * np.sin(2.0 * np.pi * t_mod / period + w_phases)
            weights = _project_vector(weights + signal, w_lo, w_hi, integer=True)
        if evolve_c:
            signal = a_c * np.sin(2.0 * np.pi * t_mod / period + capacity_phase)
            capacity = _project_scalar(capacity + signal, c_lo, c_hi)
        # If only weights evolve, keep capacity at the static base (white-box
        # mask does not treat C as changing; do not retarget C to sum w(t)).
        return KnapsackEnvironment(profits=profits, weights=weights, capacity=capacity)

    template = [_signal_env(t_mod) for t_mod in range(k)]

    # Per-component noise scales, referenced to the *realized* amplitude of the
    # recurrent signal so that sigma / A has the same meaning for every operator.
    def _sigma_for(a_comp: np.ndarray | float) -> np.ndarray | float:
        if ratio is not None:
            return ratio * np.asarray(a_comp, dtype=float) if np.ndim(a_comp) else float(
                ratio * float(a_comp)
            )
        return float(sigma)

    s_p = _sigma_for(a_p) if evolve_p else 0.0
    s_w = _sigma_for(a_w) if evolve_w else 0.0
    s_c = _sigma_for(a_c) if evolve_c else 0.0

    envs: list[KnapsackEnvironment] = []
    for t in range(n_envs):
        src = template[t % k]
        profits = src.profits.copy()
        weights = src.weights.copy()
        capacity = float(src.capacity)

        if np.any(np.asarray(s_p) > 0):
            profits = _resample_or_project_vector(
                profits, s_p, rng.normal(size=n), p_lo, p_hi, rng, integer=True
            )
        if np.any(np.asarray(s_w) > 0):
            weights = _resample_or_project_vector(
                weights, s_w, rng.normal(size=n), w_lo, w_hi, rng, integer=True
            )
        if s_c > 0:
            capacity = _resample_or_project_scalar(
                capacity, s_c, float(rng.normal()), c_lo, c_hi, rng
            )

        envs.append(
            KnapsackEnvironment(profits=profits, weights=weights, capacity=capacity)
        )
    return envs
