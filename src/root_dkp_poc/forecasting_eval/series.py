"""Generate Fu-style recurrent + noise scalar series."""

from __future__ import annotations

import numpy as np

from ..dynamics import recurrent_noise_scalar

# Noise ladder used across the project (relative to amplitude A).
SIGMA_RATIOS: tuple[float, ...] = (0.0, 0.5, 2.0)


def generate_scalar_series(
    T: int = 100,
    *,
    base: float = 500.0,
    amplitude: float = 100.0,
    period: float = 4.0,
    phase: float = 0.0,
    sigma_ratio: float = 0.0,
    seed: int = 0,
    margin: float = 1.25,
) -> np.ndarray:
    """
    φ(t) = clamp(b + A sin(2π t / P + φ) + σ η_t, [lo, hi]).

    Soft clamp band: [b - margin·A, b + margin·A].
    """
    rng = np.random.default_rng(seed)
    sigma = float(sigma_ratio) * float(amplitude)
    lo = base - margin * amplitude
    hi = base + margin * amplitude
    out = np.empty(T, dtype=float)
    for t in range(T):
        eta = 0.0 if sigma == 0.0 else float(rng.normal())
        out[t] = recurrent_noise_scalar(
            t=t,
            base=base,
            amplitude=amplitude,
            period=period,
            phase=phase,
            sigma=sigma,
            noise=eta,
            lo=lo,
            hi=hi,
        )
    return out
