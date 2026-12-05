from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from mm.config import MarketConfig


def series(x: float | np.ndarray, n: int) -> np.ndarray:
    """A per-tick parameter: a constant, or an array that repeats if shorter than the run."""
    arr = np.asarray(x, dtype=float)
    return np.full(n, arr) if arr.ndim == 0 else np.resize(arr, n)


def fair_value_path(market: MarketConfig, n: int, rng: np.random.Generator) -> np.ndarray:
    sigma, drift, jump_rate, jump_size = (
        series(getattr(market, k), n) for k in ("sigma", "drift", "jump_rate", "jump_size")
    )
    steps = rng.normal(0.0, sigma, n)
    flips = np.cumsum(rng.random(n) < 1 / 1000)
    trend = drift * rng.choice([-1, 1]) * np.where(flips % 2, -1.0, 1.0)
    jumps = (rng.random(n) < jump_rate) * rng.normal(0.0, jump_size, n)
    path: np.ndarray = market.start + np.cumsum(steps + trend + jumps)
    return path
