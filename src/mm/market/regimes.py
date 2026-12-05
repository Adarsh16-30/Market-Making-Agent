from typing import Any

import numpy as np

from mm.config import MarketConfig

REGIMES: dict[str, dict[str, Any]] = {
    "calm": {},
    "trending": {"drift": 0.1, "informed": 0.2},
    "toxic": {"sigma": 0.8, "noise": 0.8, "informed": 1.5, "horizon": 30},
    "jumpy": {"jump_rate": 0.005, "jump_size": 20.0},
}


def regime(name: str, **overrides: Any) -> MarketConfig:
    return MarketConfig(**{**REGIMES[name], **overrides})


def switching(block: int = 1000) -> dict[str, np.ndarray]:
    """Market conditions change every `block` ticks, cycling calm -> toxic -> jumpy -> trending.

    The informed look-ahead can't change mid-run, so the toxic phase keeps the base 10 ticks
    and is milder than the standalone toxic regime (30 ticks).
    """
    order = [regime(n) for n in ("calm", "toxic", "jumpy", "trending")]
    keys = ("sigma", "drift", "jump_rate", "jump_size", "noise", "informed")
    return {k: np.repeat([getattr(r, k) for r in order], block) for k in keys}


REGIMES["switching"] = switching()
REGIME_NAMES = tuple(REGIMES)
