import dataclasses
import math
from typing import Any

from mm.agents.risk import PULLED, limit, sane
from mm.config import BaselineConfig
from mm.types import Quote, State


class Baseline:
    """Fixed symmetric spread around mid. The naive maker the agent is measured against."""

    def __init__(self, config: BaselineConfig | None = None, **overrides: Any) -> None:
        self.config = dataclasses.replace(config or BaselineConfig(), **overrides).validate()

    @property
    def max_inv(self) -> int:
        return self.config.max_inv

    def quote(self, s: State) -> Quote:
        if not sane(s):
            return PULLED
        c = self.config
        q = Quote(math.floor(s.mid - c.half), math.ceil(s.mid + c.half), c.size, c.size)
        return limit(q, s.inventory, c.max_inv)

    def on_fill(self, t: int, side: int, price: int, qty: int) -> None:
        pass
