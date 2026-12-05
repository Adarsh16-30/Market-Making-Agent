from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mm.types import Fill, Quote


@dataclass
class Book:
    """One maker's ledger for a run. Cash and inventory are integers, so accounting is exact."""

    value: np.ndarray                                              # fair value path the run used
    quotes: list[Quote] = field(default_factory=list)              # what the maker sent, per tick
    fills: list[Fill] = field(default_factory=list)
    inventory: list[int] = field(default_factory=list)             # after each tick
    equity: list[float] = field(default_factory=list)              # marked at fair value
    tape: list[tuple[int, int]] = field(default_factory=list)      # (buy, sell) aggressor volume, whole market
    cash: int = 0
    inv: int = 0
    rival: Book | None = None

    def apply_fill(self, t: int, side: int, price: int, qty: int) -> Fill:
        self.inv += side * qty
        self.cash -= side * price * qty
        fill = Fill(t, side, price, qty)
        self.fills.append(fill)
        return fill

    def close_tick(self, quote: Quote, mark: float) -> None:
        self.quotes.append(quote)
        self.inventory.append(self.inv)
        self.equity.append(self.cash + self.inv * mark)
