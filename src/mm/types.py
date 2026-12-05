from dataclasses import dataclass
from typing import NamedTuple


@dataclass(frozen=True)
class Quote:
    bid: int
    ask: int
    bid_size: int
    ask_size: int


@dataclass(frozen=True)
class State:
    t: int
    mid: float
    inventory: int
    cash: int
    flow: int  # signed aggressor volume across the whole market last tick


class Fill(NamedTuple):
    t: int
    side: int  # +1 when the maker bought
    price: int
    qty: int
