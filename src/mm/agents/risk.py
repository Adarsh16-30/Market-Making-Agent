import math

from mm.types import Quote, State

PULLED = Quote(1, 2, 0, 0)


def sane(s: State) -> bool:
    """A bad tick from the feed must not crash the agent or poison its estimators."""
    return math.isfinite(s.mid) and s.mid > 0 and math.isfinite(s.flow)


def limit(q: Quote, inventory: int, max_inv: int) -> Quote:
    """Last line of defence: no fill can push |inventory| past max_inv, quotes never cross."""
    bid = max(1, q.bid)
    return Quote(
        bid,
        max(bid + 1, q.ask),
        max(0, min(q.bid_size, max_inv - inventory)),
        max(0, min(q.ask_size, max_inv + inventory)),
    )


class KillSwitch:
    """Latches once drawdown from peak equity exceeds the limit."""

    def __init__(self, max_drawdown: float) -> None:
        self.max_drawdown = max_drawdown
        self.peak = 0.0
        self.tripped_at: int | None = None

    def update(self, t: int, equity: float) -> bool:
        self.peak = max(self.peak, equity)
        if self.tripped_at is None and self.peak - equity > self.max_drawdown:
            self.tripped_at = t
        return self.tripped_at is not None


def flatten(s: State) -> Quote:
    """After the kill switch: only ever trade towards zero inventory."""
    bid, ask = math.ceil(s.mid), math.floor(s.mid)
    if s.inventory > 0:
        return Quote(ask - 1, ask, 0, s.inventory)
    if s.inventory < 0:
        return Quote(bid, bid + 1, -s.inventory, 0)
    return Quote(bid - 1, bid + 1, 0, 0)
