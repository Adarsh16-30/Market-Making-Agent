from typing import Protocol, runtime_checkable

from mm.types import Quote, State


@runtime_checkable
class Agent(Protocol):
    """What the exchange needs from a maker. Any tournament adapter only has to wrap these two calls."""

    def quote(self, state: State) -> Quote: ...

    def on_fill(self, t: int, side: int, price: int, qty: int) -> None: ...
