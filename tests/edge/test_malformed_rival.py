import pytest
from support import MARKETS

from mm.agents import MarketMaker
from mm.exchange import simulate
from mm.types import Quote, State


class Broken:
    """An opponent that always sends the same malformed quote."""

    def __init__(self, quote: Quote) -> None:
        self.q = quote

    def quote(self, state: State) -> Quote:
        return self.q

    def on_fill(self, *fill: int) -> None:
        raise AssertionError("a malformed quote must never trade")


@pytest.mark.parametrize(
    "bad",
    [Quote(10_001, 9_999, 5, 5), Quote(9_999, 10_001, -3, -3), Quote(0, 10_001, 5, 5), Quote(9_999.5, 10_001, 5, 5)],  # type: ignore[arg-type]
)
def test_malformed_rival_quote_never_trades(bad):
    agent = MarketMaker()
    res = simulate(agent, MARKETS["toxic"], 2000, 3, rival=Broken(bad))
    assert res.rival is not None
    assert res.rival.fills == [] and res.rival.inv == 0 and res.rival.cash == 0
    assert max(map(abs, res.inventory)) <= agent.max_inv
    assert res.cash == -sum(side * price * n for _, side, price, n in res.fills)
