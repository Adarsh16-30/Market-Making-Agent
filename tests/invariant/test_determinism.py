import pytest
from support import MARKETS

from mm.agents import Baseline, MarketMaker
from mm.exchange import simulate


@pytest.mark.parametrize("name", ["toxic", "switching", "random_3"])
def test_same_seed_same_result(name):
    a = simulate(MarketMaker(), MARKETS[name], 2000, 5, rival=Baseline())
    b = simulate(MarketMaker(), MARKETS[name], 2000, 5, rival=Baseline())
    assert a.fills == b.fills and a.cash == b.cash and a.equity == b.equity
    assert a.rival is not None and b.rival is not None
    assert a.rival.fills == b.rival.fills


def test_different_seeds_differ():
    a = simulate(MarketMaker(), MARKETS["calm"], 2000, 5)
    b = simulate(MarketMaker(), MARKETS["calm"], 2000, 6)
    assert a.fills != b.fills
