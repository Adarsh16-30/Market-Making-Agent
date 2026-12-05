import math

import pytest

from mm.agents import Baseline, MarketMaker
from mm.types import State


@pytest.mark.parametrize("mid,flow", [(math.nan, 0), (math.inf, 0), (0, 0), (-5, 0), (10_000, math.nan)])
@pytest.mark.parametrize("make", [MarketMaker, Baseline])
def test_bad_input_pulls_quotes_and_recovers(make, mid, flow):
    agent = make()
    for t in range(50):
        agent.quote(State(t, 10_000 + t % 2, 0, 0, 0))
    q = agent.quote(State(50, mid, 0, 0, flow))
    assert q.bid_size == q.ask_size == 0
    assert agent.quote(State(51, 10_000, 0, 0, 0)).bid_size > 0
    if isinstance(agent, MarketMaker):
        assert math.isfinite(agent.vol.var) and math.isfinite(agent.flow.flow)
