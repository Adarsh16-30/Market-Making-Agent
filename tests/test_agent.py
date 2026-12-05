import math

import numpy as np
import pytest

from src.agent import Baseline, MarketMaker
from src.sim import REGIMES, State, regime, simulate


def warm(agent, mids):
    for t, mid in enumerate(mids):
        agent.quote(State(t, mid, 0, 0, 0))
    return agent


def test_long_inventory_skews_quotes_down():
    flat = MarketMaker().quote(State(0, 10_000, 0, 0, 0))
    long = MarketMaker().quote(State(0, 10_000, 30, 0, 0))
    assert long.bid < flat.bid and long.ask < flat.ask


def test_buy_pressure_lifts_quotes():
    calm, pushed = MarketMaker(), MarketMaker()
    for t in range(200):
        mid = 10_000 + t % 2  # skew is in units of vol, so the market has to move a bit
        calm.quote(State(t, mid, 0, 0, 0))
        pushed.quote(State(t, mid, 0, 0, 20))
    a, b = calm.quote(State(200, 10_000, 0, 0, 0)), pushed.quote(State(200, 10_000, 0, 0, 20))
    assert b.ask > a.ask


def test_jump_pulls_quotes_then_resumes():
    agent = warm(MarketMaker(cooldown=3), [10_000.0] * 100)
    pulled = [agent.quote(State(100 + i, 10_040, 0, 0, 0)) for i in range(3)]
    assert all(q.bid_size == q.ask_size == 0 for q in pulled)
    assert agent.quote(State(103, 10_040, 0, 0, 0)).bid_size > 0


@pytest.mark.parametrize("mid,flow", [(math.nan, 0), (math.inf, 0), (0, 0), (-5, 0), (10_000, math.nan)])
@pytest.mark.parametrize("make", [MarketMaker, Baseline])
def test_bad_input_pulls_quotes_and_recovers(make, mid, flow):
    agent = make()
    for t in range(50):
        agent.quote(State(t, 10_000 + t % 2, 0, 0, 0))
    q = agent.quote(State(50, mid, 0, 0, flow))
    assert q.bid_size == q.ask_size == 0
    assert agent.quote(State(51, 10_000, 0, 0, 0)).bid_size > 0
    if make is MarketMaker:
        assert math.isfinite(agent.var) and math.isfinite(agent.flow)


def test_beats_baseline_where_flow_is_toxic():
    for name in ("toxic", "trending"):
        agent = [simulate(MarketMaker(), regime(name), 5000, s).equity[-1] for s in range(5)]
        base = [simulate(Baseline(), regime(name), 5000, s).equity[-1] for s in range(5)]
        assert np.mean(agent) > np.mean(base)
        assert min(agent) > 0


def test_beats_baseline_head_to_head():
    for name in ("toxic", "switching"):
        runs = [simulate(MarketMaker(), regime(name), 5000, s, rival=Baseline()) for s in range(5)]
        assert np.mean([r.equity[-1] - r.rival.equity[-1] for r in runs]) > 0


def test_lower_drawdown_than_baseline_everywhere():
    def worst_drawdown(eq):
        eq = np.array(eq)
        return np.max(np.maximum.accumulate(eq) - eq)

    for name in REGIMES:
        a = simulate(MarketMaker(), regime(name), 5000, 3).equity
        b = simulate(Baseline(), regime(name), 5000, 3).equity
        assert worst_drawdown(a) < worst_drawdown(b)
