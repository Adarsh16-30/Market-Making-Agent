import logging

import pytest

from mm.agents import Agent, Baseline, MarketMaker
from mm.config import AgentConfig
from mm.errors import ConfigError
from mm.types import State


def warm(agent, mids):
    for t, mid in enumerate(mids):
        agent.quote(State(t, mid, 0, 0, 0))
    return agent


def test_agents_satisfy_protocol():
    assert isinstance(MarketMaker(), Agent)
    assert isinstance(Baseline(), Agent)


def test_overrides_are_validated():
    assert MarketMaker(gamma=0.02).config == AgentConfig(gamma=0.02)
    with pytest.raises(ConfigError):
        MarketMaker(size=0)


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


def test_kill_switch_trips_flattens_and_logs(caplog):
    agent = MarketMaker(max_drawdown=50)
    agent.quote(State(0, 10_000, 0, 0, 0))
    with caplog.at_level(logging.WARNING, logger="mm.agents.market_maker"):
        q = agent.quote(State(1, 10_000, 10, -100_100, 0))
    assert agent.killed_at == 1
    assert (q.bid_size, q.ask_size) == (0, 10)
    assert "drawdown limit hit" in caplog.text
