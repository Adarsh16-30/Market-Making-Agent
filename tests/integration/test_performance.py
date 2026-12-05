"""The claims the write-up makes, checked on seeds the benchmark never uses."""

import numpy as np

from mm.agents import Baseline, MarketMaker
from mm.exchange import simulate
from mm.market import REGIME_NAMES, regime


def worst_drawdown(equity: list[float]) -> float:
    eq = np.array(equity)
    return float(np.max(np.maximum.accumulate(eq) - eq))


def test_beats_baseline_where_flow_is_toxic():
    for name in ("toxic", "trending"):
        agent = [simulate(MarketMaker(), regime(name), 5000, s).equity[-1] for s in range(5)]
        base = [simulate(Baseline(), regime(name), 5000, s).equity[-1] for s in range(5)]
        assert np.mean(agent) > np.mean(base)
        assert min(agent) > 0


def test_beats_baseline_head_to_head():
    for name in ("toxic", "switching"):
        runs = [simulate(MarketMaker(), regime(name), 5000, s, rival=Baseline()) for s in range(5)]
        assert np.mean([r.equity[-1] - r.rival.equity[-1] for r in runs if r.rival]) > 0


def test_lower_drawdown_than_baseline_everywhere():
    for name in REGIME_NAMES:
        a = simulate(MarketMaker(), regime(name), 5000, 3).equity
        b = simulate(Baseline(), regime(name), 5000, 3).equity
        assert worst_drawdown(a) < worst_drawdown(b)
