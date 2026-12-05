from collections import defaultdict
from functools import lru_cache

import numpy as np
import pytest

from src.agent import Baseline, MarketMaker
from src.sim import REGIMES, Quote, regime, simulate

EDGE = {
    "zero_vol": dict(sigma=0.0),
    "huge_jumps": dict(jump_rate=0.02, jump_size=200.0),
    "all_informed": dict(noise=0.0, informed=3.0, horizon=50),
    "one_sided": dict(buy_prob=1.0),
    "no_flow": dict(noise=0.0, informed=0.0, arb=0.0),
}
RIVALS = {"agent": MarketMaker, "baseline": Baseline}


def random_market(seed):
    rng = np.random.default_rng(seed)
    return regime(
        "calm",
        sigma=rng.uniform(0, 3),
        drift=rng.uniform(0, 0.5),
        jump_rate=rng.uniform(0, 0.05),
        jump_size=rng.uniform(0, 100),
        noise=rng.uniform(0, 5),
        informed=rng.uniform(0, 5),
        arb=rng.uniform(0, 3),
        buy_prob=rng.uniform(0, 1),
        horizon=int(rng.integers(1, 60)),
        bg_half=rng.uniform(0.5, 10),
    )


MARKETS = {**{n: regime(n) for n in REGIMES}, **{n: regime("calm", **o) for n, o in EDGE.items()}}
MARKETS.update({f"random_{i}": random_market(i) for i in range(10)})
CASES = [(name, seed, None) for name in MARKETS for seed in (7, 42)]
CASES += [(name, 7, rival) for name in [*REGIMES, "all_informed", "random_0", "random_1"] for rival in RIVALS]


@lru_cache(maxsize=None)
def run(name, seed, rival=None, **kw):
    agent = MarketMaker(**kw)
    return agent, simulate(agent, MARKETS[name], 3000, seed, rival=RIVALS[rival]() if rival else None)


def books(res):
    return [res] + ([res.rival] if res.rival else [])


@pytest.mark.parametrize("name,seed,rival", CASES)
def test_inventory_never_exceeds_cap(name, seed, rival):
    agent, res = run(name, seed, rival)
    for b in books(res):
        assert max(map(abs, b.inventory)) <= agent.max_inv


@pytest.mark.parametrize("name,seed,rival", CASES)
def test_quotes_are_valid(name, seed, rival):
    for b in books(run(name, seed, rival)[1]):
        for q in b.quotes:
            assert all(isinstance(x, int) for x in (q.bid, q.ask, q.bid_size, q.ask_size))
            assert 0 < q.bid < q.ask
            assert q.bid_size >= 0 and q.ask_size >= 0


@pytest.mark.parametrize("name,seed,rival", CASES)
def test_accounting_matches_fill_log(name, seed, rival):
    for b in books(run(name, seed, rival)[1]):
        assert b.cash == -sum(side * price * n for _, side, price, n in b.fills)
        assert b.inv == sum(side * n for _, side, _, n in b.fills)

        inv, by_tick = 0, defaultdict(int)
        for t, side, _, n in b.fills:
            by_tick[t] += side * n
        for t, held in enumerate(b.inventory):
            inv += by_tick[t]
            assert held == inv


@pytest.mark.parametrize("name,seed,rival", CASES)
def test_fills_respect_displayed_quote(name, seed, rival):
    for b in books(run(name, seed, rival)[1]):
        filled = defaultdict(int)
        for t, side, price, n in b.fills:
            q = b.quotes[t]
            assert n > 0
            assert price == (q.bid if side == 1 else q.ask)
            filled[t, side] += n
        for (t, side), n in filled.items():
            q = b.quotes[t]
            assert n <= (q.bid_size if side == 1 else q.ask_size)


@pytest.mark.parametrize("name,seed,rival", CASES)
def test_no_order_filled_twice(name, seed, rival):
    res = run(name, seed, rival)[1]
    filled = defaultdict(int)
    for b in books(res):
        for t, side, _, n in b.fills:
            filled[t, side] += n
    # makers' sells can't exceed what aggressors bought that tick, and vice versa
    for t, (buys, sells) in enumerate(res.tape):
        assert filled[t, -1] <= buys and filled[t, 1] <= sells


class Broken:
    def __init__(self, quote):
        self.q = quote

    def quote(self, s):
        return self.q

    def on_fill(self, *fill):
        raise AssertionError("a malformed quote must never trade")


@pytest.mark.parametrize(
    "bad",
    [Quote(10_001, 9_999, 5, 5), Quote(9_999, 10_001, -3, -3), Quote(0, 10_001, 5, 5), Quote(9_999.5, 10_001, 5, 5)],
)
def test_malformed_rival_quote_never_trades(bad):
    agent = MarketMaker()
    res = simulate(agent, MARKETS["toxic"], 2000, 3, rival=Broken(bad))
    assert res.rival.fills == [] and res.rival.inv == 0 and res.rival.cash == 0
    assert max(map(abs, res.inventory)) <= agent.max_inv
    assert res.cash == -sum(side * price * n for _, side, price, n in res.fills)


@pytest.mark.parametrize("name", ["toxic", "all_informed", "huge_jumps"])
def test_kill_switch_only_reduces_inventory(name):
    agent, res = run(name, 1, max_drawdown=50)
    assert agent.killed_at is not None
    after = [abs(i) for i in res.inventory[max(agent.killed_at - 1, 0) :]]
    assert all(b <= a for a, b in zip(after, after[1:]))
    for q in res.quotes[agent.killed_at :]:
        assert q.bid_size == 0 or q.ask_size == 0


@pytest.mark.parametrize("name", ["toxic", "switching", "random_3"])
def test_same_seed_same_result(name):
    a = simulate(MarketMaker(), MARKETS[name], 2000, 5, rival=Baseline())
    b = simulate(MarketMaker(), MARKETS[name], 2000, 5, rival=Baseline())
    assert a.fills == b.fills and a.cash == b.cash and a.equity == b.equity
    assert a.rival.fills == b.rival.fills
