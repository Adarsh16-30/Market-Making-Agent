"""Markets, a cached runner and the per-book invariant checks shared by the test tiers."""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from mm.agents import Baseline, MarketMaker
from mm.config import MarketConfig
from mm.exchange import Book, simulate
from mm.market import REGIME_NAMES, regime

RIVALS = {"agent": MarketMaker, "baseline": Baseline}

EDGE = {
    "zero_vol": {"sigma": 0.0},
    "huge_jumps": {"jump_rate": 0.02, "jump_size": 200.0},
    "all_informed": {"noise": 0.0, "informed": 3.0, "horizon": 50},
    "one_sided": {"buy_prob": 1.0},
    "no_flow": {"noise": 0.0, "informed": 0.0, "arb": 0.0},
}


def random_market(seed: int) -> MarketConfig:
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


MARKETS: dict[str, MarketConfig] = {n: regime(n) for n in REGIME_NAMES}
MARKETS.update({n: regime("calm", **o) for n, o in EDGE.items()})
MARKETS.update({f"random_{i}": random_market(i) for i in range(10)})

NORMAL = [*REGIME_NAMES, *(f"random_{i}" for i in range(10))]
NORMAL_CASES = [(n, seed, None) for n in NORMAL for seed in (7, 42)]
NORMAL_CASES += [(n, 7, r) for n in [*REGIME_NAMES, "random_0", "random_1"] for r in RIVALS]
EDGE_CASES = [(n, seed, None) for n in EDGE for seed in (7, 42)]
EDGE_CASES += [("all_informed", 7, r) for r in RIVALS]


@lru_cache(maxsize=None)
def run(name: str, seed: int, rival: str | None = None, **kw) -> tuple[MarketMaker, Book]:
    agent = MarketMaker(**kw)
    return agent, simulate(agent, MARKETS[name], 3000, seed, rival=RIVALS[rival]() if rival else None)


def books(res: Book) -> list[Book]:
    return [res] + ([res.rival] if res.rival else [])


def check_inventory_cap(book: Book, max_inv: int) -> None:
    assert max(map(abs, book.inventory), default=0) <= max_inv


def check_quotes_valid(book: Book) -> None:
    for q in book.quotes:
        assert all(isinstance(x, int) for x in (q.bid, q.ask, q.bid_size, q.ask_size))
        assert 0 < q.bid < q.ask
        assert q.bid_size >= 0 and q.ask_size >= 0


def check_accounting(book: Book) -> None:
    assert book.cash == -sum(side * price * n for _, side, price, n in book.fills)
    assert book.inv == sum(side * n for _, side, _, n in book.fills)
    inv, by_tick = 0, defaultdict(int)
    for t, side, _, n in book.fills:
        by_tick[t] += side * n
    for t, held in enumerate(book.inventory):
        inv += by_tick[t]
        assert held == inv


def check_fills_respect_quote(book: Book) -> None:
    filled: defaultdict[tuple[int, int], int] = defaultdict(int)
    for t, side, price, n in book.fills:
        q = book.quotes[t]
        assert n > 0
        assert price == (q.bid if side == 1 else q.ask)
        filled[t, side] += n
    for (t, side), n in filled.items():
        q = book.quotes[t]
        assert n <= (q.bid_size if side == 1 else q.ask_size)


def check_no_double_fill(res: Book) -> None:
    filled: defaultdict[tuple[int, int], int] = defaultdict(int)
    for b in books(res):
        for t, side, _, n in b.fills:
            filled[t, side] += n
    # makers' sells can't exceed what aggressors bought that tick, and vice versa
    for t, (buys, sells) in enumerate(res.tape):
        assert filled[t, -1] <= buys and filled[t, 1] <= sells
