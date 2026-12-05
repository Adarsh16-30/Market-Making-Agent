from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from mm.exchange.book import Book
from mm.exchange.validation import checked
from mm.market.process import fair_value_path, series
from mm.market.traders import TRADER_KINDS, trader_side
from mm.types import State

if TYPE_CHECKING:
    from mm.agents.base import Agent
    from mm.config import MarketConfig


def background(value: float, half: float) -> tuple[int, int]:
    """The rest of the market: a quote that never runs out, centred on fair value."""
    return math.floor(value - half), math.ceil(value + half)


def pick(prices: list[float], best: float, rng: np.random.Generator) -> int:
    """Index of the venue that trades. Equal prices are split at random, so nobody gets free priority."""
    tied = [i for i, x in enumerate(prices) if x == best]
    return tied[rng.integers(len(tied))] if len(tied) > 1 else tied[0]


def simulate(
    agent: Agent,
    market: MarketConfig,
    ticks: int = 10_000,
    seed: int = 0,
    rival: Agent | None = None,
) -> Book:
    market.validate()
    rng = np.random.default_rng(seed)
    k = market.horizon
    v = fair_value_path(market, ticks + k + 1, rng)
    counts = {who: rng.poisson(series(getattr(market, who), ticks)) for who in TRADER_KINDS}
    players = [agent] if rival is None else [agent, rival]
    books = [Book(value=v) for _ in players]
    flow = 0

    for t in range(ticks):
        bb, ba = background(v[t], market.bg_half)
        raw = [a.quote(State(t, (bb + ba) / 2, b.inv, b.cash, flow)) for a, b in zip(players, books, strict=True)]
        quotes = [checked(q) for q in raw]
        left = [[q.bid_size, q.ask_size] for q in quotes]

        # the value moves after makers quote, so a stale quote can be picked off
        now, future = v[t + 1], v[t + 1 + k]
        bb, ba = background(now, market.bg_half)
        traders = [who for who in TRADER_KINDS for _ in range(counts[who][t])]
        rng.shuffle(traders)
        buys = sells = 0

        for who in traders:
            # last entry is the background market
            asks = [q.ask if size[1] else math.inf for q, size in zip(quotes, left, strict=True)] + [ba]
            bids = [q.bid if size[0] else -math.inf for q, size in zip(quotes, left, strict=True)] + [bb]
            best_ask, best_bid = min(asks), max(bids)
            lot = int(rng.integers(1, market.max_lot + 1))
            side = trader_side(who, rng, market.buy_prob, best_bid, best_ask, now, future)
            if not side:
                continue

            prices, best, j = (asks, best_ask, 1) if side == 1 else (bids, best_bid, 0)
            i = pick(prices, best, rng)
            if who == "arb":
                lot = left[i][j]  # bg_half > 0, so the background is never through fair value and i is a maker
            if side == 1:
                buys += lot
            else:
                sells += lot
            if i == len(players):
                continue

            n = min(lot, left[i][j])
            left[i][j] -= n
            price = quotes[i].ask if side == 1 else quotes[i].bid
            players[i].on_fill(*books[i].apply_fill(t, -side, price, n))

        flow = buys - sells
        # keep what each maker actually sent, so tests judge the maker and not the exchange's filter
        for b, q in zip(books, raw, strict=True):
            b.close_tick(q, now)
        books[0].tape.append((buys, sells))

    if rival is not None:
        books[0].rival = books[1]
    return books[0]
