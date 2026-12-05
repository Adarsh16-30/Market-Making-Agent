import math
import numbers
from dataclasses import dataclass, field

import numpy as np

BASE = dict(
    start=10_000,     # fair value in ticks
    sigma=0.5,        # per-tick volatility, ticks
    drift=0.0,        # trend per tick, sign flips at random
    jump_rate=0.0,
    jump_size=0.0,
    noise=1.0,        # Poisson arrival rates per tick
    informed=0.1,
    arb=1.0,
    buy_prob=0.5,     # noise trader side bias
    horizon=10,       # how far ahead informed traders see
    bg_half=2.0,      # half-width of the rest of the market's quote
    max_lot=5,
)

REGIMES = {
    "calm": {},
    "trending": dict(drift=0.1, informed=0.2),
    "toxic": dict(sigma=0.8, noise=0.8, informed=1.5, horizon=30),
    "jumpy": dict(jump_rate=0.005, jump_size=20.0),
}


def regime(name, **overrides):
    return {**BASE, **REGIMES[name], **overrides}


def switching(block=1000):
    """Market conditions change every `block` ticks, cycling calm -> toxic -> jumpy -> trending.

    The informed look-ahead can't change mid-run, so the toxic phase keeps the base 10 ticks
    and is milder than the standalone toxic regime (30 ticks).
    """
    order = [regime(n) for n in ("calm", "toxic", "jumpy", "trending")]
    keys = ("sigma", "drift", "jump_rate", "jump_size", "noise", "informed")
    return {k: np.repeat([r[k] for r in order], block) for k in keys}


REGIMES["switching"] = switching()


def series(x, n):
    """A per-tick parameter: a constant, or an array that repeats if shorter than the run."""
    x = np.asarray(x, dtype=float)
    return np.full(n, x) if x.ndim == 0 else np.resize(x, n)


@dataclass(frozen=True)
class Quote:
    bid: int
    ask: int
    bid_size: int
    ask_size: int


@dataclass
class State:
    t: int
    mid: float
    inventory: int
    cash: int
    flow: int  # signed aggressor volume across the whole market last tick


@dataclass
class Result:
    value: np.ndarray
    quotes: list = field(default_factory=list)
    fills: list = field(default_factory=list)  # (t, side, price, qty); side +1 means we bought
    inventory: list = field(default_factory=list)
    equity: list = field(default_factory=list)
    tape: list = field(default_factory=list)   # (buy volume, sell volume) per tick, whole market
    cash: int = 0
    inv: int = 0
    rival: "Result" = None


def fair_value_path(p, n, rng):
    sigma, drift, jump_rate, jump_size = (series(p[k], n) for k in ("sigma", "drift", "jump_rate", "jump_size"))
    steps = rng.normal(0.0, sigma, n)
    flips = np.cumsum(rng.random(n) < 1 / 1000)
    trend = drift * rng.choice([-1, 1]) * np.where(flips % 2, -1.0, 1.0)
    jumps = (rng.random(n) < jump_rate) * rng.normal(0.0, jump_size, n)
    return p["start"] + np.cumsum(steps + trend + jumps)


def checked(q):
    """The exchange only accepts integer, positive, uncrossed quotes; anything else rests no size."""
    whole = all(isinstance(x, numbers.Integral) for x in (q.bid, q.ask, q.bid_size, q.ask_size))
    return q if whole and 0 < q.bid < q.ask and q.bid_size >= 0 and q.ask_size >= 0 else Quote(1, 2, 0, 0)


def background(value, half):
    return math.floor(value - half), math.ceil(value + half)


def simulate(agent, p, ticks=10_000, seed=0, rival=None):
    rng = np.random.default_rng(seed)
    k = p["horizon"]
    v = fair_value_path(p, ticks + k + 1, rng)
    counts = {who: rng.poisson(series(p[who], ticks)) for who in ("noise", "informed", "arb")}
    players = [agent] + ([rival] if rival else [])
    books = [Result(value=v) for _ in players]
    flow = 0

    for t in range(ticks):
        bb, ba = background(v[t], p["bg_half"])
        raw = [a.quote(State(t, (bb + ba) / 2, b.inv, b.cash, flow)) for a, b in zip(players, books)]
        quotes = [checked(q) for q in raw]
        left = [[q.bid_size, q.ask_size] for q in quotes]

        # the value moves after we quote, so a stale quote can be picked off
        now, future = v[t + 1], v[t + 1 + k]
        bb, ba = background(now, p["bg_half"])
        traders = ["noise"] * counts["noise"][t] + ["informed"] * counts["informed"][t] + ["arb"] * counts["arb"][t]
        rng.shuffle(traders)
        buys = sells = 0

        for who in traders:
            # last entry is the rest of the market, which never runs out
            asks = [q.ask if l[1] else math.inf for q, l in zip(quotes, left)] + [ba]
            bids = [q.bid if l[0] else -math.inf for q, l in zip(quotes, left)] + [bb]
            best_ask, best_bid = min(asks), max(bids)
            lot = int(rng.integers(1, p["max_lot"] + 1))
            if who == "noise":
                side = 1 if rng.random() < p["buy_prob"] else -1
            elif who == "informed":
                side = 1 if future > best_ask else -1 if future < best_bid else 0
            else:
                side = 1 if best_ask < now else -1 if best_bid > now else 0
            if not side:
                continue

            prices, best, j = (asks, best_ask, 1) if side == 1 else (bids, best_bid, 0)
            tied = [i for i, x in enumerate(prices) if x == best]
            i = tied[rng.integers(len(tied))] if len(tied) > 1 else tied[0]
            if who == "arb":
                lot = left[i][j]  # background is never through fair value, so i is a player
            if side == 1:
                buys += lot
            else:
                sells += lot
            if i == len(players):
                continue

            n = min(lot, left[i][j])
            left[i][j] -= n
            price = quotes[i].ask if side == 1 else quotes[i].bid
            b = books[i]
            b.inv -= side * n
            b.cash += side * price * n
            b.fills.append((t, -side, price, n))
            players[i].on_fill(t, -side, price, n)

        flow = buys - sells
        # keep what each player actually sent, so the tests judge the agent and not the filter
        for b, q in zip(books, raw):
            b.quotes.append(q)
            b.inventory.append(b.inv)
            b.equity.append(b.cash + b.inv * now)
        books[0].tape.append((buys, sells))

    if rival:
        books[0].rival = books[1]
    return books[0]
