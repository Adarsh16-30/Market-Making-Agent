import math

from mm.agents.risk import PULLED, KillSwitch, flatten, limit, sane
from mm.types import Quote, State


def test_limit_caps_sizes_and_uncrosses():
    assert limit(Quote(5, 3, 10, 10), inventory=45, max_inv=50) == Quote(5, 6, 5, 10)


def test_limit_never_lets_a_fill_breach_the_cap():
    q = limit(Quote(99, 101, 10, 10), inventory=-50, max_inv=50)
    assert q.ask_size == 0 and q.bid_size == 10


def test_limit_keeps_bid_positive():
    assert limit(Quote(-4, 2, 1, 1), 0, 50).bid == 1


def test_sane_rejects_bad_feed():
    assert sane(State(0, 10_000, 0, 0, 0))
    for mid, flow in [(math.nan, 0), (math.inf, 0), (0, 0), (-1, 0), (10_000, math.nan)]:
        assert not sane(State(0, mid, 0, 0, flow))


def test_kill_switch_latches():
    kill = KillSwitch(max_drawdown=50)
    assert not kill.update(0, 0)
    assert kill.update(1, -100)
    assert kill.tripped_at == 1
    assert kill.update(2, 1e9)
    assert kill.tripped_at == 1


def test_flatten_only_reduces():
    long, short, flat = (flatten(State(0, 10_000.5, inv, 0, 0)) for inv in (3, -2, 0))
    assert (long.bid_size, long.ask_size) == (0, 3)
    assert (short.bid_size, short.ask_size) == (2, 0)
    assert (flat.bid_size, flat.ask_size) == (0, 0)
    assert all(0 < q.bid < q.ask for q in (long, short, flat))


def test_pulled_quotes_nothing():
    assert PULLED.bid_size == PULLED.ask_size == 0
