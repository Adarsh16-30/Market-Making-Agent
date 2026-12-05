import numpy as np

from mm.market.traders import trader_side


def test_noise_side_follows_buy_prob():
    rng = np.random.default_rng(0)
    assert {trader_side("noise", rng, 1.0, 99, 101, 100, 100) for _ in range(100)} == {1}
    assert {trader_side("noise", rng, 0.0, 99, 101, 100, 100) for _ in range(100)} == {-1}


def test_informed_trades_only_when_price_wrong():
    rng = np.random.default_rng(0)
    assert trader_side("informed", rng, 0.5, 96, 104, 100, 105) == 1
    assert trader_side("informed", rng, 0.5, 96, 104, 100, 95) == -1
    assert trader_side("informed", rng, 0.5, 99, 101, 100, 100) == 0


def test_arb_hits_only_through_fair_value():
    rng = np.random.default_rng(0)
    assert trader_side("arb", rng, 0.5, 97, 99, 100, 100) == 1
    assert trader_side("arb", rng, 0.5, 101, 103, 100, 100) == -1
    assert trader_side("arb", rng, 0.5, 99, 101, 100, 100) == 0


def test_only_noise_consumes_randomness():
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    trader_side("informed", a, 0.5, 99, 101, 100, 105)
    trader_side("arb", a, 0.5, 99, 101, 100, 100)
    assert a.random() == b.random()
