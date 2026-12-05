import numpy as np

from mm.market.process import fair_value_path, series
from mm.market.regimes import regime


def test_series_constant_and_wrapping():
    assert series(2.0, 3).tolist() == [2.0, 2.0, 2.0]
    assert series(np.array([1.0, 2.0]), 5).tolist() == [1.0, 2.0, 1.0, 2.0, 1.0]


def test_path_deterministic():
    a = fair_value_path(regime("jumpy"), 500, np.random.default_rng(3))
    b = fair_value_path(regime("jumpy"), 500, np.random.default_rng(3))
    assert len(a) == 500
    assert np.array_equal(a, b)


def test_zero_vol_path_is_flat():
    market = regime("calm", sigma=0.0)
    path = fair_value_path(market, 200, np.random.default_rng(0))
    assert np.all(path == market.start)


def test_switching_cycles_regimes():
    market = regime("switching")
    assert market.sigma[0] == regime("calm").sigma
    assert market.informed[1000] == regime("toxic").informed
    assert market.jump_rate[2000] == regime("jumpy").jump_rate
    assert market.drift[3000] == regime("trending").drift
