import numpy as np

from mm.backtest.stats import bootstrap_ci


def test_ci_brackets_mean_and_is_deterministic():
    d = np.arange(20.0)
    lo, hi = bootstrap_ci(d)
    assert lo < d.mean() < hi
    assert bootstrap_ci(d) == (lo, hi)


def test_ci_of_constant_is_a_point():
    assert bootstrap_ci(np.full(12, 3.0)) == (3.0, 3.0)
