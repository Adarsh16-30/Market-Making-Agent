import pytest
from support import EDGE_CASES, NORMAL_CASES, check_no_double_fill, run


@pytest.mark.parametrize("name,seed,rival", NORMAL_CASES + EDGE_CASES)
def test_no_order_filled_twice(name, seed, rival):
    check_no_double_fill(run(name, seed, rival)[1])
