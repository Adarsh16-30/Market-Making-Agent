import numpy as np
import pytest

from mm.exchange.validation import REJECTED, checked
from mm.types import Quote


@pytest.mark.parametrize(
    "bad",
    [
        Quote(10_001, 9_999, 5, 5),  # crossed
        Quote(9_999, 10_001, -3, -3),  # negative size
        Quote(0, 10_001, 5, 5),  # non-positive price
        Quote(9_999.5, 10_001, 5, 5),  # type: ignore[arg-type]  # off-tick price
        Quote(10_000, 10_000, 5, 5),  # locked
    ],
)
def test_malformed_quote_rests_nothing(bad):
    assert checked(bad) == REJECTED
    assert REJECTED.bid_size == REJECTED.ask_size == 0


@pytest.mark.parametrize("bad", [None, (9_999, 10_001, 5, 5), "quote"])
def test_non_quote_object_rests_nothing(bad):
    assert checked(bad) == REJECTED


def test_valid_quote_passes_unchanged():
    q = Quote(np.int64(9_999), np.int64(10_001), 1, 0)
    assert checked(q) is q
