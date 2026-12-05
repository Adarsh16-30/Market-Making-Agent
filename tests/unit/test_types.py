import dataclasses

import pytest

from mm.types import Fill, Quote


def test_quote_is_frozen():
    q = Quote(99, 101, 5, 5)
    with pytest.raises(dataclasses.FrozenInstanceError):
        q.bid = 5  # type: ignore[misc]


def test_fill_behaves_as_tuple():
    fill = Fill(1, -1, 100, 2)
    assert fill == (1, -1, 100, 2)
    t, side, price, qty = fill
    assert (t, side, price, qty) == (1, -1, 100, 2)
