import numbers

from mm.types import Quote

REJECTED = Quote(1, 2, 0, 0)


def checked(q: object) -> Quote:
    """The exchange only accepts integer, positive, uncrossed quotes; anything else rests no size."""
    if not isinstance(q, Quote):
        return REJECTED
    whole = all(isinstance(x, numbers.Integral) for x in (q.bid, q.ask, q.bid_size, q.ask_size))
    return q if whole and 0 < q.bid < q.ask and q.bid_size >= 0 and q.ask_size >= 0 else REJECTED
