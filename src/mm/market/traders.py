import numpy as np

TRADER_KINDS = ("noise", "informed", "arb")


def trader_side(
    kind: str,
    rng: np.random.Generator,
    buy_prob: float,
    best_bid: float,
    best_ask: float,
    now: float,
    future: float,
) -> int:
    """+1 to buy, -1 to sell, 0 to stay out.

    noise:    random side; the only kind that draws from the rng
    informed: knows the future value and only trades a price that is wrong
    arb:      hits any quote that is already through the current fair value
    """
    if kind == "noise":
        return 1 if rng.random() < buy_prob else -1
    if kind == "informed":
        return 1 if future > best_ask else -1 if future < best_bid else 0
    if kind == "arb":
        return 1 if best_ask < now else -1 if best_bid > now else 0
    raise ValueError(f"unknown trader kind {kind!r}")
