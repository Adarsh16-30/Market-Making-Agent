"""Bit-for-bit guard: these numbers were captured before the code was split into modules."""

import json
from pathlib import Path

import pytest

from mm.agents import Baseline, MarketMaker
from mm.exchange import simulate
from mm.market import regime

SNAPSHOT = json.loads((Path(__file__).parent / "snapshot.json").read_text())


@pytest.mark.parametrize("case", sorted(SNAPSHOT))
def test_matches_pre_refactor_snapshot(case):
    name, seed = case.split("/")
    solo = simulate(MarketMaker(), regime(name), 3000, int(seed))
    duel = simulate(MarketMaker(), regime(name), 3000, int(seed), rival=Baseline())
    assert duel.rival is not None
    got = dict(
        solo_cash=solo.cash,
        solo_inv=solo.inv,
        solo_fills=len(solo.fills),
        h2h_cash=duel.cash,
        h2h_inv=duel.inv,
        rival_cash=duel.rival.cash,
        rival_inv=duel.rival.inv,
    )
    assert got == SNAPSHOT[case]
