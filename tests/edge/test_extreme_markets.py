"""The same per-book invariants as the invariant tier, on markets built to break things."""

import pytest
from support import (
    EDGE_CASES,
    books,
    check_accounting,
    check_fills_respect_quote,
    check_inventory_cap,
    check_quotes_valid,
    run,
)


@pytest.mark.parametrize("name,seed,rival", EDGE_CASES)
def test_inventory_never_exceeds_cap(name, seed, rival):
    agent, res = run(name, seed, rival)
    for b in books(res):
        check_inventory_cap(b, agent.max_inv)


@pytest.mark.parametrize("name,seed,rival", EDGE_CASES)
def test_quotes_are_valid(name, seed, rival):
    for b in books(run(name, seed, rival)[1]):
        check_quotes_valid(b)


@pytest.mark.parametrize("name,seed,rival", EDGE_CASES)
def test_accounting_matches_fill_log(name, seed, rival):
    for b in books(run(name, seed, rival)[1]):
        check_accounting(b)


@pytest.mark.parametrize("name,seed,rival", EDGE_CASES)
def test_fills_respect_displayed_quote(name, seed, rival):
    for b in books(run(name, seed, rival)[1]):
        check_fills_respect_quote(b)


def test_no_flow_means_no_fills():
    _, res = run("no_flow", 7)
    assert res.fills == [] and res.cash == 0 and res.inv == 0


def test_one_sided_flow_leaves_agent_short_but_capped():
    agent, res = run("one_sided", 7)
    assert min(res.inventory) < 0
    check_inventory_cap(res, agent.max_inv)
