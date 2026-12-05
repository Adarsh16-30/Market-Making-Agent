import pytest
from support import (
    NORMAL_CASES,
    books,
    check_accounting,
    check_fills_respect_quote,
    check_inventory_cap,
    check_quotes_valid,
    run,
)


@pytest.mark.parametrize("name,seed,rival", NORMAL_CASES)
def test_inventory_never_exceeds_cap(name, seed, rival):
    agent, res = run(name, seed, rival)
    for b in books(res):
        check_inventory_cap(b, agent.max_inv)


@pytest.mark.parametrize("name,seed,rival", NORMAL_CASES)
def test_quotes_are_valid(name, seed, rival):
    for b in books(run(name, seed, rival)[1]):
        check_quotes_valid(b)


@pytest.mark.parametrize("name,seed,rival", NORMAL_CASES)
def test_accounting_matches_fill_log(name, seed, rival):
    for b in books(run(name, seed, rival)[1]):
        check_accounting(b)


@pytest.mark.parametrize("name,seed,rival", NORMAL_CASES)
def test_fills_respect_displayed_quote(name, seed, rival):
    for b in books(run(name, seed, rival)[1]):
        check_fills_respect_quote(b)
