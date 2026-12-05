import pytest
from support import run


@pytest.mark.parametrize("name", ["toxic", "all_informed", "huge_jumps"])
def test_kill_switch_only_reduces_inventory(name):
    agent, res = run(name, 1, max_drawdown=50)
    assert agent.killed_at is not None
    after = [abs(i) for i in res.inventory[max(agent.killed_at - 1, 0) :]]
    assert all(b <= a for a, b in zip(after, after[1:], strict=False))
    for q in res.quotes[agent.killed_at :]:
        assert q.bid_size == 0 or q.ask_size == 0
