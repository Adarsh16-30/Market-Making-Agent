from mm.agents.estimators import FlowImbalance, VolatilityEstimator


def test_vol_clips_jump():
    vol = VolatilityEstimator(alpha=0.02, jump_k=4.0)
    for _ in range(100):
        assert not vol.update(10_000.0)
    before = vol.var
    assert vol.update(10_040.0)
    assert vol.var - before <= 0.02 * 16 * before + 1e-12


def test_small_moves_are_not_jumps_even_when_vol_is_tiny():
    vol = VolatilityEstimator(alpha=0.02, jump_k=4.0)
    for _ in range(500):
        vol.update(10_000.0)
    assert not vol.update(10_001.5)


def test_vol_tracks_alternating_moves():
    vol = VolatilityEstimator(alpha=0.02, jump_k=4.0)
    for t in range(2000):
        vol.update(10_000.0 + t % 2)
    assert abs(vol.var - 1.0) < 0.05


def test_imbalance_sign():
    flow = FlowImbalance(alpha=0.02)
    for _ in range(200):
        flow.update(20)
    assert flow.imbalance > 0.9
    for _ in range(400):
        flow.update(-20)
    assert flow.imbalance < -0.9
