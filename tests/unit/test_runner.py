import numpy as np

from mm.backtest.runner import Job, build, jobs, perturb, run_benchmark, run_job
from mm.config import BenchConfig, StrategySpec
from mm.market import regime

FIELDS = ("sigma", "drift", "jump_rate", "jump_size", "noise", "informed")
TINY = BenchConfig(
    seeds=2,
    ticks=200,
    regimes=("calm",),
    strategies={"agent": StrategySpec("market_maker"), "baseline": StrategySpec("baseline")},
    compare=("baseline",),
    matches=(("agent", "baseline"),),
).validate()


def test_perturb_matches_legacy_draw_order():
    rng = np.random.default_rng(1000 + 10**6)
    base = regime("jumpy")
    expected = {f: getattr(base, f) * rng.uniform(0.7, 1.3) for f in FIELDS}
    got = perturb(base, 1000, tuple(reversed(FIELDS)), 0.7, 1.3)
    assert {f: getattr(got, f) for f in FIELDS} == expected
    assert got.arb == base.arb and got.horizon == base.horizon


def test_perturb_scales_arrays():
    base = regime("switching")
    got = perturb(base, 1000, FIELDS, 0.7, 1.3)
    assert isinstance(got.sigma, np.ndarray) and got.sigma.shape == base.sigma.shape
    ratio = got.sigma / base.sigma
    assert np.allclose(ratio, ratio[0]) and 0.7 <= ratio[0] <= 1.3


def test_build_applies_overrides():
    bench = BenchConfig(strategies={"slow": StrategySpec("market_maker", {"cooldown": 0})})
    assert build("slow", bench).config.cooldown == 0


def test_jobs_order_solo_then_matches():
    keys = [(j.regime, j.strategy, j.rival) for j in jobs(TINY)]
    solo = [("calm", "agent", None)] * 2 + [("calm", "baseline", None)] * 2
    assert keys == solo + [("calm", "agent", "baseline")] * 2
    assert [j.seed for j in jobs(TINY)][:2] == [1000, 1001]


def test_run_job_is_deterministic():
    job = Job("calm", "agent", "baseline", 1000, 300, TINY)
    a, b = run_job(job), run_job(job)
    assert a.metrics == b.metrics and a.rival == b.rival
    assert len(a.latency_ns) == 300


def test_benchmark_runs_with_spawned_workers():
    results = run_benchmark(TINY, processes=2)
    assert set(results) == {("calm", "agent", None), ("calm", "baseline", None), ("calm", "agent", "baseline")}
    assert all(len(r) == 2 for r in results.values())
    assert all(r.rival is not None for r in results["calm", "agent", "baseline"])
