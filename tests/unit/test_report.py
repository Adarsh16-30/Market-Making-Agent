from mm.backtest import build_report, render, run_benchmark
from mm.config import BenchConfig, StrategySpec


def test_reference_that_is_a_baseline_is_shown_once():
    bench = BenchConfig(
        seeds=2,
        ticks=200,
        regimes=("calm",),
        strategies={"agent": StrategySpec("market_maker"), "baseline": StrategySpec("baseline")},
        reference="baseline",
        compare=("agent",),
    ).validate()
    text = render(build_report(run_benchmark(bench, processes=1), bench, 0.0))
    rows = [line for line in text.splitlines() if line.startswith("calm") and line.split()[1] == "baseline"]
    assert len(rows) == 1
