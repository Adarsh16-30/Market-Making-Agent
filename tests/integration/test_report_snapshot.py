"""Locks the benchmark-level numbers (perturbation, metrics, bootstrap CIs, report) the write-up is built from."""

import dataclasses
import json
from pathlib import Path

from mm.backtest import build_report, run_benchmark
from mm.config import load_bench_config

HERE = Path(__file__).parent
BENCH = dataclasses.replace(
    load_bench_config(HERE.parents[1] / "configs" / "benchmark.toml"), seeds=2, ticks=1000
).validate()
SECTIONS = ("regimes", "comparisons", "head_to_head")


def current() -> dict:
    report = build_report(run_benchmark(BENCH, processes=1), BENCH, 0.0)
    return json.loads(json.dumps({k: report[k] for k in SECTIONS}))


def test_report_matches_snapshot():
    assert current() == json.loads((HERE / "report_snapshot.json").read_text())
