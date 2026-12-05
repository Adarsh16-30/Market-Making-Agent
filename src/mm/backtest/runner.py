import dataclasses
import logging
import time
from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np

from mm.agents import Agent, Baseline, MarketMaker
from mm.backtest.metrics import RunMetrics, summarise
from mm.config import BenchConfig, MarketConfig
from mm.exchange import simulate
from mm.log import setup
from mm.market import regime
from mm.types import Quote, State

log = logging.getLogger(__name__)

Key = tuple[str, str, str | None]


@dataclass(frozen=True)
class Job:
    regime: str
    strategy: str
    rival: str | None
    seed: int
    ticks: int
    bench: BenchConfig  # carried whole so spawned workers need nothing from the parent


@dataclass
class JobResult:
    metrics: RunMetrics
    rival: RunMetrics | None
    latency_ns: np.ndarray
    wall: float


class Timed:
    """Wraps an agent and records how long each quote() call takes."""

    def __init__(self, inner: Agent) -> None:
        self.inner = inner
        self.latency_ns: list[int] = []

    def quote(self, state: State) -> Quote:
        start = time.perf_counter_ns()
        q = self.inner.quote(state)
        self.latency_ns.append(time.perf_counter_ns() - start)
        return q

    def on_fill(self, t: int, side: int, price: int, qty: int) -> None:
        self.inner.on_fill(t, side, price, qty)


def perturb(market: MarketConfig, seed: int, fields: tuple[str, ...], low: float, high: float) -> MarketConfig:
    """Every seed gets its own market, so nothing can be tuned to one parameter set.

    Draws walk the config's declared field order, not `fields`, so a seed always perturbs the same way.
    """
    rng = np.random.default_rng(seed + 10**6)
    scaled = {
        f.name: getattr(market, f.name) * rng.uniform(low, high)
        for f in dataclasses.fields(market)
        if f.name in fields
    }
    return dataclasses.replace(market, **scaled)


def build(name: str, bench: BenchConfig) -> Agent:
    spec = bench.strategies[name]
    if spec.kind == "market_maker":
        return MarketMaker(**spec.overrides)
    return Baseline(**spec.overrides)


def jobs(bench: BenchConfig) -> list[Job]:
    seeds = range(bench.seed_start, bench.seed_start + bench.seeds)
    keys: list[Key] = [(r, s, None) for r in bench.regimes for s in bench.strategies]
    keys += [(r, a, b) for r in bench.regimes for a, b in bench.matches]
    return [Job(r, s, b, seed, bench.ticks, bench) for r, s, b in keys for seed in seeds]


def run_job(job: Job) -> JobResult:
    bench = job.bench
    market = perturb(regime(job.regime), job.seed, bench.jitter_fields, bench.jitter_low, bench.jitter_high)
    agent = Timed(build(job.strategy, bench))
    rival = build(job.rival, bench) if job.rival else None
    start = time.perf_counter()
    book = simulate(agent, market, job.ticks, job.seed, rival=rival)
    wall = time.perf_counter() - start
    return JobResult(
        metrics=summarise(book, market.horizon),
        rival=summarise(book.rival, market.horizon) if book.rival else None,
        latency_ns=np.array(agent.latency_ns),
        wall=wall,
    )


def run_benchmark(bench: BenchConfig, processes: int | None = None) -> dict[Key, list[JobResult]]:
    todo = jobs(bench)
    log.info("running %d jobs (%d seeds x %d ticks)", len(todo), bench.seeds, bench.ticks)
    start = time.perf_counter()
    if processes == 1:
        done = [run_job(j) for j in todo]
    else:
        with Pool(processes, initializer=setup, initargs=(logging.getLogger().getEffectiveLevel(),)) as pool:
            done = pool.map(run_job, todo)
    log.info("finished in %.1fs", time.perf_counter() - start)

    results: dict[Key, list[JobResult]] = {}
    for job, result in zip(todo, done, strict=True):
        results.setdefault((job.regime, job.strategy, job.rival), []).append(result)
    return results
