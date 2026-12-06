import argparse
import dataclasses
import logging
import sys
import time
from pathlib import Path

from mm.agents import Baseline, MarketMaker
from mm.backtest import build_report, render, run_benchmark, summarise, write_json
from mm.config import AgentConfig, load_agent_config, load_bench_config
from mm.errors import ConfigError
from mm.exchange import simulate
from mm.log import setup
from mm.market import REGIME_NAMES, regime

log = logging.getLogger("mm")


def _bench(args: argparse.Namespace) -> int:
    # checked up front so a typo doesn't surface only after the whole benchmark has run
    if args.processes is not None and args.processes < 1:
        raise ConfigError("processes must be >= 1")
    if args.out is not None and args.out.is_dir():
        raise ConfigError(f"--out must be a file path, not a directory: {args.out}")
    bench = load_bench_config(args.config)
    overrides = {k: v for k, v in (("seeds", args.seeds), ("ticks", args.ticks)) if v is not None}
    bench = dataclasses.replace(bench, **overrides).validate()

    start = time.perf_counter()
    results = run_benchmark(bench, args.processes)
    report = build_report(results, bench, time.perf_counter() - start)
    print(render(report))
    if args.out:
        write_json(report, args.out)
        log.info("wrote %s", args.out)
    return 0


def _simulate(args: argparse.Namespace) -> int:
    if args.ticks < 1:
        raise ConfigError("ticks must be >= 1")
    if args.seed < 0:
        raise ConfigError("seed must be >= 0")
    config = load_agent_config(args.agent_config) if args.agent_config else AgentConfig()
    rival = {"agent": MarketMaker, "baseline": Baseline}[args.rival]() if args.rival else None
    market = regime(args.regime)

    book = simulate(MarketMaker(config), market, args.ticks, args.seed, rival=rival)
    books = [("agent", book)] + ([("rival", book.rival)] if book.rival else [])
    for name, b in books:
        m = summarise(b, market.horizon)
        print(
            f"{name:<6} pnl {m.pnl:>9.0f}  sharpe {m.sharpe:>6.2f}  max DD {m.drawdown:>7.0f}  "
            f"markout {m.markout:>6.2f}  volume {m.volume:>7}  max|inv| {m.max_inv:>3}"
        )
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mm", description="Adversarial market-making agent: simulate and benchmark.")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("bench", help="run every strategy over every regime and seed, print tables")
    b.add_argument("--config", type=Path, default=Path("configs/benchmark.toml"))
    b.add_argument("--seeds", type=int, help="override [run].seeds")
    b.add_argument("--ticks", type=int, help="override [run].ticks")
    b.add_argument("--processes", type=int, help="worker processes (default: all cores, 1 = run inline)")
    b.add_argument("--out", type=Path, help="also write the full report as JSON")
    b.set_defaults(func=_bench)

    s = sub.add_parser("simulate", help="run one market and print the agent's results")
    s.add_argument("--regime", default="toxic", choices=REGIME_NAMES)
    s.add_argument("--ticks", type=int, default=10_000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--rival", choices=["agent", "baseline"])
    s.add_argument("--agent-config", type=Path)
    s.set_defaults(func=_simulate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    setup(args.log_level)
    try:
        code: int = args.func(args)
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return code
