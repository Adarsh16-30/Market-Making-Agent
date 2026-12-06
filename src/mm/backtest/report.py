import dataclasses
import json
import os
import platform
from pathlib import Path
from typing import Any

import numpy as np

from mm.backtest.runner import JobResult, Key
from mm.backtest.stats import bootstrap_ci
from mm.config import BenchConfig


def _metric(results: list[JobResult], name: str, rival: bool = False) -> np.ndarray:
    return np.array([getattr(r.rival if rival else r.metrics, name) for r in results])


def build_report(results: dict[Key, list[JobResult]], bench: BenchConfig, elapsed: float) -> dict[str, Any]:
    """Everything the console tables show, plus the config and machine, as plain JSON-ready data."""
    regimes: dict[str, Any] = {}
    for r in bench.regimes:
        regimes[r] = {}
        for s in bench.strategies:
            runs = results[r, s, None]
            pnl = _metric(runs, "pnl")
            regimes[r][s] = {
                "mean_pnl": float(pnl.mean()),
                "p5_pnl": float(np.percentile(pnl, 5)),
                "sharpe": float(_metric(runs, "sharpe").mean()),
                "max_drawdown": float(_metric(runs, "drawdown").max()),
                "markout": float(_metric(runs, "markout").mean()),
                "max_inv": int(_metric(runs, "max_inv").max()),
            }

    comparisons: dict[str, Any] = {}
    for s in bench.compare:
        comparisons[s] = {}
        for r in bench.regimes:
            d = _metric(results[r, bench.reference, None], "pnl") - _metric(results[r, s, None], "pnl")
            lo, hi = bootstrap_ci(d)
            comparisons[s][r] = {
                "mean_diff": float(d.mean()),
                "ci_low": lo,
                "ci_high": hi,
                "win_rate": float((d > 0).mean()),
            }

    head_to_head: dict[str, Any] = {}
    for a, b in bench.matches:
        head_to_head[f"{a} vs {b}"] = {}
        for r in bench.regimes:
            runs = results[r, a, b]
            ours, theirs = _metric(runs, "pnl"), _metric(runs, "pnl", rival=True)
            vol, rival_vol = _metric(runs, "volume").sum(), _metric(runs, "volume", rival=True).sum()
            head_to_head[f"{a} vs {b}"][r] = {
                "agent": a,
                "rival": b,
                "agent_pnl": float(ours.mean()),
                "rival_pnl": float(theirs.mean()),
                "win_rate": float((ours > theirs).mean()),
                "agent_volume_share": float(vol / max(vol + rival_vol, 1)),
            }

    lat = np.concatenate([x.latency_ns for (_, s, _), runs in results.items() if s == bench.reference for x in runs])
    p50, p99, p999 = (float(x) for x in np.percentile(lat / 1000, [50, 99, 99.9]))
    walls = np.array([x.wall for runs in results.values() for x in runs])
    n_runs = sum(len(runs) for runs in results.values())

    return {
        "config": dataclasses.asdict(bench),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
        },
        "regimes": regimes,
        "comparisons": comparisons,
        "head_to_head": head_to_head,
        "latency_us": {"p50": p50, "p99": p99, "p999": p999, "max": float(lat.max() / 1000)},
        "throughput_ticks_per_s": float(bench.ticks / walls.mean()),
        "runs": n_runs,
        "ticks_total": n_runs * bench.ticks,
        "elapsed_s": elapsed,
    }


def _table(head: str, rows: list[str]) -> list[str]:
    return [head, "-" * len(head), *rows]


def render(report: dict[str, Any]) -> str:
    cfg = report["config"]
    reference = cfg["reference"]
    baselines = [s for s, spec in cfg["strategies"].items() if spec["kind"] == "baseline"]
    shown = list(dict.fromkeys([reference, *baselines]))
    lines = [
        f"{cfg['seeds']} out-of-sample seeds x {cfg['ticks']:,} ticks per run, PnL in ticks, Sharpe per 100 ticks",
        "",
    ]

    rows = []
    for r, by_strategy in report["regimes"].items():
        for s in shown:
            m = by_strategy[s]
            rows.append(
                f"{r:<11}{s:<10}{m['mean_pnl']:>10.0f}{m['p5_pnl']:>10.0f}{m['sharpe']:>8.2f}"
                f"{m['max_drawdown']:>9.0f}{m['markout']:>9.2f}{m['max_inv']:>9.0f}"
            )
    head = (
        f"{'regime':<11}{'strategy':<10}{'mean PnL':>10}{'p5 PnL':>10}"
        f"{'Sharpe':>8}{'max DD':>9}{'markout':>9}{'max|inv|':>9}"
    )
    lines += _table(head, rows)

    rows = []
    for s, by_regime in report["comparisons"].items():
        for r, c in by_regime.items():
            ci = f"[{c['ci_low']:.0f}, {c['ci_high']:.0f}]"
            rows.append(f"{s:<12}{r:<11}{c['mean_diff']:>10.0f}{ci:>20}{c['win_rate']:>12.0%}")
    head = f"{'vs':<12}{'regime':<11}{'mean diff':>10}{'95% CI':>20}{'agent wins':>12}"
    lines += ["", f"{reference} PnL minus each alternative, paired on the same seeds and markets", *_table(head, rows)]

    rows = []
    for by_regime in report["head_to_head"].values():
        for r, h in by_regime.items():
            rows.append(
                f"{h['rival']:<10}{r:<11}{h['agent_pnl']:>10.0f}{h['rival_pnl']:>10.0f}"
                f"{h['win_rate']:>12.0%}{h['agent_volume_share']:>14.0%}"
            )
    head = f"{'rival':<10}{'regime':<11}{'agent PnL':>10}{'rival PnL':>10}{'agent wins':>12}{'agent volume':>14}"
    lines += ["", "head to head: both quote into the same order flow", *_table(head, rows)]

    lat = report["latency_us"]
    lines += [
        "",
        f"{reference} quote() latency: p50 {lat['p50']:.1f}us  p99 {lat['p99']:.1f}us  "
        f"p99.9 {lat['p999']:.1f}us  max {lat['max']:.0f}us",
        f"simulator throughput: {report['throughput_ticks_per_s']:,.0f} ticks/s per core",
        f"{report['runs']} runs, {report['ticks_total']:,} ticks in {report['elapsed_s']:.1f}s",
    ]
    return "\n".join(lines)


def write_json(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
