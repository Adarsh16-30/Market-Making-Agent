import sys
import time
from functools import partial
from multiprocessing import Pool

import numpy as np

from src.agent import Baseline, MarketMaker
from src.sim import REGIMES, regime, simulate

STRATEGIES = {
    "agent": MarketMaker,
    "baseline": Baseline,
    "no-inv-skew": partial(MarketMaker, gamma=1e-6),
    "no-skew": partial(MarketMaker, flow_skew=0.0),
    "no-guard": partial(MarketMaker, cooldown=0),
}
MATCHES = [("agent", "baseline"), ("agent", "agent")]
JITTER = ("sigma", "drift", "jump_rate", "jump_size", "noise", "informed")


def market(name, seed):
    # every seed gets its own perturbed market so nothing can be tuned to one parameter set
    rng = np.random.default_rng(seed + 10**6)
    return {k: v * rng.uniform(0.7, 1.3) if k in JITTER else v for k, v in regime(name).items()}


def summarise(res, horizon):
    eq = np.array(res.equity)
    blocks = np.diff(eq[99::100], prepend=0.0)
    v = res.value
    qty = sum(f[3] for f in res.fills)
    return dict(
        pnl=eq[-1],
        sharpe=blocks.mean() / blocks.std() if blocks.std() else 0.0,
        drawdown=np.max(np.maximum.accumulate(eq) - eq),
        markout=sum(side * (v[t + 1 + horizon] - price) * n for t, side, price, n in res.fills) / max(qty, 1),
        volume=qty,
        max_inv=max(map(abs, res.inventory), default=0),
    )


def run_one(job):
    name, strategy, rival, seed, ticks = job
    p = market(name, seed)
    agent = STRATEGIES[strategy]()
    latency, quote = [], agent.quote

    def timed(s):
        start = time.perf_counter_ns()
        q = quote(s)
        latency.append(time.perf_counter_ns() - start)
        return q

    agent.quote = timed
    start = time.perf_counter()
    res = simulate(agent, p, ticks, seed, rival=STRATEGIES[rival]() if rival else None)
    out = summarise(res, p["horizon"])
    out["wall"] = time.perf_counter() - start
    out["latency"] = np.array(latency)
    if rival:
        out["rival"] = summarise(res.rival, p["horizon"])
    return out


def ci(d, n=10_000):
    means = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main(seeds=12, ticks=10_000):
    assert seeds >= 2 and ticks >= 100, "need at least 2 seeds and 100 ticks (Sharpe uses 100-tick blocks)"
    keys = [(n, s, None) for n in REGIMES for s in STRATEGIES] + [(n, a, b) for n in REGIMES for a, b in MATCHES]
    jobs = [(*key, seed, ticks) for key in keys for seed in range(1000, 1000 + seeds)]
    start = time.perf_counter()
    with Pool() as pool:
        out = pool.map(run_one, jobs)
    runs = {key: out[i * seeds : (i + 1) * seeds] for i, key in enumerate(keys)}

    def get(key, metric, who=None):
        return np.array([(r[who] if who else r)[metric] for r in runs[key]])

    print(f"{seeds} out-of-sample seeds x {ticks:,} ticks per run, PnL in ticks, Sharpe per 100 ticks\n")
    head = f"{'regime':<11}{'strategy':<10}{'mean PnL':>10}{'p5 PnL':>10}{'Sharpe':>8}{'max DD':>9}{'markout':>9}{'max|inv|':>9}"
    print(head + "\n" + "-" * len(head))
    for n in REGIMES:
        for s in ("agent", "baseline"):
            key = (n, s, None)
            pnl = get(key, "pnl")
            print(
                f"{n:<11}{s:<10}{pnl.mean():>10.0f}{np.percentile(pnl, 5):>10.0f}{get(key, 'sharpe').mean():>8.2f}"
                f"{get(key, 'drawdown').max():>9.0f}{get(key, 'markout').mean():>9.2f}{get(key, 'max_inv').max():>9.0f}"
            )

    print("\nagent PnL minus each alternative, paired on the same seeds and markets")
    head = f"{'vs':<12}{'regime':<11}{'mean diff':>10}{'95% CI':>20}{'agent wins':>12}"
    print(head + "\n" + "-" * len(head))
    for s in ("baseline", "no-inv-skew", "no-skew", "no-guard"):
        for n in REGIMES:
            d = get((n, "agent", None), "pnl") - get((n, s, None), "pnl")
            lo, hi = ci(d)
            print(f"{s:<12}{n:<11}{d.mean():>10.0f}{f'[{lo:.0f}, {hi:.0f}]':>20}{(d > 0).mean():>12.0%}")

    print("\nhead to head: both quote into the same order flow")
    head = f"{'rival':<10}{'regime':<11}{'agent PnL':>10}{'rival PnL':>10}{'agent wins':>12}{'agent volume':>14}"
    print(head + "\n" + "-" * len(head))
    for a, b in MATCHES:
        for n in REGIMES:
            key = (n, a, b)
            ours, theirs = get(key, "pnl"), get(key, "pnl", "rival")
            share = get(key, "volume").sum() / (get(key, "volume").sum() + get(key, "volume", "rival").sum())
            print(f"{b:<10}{n:<11}{ours.mean():>10.0f}{theirs.mean():>10.0f}{(ours > theirs).mean():>12.0%}{share:>14.0%}")

    lat = np.concatenate([r["latency"] for key in keys if key[1] == "agent" for r in runs[key]]) / 1000
    p50, p99, p999 = np.percentile(lat, [50, 99, 99.9])
    walls = np.array([r["wall"] for r in out])
    print(f"\nagent quote() latency: p50 {p50:.1f}us  p99 {p99:.1f}us  p99.9 {p999:.1f}us  max {lat.max():.0f}us")
    print(f"simulator throughput: {ticks / walls.mean():,.0f} ticks/s per core")
    print(f"{len(jobs)} runs, {len(jobs) * ticks:,} ticks in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
