# Adversarial Market-Making Agent

A market maker that quotes a single instrument against uninformed, informed and latency-arbitrage traders, and optionally against a competing market maker. It earns the spread without getting run over by toxic flow. The repo is a Python package (`mm`) with a seeded exchange simulator, the agent, a naive baseline, a benchmark harness with statistical comparisons, and a four-tier test suite.

## Run

```
docker build -t mm . ; docker run --rm mm
```

One command builds the image, runs all tests, and, only if they pass, runs the full benchmark: 5 market regimes × 12 unseen seeds × 10k ticks, covering agent vs baseline, ablations and head-to-head matches. The JSON report goes to `results/benchmark.json` inside the container. A cold build plus run takes about 95 s on 4 CPUs.

Locally (Python 3.11+, PowerShell or bash):

```
pip install -r requirements-dev.txt
pip install --no-deps -e .
python -m pytest                       # all tiers
python -m pytest -m invariant          # one tier: unit | edge | invariant | integration
python -m mm bench --seeds 20 --out results/benchmark.json
python -m mm simulate --regime toxic --rival baseline
ruff check src tests ; mypy src
```

`python -m mm --help` lists every option. Invalid settings exit with code 2 and a message naming the problem.

## Architecture

```
src/mm/
  types.py               Quote, State, Fill: immutable values passed between layers
  config.py              typed configs (market, agent, baseline, benchmark), validated on load
  errors.py              ConfigError
  log.py                 one logging setup for the CLI and worker processes
  cli.py, __main__.py    python -m mm bench | simulate
  market/
    process.py           fair value path: diffusion + regime-switching drift + Poisson jumps
    regimes.py           calm, trending, toxic, jumpy, switching
    traders.py           decision rules for noise, informed and arbitrage traders
  exchange/
    validation.py        the exchange's quote acceptance rule
    book.py              one maker's ledger: integer cash and inventory, fills, equity
    simulator.py         tick loop: quotes in, best-price routing with random tie-splits, fills out
  agents/
    base.py              Agent protocol: quote(state) and on_fill(...)
    estimators.py        jump-clipped volatility, order-flow imbalance
    risk.py              input guard, inventory limiter, kill switch, flatten-only quoting
    market_maker.py      the agent
    baseline.py          fixed symmetric spread, for comparison
  backtest/
    runner.py            job grid, per-seed market perturbation, process pool, quote() timing
    metrics.py           per-run PnL, Sharpe, drawdown, markout, volume, max inventory
    stats.py             paired bootstrap confidence intervals
    report.py            one report dict, rendered as tables or written as JSON
configs/
  agent.toml             agent parameters
  benchmark.toml         seeds, ticks, regimes, jitter, strategies, ablations, matches
```

Dependencies point one way: `market` → `exchange` → `agents` → `backtest` → `cli`. The agent only sees `State` and returns `Quote`, so it can be wrapped for any external exchange.

### One tick

```
fair value v[t] ─► background quote (rest of the market) ─► mid ─┐
                                                                  ▼
       agent.quote(State)   [rival.quote(State)]   ◄── mid, own inventory and cash, last tick's net flow
                                                                  │
            exchange.validation: malformed quotes rest no size    │
fair value moves to v[t+1]                                        │
                                                                  ▼
traders arrive in random order and take the best price among the makers and the
background; equal prices are split at random, so nobody gets free priority
  noise     random side
  informed  knows v[t+1+h]; trades only a price that is wrong
  arb       hits any maker quote that is now through fair value
                                                                  │
fills ─► Book.apply_fill ─► on_fill ─► equity marked at fair value
```

Every run is a pure function of its seed. The `switching` regime cycles calm → toxic → jumpy → trending every 1,000 ticks. Its toxic phase keeps the base 10-tick look-ahead, so it is milder than the standalone toxic regime.

## The agent

1. **Input guard:** a non-finite or non-positive mid, or a non-finite flow, pulls both quotes and leaves the estimators untouched.
2. **Reservation price** (Avellaneda–Stoikov) plus a flow lean: `r = mid − q·γ·σ²·τ + β·I·σ`. `I` is net aggressor flow over total flow, both as EWMAs. Informed traders show up as one-sided flow, so leaning with it is the main defence against them.
3. **Spread:** `max(1, ½γσ²τ + ln(1 + γ/κ)/γ)` ticks per side.
4. **Volatility:** an EWMA of squared mid changes, with updates clipped at (4σ)².
5. **Jump guard:** a move larger than 4σ pulls quotes for `cooldown` ticks.
6. **Risk limiter** (always applied last): sizes are clipped so no fill can take |inventory| past the cap, and quotes are kept integer, positive and uncrossed.
7. **Kill switch:** once drawdown from peak passes the limit, the agent logs a warning and only quotes the side that reduces inventory.

Every parameter is relative to measured volatility or the agent's own limits. Nothing is keyed to a regime.

## Configuration

`configs/agent.toml` holds the agent parameters (`gamma`, `kappa`, `tau`, `size`, `max_inv`, `max_drawdown`, `alpha`, `flow_skew`, `jump_k`, `cooldown`).

`configs/benchmark.toml` has these sections:
- `[run]`: seeds, seed_start, ticks, regimes
- `[jitter]`: which market parameters each seed perturbs, and by how much
- `[strategies.*]`: named agents with parameter overrides; the ablations are defined here
- `[compare]`: the reference strategy and what it is compared against
- `[[matches]]`: head-to-head pairs

Unknown keys, out-of-range values and undefined strategy names are rejected at load time.

## Tests

| Tier | What it covers |
|---|---|
| `unit` | each module alone: estimators, risk rules, quoting maths, ledger, quote validation, price process, traders, configs, stats, metrics, runner |
| `edge` | extreme markets (zero vol, 200-tick jumps, all-informed flow, one-sided flow, no flow), malformed rival quotes, NaN/∞/non-positive feed input, invalid configs and CLI arguments |
| `invariant` | per-tick properties for the agent and any rival over every regime and 10 random markets, plus Hypothesis property tests over randomly generated markets, seeds and opponents |
| `integration` | performance claims on fresh seeds, a bit-for-bit regression snapshot, and the CLI end to end |

These invariants are checked on every tick:

- |inventory| ≤ cap
- quotes are integer, positive and uncrossed
- cash and inventory equal an exact replay of the fill log
- no fill exceeds displayed size, and every fill is at the quoted price
- no order is filled twice: total maker fills on a side never exceed aggressor volume on that side
- after the kill switch trips, |inventory| never grows
- the same seed gives an identical run

## Quality gates

CI (`.github/workflows/ci.yml`) runs on every push:
- `ruff check` and `ruff format --check`
- `mypy src`
- the full test suite
- a benchmark smoke run, with its JSON uploaded as an artifact
- a Docker build, followed by the one-command run under a 180 s timeout

Every dependency is pinned exactly in `requirements.txt` and `requirements-dev.txt`. The container runs as a non-root user.
