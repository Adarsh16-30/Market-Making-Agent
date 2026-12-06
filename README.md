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

### How it works

```mermaid
flowchart TB
    CLI["cli.py<br/>python -m mm bench | simulate"] --> CONF
    TOML[("configs/*.toml")] --> CONF["config.py<br/>typed configs, validated on load"]
    CONF --> RUN["backtest/runner.py<br/>job grid: regimes × strategies × seeds"]
    RUN -->|"one job per worker"| POOL[["process pool"]]
    POOL --> PERT["perturb market parameters per seed"]

    subgraph RUNSIM["one simulated run"]
        MKT["market/<br/>fair value path, regimes, traders"] --> SIM["exchange/simulator.py<br/>tick loop"]
        SIM -->|"State"| AGENT["agents/market_maker.py<br/>estimators → quote → risk limiter"]
        SIM -->|"State"| RIVAL["rival agent<br/>(optional)"]
        AGENT -->|"Quote"| VAL["exchange/validation.py<br/>malformed quotes rest nothing"]
        RIVAL -->|"Quote"| VAL
        VAL --> SIM
        SIM -->|"fills"| BOOK["exchange/book.py<br/>integer ledger per maker"]
    end

    PERT --> MKT
    BOOK --> MET["backtest/metrics.py<br/>PnL, Sharpe, drawdown, markout"]
    MET --> STATS["backtest/stats.py<br/>paired bootstrap CIs"]
    STATS --> REP["backtest/report.py"]
    REP --> TABLES["console tables"]
    REP --> JSON[("results/benchmark.json")]
```

`market` and `agents` don't know about each other. The `exchange` connects them through two small values: it passes a `State` in and gets a `Quote` back. `backtest` and `cli` sit on top. Because the agent only sees `State` and returns `Quote`, it can be wrapped for any external exchange.

### One tick

```mermaid
sequenceDiagram
    participant S as exchange/simulator
    participant A as agent
    participant R as rival (optional)
    participant T as traders
    participant B as book

    S->>A: State: mid, inventory, cash, last tick's net flow
    S->>R: State
    A-->>S: Quote
    R-->>S: Quote
    Note over S: validation: malformed quotes rest no size
    Note over S: fair value moves from v[t] to v[t+1]
    loop every arriving trader, in random order
        T->>S: noise: random side / informed: knows v[t+1+h] / arb: hits stale quotes
        Note over S: best price across makers and background,<br/>equal prices split at random
        S->>B: apply_fill: integer cash and inventory
        S->>A: on_fill
    end
    S->>B: close_tick: quote, inventory, equity at fair value
```

Every run is a pure function of its seed. The `switching` regime cycles calm → toxic → jumpy → trending every 1,000 ticks. Its toxic phase keeps the base 10-tick look-ahead, so it is milder than the standalone toxic regime.

## The agent

```mermaid
flowchart LR
    IN["State"] --> SANE{"input sane?"}
    SANE -->|no| PULL["pull both quotes"]
    SANE -->|yes| EST["update volatility<br/>and flow estimators"]
    EST --> KILL{"drawdown<br/>over limit?"}
    KILL -->|yes| FLAT["flatten-only quote"]
    KILL -->|no| JUMP{"jump or<br/>cooling down?"}
    JUMP -->|yes| PULL
    JUMP -->|no| AS["reservation price + flow lean<br/>A-S half-spread"]
    AS --> LIM["risk limiter<br/>cap sizes, uncross"]
    LIM --> OUT["Quote"]
```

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
