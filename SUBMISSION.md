**Submission Header:** Problem 3 – Adversarial Market-Making Agent
**Candidate Name:** Adarsh Tripathi
**Institution & Roll Identifier:** Vellore Institute of Technology & 23BCE0981
**GitHub Repository Link:** https://github.com/Adarsh16-30/Market-Making-Agent
**Target Commit Hash:** 4aeb353


## 1. Problem Definition

A market maker earns the spread from uninformed traders but loses to informed traders, to arbitrageurs picking off stale quotes, and to rivals competing for flow. The agent must profit under toxic flow, never breach risk limits, and generalise to unseen markets.

## 2. Solution Approach with Use Case

1. Each tick the agent receives the mid, its inventory and cash, and last tick's net flow. It returns a bid, an ask and sizes.
2. It leans with one-sided (informed) flow and against its inventory.
3. Bad input pulls quotes, a jump pauses quoting, and a drawdown breach switches it to flatten-only.

**Trade-offs:**
- *Avellaneda–Stoikov over a learned policy:* closed form, explainable, nothing to overfit.
- *Risk layer separate from strategy:* invariants hold whatever the strategy outputs.
- *Markout-based widening removed after ablation:* under fair tie-splitting it lost PnL everywhere, even with 100% informed flow (−560 vs +2,111).

## 3. User Interface Design

No GUI. The CLI is `python -m mm bench` (tables plus a JSON report) and `python -m mm simulate`. The agent is a `Protocol` (`quote`, `on_fill`) that any exchange adapter can wrap.

## 4. System Architecture & Technical Approach

`src/mm/` is split into `market` (price process, regimes, traders), `exchange` (quote validation, ledger, matching), `agents` (estimators, risk, strategy) and `backtest` (runner, stats, report). Typed TOML configs are validated at load.
- Reservation price: `r = m − qγσ²τ + β·I·σ`, where `I = EWMA(flow)/EWMA(|flow|)`.
- Half-spread: `max(1, ½γσ²τ + ln(1+γ/κ)/γ)`. Fills are a step function here, so κ calibrates the spread.
- σ²: an EWMA of squared mid changes, clipped at `(4σ)²`. A move beyond that counts as a jump.

The simulator has diffusion, drift and Poisson jumps with per-tick parameters. Orders route to the best price across two makers and the market, with random tie-splits. Accounting is in integer ticks from one seeded generator.

## 5. Invariants, Concurrency & Edge Conditions

Checked every tick, for both makers:
- |inventory| ≤ cap
- quotes are integer, positive and uncrossed
- cash and inventory replay the fill log exactly
- fills never exceed displayed size and are at the quoted price
- no order is filled twice
- inventory never grows after the kill switch trips
- each seed gives an identical run

423 tests in four tiers (unit, edge, invariant, integration) cover these, plus:
- Hypothesis property tests over random markets and opponents
- malformed rival quotes
- NaN/∞ input
- a bit-for-bit regression snapshot

Removing the risk limiter or quote validation fails them.

## 6. Empirical Benchmarks & Performance Metrics

**Setup:** 12 unseen seeds × 10k ticks per regime. Each seed scales the market parameters by U(0.7, 1.3). Differences are paired, with 95% bootstrap CIs. PnL is in ticks.

| regime | agent PnL | baseline PnL | diff [95% CI] | agent / baseline max DD |
|---|---|---|---|---|
| calm | 31,634 | 29,579 | 2,055 [1,034, 2,933] | 84 / 675 |
| trending | 30,463 | 6,910 | 23,553 [19,215, 28,673] | 100 / 10,396 |
| toxic | 25,395 | 4,521 | 20,874 [18,713, 23,325] | 109 / 11,225 |
| jumpy | 26,673 | 25,333 | 1,340 [−2,804, 5,406] | 1,034 / 4,601 |
| switching | 26,709 | 21,324 | 5,384 [3,873, 6,832] | 724 / 2,705 |

- **Sharpe (per 100 ticks):** 2.2–6.3 for the agent vs 0.2–2.0 for the baseline.
- **Head-to-head:** the agent beats the baseline on every seed and takes 71–80% of volume. Agent vs agent splits 50/50.
- **Ablations (toxic):** inventory skew +16,974 [15,682, 18,584], flow lean +1,482 [1,331, 1,621]; the jump guard is neutral.
- **Speed (Docker, 4 CPUs):** `quote()` p50 ≈5 µs, p99 10–15 µs. A cold build, tests and the full benchmark take 94 s.

## 7. Trade-Off Analysis & Scalability Limits

- **Pure-Python tick loop:** readable over fast.
- **γ:** inventory skew cuts max drawdown 4.7–47× versus γ≈0, at little PnL cost.
- **Jump guard:** insurance; real feeds lag and jumps cluster.
- **At 10× load:** per-trader RNG and Python matching dominate. Vectorise arrivals, move matching to numba or Rust, and shard by instrument.
- **Not modelled:** queue position, latency, multi-level books.

## 8. AI Assistance Audit Log

- **Tools:** Claude Code (Claude Opus) for code generation, review and benchmarking. I chose the problem and constraints, reviewed results and approved every change.
- **Flawed logic:** the first simulator gave our agent every tied price, inflating PnL. A criteria audit I ran caught it; ties are now split randomly. Under fair ties, the generated markout-based widening lost PnL everywhere in ablation, so I removed it.

