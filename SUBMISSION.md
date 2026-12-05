**Submission Header:** Problem 3 – Adversarial Market-Making Agent
**Candidate Name:** Adarsh Tripathi
**Institution & Roll Identifier:** Vellore Institute of Technology & 23BCE0981
**GitHub Repository Link:** https://github.com/Adarsh16-30/Market-Making-Agent
**Target Commit Hash:** 

## 1. Problem Definition

A market maker earns the spread from uninformed traders but loses to informed traders and arbitrageurs picking off stale quotes, while rival makers compete for the same flow. The agent must stay profitable under toxic flow, never breach risk limits, and generalise to unseen markets.

## 2. Solution Approach with Use Case

1. Each tick the agent gets the mid, its inventory and cash, and last tick's net market flow, and returns a bid, an ask and sizes.
2. It leans quotes with one-sided flow (informed pressure) and against its inventory.
3. Bad input pulls quotes. A jump pauses quoting briefly. A drawdown breach switches it to flatten-only.

**Trade-offs:**
- *Avellaneda–Stoikov over a learned policy.* Closed form, explainable, nothing to overfit. Adaptivity comes from online σ and flow estimates.
- *Risk limiter separate from strategy.* The invariants hold whatever the strategy outputs.
- *Removed markout-based spread widening after ablation.* With fair tie-splitting it lost PnL in every regime, even with 100% informed flow (−560 vs +2,111). Widening past the market forfeits flow, and the flow lean already prices the information.

## 3. User Interface Design

No GUI. The agent is a plain class (`quote`, `on_fill`) that any exchange adapter can wrap.

## 4. System Architecture & Technical Approach

- Reservation price: `r = m − qγσ²τ + β·I·σ`, where `I = EWMA(flow)/EWMA(|flow|)`.
- Half-spread: `δ = max(1, ½γσ²τ + ln(1+γ/κ)/γ)`. Fills here are a step function (we fill only at or better than the market), so κ acts as a spread calibration rather than a fitted arrival-decay rate.
- σ²: an EWMA of squared mid changes, clipped at `(4σ)²`. A move past that triggers the jump guard.

**Simulator.** Fair value is diffusion plus drift plus Poisson jumps, with parameters that can vary per tick. Traders take the best price among up to two makers and the background market, with ties split at random. Accounting is in integer ticks from one seeded generator.

## 5. Invariants, Concurrency & Edge Conditions

Checked on every tick, for both makers when a rival is present:
- `|inventory| ≤ Q_max`
- quotes are integer, positive and uncrossed
- cash and inventory equal an exact replay of the fill log
- fills never exceed displayed size, and every fill is at the quoted price
- no order is filled twice
- after the kill switch, |inventory| is non-increasing
- the same seed gives an identical run

Tested on all regimes (including mid-run switching), zero vol, 200-tick jumps, 100% informed flow, one-sided flow, no flow, 10 random markets, and NaN/∞/non-positive input.

## 6. Empirical Benchmarks & Performance Metrics

**Setup:**
- 12 unseen seeds × 10k ticks per regime.
- Each seed scales the market parameters by U(0.7, 1.3).
- Differences are paired by seed, with 95% bootstrap CIs.
- PnL is in ticks. Sharpe is per 100 ticks.

| regime | agent PnL | baseline PnL | diff [95% CI] | agent / baseline max DD |
|---|---|---|---|---|
| calm | 31,634 | 29,579 | 2,055 [1,034, 2,933] | 84 / 675 |
| trending | 30,463 | 6,910 | 23,553 [19,215, 28,673] | 100 / 10,396 |
| toxic | 25,395 | 4,521 | 20,874 [18,713, 23,325] | 109 / 11,225 |
| jumpy | 26,673 | 25,333 | 1,340 [−2,804, 5,406] | 1,034 / 4,601 |
| switching | 26,709 | 21,324 | 5,384 [3,873, 6,832] | 724 / 2,705 |

- **Sharpe:** 2.2–6.3 for the agent vs 0.2–2.0 for the baseline.
- **Head-to-head:** the agent beats the baseline on every seed and takes 71–80% of volume. Agent vs agent splits 50/50, a fairness check on the simulator.
- **Ablations:**
  - Inventory skew is worth +16,974 [15,682, 18,584] in toxic markets.
  - The flow lean is worth +1,482 [1,331, 1,621] in toxic markets.
  - The jump guard is statistically neutral, because quotes refresh every tick here.
- **Latency:** `quote()` p50 7.2 µs, p99 9.7 µs, p99.9 31.7 µs.
- **Throughput:** 50–75k ticks/s on one core; the 4.2M-tick benchmark takes 13 s on 16 cores.

## 7. Trade-Off Analysis & Scalability Limits

- **Simplicity over raw speed:** the tick loop is pure Python.
- **Inventory skew vs PnL:** γ trades a little calm-market PnL for 5–100× lower drawdown.
- **Jump guard kept as cheap insurance:** real feeds lag and jumps cluster, which the simulator doesn't model.
- **At 10× load:** the bottlenecks are per-trader RNG calls and Python matching. Vectorise arrivals, move matching to numba or Rust, and shard by instrument. Agent state is a few floats, so it scales horizontally.
- **Not modelled:** queue position, latency, multi-level books, hedging.

## 8. AI Assistance Audit Log

- **Tools:** Claude Code (Claude Opus) for code generation, review and benchmarking. I chose the problem and constraints, reviewed results and approved every change.
- **Flawed logic:** the first simulator gave our agent every tied price, inflating PnL. A criteria audit I ran caught it; ties are now split randomly. Under fair ties, the generated markout-based widening lost PnL everywhere in ablation, so I removed it.

