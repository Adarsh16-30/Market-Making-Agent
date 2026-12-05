# Adversarial Market-Making Agent

A market maker that quotes a single instrument against a mix of uninformed, informed and latency-arbitrage traders, and optionally against a competing market maker. It tries to earn the spread without getting run over by toxic flow. The repo includes a seeded market simulator, the agent, a naive fixed-spread baseline, and tests for the invariants the agent must never break.

## Run

```
docker build -t mm . ; docker run --rm mm
```

This builds the image, runs the full test suite, then runs the benchmark: 5 market regimes × 12 unseen seeds × 10k ticks, covering agent vs baseline, ablations and head-to-head matches. It takes about 15 s on a modern multi-core machine and well under 3 minutes on a single core.

Without Docker (Python 3.11+):

```
pip install -r requirements.txt
python -m pytest -q
python -m src.run            # optional args: seeds ticks, e.g. python -m src.run 50 20000
```

## Layout

```
src/sim.py     market: fair value path, trader population, matching across makers, accounting
src/agent.py   MarketMaker, Baseline, input guard and the shared risk limiter
src/run.py     benchmark: per-regime stats, paired CIs, ablations, head-to-head, latency
tests/         invariant tests (fuzzed markets, edge cases, rivals) and agent behaviour tests
```

## How a tick works

```
fair value v[t] ─► background quote (rest of market) ─► mid ─┐
                                                              ▼
          agent.quote(State)   [rival.quote(State)]   ◄── mid, own inventory/cash, last tick's net flow
                                                              │
fair value moves to v[t+1] (diffusion + drift + jumps)        │
                                                              ▼
traders arrive in random order and take the best price across both makers and the
background; equal prices are split at random, so nobody gets free priority
  noise     random side
  informed  knows v[t+1+h]; trades only if a price is wrong
  arb       hits any maker quote that is now through the fair value
                                                              │
fills ─► on_fill ─► cash / inventory per maker, in integer ticks
```

Every run is a pure function of its seed, so results replay exactly. Regime parameters can be constants or per-tick arrays. The `switching` regime cycles calm → toxic → jumpy → trending every 1,000 ticks to test how fast the agent adapts. The informed look-ahead can't change mid-run, so its toxic phase is milder than the standalone toxic regime.

The simulator acts as the exchange. A quote that isn't integer, positive and uncrossed, or that has a negative size, rests nothing, so a broken opponent can't corrupt fills.

## The agent

1. **Input guard:** a non-finite or non-positive mid, or a non-finite flow, pulls both quotes and leaves the internal state untouched.
2. **Reservation price** (Avellaneda–Stoikov) plus a flow lean: `r = mid − q·γ·σ²·τ + β·I·σ`. `I` is the EWMA of net aggressor flow divided by the EWMA of its absolute value. Informed traders show up as one-sided flow, so leaning with it is the main defence against them.
3. **Spread:** the A–S half-spread `½γσ²τ + ln(1 + γ/κ)/γ`, with a floor of one tick.
4. **Volatility:** an EWMA of squared mid changes. Updates are clipped at (4σ)², so one jump doesn't distort it.
5. **Jump guard:** a move larger than 4σ pulls quotes for a few ticks.
6. **Risk limiter** (always applied last): sizes are clipped so no fill can take |inventory| past the cap, and quotes are kept integer, positive and uncrossed.
7. **Kill switch:** once drawdown from peak passes the limit, the agent only quotes the side that reduces inventory, and stops when flat.

All parameters are expressed relative to measured volatility or the agent's own limits. Nothing is keyed to a regime.

## Tests

`tests/test_invariants.py` covers every regime, five edge cases (zero vol, 200-tick jumps, 100% informed flow, one-sided flow, no flow) and 10 randomly generated markets. Each runs alone and with a rival (another agent or the baseline), and every check applies to both makers:

- |inventory| ≤ cap on every tick
- quotes are integer, positive and uncrossed
- cash and inventory equal an exact replay of the fill log, tick by tick
- no fill is larger than displayed size, and every fill is at the quoted price
- no order is filled twice: total maker fills on a side never exceed aggressor volume on that side
- after the kill switch trips, |inventory| never grows and only one side is quoted
- the same seed gives an identical run

`tests/test_agent.py` checks behaviour:

- inventory skew
- flow skew
- the jump guard
- recovery from bad input
- beating the baseline alone and head-to-head
- lower drawdown than the baseline in every regime
