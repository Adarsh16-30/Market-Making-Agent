from dataclasses import dataclass

import numpy as np

from mm.exchange.book import Book


@dataclass(frozen=True)
class RunMetrics:
    pnl: float          # final equity, ticks, marked at fair value
    sharpe: float       # mean / std of 100-tick PnL blocks
    drawdown: float     # worst peak-to-trough fall in equity
    markout: float      # fair value `horizon` ticks after each fill vs fill price, per share
    volume: int
    max_inv: int


def summarise(book: Book, horizon: int) -> RunMetrics:
    eq = np.array(book.equity)
    blocks = np.diff(eq[99::100], prepend=0.0)
    std = blocks.std() if len(blocks) else 0.0
    v = book.value
    qty = sum(f.qty for f in book.fills)
    return RunMetrics(
        pnl=float(eq[-1]) if len(eq) else 0.0,
        sharpe=float(blocks.mean() / std) if std else 0.0,
        drawdown=float(np.max(np.maximum.accumulate(eq) - eq)) if len(eq) else 0.0,
        markout=float(sum(side * (v[t + 1 + horizon] - price) * n for t, side, price, n in book.fills) / max(qty, 1)),
        volume=qty,
        max_inv=max(map(abs, book.inventory), default=0),
    )
