import numpy as np

from mm.backtest.metrics import summarise
from mm.exchange import Book


def test_summarise_steady_book():
    book = Book(value=np.full(300, 100.0))
    book.equity = [float(i + 1) for i in range(200)]
    book.inventory = [0, 3, -4] + [0] * 197
    m = summarise(book, horizon=10)
    assert m.pnl == 200
    assert m.drawdown == 0
    assert m.sharpe == 0.0  # flat 100-tick blocks have no variance
    assert m.max_inv == 4
    assert m.volume == 0 and m.markout == 0


def test_markout_and_drawdown():
    value = np.full(50, 100.0)
    value[12:] = 104.0
    book = Book(value=value)
    book.apply_fill(1, 1, 101, 2)   # bought at 101, worth 104 eleven ticks later: +3 per share
    book.apply_fill(1, -1, 99, 2)   # sold at 99, worth 104: -5 per share
    book.equity = [0.0, 10.0, 4.0, 7.0]
    book.inventory = [0, 0, 0, 0]
    m = summarise(book, horizon=10)
    assert m.volume == 4
    assert m.markout == (3 * 2 - 5 * 2) / 4
    assert m.drawdown == 6
