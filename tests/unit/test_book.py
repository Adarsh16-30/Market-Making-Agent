import numpy as np

from mm.exchange.book import Book
from mm.types import Fill, Quote


def test_apply_fill_accounting():
    book = Book(value=np.zeros(3))
    assert book.apply_fill(0, 1, 100, 3) == Fill(0, 1, 100, 3)
    book.apply_fill(1, -1, 103, 1)
    assert book.inv == 2
    assert book.cash == -197
    assert book.fills == [(0, 1, 100, 3), (1, -1, 103, 1)]


def test_close_tick_marks_to_market():
    book = Book(value=np.zeros(3))
    book.apply_fill(0, 1, 100, 3)
    book.apply_fill(0, -1, 103, 1)
    q = Quote(99, 101, 5, 5)
    book.close_tick(q, 101.5)
    assert book.quotes == [q]
    assert book.inventory == [2]
    assert book.equity == [-197 + 2 * 101.5]
