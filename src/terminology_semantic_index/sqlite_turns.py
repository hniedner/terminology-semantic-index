"""The rows of a query of SQLite, for one thread at a time.

SQLite gives up the lock of Python for each row. If several threads take rows at once, they hand that lock to each other
all the time, and eight searches at once take many times as long as one after the other.
"""

from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING
from typing import cast
from typing import final

if TYPE_CHECKING:
    from collections.abc import Iterator
    import sqlite3

__all__ = ['blocks', 'rows_of']

BLOCK = 2048


@final
class _Turn:
    """A lock for the process. One thread can take it twice, because a signal can start a search in a search."""

    def __init__(self) -> None:
        self.lock = threading.RLock()

    def renew(self) -> None:
        """In a forked child: the thread that held the lock does not exist there, so nobody would give it back."""
        self.lock = threading.RLock()


_TURN = _Turn()
if hasattr(os, 'register_at_fork'):  # not on Windows
    os.register_at_fork(after_in_child=_TURN.renew)


def blocks(rows: sqlite3.Cursor, size: int = BLOCK) -> Iterator[list[tuple[object, ...]]]:
    """The rows in lists of at most ``size``. No other thread takes rows meanwhile, but nobody waits for the caller."""
    while True:
        with _TURN.lock:
            block = cast('list[tuple[object, ...]]', rows.fetchmany(size))
        if not block:
            return
        yield block


def rows_of(rows: sqlite3.Cursor) -> Iterator[tuple[object, ...]]:
    for block in blocks(rows):
        yield from block
