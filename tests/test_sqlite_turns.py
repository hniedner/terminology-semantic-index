"""Threads that take rows of SQLite at once: one after the other, and no one waits for a caller or for ever."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import threading
import time
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import pytest

from store_contract import ALL
from store_contract import BUILD
from store_contract import built
from store_contract import cell
from store_contract import record
from store_contract import rid
from store_contract import table
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.sqlite_turns import blocks
from terminology_semantic_index.sqlite_turns import rows_of

if TYPE_CHECKING:
    from pathlib import Path

PATIENCE = 20


class Rows:
    """As a cursor: gives its blocks one by one, and calls ``meanwhile`` while it takes one."""

    def __init__(self, given: list[Any], meanwhile: Any = lambda: None) -> None:
        self._given = given
        self._meanwhile = meanwhile

    def fetchmany(self, _size: int) -> list[Any]:
        self._meanwhile()
        block = self._given.pop(0) if self._given else []
        if isinstance(block, Exception):
            raise block
        return block


def taken(rows: Rows) -> list[Any]:
    return list(rows_of(cast('Any', rows)))


def test_two_threads_never_take_rows_at_the_same_time() -> None:
    inside = list[int]()
    seen = list[int]()

    def meanwhile() -> None:
        inside.append(1)
        seen.append(len(inside))
        time.sleep(0.002)
        _ = inside.pop()

    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(lambda _: taken(Rows([[(1,)], [(2,)], [(3,)]], meanwhile)), range(8)))

    assert answers == [[(1,), (2,), (3,)]] * 8
    assert set(seen) == {1} and len(seen) == 32


def test_a_reader_that_stops_or_pauses_or_fails_holds_up_no_other_thread() -> None:
    paused = blocks(cast('Any', Rows([[(1,)], [(2,)]])))
    assert next(paused) == [(1,)]
    with pytest.raises(ValueError, match='broken'):
        _ = taken(Rows([[(1,)], ValueError('broken')]))

    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(taken, Rows([[(3,)]])).result(PATIENCE) == [(3,)]


def test_a_search_inside_of_a_search_in_one_thread_is_answered() -> None:
    """As a signal starts one: its function runs in the thread that is taking rows."""
    inner = list[Any]()

    with ThreadPoolExecutor(1) as pool:
        outer = pool.submit(taken, Rows([[(1,)]], lambda: inner.append(taken(Rows([[(2,)]])))))
        assert outer.result(PATIENCE) == [(1,)]

    assert inner == [[(2,)], [(2,)]]


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='this system has no fork')
@pytest.mark.filterwarnings('ignore:.*multi-threaded, use of fork:DeprecationWarning')
def test_a_process_that_was_forked_while_a_thread_took_rows_can_search() -> None:
    took, go_on = threading.Event(), threading.Event()

    def meanwhile() -> None:
        took.set()
        assert go_on.wait(PATIENCE)

    with ThreadPoolExecutor(1) as pool:
        other = pool.submit(taken, Rows([], meanwhile))
        assert took.wait(PATIENCE)
        child = os.fork()
        if not child:  # nothing of the test may run on in the child
            found = list[Any]()
            search = threading.Thread(target=lambda: found.extend(taken(Rows([[(1,)]]))), daemon=True)
            search.start()
            search.join(5)
            os._exit(int(found != [(1,)]))
        _, status = os.waitpid(child, 0)
        go_on.set()
        assert other.result(PATIENCE) == []

    assert os.waitstatus_to_exitcode(status) == 0


@pytest.fixture
def store(tmp_path: Path) -> SqliteStore:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, [record(f'K{at:04}', cell('alpha beta'), cell(f'w{at}')) for at in range(5000)])
    return store


def test_an_unfinished_search_by_words_holds_up_no_other_one(store: SqliteStore) -> None:
    unfinished = store.words(BUILD, ['alpha'], ALL)
    first, *_ = next(unfinished)
    assert first.source == rid('K0000').source

    with ThreadPoolExecutor(1) as pool:
        assert len(pool.submit(lambda: list(store.words(BUILD, ['alpha'], ALL))).result(PATIENCE)) == 5000
        assert len(pool.submit(table, store, ['alpha']).result(PATIENCE)) == 10_000

    assert len(list(unfinished)) == 4999


def test_searches_at_once_take_about_as_long_as_one_after_the_other(store: SqliteStore) -> None:
    """They took 13 times as long with 8 threads. The best of three tries, because a runner can be busy."""

    def search(_: int) -> object:
        return len(list(store.words(BUILD, ['alpha'], ALL))), len(table(store, ['alpha']))

    def seconds(threads: int) -> float:
        with ThreadPoolExecutor(threads) as pool:
            start = time.perf_counter()
            assert set(pool.map(search, range(8))) == {(5000, 10_000)}
            return time.perf_counter() - start

    one, eight = (min(seconds(threads) for _ in range(3)) for threads in (1, 8))
    assert eight < 5 * one, (one, eight)
