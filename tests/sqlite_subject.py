"""A SQLite store for the conformance suite."""

from __future__ import annotations

from contextlib import closing
from functools import partial
import sqlite3
from typing import TYPE_CHECKING
from typing import Any
from typing import override

from store_contract import Subject
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from terminology_semantic_index.store import RecordId


CONNECT = sqlite3.connect


def restore() -> None:
    sqlite3.connect = CONNECT


def during_next_read(action: Callable[[], None]) -> None:
    class Interrupted(sqlite3.Connection):
        """Runs the action once a read has found its build, before it reads the rows."""

        @override
        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            found = super().execute(sql, parameters)
            if sql.startswith('SELECT id FROM builds'):
                restore()
                action()
            return found

    sqlite3.connect = partial(CONNECT, factory=Interrupted)


def sqlite_subject(directory: Path) -> Subject:
    """Two new collections, each a file in a directory of its own that does not exist yet."""
    first, second = (directory / name / 'index.sqlite3' for name in ('first', 'second'))

    def lose_word_index() -> None:
        with closing(sqlite3.connect(first)) as conn, conn:
            for (build,) in conn.execute('SELECT name FROM builds').fetchall():
                _ = conn.execute(f'DROP TABLE fts_{build}')

    def lose_record(build: str, record: RecordId) -> None:
        with closing(sqlite3.connect(first)) as conn, conn:
            _ = conn.execute(
                'DELETE FROM records WHERE build = (SELECT id FROM builds WHERE name = ?) AND key = ? AND source = ?',
                (build, *record),
            )

    return Subject(
        open=lambda: SqliteStore(first),
        other=lambda: SqliteStore(second),
        tells_abandoned=True,
        fail_next_write=lose_word_index,
        lose_record=lose_record,
        during_next_read=during_next_read,
        close=restore,
    )
