"""A SQLite store for the conformance suite."""

from __future__ import annotations

from contextlib import closing
import sqlite3
from typing import TYPE_CHECKING

from store_contract import Subject
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    from pathlib import Path

    from terminology_semantic_index.store import RecordId


def sqlite_subject(directory: Path) -> Subject:
    """Two new collections, each a file in a directory of its own that does not exist yet."""
    first, second = (directory / name / 'index.sqlite3' for name in ('first', 'second'))

    def lose_word_index() -> None:
        with closing(sqlite3.connect(first)) as conn, conn:
            for (build,) in conn.execute('SELECT build FROM builds').fetchall():
                _ = conn.execute(f'DROP TABLE fts_{build}')

    def lose_record(build: str, record: RecordId) -> None:
        with closing(sqlite3.connect(first)) as conn, conn:
            _ = conn.execute('DELETE FROM records WHERE build = ? AND key = ? AND source = ?', (build, *record))

    # Each read is one transaction, so a removal cannot come between two parts of it.
    return Subject(
        open=lambda: SqliteStore(first),
        other=lambda: SqliteStore(second),
        tells_abandoned=True,
        fail_next_write=lose_word_index,
        lose_record=lose_record,
    )
