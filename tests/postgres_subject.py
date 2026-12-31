"""A PostgreSQL store for the conformance suite, on the server that ``TSI_TEST_POSTGRES`` names.

The variable holds ``postgresql://user:password@host:port/database`` for a superuser of a server that is there for
tests. The password should be no ordinary word, because the suite looks for it in messages. Each test makes schemas of
its own and drops them.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from dataclasses import field
import functools
import gc
import os
from typing import TYPE_CHECKING
from typing import Any
from urllib.parse import unquote
from urllib.parse import urlsplit
import uuid

import pg8000.dbapi  # pyright: ignore[reportMissingTypeStubs] - it has none
import pytest

from postgres_client import OWNER
from postgres_client import connect
from store_contract import Subject
from terminology_semantic_index.postgres_store import PostgresStore

if TYPE_CHECKING:
    from terminology_semantic_index.store import RecordId

VARIABLE = 'TSI_TEST_POSTGRES'
# A command that restarts this server, such as `podman restart tsi-test-pg`.
RESTART = 'TSI_TEST_POSTGRES_RESTART'


def server() -> str:
    """The address of the test server, or a skipped test. In CI a missing server fails instead."""
    address = os.environ.get(VARIABLE)
    if address:
        _add_extension(address)
        return address
    if os.environ.get('CI'):
        pytest.fail(f'{VARIABLE} names no PostgreSQL server, and CI must test one')
    pytest.skip(f'{VARIABLE} names no PostgreSQL server')


@functools.cache
def _add_extension(address: str) -> None:
    with closing(connect(address)) as connection:
        cursor = connection.cursor()
        # Several processes run tests, and `IF NOT EXISTS` alone can fail for two at the same moment.
        cursor.execute('SELECT pg_advisory_xact_lock(1)')
        cursor.execute('CREATE EXTENSION IF NOT EXISTS vector')
        connection.commit()


def is_there(address: str) -> bool:
    try:
        connect(address).close()
    except (pg8000.dbapi.Error, OSError):
        return False
    return True


def process(connection: Any) -> int:
    """The number of the server process of this connection."""
    cursor = connection.cursor()
    cursor.execute('SELECT pg_backend_pid()')
    return cursor.fetchone()[0]


class WatchedCursor:
    """A cursor that reports each statement before it runs."""

    def __init__(self, cursor: Any, before: Callable[[str], None]) -> None:
        self._cursor = cursor
        self._before = before

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)

    def execute(self, query: str, values: Any = ()) -> None:
        self._before(query)
        self._cursor.execute(query, values)


class WatchedConnection:
    def __init__(self, connection: Any, before: Callable[[str], None]) -> None:
        self._connection = connection
        self._before = before

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)

    def cursor(self) -> Any:
        return WatchedCursor(self._connection.cursor(), self._before)


@dataclass
class Server:
    """Connections to the test server.

    ``before`` runs before each statement of the store, with the server process of its connection, until it sets itself
    None.
    """

    address: str
    before: Callable[[int, str], None] | None = None
    schemas: list[str] = field(default_factory=list[str])

    def connect(self) -> Any:
        connection = connect(self.address)
        if self.before is None:
            return connection
        number = process(connection)
        connection.rollback()  # the store takes no connection in a transaction

        def before(query: str) -> None:
            if self.before is not None:
                self.before(number, query)

        return WatchedConnection(connection, before)

    def schema(self) -> str:
        """A new name. The store makes the schema."""
        self.schemas.append(f'tsi_test_{uuid.uuid4().hex}')
        return self.schemas[-1]

    def execute(self, statement: str, values: tuple[object, ...] = ()) -> list[Any]:
        """One statement of an operator, outside of the store. It fails if a lock that a test left stops it for long."""
        with closing(connect(self.address, lock_timeout='60s')) as connection:
            connection.autocommit = True
            cursor = connection.cursor()
            cursor.execute(statement, values)
            return list(map(tuple, cursor.fetchall())) if cursor.description else []

    def end(self, number: int) -> None:
        """End a server process, and return when it is gone."""
        assert self.execute('SELECT pg_terminate_backend(%s, 10000)', (number,)) == [(True,)]

    def close(self) -> None:
        # An interrupt just before a connection is closed can leave it open, with its locks, in a cycle of its error.
        _ = gc.collect()
        for schema in self.schemas:
            _ = self.execute(f'DROP SCHEMA IF EXISTS {schema} CASCADE')

    def fail_next_write(self) -> None:
        """The server ends the session of the next writer when it is about to store the vectors."""

        def end(number: int, query: str) -> None:
            if query.startswith('INSERT') and '.vectors_' in query:
                self.before = None
                self.end(number)

        self.before = end

    def during_next_read(self, action: Callable[[], None]) -> None:
        """Before the lock of the next reader. It has no lock yet, so a removal does not wait for it."""

        def act(_: int, query: str) -> None:
            if query.startswith('LOCK'):
                self.before = None
                action()

        self.before = act


def postgres_subject() -> Subject:
    """Two new collections, each a schema that does not exist yet."""
    made = Server(server())
    first, second = made.schema(), made.schema()

    def lose_record(build: str, record: RecordId) -> None:
        _ = made.execute(f'DELETE FROM {first}.records_{build} WHERE key = %s AND source = %s', tuple(record))  # noqa: S608

    return Subject(
        open=lambda: PostgresStore(made.connect, first, role=OWNER),
        other=lambda: PostgresStore(made.connect, second, role=OWNER),
        tells_abandoned=False,
        narrows=True,
        secrets=(unquote(urlsplit(made.address).password or ''),),
        fail_next_write=made.fail_next_write,
        lose_record=lose_record,
        during_next_read=made.during_next_read,
        close=made.close,
    )
