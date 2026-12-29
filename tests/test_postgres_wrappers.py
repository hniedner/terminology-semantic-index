"""The PostgreSQL store with connections that something else than a driver or psycopg_pool lends.

Those of DBUtils and SQLAlchemy are refused. A wrapper that sends a statement again, on another connection, is not
known: the new connection has neither the role nor the time limit of the store. That part needs a server, see
``postgres_subject``. What a statement ran with is written down by the server, see ``Watch``.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override
from urllib.parse import urlsplit

from dbutils import simple_pooled_db  # pyright: ignore[reportMissingTypeStubs] - it has none
from dbutils import steady_db  # pyright: ignore[reportMissingTypeStubs] - it has none
from dbutils.persistent_db import PersistentDB  # pyright: ignore[reportMissingTypeStubs] - it has none
from dbutils.pooled_db import PooledDB  # pyright: ignore[reportMissingTypeStubs] - it has none
from dbutils.steady_db import SteadyDBConnection  # pyright: ignore[reportMissingTypeStubs] - it has none
import psycopg
import pytest
import sqlalchemy
from sqlalchemy.pool import NullPool
from sqlalchemy.pool import QueuePool
from sqlalchemy.pool import StaticPool

from postgres_client import OWNER
from postgres_client import connect
from restarting import SOON
from store_contract import ALL
from store_contract import BUILD
from store_contract import OTHER_BUILD
from store_contract import SAMPLE
from store_contract import layout
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.postgres_store import PostgresStore
from test_postgres_role import Collection
from test_postgres_role import filled
from test_postgres_role import made
from test_postgres_role import quoted
from test_postgres_role import roles
from test_postgres_statements import DatabaseError
from test_postgres_statements import Pretended
from test_postgres_statements import server as server_that_answers

if TYPE_CHECKING:
    from postgres_subject import Server

__all__ = ['filled', 'made', 'roles']  # the fixtures

type Lend = Callable[[], Any]

# In seconds, of the statement that sleeps. Long enough for those before it on a busy computer.
LIMIT = 1


@dataclass(frozen=True)
class Watch:
    """Lets the server write down the role and the time limit of each statement on one table.

    Over a session of its own, so that it stays whatever becomes of the statement, and works in a transaction that only
    reads. The first statement then sleeps, until the limit ends it or its session is ended. Each later one goes on.
    """

    made: Server
    schema: str

    @classmethod
    def of(cls, made: Server, role: str) -> Watch:
        watch = cls(made, made.schema())
        with closing(connect(made.address)) as connection:
            cursor = connection.cursor()
            cursor.execute('SELECT pg_advisory_xact_lock(2)')  # as for the extension in `postgres_subject`
            cursor.execute('CREATE EXTENSION IF NOT EXISTS dblink SCHEMA public')
            connection.commit()
        parts = urlsplit(made.address)
        itself = f'dbname={parts.path[1:]} user={parts.username} password={parts.password}'
        for statement in (
            'CREATE SCHEMA {0}',
            'CREATE TABLE {0}.seen (number serial, role text, statement_timeout text)',
            # With the rights of the login, which may connect.
            'CREATE FUNCTION {0}.note(text, text) RETURNS integer LANGUAGE sql SECURITY DEFINER AS '
            "$$ SELECT number FROM public.dblink('{1}', format("
            "'INSERT INTO {0}.seen (role, statement_timeout) VALUES (%L, %L) RETURNING number', $1, $2"
            ')) AS noted(number integer) $$',
            'CREATE FUNCTION {0}.look() RETURNS boolean LANGUAGE plpgsql AS $$ BEGIN '
            "IF {0}.note(current_user, current_setting('statement_timeout')) = 1 THEN PERFORM pg_sleep({2}); END IF; "
            'RETURN true; END $$',
            'CREATE FUNCTION {0}.before() RETURNS trigger LANGUAGE plpgsql AS '
            '$$ BEGIN PERFORM {0}.look(); RETURN NULL; END $$',
            'GRANT USAGE ON SCHEMA {0} TO {3}',
        ):
            _ = made.execute(statement.format(watch.schema, itself, SOON, quoted(role)))
        return watch

    def reads(self, schema: str, build: str, role: str) -> None:
        """A view in the place of the table with the records of a build."""
        _ = self.made.execute(f'ALTER TABLE {schema}.records_{build} RENAME TO kept')
        _ = self.made.execute(
            f'CREATE VIEW {schema}.records_{build} AS SELECT * FROM {schema}.kept WHERE (SELECT {self.schema}.look())'  # noqa: S608
        )
        _ = self.made.execute(f'ALTER VIEW {schema}.records_{build} OWNER TO {quoted(role)}')

    def reads_no_more(self, schema: str, build: str) -> None:
        """Some searches need the primary key of the table, which the view does not have."""
        _ = self.made.execute(f'DROP VIEW {schema}.records_{build}')
        _ = self.made.execute(f'ALTER TABLE {schema}.kept RENAME TO records_{build}')

    def writes(self, table: str) -> None:
        _ = self.made.execute(
            f'CREATE TRIGGER watched BEFORE INSERT OR UPDATE ON {table} EXECUTE FUNCTION {self.schema}.before()'
        )

    @property
    def rights(self) -> list[tuple[str, str]]:
        """The role and the limit with which each statement ran."""
        return self.made.execute(f'SELECT role, statement_timeout FROM {self.schema}.seen ORDER BY number')  # noqa: S608

    def end_the_sleeping_session(self, name: str) -> None:
        sleeping = "SELECT pid FROM pg_stat_activity WHERE application_name = %s AND wait_event = 'PgSleep'"
        end = time.monotonic() + SOON
        while not (found := self.made.execute(sleeping, (name,))):
            assert time.monotonic() < end, 'no statement sleeps'
        [(number,)] = found
        self.made.end(number)


def rows(made: Server, schema: str) -> dict[str, list[Any]]:
    """What another session sees, without the table of the builds: a write marks its build there before it begins."""
    tables = made.execute(
        "SELECT tablename FROM pg_tables WHERE schemaname = %s AND tablename <> 'builds' ORDER BY 1", (schema,)
    )
    return {
        table: made.execute(f'SELECT stored::text FROM {schema}.{table} stored ORDER BY 1')  # noqa: S608
        for (table,) in tables
    }


# Connections of the pools that are refused. Needs no server.


def module(new: Lend) -> Any:
    """As a module of a driver, for connections in which DBUtils does not find one."""
    errors = dict.fromkeys(('OperationalError', 'InterfaceError', 'InternalError'), DatabaseError)
    return SimpleNamespace(connect=new, threadsafety=2, **errors)


def engine(new: Lend) -> sqlalchemy.Engine:
    return sqlalchemy.create_engine('postgresql+psycopg://', creator=new, _initialize=False)


class Proxy:
    """As tracing libraries put it around a connection: all of it is passed on, and its class too, but not to `type`."""

    def __init__(self, connection: Any) -> None:
        self._proxied = connection

    @property
    @override
    def __class__(self) -> Any:  # pyright: ignore[reportIncompatibleMethodOverride] - only read
        return self._proxied.__class__

    def __getattr__(self, name: str) -> Any:
        return getattr(self._proxied, name)


class PassesOnAttributes:
    """A simpler wrapper, which does not tell the class."""

    def __init__(self, connection: Any) -> None:
        self._inside = connection

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inside, name)


class Later(Pretended):
    """What a later version of DBUtils could lend."""

    __module__ = 'dbutils.another'


class Derived(SteadyDBConnection):
    """Of an application."""


REFUSED: dict[str, tuple[str, Callable[[Lend], Any]]] = {
    'pooled': ('DBUtils', lambda new: PooledDB(module(new), maxshared=0).connection()),
    'pooled-shared': ('DBUtils', lambda new: PooledDB(module(new), maxshared=2, maxconnections=2).connection()),
    'persistent': ('DBUtils', lambda new: PersistentDB(module(new)).connection()),
    'persistent-closeable': ('DBUtils', lambda new: PersistentDB(module(new), closeable=True).connection()),
    'steady': ('DBUtils', lambda new: steady_db.connect(module(new))),
    'simple': ('DBUtils', lambda new: simple_pooled_db.PooledDB(module(new), 1).connection()),
    'derived': ('DBUtils', lambda new: Derived(module(new))),
    'later': ('DBUtils', lambda new: Later(new().answers)),
    'proxy-dbutils': ('DBUtils', lambda new: Proxy(PooledDB(module(new), maxshared=0).connection())),
    'raw-connection': ('SQLAlchemy', lambda new: engine(new).raw_connection()),
    'engine-connect': ('SQLAlchemy', lambda new: engine(new).connect()),
    'queue-pool': ('SQLAlchemy', lambda new: QueuePool(new).connect()),
    'null-pool': ('SQLAlchemy', lambda new: NullPool(new).connect()),
    'static-pool': ('SQLAlchemy', lambda new: StaticPool(new).connect()),
    'proxy-sqlalchemy': ('SQLAlchemy', lambda new: Proxy(QueuePool(new).connect())),
    'wrapped-sqlalchemy': ('SQLAlchemy', lambda new: PassesOnAttributes(QueuePool(new).connect())),
}


@pytest.mark.parametrize('kind', REFUSED)
def test_a_connection_of_a_refused_pool_is_told_the_way_out_before_any_statement(kind: str) -> None:
    pool, lend = REFUSED[kind]
    inside = server_that_answers()

    with pytest.raises(IndexStorageError, match=f'does not work with a connection that {pool} lends') as refused:
        _ = PostgresStore(lambda: lend(lambda: inside), 'terms', role=OWNER).read_catalog()

    assert (type(refused.value), refused.value.code, inside.sent) == (IndexStorageError, 'storage', [])
    for advice in ('`psycopg.connect(address)`', '`ConnectionPool`', '`close_returns=True`'):
        assert advice in str(refused.value)


def test_a_refused_connection_goes_back_to_its_pool() -> None:
    """Or else the application would lose its places."""
    pool = QueuePool(cast('Any', server_that_answers), pool_size=1, max_overflow=0, timeout=0)
    store = PostgresStore(pool.connect, 'terms', role=OWNER)

    for _ in range(3):
        with pytest.raises(IndexStorageError, match='SQLAlchemy lends'):
            _ = store.read_catalog()

    assert pool.checkedout() == 0


@pytest.mark.parametrize('name', ['dbutils', 'sqlalchemy', 'application.dbutils', 'application.sqlalchemy.helpers'])
def test_a_connection_of_an_application_s_own_file_is_not_taken_for_one_of_a_pool(name: str) -> None:
    kind = type('Own', (Pretended,), {'__module__': name})

    assert PostgresStore(lambda: kind(server_that_answers().answers), 'terms', role=OWNER).read_catalog() is not None


# Another wrapper that sends a statement again. The store cannot know it, so the statement runs, but nothing is kept.


class Repeating:
    """Goes on with another connection after an error that can mean a lost one."""

    def __init__(self, new: Lend) -> None:
        self._new = new
        self.connection = new()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.connection, name)

    def cursor(self) -> Any:
        return RepeatingCursor(self)

    def replace(self) -> None:
        self.connection.close()
        self.connection = self._new()


class RepeatingCursor:
    def __init__(self, connection: Repeating) -> None:
        self._connection = connection
        self._cursor = connection.connection.cursor()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)

    def execute(self, query: str, values: Any = ()) -> None:
        try:
            self._cursor.execute(query, values)
        except psycopg.OperationalError:
            self._connection.replace()
            self._cursor = self._connection.connection.cursor()
            self._cursor.execute(query, values)


def repeating(made: Server, collection: Collection) -> PostgresStore:
    def lend() -> Any:
        return Repeating(lambda: psycopg.connect(made.address))

    return PostgresStore(lend, collection.schema, role=collection.builder, statement_timeout=LIMIT)


READING: dict[str, Callable[[PostgresStore], Iterable[object]]] = {
    'total': lambda store: [store.total(BUILD, None, None, ALL)],
    'embedded': lambda store: store.embedded(BUILD),
}


@pytest.mark.parametrize('read', READING)
def test_what_another_wrapper_read_again_with_other_rights_is_no_answer(
    made: Server, filled: Collection, read: str
) -> None:
    watch = Watch.of(made, filled.builder)
    watch.reads(filled.schema, BUILD, filled.builder)
    given: list[object] = []

    with pytest.raises(IndexStorageError):
        given.extend(READING[read](repeating(made, filled)))

    assert watch.rights[:2] == [(filled.builder, '1s'), (OWNER, '0')], 'the wrapper has not sent it again'
    assert given == []


@pytest.mark.parametrize('change', ['activation', 'write'])
def test_what_another_wrapper_wrote_again_with_other_rights_is_not_kept(
    made: Server, filled: Collection, change: str
) -> None:
    right = PostgresStore(made.connect, filled.schema, role=filled.builder)
    right.create(OTHER_BUILD, layout())
    version = right.catalog_version()
    before = rows(made, filled.schema)
    watch = Watch.of(made, filled.builder)
    table, work = {
        'activation': ('catalog', lambda store: store.replace_catalog('another', version)),
        'write': (f'records_{OTHER_BUILD}', lambda store: store.write(OTHER_BUILD, SAMPLE)),
    }[change]
    watch.writes(f'{filled.schema}.{table}')

    with pytest.raises(IndexStorageError):
        _ = work(repeating(made, filled))

    assert watch.rights == [(filled.builder, '1s'), (OWNER, '0')], 'the wrapper has not sent it again'
    assert rows(made, filled.schema) == before
