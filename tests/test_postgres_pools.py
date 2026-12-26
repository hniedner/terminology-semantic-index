"""The PostgreSQL store with the drivers and pools that the documentation recommends, as they are.

Each way is used in good order, and when the server closes its connections, does not answer in time or restarts. What
counts is that a service goes on without a restart of its own, and that a pool gets every place back.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from contextlib import closing
from contextlib import contextmanager
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
import time
from typing import TYPE_CHECKING
from typing import Any
from typing import override
from urllib.parse import unquote
from urllib.parse import urlsplit
import uuid

import pg8000.dbapi  # pyright: ignore[reportMissingTypeStubs] - it has none
import psycopg
import psycopg2
from psycopg_pool import ConnectionPool
import pytest
import sqlalchemy
from sqlalchemy import event

from index_subject import opened
from index_subject import records
from index_subject import served
from postgres_client import connect
from postgres_subject import RESTART
from postgres_subject import Server
from postgres_subject import is_there
from postgres_subject import server
from restarting import SOON
from restarting import answers
from restarting import failures_during
from restarting import restart
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import StoreTimeoutError
from terminology_semantic_index.postgres_store import PostgresStore
from test_postgres_statements import Pretended

if TYPE_CHECKING:
    from terminology_semantic_index.engine import SemanticIndex


@dataclass(frozen=True)
class Way:
    """How an application connects. ``places`` is the size of its pool, or 0 if each connection is a new one."""

    connect: Callable[[], Any]
    places: int
    name: str  # of its sessions, for the server
    # Whether the pool looks at a connection before it lends it, so that no call meets one that was lost before.
    looks: bool = False


def options_of(settings: dict[str, str]) -> str:
    return ' '.join(f'-c {name}={value}' for name, value in settings.items())


def driver(kind: str, address: str, name: str, settings: dict[str, str]) -> Callable[[], Any]:
    """A new connection each time, with the settings as options, as adopting.md advises."""
    if kind == 'psycopg':
        return lambda: psycopg.connect(address, application_name=name, options=options_of(settings))
    if kind == 'psycopg2':
        return lambda: psycopg2.connect(address, application_name=name, options=options_of(settings))
    parts = urlsplit(address)
    return lambda: pg8000.dbapi.connect(
        unquote(parts.username or ''),
        host=parts.hostname or '',
        port=parts.port or 5432,
        password=unquote(parts.password or ''),
        database=parts.path[1:],
        application_name=name,
        startup_params=settings,
    )


def plain(kind: str) -> Callable[..., Iterator[Way]]:
    def made(address: str, name: str, _size: int, _patience: float, settings: dict[str, str]) -> Iterator[Way]:
        yield Way(driver(kind, address, name, settings), 0, name)

    return made


def alive(pool: ConnectionPool[Any]) -> Any:
    """The example of adopting.md."""
    while True:
        connection = pool.getconn()
        try:
            ConnectionPool.check_connection(connection)
        except psycopg.OperationalError:
            pool.putconn(connection)
        except BaseException:
            pool.putconn(connection)
            raise
        else:
            return connection


def psycopg_pool(*, looks: bool) -> Callable[..., Iterator[Way]]:
    def made(address: str, name: str, size: int, patience: float, settings: dict[str, str]) -> Iterator[Way]:
        pool = ConnectionPool(
            address,
            kwargs={'application_name': name, 'options': options_of(settings)},
            min_size=size,
            max_size=size,
            timeout=patience,
            close_returns=True,
            open=True,
        )
        try:
            yield Way(partial(alive, pool) if looks else pool.getconn, size, name, looks)
        finally:
            pool.close()

    return made


def rolled_back(engine: sqlalchemy.Engine) -> Any:
    """The example of adopting.md for pg8000 with ``pool_pre_ping``."""
    connection = engine.raw_connection()
    try:
        connection.rollback()
    except BaseException:
        connection.invalidate()
        connection.close()
        raise
    return connection


def of_sqlalchemy(kind: str, *, looks: bool = False) -> Callable[..., Iterator[Way]]:
    def made(address: str, name: str, size: int, patience: float, settings: dict[str, str]) -> Iterator[Way]:
        engine = sqlalchemy.create_engine(
            f'postgresql+{kind}://',
            creator=driver(kind, address, name, settings),
            pool_size=size,
            max_overflow=0,
            pool_timeout=patience,
            pool_pre_ping=looks,
        )

        try:
            # Only this driver is in a transaction after the look.
            lend = partial(rolled_back, engine) if looks and kind == 'pg8000' else engine.raw_connection
            yield Way(lend, size, name, looks)
        finally:
            engine.dispose()

    return made


WAYS: dict[str, Callable[..., Iterator[Way]]] = {
    'psycopg': plain('psycopg'),
    'psycopg2': plain('psycopg2'),
    'pg8000': plain('pg8000'),
    'psycopg_pool': psycopg_pool(looks=False),
    'psycopg_pool-looks': psycopg_pool(looks=True),
    'sqlalchemy-psycopg': of_sqlalchemy('psycopg'),
    'sqlalchemy-psycopg2': of_sqlalchemy('psycopg2'),
    'sqlalchemy-pg8000': of_sqlalchemy('pg8000'),
    'sqlalchemy-psycopg-pre_ping': of_sqlalchemy('psycopg', looks=True),
    'sqlalchemy-psycopg2-pre_ping': of_sqlalchemy('psycopg2', looks=True),
    'sqlalchemy-pg8000-pre_ping': of_sqlalchemy('pg8000', looks=True),
}
POOLS = [name for name in WAYS if 'pool' in name or 'sqlalchemy' in name]


@pytest.fixture
def made() -> Iterator[Server]:
    some = Server(server())
    try:
        yield some
    finally:
        some.close()


@contextmanager
def way(made: Server, name: str, size: int = 2, patience: float = SOON, **settings: str) -> Iterator[Way]:
    # pgvector is in `public`, which stands for the schema of its own that adopting.md names.
    settings = {'statement_timeout': '20s', 'search_path': 'public', **settings}
    yield from WAYS[name](made.address, f'tsi_{uuid.uuid4().hex}', size, patience, settings)


@contextmanager
def lent(some: Way, count: int) -> Iterator[list[Any]]:
    """So many connections at the same time."""
    connections: list[Any] = []
    try:
        connections.extend(some.connect() for _ in range(count))
        yield connections
    finally:
        for connection in connections:
            connection.close()


def shown(connection: Any, setting: str) -> str:
    cursor = connection.cursor()
    cursor.execute(f'SHOW {setting}')
    [value] = cursor.fetchone()
    return str(value)


def test_a_connection_that_is_lost_in_connect_goes_back_also_if_its_error_is_kept() -> None:
    """As a log or an error tracker keeps it, with everything that the function held. Needs no server."""

    class Lost(Pretended):
        @override
        def rollback(self) -> None:
            raise pg8000.dbapi.InterfaceError('network error')

    engine = sqlalchemy.create_engine(
        'postgresql+pg8000://',
        creator=lambda: Lost({}),
        pool_size=2,
        max_overflow=0,
        pool_timeout=0.1,
        _initialize=False,
    )
    store, kept = PostgresStore(partial(rolled_back, engine), 'terms'), list[IndexStorageError]()

    for _ in range(4):
        with pytest.raises(IndexStorageError) as failed:
            _ = store.read_catalog()
        kept.append(failed.value)

    assert [error.code for error in kept] == ['storage'] * 4


def require_every_place(some: Way) -> None:
    """The pool lends as many connections as it has places, all alive and with their settings."""
    with lent(some, some.places or 2) as connections:
        assert len({id(getattr(one, 'driver_connection', one)) for one in connections}) == len(connections)
        assert {shown(one, 'statement_timeout') for one in connections} == {'20s'}


def failures_before(index: SemanticIndex, right: list[object], most: int) -> int:
    """How many searches fail before one succeeds. A search that succeeds is right."""
    for failed in range(most + 1):
        with suppress(IndexStorageError):
            assert answers(index) == right
            return failed
    pytest.fail(f'{most + 1} searches failed')


def recovered(index: SemanticIndex, right: list[object], some: Way) -> None:
    """Uses up what the pool still has of lost connections, and requires that no search fails after that."""
    for _ in range(some.places + 1):
        _ = failures_before(index, right, some.places)
    assert failures_before(index, right, 0) == 0


def end_sessions(made: Server, some: Way) -> None:
    ended = made.execute(
        'SELECT pg_terminate_backend(pid, 10000) FROM pg_stat_activity WHERE application_name = %s', (some.name,)
    )
    assert all(gone for (gone,) in ended)


@contextmanager
def blocked_catalog(made: Server) -> Iterator[Callable[[str], None]]:
    """Nobody else can read the catalog inside. Gives what waits until the sessions of this name wait for it."""
    with closing(connect(made.address)) as blocking:
        blocking.cursor().execute(f'LOCK TABLE {made.schemas[0]}.catalog')

        def wait(name: str) -> None:
            waiting = "SELECT count(*) FROM pg_stat_activity WHERE application_name = %s AND wait_event_type = 'Lock'"
            end = time.monotonic() + SOON
            while made.execute(waiting, (name,)) == [(0,)]:
                assert time.monotonic() < end, 'no session waits'

        yield wait


# In good order.


@pytest.mark.parametrize('name', WAYS)
def test_a_collection_lives_on_one_connection_at_a_time(made: Server, name: str) -> None:
    """Also with the smallest pool. The settings that were given as options are there in the end."""
    plain_index = opened(PostgresStore(made.connect, made.schema()))
    _ = served(plain_index)
    with way(made, name, size=1) as some:
        index = opened(PostgresStore(some.connect, made.schema()))
        first = served(index)
        second = served(index)

        assert answers(index) == answers(plain_index)
        assert [one.key for one in index.read_vectors(second.build_id)] == [
            one.key for one in plain_index.read_vectors(served(plain_index).build_id)
        ]
        assert index.rollback(second.build_id).manifest == first
        require_every_place(some)


@pytest.mark.parametrize('name', POOLS)
def test_threads_and_tasks_share_a_pool(made: Server, name: str) -> None:
    with way(made, name) as some:
        index = opened(PostgresStore(some.connect, made.schema()))
        _ = served(index)
        right = answers(index)

        async def ask() -> list[list[object]]:
            return await asyncio.gather(*(asyncio.to_thread(answers, index) for _ in range(12)))

        assert asyncio.run(ask()) == [right] * 12
        require_every_place(some)


# What an application sets on a connection.


def set_and_committed(connection: Any) -> None:
    connection.cursor().execute("SET statement_timeout = '7s'")
    connection.commit()


@contextmanager
def configured(kind: str, address: str) -> Iterator[Callable[[], Any]]:
    """The places that adopting.md names for a setting that is made once for each connection."""
    new = driver('psycopg', address, 'tsi', {})
    if kind == 'configure':
        with ConnectionPool(address, min_size=1, max_size=1, close_returns=True, configure=set_and_committed) as pool:
            yield pool.getconn
        return
    if kind == 'creator':

        def creator() -> Any:
            connection = new()
            set_and_committed(connection)
            return connection

        engine = sqlalchemy.create_engine('postgresql+psycopg://', creator=creator, pool_size=1, max_overflow=0)
    else:
        engine = sqlalchemy.create_engine('postgresql+psycopg://', creator=new, pool_size=1, max_overflow=0)
        event.listen(engine, 'connect', lambda connection, _: set_and_committed(connection))
    try:
        yield engine.raw_connection
    finally:
        engine.dispose()


@pytest.mark.parametrize('kind', ['configure', 'creator', 'listener'])
def test_a_setting_that_a_pool_makes_and_commits_stays(made: Server, kind: str) -> None:
    with configured(kind, made.address) as lend:
        index = opened(PostgresStore(lend, made.schema()))
        _ = served(index)
        _ = answers(index)

        with closing(lend()) as connection:
            connection.rollback()
            assert shown(connection, 'statement_timeout') == '7s'


# The server closes connections.


@pytest.mark.parametrize('name', WAYS)
def test_a_service_goes_on_after_its_idle_connections_were_closed(made: Server, name: str) -> None:
    with way(made, name) as some:
        index = opened(PostgresStore(some.connect, made.schema()))
        _ = served(index)
        right = answers(index)
        require_every_place(some)  # so that all of them are there and idle
        end_sessions(made, some)

        assert failures_before(index, right, some.places) <= (0 if some.looks else some.places)
        recovered(index, right, some)
        require_every_place(some)


@pytest.mark.parametrize('name', WAYS)
def test_a_service_goes_on_after_a_limit_for_idle_connections(made: Server, name: str) -> None:
    with way(made, name, idle_session_timeout='700ms') as some:
        index = opened(PostgresStore(some.connect, made.schema()))
        _ = served(index)
        right = answers(index)
        for _ in range(2):
            time.sleep(1.2)

            _ = failures_before(index, right, some.places)


@pytest.mark.parametrize('step', ['search', 'build'])
@pytest.mark.parametrize('name', WAYS)
def test_a_service_goes_on_after_a_connection_was_closed_during_its_work(made: Server, name: str, step: str) -> None:
    with way(made, name) as some, ThreadPoolExecutor(1) as pool:
        index = opened(PostgresStore(some.connect, made.schema()))
        active = served(index)
        right = answers(index)
        for _ in range(3):  # more often than the pool has places
            with blocked_catalog(made) as wait:
                work = pool.submit(answers, index) if step == 'search' else pool.submit(served, index, records()[:1])
                wait(some.name)
                end_sessions(made, some)
                with pytest.raises(IndexStorageError):
                    _ = work.result(timeout=SOON)
            recovered(index, right, some)

        assert index.get_active_manifest() == active
        require_every_place(some)


@pytest.mark.parametrize('name', WAYS)
def test_a_time_limit_leaves_the_connection_in_its_pool(made: Server, name: str) -> None:
    schema = made.schema()
    _ = served(opened(PostgresStore(made.connect, schema)))
    with way(made, name, size=1, statement_timeout='1s') as some:
        index = opened(PostgresStore(some.connect, schema))
        for _ in range(2):
            with blocked_catalog(made), pytest.raises(StoreTimeoutError):
                _ = index.search_page('alpha')

        assert index.search_page('alpha').total


@pytest.mark.parametrize('name', POOLS)
def test_a_pool_that_has_lent_all_is_a_timeout_and_serves_again_later(made: Server, name: str) -> None:
    with way(made, name, patience=0.5) as some:
        index = opened(PostgresStore(some.connect, made.schema()))
        _ = served(index)
        right = answers(index)
        with lent(some, some.places), pytest.raises(StoreTimeoutError):
            _ = index.search_page('alpha')

        assert answers(index) == right
        require_every_place(some)


def test_services_go_on_after_the_server_was_restarted_while_they_searched(made: Server) -> None:
    """All ways at once, because a restart takes long. Until it is back, every search is right or a storage error."""
    schema = made.schema()
    plain_index = opened(PostgresStore(made.connect, schema))
    _ = served(plain_index)
    restarted = partial(restart, RESTART, partial(is_there, made.address))
    right = answers(plain_index)
    with ExitStack() as stack:
        ways = [stack.enter_context(way(made, name, patience=5)) for name in WAYS]
        indexes = [opened(PostgresStore(some.connect, schema)) for some in ways]

        assert any(failures_during(restarted, [*indexes, *indexes], right))  # or else nothing was restarted

        for name, some, index in zip(WAYS, ways, indexes, strict=True):
            try:
                recovered(index, right, some)
                require_every_place(some)
            except Exception as error:
                error.add_note(f'with {name}')
                raise
