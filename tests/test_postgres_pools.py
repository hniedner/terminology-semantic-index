"""The PostgreSQL store with the drivers and pools that the documentation recommends, as they are.

Each way is used in good order, and when the server closes its connections, does not answer in time or restarts. What
counts is that a service goes on without a restart of its own, and that a pool gets every place back.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from contextlib import closing
from contextlib import contextmanager
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
import itertools
import os
import signal
import sys
from threading import Event
import time
from typing import TYPE_CHECKING
from typing import Any
from typing import NoReturn
from urllib.parse import unquote
from urllib.parse import urlsplit
import uuid

import pg8000.dbapi  # pyright: ignore[reportMissingTypeStubs] - it has none
import psycopg
import psycopg2
from psycopg_pool import ConnectionPool
from psycopg_pool import PoolTimeout
import pytest
import sqlalchemy

from index_subject import opened
from index_subject import records
from index_subject import served
from postgres_client import OWNER
from postgres_client import connect
from postgres_subject import RESTART
from postgres_subject import Server
from postgres_subject import is_there
from postgres_subject import server
from restarting import SOON
from restarting import answers
from restarting import failures_during
from restarting import restart
from store_contract import BUILD
from store_contract import SAMPLE
from store_contract import built
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import StoreTimeoutError
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.store import CatalogConflictError
from test_docs_blocks import block

if TYPE_CHECKING:
    from types import FrameType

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
            connection.execute('SELECT 1')
            connection.rollback()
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
            pool.wait(SOON)  # so that the patience is for a pool that has lent all, and not for its first connection
            yield Way(partial(alive, pool) if looks else pool.getconn, size, name, looks)
        finally:
            pool.close()

    return made


WAYS: dict[str, Callable[..., Iterator[Way]]] = {
    'psycopg': plain('psycopg'),
    'psycopg2': plain('psycopg2'),
    'pg8000': plain('pg8000'),
    'psycopg_pool': psycopg_pool(looks=False),
    'psycopg_pool-looks': psycopg_pool(looks=True),
}
POOLS = [name for name in WAYS if 'pool' in name]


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


def require_every_place(some: Way) -> None:
    """The pool lends as many connections as it has places, all alive and with their settings."""
    with lent(some, some.places or 2) as connections:
        assert len({id(one) for one in connections}) == len(connections)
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


class OfAHandler(Exception):  # noqa: N818 - as the soft time limit of a worker
    """What a handler of signals raises, wherever the program is."""


# An application that has an engine of SQLAlchemy. Its connections are refused, and the page shows the way out.


@pytest.mark.parametrize('begin', ['# With psycopg 3 and a pool', '# Or with a new connection each time'])
def test_an_application_with_an_engine_gives_the_store_connections_of_its_own(made: Server, begin: str) -> None:
    """As printed, with a password that fits in no address and an option. The engine goes on working meanwhile."""
    name, password = f'tsi_test_{uuid.uuid4().hex}', 'a b@c/d:%?#'
    _ = made.execute(f"CREATE ROLE {name} LOGIN SUPERUSER PASSWORD '{password}'")
    url = sqlalchemy.make_url(made.address).set(drivername='postgresql+psycopg2', username=name, password=password)
    url = url.update_query_dict({'application_name': f'of {name}'})
    engine = sqlalchemy.create_engine(url, pool_size=1, max_overflow=0)
    page: dict[str, Any] = {'engine': engine}
    try:
        with engine.connect() as busy:  # the only place of its pool
            exec(block('docs/adopting.md', begin), page)  # noqa: S102 - our own page
            index = opened(PostgresStore(page['connect'], made.schema(), role=name))
            _ = served(index)

            assert answers(index)
            with closing(page['connect']()) as lent:
                assert shown(lent, 'application_name') == f'of {name}'
            assert busy.scalar(sqlalchemy.text('SELECT 1')) == 1
    finally:
        if isinstance(pool := getattr(page.get('connect'), '__self__', None), ConnectionPool):
            pool.close()
        engine.dispose()
        for schema in made.schemas:
            _ = made.execute(f'DROP SCHEMA IF EXISTS {schema} CASCADE')
        _ = made.execute(f'DROP OWNED BY {name} CASCADE')
        _ = made.execute(f'DROP ROLE {name}')


# In good order.


@pytest.mark.parametrize('name', WAYS)
def test_a_collection_lives_on_one_connection_at_a_time(made: Server, name: str) -> None:
    """Also with the smallest pool. The settings that were given as options are there in the end."""
    plain_index = opened(PostgresStore(made.connect, made.schema(), role=OWNER))
    _ = served(plain_index)
    with way(made, name, size=1) as some:
        index = opened(PostgresStore(some.connect, made.schema(), role=OWNER))
        first = served(index)
        second = served(index)

        assert answers(index) == answers(plain_index)
        assert [one.key for one in index.read_vectors(second.build_id)] == [
            one.key for one in plain_index.read_vectors(served(plain_index).build_id)
        ]
        assert index.rollback(second.build_id).manifest == first
        require_every_place(some)


def closed(rows: Generator[object]) -> None:
    rows.close()


def interrupted(rows: Generator[object]) -> None:
    with pytest.raises(KeyboardInterrupt):
        rows.throw(KeyboardInterrupt())


@pytest.mark.parametrize('end', [closed, interrupted])
@pytest.mark.parametrize('name', WAYS)
def test_a_reader_that_ends_early_leaves_no_transaction(
    made: Server, name: str, end: Callable[[Generator[object]], None]
) -> None:
    """Otherwise its lock would stay, and the removal of the build would wait for it."""
    schema = made.schema()
    built(PostgresStore(made.connect, schema, role=OWNER), SAMPLE)
    with way(made, name, size=1) as some:
        rows = PostgresStore(some.connect, schema, role=OWNER).embedded(BUILD)
        _ = next(rows)
        states = 'SELECT state FROM pg_stat_activity WHERE application_name = %s AND xact_start IS NOT NULL'
        assert made.execute(states, (some.name,)) == [('idle in transaction',)]

        end(rows)

        # A session that is not of a pool ends a moment after its connection.
        until = time.monotonic() + SOON
        while found := made.execute(states, (some.name,)):
            assert time.monotonic() < until, found
        PostgresStore(made.connect, schema, role=OWNER, statement_timeout=SOON).remove(BUILD)
        require_every_place(some)


# As that of a library. The store takes one with this name for a time limit of a driver.
OfALibrary = type('TimeoutError', (Exception,), {})


# pg8000 makes an error of its own from an `OSError`, wherever it comes from.
@pytest.mark.parametrize('raised', [KeyboardInterrupt, OfAHandler, OSError, OfALibrary])
@pytest.mark.parametrize('name', WAYS)
def test_a_pool_lends_a_working_connection_after_an_interrupted_call(
    made: Server, name: str, raised: type[BaseException]
) -> None:
    """The interrupt comes while the store waits for the server."""

    locked, handled = Event(), Event()

    def handle(*_: object) -> NoReturn:
        handled.set()
        raise raised

    def interrupt(name: str) -> None:
        with blocked_catalog(made) as wait:
            locked.set()
            wait(name)
            os.kill(os.getpid(), signal.SIGINT)
            _ = handled.wait(0.5)  # psycopg2 waits for its answer first, so for the end of this lock

    schema = made.schema()
    built(PostgresStore(made.connect, schema, role=OWNER), SAMPLE)
    before = signal.signal(signal.SIGINT, handle)
    try:
        with way(made, name, size=1) as some, ThreadPoolExecutor(1) as pool:
            interrupting = pool.submit(interrupt, some.name)
            assert locked.wait(SOON)
            with pytest.raises((raised, IndexStorageError)):
                _ = PostgresStore(some.connect, schema, role=OWNER).read_catalog()
            interrupting.result(SOON)

            found = list[object]()
            for number in range(41, 44):
                with lent(some, 1) as [connection]:
                    cursor = connection.cursor()
                    cursor.execute(f'SELECT {number}')
                    found += cursor.fetchone()
            assert found == [41, 42, 43]
    finally:
        _ = signal.signal(signal.SIGINT, before)


class AtLine:
    """Raises at one line of the module that takes the connection, once a call has come to its end."""

    def __init__(self, number: int, raised: type[BaseException]) -> None:
        self._left = number
        self._raised = raised
        self._ends = False
        self.came = False

    def __call__(self, frame: FrameType, event: str, _argument: object) -> Any:
        if not frame.f_code.co_filename.endswith('postgres_connection.py'):
            return None
        self._ends = self._ends or frame.f_code.co_name in {'end', '_require_role_if_it_tells'}
        self._left -= self._ends and event == 'line'
        if self._left == 0 and not self.came:
            self.came = True
            raise self._raised
        return self


@pytest.mark.filterwarnings('ignore::pytest.PytestUnraisableExceptionWarning')
@pytest.mark.parametrize('raised', [KeyboardInterrupt, OfAHandler])
@pytest.mark.parametrize('fails', [False, True], ids=['success', 'error'])
def test_an_interrupt_at_any_line_leaves_no_transaction_to_the_next_user_of_a_pool(
    made: Server, raised: type[BaseException], fails: bool
) -> None:
    schema = made.schema()
    built(PostgresStore(made.connect, schema, role=OWNER), SAMPLE)
    number, wrong = 0, list[tuple[int, object]]()
    for number in itertools.count(1):
        with way(made, 'psycopg_pool', size=1, patience=0.2) as some:
            store, at = PostgresStore(some.connect, schema, role=OWNER, statement_timeout=9), AtLine(number, raised)
            before = sys.gettrace()
            sys.settrace(at)
            try:
                _ = store.replace_catalog('{}', 'another') if fails else store.read_catalog()
            except (KeyboardInterrupt, OfAHandler, CatalogConflictError):
                pass
            finally:
                sys.settrace(before)
            with suppress(PoolTimeout), lent(some, 1) as [connection]:  # the interrupt can cost the pool its place
                found = (connection.info.transaction_status, shown(connection, 'statement_timeout'))
                wrong += [(number, found)] if found != (0, '20s') else []
        if not at.came:
            break

    assert number > 10, 'too few lines'
    assert wrong == []


@pytest.mark.parametrize('name', POOLS)
def test_threads_and_tasks_share_a_pool(made: Server, name: str) -> None:
    with way(made, name) as some:
        index = opened(PostgresStore(some.connect, made.schema(), role=OWNER))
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


def test_a_setting_that_a_pool_makes_and_commits_stays(made: Server) -> None:
    """In the place that adopting.md names for a setting that is made once for each connection."""
    with ConnectionPool(made.address, min_size=1, max_size=1, close_returns=True, configure=set_and_committed) as pool:
        index = opened(PostgresStore(pool.getconn, made.schema(), role=OWNER))
        _ = served(index)
        _ = answers(index)

        with closing(pool.getconn()) as connection:
            connection.rollback()
            assert shown(connection, 'statement_timeout') == '7s'


# The server closes connections.


@pytest.mark.parametrize('name', WAYS)
def test_a_service_goes_on_after_its_idle_connections_were_closed(made: Server, name: str) -> None:
    with way(made, name) as some:
        index = opened(PostgresStore(some.connect, made.schema(), role=OWNER))
        _ = served(index)
        right = answers(index)
        require_every_place(some)  # so that all of them are there and idle
        end_sessions(made, some)

        assert failures_before(index, right, some.places) <= (0 if some.looks else some.places)
        recovered(index, right, some)
        require_every_place(some)


@pytest.mark.parametrize('name', WAYS)
def test_a_service_goes_on_after_a_limit_for_idle_connections(made: Server, name: str) -> None:
    """The limit also runs while the searches do, so it has to be longer than they take on a busy computer."""
    with way(made, name, idle_session_timeout='1500ms') as some:
        index = opened(PostgresStore(some.connect, made.schema(), role=OWNER))
        _ = served(index)
        right = answers(index)
        for _ in range(2):
            time.sleep(2)

            _ = failures_before(index, right, some.places)


@pytest.mark.parametrize('step', ['search', 'build'])
@pytest.mark.parametrize('name', WAYS)
def test_a_service_goes_on_after_a_connection_was_closed_during_its_work(made: Server, name: str, step: str) -> None:
    with way(made, name) as some, ThreadPoolExecutor(1) as pool:
        index = opened(PostgresStore(some.connect, made.schema(), role=OWNER))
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
    _ = served(opened(PostgresStore(made.connect, schema, role=OWNER)))
    with way(made, name, size=1, statement_timeout='1s') as some:
        index = opened(PostgresStore(some.connect, schema, role=OWNER))
        for _ in range(2):
            with blocked_catalog(made), pytest.raises(StoreTimeoutError):
                _ = index.search_page('alpha')

        assert index.search_page('alpha').total


@pytest.mark.parametrize('name', POOLS)
def test_a_pool_that_has_lent_all_is_a_timeout_and_serves_again_later(made: Server, name: str) -> None:
    with way(made, name, patience=0.5) as some:
        index = opened(PostgresStore(some.connect, made.schema(), role=OWNER))
        _ = served(index)
        right = answers(index)
        with lent(some, some.places), pytest.raises(StoreTimeoutError):
            _ = index.search_page('alpha')

        assert answers(index) == right
        require_every_place(some)


def test_services_go_on_after_the_server_was_restarted_while_they_searched(made: Server) -> None:
    """All ways at once, because a restart takes long. Until it is back, every search is right or a storage error."""
    schema = made.schema()
    plain_index = opened(PostgresStore(made.connect, schema, role=OWNER))
    _ = served(plain_index)
    restarted = partial(restart, RESTART, partial(is_there, made.address))
    right = answers(plain_index)
    with ExitStack() as stack:
        ways = [stack.enter_context(way(made, name, patience=5)) for name in WAYS]
        indexes = [opened(PostgresStore(some.connect, schema, role=OWNER)) for some in ways]

        assert any(failures_during(restarted, [*indexes, *indexes], right))  # or else nothing was restarted

        for name, some, index in zip(WAYS, ways, indexes, strict=True):
            try:
                recovered(index, right, some)
                require_every_place(some)
            except Exception as error:
                error.add_note(f'with {name}')
                raise
