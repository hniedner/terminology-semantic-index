"""The PostgreSQL store: every check of the conformance suite, and what only this store promises.

Needs a server, see ``postgres_subject``. Damage is made with SQL, as another program would.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from contextlib import contextmanager
from contextlib import suppress
from dataclasses import dataclass
from dataclasses import replace
import math
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
import uuid

import numpy as np
import pg8000.dbapi  # pyright: ignore[reportMissingTypeStubs] - it has none
import pytest

from postgres_client import connect
from postgres_subject import Server
from postgres_subject import postgres_subject
from postgres_subject import process
from postgres_subject import server
from store_contract import ALIGNED
from store_contract import ALL
from store_contract import BUILD
from store_contract import CHECKS
from store_contract import NOT_BUILT
from store_contract import OTHER_BUILD
from store_contract import READS
from store_contract import SAMPLE
from store_contract import built
from store_contract import by_record
from store_contract import cell
from store_contract import collection
from store_contract import error_text
from store_contract import hits
from store_contract import layout
from store_contract import leaked
from store_contract import narrow
from store_contract import pack
from store_contract import record
from store_contract import rid
from store_contract import table
from store_contract import turned
from terminology_semantic_index import postgres_store
from terminology_semantic_index.catalog import Counts
from terminology_semantic_index.embeddings import EmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import CatalogConflictError
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import Store

if TYPE_CHECKING:
    from terminology_semantic_index.embeddings import Similarity
    from terminology_semantic_index.fusion import Mode
    from terminology_semantic_index.results import Page
    from terminology_semantic_index.store import RecordRow

type Operation = Callable[[PostgresStore], object]


def on_build(name: str) -> Operation:
    read = READS[name][0]
    return lambda store: read(store, BUILD)


def narrowed_nearest(store: PostgresStore) -> object:
    with narrow(store, ['alpha']) as asked:
        found = asked.nearest(10)
    return by_record(found), found.threshold, found.lowest, found.highest, found.total


def narrowed_identify(store: PostgresStore) -> object:
    with narrow(store) as asked:
        return asked.identify([0, 1])


NARROWED_READS: dict[str, Operation] = {'nearest': narrowed_nearest, 'identify': narrowed_identify}
BUILD_READS: dict[str, Operation] = {name: on_build(name) for name in READS} | NARROWED_READS
OPERATIONS: dict[str, Operation] = {
    'ranking': lambda store: store.ranking,
    'catalog_version': lambda store: store.catalog_version(),
    'read_catalog': lambda store: store.read_catalog(),
    'create_catalog': lambda store: store.replace_catalog('new', None),
    'replace_catalog': lambda store: store.replace_catalog('new', '1'),
    'create': lambda store: store.create(BUILD, layout()),
    'write': lambda store: store.write(BUILD, SAMPLE),
    'finish': lambda store: store.finish(BUILD),
    'remove': lambda store: store.remove(BUILD),
    **BUILD_READS,
}


@pytest.fixture
def made() -> Iterator[Server]:
    some = Server(server())
    try:
        yield some
    finally:
        some.close()


@pytest.fixture
def store(made: Server) -> PostgresStore:
    return PostgresStore(made.connect, made.schema())


def sql(made: Server, statement: str, *values: object) -> list[tuple[Any, ...]]:
    """A statement of another program on the collection of ``store``."""
    return made.execute(statement.format(schema=made.schemas[0], build=BUILD), values)


def random_text(length: int) -> str:
    """The same in every run, and nothing that PostgreSQL could compress."""
    draw = random.Random(1)  # noqa: S311
    return ''.join(chr(draw.randrange(0x4E00, 0x9FFF)) for _ in range(length))


# The conformance suite.


@pytest.mark.parametrize('check', CHECKS)
def test_the_store_keeps_its_promise(check: str) -> None:
    made = postgres_subject()
    try:
        CHECKS[check](made)
    finally:
        made.close()


# Names.


def unused() -> Any:
    pytest.fail('the store asked for a connection')


@pytest.mark.parametrize('schema', ['', 'Upper', '1st', 'with-dash', 'a b', 'a"b', 'a.b', 'é', 'a\n', 'x' * 64])
def test_a_name_of_a_schema_that_needs_care_is_refused(schema: str) -> None:
    with pytest.raises(ValueError, match=r'^The name of a schema has 1 to 63 of .* starts with no digit$'):
        _ = PostgresStore(unused, schema)


@pytest.mark.parametrize('schema', ['a', '_', 'x' * 63, 'terms_2', 'order'])
def test_the_location_names_the_schema(schema: str) -> None:
    assert PostgresStore(unused, schema).location == f'PostgreSQL schema {schema}'


@pytest.mark.parametrize('build', ['', 'A' * 32, '0' * 31, '0' * 33, "0'; DROP TABLE x; --".ljust(32), '0' * 32 + '\n'])
@pytest.mark.parametrize('name', ['create', 'write', 'finish', 'remove', 'narrow', *READS])
def test_only_a_hexadecimal_build_id_becomes_part_of_a_statement(name: str, build: str) -> None:
    store = PostgresStore(unused, 'terms')
    calls: dict[str, Callable[[], object]] = {
        'create': lambda: store.create(build, layout()),
        'write': lambda: store.write(build, SAMPLE),
        'finish': lambda: store.finish(build),
        'remove': lambda: store.remove(build),
        **{read: lambda call=call: call(store, build) for read, (call, _) in READS.items()},
        'narrow': lambda: narrow(store, build=build).__enter__(),
    }

    with pytest.raises(ValueError, match='build id'):
        _ = calls[name]()


# The connection.


@pytest.mark.parametrize('operation', OPERATIONS)
def test_a_server_that_does_not_answer_is_a_storage_error_without_a_credential(operation: str) -> None:
    secret = 'not a word %1'  # noqa: S105 - made up

    def refuse() -> Any:
        # As psycopg does with an address that it cannot read.
        raise pg8000.dbapi.InterfaceError(f'invalid address "postgresql://someone:{secret}@localhost/x"')

    text = error_text(lambda: OPERATIONS[operation](PostgresStore(refuse, 'terms')))

    assert 'IndexStorageError: No connection to PostgreSQL schema terms' in text
    assert 'InterfaceError' in text, 'the kind of the failure helps an operator'
    assert not leaked([secret, 'someone'], text), text


def test_a_failure_of_the_caller_s_own_function_is_passed_on() -> None:
    def refuse() -> Any:
        raise KeyError('no such secret')

    with pytest.raises(KeyError, match='no such secret'):
        _ = PostgresStore(refuse, 'terms').read_catalog()


@pytest.mark.parametrize('operation', OPERATIONS)
def test_a_connection_that_commits_every_statement_is_refused(made: Server, operation: str) -> None:
    schema = made.schema()

    def committing() -> Any:
        connection = made.connect()
        connection.autocommit = True
        return connection

    with pytest.raises(IndexStorageError, match='autocommit'):
        _ = OPERATIONS[operation](PostgresStore(committing, schema))

    assert PostgresStore(made.connect, schema).read_catalog() is None


@pytest.mark.parametrize('operation', OPERATIONS)
def test_a_percent_sign_in_a_statement_only_marks_a_parameter(made: Server, operation: str) -> None:
    """The driver of these tests accepts others, but psycopg and psycopg2 refuse them."""
    schema = made.schema()
    built(PostgresStore(made.connect, schema), SAMPLE)
    statements: list[str] = []
    made.before = lambda _, query: statements.append(query)

    with suppress(IndexStateError):
        _ = OPERATIONS[operation](PostgresStore(made.connect, schema))

    assert statements
    assert [query for query in statements if '%' in query.replace('%s', '')] == []


class Lent:
    """A connection that does something else when it is closed."""

    def __init__(self, connection: Any, close: Callable[[], None]) -> None:
        self._connection = connection
        self.close = close

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)


@pytest.mark.parametrize('operation', OPERATIONS)
def test_every_connection_is_closed(made: Server, operation: str) -> None:
    opened: list[int] = []
    closed: list[int] = []

    def lend() -> Any:
        connection, number = made.connect(), len(opened)
        opened.append(number)

        def close() -> None:
            closed.append(number)
            connection.close()

        return Lent(connection, close)

    schema = made.schema()
    built(PostgresStore(made.connect, schema), SAMPLE)
    with suppress(IndexStateError):  # a refusal closes it as well
        _ = OPERATIONS[operation](PostgresStore(lend, schema))

    assert opened
    assert closed == opened


# A server that keeps one plan for all values of a statement, as it can for one that a connection repeats, and that
# gives each plan as a notice.
PLANS = {
    'plan_cache_mode': 'force_generic_plan',
    'session_preload_libraries': 'auto_explain',
    'auto_explain.log_min_duration': '0',
    'auto_explain.log_verbose': 'on',
    'auto_explain.log_format': 'json',
    'client_min_messages': 'log',
}
SOME = Filter(any_of={'status': ('active',)}, none_of={'type': ('old',)})


def nearest_with_filter(store: PostgresStore) -> object:
    with narrow(store, ['alpha'], SOME) as asked:
        return asked.nearest(10)


PLANNED: dict[str, Operation] = BUILD_READS | {
    'exact with filter': lambda store: store.exact(BUILD, 'alpha', SOME),
    'words with filter': lambda store: hits(store, 'alpha', condition=SOME),
    'candidates with filter': lambda store: table(store, ['alpha'], condition=SOME),
    'total with filter': lambda store: store.total(BUILD, ['alpha'], 'alpha', SOME),
    'nearest with filter': nearest_with_filter,
}


def parameters(plan: str) -> set[str]:
    """Those of the statement. Up to version 16, the server names the result of a step that runs once in the same way."""
    results = ' '.join(re.findall(r'\(returns ([^)]*)\)', plan))
    return set(re.findall(r'\$\d+', plan)) - set(re.findall(r'\$\d+', results))


@pytest.mark.parametrize('name', PLANNED)
def test_every_read_of_a_build_is_planned_for_its_own_values(made: Server, name: str) -> None:
    schema = made.schema()
    built(PostgresStore(made.connect, schema), SAMPLE)
    notices: list[dict[bytes, bytes]] = []

    def explained() -> Any:
        connection = connect(made.address, **PLANS)
        connection.notices = notices
        return connection

    _ = PLANNED[name](PostgresStore(explained, schema))

    plans = [message for notice in notices if 'plan:' in (message := notice[b'M'].decode())]
    steps = [message.partition('"Plan"')[2] for message in plans]  # after the text of the statement, which has them
    assert any(f'records_{BUILD}' in step for step in steps)
    assert [step for step in steps if parameters(step)] == []


def test_an_iterator_that_is_closed_early_closes_its_connection(made: Server, store: PostgresStore) -> None:
    built(store, SAMPLE)
    for rows in (store.scan(BUILD), store.words(BUILD, ['alpha'], ALL)):
        _ = next(rows)
        rows.close()

    store.remove(BUILD)  # would wait for a reader


def test_one_connection_can_serve_every_operation(made: Server) -> None:
    """As a pool lends it: with the transaction of its last user still open, and with the strictest isolation."""
    schema = made.schema()
    with closing(connect(made.address, default_transaction_isolation='serializable')) as connection:

        def lend() -> Any:
            return Lent(connection, connection.rollback)

        store = PostgresStore(lend, schema)
        other = PostgresStore(made.connect, schema)
        first = store.replace_catalog('first', None)
        cursor = connection.cursor()
        cursor.execute(f'SELECT document FROM {schema}.catalog')  # noqa: S608
        assert cursor.fetchone()[0] == 'first'

        second = other.replace_catalog('second', first)

        assert store.catalog_version() == second
        built(store, SAMPLE)
        for name, read in BUILD_READS.items():
            assert read(store) == read(other), name


def test_a_lost_race_is_a_conflict_in_a_database_with_strict_isolation(made: Server) -> None:
    """There, PostgreSQL would refuse the second writer with an error of its own."""

    schema = made.schema()
    store = PostgresStore(lambda: connect(made.address, default_transaction_isolation='serializable'), schema)
    version = store.replace_catalog('first', None)
    with ThreadPoolExecutor(1) as pool, closing(made.connect()) as rival:
        number = process(rival)
        rival.cursor().execute(f"UPDATE {schema}.catalog SET version = 'other'")  # noqa: S608
        late = pool.submit(store.replace_catalog, 'second', version)
        until_blocked(made, number)
        rival.commit()

        with pytest.raises(CatalogConflictError):
            _ = late.result(timeout=30)


def test_a_collection_that_another_process_creates_at_the_same_moment_is_a_conflict(made: Server) -> None:
    schema = made.schema()
    first, late = PostgresStore(made.connect, schema), PostgresStore(lambda: connect(made.address), schema)
    with ThreadPoolExecutor(1) as pool:
        started: list[Future[str]] = []

        def begin_another(number: int, query: str) -> None:
            if query.startswith('INSERT'):  # the tables are made, but not committed yet
                made.before = None
                started.append(pool.submit(late.replace_catalog, 'late', None))
                until_blocked(made, number)

        made.before = begin_another
        version = first.replace_catalog('first', None)

        with pytest.raises(CatalogConflictError, match='exists already'):
            _ = started[0].result(timeout=30)
    assert first.read_catalog() == (version, 'first')


def until_blocked(made: Server, number: int) -> None:
    """Returns when another session waits for a lock of this server process."""
    waiting = 'SELECT count(*) FROM pg_stat_activity WHERE %s = ANY(pg_blocking_pids(pid))'
    end = time.monotonic() + 30
    while time.monotonic() < end:
        if made.execute(waiting, (number,)) != [(0,)]:
            return
    pytest.fail('no session waits')


# The server.


@pytest.fixture
def database(made: Server) -> Iterator[Callable[[str], str]]:
    """Makes a database of its own and gives its name."""
    names: list[str] = []

    def create(options: str) -> str:
        names.append(f'tsi_test_{uuid.uuid4().hex}')
        _ = made.execute(f'CREATE DATABASE {names[-1]} TEMPLATE template0 {options}')
        return names[-1]

    yield create
    for name in names:
        _ = made.execute(f'DROP DATABASE {name} WITH (FORCE)')


def refused_and_empty(made: Server, name: str, message: str) -> None:
    store = PostgresStore(lambda: connect(made.address, name), 'terms')
    with pytest.raises(IndexCapabilityError, match=message):
        _ = store.replace_catalog('first', None)
    assert store.read_catalog() is None


def test_a_database_without_the_extension_is_refused(made: Server, database: Callable[[str], str]) -> None:
    refused_and_empty(
        made, database(''), '^The database lacks pgvector. An administrator runs: CREATE EXTENSION vector$'
    )


def add_extension(made: Server, name: str) -> None:
    with closing(connect(made.address, name)) as connection:
        connection.cursor().execute('CREATE EXTENSION vector')
        connection.commit()


def test_a_database_that_cannot_hold_every_character_is_refused(made: Server, database: Callable[[str], str]) -> None:
    name = database("ENCODING 'LATIN1' LC_COLLATE 'C' LC_CTYPE 'C'")
    add_extension(made, name)

    refused_and_empty(made, name, 'UTF8')


def test_a_reserved_word_and_the_longest_name_can_be_a_schema(made: Server, database: Callable[[str], str]) -> None:
    name = database('')
    add_extension(made, name)

    for schema in ('order', 'x' * 63):
        store = PostgresStore(lambda: connect(made.address, name), schema)
        built(store, SAMPLE)

        assert [one.key for one, _, _ in hits(store, 'gamma')] == ['K2']


MINIMUMS = {
    'MINIMUM_SERVER': ('PostgreSQL', "SELECT current_setting('server_version')"),
    'MINIMUM_VECTOR': ('pgvector', "SELECT extversion FROM pg_extension WHERE extname = 'vector'"),
}


@pytest.mark.parametrize('minimum', MINIMUMS)
def test_a_version_below_the_lowest_is_refused(made: Server, monkeypatch: pytest.MonkeyPatch, minimum: str) -> None:
    monkeypatch.setattr(postgres_store, minimum, (99, 9))
    what, version = MINIMUMS[minimum]
    [(text,)] = made.execute(version)
    major, minor = re.findall(r'\d+', text)[:2]

    with pytest.raises(IndexCapabilityError) as refused:
        _ = PostgresStore(made.connect, made.schema()).replace_catalog('first', None)

    assert str(refused.value) == f'The index needs {what} 99.9 or later; this server has {major}.{minor}'
    # The lowest version itself is good.
    monkeypatch.setattr(postgres_store, minimum, (int(major), int(minor)))
    assert PostgresStore(made.connect, made.schema()).replace_catalog('first', None)


def test_a_schema_that_an_administrator_made_is_used(made: Server, store: PostgresStore) -> None:
    """The role then needs no right to create one."""
    _ = sql(made, 'CREATE SCHEMA {schema}')
    assert store.read_catalog() is None

    version = store.replace_catalog('first', None)

    assert store.read_catalog() == (version, 'first')


def test_a_role_that_may_only_select_can_read(made: Server, store: PostgresStore) -> None:
    built(store, SAMPLE)
    role = made.schemas[0]
    _ = made.execute(f'CREATE ROLE {role}')
    try:
        _ = sql(made, f'GRANT USAGE ON SCHEMA {{schema}} TO {role}')
        _ = sql(made, f'GRANT SELECT ON ALL TABLES IN SCHEMA {{schema}} TO {role}')
        reader = PostgresStore(lambda: connect(made.address, role=role), role)

        assert reader.read_catalog() == store.read_catalog()
        for name, read in BUILD_READS.items():
            assert read(reader) == read(store), name
        with pytest.raises(IndexStorageError):
            reader.remove(BUILD)
    finally:
        _ = made.execute(f'DROP OWNED BY {role}')
        _ = made.execute(f'DROP ROLE {role}')


@pytest.mark.parametrize(
    'row',
    [record(random_text(2000)), record('K1', cell(' '.join(f'word{at}' for at in range(120_000))))],
    ids=['key', 'words'],
)
def test_a_record_beyond_a_limit_of_postgresql_raises(store: PostgresStore, row: Any) -> None:
    collection(store).create(BUILD, layout())

    with pytest.raises(IndexStorageError):
        store.write(BUILD, [row])


# The catalog.


def test_a_refusal_says_what_was_refused(store: PostgresStore) -> None:
    built(store, SAMPLE)
    refusals: dict[str, Callable[[], object]] = {
        'The collection exists already': lambda: store.replace_catalog('second', None),
        'The catalog changed since it was read': lambda: store.replace_catalog('second', 'abc'),
        f'Build {BUILD} exists already': lambda: store.create(BUILD, layout()),
        'A build id has 32 lowercase hexadecimal characters': lambda: store.finish('abc'),
    }

    for message, call in refusals.items():
        with pytest.raises((IndexStateError, ValueError)) as refused:
            _ = call()
        assert str(refused.value) == message


def test_a_version_does_not_come_back_when_the_schema_was_dropped(made: Server, store: PostgresStore) -> None:
    before = [store.replace_catalog('first', None)]
    before.append(store.replace_catalog('second', before[0]))
    _ = sql(made, 'DROP SCHEMA {schema} CASCADE')

    after = [store.replace_catalog('third', None)]
    after.append(store.replace_catalog('fourth', after[0]))

    assert len({*before, *after}) == 4


def test_a_catalog_of_another_format_is_refused_by_number(made: Server, store: PostgresStore) -> None:
    _ = store.replace_catalog('first', None)
    _ = sql(made, 'UPDATE {schema}.catalog SET format = 999')

    for read in (store.catalog_version, store.read_catalog):
        with pytest.raises(IndexCompatibilityError, match=r'\b999\b') as refused:
            _ = read()
        assert refused.value.code == 'unsupported_format'


def test_a_catalog_without_its_row_is_damage_and_not_a_missing_collection(made: Server, store: PostgresStore) -> None:
    _ = store.replace_catalog('first', None)
    _ = sql(made, 'DELETE FROM {schema}.catalog')

    for read in (store.catalog_version, store.read_catalog):
        with pytest.raises(IndexStorageError, match='catalog'):
            _ = read()


# Building.


def test_a_write_that_fails_leaves_none_of_its_rows(made: Server, store: PostgresStore) -> None:
    collection(store).create(BUILD, layout())
    store.write(BUILD, SAMPLE)
    made.fail_next_write()

    with pytest.raises(IndexStorageError):
        store.write(BUILD, [record('K3')])

    assert sql(made, 'SELECT count(*) FROM {schema}.records_{build}') == [(2,)]
    refusal = f'^Build {BUILD} lacks the records of a write that failed, so it takes no more$'
    with pytest.raises(IndexStateError, match=refusal):
        store.finish(BUILD)
    with pytest.raises(IndexStateError, match=refusal):
        store.write(BUILD, [record('K3')])


def test_a_write_after_finish_says_why_it_is_refused(store: PostgresStore) -> None:
    built(store, SAMPLE)

    with pytest.raises(IndexStateError, match=f'^Build {BUILD} is finished, so it takes no more$'):
        store.write(BUILD, [record('K3')])


def test_a_write_into_a_build_that_is_not_there_names_it(store: PostgresStore) -> None:
    built(store, SAMPLE)

    with pytest.raises(BuildGoneError, match=NOT_BUILT):
        store.write(NOT_BUILT, SAMPLE)


@pytest.mark.parametrize(
    'row',
    [
        record('K\0'),
        record('K1', source='\0'),
        record('K1', payload='\0'),
        record('K1', cell('a\0b', searched=False)),
        record('K1', cell(name='\0')),
        record('K1', attributes={'status': ('\0',)}),
    ],
    ids=['key', 'source', 'payload', 'text', 'name', 'attribute'],
)
def test_a_text_that_postgresql_cannot_hold_stops_the_build(store: PostgresStore, row: Any) -> None:
    collection(store).create(BUILD, layout())

    with pytest.raises(IndexStorageError):
        store.write(BUILD, [row])

    with pytest.raises(IndexStateError):
        store.finish(BUILD)


def test_a_write_into_a_build_that_another_host_removes_meanwhile_raises(made: Server, store: PostgresStore) -> None:
    collection(store).create(BUILD, layout())

    def remove(_: int, query: str) -> None:
        if 'written = written' in query:
            made.before = None
            store.remove(BUILD)

    made.before = remove
    with pytest.raises(BuildGoneError, match=BUILD):
        store.write(BUILD, SAMPLE)

    assert sql(made, 'SELECT count(*) FROM {schema}.builds') == [(0,)]


NEVER_STORED = ('a\0', '\ud800')


@pytest.mark.parametrize('text', NEVER_STORED, ids=['nul', 'surrogate'])
def test_a_query_for_a_text_that_postgresql_cannot_hold_finds_nothing(store: PostgresStore, text: str) -> None:
    built(store, [record('K1', cell('a', name='a'), attributes={'status': ('a',)})])
    wanted, unwanted = Filter(any_of={'status': (text,)}), Filter(none_of={'status': (text,)})

    assert dict(store.exact(BUILD, text, ALL)) == {}
    assert dict(store.read(BUILD, [rid(text), rid('K1', text)])) == {}
    assert store.total(BUILD, None, text, ALL) == 0
    assert (store.total(BUILD, None, None, wanted), store.total(BUILD, None, None, unwanted)) == (0, 1)


def test_finish_may_be_repeated(store: PostgresStore) -> None:
    built(store, SAMPLE)
    before = hits(store, 'alpha')

    store.finish(BUILD)

    assert hits(store, 'alpha') == before


def test_a_finish_that_fails_can_be_repeated(made: Server, store: PostgresStore) -> None:
    collection(store).create(BUILD, layout())
    store.write(BUILD, SAMPLE)
    _ = sql(made, 'CREATE TABLE {schema}.words_{build} (in_the_way int)')

    with pytest.raises(IndexStorageError):
        store.finish(BUILD)
    _ = sql(made, 'DROP TABLE {schema}.words_{build}')
    store.finish(BUILD)

    assert store.counts(BUILD) == Counts(records=2, fields=3, vectors=2)


def test_long_names_and_values_are_found(store: PostgresStore) -> None:
    """An ordinary index of PostgreSQL refuses an entry of more than about 2,700 bytes."""
    long = random_text(10_000)
    built(store, [record('K1', cell(name=long), attributes={'status': (long,)}), record('K2')])

    assert dict(store.exact(BUILD, long, Filter(any_of={'status': (long,)}))) == {rid('K1'): 0}
    assert dict(store.exact(BUILD, long[:-1], ALL)) == {}


def test_a_large_write_is_stored_whole(store: PostgresStore) -> None:
    """More records than one statement takes, each with the fields that belong to it."""
    count = postgres_store.CHUNK + 1
    rows = [record(f'K{at:05}', cell(f'w{at}', name=f'n{at}'), cell(f'v{at}', kind=1)) for at in range(count)]
    built(store, rows)

    assert store.counts(BUILD) == Counts(records=count, fields=2 * count, vectors=2 * count)
    for at in (0, 1, count - 2, count - 1):
        assert [(one.key, kind) for one, kind, _ in hits(store, f'v{at}')] == [(f'K{at:05}', 1)]
        assert dict(store.exact(BUILD, f'n{at}', ALL)) == {rid(f'K{at:05}'): 0}


def test_remove_leaves_no_table(made: Server, store: PostgresStore) -> None:
    built(store, SAMPLE)
    store.create(OTHER_BUILD, layout())
    tables = 'SELECT count(*) FROM pg_tables WHERE schemaname = %s AND tablename NOT IN (%s, %s)'

    for build in (BUILD, OTHER_BUILD):
        store.remove(build)

    assert made.execute(tables, (made.schemas[0], 'catalog', 'builds')) == [(0,)]
    assert sql(made, 'SELECT count(*) FROM {schema}.builds') == [(0,)]


def test_remove_in_a_missing_collection_is_no_error(store: PostgresStore) -> None:
    store.remove(BUILD)

    assert store.read_catalog() is None


# A removal while a read runs.


@pytest.mark.parametrize('name', READS)
def test_a_removal_waits_for_a_read_that_began(made: Server, store: PostgresStore, name: str) -> None:
    """The read holds its tables from its second statement on. The removal starts before its last one."""
    built(store, SAMPLE)
    complete = BUILD_READS[name](store)
    with ThreadPoolExecutor(1) as pool:
        removals: list[Any] = []

        def remove(number: int, query: str) -> None:
            if 'LOCK' not in query and 'SET' not in query:
                made.before = None
                removals.append(pool.submit(store.remove, BUILD))
                until_blocked(made, number)

        made.before = remove
        answer = BUILD_READS[name](store)

        assert answer == complete
        removals[0].result(timeout=30)

    with pytest.raises(BuildGoneError, match=BUILD):
        _ = BUILD_READS[name](store)


@pytest.mark.parametrize('name', READS)
def test_a_database_failure_during_a_read_is_not_a_missing_build(made: Server, store: PostgresStore, name: str) -> None:
    built(store, SAMPLE)

    def end(number: int, query: str) -> None:
        if 'LOCK' in query:
            made.before = None
            made.end(number)

    made.before = end
    with pytest.raises(IndexStorageError):
        _ = BUILD_READS[name](store)


# Damage.


LOST_VECTORS = {
    'lost-record': 'DELETE FROM {{schema}}.records_{{build}} WHERE number = {number}',
    'lost-vectors': 'DELETE FROM {{schema}}.vectors_{{build}} WHERE record = {number}',
    'lost-one-vector': 'DELETE FROM {{schema}}.vectors_{{build}} WHERE record = {number} AND position = 1',
}


@pytest.mark.parametrize('words', [['alpha'], []], ids=['hybrid', 'vector'])
@pytest.mark.parametrize('number', range(3))
@pytest.mark.parametrize('damage', LOST_VECTORS)
def test_candidates_of_a_damaged_build_raise(
    made: Server, store: PostgresStore, damage: str, number: int, words: list[str]
) -> None:
    """Wherever the lost row was: the first, the last or in between."""
    built(store, [record(f'K{one}', cell('beta'), cell('alpha', kind=1)) for one in range(3)])
    _ = sql(made, LOST_VECTORS[damage].format(number=number))

    with pytest.raises(IndexStorageError, match=r'^The tables of the build do not match each other$'):
        _ = store.candidates(BUILD, words, pack(ALIGNED), ALL)
    with pytest.raises(IndexStorageError, match='has lost rows'):
        _ = store.counts(BUILD)


def test_a_build_that_loses_its_row_during_a_write_is_named(made: Server, store: PostgresStore) -> None:
    collection(store).create(BUILD, layout())

    def lose(_number: int, query: str) -> None:
        if 'written = written' in query:
            made.before = None
            _ = sql(made, 'DELETE FROM {schema}.builds')

    made.before = lose
    with pytest.raises(IndexStorageError, match=f'has lost what it knew about build {BUILD}'):
        store.write(BUILD, SAMPLE)


@pytest.mark.parametrize('number', range(3))
def test_a_word_in_a_field_that_has_no_vector_beside_it_is_damage(
    made: Server, store: PostgresStore, number: int
) -> None:
    """The number of vectors of the record is still right, so only the place of the word shows it."""
    built(store, [record(f'K{one}', cell('beta'), cell('alpha', kind=1)) for one in range(3)])
    _ = sql(made, 'UPDATE {schema}.fields_{build} SET position = 7 WHERE record = %s AND position = 1', number)

    with pytest.raises(IndexStorageError, match=r'^The tables of the build do not match each other$'):
        _ = store.candidates(BUILD, ['alpha'], pack(ALIGNED), ALL)


LOST_QUIETLY = {
    'words': "UPDATE {schema}.fields_{build} SET words = NULL WHERE text = 'alpha gamma'",
    'one-word': "UPDATE {schema}.fields_{build} SET words = ts_delete(words, 'gamma')",
    'name': 'UPDATE {schema}.fields_{build} SET name = NULL WHERE record = 0',
    'attributes': "UPDATE {schema}.records_{build} SET attributes = '{{}}' WHERE number = 0",
    'one-value': 'UPDATE {schema}.records_{build} SET attributes = \'{{"status": ["a"]}}\' WHERE number = 0',
    'field': 'DELETE FROM {schema}.fields_{build} WHERE position = 1',
    'embedding': 'UPDATE {schema}.vectors_{build} SET embedding = NULL WHERE record = 0',
    'statistics-of-a-word': "DELETE FROM {schema}.words_{build} WHERE word = 'gamma'",
}


@pytest.mark.parametrize('lost', LOST_QUIETLY)
def test_counts_notices_what_a_search_would_miss_without_an_error(
    made: Server, store: PostgresStore, lost: str
) -> None:
    built(store, [SAMPLE[0], replace(SAMPLE[1], attributes={'status': ('a', 'b')})])
    assert store.counts(BUILD) == Counts(records=2, fields=3, vectors=2)

    _ = sql(made, LOST_QUIETLY[lost])

    with pytest.raises(IndexStorageError, match='has lost rows'):
        _ = store.counts(BUILD)


@pytest.mark.parametrize(
    'lost',
    [
        'DELETE FROM {schema}.fields_{build} WHERE record = 0 AND position = 1',
        'DELETE FROM {schema}.vectors_{build} WHERE record = 0 AND position = 1',
        'DELETE FROM {schema}.records_{build} WHERE number = 0',
    ],
    ids=['field', 'vector', 'record'],
)
def test_a_build_that_lost_a_row_before_its_end_is_not_finished(made: Server, store: PostgresStore, lost: str) -> None:
    """The totals for ``counts`` are taken at the end, so they would not show the loss."""
    _ = store.replace_catalog('{}', None)
    store.create(BUILD, layout())
    store.write(BUILD, SAMPLE)
    _ = sql(made, lost)

    with pytest.raises(IndexStorageError, match=f'^Build {BUILD} has lost rows before it was finished$'):
        store.finish(BUILD)


def test_a_build_without_its_entry_is_damage_and_not_a_missing_build(made: Server, store: PostgresStore) -> None:
    built(store, SAMPLE)
    _ = sql(made, 'DELETE FROM {schema}.builds')

    for name in ('counts', 'words', 'candidates'):
        with pytest.raises(IndexStorageError, match=f'has lost what it knew about build {BUILD}'):
            _ = BUILD_READS[name](store)
    with pytest.raises(IndexStorageError, match=f'has lost what it knew about build {BUILD}'):
        store.write(BUILD, SAMPLE)


def test_scan_of_a_record_without_fields_raises(made: Server, store: PostgresStore) -> None:
    built(store, SAMPLE)
    _ = sql(made, 'DELETE FROM {schema}.fields_{build} WHERE record = 1')

    with pytest.raises(IndexStorageError, match=r'^A record of the build has lost its fields$'):
        _ = list(store.scan(BUILD))


def test_a_lost_table_is_damage_and_not_a_missing_build(made: Server, store: PostgresStore) -> None:
    built(store, SAMPLE)
    _ = sql(made, 'DROP TABLE {schema}.fields_{build}')

    for name in ('counts', 'scan', 'exact', 'words', 'candidates'):
        with pytest.raises(IndexStorageError, match='fields_'):
            _ = BUILD_READS[name](store)


@pytest.mark.parametrize('name', READS)
def test_a_lost_table_of_records_is_damage_and_not_a_missing_build(
    made: Server, store: PostgresStore, name: str
) -> None:
    built(store, SAMPLE)
    _ = sql(made, 'DROP TABLE {schema}.records_{build}')

    with pytest.raises(IndexStorageError, match='records_'):
        _ = BUILD_READS[name](store)
    store.remove(BUILD)

    with pytest.raises(BuildGoneError):
        _ = BUILD_READS[name](store)


def test_a_failed_start_of_a_write_is_remembered_by_the_handle(made: Server, store: PostgresStore) -> None:
    collection(store).create(BUILD, layout())

    def end(number: int, _: str) -> None:
        made.before = None
        made.end(number)

    made.before = end
    with pytest.raises(IndexStorageError):
        store.write(BUILD, SAMPLE)

    with pytest.raises(IndexStateError):
        store.finish(BUILD)


def test_an_error_does_not_show_stored_text(made: Server, store: PostgresStore) -> None:
    collection(store).create(BUILD, layout())
    stored = record('K1', cell('zebra words'), attributes={'status': ('zebra value',)})

    text = error_text(lambda: store.write(BUILD, [stored, stored]))

    assert 'duplicate key' in text, 'the reason helps an operator'
    assert 'zebra' not in text
    assert 'K1' not in text


def test_an_error_names_the_reason_that_a_driver_gives_on_its_first_line(made: Server, store: PostgresStore) -> None:
    """As psycopg and psycopg2 do. The driver of these tests gives the parts one by one."""
    built(store, SAMPLE)

    def fail(_: int, query: str) -> None:
        if 'count' in query:
            made.before = None
            raise pg8000.dbapi.DatabaseError('out of shared memory\nDETAIL:  Key (key)=(zebra)\nHINT:  none')

    made.before = fail
    with pytest.raises(IndexStorageError, match=r'failed: DatabaseError - out of shared memory$'):
        _ = store.counts(BUILD)


# Vectors.


def test_a_query_with_other_dimensions_is_refused(store: PostgresStore) -> None:
    built(store, SAMPLE)

    with pytest.raises(IndexCompatibilityError, match=r'^Query embedding dimensions do not match the build$'):
        _ = store.candidates(BUILD, [], pack((1.0, 0.0)), ALL)


def test_a_vector_with_other_dimensions_is_refused(store: PostgresStore) -> None:
    collection(store).create(BUILD, layout())

    with pytest.raises(IndexStorageError):
        store.write(BUILD, [record('K1', cell(vector=(1.0, 0.0)))])


def test_a_stored_vector_keeps_every_bit(made: Server, store: PostgresStore) -> None:
    """Through the text that the store sends."""
    vector = (0.1, 1 / 3, 1.17549435e-38, 3.4028235e38, -16777217.0, 1e-45)
    rows = [record('K1', cell(vector=vector))]
    built(store, rows, similarity='dot', dimensions=len(vector))

    [(stored,)] = sql(made, 'SELECT vector_send(embedding) FROM {schema}.vectors_{build}')

    big_endian = b''.join(pack((one,))[::-1] for one in vector)
    assert stored[4:] == big_endian  # after the numbers of dimensions and of flags


def test_word_search_and_counts_do_not_load_numpy(made: Server, store: PostgresStore) -> None:
    built(store, SAMPLE)
    code = """
import sys
from postgres_client import connect
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.store import Filter
address, schema, build = sys.argv[1:]
store = PostgresStore(lambda: connect(address), schema)
assert store.counts(build).records == 2
assert len(list(store.words(build, ['alpha'], Filter()))) == 2
assert 'numpy' not in sys.modules
"""

    done = subprocess.run(  # noqa: S603 - fixed code
        [sys.executable, '-c', code, made.address, made.schemas[0], BUILD],
        cwd=Path(__file__).parent,  # for the import of the connection
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )

    assert done.returncode == 0, done.stderr


def test_the_store_imports_no_client() -> None:
    code = 'import sys, terminology_semantic_index.postgres_store; assert not {"pg8000", "psycopg", "psycopg2"} & {*sys.modules}'

    done = subprocess.run([sys.executable, '-c', code], capture_output=True, check=False, text=True, timeout=60)  # noqa: S603

    assert done.returncode == 0, done.stderr


# Lexical scores.


def test_a_word_with_a_quote_or_a_backslash_is_stored_and_found_as_it_is(store: PostgresStore) -> None:
    """The engine makes no such word. If one came, it must not become a part of a statement."""
    words = ("o'k", 'a\\b', "\\'", 'ok', 'ab')
    built(store, [record(f'K{at}', replace(cell(), words=(word,))) for at, word in enumerate(words)])

    for at, word in enumerate(words):
        assert [one.key for one, _, _ in hits(store, word)] == [f'K{at}'], word


def made_up_texts(count: int) -> list[str]:
    """Texts of 1 to 40 words. A word is the more common the lower its number."""
    draw = random.Random(5)  # noqa: S311 - the same texts in every run
    return [
        ' '.join(f'w{int(draw.paretovariate(0.6)) % 500}' for _ in range(draw.choice((1, 2, 3, 5, 12, 40))))
        for _ in range(count)
    ]


def bm25_of_sqlite(texts: list[str], words: list[str]) -> dict[str, float]:
    with closing(sqlite3.connect(':memory:')) as conn:
        _ = conn.execute("CREATE VIRTUAL TABLE texts USING fts5(words, tokenize = 'ascii')")
        _ = conn.executemany('INSERT INTO texts(rowid, words) VALUES (?, ?)', enumerate(texts))
        query = ' OR '.join(f'"{word}"' for word in words)
        found = conn.execute('SELECT rowid, -bm25(texts) FROM texts WHERE texts MATCH ?', (query,))
        return {f'K{at:05}': score for at, score in found}


@pytest.mark.parametrize(
    'words', [['w1'], ['w7', 'w1', 'w300'], ['w2', 'w3', 'w2'], ['w90', 'none'], [f'w{one}' for one in range(64)]]
)
def test_lexical_scores_are_those_of_sqlite(store: PostgresStore, words: list[str]) -> None:
    """Also for a word in more than half of the texts, a word that comes twice and a word that no text holds."""
    texts = made_up_texts(600)
    built(store, [record(f'K{at:05}', cell(text)) for at, text in enumerate(texts)])

    found = {one.key: score for one, _, score in hits(store, *words)}

    assert found == pytest.approx(bm25_of_sqlite(texts, words), rel=1e-12)
    assert found


def test_a_word_in_exactly_half_of_the_fields_has_a_small_score(store: PostgresStore) -> None:
    """Its weight would be 0, and a field that holds it no better than one that does not."""
    texts = ['alpha', 'alpha beta', 'beta gamma', 'delta']
    built(store, [record(f'K{at:05}', cell(text)) for at, text in enumerate(texts)])

    found = {one.key: score for one, _, score in hits(store, 'alpha')}

    assert found == pytest.approx(bm25_of_sqlite(texts, ['alpha']), rel=1e-12)
    assert min(found.values()) > 0


def test_a_word_counts_up_to_256_times_in_a_field(store: PostgresStore) -> None:
    """PostgreSQL keeps no more places of a word. The field still has its whole length."""
    texts = [' '.join(['often'] * times + ['other'] * (400 - times)) for times in (255, 256, 257, 400)]
    built(store, [record(f'K{at}', cell(text)) for at, text in enumerate([*texts, *['pear'] * 9])])

    scores = [score for _, _, score in hits(store, 'often')]

    assert scores[0] < scores[1] == scores[2] == scores[3]


def test_the_ranking_names_formula_search_and_major_version(made: Server, store: PostgresStore) -> None:
    [(major,)] = made.execute("SELECT current_setting('server_version_num')::integer / 10000")

    assert store.ranking == f'postgresql/1 words=bm25 search=exact server={major}'


def test_the_recorded_scores_belong_to_the_number_of_the_ranking(store: PostgresStore) -> None:
    """A change of these numbers needs a new number in ``ranking``."""
    rows = [
        record('K1', cell('alpha beta', vector=(0.6, 0.8, 0.0)), cell('alpha alpha gamma', kind=1, vector=None)),
        record('K2', cell('beta delta delta delta', vector=(-1.0, 2.0, 2.0))),
        record('K3', cell('epsilon', vector=(0.0, 0.0, 0.0))),
        record('K4', cell('zeta eta theta', vector=(0.0, 0.0, 3.0))),
    ]
    built(store, rows)

    found = table(store, ['alpha', 'delta'], (1.0, 1.0, 0.0))

    assert store.ranking.startswith('postgresql/1 ')
    assert [(row[0].key, row[1]) for row in found] == [('K1', 0), ('K1', 1), ('K2', 0), ('K3', 0), ('K4', 0)]
    lexical, similarity = [row[2] for row in found], [row[3] for row in found]
    assert lexical == [
        pytest.approx(0.3715484929485209, rel=1e-12),
        pytest.approx(0.4434611044869442, rel=1e-12),
        pytest.approx(1.5477985938870906, rel=1e-12),
        None,
        None,
    ]
    assert similarity == [
        pytest.approx(0.98994949366, abs=1e-6),
        None,
        pytest.approx(0.23570226040, abs=1e-6),
        0.0,
        0.0,
    ]


def test_a_field_without_words_counts_for_the_scores(store: PostgresStore) -> None:
    """As in SQLite: a searched text that holds no word is a text, one that is not searched is none."""
    fields = [cell('alpha'), cell('beta gamma', kind=1), replace(cell('--', kind=2), words=())]
    built(store, [record('K1', *fields, cell('alpha', kind=3, searched=False))])

    [(_, _, score)] = hits(store, 'alpha')

    # Three texts, one holds the word, one word long where the average is one.
    assert score == pytest.approx(math.log((3 - 1 + 0.5) / (1 + 0.5)) * 2.2 / (1 + 1.2))


def test_nothing_is_abandoned_or_known_to_be(store: PostgresStore) -> None:
    with store.lease(NOT_BUILT):
        assert store.is_abandoned(NOT_BUILT) is None


# Searching without sending every field: the pages, what is sent, one read, and damage.


class Written(EmbeddingProvider):
    """Vectors of 8 numbers that depend on the text alone, with a few texts that share one and a few of zeros."""

    name = 'written'
    model = 'written-8'
    revision = '1'

    def __init__(self, similarity: Similarity) -> None:
        self.similarity = similarity

    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        if text == 'void':
            return [0.0] * 8
        if text in {'crowd', 'crowded'}:
            return [3.0] * 8
        draw = random.Random(text)  # noqa: S311 - the same vector each time
        return [draw.gauss(0, 1) for _ in range(8)]


KINDS = (
    TextKind(name='name', required=True, single=True, exact=True),
    TextKind(name='synonym'),
    TextKind(name='definition'),
    TextKind(name='note', words=False),  # fields without words
    TextKind(name='code', embedded=False),  # fields without a vector
)
MADE_UP = Profile(kinds=KINDS, policies={'made-up': TextPolicy(name='1')}, attributes=('status', 'group'))
RECORDS = 1500


def notes(one: int) -> list[str]:
    """The text without words of the record with this number, if it has one."""
    if one % 37 == 0:
        return ['crowded']
    if one % 211 == 3:
        return ['void']
    return [f'note {one}'] if one % 2 else []


def made_up() -> list[SourceRecord]:
    """Some 4,500 fields. 15 records are named ``twin``, 41 share the vector of ``crowd``."""
    draw = random.Random(5)  # noqa: S311 - the same records each time
    words = [f'w{one}' for one in range(400)]
    rows: list[SourceRecord] = []
    for one in range(RECORDS):
        phrase = f'{draw.choice(words)} {draw.choice(words)}' + (' common' if one % 10 else '')
        texts = [('name', 'twin' if one % 100 == 0 else f'name{one} {draw.choice(words)}')]
        if one % 3 == 0:  # written before the synonym with the same words and vector, which has to win
            texts.append(('definition', phrase))
        texts.append(('synonym', phrase))
        texts += [('note', note) for note in notes(one)]
        if one % 90 == 1:
            texts.append(('code', 'rare'))
        attributes = {'status': ('rare' if one % 150 == 7 else 'live',), 'group': ('abc'[one % 3],)}
        rows.append(SourceRecord(f'R{one:05}', tuple(texts), payload={}, attributes=attributes))
    return rows


class OnlyStore:
    """The store as one that offers only the methods of ``Store``, so the engine asks it for every field."""

    def __init__(self, store: PostgresStore) -> None:
        self._store = store

    def __getattr__(self, name: str) -> Any:
        if name not in vars(Store):
            raise AttributeError(name)
        return getattr(self._store, name)


@pytest.fixture(scope='module')
def filled_stores() -> Iterator[tuple[Server, dict[Similarity, PostgresStore]]]:
    """A collection with an active build for each similarity. The tests only read them."""
    made = Server(server())
    try:
        stores: dict[Similarity, PostgresStore] = {}
        for similarity in ('cosine', 'dot'):
            stores[similarity] = PostgresStore(made.connect, made.schema())
            index = SemanticIndex(stores[similarity], Written(similarity))
            manifest = index.build(made_up(), [SourceRelease('made-up', '1', '2026-01-01')], MADE_UP, kind='sample')
            _ = index.activate(manifest.build_id)
        yield made, stores
    finally:
        made.close()


@dataclass(frozen=True, kw_only=True)
class Case:
    query: str
    limit: int = 10
    offset: int = 0
    condition: Filter = ALL
    similarity: Similarity = 'cosine'
    lexical_weight: float = 0.3
    # The number of hits, the same in both modes.
    hits: int = 10

    def page(self, store: Any, mode: Mode, **asked: Any) -> Page:
        ranking = Ranking(lexical_weight=self.lexical_weight, vector_weight=1 - self.lexical_weight)
        index = SemanticIndex(store, Written(self.similarity), ranking=ranking)
        asked = {'limit': self.limit, 'offset': self.offset, 'condition': self.condition} | asked
        return index.search_page(self.query, mode=mode, **asked)


def only_status(*values: str) -> Filter:
    return Filter(any_of={'status': values})


PAGES = {
    'no word of the query is held': Case(query='nobody'),
    'a word of few fields': Case(query='w7'),
    'a word of most fields': Case(query='common'),
    'a word asked twice': Case(query='w7 w7 w8'),
    'a later page': Case(query='w7', offset=40),
    'the last record': Case(query='w7', offset=RECORDS - 1, hits=1),
    'beyond the end': Case(query='w7', offset=RECORDS + 10, hits=0),
    'a limit larger than the build': Case(query='w7', limit=RECORDS + 10, hits=RECORDS),
    'any of': Case(query='w7', condition=Filter(any_of={'group': ('a',)})),
    'none of': Case(query='w7', condition=Filter(none_of={'group': ('a',)})),
    'both': Case(query='w7', condition=Filter(any_of={'group': ('a', 'b')}, none_of={'status': ('rare',)})),
    'nothing passes': Case(query='w7', condition=only_status('unknown'), hits=0),
    'few pass': Case(query='w7', condition=only_status('rare')),
    'nearly all pass': Case(query='w7', condition=Filter(none_of={'status': ('rare',)})),
    'many equal scores at the edge': Case(query='crowd'),
    'many equal scores at both edges': Case(query='crowd', offset=15),
    'more exact matches than the page holds': Case(query='twin'),
    'from the exact matches into the others': Case(query='twin', offset=10),
    'all similarities equal, with a query of zeros': Case(query='void'),
    'dot': Case(query='w7', similarity='dot'),
    'dot with equal scores': Case(query='crowd', similarity='dot', offset=15),
    'dot with a query of zeros': Case(query='void', similarity='dot'),
    'words alone decide': Case(query='w7', lexical_weight=1.0),
    'words alone decide, and few fields hold one': Case(query='rare', lexical_weight=1.0, limit=40, hits=40),
    'words alone decide, and no field holds one': Case(query='nobody', lexical_weight=1.0),
    'vectors alone decide': Case(query='w7', lexical_weight=0.0),
}


def shown(page: Page) -> list[tuple[object, ...]]:
    return [(hit.record.key, hit.record.source, hit.rank, hit.matched_on) for hit in page.hits]


def scores(page: Page) -> list[float]:
    return [score for hit in page.hits for score in (hit.score, hit.lexical, hit.vector)]


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
@pytest.mark.parametrize('name', PAGES)
def test_a_page_is_the_same_as_when_every_field_is_sent(
    filled_stores: tuple[Server, dict[Similarity, PostgresStore]], name: str, mode: Mode
) -> None:
    case = PAGES[name]
    store = filled_stores[1][case.similarity]
    expected = case.page(OnlyStore(store), mode)

    page = case.page(store, mode)

    assert len(expected.hits) == case.hits
    assert shown(page) == shown(expected)
    assert scores(page) == pytest.approx(scores(expected), abs=1e-6)
    assert page.total == expected.total


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
def test_the_cases_of_equal_scores_cut_between_equal_ones(
    filled_stores: tuple[Server, dict[Similarity, PostgresStore]], mode: Mode
) -> None:
    for name in ('many equal scores at the edge', 'dot with equal scores'):
        case = PAGES[name]
        page = case.page(OnlyStore(filled_stores[1][case.similarity]), mode, limit=case.limit + 1)

        assert page.hits[-1].score == page.hits[-2].score, name


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
def test_a_search_has_the_server_send_only_a_part_of_the_fields(
    filled_stores: tuple[Server, dict[Similarity, PostgresStore]], mode: Mode
) -> None:
    made, stores = filled_stores
    store = PostgresStore(made.connect, made.schemas[0])  # the cosine build, on a handle of its own to watch
    assert store.catalog_version() == stores['cosine'].catalog_version()
    original = getattr(store, 'narrow', None)
    assert original is not None, "the store has no 'narrow'"
    sent: list[int] = []

    @contextmanager
    def watched(*search: Any) -> Iterator[Any]:
        with original(*search) as read:

            def nearest(fields: int) -> Any:
                answer = read.nearest(fields)
                sent.append(len(answer.record))
                return answer

            yield SimpleNamespace(nearest=nearest, identify=read.identify)

    setattr(store, 'narrow', watched)  # noqa: B010
    setattr(store, 'candidates', lambda *search: pytest.fail('the search asked for every field'))  # noqa: B010

    page = PAGES['no word of the query is held'].page(store, mode)

    assert len(page.hits) == 10
    assert sent, 'the search did not ask for the nearest fields'
    assert sum(sent) < 2000, f'{sent} fields were sent of some 4,500'


def test_one_search_is_one_read_that_a_removal_waits_for(made: Server, store: PostgresStore) -> None:
    built(store, SAMPLE)
    other = PostgresStore(made.connect, made.schemas[0])
    readers: list[int] = []

    def lend() -> Any:
        # With a limit: a second read in the same search would wait behind the removal for ever.
        connection = connect(made.address, lock_timeout='20s')
        readers.append(process(connection))
        return connection

    searched = PostgresStore(lend, made.schemas[0])
    with ThreadPoolExecutor(1) as pool:
        with narrow(searched) as asked:
            found = asked.nearest(10)
            removal = pool.submit(other.remove, BUILD)
            until_blocked(made, readers[0])

            names = asked.identify([of for of, _ in by_record(found)])
        removal.result(timeout=30)

    assert sorted(names) == [rid('K1'), rid('K2')]
    assert len(readers) == 1, 'one search, one connection'


def spread() -> list[RecordRow]:
    """2,000 records with three fields, and one record with 200, so that sums of large numbers have many parts."""
    rows = [
        record(
            f'K{one:05}',
            cell('apple' if one == 499 else 'fig', vector=turned(one / 1000)),
            cell('fig', kind=1, vector=turned(one / 1000 + 0.0003)),
            cell('fig', kind=2, vector=turned(one / 1000 + 0.0006)),
            attributes={'status': ('old' if one % 100 == 1 else 'active',)},
        )
        for one in range(2000)
    ]
    return [*rows, record('Z', *(cell('fig', kind=one % 100, vector=turned(2.5)) for one in range(200)))]


# Numbers follow the order of writing, which `built` turns round: record 7 is one of the furthest from the query, and
# record 1501 is ``K00499``, the only one with ``apple``. Both pass the filter.
_LOSE = 'DELETE FROM {schema}.vectors_{build} WHERE record = 7 AND position = 1'
_ADD = (
    'INSERT INTO {schema}.vectors_{build} SELECT record, 9, kind, embedding FROM {schema}.vectors_{build} '
    'WHERE record = 1501 AND position = 1'
)
DAMAGE = {
    'a lost row of vectors': (_LOSE,),
    'a row too many': (_ADD,),
    'a row lost in one record and one too many in another': (_LOSE, _ADD),
    'a row at another position than the field with the word': (
        'UPDATE {schema}.vectors_{build} SET position = 9 WHERE record = 1501 AND position = 0',
    ),
    'a lost record': ('DELETE FROM {schema}.records_{build} WHERE number = 7',),
}
NOT_OLD = Filter(none_of={'status': ('old',)})


def apple_nearest(store: PostgresStore, condition: Filter) -> Any:
    with narrow(store, ['apple'], condition) as asked:
        return asked.nearest(32)


@pytest.mark.parametrize(
    ('name', 'filtered'),
    [(name, filtered) for name in DAMAGE for filtered in (False, True) if not (filtered and name == 'a lost record')],
)
def test_damage_is_an_error_also_among_the_fields_that_are_not_sent(
    made: Server, store: PostgresStore, name: str, filtered: bool
) -> None:
    condition = NOT_OLD if filtered else ALL
    built(store, spread())
    before = apple_nearest(store, condition)
    assert len(before.record) < 2000, 'the damaged record would be sent'
    assert sql(made, 'SELECT key FROM {schema}.records_{build} WHERE number = 1501') == [('K00499',)]
    for statement in DAMAGE[name]:
        _ = sql(made, statement)

    with pytest.raises(IndexStorageError) as refused:
        _ = apple_nearest(store, condition)

    assert not isinstance(refused.value, BuildGoneError)


def test_the_bounds_are_exact_over_a_connection_that_rounds_numbers(made: Server, store: PostgresStore) -> None:
    built(store, spread())
    every = store.candidates(BUILD, [], pack(ALIGNED), ALL).similarity
    rounding = PostgresStore(lambda: connect(made.address, extra_float_digits='-15'), made.schemas[0])

    with narrow(rounding) as asked:
        found = asked.nearest(32)

    assert (found.lowest, found.highest) == (float(every.min()), float(every.max()))
    assert found.threshold == float(np.float32(found.threshold))
    assert int((every >= found.threshold).sum()) <= len(found.record), 'a field at the threshold or above is missing'


def test_a_vector_with_other_dimensions_is_refused_by_a_narrowed_search(store: PostgresStore) -> None:
    built(store, SAMPLE)

    with pytest.raises(IndexCompatibilityError, match='dimensions'), narrow(store, query=(1.0, 0.0)) as asked:
        _ = asked.nearest(10)
