"""The PostgreSQL store: every check of the conformance suite, and what only this store promises.

Needs a server, see ``postgres_subject``. Damage is made with SQL, as another program would.
"""

from __future__ import annotations

from collections import namedtuple
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Sequence
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from contextlib import contextmanager
from contextlib import suppress
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
from enum import Enum
import json
import math
import os
from pathlib import Path
import random
import re
import socket
import sqlite3
import ssl
import subprocess
import sys
import textwrap
import time
import traceback
import tracemalloc
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override
from urllib.parse import unquote
from urllib.parse import urlsplit
import uuid

import numpy as np
import pg8000.dbapi  # pyright: ignore[reportMissingTypeStubs] - it has none
import pytest

from postgres_client import OWNER
from postgres_client import connect
from postgres_previous_wheel import Written
from postgres_previous_wheel import wire_page
from postgres_subject import Server
from postgres_subject import WatchedCursor
from postgres_subject import postgres_subject
from postgres_subject import process
from postgres_subject import server
from store_contract import ALIGNED
from store_contract import ALL
from store_contract import BUILD
from store_contract import CHECKS
from store_contract import EVERY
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
from terminology_semantic_index import errors
from terminology_semantic_index import postgres_store
from terminology_semantic_index.catalog import Counts
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import StoreLockedError
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.postgres_scan import NarrowedScan
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.store import EVERY_FIELD
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import CatalogConflictError
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import Store
from terminology_semantic_index.words import split_words
from test_comparison import asked as judgment
from test_comparison import questions_of

if TYPE_CHECKING:
    from terminology_semantic_index.embeddings import Similarity
    from terminology_semantic_index.fusion import Mode
    from terminology_semantic_index.results import Page
    from terminology_semantic_index.store import Candidates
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
    return PostgresStore(made.connect, made.schema(), role=OWNER)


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
        _ = PostgresStore(unused, schema, role=OWNER)


@pytest.mark.parametrize('schema', ['a', '_', 'x' * 63, 'terms_2', 'order'])
def test_the_location_names_the_schema(schema: str) -> None:
    assert PostgresStore(unused, schema, role=OWNER).location == f'PostgreSQL schema {schema}'


@pytest.mark.parametrize('build', ['', 'A' * 32, '0' * 31, '0' * 33, "0'; DROP TABLE x; --".ljust(32), '0' * 32 + '\n'])
@pytest.mark.parametrize('name', ['create', 'write', 'finish', 'remove', 'narrow', *READS])
def test_only_a_hexadecimal_build_id_becomes_part_of_a_statement(name: str, build: str) -> None:
    store = PostgresStore(unused, 'terms', role=OWNER)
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

    text = error_text(lambda: OPERATIONS[operation](PostgresStore(refuse, 'terms', role=OWNER)))

    assert 'IndexStorageError: No connection' in text and 'PostgreSQL schema terms' in text
    assert 'InterfaceError' in text, 'the kind of the failure helps an operator'
    assert not leaked([secret, 'someone'], text), text


def test_a_failure_of_the_caller_s_own_function_is_passed_on() -> None:
    def refuse() -> Any:
        raise KeyError('no such secret')

    with pytest.raises(KeyError, match='no such secret'):
        _ = PostgresStore(refuse, 'terms', role=OWNER).read_catalog()


@pytest.mark.parametrize('operation', OPERATIONS)
def test_a_connection_that_commits_every_statement_is_refused(made: Server, operation: str) -> None:
    schema = made.schema()

    def committing() -> Any:
        connection = made.connect()
        connection.autocommit = True
        return connection

    with pytest.raises(IndexStorageError, match='autocommit'):
        _ = OPERATIONS[operation](PostgresStore(committing, schema, role=OWNER))

    assert PostgresStore(made.connect, schema, role=OWNER).read_catalog() is None


@pytest.mark.parametrize('operation', OPERATIONS)
def test_a_percent_sign_in_a_statement_only_marks_a_parameter(made: Server, operation: str) -> None:
    """The driver of these tests accepts others, but psycopg and psycopg2 refuse them."""
    schema = made.schema()
    built(PostgresStore(made.connect, schema, role=OWNER), SAMPLE)
    statements: list[str] = []
    made.before = lambda _, query: statements.append(query)

    with suppress(IndexStateError):
        _ = OPERATIONS[operation](PostgresStore(made.connect, schema, role=OWNER))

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
    built(PostgresStore(made.connect, schema, role=OWNER), SAMPLE)
    with suppress(IndexStateError):  # a refusal closes it as well
        _ = OPERATIONS[operation](PostgresStore(lend, schema, role=OWNER))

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
    'exact with filter': lambda store: store.exact(BUILD, 'alpha', SOME, EVERY),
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
    built(PostgresStore(made.connect, schema, role=OWNER), SAMPLE)
    notices: list[dict[bytes, bytes]] = []

    def explained() -> Any:
        connection = connect(made.address, **PLANS)
        connection.notices = notices
        return connection

    _ = PLANNED[name](PostgresStore(explained, schema, role=OWNER))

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
    """As a pool lends it: the same one again and again, with the strictest isolation."""
    schema = made.schema()
    with closing(connect(made.address, default_transaction_isolation='serializable')) as connection:

        def lend() -> Any:
            return Lent(connection, connection.rollback)

        store = PostgresStore(lend, schema, role=OWNER)
        other = PostgresStore(made.connect, schema, role=OWNER)
        first = store.replace_catalog('first', None)
        cursor = connection.cursor()
        cursor.execute(f'SELECT document FROM {schema}.catalog')  # noqa: S608
        assert cursor.fetchone()[0] == 'first'
        connection.rollback()  # as a user of the pool must end what it began

        second = other.replace_catalog('second', first)

        assert store.catalog_version() == second
        built(store, SAMPLE)
        for name, read in BUILD_READS.items():
            assert read(store) == read(other), name


def test_a_lost_race_is_a_conflict_in_a_database_with_strict_isolation(made: Server) -> None:
    """There, PostgreSQL would refuse the second writer with an error of its own."""

    schema = made.schema()
    store = PostgresStore(
        lambda: connect(made.address, default_transaction_isolation='serializable'), schema, role=OWNER
    )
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
    first, late = (
        PostgresStore(made.connect, schema, role=OWNER),
        PostgresStore(lambda: connect(made.address), schema, role=OWNER),
    )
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


def test_a_session_that_has_looked_for_the_collection_sees_that_another_one_created_it(made: Server) -> None:
    """The server keeps for a session, such as one of a pool, that a table is not there."""
    schema = made.schema()
    with ThreadPoolExecutor(1) as pool, closing(connect(made.address)) as kept:
        late = PostgresStore(lambda: cast('Any', Lent(kept, kept.rollback)), schema, role=OWNER)
        assert late.read_catalog() is None
        first = PostgresStore(made.connect, schema, role=OWNER)
        started: list[Future[str]] = []

        def begin_another(number: int, query: str) -> None:
            if query.startswith('INSERT'):  # the tables are made, but not committed yet
                made.before = None
                started.append(pool.submit(late.replace_catalog, 'late', None))
                until_blocked(made, number)

        made.before = begin_another
        _ = first.replace_catalog('first', None)

        with pytest.raises(CatalogConflictError, match='exists already'):
            _ = started[0].result(timeout=30)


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
    store = PostgresStore(lambda: connect(made.address, name), 'terms', role=OWNER)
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
        store = PostgresStore(lambda: connect(made.address, name), schema, role=OWNER)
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
        _ = PostgresStore(made.connect, made.schema(), role=OWNER).replace_catalog('first', None)

    assert str(refused.value) == f'The index needs {what} 99.9 or later; this server has {major}.{minor}'
    # The lowest version itself is good.
    monkeypatch.setattr(postgres_store, minimum, (int(major), int(minor)))
    assert PostgresStore(made.connect, made.schema(), role=OWNER).replace_catalog('first', None)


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
        reader = PostgresStore(made.connect, role, role=role)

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

    assert dict(store.exact(BUILD, text, ALL, EVERY)) == {}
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

    assert dict(store.exact(BUILD, long, Filter(any_of={'status': (long,)}), EVERY)) == {rid('K1'): 0}
    assert dict(store.exact(BUILD, long[:-1], ALL, EVERY)) == {}


def test_a_large_write_is_stored_whole(store: PostgresStore) -> None:
    """More records than one statement takes, each with the fields that belong to it."""
    count = postgres_store.CHUNK + 1
    rows = [record(f'K{at:05}', cell(f'w{at}', name=f'n{at}'), cell(f'v{at}', kind=1)) for at in range(count)]
    built(store, rows)

    assert store.counts(BUILD) == Counts(records=count, fields=2 * count, vectors=2 * count)
    for at in (0, 1, count - 2, count - 1):
        assert [(one.key, kind) for one, kind, _ in hits(store, f'v{at}')] == [(f'K{at:05}', 1)]
        assert dict(store.exact(BUILD, f'n{at}', ALL, EVERY)) == {rid(f'K{at:05}'): 0}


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


def test_scores_do_not_depend_on_how_many_digits_the_connection_asks_for(made: Server) -> None:
    schema = made.schema()
    built(
        PostgresStore(made.connect, schema, role=OWNER),
        [record(f'K{one}', cell('alpha' + ' beta' * one)) for one in range(9)],
    )

    few = PostgresStore(lambda: connect(made.address, extra_float_digits='-15'), schema, role=OWNER)

    assert table(few, ['alpha']) == table(PostgresStore(made.connect, schema, role=OWNER), ['alpha'])
    assert hits(few, 'alpha') == hits(PostgresStore(made.connect, schema, role=OWNER), 'alpha')


def test_vectors_are_compared_also_if_the_server_sends_binary_data_in_another_form(made: Server) -> None:
    usual = new_collection(made)
    other = PostgresStore(lambda: connect(made.address, bytea_output='escape'), made.schemas[0], role=OWNER)

    assert table(other, ['alpha']) == table(usual, ['alpha'])


@pytest.mark.parametrize('name', ['UTF8', 'utf-8', 'Unicode', 'UNICODE'])
def test_every_name_of_utf_8_is_accepted_for_the_connection(made: Server, store: PostgresStore, name: str) -> None:
    built(store, SAMPLE)

    def named() -> Any:
        connection = made.connect()
        connection.cursor().execute(f"SET client_encoding = '{name}'")
        connection.commit()
        return connection

    assert len(table(PostgresStore(named, made.schemas[0], role=OWNER), ['alpha'])) == len(table(store, ['alpha']))


# A removal while a read runs.


@pytest.mark.parametrize('name', READS)
def test_a_removal_waits_for_a_read_that_began(made: Server, store: PostgresStore, name: str) -> None:
    """The read holds its tables before its first query. The removal starts before its last one."""
    built(store, SAMPLE)
    complete = BUILD_READS[name](store)
    with ThreadPoolExecutor(1) as pool:
        removals: list[Any] = []

        def remove(number: int, query: str) -> None:
            if not query.startswith(('LOCK', 'SET', 'SHOW')):  # which take no snapshot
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

    with pytest.raises(IndexStorageError, match=r'^The tables of the build do not match each other'):
        _ = store.candidates(BUILD, words, pack(ALIGNED), ALL)
    with pytest.raises(IndexStorageError, match='has lost rows'):
        _ = store.counts(BUILD)


DAMAGED_VALUES = {
    'totals-no-json': "totals = 'x'",
    'totals-nothing': 'totals = NULL',
    'totals-nested': "totals = repeat('[', 200000)",
    'totals-a-list': "totals = '[]'",
    'similarity': "similarity = 'x'",
    'fields-with-words': 'searched = -7',
}


@pytest.mark.parametrize('damage', DAMAGED_VALUES)
def test_a_damaged_value_of_a_build_is_a_storage_error(made: Server, store: PostgresStore, damage: str) -> None:
    built(store, SAMPLE)
    _ = sql(made, f'UPDATE {{schema}}.builds SET {DAMAGED_VALUES[damage]}')  # noqa: S608 - texts of this test

    with pytest.raises(IndexStorageError) as raised:
        _ = store.counts(BUILD), table(store, ['alpha'])

    assert raised.value.location is not None


def test_a_search_in_a_build_with_an_unknown_similarity_names_the_build(made: Server, store: PostgresStore) -> None:
    built(store, SAMPLE)
    _ = sql(made, "UPDATE {schema}.builds SET similarity = 'x'")

    with pytest.raises(IndexStorageError, match=f'build {BUILD} is damaged'):
        _ = store.candidates(BUILD, [], pack(ALIGNED), ALL)


@pytest.mark.parametrize(
    'error', [TimeoutError, ConnectionResetError, ssl.SSLCertVerificationError, socket.gaierror, OSError]
)
def test_no_answer_while_the_driver_connects_is_a_storage_error(error: type[OSError]) -> None:
    """pg8000 gives the error of the socket as it is."""

    def silent() -> Any:
        raise error('timed out at postgresql://someone:not-a-word@localhost/x')

    with pytest.raises(IndexStorageError, match=rf'^No connection: {error.__name__} ') as raised:
        _ = PostgresStore(silent, 'terms', role=OWNER).read_catalog()

    assert 'not-a-word' not in ''.join(traceback.format_exception(raised.value))


@pytest.mark.parametrize(
    'error',
    [
        FileNotFoundError(2, 'none', '/run/password'),
        FileNotFoundError(2, 'none'),
        PermissionError(13, 'no', '/run/password'),
    ],
)
def test_a_file_that_the_function_connect_cannot_read_stays_its_own_error(error: OSError) -> None:
    """Python names the file of a password, and not that of a certificate."""

    def connect() -> Any:
        raise error

    with pytest.raises(OSError) as raised:
        _ = PostgresStore(connect, 'terms', role=OWNER).read_catalog()

    assert raised.value is error


def test_a_lost_connection_during_a_statement_does_not_show_its_text(made: Server, store: PostgresStore) -> None:
    """Only what the database says is quoted. A tunnel or a pool can put an address into its error."""
    built(store, SAMPLE)

    def lost(_number: int, query: str) -> None:
        if 'SELECT totals' in query:
            made.before = None
            raise ConnectionResetError('at postgresql://someone:not-a-word@localhost/x')

    made.before = lost
    with pytest.raises(IndexStorageError, match=r'^The database failed: ConnectionResetError \(') as raised:
        _ = store.counts(BUILD)

    assert 'not-a-word' not in ''.join(traceback.format_exception(raised.value))


def test_the_name_of_a_schema_can_be_a_member_of_an_enum() -> None:
    class Name(str, Enum):  # noqa: UP042 - ``StrEnum`` shows its value
        TERMS = 'terms'

    connect = cast('Any', object)

    assert (
        PostgresStore(connect, Name.TERMS, role=OWNER).location == PostgresStore(connect, 'terms', role=OWNER).location
    )


def test_a_high_number_of_a_record_takes_no_memory(made: Server, store: PostgresStore) -> None:
    """Whoever can change a number could otherwise make each search take as much memory as they want."""
    built(store, SAMPLE)
    answer = table(store, ['alpha'])
    for name, column in {'records': 'number', 'fields': 'record', 'vectors': 'record'}.items():
        _ = sql(made, f'UPDATE {{schema}}.{name}_{{build}} SET {column} = 200000000 WHERE {column} = 1')  # noqa: S608 - names of this test

    tracemalloc.start()
    try:
        found = table(store, ['alpha'])
        _, most = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert found == answer
    assert most < 10_000_000


def test_a_scan_of_large_payloads_holds_few_of_them_in_memory(store: PostgresStore) -> None:
    """Up to 2,048 records came at once, so a new build from an old one could need some GB."""
    payload = f'"{"x" * 200_000}"'
    built(store, [replace(record(f'K{at:03}', cell('alpha')), payload=payload) for at in range(300)])

    tracemalloc.start()
    try:
        assert sum(len(row.payload) for row in store.scan(BUILD)) == 300 * len(payload)
        _, most = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert most < 300 * len(payload)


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

    with pytest.raises(IndexStorageError, match=r'^The tables of the build do not match each other'):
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

    with pytest.raises(IndexStorageError, match=f'^Build {BUILD} has lost rows before it was finished'):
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

    with pytest.raises(IndexStorageError, match=r'^A record of the build has lost its fields'):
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
    stored = record('zebra key', cell('zebra words'), attributes={'status': ('zebra value',)})

    text = error_text(lambda: store.write(BUILD, [stored, stored]))

    assert 'duplicate key' in text, 'the reason helps an operator'
    assert 'zebra' not in text


def test_an_error_names_the_reason_that_a_driver_gives_on_its_first_line(made: Server, store: PostgresStore) -> None:
    """As psycopg and psycopg2 do. The driver of these tests gives the parts one by one."""
    built(store, SAMPLE)

    def fail(_: int, query: str) -> None:
        if 'count' in query:
            made.before = None
            raise pg8000.dbapi.DatabaseError('out of shared memory\nDETAIL:  Key (key)=(zebra)\nHINT:  none')

    made.before = fail
    with pytest.raises(
        IndexStorageError, match=r'failed: DatabaseError - out of shared memory( \(PostgreSQL schema \w+\))?$'
    ):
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
from postgres_client import OWNER, connect
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.store import Filter
address, schema, build = sys.argv[1:]
store = PostgresStore(lambda: connect(address), schema, role=OWNER)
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
            stores[similarity] = PostgresStore(made.connect, made.schema(), role=OWNER)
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


def page_facts(page: Page) -> tuple[list[tuple[object, ...]], bytes, int]:
    return shown(page), np.asarray(scores(page), dtype='>f8').tobytes(), page.total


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
    assert page_facts(page) == page_facts(expected)


def test_a_narrowed_scan_without_shared_memory_samples_again_in_a_fresh_transaction(
    filled_stores: tuple[Server, dict[Similarity, PostgresStore]], monkeypatch: pytest.MonkeyPatch
) -> None:
    made, stores = filled_stores
    case = PAGES['a word of few fields']
    expected = case.page(OnlyStore(stores['cosine']), 'vector')
    statements: dict[int, list[str]] = {}
    scans: list[int] = []

    def watch(connection: int, query: str) -> None:
        statements.setdefault(connection, []).append(query)
        if 'string_agg' in query and 'AS packed' in query:
            scans.append(connection)
            if len(scans) == 1:
                raise pg8000.dbapi.DatabaseError({'C': '53100', 'M': 'could not resize shared memory segment'})

    monkeypatch.setattr(made, 'before', watch)
    page = case.page(PostgresStore(made.connect, made.schemas[0], role=OWNER), 'vector')

    first, second = dict.fromkeys(scans)
    workers_off = 'SET LOCAL max_parallel_workers_per_gather = 0'
    assert workers_off not in statements[first]
    for connection in (first, second):
        sample = next(i for i, query in enumerate(statements[connection]) if 'ORDER BY similarity DESC LIMIT' in query)
        assert (workers_off in statements[connection][:sample]) == (connection == second)
    assert page_facts(page) == page_facts(expected)


@dataclass
class NarrowedTraffic:
    twice: bool
    scans: list[int]
    findings: list[int]
    samples: list[int]

    def watch(self, connection: int, query: str) -> None:
        if 'ORDER BY similarity DESC LIMIT' in query:
            self.samples.append(connection)
        if query.startswith('SELECT number, key, source FROM'):
            self.findings.append(connection)
        if 'string_agg' in query and 'AS packed' in query:
            self.scans.append(connection)
            self._fail_scan(connection)

    def _fail_scan(self, connection: int) -> None:
        if len(self.scans) == 2:
            raise pg8000.dbapi.DatabaseError({'C': '53100', 'M': 'could not resize shared memory segment'})
        if self.twice and connection != self.scans[0]:
            raise pg8000.dbapi.DatabaseError({'C': '53100', 'M': 'could not write to disk'})


@pytest.mark.parametrize('twice', [False, True], ids=['answers', 'disk-full-again'])
def test_hybrid_replays_the_whole_search_after_a_late_53100(
    filled_stores: tuple[Server, dict[Similarity, PostgresStore]], monkeypatch: pytest.MonkeyPatch, twice: bool
) -> None:
    made, stores = filled_stores
    case = Case(query='w7', limit=64)
    store = PostgresStore(made.connect, made.schemas[0], role=OWNER)
    index = SemanticIndex(store, Written('cosine'))
    manifest = index.get_active_manifest()
    assert manifest is not None
    require_parts(made, manifest.build_id)
    expected = case.page(OnlyStore(stores['cosine']), 'hybrid')
    traffic = NarrowedTraffic(twice, [], [], [])
    threshold = NarrowedScan._threshold  # pyright: ignore[reportPrivateUsage] - force the first guess

    def too_high(scan: NarrowedScan, fields: int) -> float:
        guessed = threshold(scan, fields)
        return 1.0 if not traffic.scans else guessed

    monkeypatch.setattr(NarrowedScan, '_threshold', too_high)
    monkeypatch.setattr(made, 'before', traffic.watch)
    if twice:
        with pytest.raises(IndexStorageError, match='could not write to disk') as refused:
            _ = case.page(store, 'hybrid')
        message = str(refused.value)
        assert 'first try failed' in message and 'could not resize shared memory segment' in message
        assert 'disk of the server' in message and 'shared memory' in message
        assert not traffic.findings and len(traffic.scans) == 3
    else:
        assert page_facts(case.page(store, 'hybrid')) == page_facts(expected)
        assert traffic.findings == [traffic.scans[2]]
    first, second = dict.fromkeys(traffic.scans)
    assert traffic.scans[:3] == [first, first, second]
    assert list(dict.fromkeys(traffic.samples)) == [first, second]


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
    store = PostgresStore(made.connect, made.schemas[0], role=OWNER)  # the cosine build, on its own handle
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
    other = PostgresStore(made.connect, made.schemas[0], role=OWNER)
    readers: list[int] = []

    def lend() -> Any:
        # With a limit: a second read in the same search would wait behind the removal for ever.
        connection = connect(made.address, lock_timeout='20s')
        readers.append(process(connection))
        connection.rollback()  # The PID query must not lend the store an open transaction.
        return connection

    searched = PostgresStore(lend, made.schemas[0], role=OWNER)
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
    rounding = PostgresStore(lambda: connect(made.address, extra_float_digits='-15'), made.schemas[0], role=OWNER)

    with narrow(rounding) as asked:
        found = asked.nearest(32)

    assert (found.lowest, found.highest) == (float(every.min()), float(every.max()))
    assert found.threshold == float(np.float32(found.threshold))
    assert int((every >= found.threshold).sum()) <= len(found.record), 'a field at the threshold or above is missing'


def test_a_vector_with_other_dimensions_is_refused_by_a_narrowed_search(store: PostgresStore) -> None:
    built(store, SAMPLE)

    with pytest.raises(IndexCompatibilityError, match='dimensions'), narrow(store, query=(1.0, 0.0)) as asked:
        _ = asked.nearest(10)


# Where an error comes from.

type Failing = Callable[[Server], Iterator[tuple[PostgresStore, Operation]]]


def of_the_collection(made: Server, role: str = OWNER, **settings: str) -> PostgresStore:
    """Another handle on the collection of ``made``."""
    return PostgresStore(lambda: connect(made.address, **settings), made.schemas[0], role=role)


def new_collection(made: Server) -> PostgresStore:
    handle = PostgresStore(made.connect, made.schema(), role=OWNER)
    built(handle, SAMPLE)
    return handle


def no_connection(_: Server) -> Iterator[tuple[PostgresStore, Operation]]:
    def refuse() -> Any:
        raise pg8000.dbapi.InterfaceError('invalid address "postgresql://someone:not-a-word@localhost/x"')

    yield PostgresStore(refuse, 'terms', role=OWNER), OPERATIONS['read_catalog']


def autocommit(made: Server) -> Iterator[tuple[PostgresStore, Operation]]:
    def committing() -> Any:
        connection = made.connect()
        connection.autocommit = True
        return connection

    yield PostgresStore(committing, made.schema(), role=OWNER), OPERATIONS['read_catalog']


def held_catalog(setting: str) -> Failing:
    """Another program holds the catalog until the server gives up, by the limit that ``setting`` names."""

    def failing(made: Server) -> Iterator[tuple[PostgresStore, Operation]]:
        _ = new_collection(made)
        with closing(connect(made.address)) as other:
            other.cursor().execute(f'LOCK TABLE {made.schemas[0]}.catalog IN ACCESS EXCLUSIVE MODE')
            yield of_the_collection(made, **{setting: '200'}), OPERATIONS['read_catalog']

    return failing


def example_of_the_page() -> str:
    """The function ``connect`` that the page for adopters shows."""
    page = (Path(__file__).parent.parent / 'docs' / 'adopting.md').read_text(encoding='utf-8')
    [example] = [one for one in re.findall(r'```python\n(.*?)```', page, re.DOTALL) if 'SET search_path' in one]
    return textwrap.dedent(example)


def run_as_the_page(example: str, made: Server, monkeypatch: pytest.MonkeyPatch) -> Callable[[], Any]:
    monkeypatch.setitem(sys.modules, 'psycopg', SimpleNamespace(connect=lambda _address: made.connect()))
    names: dict[str, Any] = {}
    exec(compile(example, 'docs/adopting.md', 'exec'), names)  # noqa: S102 - our own page
    return names['connect']


def test_the_connect_of_the_page_for_adopters_has_its_settings_in_every_transaction(
    made: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A setting that was committed stays after a rollback."""
    connecting = run_as_the_page(example_of_the_page(), made, monkeypatch)
    shown: list[object] = []

    def watched() -> Any:
        connection = connecting()
        connection.rollback()
        cursor = connection.cursor()
        cursor.execute('SHOW search_path')
        shown.extend(cursor.fetchone())
        connection.rollback()
        return connection

    assert PostgresStore(watched, made.schema(), role=OWNER).read_catalog() is None
    assert shown[0] == 'vectors'


def test_the_connect_of_the_page_for_adopters_without_its_commit_is_refused(
    made: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    example = example_of_the_page()
    without = example.replace('connection.commit()', 'pass')
    assert without != example

    store = PostgresStore(run_as_the_page(without, made, monkeypatch), made.schema(), role=OWNER)

    refused_in_a_transaction(store.read_catalog)


def refused_in_a_transaction(operation: Callable[[], object]) -> None:
    with pytest.raises(IndexStorageError) as refused:
        _ = operation()

    said = str(refused.value).lower()
    assert (type(refused.value), refused.value.code) == (IndexStorageError, 'storage'), said
    assert 'transaction' in said and 'commit' in said and re.search('roll(s|ed)?( it)? ?back', said), said
    assert 'autocommit' not in said, said  # which the store refuses too


class Observed:
    """A connection that notes what is sent over it, and the value of a setting when its transaction is committed."""

    def __init__(self, connection: Any, setting: str = '') -> None:
        self._connection = connection
        self._setting = setting
        self.sent: list[str] = []
        self.in_force: list[str] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)

    def cursor(self) -> Any:
        return WatchedCursor(self._connection.cursor(), self.sent.append)

    def rollback(self) -> None:
        self.sent.append('ROLLBACK')
        self._connection.rollback()

    def commit(self) -> None:
        self.sent.append('COMMIT')
        if self._setting:
            cursor = self._connection.cursor()
            cursor.execute(f'SHOW {self._setting}')
            self.in_force.extend(cursor.fetchone())
        self._connection.commit()


def test_a_connection_that_hides_uncommitted_work_is_refused(made: Server) -> None:
    handle = new_collection(made)
    before = handle.read_catalog()

    class Opaque(Observed):
        @override
        def __getattr__(self, name: str) -> Any:
            if name in {'_in_transaction', 'info'}:
                raise AttributeError(name)
            return super().__getattr__(name)

        def close(self) -> None:
            self._connection.close()

    connection = made.connect()
    connection.cursor().execute(f'UPDATE {made.schemas[0]}.catalog SET document = %s', ('uncommitted',))  # noqa: S608
    given = Opaque(connection)
    store = PostgresStore(lambda: given, made.schemas[0], role=OWNER)

    with pytest.raises(IndexStorageError, match='does not report an idle transaction state'):
        _ = store.read_catalog()

    assert given.sent == []
    assert handle.read_catalog() == before


@pytest.fixture
def reader(made: Server) -> Iterator[tuple[PostgresStore, str]]:
    """A collection, and a role that may read it."""
    handle = new_collection(made)
    role = made.schemas[0]
    _ = made.execute(f'CREATE ROLE {role}')
    try:
        _ = sql(made, f'GRANT USAGE ON SCHEMA {{schema}} TO {role}')
        _ = sql(made, f'GRANT SELECT ON ALL TABLES IN SCHEMA {{schema}} TO {role}')
        yield handle, role
    finally:
        _ = made.execute(f'DROP OWNED BY {role}')
        _ = made.execute(f'DROP ROLE {role}')


# The stored parts of the word scores, in the table ``parts_<build>``. A build of 1.0 has none.


def has_parts(made: Server, build: str = BUILD) -> bool:
    return made.execute('SELECT to_regclass(%s) IS NOT NULL', (f'{made.schemas[0]}.parts_{build}',)) == [(True,)]


def require_parts(made: Server, build: str = BUILD) -> None:
    assert has_parts(made, build), 'the finished build has no table of the parts of its word scores'


def drop_parts(made: Server, build: str = BUILD) -> None:
    """The build as 1.0 made it."""
    require_parts(made, build)
    _ = made.execute(f'DROP TABLE {made.schemas[0]}.parts_{build}')


def parts_rows(made: Server, build: str = BUILD) -> list[tuple[Any, ...]]:
    query = f'SELECT word, record, position, part FROM {made.schemas[0]}.parts_{build}'  # noqa: S608
    return made.execute(f'{query} ORDER BY word, record, position')


def columns(made: Server, table_name: str) -> list[tuple[str, str, str]]:
    """Name, type and collation of each column."""
    return made.execute(
        'SELECT a.attname, format_type(a.atttypid, a.atttypmod), coalesce(c.collname, %s) FROM pg_attribute a '
        'LEFT JOIN pg_collation c ON c.oid = a.attcollation '
        'WHERE a.attrelid = %s::regclass AND a.attnum > 0 AND NOT a.attisdropped ORDER BY a.attnum',
        ('', f'{made.schemas[0]}.{table_name}'),
    )


def test_a_finished_build_has_a_table_of_the_words_of_each_field(made: Server, store: PostgresStore) -> None:
    built(store, SAMPLE)

    require_parts(made)
    assert columns(made, f'parts_{BUILD}') == [
        ('word', 'text', 'C'),
        ('record', 'integer', ''),
        ('position', 'integer', ''),
        ('part', 'double precision', ''),
    ]
    # ``K2`` was written first, so it has the number 0.
    assert [row[:3] for row in parts_rows(made)] == [
        ('alpha', 0, 0),
        ('alpha', 1, 0),
        ('beta', 1, 1),
        ('gamma', 0, 0),
    ]


# Enough words in one field that another order of adding their parts changes the last bits of a score. Some are not
# ASCII, so that the order of a collation of a language is not that of the code points.
MANY = [*(f'w{one}' for one in range(16)), 'øre', 'zulu', 'ß', 'λόγος', 'æther', '2024', 'alpha', 'alphabet']


def worded() -> list[SourceRecord]:
    draw = random.Random(11)  # noqa: S311 - the same records each time
    rows: list[SourceRecord] = []
    for one in range(120):
        # Some words of the list in most fields and others in few, so that their weights differ.
        held = [word for at, word in enumerate(MANY) if draw.random() < 0.9 - at * 0.035]
        phrase = ' '.join([*held, *draw.choices(held or MANY, k=draw.randrange(6))])
        texts = [('name', f'name{one}'), ('synonym', phrase or 'alpha'), ('note', 'pear')]
        attributes = {'status': ('rare' if one % 20 == 7 else 'live',), 'group': ('abc'[one % 3],)}
        rows.append(SourceRecord(f'R{one:03}', tuple(texts), payload={}, attributes=attributes))
    often = [('name', 'often'), ('synonym', ' '.join(['often'] * 300 + ['pear'] * 100))]
    fewer = [('name', 'less'), ('synonym', ' '.join(['often'] * 255 + ['pear'] * 145))]
    twins = [('name', 'twin'), ('synonym', 'alpha twin')]
    for key, texts in (('Z1', often), ('Z2', fewer), ('Z3', twins), ('Z4', twins)):
        rows.append(SourceRecord(key, tuple(texts), payload={}, attributes={'status': ('live',), 'group': ('a',)}))
    return rows


# Query and filter.
ASKED: dict[str, tuple[str, Filter]] = {
    'one word': ('alpha', ALL),
    'a word that begins another one': ('alpha alphabet', ALL),
    'many words': (' '.join(MANY), ALL),
    'a word asked twice among others': ('w0 øre w0 zulu w3', ALL),
    'a common word': ('w0', ALL),
    'a rare word': ('alphabet', ALL),
    'a word that nobody holds': ('nobody', ALL),
    'a word that nobody holds beside one': ('nobody alpha', ALL),
    'upper case and accents that the analyser folds': ('ÁLPHA Zulú W3', ALL),
    'a word more than 256 times in a field': ('often', ALL),
    'any of': (' '.join(MANY), Filter(any_of={'group': ('a',)})),
    'none of': ('w0 w5 zulu', Filter(none_of={'group': ('a',)})),
    'few pass': (' '.join(MANY), only_status('rare')),
    'nothing passes': ('alpha', only_status('unknown')),
}


def every_answer(store: PostgresStore, build: str) -> dict[tuple[str, str], object]:
    """Pages of the engine in every mode, and the word scores of the three searches of the store to the last bit."""
    index = SemanticIndex(store, Written('cosine'))
    query = (1.0,) * 8
    answers: dict[tuple[str, str], object] = {}
    for name, (text, condition) in ASKED.items():
        modes: tuple[Mode, ...] = ('lexical', 'vector', 'hybrid')
        for mode in modes:
            page = index.search_page(text, mode=mode, condition=condition, limit=200)
            answers[name, mode] = (shown(page), scores(page), page.total)
        words = split_words(text)
        answers[name, 'words'] = hits(store, *words, condition=condition, build=build)
        with narrow(store, words, condition, build, query) as asked:
            answers[name, 'nearest'] = asked.nearest(EVERY_FIELD).lexical.tobytes()
        answers[name, 'candidates'] = store.candidates(build, words, pack(query), condition).lexical.tobytes()
    return answers


def test_a_build_has_the_same_pages_and_scores_without_its_table_of_parts(made: Server, store: PostgresStore) -> None:
    index = SemanticIndex(store, Written('cosine'))
    build = index.build(worded(), [SourceRelease('made-up', '1', '2026-01-01')], MADE_UP, kind='sample').build_id
    _ = index.activate(build)
    require_parts(made, build)
    with_table, counted = every_answer(store, build), store.counts(build)
    twins = {hit.record.key: hit.score for hit in index.search_page('twin', mode='lexical').hits}
    assert twins['Z3'] == twins['Z4'], 'no case of equal scores'
    assert len(with_table['many words', 'words']) > 100  # pyright: ignore[reportArgumentType] - a list

    drop_parts(made, build)
    legacy = of_the_collection(made)
    without = every_answer(legacy, build)

    assert [case for case in without if without[case] != with_table[case]] == []
    assert legacy.counts(build) == counted
    assert not has_parts(made, build), 'a read changed a build of 1.0'


def test_pypi_1_0_0_manages_and_ranks_builds_with_word_parts(made: Server, store: PostgresStore) -> None:
    python = os.environ.get('TSI_TEST_PREVIOUS_WHEEL_PYTHON')
    if python is None:
        pytest.skip('TSI_TEST_PREVIOUS_WHEEL_PYTHON names no installed 1.0.0 interpreter')
    index = SemanticIndex(store, Written('cosine'))
    first = index.build(worded(), [SourceRelease('made-up', '1', '2026-01-01')], MADE_UP, kind='sample').build_id
    _ = index.activate(first)
    second, removal = index.rebuild(first).build_id, index.rebuild(first).build_id
    for build in (first, second, removal):
        require_parts(made, build)
        assert parts_rows(made, build)
    modes: tuple[Mode, ...] = ('lexical', 'vector', 'hybrid')
    expected = [
        wire_page(index.search_page(text, mode=mode, condition=condition, limit=200))
        for text, condition in ASKED.values()
        for mode in modes
    ]
    arguments = {
        'address': made.address,
        'schema': made.schemas[0],
        'role': OWNER,
        'driver_path': str(Path(pg8000.dbapi.__file__).resolve().parents[1]),
        'first': first,
        'second': second,
        'removal': removal,
        'counts': asdict(store.counts(first)),
        'queries': [
            [text, {'any_of': dict(condition.any_of), 'none_of': dict(condition.none_of)}]
            for text, condition in ASKED.values()
        ],
    }
    outcome = subprocess.run(  # noqa: S603 - explicit isolated interpreter for the installed-wheel proof
        [str(Path(python).absolute()), '-IB', str(Path(__file__).with_name('postgres_previous_wheel.py'))],
        input=json.dumps(arguments),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert outcome.returncode == 0, outcome.stderr
    result = json.loads(outcome.stdout)
    assert result['pages'] == expected
    require_parts(made, removal)
    with pytest.raises(BuildGoneError):
        _ = store.counts(removal)
    index.discard_build(second)  # sweeping a different removal must find the orphan left by 1.0.0
    assert not has_parts(made, removal)
    require_parts(made, first)
    old_build = result['old_build']
    assert not has_parts(made, old_build)
    _ = index.activate(old_build)
    assert index.verify_active().manifest.build_id == old_build
    assert made.execute(
        "SELECT obj_description(%s::regclass, 'pg_class')", (f'{made.schemas[0]}.fields_{old_build}',)
    ) == [(None,)]
    suggested = index.complete('tw', match='word_starts', limit=1)
    assert suggested.manifest.build_id == old_build
    assert [(hit.key, hit.text) for hit in suggested.suggestions] == [('Z3', 'twin')]
    assert suggested.more
    assert [
        wire_page(index.search_page(text, mode=mode, condition=condition, limit=200))
        for text, condition in ASKED.values()
        for mode in modes
    ] == expected


def test_hybrid_search_on_an_old_build_uses_the_1_0_1_candidate_path(
    made: Server, store: PostgresStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = SemanticIndex(store, Written('cosine'))
    build = index.build(worded(), [SourceRelease('made-up', '1', '2026-01-01')], MADE_UP, kind='sample').build_id
    _ = index.activate(build)
    _ = made.execute(f'DROP TABLE IF EXISTS {made.schemas[0]}.parts_{build}')
    assert not has_parts(made, build)
    case = Case(query='w0', condition=Filter(none_of={'group': ('a',)}))
    expected = case.page(OnlyStore(of_the_collection(made)), 'hybrid')
    legacy = of_the_collection(made)
    calls: list[str] = []
    candidates = legacy.candidates

    def watched(build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        calls.append(build_id)
        return candidates(build_id, words, vector, condition)

    monkeypatch.setattr(legacy, 'candidates', watched)
    assert page_facts(case.page(legacy, 'hybrid')) == page_facts(expected)
    assert calls == [build]


def test_compare_still_uses_full_candidates_when_a_build_has_word_parts(
    filled_stores: tuple[Server, dict[Similarity, PostgresStore]], monkeypatch: pytest.MonkeyPatch
) -> None:
    made, stores = filled_stores
    store = stores['cosine']
    index = SemanticIndex(store, Written('cosine'))
    manifest = index.get_active_manifest()
    assert manifest is not None
    build = manifest.build_id
    require_parts(made, build)
    questions = questions_of([judgment(f'find record {i}', f'R{i:05}') for i in range(20)], 'made-up')
    baseline = cast('Store', cast('object', OnlyStore(store)))
    expected = SemanticIndex(baseline, Written('cosine')).compare(build, questions)
    calls: list[str] = []
    candidates = store.candidates

    def watched(build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        calls.append(build_id)
        return candidates(build_id, words, vector, condition)

    monkeypatch.setattr(store, 'candidates', watched)
    assert index.compare(build, questions) == expected
    assert calls and set(calls) == {build}


def lexical_of_nearest(store: PostgresStore, *words: str) -> list[float]:
    """In the order of record and position: of ``SAMPLE`` that is ``K2``, then the two fields of ``K1``."""
    with narrow(store, words) as asked:
        return asked.nearest(10).lexical.tolist()


def test_a_search_takes_the_parts_from_the_table_and_answers_without_it(made: Server, store: PostgresStore) -> None:
    built(store, SAMPLE)
    of_k2, of_k1, beta = lexical_of_nearest(store, 'alpha', 'beta')
    require_parts(made)

    _ = sql(made, "UPDATE {schema}.parts_{build} SET part = part * 2 WHERE word = 'alpha'")
    assert lexical_of_nearest(store, 'alpha', 'beta') == [2 * of_k2, 2 * of_k1, beta]

    drop_parts(made)
    assert lexical_of_nearest(of_the_collection(made), 'alpha', 'beta') == [of_k2, of_k1, beta]


def test_a_role_without_the_right_to_the_parts_gets_the_same_answers(made: Server, store: PostgresStore) -> None:
    """A database that grants each table by name, as for a build of 1.0."""
    built(store, SAMPLE)
    require_parts(made)
    role = made.schemas[0]
    _ = made.execute(f'CREATE ROLE {role}')
    try:
        _ = sql(made, f'GRANT USAGE ON SCHEMA {{schema}} TO {role}')
        for name in ('catalog', 'builds', *(f'{part}_{BUILD}' for part in ('records', 'fields', 'vectors', 'words'))):
            _ = sql(made, f'GRANT SELECT ON {{schema}}.{name} TO {role}')
        limited = of_the_collection(made, role=role)

        for name, read in BUILD_READS.items():
            assert read(limited) == read(store), name
    finally:
        _ = made.execute(f'DROP OWNED BY {role}')
        _ = made.execute(f'DROP ROLE {role}')


def test_engine_hybrid_keeps_full_candidates_when_the_role_cannot_read_word_parts(
    filled_stores: tuple[Server, dict[Similarity, PostgresStore]], monkeypatch: pytest.MonkeyPatch
) -> None:
    made, stores = filled_stores
    store = stores['cosine']
    manifest = SemanticIndex(store, Written('cosine')).get_active_manifest()
    assert manifest is not None
    build = manifest.build_id
    require_parts(made, build)
    schema = made.schemas[0]
    role = f'{schema}_reader'
    case = Case(query='w7', condition=Filter(none_of={'group': ('b',)}))
    expected = case.page(OnlyStore(store), 'hybrid')
    _ = made.execute(f'CREATE ROLE {role}')
    try:
        _ = made.execute(f'GRANT USAGE ON SCHEMA {schema} TO {role}')
        for name in ('catalog', 'builds', *(f'{part}_{build}' for part in ('records', 'fields', 'vectors', 'words'))):
            _ = made.execute(f'GRANT SELECT ON {schema}.{name} TO {role}')
        reader = of_the_collection(made, role=role)
        calls: list[str] = []
        candidates = reader.candidates

        def watched(build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
            calls.append(build_id)
            return candidates(build_id, words, vector, condition)

        monkeypatch.setattr(reader, 'candidates', watched)
        assert page_facts(case.page(reader, 'hybrid')) == page_facts(expected)
        assert calls == [build]
    finally:
        _ = made.execute(f'DROP OWNED BY {role}')
        _ = made.execute(f'DROP ROLE {role}')


# What an application sets for safety. ``app.tenant`` is a setting of its own, as for row-level security.
SAFETY = {'statement_timeout': '5s', 'lock_timeout': '7s', 'app.tenant': 'acme'}


@pytest.mark.parametrize('then', ['committed', 'left-open', 'failed'])
@pytest.mark.parametrize('setting', SAFETY)
def test_a_safety_setting_is_never_lost_in_silence(made: Server, setting: str, then: str) -> None:
    """What ``connect`` set is in force in the transaction of the store, or the call is refused."""
    handle, value = new_collection(made), SAFETY[setting]
    given: list[Observed] = []

    def connecting() -> Any:
        connection = made.connect()
        cursor = connection.cursor()
        cursor.execute('SELECT set_config(%s, %s, false)', (setting, value))
        if then == 'committed':
            connection.commit()
        if then == 'failed':
            with suppress(pg8000.dbapi.DatabaseError):
                cursor.execute('SELECT 1 / 0')
        given.append(Observed(connection, setting))
        return given[-1]

    store = PostgresStore(connecting, made.schemas[0], role=OWNER)

    if then == 'committed':
        assert store.read_catalog() == handle.read_catalog() is not None
        assert [one.in_force for one in given] == [[value]]
    else:
        refused_in_a_transaction(store.read_catalog)
        assert [one.sent for one in given] == [[]]


def test_a_setting_of_the_connection_options_stays_in_force(made: Server) -> None:
    """That such a time limit still ends a statement is told by the case ``time-limit`` of the errors of the store."""
    handle = new_collection(made)
    given: list[Observed] = []

    def connecting() -> Any:
        given.append(Observed(connect(made.address, statement_timeout='5s'), 'statement_timeout'))
        return given[-1]

    assert PostgresStore(connecting, made.schemas[0], role=OWNER).read_catalog() == handle.read_catalog() is not None
    assert [one.in_force for one in given] == [['5s']]


@pytest.mark.parametrize('operation', OPERATIONS)
def test_no_operation_sends_anything_over_a_connection_in_a_transaction(made: Server, operation: str) -> None:
    """As a pool lends it that ran ``SELECT 1`` to see whether it is alive, and did not end the transaction."""
    handle = new_collection(made)
    given: list[Observed] = []

    def stored() -> object:
        return handle.read_catalog(), made.execute(
            'SELECT tablename FROM pg_tables WHERE schemaname = %s', tuple(made.schemas)
        )

    def connecting() -> Any:
        connection = made.connect()
        connection.cursor().execute('SELECT 1')
        given.append(Observed(connection))
        return given[-1]

    before = stored()

    refused_in_a_transaction(lambda: OPERATIONS[operation](PostgresStore(connecting, made.schemas[0], role=OWNER)))

    assert given and all(one.sent == [] for one in given)
    assert stored() == before


@dataclass(frozen=True)
class Secured:
    """A collection with row-level security on all its tables, and a role that uses it."""

    made: Server
    role: str

    def store(self, **settings: str) -> PostgresStore:
        return of_the_collection(self.made, role=self.role, **settings)

    def tables(self) -> list[str]:
        found = self.made.execute('SELECT tablename FROM pg_tables WHERE schemaname = %s', (self.made.schemas[0],))
        return [name for (name,) in found]

    def on_each(self, *statements: str) -> None:
        for name in self.tables():
            for statement in statements:
                _ = sql(self.made, statement.replace('{table}', f'{{schema}}.{name}').replace('{role}', self.role))


@pytest.fixture
def secured(made: Server, reader: tuple[PostgresStore, str]) -> Secured:
    _, role = reader
    some = Secured(made, role)
    some.on_each('GRANT ALL ON {table} TO {role}')
    return some


ENABLED = 'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY'
HIDES_ALL = 'CREATE POLICY hides ON {table} USING (false)'
HIDES_NONE = 'CREATE POLICY shows ON {table} USING (true)'
OWNED = 'ALTER TABLE {table} OWNER TO {role}'
FORCED = 'ALTER TABLE {table} FORCE ROW LEVEL SECURITY'
# What reads or changes a row that is there already.
ON_ROWS = {name: OPERATIONS[name] for name in (*BUILD_READS, 'catalog_version', 'read_catalog', 'replace_catalog')}


@pytest.mark.parametrize('operation', ON_ROWS)
@pytest.mark.parametrize(
    'statements',
    [(ENABLED,), (ENABLED, HIDES_ALL), (ENABLED, HIDES_NONE), (ENABLED, HIDES_ALL, OWNED, FORCED)],
    ids=['without-a-policy', 'hides-all', 'hides-none', 'forced-on-the-owner'],
)
def test_a_role_from_which_a_policy_could_hide_rows_gets_an_error_and_not_fewer_rows(
    secured: Secured, statements: tuple[str, ...], operation: str
) -> None:
    secured.on_each(*statements)

    with pytest.raises(IndexStorageError) as refused:
        _ = ON_ROWS[operation](secured.store(row_security='on'))

    said = str(refused.value)
    assert (type(refused.value), refused.value.code) == (IndexStorageError, 'storage'), said
    assert 'row-level security' in said and 'BYPASSRLS' in said, said


def test_a_policy_that_comes_after_the_first_search_does_not_hide_rows_in_silence(secured: Secured) -> None:
    store = secured.store()
    assert store.total(BUILD, None, None, ALL) == len(SAMPLE)

    secured.on_each(ENABLED, HIDES_ALL)

    with pytest.raises(IndexStorageError, match='row-level security'):
        _ = store.total(BUILD, None, None, ALL)


@pytest.mark.parametrize('kind', ['owner', 'bypassrls'])
def test_a_role_to_which_no_policy_applies_uses_the_index_as_before(secured: Secured, kind: str) -> None:
    usual = of_the_collection(secured.made)
    secured.on_each(ENABLED, HIDES_ALL, *([OWNED] if kind == 'owner' else []))
    if kind == 'bypassrls':
        _ = secured.made.execute(f'ALTER ROLE {secured.role} BYPASSRLS')
    store = secured.store()

    assert store.read_catalog() == usual.read_catalog()
    assert store.counts(BUILD) == usual.counts(BUILD)
    assert list(store.scan(BUILD)) == list(usual.scan(BUILD))
    assert table(store, ['alpha']) == table(usual, ['alpha'])


def missing_right(made: Server) -> Iterator[tuple[PostgresStore, Operation]]:
    _ = new_collection(made)
    role = made.schemas[0]
    _ = made.execute(f'CREATE ROLE {role}')
    try:
        _ = sql(made, f'GRANT USAGE ON SCHEMA {{schema}} TO {role}')
        _ = sql(made, f'GRANT SELECT ON ALL TABLES IN SCHEMA {{schema}} TO {role}')
        yield of_the_collection(made, role=role), OPERATIONS['remove']
    finally:
        _ = made.execute(f'DROP OWNED BY {role}')
        _ = made.execute(f'DROP ROLE {role}')


def damaged(statement: str, operation: Operation) -> Failing:
    def failing(made: Server) -> Iterator[tuple[PostgresStore, Operation]]:
        handle = new_collection(made)
        _ = sql(made, statement)
        yield handle, operation

    return failing


def lost_before_the_end(made: Server) -> Iterator[tuple[PostgresStore, Operation]]:
    handle = PostgresStore(made.connect, made.schema(), role=OWNER)
    collection(handle).create(BUILD, layout())
    handle.write(BUILD, SAMPLE)
    _ = sql(made, 'DELETE FROM {schema}.records_{build}')
    yield handle, OPERATIONS['finish']


class ReplicaCursor:
    """A cursor whose server says that it is in recovery."""

    def __init__(self, cursor: Any) -> None:
        self._cursor = cursor
        self._asked = ''

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)

    def execute(self, query: str, values: Any = ()) -> None:
        self._asked = query
        self._cursor.execute(query, values)

    def fetchone(self) -> Any:
        row = self._cursor.fetchone()
        return [True] if 'pg_is_in_recovery' in self._asked else row


class Cursors:
    """A connection whose cursors are those of the driver inside ``wrap``."""

    def __init__(self, connection: Any, wrap: Callable[[Any], Any]) -> None:
        self._connection = connection
        self._wrap = wrap

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)

    def cursor(self) -> Any:
        return self._wrap(self._connection.cursor())


def with_cursors(made: Server, wrap: Callable[[Any], Any], schema: str) -> PostgresStore:
    def connecting() -> Any:
        return Cursors(made.connect(), wrap)

    return PostgresStore(connecting, schema, role=OWNER)


def replica(made: Server) -> Iterator[tuple[PostgresStore, Operation]]:
    yield with_cursors(made, ReplicaCursor, made.schema()), OPERATIONS['read_catalog']


FAILURES: dict[str, tuple[Failing, type[IndexStorageError]]] = {
    'no-connection': (no_connection, IndexStorageError),
    'autocommit': (autocommit, IndexStorageError),
    'time-limit': (
        held_catalog('statement_timeout'),
        errors.StoreTimeoutError,
    ),
    'lock': (held_catalog('lock_timeout'), StoreLockedError),
    'missing-right': (missing_right, IndexStorageError),
    'replica': (replica, IndexStorageError),
    'catalog-without-its-row': (damaged('DELETE FROM {schema}.catalog', OPERATIONS['read_catalog']), IndexStorageError),
    'records-lost': (damaged('DELETE FROM {schema}.records_{build}', OPERATIONS['counts']), IndexStorageError),
    'records-lost-before-the-end': (lost_before_the_end, IndexStorageError),
    'fields-lost': (damaged('DELETE FROM {schema}.fields_{build}', OPERATIONS['scan']), IndexStorageError),
    'table-lost': (damaged('DROP TABLE {schema}.records_{build}', OPERATIONS['counts']), IndexStorageError),
}


def names_its_place_once(made: Server, error: IndexStorageError, store: PostgresStore) -> None:
    """The location is set, the message has it once, and no log of the error shows a credential."""
    place = f'PostgreSQL schema {store.location.rsplit(" ", 1)[1]}'
    assert error.location == place
    assert str(error).count(place) == 1, str(error)
    text = ''.join(traceback.format_exception(error)) + repr(error) + repr(error.details)
    password = unquote(urlsplit(made.address).password or '')
    assert not leaked([password, 'not-a-word', 'someone'], text), text


@pytest.mark.parametrize(('failing', 'kind'), FAILURES.values(), ids=FAILURES)
def test_an_error_of_the_store_says_where_it_happened(
    made: Server, failing: Failing, kind: type[IndexStorageError]
) -> None:
    with contextmanager(failing)(made) as (handle, operation), pytest.raises(IndexStorageError) as failed:
        _ = operation(handle)

    assert type(failed.value) is kind
    names_its_place_once(made, failed.value, handle)


# The rows of the driver.


class ShapedCursor:
    """A cursor whose rows are what ``shape`` makes of the names of the columns and the values of a row."""

    def __init__(self, cursor: Any, shape: Callable[[list[str], Any], Any]) -> None:
        self._cursor = cursor
        self._shape = shape

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)

    def _shaped(self, row: Any) -> Any:
        return self._shape([column[0] for column in self._cursor.description], row)

    def fetchone(self) -> Any:
        row = self._cursor.fetchone()
        return None if row is None else self._shaped(row)

    def fetchall(self) -> Any:
        return [self._shaped(row) for row in self._cursor.fetchall()]


def with_rows(made: Server, shape: Callable[[list[str], Any], Any]) -> PostgresStore:
    return with_cursors(made, lambda cursor: ShapedCursor(cursor, shape), made.schemas[0])


def as_mapping(columns: list[str], row: Any) -> dict[str, Any]:
    """As ``dict_row`` of psycopg."""
    return dict(zip(columns, row, strict=True))


READING_ROWS: dict[str, Operation] = {
    **{
        name: OPERATIONS[name]
        for name in ('ranking', 'catalog_version', 'read_catalog', 'create_catalog', 'replace_catalog')
    },
    'write': lambda store: store.write(OTHER_BUILD, SAMPLE),
    'finish': lambda store: store.finish(OTHER_BUILD),
    **BUILD_READS,
}


def as_scalar(_columns: list[str], row: Any) -> Any:
    """As ``scalar_row`` of psycopg."""
    return row[0]


def as_named_tuple(columns: list[str], row: Any) -> Any:
    """As ``namedtuple_row`` of psycopg, which refuses two columns of one name."""
    return namedtuple('Row', [re.sub(r'\W', 'f', name) for name in columns])._make(row)  # pyright: ignore[reportUntypedNamedTuple]


@pytest.mark.parametrize('shape', [as_mapping, as_scalar], ids=['mapping', 'scalar'])
@pytest.mark.parametrize('operation', READING_ROWS)
def test_rows_that_are_no_sequences_are_refused_as_what_they_are(
    made: Server, operation: str, shape: Callable[[list[str], Any], Any]
) -> None:
    collection(new_collection(made)).create(OTHER_BUILD, layout())
    handle = with_rows(made, shape)

    with pytest.raises(IndexStorageError) as failed:
        _ = READING_ROWS[operation](handle)

    assert 'sequence' in str(failed.value).lower(), str(failed.value)
    assert 'replica' not in str(failed.value)
    names_its_place_once(made, failed.value, handle)


class OwnRow:
    """A row class of a driver: read by position, and not registered as a ``Sequence``."""

    def __init__(self, values: Any) -> None:
        self._values = tuple(values)

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, at: int) -> Any:
        return self._values[at]

    def __iter__(self) -> Iterator[Any]:
        return iter(self._values)


@pytest.mark.parametrize(
    'shape',
    [lambda _, row: tuple(row), lambda _, row: OwnRow(row), as_named_tuple],
    ids=['tuple', 'own-class', 'named-tuple'],
)
@pytest.mark.parametrize('name', ['read_catalog', *BUILD_READS])
def test_rows_that_are_no_mappings_are_read_as_rows_as_lists_are(
    made: Server, name: str, shape: Callable[[list[str], Any], Any]
) -> None:
    plain = new_collection(made)
    handle = with_rows(made, shape)
    read = OPERATIONS[name]

    found, expected = read(handle), read(plain)

    if name == 'candidates':
        assert repr(found) == repr(expected)
    else:
        assert found == expected


# What a database, a role or a connection can bring along must not change an answer.

CHANGING = {
    'array_nulls': 'off',
    'transform_null_equals': 'on',
    'gin_fuzzy_search_limit': '1',
    'extra_float_digits': '-15',
    'bytea_output': 'escape',
    'enable_seqscan': 'off',
}


def test_no_setting_that_a_connection_brings_along_changes_what_is_stored_or_found(made: Server) -> None:
    rows = [record(f'K{at:03}', cell('alpha beta', name='alpha'), cell('beta', searched=False)) for at in range(300)]
    usual, other = made.schema(), made.schema()
    built(PostgresStore(made.connect, usual, role=OWNER), rows)
    built(PostgresStore(lambda: connect(made.address, **CHANGING), other, role=OWNER), rows)

    right = PostgresStore(made.connect, usual, role=OWNER)
    for store in (
        PostgresStore(made.connect, other, role=OWNER),
        PostgresStore(lambda: connect(made.address, **CHANGING), other, role=OWNER),
        PostgresStore(lambda: connect(made.address, **CHANGING), usual, role=OWNER),
    ):
        assert store.counts(BUILD) == right.counts(BUILD)
        assert hits(store, 'alpha') == hits(right, 'alpha')
        assert store.total(BUILD, ['alpha'], None, ALL) == 300
        assert store.total(BUILD, ['null'], None, ALL) == 0
        assert table(store, ['alpha']) == table(right, ['alpha'])
        assert list(store.scan(BUILD)) == list(right.scan(BUILD))
        assert dict(store.exact(BUILD, 'alpha', ALL, 300)) == dict(right.exact(BUILD, 'alpha', ALL, 300))


def test_a_search_path_that_puts_something_before_the_functions_of_the_server_is_refused(made: Server) -> None:
    schema, other = made.schema(), made.schema()
    _ = made.execute(f'CREATE SCHEMA "{other}"')
    path = f'"{other}", public, pg_catalog'

    with pytest.raises(IndexCapabilityError, match=f'{other}.*before pg_catalog'):
        _ = PostgresStore(lambda: connect(made.address, search_path=path), schema, role=OWNER).replace_catalog(
            '{}', None
        )

    assert made.execute('SELECT 1 FROM pg_namespace WHERE nspname = %s', (schema,)) == []


@pytest.mark.parametrize('kind', ['TABLE {}.vector (one integer)', "TYPE {}.vector AS ENUM ('one')"])
def test_a_type_vector_of_somebody_else_is_not_taken_for_that_of_pgvector(made: Server, kind: str) -> None:
    schema, other = made.schema(), made.schema()
    _ = made.execute(f'CREATE SCHEMA "{other}"')
    _ = made.execute('CREATE ' + kind.format(f'"{other}"'))
    path = f'"{other}", public'
    built(PostgresStore(made.connect, schema, role=OWNER), SAMPLE)
    reader = PostgresStore(lambda: connect(made.address, search_path=path), schema, role=OWNER)

    with pytest.raises(IndexCapabilityError, match='type vector of pgvector'):
        reader.require_vectors(BUILD)
    with pytest.raises(IndexCapabilityError, match='type vector of pgvector'):
        _ = PostgresStore(lambda: connect(made.address, search_path=path), made.schema(), role=OWNER).replace_catalog(
            '{}', None
        )


def removed_as_by_1_0(made: Server, build: str) -> None:
    """The statements of ``remove`` in 1.0, which know nothing of a table of parts."""
    schema = made.schemas[0]
    _ = made.execute(f'DELETE FROM {schema}.builds WHERE build = %s', (build,))  # noqa: S608
    tables = ', '.join(f'{schema}.{name}_{build}' for name in ('records', 'fields', 'vectors', 'words'))
    _ = made.execute(f'DROP TABLE IF EXISTS {tables}')


# Of ``SAMPLE``, as 1.0.0 stores it. 1.0 compares the text of the totals, and reads these columns.
TOTALS_OF_1_0 = (
    '{"records": 2, "written": 3, "fields": 3, "vectors": 2, "names": 2, "attributes": null, "searched": 3, '
    '"words": 4, "statistics": [3, 4]}'
)
TABLES_OF_1_0 = {
    'catalog': 'version:text document:text format:integer',
    'builds': (
        'build:text dimensions:integer similarity:text state:text written:integer searched:bigint '
        'length:double_precision totals:text'
    ),
    f'records_{BUILD}': 'number:integer key:text:C source:text:C payload:text attributes:jsonb fields:integer',
    f'fields_{BUILD}': 'record:integer position:integer kind:smallint text:text name:text:C words:tsvector '
    'length:integer',
    f'vectors_{BUILD}': 'record:integer position:integer kind:smallint embedding:vector(3)',
    f'words_{BUILD}': 'word:text:C holders:integer',
}


def test_what_1_0_stores_and_compares_is_unchanged(made: Server, store: PostgresStore) -> None:
    built(store, SAMPLE)

    assert sql(made, 'SELECT totals FROM {schema}.builds') == [(TOTALS_OF_1_0,)]
    assert sql(made, 'SELECT format FROM {schema}.catalog') == [(1,)]
    for name, expected in TABLES_OF_1_0.items():
        found = ' '.join(
            f'{column}:{kind.replace(" ", "_")}' + (f':{collation}' if collation == 'C' else '')
            for column, kind, collation in columns(made, name)
        )
        assert found == expected, name
    removed_as_by_1_0(made, BUILD)  # nothing may depend on the four tables


@pytest.mark.parametrize(
    'damage',
    [
        "DELETE FROM {schema}.parts_{build} WHERE word = 'beta'",
        'DELETE FROM {schema}.parts_{build}',
        "INSERT INTO {schema}.parts_{build} SELECT * FROM {schema}.parts_{build} WHERE word = 'beta'",
    ],
    ids=['a lost row', 'every row lost', 'a duplicated term and field'],
)
def test_counts_rejects_damaged_word_parts(made: Server, store: PostgresStore, damage: str) -> None:
    built(store, SAMPLE)
    assert store.counts(BUILD) == Counts(records=2, fields=3, vectors=2)
    require_parts(made)

    _ = sql(made, damage)

    with pytest.raises(IndexStorageError, match='has lost rows') as refused:
        _ = store.counts(BUILD)
    assert not isinstance(refused.value, BuildGoneError)


@pytest.mark.parametrize(
    'damage',
    [
        "UPDATE {schema}.parts_{build} SET record = 0, position = 0 WHERE word = 'beta'",
        "UPDATE {schema}.parts_{build} SET position = 0 WHERE word = 'beta'",
        "UPDATE {schema}.parts_{build} SET word = CASE word WHEN 'beta' THEN 'gamma' ELSE 'beta' END "
        "WHERE word IN ('beta', 'gamma')",
        "UPDATE {schema}.parts_{build} SET part = 0 WHERE word = 'beta'",
        "UPDATE {schema}.parts_{build} SET part = -1 WHERE word = 'beta'",
        "UPDATE {schema}.parts_{build} SET part = 'Infinity'::float8 WHERE word = 'beta'",
        "UPDATE {schema}.parts_{build} SET part = 'NaN'::float8 WHERE word = 'beta'",
        "UPDATE {schema}.parts_{build} SET part = NULL WHERE word = 'beta'",
    ],
    ids=[
        'a row moved to a different record',
        'a row moved within a record',
        'two words swapped between fields',
        'zero factor',
        'negative factor',
        'infinite factor',
        'NaN factor',
        'null factor',
    ],
)
def test_finish_refuses_damaged_word_parts_and_can_be_repeated(
    made: Server, store: PostgresStore, damage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    collection(store).create(BUILD, layout())
    store.write(BUILD, list(reversed(SAMPLE)))
    execute = WatchedCursor.execute

    def damage_after_fill(cursor: WatchedCursor, query: str, values: Any = ()) -> None:
        execute(cursor, query, values)
        if query.startswith('CREATE TABLE') and f'.parts_{BUILD}' in query:
            execute(cursor, damage.format(schema=made.schemas[0], build=BUILD))
            assert cursor.rowcount > 0

    with monkeypatch.context() as during:
        during.setattr(made, 'before', lambda *_: None)
        during.setattr(WatchedCursor, 'execute', damage_after_fill)
        with pytest.raises(IndexStorageError, match='damaged word-score parts') as refused:
            store.finish(BUILD)

    assert not isinstance(refused.value, BuildGoneError)
    assert sql(made, 'SELECT state FROM {schema}.builds WHERE build = %s', BUILD) == [('open',)]
    assert not has_parts(made)

    store.finish(BUILD)
    require_parts(made)
    assert store.counts(BUILD) == Counts(records=2, fields=3, vectors=2)


@pytest.mark.parametrize('wordless', [False, True], ids=['with words', 'without words'])
def test_only_finish_checks_word_parts_checksums(
    made: Server, store: PostgresStore, wordless: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = (record('K1', replace(cell('--'), words=())),) if wordless else SAMPLE
    expected = Counts(records=1, fields=1, vectors=1) if wordless else Counts(records=2, fields=3, vectors=2)
    collection(store).create(BUILD, layout())
    store.write(BUILD, list(rows))
    queries: list[str] = []

    def checksums() -> list[str]:
        return [query for query in queries if 'AS checksum' in query and 'hashtextextended(word' in query]

    with monkeypatch.context() as during:
        during.setattr(made, 'before', lambda _, query: queries.append(query))
        store.finish(BUILD)
        written = checksums()
        queries.clear()
        assert store.counts(BUILD) == expected

    assert sum('AS parts' in query for query in written) == 1
    assert sum('AS terms' in query for query in written) == 1
    assert len(written) == 2
    assert not checksums()
    assert sum(query.startswith('SELECT count(*) FROM ') and f'.parts_{BUILD}' in query for query in queries) == 1


# A search checks the number of rows for each asked word, even if a filter excludes a damaged record.
@pytest.mark.parametrize('condition', [ALL, Filter(none_of={'status': ('old',)})], ids=['all', 'filtered'])
@pytest.mark.parametrize(
    'damage',
    [
        "DELETE FROM {schema}.parts_{build} WHERE word = 'alpha' AND record = 0",
        "DELETE FROM {schema}.parts_{build} WHERE word = 'alpha'",
        "INSERT INTO {schema}.parts_{build} SELECT * FROM {schema}.parts_{build} WHERE word = 'alpha' AND record = 0",
    ],
    ids=['a lost row', 'every row of the word lost', 'a row too many'],
)
def test_a_search_for_a_word_with_another_number_of_parts_raises(
    made: Server, store: PostgresStore, damage: str, condition: Filter
) -> None:
    built(store, SAMPLE)
    require_parts(made)
    _ = sql(made, damage)

    with pytest.raises(IndexStorageError) as refused, narrow(store, ['alpha', 'beta'], condition) as asked:
        _ = asked.nearest(10)

    assert not isinstance(refused.value, BuildGoneError)
    assert sum(not math.isnan(score) for score in lexical_of_nearest(store, 'beta')) == 1, 'a whole word is refused'


def finish_stopped_at_the_table_of_parts(made: Server) -> list[str]:
    """The server ends the session at the first statement of ``finish`` that names the table."""
    stopped: list[str] = []

    def stop(number: int, query: str) -> None:
        if f'parts_{BUILD}' in query:
            made.before = None
            stopped.append(query)
            made.end(number)

    made.before = stop
    with suppress(IndexStorageError):
        PostgresStore(made.connect, made.schemas[0], role=OWNER).finish(BUILD)
    made.before = None
    return stopped


def finish_stopped_at_its_commit(made: Server) -> list[str]:
    """The first transaction of ``finish`` is lost when all its statements have run."""
    stopped: list[str] = []
    opened: list[object] = []

    def refuse() -> None:
        stopped.append('commit')
        raise pg8000.dbapi.InterfaceError('the connection was lost')

    def lend() -> Any:
        connection = made.connect()
        lent = Lent(connection, connection.close)
        if not opened:
            setattr(lent, 'commit', refuse)  # noqa: B010
        opened.append(connection)
        return lent

    with pytest.raises(IndexStorageError):
        PostgresStore(lend, made.schemas[0], role=OWNER).finish(BUILD)
    return stopped


@pytest.mark.parametrize(
    'stop',
    [finish_stopped_at_the_table_of_parts, finish_stopped_at_its_commit],
    ids=['at the table of parts', 'at the commit'],
)
def test_a_finish_that_stops_half_way_can_be_repeated(
    made: Server, store: PostgresStore, stop: Callable[[Server], list[str]]
) -> None:
    built(store, SAMPLE, build=OTHER_BUILD)  # the same rows without a failure
    store.create(BUILD, layout())
    store.write(BUILD, list(reversed(SAMPLE)))

    assert stop(made), 'finish did not get as far as the place to stop it'

    store.finish(BUILD)

    assert store.counts(BUILD) == Counts(records=2, fields=3, vectors=2)
    require_parts(made)
    assert parts_rows(made) == parts_rows(made, OTHER_BUILD)


def test_finish_replays_a_failed_parts_fill_without_parallel_workers(
    made: Server, store: PostgresStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    built(store, SAMPLE, build=OTHER_BUILD)
    store.create(BUILD, layout())
    store.write(BUILD, list(reversed(SAMPLE)))
    fills: list[int] = []
    workers_off: list[tuple[int, str]] = []

    def watch(connection: int, query: str) -> None:
        if query.startswith('SET LOCAL max_parallel_'):
            workers_off.append((connection, query))
        if query.startswith('CREATE TABLE') and f'.parts_{BUILD}' in query:
            fills.append(connection)
            if len(fills) == 1:
                raise pg8000.dbapi.DatabaseError({'C': '53100', 'M': 'could not resize shared memory segment'})

    with monkeypatch.context() as during:
        during.setattr(made, 'before', watch)
        store.finish(BUILD)

    first, second = fills
    assert first != second
    assert workers_off == [
        (second, 'SET LOCAL max_parallel_workers_per_gather = 0'),
        (second, 'SET LOCAL max_parallel_maintenance_workers = 0'),
    ]
    require_parts(made)
    assert parts_rows(made) == parts_rows(made, OTHER_BUILD)
    assert store.counts(BUILD) == Counts(records=2, fields=3, vectors=2)


def stored(made: Server) -> list[object]:
    """Every table of the collection, and where each row of the entries of the builds and of the parts is."""
    schema = made.schemas[0]
    state: list[object] = [
        made.execute(
            'SELECT relname, oid::text FROM pg_class WHERE relnamespace = %s::regnamespace ORDER BY relname', (schema,)
        ),
        sql(made, 'SELECT ctid::text, xmin::text, * FROM {schema}.builds ORDER BY build'),
    ]
    if has_parts(made):
        state.append(sql(made, 'SELECT ctid::text, xmin::text, * FROM {schema}.parts_{build} ORDER BY ctid'))
    return state


@pytest.mark.parametrize('of_1_0', [False, True], ids=['with its table of parts', 'in the state of 1.0'])
def test_a_second_finish_and_every_read_change_nothing(made: Server, store: PostgresStore, of_1_0: bool) -> None:
    built(store, SAMPLE)
    require_parts(made)
    if of_1_0:
        drop_parts(made)
    before = stored(made)

    store.finish(BUILD)
    for read in BUILD_READS.values():
        _ = read(store)

    assert stored(made) == before


def tables_of(made: Server) -> set[str]:
    """Those of every schema of the test, as ``schema.table``."""
    found: set[str] = set()
    for schema in made.schemas:
        rows = made.execute('SELECT tablename FROM pg_tables WHERE schemaname = %s', (schema,))
        found |= {f'{schema}.{name}' for (name,) in rows}
    return found


def other_build(digit: str) -> str:
    return '0' * 31 + digit


@pytest.fixture
def another_role(made: Server) -> Iterator[str]:
    role = f'tsi_test_{uuid.uuid4().hex}'
    _ = made.execute(f'CREATE ROLE {role}')
    try:
        yield role
    finally:
        _ = made.execute(f'DROP OWNED BY {role}')
        _ = made.execute(f'DROP ROLE {role}')


def test_a_removal_clears_marked_parts_left_by_1_0_and_no_other_table(
    made: Server, store: PostgresStore, another_role: str
) -> None:
    built(store, SAMPLE)
    left = [OTHER_BUILD, other_build('3')]
    for build in left:
        built(store, SAMPLE, build=build)
        require_parts(made, build)
        removed_as_by_1_0(made, build)
    schema, elsewhere = made.schemas[0], made.schema()
    _ = made.execute(f'CREATE SCHEMA {elsewhere}')
    legacy = other_build('b')
    built(store, SAMPLE, build=legacy)
    _ = made.execute(f'COMMENT ON TABLE {schema}.parts_{legacy} IS NULL')
    removed_as_by_1_0(made, legacy)
    require_parts(made, legacy)

    def make(name: str) -> None:
        _ = made.execute(f'CREATE TABLE {name} (word text)')

    # Each of these has one thing that a build still has: its entry, or one of the four tables.
    entry = f'INSERT INTO {schema}.builds (build, dimensions, similarity) VALUES (%s, 3, %s)'  # noqa: S608
    _ = made.execute(entry, (other_build('4'), 'dot'))
    make(f'{schema}.parts_{other_build("4")}')
    for digit, part in zip('5678', ('records', 'fields', 'vectors', 'words'), strict=True):
        make(f'{schema}.{part}_{other_build(digit)}')
        make(f'{schema}.parts_{other_build(digit)}')
    # Names that are not those of a table of parts, another schema, and another owner.
    orphan = other_build('9')
    for name in (
        'parts_backup',
        f'parts_{orphan[1:]}',
        f'parts_{orphan}0',
        f'parts_{orphan}_old',
        f'"parts_{"A" * 32}"',
        f'parts_{"g" * 32}',
        f'partsx{orphan}',
        f'old_parts_{orphan}',
    ):
        make(f'{schema}.{name}')
    make(f'{elsewhere}.parts_{orphan}')
    make(f'{schema}.parts_{other_build("a")}')
    _ = made.execute(f'ALTER TABLE {schema}.parts_{other_build("a")} OWNER TO {another_role}')
    unrelated = f'{schema}.parts_{orphan}'
    make(unrelated)
    _ = made.execute(f'INSERT INTO {unrelated} VALUES (%s)', ('keep this row',))  # noqa: S608
    before = tables_of(made)

    store.remove(BUILD)

    own = {f'{schema}.{part}_{BUILD}' for part in ('records', 'fields', 'vectors', 'words', 'parts')}
    orphans = {f'{schema}.parts_{build}' for build in left}
    assert before >= own | orphans
    assert sorted(before - tables_of(made)) == sorted(own | orphans)
    assert has_parts(made, legacy)
    assert made.execute(f'SELECT word FROM {unrelated}') == [('keep this row',)]  # noqa: S608


def test_a_removal_leaves_the_parts_of_a_build_that_is_being_finished(made: Server, store: PostgresStore) -> None:
    built(store, SAMPLE)
    orphan = other_build('3')
    built(store, SAMPLE, build=orphan)
    require_parts(made, orphan)
    removed_as_by_1_0(made, orphan)
    store.create(OTHER_BUILD, layout())
    store.write(OTHER_BUILD, SAMPLE)
    # With a limit: a sweep that waits for the build would wait for ever, because the build waits for it.
    remover = of_the_collection(made, lock_timeout='20s')
    removed: list[bool] = []

    def remove(_number: int, query: str) -> None:
        if "state = 'finished'" in query:  # the tables of the build are made, but not committed
            made.before = None
            remover.remove(BUILD)
            removed.append(not has_parts(made, orphan))

    made.before = remove
    store.finish(OTHER_BUILD)

    assert removed == [True], 'the removal during the finish cleared no left table'
    require_parts(made, OTHER_BUILD)
    assert store.counts(OTHER_BUILD) == Counts(records=2, fields=3, vectors=2)


def left_by_1_0(made: Server, store: PostgresStore) -> str:
    """A build to remove, and beside it the table of parts of one that 1.0 removed."""
    built(store, SAMPLE)
    orphan = other_build('3')
    built(store, SAMPLE, build=orphan)
    require_parts(made, orphan)
    removed_as_by_1_0(made, orphan)
    return orphan


def test_a_removal_keeps_an_unrelated_table_that_replaced_a_left_table(made: Server, store: PostgresStore) -> None:
    orphan = left_by_1_0(made, store)
    table = f'{made.schemas[0]}.parts_{orphan}'

    def replace_before_lock(_number: int, query: str) -> None:
        if query.startswith('LOCK TABLE') and f'parts_{orphan}' in query:
            made.before = None
            _ = made.execute(f'ALTER TABLE {table} RENAME TO put_aside')
            _ = made.execute(f'CREATE TABLE {table} (word text)')

    made.before = replace_before_lock
    store.remove(BUILD)

    assert made.before is None, 'the table was not replaced'
    assert has_parts(made, orphan)
    with pytest.raises(BuildGoneError):
        _ = store.counts(BUILD)


def test_a_removal_does_not_wait_for_ever_for_a_left_table_that_somebody_holds(
    made: Server, store: PostgresStore
) -> None:
    orphan = left_by_1_0(made, store)
    with closing(made.connect()) as holder, ThreadPoolExecutor(1) as pool:
        holder.cursor().execute(f'LOCK TABLE {made.schemas[0]}.parts_{orphan} IN ACCESS SHARE MODE')
        removal = pool.submit(store.remove, BUILD)
        try:
            removal.result(timeout=60)  # only so that a removal that hangs fails the test
        finally:
            holder.rollback()

        with pytest.raises(BuildGoneError):
            _ = store.counts(BUILD)
    assert has_parts(made, orphan)

    built(store, SAMPLE, build=OTHER_BUILD)
    store.remove(OTHER_BUILD)

    assert not has_parts(made, orphan), 'no later removal cleared the table'


def test_a_removal_succeeds_when_the_clearing_of_a_left_table_fails(made: Server, store: PostgresStore) -> None:
    orphan = left_by_1_0(made, store)
    failed: list[str] = []

    def end(number: int, query: str) -> None:
        if 'DROP' in query and f'parts_{orphan}' in query:
            made.before = None
            failed.append(query)
            made.end(number)

    made.before = end
    store.remove(BUILD)

    assert failed, 'the removal did not try to drop the left table'
    with pytest.raises(BuildGoneError):
        _ = store.counts(BUILD)
