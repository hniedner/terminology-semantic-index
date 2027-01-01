"""What the PostgreSQL store sends and how it takes the answers, on a server that is only pretended.

For what a real server does not do on demand: a pool without a connection, a replica, a snapshot that is just too old.
``test_postgres_store`` holds everything that a real server can show.
"""

from __future__ import annotations

import binascii
from collections.abc import Callable
from collections.abc import Sequence
from contextlib import ExitStack
from contextlib import nullcontext
from contextlib import suppress
from dataclasses import dataclass
from dataclasses import field
from enum import IntEnum
import gc
import itertools
import json
import re
import sys
import traceback
from types import ModuleType
from types import SimpleNamespace
from typing import Any
from typing import Never
from typing import cast
from typing import override
from weakref import ref

import numpy as np
import pytest

from postgres_client import OWNER
from store_contract import ALIGNED
from store_contract import ALL
from store_contract import BUILD
from store_contract import SAMPLE
from store_contract import cell
from store_contract import error_text
from store_contract import layout
from store_contract import pack
from store_contract import record
from store_contract import rid
from terminology_semantic_index import postgres_connection
from terminology_semantic_index.catalog import Counts
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import StoreRoleError
from terminology_semantic_index.errors import StoreTimeoutError
from terminology_semantic_index.postgres_connection import READ
from terminology_semantic_index.postgres_connection import Access
from terminology_semantic_index.postgres_connection import transaction
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import Candidates
from terminology_semantic_index.store import CatalogConflictError
from terminology_semantic_index.store import Filter


class DatabaseError(Exception):
    """As a DB-API driver names it."""


@dataclass
class Pretended:
    """Answers each statement with the rows of the first text that it holds, and every other one with nothing.

    Rows in a list of lists are for one statement after the other; the last ones stay. An error in place of a row is
    raised.
    """

    answers: dict[str, list[list[Any]]]
    sent: list[tuple[str, Sequence[Any]]] = field(default_factory=list[tuple[str, Sequence[Any]]])
    failures: list[BaseException] = field(default_factory=list[BaseException])
    autocommit: bool = False
    rowcount: int = 1
    _rows: list[Any] = field(default_factory=list[Any])

    def connect(self) -> Any:
        if self.failures:
            raise self.failures.pop(0)
        return self

    def cursor(self) -> Any:
        return self

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass

    def close(self) -> None:
        pass

    def execute(self, query: str, values: Sequence[Any] = ()) -> None:
        self.sent.append((query, values))
        found = next((rows for text, rows in self.answers.items() if text in query), [[]])
        self._rows = list(found.pop(0) if len(found) > 1 else found[0])
        if self._rows and isinstance(self._rows[0], Exception):
            raise self._rows[0]

    def fetchone(self) -> Any:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[Any]:
        return self._rows

    def statements(self, text: str) -> list[tuple[str, Sequence[Any]]]:
        return [one for one in self.sent if text in one[0]]


def server(**answers: list[list[Any]]) -> Pretended:
    """A primary server with a finished build. An answer is named by its key, or by the text of a statement."""
    totals = {'records': 2, 'fields': 3, 'written': 3, 'vectors': 2, 'statistics': [3, 4]}
    usual: dict[str, list[list[Any]]] = {
        'SHOW role': [[(OWNER,)]],
        'SHOW': [[('UTF8',)]],
        'set_config': [[(*['on'] * 7, OWNER, '0', 'pg_temp_3 pg_catalog public')]],
        'pg_is_in_recovery': [[(False,)]],
        'has_table_privilege': [[(False,)]],  # a build written before there were parts
        'to_regclass': [[(True,)]],
        'FOR UPDATE': [[('open', 2, 'cosine')]],
        'SELECT totals': [[(json.dumps(totals),)]],
        'WITH held': [[(json.dumps(totals),)]],
        'SELECT count(*) AS parts,': [[(4, 0, '42')]],
        'SELECT count(*) AS terms,': [[(4, '42')]],
        'SELECT similarity': [[('cosine', 3)]],
        'SELECT searched': [[(3, 1.0)]],
        'SELECT 1 FROM "terms".builds': [[(1,)]],
        'SELECT count(*) FROM': [[(0,)]],
        'SELECT format': [[(1, 'v', 'document')]],
    }
    return Pretended(answers | {text: rows for text, rows in usual.items() if text not in answers})


def store_on(pretended: Pretended) -> PostgresStore:
    return PostgresStore(pretended.connect, 'terms', role=OWNER)


@pytest.mark.parametrize('readable', [True, False], ids=['parts-readable', 'parts-not-readable'])
def test_readiness_mark_checks_word_parts_when_the_search_can_read_them(readable: bool) -> None:
    database = server(has_table_privilege=[[(readable,)]])

    _ = store_on(database).mark(BUILD)

    [(query, _)] = database.statements('SELECT EXISTS (SELECT FROM')
    parts = f'SELECT part FROM "terms".parts_{BUILD}'  # noqa: S608 - expected trace, not SQL execution
    assert (parts in query) == readable


class Noting(Pretended):
    """Notes also the end of a transaction among what is sent."""

    @override
    def commit(self) -> None:
        self.sent.append(('COMMIT', ()))

    @override
    def rollback(self) -> None:
        self.sent.append(('ROLLBACK', ()))


class Status(IntEnum):
    """``TransactionStatus`` of psycopg 3; psycopg2 gives the plain numbers."""

    IDLE = 0
    INTRANS = 2
    INERROR = 3


class Stated:
    """A connection that tells its state: the given attributes, and else those of the connection inside."""

    def __init__(self, inside: Any, **attributes: object) -> None:
        self._inside = inside
        self.__dict__.update(attributes)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inside, name)


def psycopg(inside: Any, status: int) -> Stated:
    return Stated(inside, info=SimpleNamespace(transaction_status=status))


def pg8000_shape(inside: Any, in_transaction: bool) -> Stated:
    return Stated(inside, _in_transaction=in_transaction)


# The state of a connection in each shape: outside of a transaction, in an open one, and in a failed one.
SHAPES: dict[str, tuple[Callable[[Any], Any], bool]] = {
    'psycopg-idle': (lambda inside: psycopg(inside, Status.IDLE), False),
    'psycopg-open': (lambda inside: psycopg(inside, Status.INTRANS), True),
    'psycopg-failed': (lambda inside: psycopg(inside, Status.INERROR), True),
    'psycopg2-idle': (lambda inside: psycopg(inside, 0), False),
    'psycopg2-open': (lambda inside: psycopg(inside, 2), True),
    'psycopg2-failed': (lambda inside: psycopg(inside, 3), True),
    'pg8000-idle': (lambda inside: pg8000_shape(inside, False), False),
    'pg8000-in-transaction': (lambda inside: pg8000_shape(inside, True), True),
}


class OfAsyncpg:
    """Has a cursor and transactions, but no way to commit or roll back on the connection."""

    def cursor(self) -> None: ...
    async def close(self) -> None: ...


class Awaited(OfAsyncpg):
    """The asynchronous connection of psycopg has every name, and each only promises to do it."""

    async def commit(self) -> None: ...
    async def rollback(self) -> None: ...


@pytest.mark.parametrize(
    'given', [None, 'postgresql://', OfAsyncpg(), Awaited()], ids=['none', 'text', 'asyncpg', 'async']
)
def test_what_is_no_connection_of_the_db_api_is_refused_with_what_is_needed(given: object) -> None:
    with pytest.raises(IndexStorageError, match='connection of the Python DB-API, such as of psycopg') as refused:
        _ = PostgresStore(lambda: cast('Any', given), 'terms', role=OWNER).read_catalog()

    text = str(refused.value)
    assert type(given).__name__ in text
    assert 'asyncpg' in text
    assert 'postgresql://' not in text


@pytest.mark.parametrize('missing', ['cursor', 'commit', 'rollback', 'close'])
def test_each_method_that_the_store_calls_is_asked_for(missing: str) -> None:
    methods = dict.fromkeys(('cursor', 'commit', 'rollback', 'close'), print) | {missing: None}

    with pytest.raises(IndexStorageError, match='connection of the Python DB-API'):
        _ = PostgresStore(lambda: cast('Any', SimpleNamespace(**methods)), 'terms', role=OWNER).read_catalog()


@pytest.mark.parametrize('fails', [False, True], ids=['closes', 'close-fails'])
def test_what_is_refused_as_no_connection_is_closed(fails: bool) -> None:
    """It can have a place in a pool."""
    closed = list[int]()

    def close() -> None:
        closed.append(1)
        if fails:
            raise DatabaseError('gone away')

    given: Any = SimpleNamespace(commit=print, rollback=print, close=close)

    with pytest.raises(IndexStorageError, match='connection of the Python DB-API'):
        _ = PostgresStore(lambda: given, 'terms', role=OWNER).read_catalog()

    assert closed == [1]


class OfPool(Pretended):
    """A connection of psycopg from psycopg_pool: once it is lost, its ``close`` does nothing, also for the pool."""

    lost_at: str = ''
    closed: bool = False

    @override
    def execute(self, query: str, values: Sequence[Any] = ()) -> None:
        if self.lost_at and self.lost_at in query:
            self.closed = True
            raise DatabaseError('terminating connection')
        super().execute(query, values)


@pytest.mark.parametrize(
    ('lost_at', 'close_returns', 'said'),
    [
        ('SET TRANSACTION', True, 'returned'),
        ('SELECT format', True, 'returned'),
        ('', True, 'close'),
        ('SELECT format', False, 'close'),
        ('SELECT format', None, 'close'),
    ],
    ids=['lost-before', 'lost-meanwhile', 'alive', 'of-a-pool-that-wants-no-close', 'of-a-pool-before-close-returns'],
)
def test_a_lost_connection_goes_back_to_the_pool_of_psycopg(
    lost_at: str, close_returns: bool | None, said: str
) -> None:
    """Or else its place in the pool stays taken, and after some losses no connection is left."""
    ends = list[tuple[str, object]]()
    lent: Any = OfPool(server().answers)
    pool = SimpleNamespace(putconn=lambda given: ends.append(('returned', given)))
    if close_returns is not None:
        pool.close_returns = close_returns
    lent.__dict__.update(lost_at=lost_at, _pool=pool, close=lambda: ends.append(('close', lent)))

    with pytest.raises(IndexStorageError) if lost_at else nullcontext():
        _ = PostgresStore(lambda: lent, 'terms', role=OWNER).read_catalog()

    assert ends == [(said, lent)]


@pytest.mark.parametrize(('shape', 'busy'), SHAPES.values(), ids=SHAPES)
def test_a_connection_in_a_transaction_is_refused_before_anything_is_sent(
    shape: Callable[[Any], Any], busy: bool
) -> None:
    pretended = Noting(server().answers)
    store = PostgresStore(lambda: shape(pretended), 'terms', role=OWNER)

    if busy:
        with pytest.raises(IndexStorageError, match='transaction') as refused:
            _ = store.read_catalog()
        assert (refused.value.code, pretended.sent) == ('storage', [])
    else:
        assert store.read_catalog() is not None


def test_a_connection_that_tells_no_state_is_rolled_back_before_it_is_used() -> None:
    pretended = Noting(server().answers)

    assert store_on(pretended).read_catalog() is not None

    assert pretended.sent[0] == ('ROLLBACK', ())


def test_a_driver_that_does_not_tell_its_autocommit_mode_is_accepted() -> None:
    """The attribute is an optional part of the DB-API."""
    pretended = server()

    class Silent:
        def __getattr__(self, name: str) -> Any:
            if name == 'autocommit':
                raise AttributeError(name)
            return getattr(pretended, name)

    def connect() -> Any:
        return Silent()

    store = PostgresStore(connect, 'terms', role=OWNER)
    store.write(BUILD, SAMPLE)

    assert pretended.statements('INSERT INTO')


@pytest.mark.parametrize(
    ('statement', 'row'),
    [
        ('SELECT searched', (None, 1.0)),
        ('SELECT searched', (3, None)),
        ('SELECT searched', (3, float('nan'))),
        ('SELECT searched', (3, float('inf'))),
        ('SELECT similarity', ('cosine', None)),
        ('SELECT similarity', (None, 3)),
    ],
)
def test_a_build_that_lacks_a_number_is_damaged(statement: str, row: tuple[object, ...]) -> None:
    store = store_on(server(**{statement: [[row]]}))

    with pytest.raises(IndexStorageError, match=f'build {BUILD} is damaged'):
        _ = store.candidates(BUILD, ['alpha'], pack(ALIGNED), ALL)


@pytest.mark.parametrize('encoding', ['LATIN1', 'SQL_ASCII', b'SQL_ASCII'], ids=str)
def test_a_connection_that_cannot_send_every_character_is_refused(encoding: object) -> None:
    """Else only the first query with such a character would fail."""
    pretended = server(**{'SHOW client_encoding': [[(encoding,)]]})
    # psycopg gives every text as bytes for SQL_ASCII
    known = b'UTF8' if isinstance(encoding, bytes) else 'UTF8'
    pretended.answers = {'SHOW client': [[(encoding,)]], 'SHOW server': [[(known,)]]} | pretended.answers

    with pytest.raises(IndexStorageError, match='client_encoding'):
        _ = store_on(pretended).read_catalog()

    assert not pretended.statements('SELECT format')


DAMAGED_ROWS = {
    'attributes-a-list': ('K1', 's', '{}', '[1]', '[[0, "alpha", null]]'),
    'attributes-of-numbers': ('K1', 's', '{}', '{"status": [1]}', '[[0, "alpha", null]]'),
    'attributes-no-json': ('K1', 's', '{}', '{', '[[0, "alpha", null]]'),
    'field-of-numbers': ('K1', 's', '{}', '{}', '[[0, 1, null]]'),
    'field-too-short': ('K1', 's', '{}', '{}', '[[0]]'),
    'fields-an-object': ('K1', 's', '{}', '{}', '{"a": 1}'),
}


@pytest.mark.parametrize('row', DAMAGED_ROWS.values(), ids=DAMAGED_ROWS)
def test_a_damaged_record_is_a_storage_error(row: tuple[str, ...]) -> None:
    store = store_on(server(FETCH=[[row], []]))

    with pytest.raises(IndexStorageError, match='A stored record is damaged'):
        _ = list(store.scan(BUILD))


@pytest.mark.parametrize('holders', [-1, -5, 4])
def test_an_impossible_number_of_fields_with_a_word_is_damage(holders: int) -> None:
    store = store_on(server(**{'SELECT word, holders': [[('alpha', holders)]]}))

    with pytest.raises(IndexStorageError, match='do not match each other'):
        _ = list(store.words(BUILD, ['alpha'], ALL))


def test_a_read_locks_its_tables_before_its_first_query() -> None:
    """The query takes the snapshot, which must not be older than the lock."""
    pretended = server()

    _ = store_on(pretended).total(BUILD, None, None, ALL)

    before = [query for query, _ in pretended.sent[: [query[:4] for query, _ in pretended.sent].index('LOCK')]]
    assert before and all(query.startswith(('SET', 'SHOW')) for query in before), before


@pytest.mark.parametrize('operation', ['words', 'exact', 'read', 'scan', 'embedded', 'create', 'write', 'remove'])
def test_an_ordinary_call_keeps_its_parallel_workers(operation: str) -> None:
    """Without them a search takes longer. Only a repeated call is without them, and a count of the rows of a build."""
    pretended = server()
    store = store_on(pretended)
    operations: dict[str, Callable[[], object]] = {
        'words': lambda: list(store.words(BUILD, ['alpha'], ALL)),
        'exact': lambda: store.exact(BUILD, 'alpha', ALL, 1),
        'read': lambda: store.read(BUILD, [SAMPLE[0].id]),
        'scan': lambda: list(store.scan(BUILD)),
        'embedded': lambda: list(store.embedded(BUILD)),
        'create': lambda: store.create(BUILD, layout()),
        'write': lambda: store.write(BUILD, SAMPLE),
        'remove': lambda: store.remove(BUILD),
    }

    with suppress(IndexStorageError, IndexStateError):  # the pretended server has no rows
        _ = operations[operation]()

    sent = [query for query, _ in pretended.sent]
    assert any('set_config' in query for query in sent), sent  # so the transaction began
    assert not [query for query in sent if 'max_parallel' in query]


@pytest.mark.parametrize('operation', ['create', 'write', 'finish', 'remove', 'total', 'words', 'scan', 'read'])
def test_every_transaction_on_a_build_sets_first_what_an_answer_depends_on(operation: str) -> None:
    pretended = Noting(server().answers)
    store = store_on(pretended)
    operations: dict[str, Callable[[], object]] = {
        'create': lambda: store.create(BUILD, layout()),
        'write': lambda: store.write(BUILD, SAMPLE),
        'finish': lambda: store.finish(BUILD),
        'remove': lambda: store.remove(BUILD),
        'total': lambda: store.total(BUILD, ['alpha'], None, ALL),
        'words': lambda: list(store.words(BUILD, ['alpha'], ALL)),
        'scan': lambda: list(store.scan(BUILD)),
        'read': lambda: store.read(BUILD, [SAMPLE[0].id]),
    }

    with suppress(IndexStorageError, IndexStateError):  # the pretended server has no rows
        _ = operations[operation]()

    transactions = ' '.join(query.split()[0] if 'set_config' not in query else 'SETTLE' for query, _ in pretended.sent)
    begun = [one.split() for one in transactions.split('ROLLBACK') if one.strip()]
    assert begun
    for one in begun:
        rest = list(itertools.dropwhile(lambda word: word in {'SET', 'SHOW', 'LOCK'}, one))
        assert rest[:1] == ['SETTLE'], transactions


def test_a_schema_with_a_name_like_that_of_the_server_is_not_taken_for_it() -> None:
    path = '\tpg_catalog pg_catalog public'
    pretended = server(set_config=[[(*['on'] * 7, OWNER, '0', path)]])

    with pytest.raises(IndexCapabilityError, match='before pg_catalog'):
        _ = store_on(pretended).total(BUILD, None, None, ALL)


def test_the_settings_of_an_answer_hold_only_until_the_end_of_the_transaction() -> None:
    pretended = server()

    _ = store_on(pretended).total(BUILD, None, None, ALL)

    [settled] = [query for query, _ in pretended.sent if 'set_config' in query]
    assert settled.count('set_config(') == settled.count(', true)') + settled.count('current_schemas(true)') - 1
    values = {
        'array_nulls': 'on',
        'transform_null_equals': 'off',
        'standard_conforming_strings': 'on',
        'gin_fuzzy_search_limit': '0',
        'plan_cache_mode': 'force_custom_plan',
        'extra_float_digits': '1',
        'bytea_output': 'hex',
    }
    for setting, value in values.items():
        assert f"set_config('{setting}', '{value}', true)" in settled


# A write that fails before the database knows of it.


def test_a_write_without_a_connection_is_not_forgotten() -> None:
    pretended = server()
    store = store_on(pretended)
    pretended.failures = [DatabaseError('no connection')]

    with pytest.raises(IndexStorageError):
        store.write(BUILD, SAMPLE)

    with pytest.raises(IndexStateError, match='lacks the records of a write that failed'):
        store.finish(BUILD)
    with pytest.raises(IndexStateError, match='lacks the records of a write that failed'):
        store.write(BUILD, SAMPLE)


def test_an_interrupted_write_is_not_forgotten() -> None:
    pretended = server()
    store = store_on(pretended)
    pretended.failures = [KeyboardInterrupt()]

    with pytest.raises(KeyboardInterrupt):
        store.write(BUILD, SAMPLE)

    with pytest.raises(IndexStateError, match='lacks the records of a write that failed'):
        store.finish(BUILD)


def test_a_write_before_the_build_existed_does_not_spoil_it() -> None:
    pretended = server()
    store = store_on(pretended)
    pretended.failures = [DatabaseError('no connection')]
    with pytest.raises(IndexStorageError):
        store.write(BUILD, SAMPLE)

    store.create(BUILD, layout())
    store.write(BUILD, SAMPLE)
    store.finish(BUILD)

    assert pretended.statements("SET state = 'finished'")


# Arrays.


def test_no_driver_has_to_write_an_array() -> None:
    """pg8000 does not quote ``null``, which PostgreSQL then takes for no value."""
    pretended = server()
    store = store_on(pretended)
    odd = 'a"b\\c,{d} e'
    condition = Filter(any_of={'status': ('Null', odd, '')})

    store.write(BUILD, [record('null', cell('null', name='Null'), cell(name=None, kind=1), source='NULL')])
    _ = store.read(BUILD, [rid('Null', 'NULL')])
    _ = list(store.words(BUILD, ['null'], condition))
    _ = store.total(BUILD, None, None, condition)

    assert not [values for _, values in pretended.sent if any(isinstance(one, list | tuple) for one in values)]
    [(_, stored)] = pretended.statements('INSERT INTO "terms".records_')
    assert stored[:3] == ['{"2"}', '{"null"}', '{"NULL"}']
    [(_, fields)] = pretended.statements('INSERT INTO "terms".fields_')
    assert fields[4] == '{"Null",NULL}'
    [(_, asked)] = pretended.statements('asked(key, source)')
    assert asked == ['{"Null"}', '{"NULL"}']
    [(_, words)] = pretended.statements('SELECT word, holders')
    assert words == ['{"null"}']
    [(_, passing)] = pretended.statements('SELECT count(*)')
    assert passing == ['status', '{"Null","a\\"b\\\\c,{d} e",""}']


# Damage.


def test_counts_compares_the_rows_with_those_at_the_end_of_the_build() -> None:
    pretended = server()
    assert store_on(pretended).counts(BUILD) == Counts(records=2, fields=3, vectors=2)
    before = [query for query, _ in pretended.sent].index(pretended.statements('WITH held')[0][0]) - 1
    assert pretended.sent[before][0] == 'SET LOCAL max_parallel_workers_per_gather = 0'
    totals = {'records': 2, 'fields': 3, 'vectors': 2, 'statistics': [2, 3]}

    with pytest.raises(IndexStorageError, match=f'^Build {BUILD} has lost rows since it was finished'):
        _ = store_on(server(**{'WITH held': [[(json.dumps(totals),)]]})).counts(BUILD)


def test_more_fields_with_a_word_than_fields_is_damage() -> None:
    damaged = server(**{'SELECT searched': [[(0, 1.0)]], 'SELECT word, holders': [[('alpha', 2)]]})

    with pytest.raises(IndexStorageError, match='The tables of the build do not match each other'):
        _ = list(store_on(damaged).words(BUILD, ['alpha'], ALL))


KNOWS: dict[str, Callable[[PostgresStore], object]] = {
    'counts': lambda store: store.counts(BUILD),
    'words': lambda store: list(store.words(BUILD, ['alpha'], ALL)),
    'candidates': lambda store: store.candidates(BUILD, ['alpha'], pack(ALIGNED), ALL),
    'write': lambda store: store.write(BUILD, SAMPLE),
    'finish': lambda store: store.finish(BUILD),
}
NO_ENTRY: dict[str, list[list[Any]]] = {
    text: [[]]
    for text in ('FOR UPDATE', 'SELECT totals', 'SELECT similarity', 'SELECT searched', 'SELECT 1 FROM "terms".builds')
}


@pytest.mark.parametrize('name', KNOWS)
def test_a_build_with_tables_and_no_entry_is_damage(name: str) -> None:
    with pytest.raises(IndexStorageError, match='has lost what it knew about build'):
        _ = KNOWS[name](store_on(server(**NO_ENTRY)))


@pytest.mark.parametrize('name', KNOWS)
def test_a_build_of_which_nothing_is_left_is_gone(name: str) -> None:
    with pytest.raises(BuildGoneError):
        _ = KNOWS[name](store_on(server(**NO_ENTRY, to_regclass=[[(False,)]])))


def test_a_lost_table_of_records_is_damage_while_the_build_has_its_entry() -> None:
    pretended = server(
        LOCK=[[DatabaseError('relation "records_" does not exist')]], to_regclass=[[(False,)], [(True,)]]
    )

    with pytest.raises(IndexStorageError, match='does not exist'):
        _ = store_on(pretended).read(BUILD, [rid('K1')])


def test_a_record_that_lost_one_of_its_vectors_is_noticed() -> None:
    row = tuple(np.array([one], dtype=kind).tobytes() for one, kind in ((0, '>i4'), (0, '>i4'), (0, '>i2'), (1, '>f4')))

    def found(fields: int) -> Candidates:
        pretended = server(**{'SELECT r.number': [[(0, fields, 'K1', 's')]], 'string_agg': [[row]]})
        return store_on(pretended).candidates(BUILD, [], pack(ALIGNED), ALL)

    assert found(1).similarity.tolist() == [1.0]
    with pytest.raises(IndexStorageError, match='do not match each other'):
        _ = found(2)


# The catalog.


def test_a_catalog_that_was_created_after_the_snapshot_is_read_again() -> None:
    pretended = server(**{'SELECT format': [[], [(1, 'v', 'document')]]})

    assert store_on(pretended).read_catalog() == ('v', 'document')


def test_a_collection_that_is_created_while_a_reader_asks_twice_is_no_damage() -> None:
    """The reader sees no table. Had it asked again, it could have met the creation: the table without its row."""
    pretended = server(**{'to_regclass': [[(False,)], [(True,)]], 'SELECT format': [[]]})

    assert store_on(pretended).read_catalog() is None


def test_a_catalog_without_its_row_is_damage_when_it_is_read_again() -> None:
    with pytest.raises(IndexStorageError, match='has lost its catalog'):
        _ = store_on(server(**{'SELECT format': [[]]})).read_catalog()


CATALOG: dict[str, Callable[[PostgresStore], object]] = {
    'catalog_version': lambda store: store.catalog_version(),
    'read_catalog': lambda store: store.read_catalog(),
    'replace_catalog': lambda store: store.replace_catalog('new', 'v'),
}


@pytest.mark.parametrize('name', CATALOG)
def test_a_replica_is_refused(name: str) -> None:
    """Its catalog can be old, and nothing in it would show that."""
    pretended = server(pg_is_in_recovery=[[(True,)]])

    with pytest.raises(IndexStorageError, match='replica'):
        _ = CATALOG[name](store_on(pretended))

    assert not pretended.statements('UPDATE')


# Errors of a driver.


@pytest.fixture
def driver(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A driver like psycopg2, whose pool has an error that derives from the base class alone."""
    module: Any = ModuleType('pretended_driver')
    module.Error = type('Error', (Exception,), {'__module__': module.__name__})
    module.DatabaseError = type('DatabaseError', (module.Error,), {'__module__': module.__name__})
    monkeypatch.setitem(sys.modules, module.__name__, module)
    module.PoolError = type('PoolError', (module.Error,), {'__module__': 'pretended_driver.pool'})
    return module


def test_an_exhausted_pool_is_a_storage_error(driver: Any) -> None:
    pretended = server()
    pretended.failures = [driver.PoolError('connection pool exhausted')]

    text = error_text(store_on(pretended).read_catalog)

    assert re.search(r"No connection( to PostgreSQL schema terms)?: PoolError'\)$", text), text


def test_an_interface_error_is_one_of_the_driver_also_without_a_base_class_that_says_so() -> None:
    pretended = server()
    pretended.failures = [named('InterfaceError', Exception)]

    with pytest.raises(IndexStorageError, match='No connection'):
        _ = store_on(pretended).read_catalog()


def test_an_error_of_another_module_with_the_same_name_is_passed_on() -> None:
    pretended = server()
    pretended.failures = [
        binascii.Error('bad secret'),
    ]

    with pytest.raises(binascii.Error):
        _ = store_on(pretended).read_catalog()


# The answer of a word search.


# A server on which a collection can be created.
NEW_ENOUGH: dict[str, list[list[Any]]] = {
    'server_version_num': [[(190_000,)]],
    'server_encoding': [[('UTF8',)]],
    'pg_extension': [[('1.0.0', True)]],
}


def test_word_search_takes_its_answer_in_pieces() -> None:
    """A driver would otherwise keep all of it in memory."""
    rows = [('K1', 's', 0, 1.0), ('K2', 's', 0, 0.5), ('K3', 's', 1, 0.5)]
    pretended = server(**{'SELECT word, holders': [[('alpha', 3)]], 'FETCH': [rows[:2], rows[2:], []]})
    found = store_on(pretended).words(BUILD, ['alpha'], ALL)

    first = next(found)

    assert first == (rid('K1'), 0, 1.0)
    assert len(pretended.statements('FETCH')) == 1
    assert list(found) == [(rid(key), kind, score) for key, _, kind, score in rows[1:]]
    [(query, _)] = pretended.statements('@@')
    assert query.startswith('DECLARE')
    assert pretended.sent[pretended.sent.index((query, _)) - 1][0] == 'SET LOCAL cursor_tuple_fraction = 1'


# How a server tells that the collection is there: to the session, or only in its list of tables.
@pytest.mark.parametrize(('known', 'listed'), [(True, []), (False, [(1,)])], ids=['known', 'only-listed'])
def test_a_collection_that_another_one_has_just_created_is_not_created_again(known: bool, listed: list[Any]) -> None:
    """A session of a pool can still remember that the table was not there."""
    pretended = server(**NEW_ENOUGH, to_regclass=[[(known,)]], pg_tables=[listed])

    with pytest.raises(CatalogConflictError, match='exists already'):
        _ = store_on(pretended).replace_catalog('{}', None)

    [(_, asked)] = pretended.statements('pg_tables')
    assert asked == ['terms', 'catalog']
    assert not pretended.statements('CREATE')


def test_whoever_creates_a_collection_waits_for_the_same_lock_in_every_version() -> None:
    """Two versions of 1.x with different keys would create it at the same time."""
    pretended = server(**NEW_ENOUGH, to_regclass=[[(False,)]])

    _ = store_on(pretended).replace_catalog('{}', None)

    [(query, asked)] = pretended.statements('advisory')
    assert query == 'SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))'
    assert asked == ['"terms".catalog']


def failed(state: str, driver: str) -> DatabaseError:
    """An error with the SQLSTATE where psycopg, psycopg2 and pg8000 put it."""
    error = DatabaseError({'C': state, 'M': 'what it says'} if driver == 'pg8000' else 'what it says')
    if driver != 'pg8000':
        setattr(error, {'psycopg': 'sqlstate', 'psycopg2': 'pgcode'}[driver], state)
    return error


@pytest.mark.parametrize('driver', ['psycopg', 'psycopg2', 'pg8000'])
@pytest.mark.parametrize(
    ('state', 'code'),
    [
        ('55P03', 'store_locked'),
        ('40P01', 'store_locked'),
        ('53100', 'storage'),
        ('57014', 'store_timeout'),
        ('25P04', 'store_timeout'),
        ('25P03', 'store_timeout'),
        ('57P05', 'store_timeout'),
    ],
    ids=[
        'lock-not-available',
        'deadlock',
        'disk-full',
        'cancelled',
        'transaction-limit',
        'idle-limit',
        'session-limit',
    ],
)
def test_a_lock_and_a_timeout_have_codes_of_their_own(driver: str, state: str, code: str) -> None:
    pretended = server(to_regclass=[[failed(state, driver)]])

    with pytest.raises(IndexStorageError, match='what it says') as refused:
        _ = PostgresStore(pretended.connect, 'terms', role=OWNER).read_catalog()

    assert refused.value.code == code
    if code == 'store_timeout':
        assert isinstance(refused.value, StoreTimeoutError)
        assert 'before its end' in str(refused.value)


def named(name: str, base: type[Exception] = DatabaseError) -> BaseException:
    return type(name, (base,), {})('password=hunter2')


@pytest.mark.parametrize(
    'late',
    [
        TimeoutError('password=hunter2'),
        named('ConnectionTimeout'),  # of psycopg
        named('PoolTimeout'),  # of psycopg_pool
        named('TimeoutError', Exception),  # of another pool that is empty
    ],
    ids=['network', 'psycopg', 'psycopg-pool', 'another-pool'],
)
def test_a_connection_that_does_not_come_in_time_is_a_timeout(late: BaseException) -> None:
    pretended = server()
    pretended.failures = [late, late]
    store = PostgresStore(pretended.connect, 'terms', role=OWNER)

    with pytest.raises(StoreTimeoutError, match='No connection') as refused:
        _ = store.read_catalog()

    assert refused.value.code == 'store_timeout'
    assert 'hunter2' not in error_text(store.read_catalog)


def test_a_read_keeps_its_connection_refusal_if_the_removal_check_times_out() -> None:
    socket = '/private/a08-read.sock'
    credential_marker = 'a08-test-credential'
    address = f'{socket} password={credential_marker}'
    refused = ConnectionRefusedError(f'read connection refused at {address}')
    first = True

    def connect() -> Never:
        nonlocal first
        if first:
            first = False
            raise refused
        raise TimeoutError(f'removal check timed out at {address}')

    store = PostgresStore(connect, 'terms', role=OWNER)

    with pytest.raises(IndexStorageError) as failed:
        _ = store.read(BUILD, [rid('K1')])

    error = failed.value
    assert error.code == 'storage'
    assert 'No connection: ConnectionRefusedError' in str(error)
    assert error.__context__ is refused

    shown = ''.join(traceback.format_exception(error)) + repr(error)
    assert socket not in shown and credential_marker not in shown


def test_a_failed_connection_before_a_read_uses_no_removal_probe() -> None:
    refused = ConnectionRefusedError('the primary connection was refused')
    connects = 0

    def connect() -> Never:
        nonlocal connects
        connects += 1
        raise refused

    store = PostgresStore(connect, 'terms', role=OWNER)

    with pytest.raises(IndexStorageError) as failed:
        _ = store.read(BUILD, [rid('K1')])

    assert connects == 1
    assert failed.value.__context__ is refused


def test_a_driver_that_stops_waiting_for_a_statement_is_a_timeout() -> None:
    """pg8000 raises an error of its own then, which names the one of the network as its cause."""
    late = DatabaseError('network error')
    late.__cause__ = TimeoutError('timed out')

    with pytest.raises(StoreTimeoutError):
        _ = PostgresStore(server(to_regclass=[[late]]).connect, 'terms', role=OWNER).read_catalog()


def test_a_timeout_keeps_its_code_and_asks_the_server_nothing_more() -> None:
    pretended = server(**{'SELECT similarity': [[failed('57014', 'psycopg')]]})
    asked = list[int]()

    def connect() -> Any:
        if pretended.statements('SELECT similarity'):
            asked.append(1)
            raise DatabaseError('gone away')
        return pretended

    with pytest.raises(StoreTimeoutError):
        _ = PostgresStore(connect, 'terms', role=OWNER).candidates(BUILD, [], pack(ALIGNED), ALL)

    assert not asked


NEEDS_VECTORS: dict[str, tuple[str, Callable[[PostgresStore], object]]] = {
    'write': ('INSERT INTO', lambda store: store.write(BUILD, SAMPLE)),
    'candidates': ('SELECT similarity', lambda store: store.candidates(BUILD, [], pack(ALIGNED), ALL)),
}


@pytest.mark.parametrize('operation', NEEDS_VECTORS)
@pytest.mark.parametrize('state', ['42704', '42883'], ids=['no-such-type', 'no-such-function'])
def test_what_needs_the_type_vector_says_that_it_is_missing(state: str, operation: str) -> None:
    statement, run = NEEDS_VECTORS[operation]
    pretended = server(**{'pg_extension': [[('0.8.1', False)]], statement: [[failed(state, 'psycopg')]]})

    with pytest.raises(IndexCapabilityError, match='pgvector'):
        _ = run(store_on(pretended))


def test_a_lock_on_the_tables_of_a_build_keeps_its_code_also_if_the_server_goes_away_then() -> None:
    pretended = server(
        **{
            'LOCK TABLE': [[failed('55P03', 'psycopg')]],
            'to_regclass': [[failed('57P01', 'psycopg')]],
        }
    )

    with pytest.raises(IndexStorageError) as refused:
        _ = store_on(pretended).counts(BUILD)

    assert refused.value.code == 'store_locked'


@pytest.mark.parametrize('driver', ['psycopg', 'pg8000'])
def test_an_error_of_a_statement_gives_its_first_line_also_if_the_connection_cannot_be_closed(driver: str) -> None:
    error = failed('53100', driver)
    error.args = ({'C': '53100', 'M': 'disk full\nSENTINEL'},) if driver == 'pg8000' else ('disk full\nSENTINEL',)

    class Broken(Pretended):
        @override
        def close(self) -> None:
            raise ValueError('cannot be closed')

    pretended = Broken({'SHOW role': [[(OWNER,)]], 'SHOW': [[('UTF8',)]], 'pg_is_in_recovery': [[error]]})

    with pytest.raises(IndexStorageError, match='disk full') as raised:
        _ = store_on(pretended).read_catalog()

    shown = ''.join(traceback.format_exception(raised.value))
    assert 'could not be closed either: ValueError' in shown and 'SENTINEL' not in shown


@pytest.mark.parametrize('failing', ['close', 'invalidate'])
def test_a_refused_role_stays_the_error_if_the_connection_cannot_be_given_back(failing: str) -> None:
    def fails() -> None:
        raise DatabaseError('no connection')

    lent: Any = server(**{'SHOW role': [[('another',)]]})
    setattr(lent, failing, fails)

    with pytest.raises(StoreRoleError):
        _ = PostgresStore(lambda: lent, 'terms', role=OWNER).read_catalog()


@pytest.mark.parametrize('failing', ['rollback', 'SET', 'SHOW'])
def test_a_connection_that_fails_as_a_transaction_begins_is_told_without_the_words_of_the_driver(failing: str) -> None:
    """A pooler that lends another server connection makes psycopg fail here. A driver can quote the address."""

    class Refusing(Pretended):
        @override
        def rollback(self) -> None:
            if failing == 'rollback':
                raise DatabaseError('postgresql://someone:hunter2@db.example/terms')

        @override
        def execute(self, query: str, values: Sequence[Any] = ()) -> None:
            if query.startswith(failing):
                raise DatabaseError('postgresql://someone:hunter2@db.example/terms')
            super().execute(query, values)

    with pytest.raises(IndexStorageError, match='The connection cannot begin a transaction: DatabaseError') as failed:
        _ = store_on(Refusing(server().answers)).read_catalog()

    assert 'hunter2' not in ''.join(traceback.format_exception(failed.value))


@pytest.mark.parametrize('found', [('another',), ('none',), None], ids=['another', 'none', 'no-row'])
def test_a_server_that_names_another_role_than_that_of_the_store_is_asked_nothing_more(found: Any) -> None:
    pretended = server(**{'SHOW role': [[found] if found else []]})
    named = found[0] if found else 'none'

    with pytest.raises(StoreRoleError, match=f"works with the role '{named}', and the store needs '{OWNER}'"):
        _ = store_on(pretended).read_catalog()

    assert 'SHOW role' in pretended.sent[-1][0]


@pytest.mark.parametrize(
    ('state', 'said'),
    [('42704', f"refuses the role '{OWNER}'"), ('25P01', f"The role '{OWNER}' holds only inside of a transaction")],
    ids=['refused', 'no-transaction'],
)
def test_an_error_about_the_role_names_it(state: str, said: str) -> None:
    pretended = server(**{'SET TRANSACTION': [[failed(state, 'psycopg')]]})

    with pytest.raises(StoreRoleError, match=said):
        _ = store_on(pretended).read_catalog()


class Several(Pretended):
    """Has the way to the next answer, and nothing that tells whether this one has rows."""

    def nextset(self) -> bool:
        return False


def test_a_cursor_that_does_not_describe_its_answer_is_read_at_its_last_one() -> None:
    assert store_on(Several(server().answers)).read_catalog() is not None


def test_a_connection_that_is_lost_at_the_answer_is_not_taken_for_a_wrapper_that_hides_something() -> None:
    class Lost(Several):
        @override
        def fetchone(self) -> Any:
            if ';' in self.sent[-1][0]:
                raise DatabaseError('gone away')
            return super().fetchone()

    with pytest.raises(IndexStorageError, match='The connection cannot begin a transaction') as lost:
        _ = store_on(Lost(server().answers)).read_catalog()

    assert 'nextset' not in str(lost.value)


def test_a_cursor_that_hides_how_to_come_to_the_last_answer_is_told_what_is_missing() -> None:
    """A wrapper with too little around psycopg, which stands at the first answer."""

    class Plain(Pretended):
        @override
        def fetchone(self) -> Any:
            if ';' in self.sent[-1][0]:
                raise DatabaseError("the last operation didn't produce records")
            return super().fetchone()

    with pytest.raises(IndexStorageError, match='`nextset` and `description`'):
        _ = store_on(Plain(server().answers)).read_catalog()


def test_a_driver_that_prepares_every_statement_is_refused_and_told_why() -> None:
    pretended = server(**{'SET TRANSACTION': [[failed('42601', 'psycopg')]]})

    with pytest.raises(IndexStorageError, match='prepare_threshold=0'):
        _ = store_on(pretended).read_catalog()

    assert len(pretended.statements('SET')) == 1


def test_a_role_that_comes_as_bytes_is_the_same_role() -> None:
    """psycopg gives bytes in a database without an encoding. Building refuses that one, as what it is."""
    pretended = server(**{'SHOW role': [[(OWNER.encode(),)]]})

    assert store_on(pretended).read_catalog() is not None


def test_a_role_in_bytes_that_are_no_text_is_another_role() -> None:
    pretended = server(**{'SHOW role': [[(b'\xff',)]]})

    with pytest.raises(StoreRoleError, match='works with the role'):
        _ = store_on(pretended).read_catalog()


def names_of_savepoints(pretended: Pretended) -> set[str]:
    return set(re.findall('SAVEPOINT (tsi_[0-9]+)', ' '.join(query for query, _ in pretended.sent)))


def test_only_calls_that_run_at_once_have_different_savepoints() -> None:
    """A new name each time would fill the statistics of statements of an older server."""
    _ = gc.collect()  # calls of other tests that failed, and whose number would be free in the middle of this one
    in_turn, at_once = server(), [server() for _ in range(3)]
    store = store_on(in_turn)

    for _ in range(50):
        _ = store.read_catalog()
    with ExitStack() as calls:
        for one in at_once:
            _ = calls.enter_context(transaction(Access(one.connect, OWNER, None), READ, {}, 'here'))

    assert len(names_of_savepoints(in_turn)) == 1
    assert len(set.union(*map(names_of_savepoints, at_once))) == len(at_once)


class Closed(Pretended):
    """Counts how often it is closed."""

    times = 0

    @override
    def close(self) -> None:
        self.times += 1


@pytest.mark.parametrize(
    'raised', [KeyboardInterrupt, SystemExit, GeneratorExit, ValueError, OSError, DatabaseError, IndexStateError, None]
)
def test_a_connection_is_closed_once_however_its_call_ends(raised: type[BaseException] | None) -> None:
    lent = Closed(server().answers)

    with (
        nullcontext() if raised is None else pytest.raises((raised, IndexStorageError)),
        transaction(Access(lent.connect, OWNER, None), READ, {}, 'here'),
    ):
        if raised is not None:
            raise raised('ended')

    assert lent.times == 1


def test_a_connection_is_refused_while_another_call_uses_it_and_free_after_that() -> None:
    one = Closed(server().answers)
    assert store_on(server()).read_catalog() is not None  # so that this is not the first call of the process

    with transaction(Access(one.connect, OWNER, None), READ, {}, 'here'):
        with pytest.raises(IndexStorageError, match='`connect` returned a connection that another call is using'):
            _ = store_on(one).read_catalog()
        assert one.times == 0, 'the other call still needs it'

    assert store_on(one).read_catalog() is not None


def test_a_connection_is_free_after_a_call_that_failed_also_if_its_error_is_kept() -> None:
    """As a log or an error tracker keeps it, with everything that the call held."""
    one = server()

    with pytest.raises(IndexStateError) as kept, transaction(Access(one.connect, OWNER, None), READ, {}, 'here'):
        raise IndexStateError('failed')

    assert store_on(one).read_catalog() is not None
    assert kept.value.__traceback__ is not None


@pytest.mark.parametrize('raised', [KeyboardInterrupt, ValueError])
def test_an_interrupt_while_the_role_is_looked_at_after_an_error_is_passed_on(raised: type[BaseException]) -> None:
    """The time limit of a worker would be lost otherwise."""

    class Interrupted(Closed):
        limit = False

        @override
        def execute(self, query: str, values: Sequence[Any] = ()) -> None:
            if self.limit:
                raise raised
            super().execute(query, values)

    lent = Interrupted(server().answers)

    with pytest.raises(raised), transaction(Access(lent.connect, OWNER, None), READ, {}, 'here'):
        lent.limit = True
        raise CatalogConflictError('changed')

    assert lent.times == 1


@pytest.mark.parametrize(
    'second',
    [DatabaseError('aborted'), TimeoutError(), IndexStorageError('no rows')],
    ids=['driver', 'network', 'store'],
)
def test_an_error_stays_if_the_server_cannot_tell_the_role_any_more(second: Exception) -> None:
    class Silent(Pretended):
        silent = False

        @override
        def execute(self, query: str, values: Sequence[Any] = ()) -> None:
            if self.silent:
                raise second
            super().execute(query, values)

    lent = Silent(server().answers)

    with (
        pytest.raises(CatalogConflictError, match='changed'),
        transaction(Access(lent.connect, OWNER, None), READ, {}, 'here'),
    ):
        lent.silent = True
        raise CatalogConflictError('changed')


def test_nothing_is_kept_of_a_connection_after_its_call() -> None:
    """A service that opens a new connection for each call would else keep something of every one."""
    _ = gc.collect()  # calls of other tests that failed
    kept = postgres_connection._IN_USE  # pyright: ignore[reportPrivateUsage]
    before = dict(kept)

    for one in [server() for _ in range(3)]:
        _ = store_on(one).read_catalog()

    assert kept == before


def test_what_an_interrupt_has_left_of_a_call_does_not_keep_its_connection() -> None:
    """Another connection can get the number of that one, and is refused neither once nor for ever."""

    class Gone:
        pass

    one = server()
    kept = cast('dict[int, Any]', postgres_connection._IN_USE)  # pyright: ignore[reportPrivateUsage]
    kept[id(one)] = ref(Gone())

    assert store_on(one).read_catalog() is not None
    assert id(one) not in kept


def test_an_interrupt_at_the_end_of_a_call_leaves_nothing_of_its_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(*_: object) -> None:
        raise KeyboardInterrupt

    one = server()

    with suppress(KeyboardInterrupt), transaction(Access(one.connect, OWNER, None), READ, {}, 'here'):
        monkeypatch.setattr(postgres_connection, '_forget', interrupted)
    _ = gc.collect()

    assert id(one) not in postgres_connection._IN_USE  # pyright: ignore[reportPrivateUsage]
