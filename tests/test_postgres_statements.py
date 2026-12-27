"""What the PostgreSQL store sends and how it takes the answers, on a server that is only pretended.

For what a real server does not do on demand: a pool without a connection, a replica, a snapshot that is just too old.
``test_postgres_store`` holds everything that a real server can show.
"""

from __future__ import annotations

import binascii
from collections.abc import Callable
from collections.abc import Sequence
from contextlib import nullcontext
from contextlib import suppress
from dataclasses import dataclass
from dataclasses import field
from enum import IntEnum
import itertools
import json
import re
import sys
import traceback
from types import ModuleType
from types import SimpleNamespace
from typing import Any
from typing import cast
from typing import override

import numpy as np
import pytest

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
from terminology_semantic_index.catalog import Counts
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import StoreTimeoutError
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import Candidates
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
        'SHOW': [[('UTF8',)]],
        'set_config': [[(*['on'] * 7, 'pg_temp_3 pg_catalog public')]],
        'pg_is_in_recovery': [[(False,)]],
        'to_regclass': [[(True,)]],
        'FOR UPDATE': [[('open', 2, 'cosine')]],
        'SELECT totals': [[(json.dumps(totals),)]],
        'WITH held': [[(json.dumps(totals),)]],
        'SELECT similarity': [[('cosine', 3)]],
        'SELECT searched': [[(3, 1.0)]],
        'SELECT 1 FROM "terms".builds': [[(1,)]],
        'SELECT count(*) FROM': [[(0,)]],
        'SELECT format': [[(1, 'v', 'document')]],
    }
    return Pretended(usual | answers)


def store_on(pretended: Pretended) -> PostgresStore:
    return PostgresStore(pretended.connect, 'terms')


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


def sqlalchemy(driver_connection: Any) -> Stated:
    """``raw_connection()``: its own ``info`` is a dictionary, and what it lacks it asks the driver's connection."""
    return Stated(driver_connection, info={}, driver_connection=driver_connection)


# The state of a connection in each shape: outside of a transaction, in an open one, and in a failed one.
SHAPES: dict[str, tuple[Callable[[Any], Any], bool]] = {
    'psycopg-idle': (lambda inside: psycopg(inside, Status.IDLE), False),
    'psycopg-open': (lambda inside: psycopg(inside, Status.INTRANS), True),
    'psycopg-failed': (lambda inside: psycopg(inside, Status.INERROR), True),
    'psycopg2-idle': (lambda inside: psycopg(inside, 0), False),
    'psycopg2-open': (lambda inside: psycopg(inside, 2), True),
    'psycopg2-failed': (lambda inside: psycopg(inside, 3), True),
    'sqlalchemy-psycopg-idle': (lambda inside: sqlalchemy(psycopg(inside, 0)), False),
    'sqlalchemy-psycopg-open': (lambda inside: sqlalchemy(psycopg(inside, 2)), True),
    'sqlalchemy-psycopg-failed': (lambda inside: sqlalchemy(psycopg(inside, 3)), True),
    'sqlalchemy-pg8000-idle': (lambda inside: sqlalchemy(pg8000_shape(inside, False)), False),
    'sqlalchemy-pg8000-in-transaction': (lambda inside: sqlalchemy(pg8000_shape(inside, True)), True),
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
        _ = PostgresStore(lambda: cast('Any', given), 'terms').read_catalog()

    text = str(refused.value)
    assert type(given).__name__ in text
    assert 'asyncpg' in text and 'raw_connection' in text
    assert 'postgresql://' not in text


@pytest.mark.parametrize('fails', [False, True], ids=['closes', 'close-fails'])
def test_what_is_refused_as_no_connection_is_closed(fails: bool) -> None:
    """``engine.connect()`` of SQLAlchemy would keep its place in the pool."""
    closed = list[int]()

    def close() -> None:
        closed.append(1)
        if fails:
            raise DatabaseError('gone away')

    given: Any = SimpleNamespace(commit=print, rollback=print, close=close)

    with pytest.raises(IndexStorageError, match='connection of the Python DB-API'):
        _ = PostgresStore(lambda: given, 'terms').read_catalog()

    assert closed == [1]


def test_the_check_of_a_pool_that_leaves_a_transaction_open_is_named() -> None:
    """The one setup of a common pool that is refused although nobody forgot anything."""
    lent: Any = sqlalchemy(pg8000_shape(server(), True))
    lent.__dict__['invalidate'] = lambda: lent.__dict__.update(driver_connection=None)  # as SQLAlchemy does
    own: Any = pg8000_shape(server(), True)

    with pytest.raises(IndexStorageError, match='pool_pre_ping'):
        _ = PostgresStore(lambda: lent, 'terms').read_catalog()
    with pytest.raises(IndexStorageError) as refused:
        _ = PostgresStore(lambda: own, 'terms').read_catalog()

    assert 'pool_pre_ping' not in str(refused.value)


def test_a_pool_does_not_lend_a_refused_connection_again() -> None:
    """A pool cleans what it gets back. What it set when it connected is gone then, and the next loan looks well."""
    said = list[str]()
    inside: Any = sqlalchemy(psycopg(server(), 2))
    inside.__dict__.update(invalidate=lambda: said.append('invalidate'), close=lambda: said.append('close'))

    with pytest.raises(IndexStorageError, match='in the middle of a transaction'):
        _ = PostgresStore(lambda: inside, 'terms').read_catalog()

    assert said == ['invalidate', 'close']


@pytest.mark.parametrize('failing', ['SET TRANSACTION', 'SHOW'])
def test_a_pool_does_not_lend_a_lost_connection_again(failing: str) -> None:
    """The rollback of pg8000 sends nothing outside of a transaction, so SQLAlchemy would not notice the loss."""
    said = list[str]()
    lent: Any = sqlalchemy(pg8000_shape(server(**{failing: [[DatabaseError('network error')]]}), False))
    lent.__dict__.update(invalidate=lambda: said.append('invalidate'), close=lambda: said.append('close'))

    with pytest.raises(IndexStorageError, match='cannot begin a transaction'):
        _ = PostgresStore(lambda: lent, 'terms').read_catalog()

    assert said == ['invalidate', 'close']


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
    ],
    ids=['lost-before', 'lost-meanwhile', 'alive', 'of-a-pool-that-wants-no-close'],
)
def test_a_lost_connection_goes_back_to_the_pool_of_psycopg(lost_at: str, close_returns: bool, said: str) -> None:
    """Or else its place in the pool stays taken, and after some losses no connection is left."""
    ends = list[tuple[str, object]]()
    lent: Any = OfPool(server().answers)
    pool = SimpleNamespace(close_returns=close_returns, putconn=lambda given: ends.append(('returned', given)))
    lent.__dict__.update(lost_at=lost_at, _pool=pool, close=lambda: ends.append(('close', lent)))

    with pytest.raises(IndexStorageError) if lost_at else nullcontext():
        _ = PostgresStore(lambda: lent, 'terms').read_catalog()

    assert ends == [(said, lent)]


@pytest.mark.parametrize(('shape', 'busy'), SHAPES.values(), ids=SHAPES)
def test_a_connection_in_a_transaction_is_refused_before_anything_is_sent(
    shape: Callable[[Any], Any], busy: bool
) -> None:
    pretended = Noting(server().answers)
    store = PostgresStore(lambda: shape(pretended), 'terms')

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

    store = PostgresStore(connect, 'terms')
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
    pretended = server(set_config=[[(*['on'] * 7, path)]])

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
    pretended.failures = [DatabaseError('no connection'), DatabaseError('no connection')]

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
    pretended.failures = [DatabaseError('no connection'), DatabaseError('no connection')]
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
    assert store_on(server()).counts(BUILD) == Counts(records=2, fields=3, vectors=2)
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


def test_an_error_of_another_module_with_the_same_name_is_passed_on() -> None:
    pretended = server()
    pretended.failures = [
        binascii.Error('bad secret'),
    ]

    with pytest.raises(binascii.Error):
        _ = store_on(pretended).read_catalog()


# The answer of a word search.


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
        _ = PostgresStore(pretended.connect, 'terms').read_catalog()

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
        named('TimeoutError', Exception),  # of SQLAlchemy, whose pool is empty
    ],
    ids=['network', 'psycopg', 'psycopg-pool', 'sqlalchemy'],
)
def test_a_connection_that_does_not_come_in_time_is_a_timeout(late: BaseException) -> None:
    pretended = server()
    pretended.failures = [late, late]
    store = PostgresStore(pretended.connect, 'terms')

    with pytest.raises(StoreTimeoutError, match='No connection') as refused:
        _ = store.read_catalog()

    assert refused.value.code == 'store_timeout'
    assert 'hunter2' not in error_text(store.read_catalog)


def test_a_driver_that_stops_waiting_for_a_statement_is_a_timeout() -> None:
    """pg8000 raises an error of its own then, which names the one of the network as its cause."""
    late = DatabaseError('network error')
    late.__cause__ = TimeoutError('timed out')

    with pytest.raises(StoreTimeoutError):
        _ = PostgresStore(server(to_regclass=[[late]]).connect, 'terms').read_catalog()


def test_a_timeout_keeps_its_code_and_asks_the_server_nothing_more() -> None:
    pretended = server(**{'SELECT similarity': [[failed('57014', 'psycopg')]]})
    asked = list[int]()

    def connect() -> Any:
        if pretended.statements('SELECT similarity'):
            asked.append(1)
            raise DatabaseError('gone away')
        return pretended

    with pytest.raises(StoreTimeoutError):
        _ = PostgresStore(connect, 'terms').candidates(BUILD, [], pack(ALIGNED), ALL)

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

    pretended = Broken({'SHOW': [[('UTF8',)]], 'pg_is_in_recovery': [[error]]})

    with pytest.raises(ValueError, match='cannot be closed') as raised:
        _ = store_on(pretended).read_catalog()

    shown = ''.join(traceback.format_exception(raised.value))
    assert 'disk full' in shown and 'SENTINEL' not in shown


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
