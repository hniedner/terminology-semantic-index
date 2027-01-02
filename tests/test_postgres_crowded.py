"""A PostgreSQL server without shared memory for the parallel workers of a statement, which it says with 53100.

``candidates``, ``total`` and ``finish`` are then done once more, without workers. A full disk has the same state, so a
second failure shows what the server said both times.

The tests on a pretended server show each shape of an error and each point of an interrupt. Those on a real server,
see ``postgres_subject``, make a statement there fail with this state, which also ends its transaction as the real fault
does. Neither uses up the shared memory of a server. The last one looks at how much of it a session takes.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterator
from contextlib import closing
from contextlib import nullcontext
from dataclasses import dataclass
from dataclasses import field
from functools import partial
import traceback
from typing import Any
from typing import override

import numpy as np
import pytest

from postgres_client import OWNER
from postgres_subject import Server
from postgres_subject import WatchedConnection
from postgres_subject import server
from store_contract import ALIGNED
from store_contract import ALL
from store_contract import BUILD
from store_contract import SAMPLE
from store_contract import built
from store_contract import cell
from store_contract import collection
from store_contract import layout
from store_contract import pack
from store_contract import record
from store_contract import rid
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import StoreLockedError
from terminology_semantic_index.errors import StoreRoleError
from terminology_semantic_index.errors import StoreTimeoutError
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import Candidates
from test_postgres_pools import driver
from test_postgres_pools import way
from test_postgres_role import Roles
from test_postgres_statements import Pretended
from test_postgres_statements import Stated
from test_postgres_statements import server as pretended_server

type Call = Callable[[PostgresStore], object]

CALLS: dict[str, Call] = {
    'candidates': lambda store: store.candidates(BUILD, ['alpha'], pack(ALIGNED), ALL),
    'total': lambda store: store.total(BUILD, ['alpha'], None, ALL),
    'finish': lambda store: store.finish(BUILD),
}
# The statement that each try of a call sends once.
# For ``finish``, what begins a transaction that writes.
EACH_TRY = {'candidates': 'LOCK TABLE', 'total': 'LOCK TABLE', 'finish': 'READ COMMITTED READ WRITE'}
# The first statement that reads the data, and that can use workers.
FIRST_READING = {'candidates': 'SELECT r.number', 'total': 'SELECT count(*) FROM', 'finish': 'CREATE INDEX'}
# The one that fails here.
FAILING = {'candidates': 'string_agg', 'total': 'SELECT count(*) FROM', 'finish': 'CREATE INDEX ON'}
WORKERS_OFF = {
    'candidates': ['SET LOCAL max_parallel_workers_per_gather = 0'],
    'total': ['SET LOCAL max_parallel_workers_per_gather = 0'],
    'finish': ['SET LOCAL max_parallel_workers_per_gather = 0', 'SET LOCAL max_parallel_maintenance_workers = 0'],
}


class DatabaseError(Exception):
    """As a DB-API driver names it."""


def of_psycopg(state: str, message: str) -> Exception:
    return type('OfPsycopg', (DatabaseError,), {'sqlstate': state})(message)


def of_psycopg2(state: str, message: str) -> Exception:
    return type('OfPsycopg2', (DatabaseError,), {'pgcode': state})(message)


def of_pg8000(state: str, message: str) -> Exception:
    return DatabaseError({'C': state, 'M': message})


SHAPES = {'psycopg': of_psycopg, 'psycopg2': of_psycopg2, 'pg8000': of_pg8000}
# As a server with German messages says it.
TRANSLATED = 'konnte Shared-Memory-Segment nicht auf 1048576 Bytes vergrößern'


def full(message: str = TRANSLATED) -> Exception:
    return of_psycopg('53100', message)


def packed(kind: str, value: float) -> bytes:
    return np.array([value], dtype=kind).tobytes()


def answering(call: str, *failures: Exception, **answers: list[list[Any]]) -> dict[str, list[list[Any]]]:
    """The answers of a server on which the statement ``FAILING`` of a call fails so many times, and then succeeds."""
    columns = (packed('>i4', 1), packed('>i4', 0), packed('>i2', 0), packed('>f4', 1.0))
    rows: dict[str, list[Any]] = {'candidates': [columns], 'total': [(7,)], 'finish': []}
    usual: dict[str, list[list[Any]]] = {
        'SELECT r.number': [[(1, 1, 'K1', 's')]],
        FAILING[call]: [*([failure] for failure in failures), rows[call]],
    }
    return pretended_server(**(usual | answers)).answers


@dataclass
class Lending(Pretended):
    """Notes what it lends and gets back, and raises at one point of all that the store asks of it.

    A ``TimeoutError`` only comes from ``connect``: elsewhere, the store may take one for a failure of the driver that
    follows another one, and tell that first one.
    """

    events: list[tuple[str, int]] = field(default_factory=list[tuple[str, int]])
    at: int = 0
    raised: type[BaseException] = KeyboardInterrupt
    points: int = 0

    def point(self, *, connects: bool = False) -> None:
        if self.raised is TimeoutError and not connects:
            return
        self.points += 1
        if self.points == self.at:
            raise self.raised

    @override
    def connect(self) -> Any:
        self.point(connects=True)
        number = len(self.events) // 2
        self.events.append(('lent', number))
        return Stated(self, close=partial(self.events.append, ('back', number)))

    @override
    def rollback(self) -> None:
        self.sent.append(('ROLLBACK', ()))
        self.point()

    @override
    def commit(self) -> None:
        self.point()
        self.sent.append(('COMMIT', ()))

    @override
    def execute(self, query: str, values: Any = ()) -> None:
        self.point()
        super().execute(query, values)

    def tries(self, call: str) -> list[list[str]]:
        """The statements of each transaction that did the work of the call."""
        transactions: list[list[str]] = [[]]
        for query, _ in self.sent:
            if query == 'ROLLBACK':
                transactions.append([])
            else:
                transactions[-1].append(query)
        return [one for one in transactions if any(EACH_TRY[call] in query for query in one)]

    def require_each_given_back_before_the_next(self) -> None:
        assert self.events == [(what, number) for number in range(len(self.events) // 2) for what in ('lent', 'back')]


def store_on(lending: Lending, **options: Any) -> PostgresStore:
    return PostgresStore(lending.connect, 'terms', role=OWNER, **options)


def require_the_answer(call: str, answer: object) -> None:
    if call == 'candidates':
        assert isinstance(answer, Candidates)
        assert (list(answer.records), answer.similarity.tolist()) == ([rid('K1')], [1.0])
    else:
        assert answer == (7 if call == 'total' else None)


def require_no_chain(error: BaseException) -> str:
    """The traceback as a log would show it, which shows one exception."""
    shown = ''.join(traceback.format_exception(error))
    assert 'During handling of the above exception' not in shown, shown
    assert 'direct cause of the following exception' not in shown, shown
    return shown


# The repeat.


@pytest.mark.parametrize('shape', SHAPES.values(), ids=SHAPES)
@pytest.mark.parametrize('call', CALLS)
def test_a_call_without_shared_memory_is_done_once_more_without_workers(
    call: str, shape: Callable[[str, str], Exception]
) -> None:
    """Known by the state alone, which each driver keeps in another place."""
    lending = Lending(answering(call, shape('53100', TRANSLATED)))

    answer = CALLS[call](store_on(lending))

    require_the_answer(call, answer)
    first, second = lending.tries(call)
    assert not [query for query in first if 'max_parallel' in query]
    reading = next(place for place, query in enumerate(second) if FIRST_READING[call] in query)
    for setting in WORKERS_OFF[call]:
        assert any(setting in query for query in second[:reading]), (setting, second)
    assert lending.sent[-1] == ('COMMIT', ())
    lending.require_each_given_back_before_the_next()


@pytest.mark.parametrize('call', CALLS)
def test_a_call_that_does_not_fail_takes_one_connection_and_keeps_its_workers(call: str) -> None:
    lending = Lending(answering(call))

    answer = CALLS[call](store_on(lending))

    require_the_answer(call, answer)
    assert lending.events == [('lent', 0), ('back', 0)]
    assert len(lending.tries(call)) == 1
    assert not [query for query, _ in lending.sent if 'max_parallel' in query]


@pytest.mark.parametrize('state', ['53100', 'XX000'], ids=['retryable', 'not-retryable'])
def test_a_refused_removal_probe_preserves_the_statement_failure_and_its_retry_rule(state: str) -> None:
    failure = of_psycopg(state, 'the first statement failed')
    lending = Lending(answering('total', failure))
    connects = 0

    def connect() -> Any:
        nonlocal connects
        connects += 1
        if connects == 2:
            raise ConnectionRefusedError('the removal probe could not connect')
        return lending.connect()

    store = PostgresStore(connect, 'terms', role=OWNER)
    if state == '53100':
        require_the_answer('total', CALLS['total'](store))
        assert connects == 3
    else:
        with pytest.raises(IndexStorageError, match='the first statement failed') as refused:
            _ = CALLS['total'](store)
        assert refused.value.__context__ is failure
        assert connects == 2
    lending.require_each_given_back_before_the_next()


def test_a_removal_probe_timeout_reports_timeout_with_the_first_failure_as_cause() -> None:
    failure = of_psycopg('XX000', 'the first statement failed')
    lending = Lending(answering('total', failure))
    connects = 0

    def connect() -> Any:
        nonlocal connects
        connects += 1
        if connects == 2:
            raise TimeoutError('the removal probe timed out')
        return lending.connect()

    store = PostgresStore(connect, 'terms', role=OWNER)
    with pytest.raises(StoreTimeoutError) as refused:
        _ = CALLS['total'](store)

    assert refused.value.code == 'store_timeout'
    first = refused.value.__cause__
    assert isinstance(first, IndexStorageError) and first.code == 'storage'
    assert 'the first statement failed' in str(first)
    assert connects == 2
    lending.require_each_given_back_before_the_next()


# What is not repeated.


def nothing_left() -> dict[str, list[list[Any]]]:
    return {
        'LOCK TABLE': [[of_psycopg('42P01', 'no such table')]],
        'FOR UPDATE': [[]],
        'to_regclass': [[(False,)]],
        'SELECT 1 FROM "terms".builds': [[]],
    }


OTHERS: dict[str, tuple[Exception, type[IndexStorageError]]] = {
    'time-limit': (of_psycopg('57014', TRANSLATED), StoreTimeoutError),
    'lock': (of_pg8000('55P03', TRANSLATED), StoreLockedError),
    'out-of-memory-with-the-same-words': (
        of_psycopg2('53200', 'could not resize shared memory segment: No space left on device'),
        IndexStorageError,
    ),
    'no-state-with-the-same-words': (
        DatabaseError('53100 could not resize shared memory segment: No space left on device'),
        IndexStorageError,
    ),
}


@pytest.mark.parametrize(('failure', 'kind'), OTHERS.values(), ids=OTHERS)
@pytest.mark.parametrize('call', CALLS)
def test_another_failure_is_not_repeated(call: str, failure: Exception, kind: type[IndexStorageError]) -> None:
    lending = Lending(answering(call, failure))

    with pytest.raises(IndexStorageError) as raised:
        _ = CALLS[call](store_on(lending))

    assert type(raised.value) is kind
    assert len(lending.tries(call)) == 1


@pytest.mark.parametrize('call', CALLS)
def test_a_role_that_does_not_hold_is_not_repeated(call: str) -> None:
    other = [[(*['on'] * 7, 'another', '0', 'pg_catalog public')]]
    lending = Lending(answering(call, set_config=other))

    with pytest.raises(StoreRoleError):
        _ = CALLS[call](store_on(lending))

    assert lending.events == [('lent', 0), ('back', 0)]


@pytest.mark.parametrize('call', CALLS)
def test_a_build_that_is_gone_is_not_repeated(call: str) -> None:
    lending = Lending(answering(call, **nothing_left()))

    with pytest.raises(BuildGoneError):
        _ = CALLS[call](store_on(lending))

    assert len(lending.tries(call)) == 1


@pytest.mark.parametrize(
    ('call', 'damage'),
    [
        ('candidates', {'SELECT similarity': [[('cosine', None)]]}),
        ('finish', {'FOR UPDATE': [[('open', 5, 'cosine')]]}),
    ],
    ids=['candidates', 'finish'],
)
def test_damage_is_not_repeated(call: str, damage: dict[str, list[list[Any]]]) -> None:
    lending = Lending(answering(call, **damage))

    with pytest.raises(IndexStorageError, match=r'damaged|lost rows'):
        _ = CALLS[call](store_on(lending))

    assert len(lending.tries(call)) == 1


ELSEWHERE: dict[str, tuple[str, Call]] = {
    'catalog_version': ('SELECT format', lambda store: store.catalog_version()),
    'replace_catalog': ('UPDATE "terms".catalog', lambda store: store.replace_catalog('{}', 'v')),
    'counts': ('WITH held', lambda store: store.counts(BUILD)),
    'words': ('DECLARE answer', lambda store: list(store.words(BUILD, ['alpha'], ALL))),
    'exact': ('min(f.kind)', lambda store: store.exact(BUILD, 'alpha', ALL, 5)),
    'read': ('FROM unnest', lambda store: store.read(BUILD, [SAMPLE[0].id])),
    'scan': ('DECLARE answer', lambda store: list(store.scan(BUILD))),
    'embedded': ('SELECT number FROM', lambda store: list(store.embedded(BUILD))),
    'create': ('CREATE TABLE', lambda store: store.create(BUILD, layout())),
    'write': ('INSERT INTO "terms".records', lambda store: store.write(BUILD, SAMPLE)),
    'remove': ('DROP TABLE', lambda store: store.remove(BUILD)),
}


@pytest.mark.parametrize(('statement', 'call'), ELSEWHERE.values(), ids=ELSEWHERE)
def test_no_other_call_is_repeated(statement: str, call: Call) -> None:
    held: list[list[Any]] = [[('alpha', 1)]]
    pretended = pretended_server(**{statement: [[full()]], 'SELECT word, holders': held})
    lending = Lending(pretended.answers)

    with pytest.raises(IndexStorageError, match='OfPsycopg'):
        _ = call(store_on(lending))

    assert len(lending.statements(statement)) == 1


# Both tries fail. A third one would succeed here, so it would show.


def settings(role: str = OWNER, limit: str = '9000') -> list[Any]:
    return [(*['on'] * 7, role, limit, 'pg_catalog public')]


SAID = 'could not resize shared memory segment'
NO_SPACE = 'could not extend file "base/1/2": No space left on device'
# What the second try meets: the failing statement, or what the store looks at before it.
SECOND: dict[str, tuple[Exception | None, list[Any], type[IndexStorageError], str]] = {
    'full-disk': (full(NO_SPACE), settings(), IndexStorageError, 'storage'),
    'time-limit': (of_psycopg('57014', 'canceling statement'), settings(), StoreTimeoutError, 'store_timeout'),
    'lost-connection': (DatabaseError('server closed the connection'), settings(), IndexStorageError, 'storage'),
    'another-role': (None, settings(role='another'), StoreRoleError, 'store_role'),
    'no-time-limit': (None, settings(limit='0'), IndexStorageError, 'storage'),
}


@pytest.mark.parametrize(('second', 'settled', 'kind', 'code'), SECOND.values(), ids=SECOND)
@pytest.mark.parametrize('call', CALLS)
def test_a_second_failure_keeps_its_kind_and_shows_the_first_one_too(
    call: str, second: Exception | None, settled: list[Any], kind: type[IndexStorageError], code: str
) -> None:
    """Else a full disk, which has the same state, would hide behind the failure of the repeat."""
    failures = [full(f'{SAID}\nDETAIL: of the stored text')] + ([] if second is None else [second])
    lending = Lending(answering(call, *failures, set_config=[settings(), settled]))

    with pytest.raises(IndexStorageError) as raised:
        _ = CALLS[call](store_on(lending, statement_timeout=9))

    message = str(raised.value)
    assert (type(raised.value), raised.value.code) == (kind, code), message
    assert message.count(SAID) == 1, message
    if second is not None:
        assert message.count(str(second)) == 1, message
    assert 'of the stored text' not in require_no_chain(raised.value)
    assert len(lending.tries(call)) == 2
    lending.require_each_given_back_before_the_next()


@pytest.mark.parametrize('call', CALLS)
def test_what_the_server_said_both_times_alike_is_told_once(call: str) -> None:
    lending = Lending(answering(call, full(SAID), full(SAID)))

    with pytest.raises(IndexStorageError) as raised:
        _ = CALLS[call](store_on(lending))

    assert str(raised.value).count(SAID) == 1, str(raised.value)
    require_no_chain(raised.value)
    assert len(lending.tries(call)) == 2


@pytest.mark.parametrize(
    ('state', 'advised'), [('53100', True), ('57014', False)], ids=['full-again', 'another-failure']
)
@pytest.mark.parametrize('call', CALLS)
def test_a_second_53100_names_the_disk_and_the_shared_memory(call: str, state: str, advised: bool) -> None:
    """The state does not tell which of the two it is, so the one who reads has to look at both."""
    lending = Lending(answering(call, full('the first'), of_psycopg(state, 'the second')))

    with pytest.raises(IndexStorageError) as raised:
        _ = CALLS[call](store_on(lending))

    message = str(raised.value)
    assert 'the first' in message and 'the second' in message, message
    assert [word in message for word in ('disk', 'shared memory')] == [advised, advised], message


# Interrupts.


@pytest.mark.parametrize(
    ('raised', 'seen'), [(KeyboardInterrupt, KeyboardInterrupt), (TimeoutError, StoreTimeoutError)], ids=str
)
@pytest.mark.parametrize('call', CALLS)
def test_an_interrupt_at_any_point_of_a_repeated_call_gives_every_connection_back(
    call: str, raised: type[BaseException], seen: type[BaseException]
) -> None:
    """A KeyboardInterrupt at each connect, rollback, statement and commit, and a time limit at each connect, also
    between the tries. Not at lines of Python in between.
    """
    whole = Lending(answering(call, full()), raised=raised)
    require_the_answer(call, CALLS[call](store_on(whole)))

    for at in range(1, whole.points + 1):
        lending = Lending(answering(call, full()), at=at, raised=raised)

        with pytest.raises(seen):
            _ = CALLS[call](store_on(lending))

        lending.require_each_given_back_before_the_next()
        assert len(lending.tries(call)) <= 2, at


# A real server.


@pytest.fixture
def made() -> Iterator[Server]:
    some = Server(server())
    try:
        yield some
    finally:
        some.close()


@pytest.fixture
def roles(made: Server) -> Iterator[Roles]:
    some = Roles(made)
    try:
        yield some
    finally:
        some.close()


FAILS = "DO $do$ BEGIN RAISE disk_full USING MESSAGE = 'could not resize shared memory segment'; END $do$"
ASKED = (
    "SELECT current_user, current_setting('statement_timeout'), current_setting('max_parallel_workers_per_gather'), "
    "current_setting('max_parallel_maintenance_workers')"
)


@dataclass
class Crowded:
    """Connections whose statement with the text ``at`` fails once in the server, with its state 53100.

    ``had`` has, for each try of the call, what the server said about its statements on the data. ``again`` runs when
    the second try begins, before it has any lock on the build.
    """

    lend: Callable[[], Any]
    schema: str
    call: str
    at: str
    again: Callable[[], object] = lambda: None
    failed: bool = False
    tries: int = 0
    had: dict[int, set[tuple[str, ...]]] = field(default_factory=dict[int, set[tuple[str, ...]]])
    events: list[str] = field(default_factory=list[str])

    def connect(self) -> Any:
        inner = self.lend()
        self.events.append('lent')
        return GivenBack(inner, partial(self.before, inner), self.events)

    def before(self, inner: Any, query: str) -> None:
        if EACH_TRY[self.call] in query:
            self.tries += 1
            if self.tries == 2:
                _ = self.again()
        if f'"{self.schema}".' not in query or query.startswith('LOCK'):
            return
        with closing(inner.cursor()) as cursor:
            cursor.execute(ASKED)
            self.had.setdefault(self.tries, set()).add(tuple(cursor.fetchone()))
        if not self.failed and self.at in query:
            self.failed = True
            with closing(inner.cursor()) as cursor:
                cursor.execute(FAILS)


class GivenBack(WatchedConnection):
    def __init__(self, inside: Any, before: Callable[[str], None], events: list[str]) -> None:
        super().__init__(inside, before)
        self._events = events

    def close(self) -> None:
        self._events.append('back')
        self._connection.close()


def session(made: Server, kind: str = 'psycopg', **options: str) -> Callable[[], Any]:
    options = {'max_parallel_workers_per_gather': '2', 'max_parallel_maintenance_workers': '2', **options}
    return driver(kind, made.address, 'tsi_crowded', {'search_path': 'public', **options})


def layout_of(made: Server, schema: str) -> list[Any]:
    """Every table of a collection with each of its indexes."""
    return made.execute(
        'SELECT t.tablename, replace(i.indexdef, %s, %s) FROM pg_tables t LEFT JOIN pg_indexes i '
        'USING (schemaname, tablename) WHERE t.schemaname = %s ORDER BY 1, 2',
        (schema, 'it', schema),
    )


def comparable(answer: object) -> object:
    """Every byte of the arrays of candidates."""
    if not isinstance(answer, Candidates):
        return answer
    arrays = (answer.record, answer.kind, answer.lexical, answer.similarity)
    return list(answer.records), [(one.dtype.str, one.tobytes()) for one in arrays]


def answers_of(store: PostgresStore) -> list[object]:
    return [store.counts(BUILD), *(comparable(CALLS[call](store)) for call in ('candidates', 'total'))]


def open_build(store: PostgresStore) -> None:
    collection(store).create(BUILD, layout())
    store.write(BUILD, list(reversed(SAMPLE)))


# The call, and the statement of it at which the server has no shared memory the first time.
MOMENTS = {
    'candidates': ('candidates', FAILING['candidates']),
    'total': ('total', FAILING['total']),
    'finish-early': ('finish', 'USING hash'),
    'finish-late': ('finish', "SET state = 'finished'"),
}


@pytest.mark.parametrize('kind', SHAPES)
@pytest.mark.parametrize(('call', 'at'), MOMENTS.values(), ids=MOMENTS)
def test_a_repeat_on_a_server_answers_as_usual_with_the_role_and_the_limit(
    made: Server, roles: Roles, kind: str, call: str, at: str
) -> None:
    """After a ``finish``, the build is as one that was finished at once, with nothing left of the first try."""
    stores: dict[str, PostgresStore] = {}
    for name in ('usual', 'repeated'):
        schema = made.schema()
        role = roles.builder(schema)
        stores[name] = PostgresStore(session(made, kind), schema, role=role, statement_timeout=9)
        (open_build if call == 'finish' else partial(built, rows=SAMPLE))(stores[name])
    crowded = Crowded(session(made, kind), schema, call, at)

    answer = CALLS[call](PostgresStore(crowded.connect, schema, role=role, statement_timeout=9))

    assert comparable(answer) == comparable(CALLS[call](stores['usual']))
    assert (crowded.tries, set(crowded.had)) == (2, {1, 2}), crowded.had
    assert crowded.had[1] == {(role, '9s', '2', '2')}
    [(user, limit, gather, maintenance)] = crowded.had[2]
    assert (user, limit, gather) == (role, '9s', '0')
    assert maintenance == ('0' if call == 'finish' else '2')
    assert crowded.events == ['lent', 'back'] * (len(crowded.events) // 2)
    assert answers_of(stores['repeated']) == answers_of(stores['usual'])
    assert layout_of(made, schema) == layout_of(made, made.schemas[0])


@pytest.mark.parametrize('call', ['candidates', 'total'])
def test_a_repeat_gives_the_same_bytes_as_a_search_with_workers(made: Server, call: str) -> None:
    """With workers, the rows of a large build come in another order."""
    rows = [
        record(f'K{number:04}', cell(f'alpha w{number % 7}', vector=(1.0, number / 1000, number % 11 / 11)))
        for number in range(600)
    ]
    schema = made.schema()
    built(PostgresStore(made.connect, schema, role=OWNER), rows)
    eager = session(made, parallel_setup_cost='0', parallel_tuple_cost='0', min_parallel_table_scan_size='0')
    with closing(eager()) as connection:
        plan = connection.execute(f'EXPLAIN SELECT count(*) FROM {schema}.fields_{BUILD}').fetchall()  # noqa: S608 - our names
    assert 'Gather' in str(plan), 'no workers'
    usual = CALLS[call](PostgresStore(eager, schema, role=OWNER))
    crowded = Crowded(eager, schema, call, FAILING[call])

    answer = CALLS[call](PostgresStore(crowded.connect, schema, role=OWNER))

    assert crowded.tries == 2
    assert comparable(answer) == comparable(usual)


@pytest.mark.parametrize('call', CALLS)
def test_a_build_that_is_removed_between_the_tries_is_gone(made: Server, call: str) -> None:
    schema = made.schema()
    other = PostgresStore(made.connect, schema, role=OWNER)
    (open_build if call == 'finish' else partial(built, rows=SAMPLE))(other)
    crowded = Crowded(session(made), schema, call, FAILING[call], again=lambda: other.remove(BUILD))

    with pytest.raises(BuildGoneError) as raised:
        _ = CALLS[call](PostgresStore(crowded.connect, schema, role=OWNER))

    assert 'shared memory' not in require_no_chain(raised.value)


def test_a_finish_that_fails_twice_leaves_the_build_to_be_finished(made: Server) -> None:
    schema = made.schema()
    store = PostgresStore(made.connect, schema, role=OWNER)
    open_build(store)
    before = layout_of(made, schema)
    crowded = Crowded(session(made), schema, 'finish', 'USING hash')

    def fail_again() -> None:
        crowded.failed = False

    crowded.again = fail_again

    with pytest.raises(IndexStorageError) as raised:
        PostgresStore(crowded.connect, schema, role=OWNER).finish(BUILD)

    assert crowded.tries == 2, str(raised.value)
    assert made.execute(f'SELECT state, totals FROM {schema}.builds') == [('open', None)]  # noqa: S608
    assert layout_of(made, schema) == before
    store.finish(BUILD)
    assert store.counts(BUILD).records == len(SAMPLE)


@pytest.mark.parametrize('interrupted', [False, True], ids=['answered', 'interrupted-in-the-second-try'])
@pytest.mark.parametrize('call', CALLS)
def test_a_repeat_leaves_the_only_place_of_a_pool_free(made: Server, call: str, interrupted: bool) -> None:
    schema = made.schema()
    (open_build if call == 'finish' else partial(built, rows=SAMPLE))(PostgresStore(made.connect, schema, role=OWNER))

    def interrupt() -> None:
        if interrupted:
            raise KeyboardInterrupt

    with way(made, 'psycopg_pool', size=1, patience=5) as some:
        crowded = Crowded(some.connect, schema, call, FAILING[call], again=interrupt)
        store = PostgresStore(crowded.connect, schema, role=OWNER)

        with pytest.raises(KeyboardInterrupt) if interrupted else nullcontext():
            _ = CALLS[call](store)

        assert crowded.tries == 2
        assert crowded.events == ['lent', 'back'] * (len(crowded.events) // 2)
        with closing(some.connect()) as connection:
            assert connection.info.transaction_status == 0


# What a session keeps.


class Lent(WatchedConnection):
    """One session that a pool lends again and again."""

    def close(self) -> None:
        self._connection.rollback()


WORD_SEARCHES: dict[str, Call] = {
    'words': lambda store: list(store.words(BUILD, ['alpha', 'w3'], ALL)),
    'page': lambda store: store.words_page(
        BUILD, ['alpha', 'w3'], ALL, groups=None, kinds=None, without=(), offset=0, limit=5
    ),
    'phrase': lambda store: list(store.words_phrase(BUILD, ('alpha', 'w3'), ALL, names_only=False)),
}


@pytest.mark.parametrize('search', WORD_SEARCHES)
def test_a_search_by_words_takes_no_new_shared_memory_after_workers_compared_vectors(made: Server, search: str) -> None:
    """Otherwise a session takes 1 MB more for it, also in the second try, which fails if the server has none left.

    A session that once had workers keeps the types of its rows in shared memory. The words of a text are such a type.
    """

    def pieces() -> set[str]:
        return {name for (name,) in made.execute("SELECT pg_ls_dir('/dev/shm', true, false)")}

    schema = made.schema()
    rows = [record(f'K{number:04}', cell(f'alpha w{number % 7}')) for number in range(600)]
    built(PostgresStore(made.connect, schema, role=OWNER), rows)
    if not pieces():
        pytest.skip('the server does not keep its shared memory in /dev/shm')
    eager = session(made, parallel_setup_cost='0', parallel_tuple_cost='0', min_parallel_table_scan_size='0')
    with closing(eager()) as connection:
        lent: Any = Lent(connection, lambda _: None)
        store = PostgresStore(lambda: lent, schema, role=OWNER)
        before = pieces()
        _ = store.candidates(BUILD, [], pack(ALIGNED), ALL)
        with_workers = pieces()
        assert with_workers > before, 'no workers'

        assert WORD_SEARCHES[search](store)

        assert pieces() == with_workers
