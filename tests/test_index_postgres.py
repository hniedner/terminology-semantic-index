"""``SemanticIndex`` on PostgreSQL: the whole life of a collection, and what a failure leaves in the database."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
import json
import time
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import cast
from typing import override
from urllib.parse import unquote
from urllib.parse import urlsplit
import uuid

import pg8000.dbapi  # pyright: ignore[reportMissingTypeStubs] - it has none
from psycopg_pool import ConnectionPool
import pytest

from index_subject import PROFILE
from index_subject import RELEASE
from index_subject import SOURCE
from index_subject import VERSION
from index_subject import Events
from index_subject import answers_during
from index_subject import built
from index_subject import counted_by
from index_subject import opened
from index_subject import record
from index_subject import records
from index_subject import seen_during_a_build
from index_subject import served
from index_subject import stepping
from operator_site import Operator
from operator_site import installed
from postgres_client import OWNER
from postgres_client import connect
from postgres_subject import Server
from postgres_subject import WatchedConnection
from postgres_subject import WatchedCursor
from postgres_subject import server
from terminology_semantic_index import evaluation_sets
from terminology_semantic_index import store as store_interface
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import SemanticIndexError
from terminology_semantic_index.fusion import MODES
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import Filter
from test_call_counts import SIZES
from test_call_counts import workload

if TYPE_CHECKING:
    from pathlib import Path

    from operator_site import Tsi
    from terminology_semantic_index.fusion import Mode
    from terminology_semantic_index.ingest import SourceRecord


@pytest.fixture
def database() -> Iterator[Server]:
    made = Server(server())
    try:
        yield made
    finally:
        made.close()


@pytest.fixture
def store(database: Server) -> PostgresStore:
    return PostgresStore(database.connect, database.schema(), role=OWNER)


def builds_with_tables(database: Server) -> set[str]:
    """The builds of which any table is left."""
    names = database.execute(
        'SELECT table_name FROM information_schema.tables WHERE table_schema = %s', (database.schemas[0],)
    )
    return {name.rpartition('_')[2] for (name,) in names if '_' in name}


@pytest.mark.parametrize('mode', ['lexical', 'vector', 'hybrid'])
def test_a_page_holds_the_same_records_with_the_same_scores_as_on_sqlite(
    store: PostgresStore, tmp_path: Path, mode: Mode
) -> None:
    pages = []
    for index in (opened(store), opened(SqliteStore(tmp_path / 'index.sqlite3'))):
        _ = served(index)
        pages.append(
            [
                index.search_page('alpha delta', mode=mode, condition=condition)
                for condition in (Filter(), Filter(none_of={'status': ('Retired',)}))
            ]
        )

    for ours, theirs in zip(*pages, strict=True):
        assert [(hit.record, hit.rank, hit.matched_on) for hit in ours.hits] == [
            (hit.record, hit.rank, hit.matched_on) for hit in theirs.hits
        ]
        assert [hit.score for hit in ours.hits] == pytest.approx([hit.score for hit in theirs.hits])
        assert (ours.total, ours.window) == (theirs.total, None)


def test_common_operations_send_the_recorded_statements(database: Server) -> None:
    """Count sends through the cursor, not the driver's transaction commands or statements inside the server."""
    recorded = {'build': 98, 'lexical': 40, 'vector': 40, 'hybrid': 41, 'suggestions': 25, 'read': 22}
    sent: list[str] = []

    def count(_: int, query: str) -> None:
        sent.append(query)

    figures: dict[str, list[int]] = {}
    for rows in SIZES:
        index = opened(PostgresStore(database.connect, database.schema(), role=OWNER))
        for use, action, expected in workload(index, rows):
            sent.clear()
            database.before = count
            try:
                assert action() == expected
            finally:
                database.before = None
            figures.setdefault(use, []).append(len(sent))
    assert figures == {use: [count] * len(SIZES) for use, count in recorded.items()}


class ExplainingCursor(WatchedCursor):
    """Asks the server for its plan of each query before it runs."""

    plans: ClassVar[dict[str, str]] = {}

    @override
    def execute(self, query: str, values: Any = ()) -> None:
        if query.lstrip().startswith(('SELECT', 'WITH', 'DECLARE')):
            self._cursor.execute(f'EXPLAIN {query}', values)
            self.plans[query] = '\n'.join(line for (line,) in self._cursor.fetchall())
        super().execute(query, values)


class Explaining(WatchedConnection):
    @override
    def cursor(self) -> Any:
        return ExplainingCursor(self._connection.cursor(), self._before)


def test_the_count_before_the_first_search_uses_no_workers(database: Server) -> None:
    """Each thread counts, and with the workers of a few counts the 64 MB of shared memory of a container are full.

    The server wants them here, as the other statements of the same searches show.
    """
    eager = dict.fromkeys(('min_parallel_table_scan_size', 'parallel_setup_cost', 'parallel_tuple_cost'), '0')
    settings = eager | dict.fromkeys(('enable_nestloop', 'enable_mergejoin'), 'off')
    schema = database.schema()
    build = served(
        opened(PostgresStore(database.connect, schema, role=OWNER)),
        [record(f'C{number}', f'alpha delta {number}') for number in range(500)],
    )
    for table in ('records', 'fields', 'vectors', 'words'):
        _ = database.execute(f'ANALYZE {schema}.{table}_{build.build_id}')
    plans = ExplainingCursor.plans
    plans.clear()

    def explaining() -> Any:
        return Explaining(connect(database.address, **settings), lambda _: None)

    index = opened(PostgresStore(explaining, schema, role=OWNER))
    assert {index.search_page('alpha', mode=mode).total for mode in MODES} == {500}

    [counted] = [plan for query, plan in plans.items() if 'WITH held' in query]
    assert 'Workers Planned' not in counted
    assert any('Workers Planned' in plan for plan in plans.values()), plans


def test_builds_are_updated_activated_rolled_back_and_removed(database: Server, store: PostgresStore) -> None:
    index = opened(store)
    first = served(index)
    second = index.upsert_records([record('C9', 'delta')], [RELEASE], PROFILE)

    assert index.search_page('delta').hits[0].record.key == 'C9'
    assert index.rollback(second.build_id).manifest.build_id == first.build_id
    assert index.get_record_snapshot('C9').record is None

    index.discard_build(second.build_id)
    third = index.rebuild(first.build_id)
    _ = index.activate(third.build_id)

    assert {status.manifest.build_id for status in index.list_builds()} == {first.build_id, third.build_id}
    assert builds_with_tables(database) == {first.build_id, third.build_id}
    assert index.verify_active().manifest == third


def test_an_interrupted_build_leaves_no_table(database: Server, store: PostgresStore) -> None:
    index = opened(store)
    active = served(index).build_id

    def interrupted() -> Iterator[SourceRecord]:
        yield from (record(f'C{number}', 'alpha') for number in range(65))
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _ = built(index, interrupted())

    assert builds_with_tables(database) == {active}


def test_a_running_build_of_another_host_is_reported_and_loses_against_a_discard(store: PostgresStore) -> None:
    events = Events()
    index, operator = opened(store), SemanticIndex(store)

    def discarded() -> Iterator[SourceRecord]:
        yield from records()
        yield from (record(f'D{number}', 'alpha') for number in range(64))
        _ = built(opened(store, on_event=events))
        (running,) = (status for status in operator.list_builds() if status.state == 'building')
        assert running.abandoned is None
        operator.discard_build(running.manifest.build_id)
        yield record('E1', 'alpha')

    with pytest.raises(IndexStateError):
        _ = built(index, discarded())

    (reported,) = events.named('index_build_unfinished')
    (left,) = operator.list_builds()
    assert left.state == 'complete'
    assert reported['build_id'] != left.manifest.build_id


# A connection that cannot use the type of pgvector.


@dataclass
class Elsewhere:
    """A database whose pgvector is in the schema ``vec``, which is not on the search path of a connection by itself.

    ``role`` owns the collection ``terms`` and has every right on it.
    """

    server: Server
    database: str
    role: str

    def settings(self, cause: str = '') -> dict[str, str]:
        """Of a connection that has everything, or lacks the type by ``cause``: ``search-path`` or ``usage``."""
        if cause == 'usage':
            _ = self.execute(f'REVOKE USAGE ON SCHEMA vec FROM {self.role}')
        path = {} if cause == 'search-path' else {'search_path': 'vec'}
        return path

    def store(self, cause: str = '') -> PostgresStore:
        settings = self.settings(cause)
        return PostgresStore(lambda: connect(self.server.address, self.database, **settings), 'terms', role=self.role)

    def index(self, cause: str = '') -> SemanticIndex:
        return opened(self.store(cause))

    def execute(self, statement: str) -> None:
        with closing(connect(self.server.address, self.database)) as connection:
            connection.autocommit = True
            connection.cursor().execute(statement)

    def prepare(self) -> None:
        for statement in (
            'CREATE SCHEMA vec',
            'CREATE EXTENSION vector SCHEMA vec',
            f'CREATE SCHEMA terms AUTHORIZATION {self.role}',
            f'GRANT USAGE ON SCHEMA vec TO {self.role}',
        ):
            self.execute(statement)


@pytest.fixture
def elsewhere(database: Server) -> Iterator[Elsewhere]:
    name = f'tsi_test_{uuid.uuid4().hex}'
    made = Elsewhere(database, name, f'{name}_role')
    _ = database.execute(f'CREATE DATABASE {name} TEMPLATE template0')
    try:
        _ = database.execute(f'CREATE ROLE {made.role}')
        made.prepare()
        yield made
    finally:
        _ = database.execute(f'DROP DATABASE {name} WITH (FORCE)')
        _ = database.execute(f'DROP ROLE IF EXISTS {made.role}')


CAUSES = ['search-path', 'usage']


def two_builds(elsewhere: Elsewhere) -> tuple[SemanticIndex, str, str]:
    """Made where everything works: an active build, and a complete one that is not active."""
    index = elsewhere.index()
    first = served(index).build_id
    return index, first, built(index).build_id


@pytest.mark.parametrize('cause', CAUSES)
def test_what_needs_no_vectors_works_and_the_probe_names_words_alone(elsewhere: Elsewhere, cause: str) -> None:
    able, first, second = two_builds(elsewhere)
    assert able.verify_active().modes == MODES
    assert [able.search_page('alpha', mode=mode).hits != () for mode in MODES] == [True] * 3
    words, record_read = able.search_page('alpha', mode='lexical'), able.get_record_snapshot('C1')

    index = elsewhere.index(cause)

    assert index.verify_active().modes == ('lexical',)
    assert index.search_page('alpha', mode='lexical') == words
    assert index.get_record_snapshot('C1') == record_read
    assert {status.manifest.build_id for status in index.list_builds()} == {first, second}
    assert index.activate(second).manifest.build_id == second
    assert index.rollback(second).manifest.build_id == first


def evaluation_of(index: SemanticIndex, build_id: str) -> evaluation_sets.EvaluationSet:
    floors = {'hit_at_5': 1e-9, 'mrr_at_10': 1e-9}
    document = {
        'format': 1,
        'version': 'set-1',
        'test_only': False,
        'releases': {SOURCE: [VERSION]},
        **index.evaluation_binding(build_id),
        'floors': {'vector': floors, 'hybrid': floors},
        'queries': [{'query': 'alpha', 'category': 'name', 'expected': ['C1']}],
    }
    return evaluation_sets.read_set(json.dumps(document).encode())


def questions() -> evaluation_sets.Questions:
    asked = [{'query': f'alpha {number}', 'category': 'name', 'expected': [f'C{number}']} for number in (1, 2, 3, 4)]
    document = {'format': 1, 'version': 'questions-1', 'sources': [SOURCE], 'queries': asked}
    return evaluation_sets.read_questions(json.dumps(document).encode())


def needing_vectors(index: SemanticIndex, build_id: str) -> dict[str, Callable[[], object]]:
    judged, asked = evaluation_of(index, build_id), questions()
    return {
        'build': lambda: built(index),
        'rebuild': lambda: index.rebuild(build_id),
        'upsert_records': lambda: index.upsert_records([record('C9', 'delta')], [RELEASE], PROFILE),
        'search-vector': lambda: index.search_page('alpha', mode='vector'),
        'search-hybrid': lambda: index.search_page('alpha', mode='hybrid'),
        'search_build': lambda: index.search_build(build_id, 'alpha', mode='vector'),
        'compare': lambda: index.compare(build_id, asked),
        'evaluate': lambda: index.evaluate(build_id, judged),
    }


def outcome(operation: Callable[[], object]) -> tuple[str, str]:
    """The code of the error and its message, or ``done``."""
    try:
        _ = operation()
    except SemanticIndexError as error:
        return error.code, str(error)
    return 'done', ''


@pytest.mark.parametrize('cause', CAUSES)
def test_what_needs_vectors_says_that_the_connection_lacks_the_capability(elsewhere: Elsewhere, cause: str) -> None:
    able, first, second = two_builds(elsewhere)
    index = elsewhere.index(cause)
    operations = needing_vectors(index, first)

    outcomes = {name: outcome(operation) for name, operation in operations.items()}

    assert {name: code for name, (code, _) in outcomes.items()} == dict.fromkeys(operations, 'missing_capability')
    password = unquote(urlsplit(elsewhere.server.address).password or '')
    for name, (_, message) in outcomes.items():
        said = message.lower()
        assert 'vector' in said and 'usage' in said, (name, message)
        assert 'search path' in said or 'search_path' in said, (name, message)
        assert password not in message, name
    assert {status.manifest.build_id for status in able.list_builds()} == {first, second}
    # Stored vectors are read as text, for which the server needs nothing from the connection.
    stored, read = (
        [(one.key, one.kind, one.text, one.vector.tobytes()) for one in each.read_vectors(first)]
        for each in (able, index)
    )
    assert read == stored != []


def test_the_first_failure_is_told_if_nobody_can_ask_for_its_reason(elsewhere: Elsewhere) -> None:
    build_id = served(elsewhere.index()).build_id
    settings, left = elsewhere.settings('search-path'), [2]  # for the search, and to see whether the build is there

    def failing() -> Any:
        left[0] -= 1
        if left[0] < 0:
            raise pg8000.dbapi.InterfaceError('the server went away')
        return connect(elsewhere.server.address, elsewhere.database, **settings)

    with pytest.raises(IndexStorageError, match='"vector" does not exist'):
        _ = PostgresStore(failing, 'terms', role=OWNER).candidates(build_id, (), bytes(4 * 128), Filter())

    assert left == [-1]


LIMITS = {'statement_timeout': 'store_timeout', 'lock_timeout': 'store_locked'}


@pytest.mark.parametrize('limit', LIMITS)
@pytest.mark.parametrize('cause', CAUSES)
def test_a_time_limit_and_a_lock_keep_their_codes_on_a_connection_without_the_type(
    elsewhere: Elsewhere, cause: str, limit: str
) -> None:
    build_id = served(elsewhere.index()).build_id
    settings = elsewhere.settings(cause) | {limit: '200'}

    def handle() -> SemanticIndex:
        return opened(
            PostgresStore(
                lambda: connect(elsewhere.server.address, elsewhere.database, **settings), 'terms', role=elsewhere.role
            )
        )

    def held(table: str, lock: str, operation: Callable[[], object]) -> str:
        """The code of the error while another program holds the table."""
        with closing(connect(elsewhere.server.address, elsewhere.database)) as other:
            other.cursor().execute(f'LOCK TABLE terms.{table} IN {lock} MODE')
            return outcome(operation)[0]

    codes = {
        mode: held(
            f'records_{build_id}', 'ACCESS EXCLUSIVE', lambda mode=mode: handle().search_page('alpha', mode=mode)
        )
        for mode in MODES
    }
    codes['build'] = held('builds', 'EXCLUSIVE', lambda: built(handle()))

    assert codes == dict.fromkeys(codes, LIMITS[limit])


def test_a_missing_right_on_a_table_stays_a_storage_error(elsewhere: Elsewhere) -> None:
    """Without the type, what needs none: a search by words, and reading vectors. With it, a search by vector."""
    build_id = served(elsewhere.index()).build_id
    without_type, able = elsewhere.index('search-path'), elsewhere.index()
    for index in (without_type, able):
        _ = index.search_page('alpha', mode='lexical')  # which counts the rows of the build, once for each handle
    elsewhere.execute(f'REVOKE SELECT ON terms.vectors_{build_id} FROM {elsewhere.role}')  # noqa: S608

    vector = outcome(lambda: able.search_page('alpha', mode='vector'))
    stored = outcome(lambda: list(without_type.read_vectors(build_id)))
    elsewhere.execute(f'REVOKE SELECT ON terms.fields_{build_id} FROM {elsewhere.role}')  # noqa: S608
    words = outcome(lambda: without_type.search_page('alpha', mode='lexical'))

    assert [words[0], vector[0], stored[0]] == ['storage'] * 3, (words, vector, stored)


@pytest.mark.parametrize('cause', CAUSES)
def test_a_postgresql_store_says_whether_it_can_compare_vectors(elsewhere: Elsewhere, cause: str) -> None:
    ability = getattr(store_interface, 'VectorSearch', None)
    assert ability is not None, 'the store interface has no ability VectorSearch'
    build_id = served(elsewhere.index()).build_id
    able: Any = elsewhere.store()
    assert isinstance(able, ability)
    able.require_vectors(build_id)

    with pytest.raises(IndexCapabilityError):
        cast('Any', elsewhere.store(cause)).require_vectors(build_id)

    def refuse() -> Any:
        raise pg8000.dbapi.InterfaceError('the server went away')

    with pytest.raises(IndexStorageError):
        cast('Any', PostgresStore(refuse, 'terms', role=OWNER)).require_vectors(build_id)


@pytest.mark.parametrize('lost', ['records', 'fields', 'vectors'])
def test_a_probe_notices_that_a_table_of_the_build_is_gone(database: Server, store: PostgresStore, lost: str) -> None:
    """Also of a build whose rows this index has counted before."""
    index = opened(store)
    build_id = served(index).build_id
    assert index.verify_active().modes == MODES

    _ = database.execute(f'DROP TABLE "{database.schemas[0]}".{lost}_{build_id} CASCADE')

    with pytest.raises(IndexStorageError):
        _ = index.verify_active()


def test_the_rows_are_counted_by_the_first_check_of_each_minute(
    store: PostgresStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [6_000.0]
    monkeypatch.setattr(time, 'monotonic', lambda: now[0])
    index = opened(store)
    build_id = served(index).build_id
    counted = counted_by(store)
    counts = dict[float, int]()

    for later in (0.0, 30.0, 59.9, 60.0, 61.0, 119.9, 120.0, 121.0):
        now[0] = 6_000 + later
        assert index.verify_active().modes == MODES
        counts[later] = len(counted)

    assert counts == {0.0: 0, 30.0: 0, 59.9: 0, 60.0: 1, 61.0: 1, 119.9: 1, 120.0: 2, 121.0: 2}
    assert set(counted) == {build_id}


def test_another_failure_of_the_database_in_a_search_by_vector_stays_a_storage_error(
    database: Server, store: PostgresStore
) -> None:
    index = opened(store)
    _ = served(index)

    def fail(_: int, query: str) -> None:
        if '<#>' in query:
            database.before = None
            raise pg8000.dbapi.DatabaseError('out of shared memory')

    database.before = fail

    with pytest.raises(IndexStorageError) as failed:
        _ = index.search_page('alpha', mode='vector')

    assert failed.value.code == 'storage'
    assert database.before is None, 'the failure was not reached'


@pytest.fixture
def operator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Operator]:
    yield from installed(Operator(tmp_path), monkeypatch)


@pytest.mark.parametrize('cause', CAUSES)
def test_tsi_check_names_words_alone_and_ends_with_5_for_a_mode_by_vector(
    elsewhere: Elsewhere, operator: Operator, tsi: Tsi, cause: str
) -> None:
    build_id = served(elsewhere.index()).build_id

    def deployment(name: str, settings: dict[str, str]) -> str:
        function = operator.function(
            name,
            'from postgres_client import connect\n\n\ndef make():\n'
            f'    return connect({elsewhere.server.address!r}, {elsewhere.database!r}, **{settings!r})\n',
        )
        store = f'kind = "postgresql"\nschema = "terms"\nrole = "{elsewhere.role}"\nconnect = "{function}"'
        return operator.deployment(store=store, sources=None, name=f'{name}.toml')

    able = tsi('check', deployment('able', elsewhere.settings()), '--mode', 'hybrid')
    assert (able.code, able.result['modes']) == (0, list(MODES)), able.err
    unable = deployment('unable', elsewhere.settings(cause))

    runs = {mode: tsi('check', unable, *(['--mode', mode] if mode else [])) for mode in ('', *MODES)}

    assert {mode: run.code for mode, run in runs.items()} == {'': 0, 'lexical': 0, 'vector': 5, 'hybrid': 5}
    for run in runs.values():
        assert (run.result['manifest']['build_id'], run.result['modes']) == (build_id, ['lexical'])


@pytest.mark.parametrize('change', ['supersede', 'roll-back-and-discard'])
def test_no_removal_by_another_index_during_a_check_or_a_search_is_taken_for_a_loss(
    database: Server, change: str
) -> None:
    """Else the check would stop all searches of a healthy service."""
    schema = database.schema()
    # Keep every read, transaction, build and change point, without opening a new server session for each one.
    with ConnectionPool(database.address, min_size=1, max_size=4, close_returns=True, open=False) as pool:
        pool.wait(timeout=60)
        found = answers_during(
            lambda moment: stepping(PostgresStore(pool.getconn, schema, role=OWNER), moment),
            opened(PostgresStore(pool.getconn, schema, role=OWNER)),
            change,
        )

    assert {moment: said for moment, said in found.items() if said} == {}
    assert {*found} >= {'check 3', 'search 3', 'first check 3'}, 'the change came at too few moments'


def test_a_check_and_a_search_go_on_while_another_index_writes_a_build(database: Server) -> None:
    schema = database.schema()
    index = opened(PostgresStore(database.connect, schema, role=OWNER))
    active = served(index).build_id

    assert seen_during_a_build(index, opened(PostgresStore(database.connect, schema, role=OWNER))) == [(active, 4)] * 2
