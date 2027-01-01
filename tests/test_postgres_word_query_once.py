"""A combined search on PostgreSQL runs the word query once, also with helpers and with a filter, and answers as before.

Needs a server with parallel workers, see ``postgres_subject``.

The application never takes the narrowed path for a build without parts, so that case asks ``PostgresStore.narrow``.

Held by other tests already: without a filter the scan is the only statement that reads the parts field by field, and
small builds answer as without parts (``test_postgres_combined_once``); a vector row lost or moved, parts rows lost or
doubled and a lost record raise in small builds (``test_postgres_combined_once`` and ``test_postgres_store``); a repeat
after SQLSTATE 53100 (``test_postgres_word_page`` and ``test_postgres_crowded``).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing
from contextlib import contextmanager
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
import itertools
from typing import TYPE_CHECKING
from typing import Any

from psycopg_pool import ConnectionPool
import pytest

from index_subject import Model
from index_subject import opened
from postgres_client import OWNER
from postgres_client import connect
from postgres_subject import Server
from postgres_subject import server
from store_contract import narrow
from terminology_semantic_index import postgres_scan
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import Filter
from test_match_types import ACTIVE
from test_match_types import PROFILE
from test_match_types import RELEASES
from test_match_types import entry
from test_postgres_combined_once import combined_answers
from test_postgres_combined_once import statements_of_parts
from test_postgres_store import Cursors
from test_postgres_word_page import CONDITIONS
from test_postgres_word_page import answer
from test_postgres_word_page import build_of
from test_postgres_word_page import differing
from test_postgres_word_page import nasty

if TYPE_CHECKING:
    from collections.abc import Callable

# Helpers for every statement that can have them, and none at all.
FORCED = {
    'parallel_setup_cost': '0',
    'parallel_tuple_cost': '0',
    'min_parallel_table_scan_size': '0',
    'max_parallel_workers_per_gather': '2',
}
OFF = {'max_parallel_workers_per_gather': '0'}
HELPERS = {'forced': FORCED, 'off': OFF}

VECTOR = (1.0, 0.5, 0.25)
FILTERS = {'all': Filter(), 'filtered': ACTIVE}


@pytest.fixture
def made() -> Iterator[Server]:
    with closing(Server(server())) as fresh:
        yield fresh


# Every one of these entries holds "alpha", and every third one "beta" too: both are words above the limit.

ENTRIES = 20_500


@dataclass(frozen=True)
class Large:
    made: Server
    schema: str
    build: str

    def store(self, settings: dict[str, str], wrap: Callable[[Any], Any] | None = None) -> PostgresStore:
        def connecting() -> Any:
            connection = connect(self.made.address, **settings)
            return connection if wrap is None else Cursors(connection, wrap)

        return PostgresStore(connecting, self.schema, role=OWNER)

    def table(self, name: str) -> str:
        return f'{self.schema}.{name}_{self.build}'


@pytest.fixture(scope='module')
def large() -> Iterator[Large]:
    with closing(Server(server())) as made:
        records = [
            entry(
                f'A{one:05}',
                'alpha beta' if one % 3 == 0 else f'alpha w{one % 997}',
                status='rare' if one % 1000 == 7 else 'inactive' if one % 10 == 3 else 'active',
            )
            for one in range(ENTRIES)
        ]
        schema = made.schema()
        store = PostgresStore(made.connect, schema, role=OWNER)
        index = opened(store, Model(3))
        build = index.build(records, RELEASES, PROFILE, kind='sample').build_id
        _ = index.activate(build)
        built = Large(made, schema, build)
        for name in ('records', 'fields', 'vectors', 'words', 'parts'):
            _ = made.execute(f'ANALYZE {built.table(name)}')
        yield built


@contextmanager
def without_parts(large: Large) -> Iterator[None]:
    """The build as 1.0 made it, for a new handle. The table comes back."""
    _ = large.made.execute(f'ALTER TABLE {large.table("parts")} RENAME TO put_aside')
    try:
        yield
    finally:
        _ = large.made.execute(f'ALTER TABLE {large.schema}.put_aside RENAME TO parts_{large.build}')


def narrowed(store: PostgresStore, build: str, query: str, condition: Filter) -> None:
    with narrow(store, query.split(), condition, build, VECTOR) as read:
        _ = read.nearest(160)


# The word query runs once for each scan of the vectors.


class Explaining:
    """Runs the scan of the vectors with the word scores once more under EXPLAIN ANALYZE, in the same transaction."""

    def __init__(self, cursor: Any, words_of: str, vectors: str, plans: list[dict[str, Any]]) -> None:
        self._cursor = cursor
        self._words_of = words_of
        self._vectors = vectors
        self._plans = plans

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)

    def execute(self, query: str, values: Any = ()) -> None:
        # The statements that ask whether the build is still there name every table of it.
        if self._words_of in query and self._vectors in query and not query.startswith('SELECT EXISTS'):
            self._cursor.execute(f'EXPLAIN (ANALYZE, FORMAT JSON) {query}', values)
            [(explained,)] = self._cursor.fetchall()
            self._plans.append(explained[0]['Plan'])
        self._cursor.execute(query, values)


def nodes(plan: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Every node of a plan."""
    yield plan
    for child in plan.get('Plans', []):
        yield from nodes(child)


def shared(node: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The nodes that the processes of this Gather run together. A materialized query is run beside them."""
    for child in node.get('Plans', []):
        if child.get('Parent Relationship') != 'InitPlan':
            yield child
            yield from shared(child)


def helped(plan: dict[str, Any], table: str) -> list[list[dict[str, Any]]]:
    """What runs in each Gather that launched helpers and scans this table."""
    parts = (list(shared(node)) for node in nodes(plan) if node.get('Workers Launched', 0) > 0)
    return [part for part in parts if reads_table(part, table)]


def reads_table(part: list[dict[str, Any]], table: str) -> bool:
    return any(node.get('Relation Name') == table for node in part)


@pytest.mark.parametrize('condition', FILTERS.values(), ids=FILTERS)
@pytest.mark.parametrize('query', ['alpha', 'beta', 'alpha beta'], ids=['one-word', 'a-rarer-word', 'two-words'])
def test_the_word_query_of_many_entries_runs_once_however_many_helpers_there_are(
    large: Large, query: str, condition: Filter
) -> None:
    words_of = f'parts_{large.build}'
    vectors = f'vectors_{large.build}'
    plans: list[dict[str, Any]] = []
    store = large.store(FORCED, lambda cursor: Explaining(cursor, f'.{words_of}', f'.{vectors}', plans))

    page = opened(store, Model(3)).search_page(query, condition=condition)

    assert page.total > ENTRIES // 4
    assert len(plans) == 1, 'not one scan of the vectors with the word scores'
    [plan] = plans
    assert_words_read_once(plan, words_of, vectors, {1, len(query.split())})


def assert_words_read_once(plan: dict[str, Any], words_of: str, vectors: str, once: set[int]) -> None:
    scans = helped(plan, vectors)
    assert scans, 'no helper scanned the vectors, so this shows nothing'
    read = table_reads(plan, words_of)
    assert read, f'the scan does not read {words_of}'
    parallel = {id(node) for node in itertools.chain.from_iterable(scans)}
    assert repeated_reads(read, parallel, once) == [], (
        'the word query ran in the processes that scan the vectors, or once for each entry'
    )


def table_reads(plan: dict[str, Any], table: str) -> list[dict[str, Any]]:
    return [node for node in nodes(plan) if node.get('Relation Name') == table]


def repeated_reads(read: list[dict[str, Any]], parallel: set[int], once: set[int]) -> list[tuple[str, str, str]]:
    return [describe_read(node, parallel) for node in read if runs_more_than_once(node, parallel, once)]


def runs_more_than_once(node: dict[str, Any], parallel: set[int], once: set[int]) -> bool:
    # A parallel aware node runs once, with its rows shared out. Any other one runs as often as its loops say.
    return id(node) in parallel or (not node['Parallel Aware'] and node['Actual Loops'] not in once)


def describe_read(node: dict[str, Any], parallel: set[int]) -> tuple[str, str, str]:
    return node['Node Type'], f'loops {node["Actual Loops"]}', 'in each process' if id(node) in parallel else 'beside'


# With a filter.

NONE_OF = Filter(none_of={'status': ('old',)})
OLD = Filter(any_of={'status': ('old',)})
PASSING = {'any-of': ACTIVE, 'none-of': NONE_OF}


@pytest.mark.parametrize('condition', PASSING.values(), ids=PASSING)
@pytest.mark.parametrize('query', ['kidney', 'zebra kidney'], ids=['one-word', 'two-words'])
def test_the_word_query_of_a_filtered_search_does_not_read_the_records(
    made: Server, query: str, condition: Filter
) -> None:
    scans, _ = statements_of_parts(made, query, condition)

    assert [scan for scan in scans if '.records_' in scan] == []


@pytest.mark.parametrize('condition', PASSING.values(), ids=PASSING)
@pytest.mark.parametrize('query', ['kidney', 'zebra kidney'], ids=['one-word', 'two-words'])
def test_a_filtered_combined_search_reads_the_rows_of_parts_only_in_its_scan(
    made: Server, query: str, condition: Filter
) -> None:
    scans, others = statements_of_parts(made, query, condition)

    assert len(scans) == 1
    assert others == [], 'the parts were read once more beside the scan'


class Lists:
    """Notes how many entries each list has that a statement on the vectors is given."""

    def __init__(self, cursor: Any, longest: list[int]) -> None:
        self._cursor = cursor
        self._longest = longest

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)

    def execute(self, query: str, values: Any = ()) -> None:
        if '.vectors_' in query:
            lists = [value for value in values if isinstance(value, str) and value.startswith('{')]
            self._longest += [value.count(',') + 1 for value in lists]
        self._cursor.execute(query, values)


@pytest.mark.parametrize('mode', ['hybrid', 'vector'])
@pytest.mark.parametrize('status', ['active', 'inactive', 'rare'])
@pytest.mark.parametrize('way', ['any_of', 'none_of'])
def test_a_filter_sends_the_shorter_list_of_the_records_that_pass_or_do_not(
    large: Large, way: str, status: str, mode: Any
) -> None:
    longest: list[int] = []
    condition = Filter(**{way: {'status': (status,)}})

    page = opened(large.store(OFF, lambda cursor: Lists(cursor, longest)), Model(3)).search_page(
        'alpha beta', mode=mode, condition=condition
    )

    assert 0 < page.total < ENTRIES
    assert max(longest) <= max(min(page.total, ENTRIES - page.total), 1000)  # some records are asked for a threshold


# No answer changes: those of the build without its parts, without helpers, are the ones to have.

ASKED = ('alpha', 'alpha alpha beta', 'beta', 'beta nobody')
WINDOWS = ((0, 10), (500, 25))


def answers(store: PostgresStore) -> dict[str, str]:
    index = opened(store, Model(3))
    found: dict[str, str] = {}
    for name, condition in CONDITIONS.items():
        found[f'vector {name}'] = answer(index.search_page('alpha', mode='vector', condition=condition))
        for query, (offset, limit) in itertools.product(ASKED, WINDOWS):
            page = index.search_page(
                query,
                condition=condition,
                offset=offset,
                limit=limit,
                include_matched_text=shows_matched_text(query, offset),
            )
            found[f'{query!r} {name} from {offset}'] = answer(page)
    return found


def shows_matched_text(query: str, offset: int) -> bool:
    # Keep the late-page parity check for a repeated multi-word query, in addition to each first page.
    return offset == 0 or query == 'alpha alpha beta'


def require_helpers(made: Server, table: str) -> None:
    with closing(connect(made.address, **FORCED)) as connection:
        cursor = connection.cursor()
        cursor.execute(f'EXPLAIN SELECT count(*) FROM {table}')  # noqa: S608 - our names
        assert 'Gather' in str(cursor.fetchall()), 'no helpers'


def test_a_large_build_answers_the_same_with_and_without_helpers_and_parts(large: Large) -> None:
    require_helpers(large.made, large.table('vectors'))
    with without_parts(large):
        expected = answers(large.store(OFF))
        old_way_helped = answers(large.store(FORCED))
    assert expected["'alpha' all from 500"] != expected["'alpha' all from 0"]

    assert differing(old_way_helped, expected) == []
    assert differing(answers(large.store(OFF)), expected) == []
    assert differing(answers(large.store(FORCED)), expected) == []


@contextmanager
def forced_pool(made: Server) -> Iterator[PostgresStore]:
    options = ' '.join(f'-c {name}={value}' for name, value in FORCED.items())
    with ConnectionPool(
        made.address, kwargs={'options': options}, min_size=1, max_size=4, close_returns=True, open=False
    ) as pool:
        pool.wait(timeout=60)
        yield PostgresStore(pool.getconn, made.schemas[-1], role=OWNER)


def test_a_small_build_answers_the_same_with_helpers(made: Server) -> None:
    _, build = build_of(made, nasty())
    require_helpers(made, f'{made.schemas[0]}.vectors_{build}')
    with forced_pool(made) as store:
        with_parts = combined_answers(store)

    _ = made.execute(f'DROP TABLE {made.schemas[0]}.parts_{build}')
    with forced_pool(made) as store:
        without = combined_answers(store)

    assert differing(with_parts, without) == []


# Damage above the limit. The entry "A00006" holds "alpha beta", is active, and has one field.


@dataclass(frozen=True)
class Damage:
    table: str
    statement: str
    parts_only: bool = False


DAMAGE = {
    'vector-row-lost': Damage('vectors', 'DELETE FROM {table} WHERE record = {record}'),
    'vector-row-moved': Damage('vectors', 'UPDATE {table} SET position = 9 WHERE record = {record}'),
    'parts-row-lost': Damage('parts', "DELETE FROM {table} WHERE word = 'alpha' AND record = {record}", True),
    'parts-row-doubled': Damage(
        'parts', "INSERT INTO {table} SELECT * FROM {table} WHERE word = 'alpha' AND record = {record}", True
    ),
    'record-lost': Damage('records', 'DELETE FROM {table} WHERE number = {record}'),
}


@contextmanager
def damaged(large: Large, damage: Damage) -> Iterator[None]:
    """One record is damaged, and whole again afterwards."""
    [(record,)] = large.made.execute(f'SELECT number FROM {large.table("records")} WHERE key = %s', ('A00006',))  # noqa: S608
    table = large.table(damage.table)
    column = 'number' if damage.table == 'records' else 'record'
    kept = f'{large.schema}.kept'
    _ = large.made.execute(f'CREATE TABLE {kept} AS SELECT * FROM {table} WHERE {column} = {record}')  # noqa: S608
    try:
        _ = large.made.execute(damage.statement.format(table=table, record=record))
        yield
    finally:
        _ = large.made.execute(f'DELETE FROM {table} WHERE {column} = {record}')  # noqa: S608
        _ = large.made.execute(f'INSERT INTO {table} SELECT * FROM {kept}')  # noqa: S608
        _ = large.made.execute(f'DROP TABLE {kept}')


# With a filter, a lost record is just one that does not pass: a search of an open handle may not tell.
CASES = [
    pytest.param(name, parts, condition, id=f'{name}-{"with" if parts else "without"}-parts-{filtered}')
    for name, damage in DAMAGE.items()
    for parts in (True, False)
    for filtered, condition in FILTERS.items()
    if (parts or not damage.parts_only) and not (name == 'record-lost' and filtered == 'filtered')
]


@pytest.mark.parametrize(('name', 'parts', 'condition'), CASES)
def test_a_large_damaged_build_raises(large: Large, name: str, parts: bool, condition: Filter) -> None:
    # One handle for each, opened before the damage: a new handle checks the whole build before its first search.
    searches: list[Callable[[], object]] = []
    with nullcontext() if parts else without_parts(large):
        for settings, query in itertools.product(HELPERS.values(), ('alpha', 'alpha beta')):
            if parts:
                index = opened(large.store(settings), Model(3))
                searches.append(partial(index.search_page, query, condition=condition))
            else:
                searches.append(partial(narrowed, large.store(settings), large.build, query, condition))
        for search in searches:
            _ = search()  # whole, it answers
        with damaged(large, DAMAGE[name]):
            for search in searches:
                with pytest.raises(IndexStorageError) as refused:
                    _ = search()
                assert not isinstance(refused.value, BuildGoneError)


# A setting of a search ends with its transaction.


class KeptOpen:
    """A connection that stays open when the store closes it, so that the next user of a pool can be looked at."""

    def __init__(self, connection: Any) -> None:
        self._connection = connection
        self.lent = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)

    def close(self) -> None:
        self._connection.rollback()

    def settings(self) -> list[Any]:
        cursor = self._connection.cursor()
        cursor.execute("SELECT '[1]'::vector")  # loads pgvector, which adds settings of its own
        cursor.execute('SELECT name, setting FROM pg_settings ORDER BY name')
        found = [tuple(row) for row in cursor.fetchall()]
        self._connection.rollback()
        return found


@pytest.mark.parametrize('condition', FILTERS.values(), ids=FILTERS)
def test_after_a_search_a_kept_connection_has_its_old_settings(large: Large, condition: Filter) -> None:
    # Another value than the store sets, so that one that stays is seen.
    with closing(connect(large.made.address, **{**FORCED, 'parallel_tuple_cost': '0.07'})) as connection:
        kept = KeptOpen(connection)
        before = kept.settings()
        assert '0.07' in str(before)

        def lend() -> Any:
            kept.lent += 1
            return kept

        index = opened(PostgresStore(lend, large.schema, role=OWNER), Model(3))
        assert index.search_page('alpha beta', condition=condition).total > 0

        assert kept.lent > 0
        assert kept.settings() == before


# What an outside reader found.


@pytest.mark.parametrize('condition', [Filter(), ACTIVE, NONE_OF], ids=['no-filter', 'any-of', 'none-of'])
@pytest.mark.parametrize('query', ['zebra', 'zebra kidney'], ids=['one-word', 'two-words'])
@pytest.mark.parametrize('limit', [1, 10**9], ids=['above-the-limit', 'below-the-limit'])
def test_a_word_score_that_became_null_raises(
    made: Server, monkeypatch: pytest.MonkeyPatch, limit: int, query: str, condition: Filter
) -> None:
    monkeypatch.setattr(postgres_scan, '_MANY', limit)
    store, build = small(made)
    index = opened(store, Model(3))
    assert index.search_page(query, condition=condition).total > 0
    _ = made.execute(
        f"UPDATE {made.schemas[0]}.parts_{build} SET part = NULL WHERE word = 'zebra' AND record = "  # noqa: S608
        f"(SELECT number FROM {made.schemas[0]}.records_{build} WHERE key = 'solo')"
    )

    with pytest.raises(IndexStorageError):
        _ = index.search_page(query, condition=condition)


@pytest.mark.parametrize('mode', ['hybrid', 'vector'])
@pytest.mark.parametrize('condition', [Filter(), ACTIVE, OLD], ids=['no-filter', 'most-pass', 'few-pass'])
def test_a_lost_record_raises_also_if_the_filter_would_leave_it_out(made: Server, condition: Filter, mode: Any) -> None:
    store, build = small(made)
    index = opened(store, Model(3))
    assert index.search_page('zebra', mode=mode, condition=condition).total > 0
    _ = made.execute(f"DELETE FROM {made.schemas[0]}.records_{build} WHERE key = 'solo'")  # noqa: S608

    with pytest.raises(IndexStorageError):
        _ = index.search_page('zebra', mode=mode, condition=condition)


def small(made: Server) -> tuple[PostgresStore, str]:
    names = {
        'solo': 'zebra kidney',
        'other': 'zebra stone',
        'third': 'kidney',
        'fourth': 'zebra liver',
        'last': 'zebra',
    }
    records = [entry(key, name, status='old' if key == 'last' else 'active') for key, name in names.items()]
    store = PostgresStore(made.connect, made.schema(), role=OWNER)
    index = opened(store, Model(3))
    build = index.build(records, RELEASES, PROFILE, kind='sample').build_id
    _ = index.activate(build)
    return store, build


@pytest.mark.parametrize('every', [2, 3, 7, 5000])
@pytest.mark.parametrize('records', [3000, 25_000])
def test_the_sample_is_spread_over_the_records_that_pass_whatever_the_filter_leaves_out(
    records: int, every: int
) -> None:
    others = list(range(0, records, every))
    numbers = '{' + ','.join(map(str, others)) + '}'
    passes = sorted(set(range(records)) - set(others))
    passing = postgres_scan.Passing(len(passes), len(passes), '', len(others), numbers)
    if not passing.excluded:
        numbers = '{' + ','.join(map(str, passes)) + '}'
        passing = postgres_scan.Passing(len(passes), len(passes), '', len(others), numbers)

    assert passing.sample() == passes[:: -(-len(passes) // 1000)]
