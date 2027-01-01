"""PostgreSQL ranks a search by words and sends only the page: the answers are those of a build without its parts.

The table ``parts_<build>`` lets the server score. A build of 1.0 has none, and is answered in the old way, so dropping
the table gives the answers to compare with. Needs a server, see ``postgres_subject``.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterator
from contextlib import closing
from contextlib import contextmanager
import itertools
from typing import TYPE_CHECKING
from typing import Any

from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st
import pg8000.dbapi  # pyright: ignore[reportMissingTypeStubs] - it has none
from psycopg_pool import ConnectionPool
import pytest

from index_subject import opened
from index_subject import served
from postgres_client import OWNER
from postgres_subject import Server
from postgres_subject import server
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import Store
from test_match_types import ACTIVE
from test_match_types import PROFILE
from test_match_types import RELEASES
from test_match_types import entry
from test_postgres_store import drop_parts
from test_postgres_store import require_parts
from test_postgres_store import with_cursors

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Sequence

    from terminology_semantic_index.engine import SemanticIndex
    from terminology_semantic_index.ingest import SourceRecord
    from terminology_semantic_index.results import Page
    from terminology_semantic_index.store import RecordId

RARE = Filter(any_of={'status': ('rare',)})
NOT_ACTIVE = Filter(none_of={'status': ('active',)})
NOTHING = Filter(any_of={'status': ('unknown',)})
CONDITIONS = {'all': Filter(), 'many pass': ACTIVE, 'few pass': RARE, 'none of': NOT_ACTIVE, 'none passes': NOTHING}


@pytest.fixture(scope='module')
def database() -> Iterator[Server]:
    with closing(Server(server())) as made:
        yield made


@pytest.fixture
def made() -> Iterator[Server]:
    with closing(Server(server())) as fresh:
        yield fresh


def build_of(made: Server, records: list[SourceRecord]) -> tuple[PostgresStore, str]:
    store = PostgresStore(made.connect, made.schema(), role=OWNER)
    manifest = served(opened(store), records, releases=RELEASES, profile=PROFILE)
    return store, manifest.build_id


def on_schema(made: Server, role: str = OWNER) -> PostgresStore:
    """A new handle on the newest collection, which has not yet looked for the table of parts."""
    return PostgresStore(made.connect, made.schemas[-1], role=role)


@contextmanager
def pooled(made: Server) -> Iterator[PostgresStore]:
    """A new handle on the newest collection that reuses its connections, for the tests with very many searches."""
    with ConnectionPool(made.address, min_size=1, max_size=4, close_returns=True, open=False) as pool:
        pool.wait(timeout=60)
        yield PostgresStore(pool.getconn, made.schemas[-1], role=OWNER)


def answer(page: Page) -> str:
    """Everything of a page that may not change. ``repr`` of a float gives every bit of it."""
    return repr((page.hits, page.total, page.words_searched))


def differing(found: dict[str, str], expected: dict[str, str]) -> list[str]:
    assert found.keys() == expected.keys()
    return [case for case in expected if found[case] != expected[case]]


# Keys whose order by code point is not that of a language, in an order that is not the one of insertion. Source "two"
# comes before source "one" for a shared key.
def nasty() -> list[SourceRecord]:
    records = [
        entry('b', 'Tied cyst', source='two'),
        entry('b', 'Tied cyst', source='one'),
        entry('Zeta', 'Tied cyst'),
        entry('éclair', 'Tied cyst'),
        entry('10', 'Tied cyst'),
        entry('9', 'Tied cyst', source='two'),
        # Exact names of "renal tumor". One also holds the word "renal" in the longest text, which has the lowest score.
        entry('y', 'Renal tumor'),
        entry('x', 'Renal tumor', source='two'),
        entry('x', 'Other', ('synonym', 'renal TUMOR'), status='rare'),
        entry(
            'w',
            'Renal tumor',
            ('definition', ' '.join(['renal', *(f'filler{one}' for one in range(80))])),
        ),
        # An exact name in a kind without words: it counts, although no searched text of the record holds the words.
        entry('code-only', 'Marker', ('code', 'renal tumor')),
        # Several texts with equal and different scores and kinds.
        entry('equal-kinds', 'Cyst renal', ('synonym', 'renal cyst'), ('definition', 'cyst renal')),
        entry('better-definition', 'Large mass of the kidney region', ('definition', 'renal tumor cyst')),
        entry('better-synonym', 'Mass', ('synonym', 'renal tumors'), ('definition', 'tumor seen late')),
        entry('definition-only', 'Disease', ('definition', 'renal tumor renal tumor')),
        entry('plural', 'Kidney tumors', status='rare'),
        entry('long', 'tumor ' + ' '.join(['pear'] * 120), status='inactive'),
        entry('phrase-apart', 'Tumor of renal origin', status='inactive'),
        entry('sign', 'Marked', ('code', '+++')),
    ]
    # "common" is in more than half of the texts, so it has the smallest weight.
    records += [
        entry(f'c{one:02}', f'common item{one}', ('synonym', 'common common' if one % 3 else 'common'))
        for one in (7, 3, 11, 0, 5, 9, 1, 12, 4, 8, 2, 10, 6, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23)
    ]
    records += [entry(f'c{one:02}', 'common thing', source='two', status='inactive') for one in (2, 0, 1)]
    return records


QUERIES = (
    'renal tumor',
    'tumor',
    'tumors',
    'renal renal tumor',
    'renal tumors cyst',
    'tied cyst',
    'common',
    'common tumor',
    'nobody',
    'nobody tumor',
    'other marker mass',
    '+++',
    '',
)
# Offset and limit: exact names fill none, a part or all of the page, and pages at and beyond the end.
WINDOWS = ((0, 1), (0, 2), (0, 3), (2, 3), (4, 2), (5, 3), (30, 10), (1000, 5), (10**30, 3), (0, 1000))


type Ask = Callable[..., None]


def asking(index: SemanticIndex, answers: dict[str, str]) -> Ask:
    def ask(case: str, query: str, **asked: Any) -> None:
        answers[case] = answer(index.search_page(query, mode='lexical', **{'limit': 100, **asked}))

    return ask


def ask_windows(ranked: dict[str, Ask]) -> None:
    for query, (offset, limit), match in itertools.product(
        ('renal tumor', 'tied cyst', 'common'), WINDOWS, ('any', 'all')
    ):
        for how, ask in ranked.items():
            ask(
                f'{query!r} {match} {how} from {offset} to {limit}', query, word_match=match, offset=offset, limit=limit
            )


def every_answer(store: PostgresStore, build: str) -> dict[str, str]:
    answers: dict[str, str] = {}
    plain = asking(opened(store), answers)
    preferred = asking(opened(store, ranking=Ranking(preferred_name_first=True)), answers)
    plurals = asking(opened(store, ranking=Ranking(plurals='english_v1')), answers)
    for query, match in itertools.product(QUERIES, ('any', 'all')):
        for names, (name, condition) in itertools.product((False, True), CONDITIONS.items()):
            options = {'word_match': match, 'names_only': names, 'condition': condition}
            plain(f'{query!r} {match} names={names} {name}', query, **options)
        preferred(f'{query!r} {match} preferred', query, word_match=match, limit=3)
        plurals(f'{query!r} {match} plurals', query, word_match=match)
        plain(f'{query!r} {match} matched text', query, word_match=match, include_matched_text=True, limit=8)
        answers[f'{query!r} {match} search_build'] = answer(
            opened(store).search_build(build, query, mode='lexical', word_match=match, include_matched_text=True)
        )
    for query, match, names in itertools.product(QUERIES, ('phrase', 'exact'), (False, True)):
        plain(f'{query!r} {match} names={names}', query, word_match=match, names_only=names)
    ask_windows({'plain': plain, 'preferred': preferred})
    return answers


def test_a_search_by_words_answers_the_same_without_the_table_of_parts(made: Server) -> None:
    store, build = build_of(made, nasty())
    require_parts(made, build)
    with pooled(made) as reusing:
        with_parts = every_answer(reusing, build)
    page = opened(store).search_page('renal tumor', mode='lexical', limit=100)
    assert [hit.score for hit in page.hits[:4]] == [1.0] * 4, 'no exact names'
    assert any(hit.record.key == 'code-only' for hit in page.hits), 'no exact name without a searched text'
    tied = opened(store).search_page('tied cyst', mode='lexical', word_match='all', limit=6)
    assert len({hit.score for hit in tied.hits}) == 1, 'no case of equal scores'
    typed, also_singular = (
        opened(store, ranking=Ranking(plurals=rule)).search_page('renal tumors', mode='lexical', word_match='all')
        for rule in ('off', 'english_v1')
    )
    assert typed.total < also_singular.total, 'no plural that finds more'

    drop_parts(made, build)  # as 1.0 made it
    with pooled(made) as reusing:
        without = every_answer(reusing, build)

    assert differing(with_parts, without) == []


WORDS = st.sampled_from(('ab', 'cd', 'ef', 'efs', 'gh'))
TEXTS = st.lists(WORDS, min_size=1, max_size=4).map(' '.join)
RECORDS = st.lists(
    st.tuples(
        TEXTS,
        st.lists(st.tuples(st.sampled_from(('synonym', 'definition')), TEXTS), max_size=2),
        st.sampled_from(('active', 'inactive')),
    ),
    min_size=1,
    max_size=7,
)


@settings(max_examples=20, deadline=None)
@given(drawn=RECORDS, query=st.lists(WORDS, min_size=1, max_size=3).map(' '.join), offset=st.integers(0, 4))
def test_small_collections_answer_the_same_without_the_table_of_parts(
    database: Server, drawn: list[tuple[str, list[tuple[str, str]], str]], query: str, offset: int
) -> None:
    records = [
        entry(f'k{(len(drawn) - at) % 5}-{at}', name, *other, source=('one', 'two')[at % 2], status=status)
        for at, (name, other, status) in enumerate(drawn)
    ]
    _, build = build_of(database, records)

    def answers(asked: PostgresStore) -> dict[str, str]:
        index = opened(asked)
        return {
            f'{match} {names} {condition.any_of} {limit}': answer(
                index.search_page(
                    query,
                    mode='lexical',
                    word_match=match,
                    names_only=names,
                    condition=condition,
                    offset=offset,
                    limit=limit,
                )
            )
            for match in ('any', 'all')
            for names in (False, True)
            for condition in (Filter(), ACTIVE)
            for limit in (2,)
        }

    with pooled(database) as reusing:
        with_parts = answers(reusing)
    _ = database.execute(f'DROP TABLE {database.schemas[-1]}.parts_{build}')
    with pooled(database) as reusing:
        without = answers(reusing)

    assert differing(with_parts, without) == []


# How many rows travel.

MANY = 2000


@pytest.fixture(scope='module')
def crowd() -> Iterator[tuple[Server, str]]:
    """``MANY`` records, each with two texts that hold both words, of several lengths."""
    with closing(Server(server())) as made:
        records = [
            entry(
                f'R{one:05}',
                f'renal tumor item{one}' + ' pear' * (one % 7),
                ('synonym', f'tumor of renal kind{one}'),
                status='active' if one % 2 else 'inactive',
            )
            for one in range(MANY)
        ]
        _, build = build_of(made, records)
        yield made, build


class CountingCursor:
    """A cursor that adds up the rows that the server gives."""

    def __init__(self, cursor: Any, count: list[int]) -> None:
        self._cursor = cursor
        self._count = count

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)

    def execute(self, query: str, values: Any = ()) -> None:
        self._cursor.execute(query, values)

    def fetchone(self) -> Any:
        row = self._cursor.fetchone()
        self._count[0] += row is not None
        return row

    def fetchmany(self, size: int) -> Any:
        rows = self._cursor.fetchmany(size)
        self._count[0] += len(rows)
        return rows

    def fetchall(self) -> Any:
        rows = self._cursor.fetchall()
        self._count[0] += len(rows)
        return rows


def fetched(made: Server, **asked: Any) -> tuple[Page, int]:
    """A page, and the rows of all statements for it."""
    count = [0]
    store = with_cursors(made, lambda cursor: CountingCursor(cursor, count), made.schemas[0])
    index = opened(store)
    options = {'mode': 'lexical', 'limit': 10, **asked}
    _ = index.search_page('renal tumor', **options)  # what a handle reads once is not counted
    count[0] = 0
    page = index.search_page('renal tumor', **options)
    return page, count[0]


@pytest.mark.parametrize(
    ('asked', 'total'),
    [
        ({'word_match': 'any'}, MANY),
        ({'word_match': 'all'}, MANY),
        ({'word_match': 'any', 'names_only': True}, MANY),
        ({'word_match': 'all', 'names_only': True}, MANY),
        ({'word_match': 'any', 'condition': ACTIVE}, MANY // 2),
        ({'word_match': 'any', 'offset': 40}, MANY),
    ],
    ids=['any', 'all', 'any-names-only', 'all-names-only', 'filtered', 'later-page'],
)
def test_a_page_of_a_search_by_words_fetches_few_rows_from_the_server(
    crowd: tuple[Server, str], asked: dict[str, Any], total: int
) -> None:
    """It counts rows, so it cannot see many values packed into one row."""
    made, build = crowd
    require_parts(made, build)

    page, rows = fetched(made, **asked)

    assert (len(page.hits), page.total) == (10, total)
    assert rows <= 100, f'{rows} rows travelled for a page of 10 of {total} records'


# Damage.


def damageable(made: Server) -> str:
    records = [
        entry('solo', 'zebra kidney'),
        entry('other', 'zebra kidney stone'),
        entry('third', 'kidney'),
        entry('fourth', 'liver'),
    ]
    _, build = build_of(made, records)
    require_parts(made, build)
    return build


SOLO = "(SELECT number FROM {schema}.records_{build} WHERE key = 'solo')"
DAMAGE = {
    'a-lost-row-of-parts': f"DELETE FROM {{schema}}.parts_{{build}} WHERE word = 'zebra' AND record = {SOLO}",  # noqa: S608
    'every-row-of-a-word-lost': "DELETE FROM {schema}.parts_{build} WHERE word = 'zebra'",
    'a-row-of-parts-too-many': (
        'INSERT INTO {schema}.parts_{build} SELECT * FROM {schema}.parts_{build} '  # noqa: S608
        f"WHERE word = 'zebra' AND record = {SOLO}"
    ),
    'the-field-of-a-hit-lost': f'DELETE FROM {{schema}}.fields_{{build}} WHERE record = {SOLO}',  # noqa: S608
    'the-record-of-a-hit-lost': "DELETE FROM {schema}.records_{build} WHERE key = 'solo'",
}
A = "(SELECT number FROM {schema}.records_{build} WHERE key = 'a')"
SEARCHES: dict[str, dict[str, Any]] = {
    'any': {'word_match': 'any'},
    'all': {'word_match': 'all'},
    'names-only': {'word_match': 'any', 'names_only': True},
}


@pytest.mark.parametrize('search', SEARCHES)
@pytest.mark.parametrize('damage', DAMAGE)
def test_a_search_of_a_damaged_build_raises_instead_of_giving_a_page(made: Server, damage: str, search: str) -> None:
    build = damageable(made)
    index = opened(on_schema(made))
    assert index.search_page('zebra kidney', mode='lexical', **SEARCHES[search]).total >= 2
    _ = made.execute(DAMAGE[damage].format(schema=made.schemas[0], build=build))

    with pytest.raises(IndexStorageError) as refused:
        _ = index.search_page('zebra kidney', mode='lexical', **SEARCHES[search])

    assert not isinstance(refused.value, BuildGoneError)


@pytest.mark.parametrize(
    ('damage', 'options'),
    [
        # The next record with the same score would take the place of the lost one.
        ("DELETE FROM {schema}.records_{build} WHERE key = 'a'", {}),
        # The synonym has the same score as the lost name.
        ('DELETE FROM {schema}.fields_{build} WHERE position = 0 AND record = ' + A, {}),  # noqa: S608
        ('DELETE FROM {schema}.fields_{build} WHERE position = 0 AND record = ' + A, {'names_only': True}),  # noqa: S608
        # The parts then name the longer synonym as the best text, and the texts still name the name.
        ('UPDATE {schema}.parts_{build} SET part = part / 2 WHERE position < 2', {}),
    ],
    ids=[
        'record-before-its-equal',
        'best-text-with-an-equal',
        'best-name-with-an-equal',
        'lower-part-of-the-best-text',
    ],
)
def test_a_page_never_shows_the_next_best_in_place_of_what_is_lost(
    made: Server, damage: str, options: dict[str, Any]
) -> None:
    names = ('synonym', 'mass renal'), ('synonym', 'renal tumor group')
    store, build = build_of(made, [entry('a', 'renal mass', *names), entry('b', 'renal mass', *names)])
    require_parts(made, build)
    index = opened(store)
    before = index.search_page('renal', mode='lexical', limit=1, **options)
    assert [(hit.record.key, hit.matched_on) for hit in before.hits] == [('a', 'name')]
    _ = made.execute(damage.format(schema=made.schemas[0], build=build))

    with pytest.raises(IndexStorageError, match='do not match'):
        _ = index.search_page('renal', mode='lexical', limit=1, **options)


@pytest.mark.parametrize('offset', [0, 1, 2])
def test_no_page_leaves_out_a_lost_record_that_has_the_score_of_its_hits(made: Server, offset: int) -> None:
    store, build = build_of(made, [entry(key, 'renal mass') for key in 'abc'])
    require_parts(made, build)
    index = opened(store)
    assert index.search_page('renal', mode='lexical', limit=1, offset=offset).total == 3
    _ = made.execute(f"DELETE FROM {made.schemas[0]}.records_{build} WHERE key = 'b'")  # noqa: S608

    with pytest.raises(IndexStorageError, match='do not match'):
        _ = index.search_page('renal', mode='lexical', limit=1, offset=offset)


@pytest.mark.parametrize('query', ['renal mass', 'mass'], ids=['two-words', 'one-word'])
@pytest.mark.parametrize('offset', [0, 1, 2])
def test_no_page_leaves_out_a_hit_whose_word_score_became_null(made: Server, offset: int, query: str) -> None:
    # Without the best hit, the two with the same score fill the page.
    names = {
        'a': 'renal renal mass marker',
        'b': 'renal stone marker group',
        'c': 'renal bone marker group',
        'd': 'renal stone marker group one',
    }
    store, build = build_of(made, [entry(key, name) for key, name in names.items()])
    require_parts(made, build)
    index = opened(store)
    asked: dict[str, Any] = {'mode': 'lexical', 'limit': 2, 'offset': offset}
    assert index.search_page(query, **asked).total == (4 if query == 'renal mass' else 1)
    _ = made.execute(f"UPDATE {made.schemas[0]}.parts_{build} SET part = NULL WHERE word = 'mass'")  # noqa: S608

    with pytest.raises(IndexStorageError, match='do not match'):
        _ = index.search_page(query, **asked)


@pytest.mark.parametrize(
    'asked', [{'limit': 10**30}, {'limit': 10**30, 'offset': 1}, {'limit': 2**63, 'offset': 10**30}]
)
def test_a_limit_beyond_what_the_server_can_count_to_is_answered(made: Server, asked: dict[str, Any]) -> None:
    build = damageable(made)
    index = opened(on_schema(made))
    page = index.search_page('zebra kidney', mode='lexical', **asked)
    drop_parts(made, build)

    assert page == opened(on_schema(made)).search_page('zebra kidney', mode='lexical', **asked)
    assert len(page.hits) == max(3 - asked.get('offset', 0), 0)


def test_a_hit_with_very_many_texts_does_not_send_them(made: Server) -> None:
    synonyms = [('synonym', f'renal tumor kind{one}') for one in range(300)]
    _, build = build_of(made, [entry('one', 'renal tumor mass', *synonyms), entry('two', 'liver')])
    require_parts(made, build)

    page, rows = fetched(made, limit=1)

    assert page.total == 1
    assert rows <= 100, f'{rows} rows travelled for one hit'


# No space in the shared memory.

WORKERS_OFF = 'SET LOCAL max_parallel_workers_per_gather = 0'


def full_at_the_words(made: Server, times: int, statements: dict[int, list[str]]) -> Callable[[int, str], None]:
    """The first statements that read the statistics of the words fail with 53100, as workers without memory do."""
    failed: list[int] = []

    def watch(connection: int, query: str) -> None:
        statements.setdefault(connection, []).append(query)
        if '.words_' in query and len(failed) < times:
            failed.append(connection)
            said = ('could not resize shared memory segment', 'could not write to disk')[len(failed) - 1]
            raise pg8000.dbapi.DatabaseError({'C': '53100', 'M': said})

    return watch


@pytest.mark.parametrize('search', SEARCHES)
def test_a_search_without_shared_memory_is_done_once_more_without_workers(made: Server, search: str) -> None:
    _ = damageable(made)
    index = opened(on_schema(made))
    expected = answer(index.search_page('zebra kidney', mode='lexical', **SEARCHES[search]))
    statements: dict[int, list[str]] = {}
    made.before = full_at_the_words(made, 1, statements)

    page = index.search_page('zebra kidney', mode='lexical', **SEARCHES[search])
    made.before = None

    assert answer(page) == expected
    reading = {number: sent for number, sent in statements.items() if any('.words_' in query for query in sent)}
    first, second = reading.values()
    assert WORKERS_OFF not in first
    at = next(place for place, query in enumerate(second) if '.words_' in query)
    assert WORKERS_OFF in second[:at]


def test_a_second_lack_of_space_names_what_the_server_said_both_times(made: Server) -> None:
    _ = damageable(made)
    index = opened(on_schema(made))
    _ = index.search_page('zebra kidney', mode='lexical')
    made.before = full_at_the_words(made, 2, {})

    with pytest.raises(IndexStorageError) as refused:
        _ = index.search_page('zebra kidney', mode='lexical')
    made.before = None

    message = str(refused.value)
    assert 'could not write to disk' in message and 'could not resize shared memory segment' in message, message


# Where the table of parts may not be read, and a store that has not got the new ability.


def small_answers(store: Store, *, matched: bool = True) -> dict[str, str]:
    index = opened(store)
    return {
        f'{query} {name} {offset}': answer(
            index.search_page(query, mode='lexical', offset=offset, limit=4, include_matched_text=matched, **asked)
        )
        for query in ('renal tumor', 'common tumor', 'tied cyst')
        for name, asked in SEARCHES.items()
        for offset in (0, 4)
    }


def test_a_role_without_the_right_to_the_parts_gets_the_same_pages(made: Server) -> None:
    store, build = build_of(made, nasty())
    require_parts(made, build)
    schema = made.schemas[0]
    role = f'{schema}_reader'
    _ = made.execute(f'CREATE ROLE {role}')
    try:
        _ = made.execute(f'GRANT USAGE ON SCHEMA {schema} TO {role}')
        for name in ('catalog', 'builds', *(f'{part}_{build}' for part in ('records', 'fields', 'vectors', 'words'))):
            _ = made.execute(f'GRANT SELECT ON {schema}.{name} TO {role}')

        assert differing(small_answers(on_schema(made, role)), small_answers(store)) == []
    finally:
        _ = made.execute(f'DROP OWNED BY {role}')
        _ = made.execute(f'DROP ROLE {role}')


class OfOnesOwn:
    """A store with the methods of ``Store`` and the all-words search that was there before, and no other."""

    def __init__(self, store: PostgresStore) -> None:
        self._store = store

    def __getattr__(self, name: str) -> Any:
        if name not in vars(Store):
            raise AttributeError(name)
        return getattr(self._store, name)

    # On the class, because a check for a protocol does not ask ``__getattr__``.
    def words_all(
        self, build_id: str, words: Sequence[str], groups: Sequence[Sequence[str]], condition: Filter
    ) -> Generator[tuple[RecordId, int, float]]:
        return self._store.words_all(build_id, words, groups, condition)

    def total_all(self, build_id: str, groups: Sequence[Sequence[str]], name: str | None, condition: Filter) -> int:
        return self._store.total_all(build_id, groups, name, condition)


def test_a_store_of_ones_own_without_the_new_ability_answers_the_same(made: Server) -> None:
    store, _ = build_of(made, nasty())
    own: Any = OfOnesOwn(store)

    assert differing(small_answers(own, matched=False), small_answers(store, matched=False)) == []
