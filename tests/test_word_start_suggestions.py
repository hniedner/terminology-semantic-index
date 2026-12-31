"""The public completion contract for word beginnings on SQLite and PostgreSQL."""

from __future__ import annotations

from contextlib import closing
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import random
import sqlite3
import subprocess
from typing import TYPE_CHECKING

from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st
import pytest

from index_subject import opened
from index_subject import served
from postgres_client import OWNER
import postgres_subject
from terminology_semantic_index import postgres_completion
from terminology_semantic_index import sqlite_store
from terminology_semantic_index.catalog import Pin
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexQueryError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.publication import publish
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import Filter

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from terminology_semantic_index.completion import NameMatch
    from terminology_semantic_index.postgres_connection import Statements
    from terminology_semantic_index.results import Completions
    from terminology_semantic_index.store import Store

PROFILE = Profile(
    kinds=(
        TextKind(name='name', required=True, single=True, exact=True, words=True),
        TextKind(name='synonym', exact=True, words=True),
        TextKind(name='definition', exact=False, words=True),
        TextKind(name='code', embedded=False, exact=True, words=False),
    ),
    policies={'one': TextPolicy(name='test'), 'two': TextPolicy(name='test')},
    attributes=('status',),
)
RELEASES = (SourceRelease('one', 'r1'), SourceRelease('two', 'r1'))
PARTS = tuple(f'part{number:02}' for number in range(64))
SMALL_NAME = st.lists(st.sampled_from(('red', 'renal', 'cell', 'car', 'carcinoma')), min_size=1, max_size=3).map(
    ' '.join
)


def entry(key: str, name: str, *other: tuple[str, str], source: str = 'one', status: str = 'active') -> SourceRecord:
    return SourceRecord(key, (('name', name), *other), source=source, attributes={'status': (status,)})


def choices(result: Completions) -> list[tuple[str, str, str, str]]:
    return [(hit.key, hit.source, hit.kind, hit.text) for hit in result.suggestions]


@pytest.fixture(params=('sqlite', 'postgres'), scope='module')
def postgres_address(request: pytest.FixtureRequest) -> str | None:
    return postgres_subject.server() if request.param == 'postgres' else None


@contextmanager
def fresh_store(folder: Path, postgres_address: str | None) -> Iterator[Store]:
    if postgres_address is None:
        yield SqliteStore(folder / 'names.sqlite3')
    else:
        with closing(postgres_subject.Server(postgres_address)) as database:
            yield PostgresStore(database.connect, database.schema(), role=OWNER)


@pytest.fixture
def store(postgres_address: str | None, tmp_path: Path) -> Iterator[Store]:
    with fresh_store(tmp_path, postgres_address) as fresh:
        yield fresh


def test_beginnings_match_in_any_order_within_one_eligible_original_name(store: Store) -> None:
    writer = opened(store)
    active = served(
        writer,
        [
            entry('match', 'Kidney Cancer', ('synonym', 'Rénal-Cell Carcinoma')),
            entry('substring', 'Adrenal Cell Carcinoma'),
            entry('split', 'Renal Tumor', ('synonym', 'Clear Cell Carcinoma')),
            entry('definition', 'Disease', ('definition', 'Renal Cell Carcinoma')),
            entry('code', 'Disease', ('code', 'Renal Cell Carcinoma')),
        ],
        releases=RELEASES,
        profile=PROFILE,
    )
    replacement = served(writer, [entry('new', 'Renal Cell Carcinoma')], releases=RELEASES, profile=PROFILE)
    assert replacement.build_id != active.build_id

    result = SemanticIndex(store).complete('CARCÍ,CE REN', match='word_starts', pin=Pin(build_id=active.build_id))

    assert result.manifest == active
    assert choices(result) == [('match', 'one', 'synonym', 'Rénal-Cell Carcinoma')]
    assert result.order == 'word_starts_v1'
    assert result.more is False
    assert result.too_short is False


@pytest.fixture
def reader(store: Store) -> SemanticIndex:
    _ = served(
        opened(store),
        [
            entry('carcinoma', 'Carcinoma'),
            entry('singular', 'Tumor'),
            entry('plural', 'Tumors'),
            entry('cells', 'T Cells'),
            entry('gene', 'P53'),
            entry('number', '18F'),
            entry('vitamin', 'Vitamin A'),
            entry('wide', ' '.join(PARTS)),
        ],
        releases=RELEASES,
        profile=PROFILE,
    )
    return SemanticIndex(store)


def test_one_word_can_satisfy_two_beginnings_and_plural_matching_is_literal(reader: SemanticIndex) -> None:
    for query, expected in (
        ('ca carc', ['carcinoma']),
        ('tumor', ['singular', 'plural']),
        ('tumors', ['plural']),
    ):
        assert [hit.key for hit in reader.complete(query, match='word_starts').suggestions] == expected, query


def test_command_words_and_punctuation_are_plain_search_input(store: Store) -> None:
    _ = served(
        opened(store),
        [entry('command', 'Not Near Or And'), entry('literal', 'Name Carcinoma'), entry('carcinoma', 'Carcinoma')],
        releases=RELEASES,
        profile=PROFILE,
    )
    reader = SemanticIndex(store)
    for query, expected in (
        ('or not', ['command']),
        ('near and', ['command']),
        ('ca*', ['carcinoma', 'literal']),
        ('"ca', ['carcinoma', 'literal']),
        ('ca^', ['carcinoma', 'literal']),
        ('name:ca', ['literal']),
    ):
        assert [hit.key for hit in reader.complete(query, match='word_starts').suggestions] == expected, query


def test_short_input_is_normal_until_one_beginning_has_two_characters(reader: SemanticIndex) -> None:
    for query, too_short, expected in (
        ('', True, []),
        (' \t, ! ', True, []),
        ('t', True, []),
        ('t c', True, []),
        ('e\u0301', True, []),
        ('t ce', False, ['cells']),
        ('vitamin a', False, ['vitamin']),
        ('p5', False, ['gene']),
        ('18', False, ['number']),
        ('zz', False, []),
    ):
        result = reader.complete(query, match='word_starts')
        assert result.too_short is too_short, query
        assert result.more is False, query
        assert [hit.key for hit in result.suggestions] == expected, query


def test_rank_chooses_one_name_per_record_even_on_a_short_page(store: Store) -> None:
    _ = served(
        opened(store),
        [
            entry('wins', 'Re Ca', ('synonym', 'Ca Re longer')),
            entry('also-starts', 'Other', ('synonym', 'Ca Re longer still')),
            entry('kind', 'Red Capsule', ('synonym', 'Re Ca')),
            entry('choice', 'Other', ('synonym', 'Re Ca B'), ('synonym', 'Re Ca AA'), ('synonym', 'Re Ca A')),
            entry('astral', 'Re Ca 𐀀'),
            entry('accent', 'Re Ca É'),
            entry('long', 'Re Ca AA'),
            entry('b', 'Re Ca B'),
            entry('z', 'Re Ca A'),
            entry('a', 'Re Ca A', source='two'),
            entry('a', 'Re Ca A'),
            entry('short', 'Re Ca'),
        ],
        releases=RELEASES,
        profile=PROFILE,
    )
    index = SemanticIndex(store)
    expected = [
        ('wins', 'one', 'synonym', 'Ca Re longer'),
        ('also-starts', 'one', 'synonym', 'Ca Re longer still'),
        ('short', 'one', 'name', 'Re Ca'),
        ('a', 'one', 'name', 'Re Ca A'),
        ('a', 'two', 'name', 'Re Ca A'),
        ('z', 'one', 'name', 'Re Ca A'),
        ('b', 'one', 'name', 'Re Ca B'),
        ('accent', 'one', 'name', 'Re Ca É'),
        ('astral', 'one', 'name', 'Re Ca 𐀀'),
        ('long', 'one', 'name', 'Re Ca AA'),
        ('kind', 'one', 'name', 'Red Capsule'),
        ('choice', 'one', 'synonym', 'Re Ca A'),
    ]

    # Only the first two records have a whole-name prefix. The winning synonym stays first at every limit.
    for limit in (1, len(expected) - 1, len(expected), 100):
        result = index.complete('ca re', match='word_starts', limit=limit)
        assert choices(result) == expected[:limit], limit
        assert result.more is (limit < len(expected)), limit


def test_many_names_of_one_record_leave_room_for_later_word_matches(store: Store) -> None:
    reader = opened(store)
    _ = served(
        reader,
        [
            entry('many', 'Renal', *(('synonym', f'Renal {number:02}') for number in range(11))),
            entry('later', 'Acute Renal'),
            entry('last', 'Chronic Renal'),
        ],
        releases=RELEASES,
        profile=PROFILE,
    )

    result = reader.complete('ren', match='word_starts', limit=10)

    assert choices(result) == [
        ('many', 'one', 'name', 'Renal'),
        ('later', 'one', 'name', 'Acute Renal'),
        ('last', 'one', 'name', 'Chronic Renal'),
    ]
    assert result.more is False


@pytest.mark.parametrize('include_later', (False, True), ids=('exactly-full', 'later-word-overflow'))
def test_a_full_page_of_whole_name_prefixes_can_have_more_later_word_matches(store: Store, include_later: bool) -> None:
    reader = opened(store)
    records = [entry('first', 'Renal'), entry('second', 'Renal Cyst')]
    if include_later:
        records.append(entry('later', 'Acute Renal'))
    _ = served(reader, records, releases=RELEASES, profile=PROFILE)

    result = reader.complete('ren', match='word_starts', limit=2)

    assert choices(result) == [('first', 'one', 'name', 'Renal'), ('second', 'one', 'name', 'Renal Cyst')]
    assert result.more is include_later


def test_the_filter_precedes_cutting_a_page_of_whole_name_prefixes(store: Store) -> None:
    reader = opened(store)
    _ = served(
        reader,
        [
            entry('excluded-a', 'Renal', status='retired'),
            entry('excluded-b', 'Renal Cyst', status='retired'),
            entry('excluded-c', 'Renal Stone', status='retired'),
            entry('first', 'Renal Syndrome'),
            entry('later', 'Acute Renal'),
        ],
        releases=RELEASES,
        profile=PROFILE,
    )

    result = reader.complete('ren', match='word_starts', limit=2, condition=Filter(any_of={'status': ('active',)}))

    assert choices(result) == [('first', 'one', 'name', 'Renal Syndrome'), ('later', 'one', 'name', 'Acute Renal')]
    assert result.more is False


def test_a_whole_name_prefix_must_also_match_the_word_rule(store: Store) -> None:
    reader = opened(store)
    _ = served(
        reader,
        [entry('street', 'Straße'), entry('person', 'Strassmann')],
        releases=RELEASES,
        profile=PROFILE,
    )
    assert choices(reader.complete('strass', limit=1)) == [('street', 'one', 'name', 'Straße')]

    result = reader.complete('strass', match='word_starts', limit=1)

    assert choices(result) == [('person', 'one', 'name', 'Strassmann')]
    assert result.more is False


def test_names_written_after_thousands_of_matches_can_rank_first(store: Store) -> None:
    common = [entry(f'{number:04}', 'Some Remarkably Long Name') for number in range(5000)]
    _ = served(
        opened(store),
        [*common, entry('late-synonym', 'Some Renal Name', ('synonym', 'Regulation')), entry('last', 'Red')],
        releases=RELEASES,
        profile=PROFILE,
    )

    result = SemanticIndex(store).complete('re', match='word_starts', limit=2)

    assert choices(result) == [('last', 'one', 'name', 'Red'), ('late-synonym', 'one', 'synonym', 'Regulation')]
    assert result.more is True


def plain_order(text: str, kind: int, key: str, source: str, query: str) -> tuple[bool, int, int, str, str, str]:
    return not text.startswith(query), kind, len(text), text, key, source


@settings(max_examples=100, derandomize=True)
@given(
    rows=st.lists(st.tuples(st.lists(SMALL_NAME, min_size=1, max_size=3), st.booleans()), min_size=2, max_size=8),
    query=st.sampled_from(('re', 'ca', 're c', 'ca re', 'c ce')),
    limit=st.integers(min_value=1, max_value=5),
)
def test_small_collections_agree_with_the_plain_completion_rule(
    postgres_address: str | None,
    tmp_path_factory: pytest.TempPathFactory,
    rows: list[tuple[list[str], bool]],
    query: str,
    limit: int,
) -> None:
    records = []
    selected = []
    for number, (names, active) in enumerate(rows):
        key, source = str(number // 2), ('one', 'two')[number % 2]
        records.append(
            entry(
                key,
                names[0],
                *(('synonym', name) for name in names[1:]),
                source=source,
                status='active' if active else 'retired',
            )
        )
        if active:
            candidates = [
                plain_order(name, min(kind, 1), key, source, query)
                for kind, name in enumerate(names)
                if all(any(word.startswith(prefix) for word in name.split()) for prefix in query.split())
            ]
            if candidates:
                selected.append(min(candidates))
    with fresh_store(tmp_path_factory.mktemp('word-starts'), postgres_address) as store:
        _ = served(opened(store), records, releases=RELEASES, profile=PROFILE)
        result = SemanticIndex(store).complete(
            query, match='word_starts', limit=limit, condition=Filter(any_of={'status': ('active',)})
        )

    assert choices(result) == [
        (key, source, ('name', 'synonym')[kind], text) for _, kind, _, text, key, source in sorted(selected)[:limit]
    ]
    assert result.more is (len(selected) > limit)


def test_word_start_query_size_boundaries_and_errors(reader: SemanticIndex) -> None:
    words = ' '.join(PARTS)
    assert [hit.key for hit in reader.complete(words, match='word_starts').suggestions] == ['wide']
    longest = 'ca' + ' ' * 9998
    assert [hit.key for hit in reader.complete(longest, match='word_starts').suggestions] == ['carcinoma']

    for query, limit in ((words + ' extra', 10), (longest + ' ', 10), ('ca', 0), ('ca', 101)):
        with pytest.raises(IndexQueryError):
            _ = reader.complete(query, match='word_starts', limit=limit)
    with pytest.raises(IndexQueryError):
        _ = reader.complete('ca', match='unknown')
    with pytest.raises(IndexQueryError):
        _ = reader.complete('ca', match='word_starts', condition=Filter(none_of={'unknown': ('x',)}))


def test_early_word_start_pages_equal_full_pages(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = random.Random(261230)  # noqa: S311 - fixed seed for the route comparison
    reader = opened(store)
    rows: list[SourceRecord] = []
    examples = []
    for group in range(32):
        status = f'group-{group}'
        query = rng.choice(('re', 'ca', 're ca', 'ge', 'in'))
        limit = rng.randint(1, 5)
        whole = limit + 2 if group % 2 == 0 else limit - 1
        for i in range(whole + 2):
            ending = rng.choice((' ABC', ' É', ' e\u0301', ' ß', ' Σ', ' 中', ' 𐀀'))
            title = query + ending if i < whole else 'Earlier ' + query + ending
            names = (('synonym', query + ' in the title'),) if i == 0 and whole else ()
            rows.append(entry(f'{group}-{i // 2}', title, *names, status=status, source=('one', 'two')[i % 2]))
        examples.append((query, limit, Filter(any_of={'status': (status,)})))
    _ = served(reader, rows, releases=RELEASES, profile=PROFILE)

    module = sqlite_store if isinstance(store, SqliteStore) else postgres_completion
    execute: Callable[..., tuple[NameMatch, ...]] = module._word_start_rows  # pyright: ignore[reportPrivateUsage]
    phases: list[str] = []

    def observe(
        connection: sqlite3.Connection | Statements, source: str, whole: str, values: tuple[object, ...], limit: int
    ) -> tuple[NameMatch, ...]:
        phases.append('full' if ' MATCH ' in source or ' @@ ' in source else 'first')
        return execute(connection, source, whole, values, limit)

    monkeypatch.setattr(module, '_word_start_rows', observe)
    early = 0
    for query, limit, condition in examples:
        phases.clear()
        normal = reader.complete(query, match='word_starts', limit=limit, condition=condition)
        early += phases == ['first']
        phases.clear()
        with monkeypatch.context() as force_full:
            force_full.setattr(module, 'enough_word_starts', lambda *_: False)
            full = reader.complete(query, match='word_starts', limit=limit, condition=condition)
        assert phases == ['first', 'full']
        assert normal == full
    assert 4 * early >= len(examples)


def test_default_still_completes_whole_names_from_one_visible_character(reader: SemanticIndex) -> None:
    implicit = reader.complete('c ')
    assert choices(implicit) == [('carcinoma', 'one', 'name', 'Carcinoma')]
    assert implicit.order == 'name_start_v1'
    assert implicit.more is None
    assert implicit.too_short is False
    assert reader.complete('c ', match='name_start') == implicit


def test_word_starts_refuses_a_build_after_readiness_finds_lost_rows(tmp_path: Path) -> None:
    path = tmp_path / 'names.sqlite3'
    store = SqliteStore(path)
    active = served(opened(store), [entry('a', 'Renal'), entry('b', 'Red')], releases=RELEASES, profile=PROFILE)
    index = SemanticIndex(store)
    assert index.verify_active().manifest == active
    with closing(sqlite3.connect(path)) as database, database:
        assert database.execute('DELETE FROM fields WHERE name = ?', ('renal',)).rowcount == 1
    with pytest.raises(IndexStorageError):
        _ = index.verify_active()

    with pytest.raises(IndexStorageError):
        _ = index.complete('re', match='word_starts')


def test_word_starts_reads_a_published_sqlite_file(tmp_path: Path) -> None:
    source = tmp_path / 'names.sqlite3'
    _ = served(opened(SqliteStore(source)), [entry('a', 'Renal Carcinoma')], releases=RELEASES, profile=PROFILE)
    folder = tmp_path / 'published'
    receipt = publish(source, folder)
    copy = folder / 'index.sqlite3'

    result = SemanticIndex(SqliteStore(copy, published=receipt.sha256)).complete('carc ren', match='word_starts')

    assert choices(result) == [('a', 'one', 'name', 'Renal Carcinoma')]


def test_word_starts_works_on_a_sqlite_build_made_by_the_installed_1_0_0(tmp_path: Path) -> None:
    python = os.environ.get('TSI_TEST_PREVIOUS_WHEEL_PYTHON')
    if python is None:
        pytest.skip('TSI_TEST_PREVIOUS_WHEEL_PYTHON names no installed 1.0.0 interpreter')
    path = tmp_path / 'previous.sqlite3'
    runner = Path(__file__).with_name('word_starts_previous_wheel.py')
    outcome = subprocess.run(  # noqa: S603 - explicit isolated interpreter for the installed-wheel proof
        [str(Path(python).absolute()), '-IB', str(runner), str(path)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert outcome.returncode == 0, outcome.stderr
    before = hashlib.sha256(path.read_bytes()).digest()
    wal = path.with_name(path.name + '-wal')
    assert not wal.exists()

    result = SemanticIndex(SqliteStore(path)).complete('carc ren', match='word_starts')

    assert result.manifest.build_id == outcome.stdout.strip()
    assert choices(result) == [('kidney', 'legacy', 'name', 'Renal Cell Carcinoma')]
    assert hashlib.sha256(path.read_bytes()).digest() == before
    assert not wal.exists()
