"""The match types ``phrase`` and ``exact``, and ``names_only``, through the public readers."""

from __future__ import annotations

from contextlib import closing
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override
import unicodedata

from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st
import pytest

from index_subject import built
from index_subject import opened
from index_subject import served
import opensearch_subject
from postgres_client import OWNER
import postgres_subject
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexQueryError
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.results import Page
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.store import Store

if TYPE_CHECKING:
    from collections.abc import Iterator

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
ACTIVE = Filter(any_of={'status': ('active',)})


def entry(key: str, name: str, *other: tuple[str, str], source: str = 'one', status: str = 'active') -> SourceRecord:
    return SourceRecord(key, (('name', name), *other), source=source, attributes={'status': (status,)})


@contextmanager
def fresh_store(backend: str, folder: Path) -> Iterator[Store]:
    if backend == 'sqlite':
        yield SqliteStore(folder / 'index.sqlite3')
    else:
        with closing(postgres_subject.Server(postgres_subject.server())) as database:
            yield PostgresStore(database.connect, database.schema(), role=OWNER)


@pytest.fixture(params=('sqlite', 'postgres'))
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Store]:
    with fresh_store(request.param, tmp_path) as fresh:
        yield fresh


def serving(store: Store, records: list[SourceRecord], ranking: Ranking | None = None) -> SemanticIndex:
    index = opened(store, ranking=ranking or Ranking())
    _ = served(index, records, releases=RELEASES, profile=PROFILE)
    return index


def search(index: SemanticIndex, query: str, word_match: str = 'any', **options: Any) -> Page:
    options = {'mode': 'lexical', 'limit': 100, **options}
    return index.search_page(query, word_match=cast('Any', word_match), **options)


def keys(page: Page) -> list[str]:
    return sorted(hit.record.key for hit in page.hits)


def test_a_phrase_is_the_typed_words_next_to_each_other_in_one_text(store: Store) -> None:
    index = serving(
        store,
        [
            entry('hyphen', 'Renal-Cell Carcinoma'),
            entry('accent', 'Rénal Cell Tumor'),
            entry('reversed', 'Cell, renal'),
            entry('between', 'Renal clear cell'),
            entry('two-names', 'Renal', ('synonym', 'Cell Carcinoma')),
            entry('two-synonyms', 'Kidney', ('synonym', 'Renal'), ('synonym', 'Cell')),
            entry('name-and-definition', 'Renal', ('definition', 'cell growth')),
            entry('beginning', 'Adrenal Cellular Tumor'),
        ],
    )
    apart = ['between', 'name-and-definition', 'reversed', 'two-names', 'two-synonyms']
    assert keys(search(index, 'renal cell')) == sorted(['accent', 'hyphen', *apart])

    for query in ('renal cell', 'RÉNAL,  Cell', '"renal" cell*', 'renal-cell'):
        page = search(index, query, 'phrase')
        assert (keys(page), page.total, page.word_match) == (['accent', 'hyphen'], 2, 'phrase'), query


def test_a_repeated_word_and_command_words_are_plain_words_of_a_phrase(store: Store) -> None:
    index = serving(
        store,
        [
            entry('twice', 'T cell cell line'),
            entry('once', 'Cell line'),
            entry('apart', 'Cell to cell'),
            entry('commands', 'Signs or not near the border'),
            entry('shuffled', 'Near, not or'),
            entry('either', 'Renal or tumor'),
            entry('neither', 'Renal tumor'),
        ],
    )
    for query, loose, expected in (
        ('cell cell', ['apart', 'once', 'twice'], ['twice']),
        ('or not near', ['commands', 'either', 'shuffled'], ['commands']),
        ('renal" OR "tumor', ['commands', 'either', 'neither', 'shuffled'], ['either']),
        ('near*', ['commands', 'shuffled'], ['commands', 'shuffled']),
    ):
        assert keys(search(index, query)) == loose, query
        assert keys(search(index, query, 'phrase')) == expected, query


def test_exact_is_one_whole_name_or_synonym_by_the_rule_for_names(store: Store) -> None:
    index = serving(
        store,
        [
            entry('name', 'Renal Cell Carcinoma'),
            entry('synonym', 'Kidney Cancer', ('synonym', 'renal   cell CARCINOMA')),
            entry('sign', 'Renal-Cell Carcinoma'),
            entry('accent', 'Rénal Cell Carcinoma'),
            entry('longer', 'Renal Cell Carcinoma stage'),
            entry('definition', 'Disease', ('definition', 'Renal Cell Carcinoma')),
            entry('code', 'Marker', ('code', '+++')),
        ],
    )
    assert search(index, 'renal cell carcinoma').total == 6

    page = search(index, ' RENAL cell  carcinoma ', 'exact')
    assert [(hit.record.key, hit.matched_on, hit.score) for hit in page.hits] == [
        ('name', 'name', 1.0),
        ('synonym', 'synonym', 1.0),
    ]
    assert (page.total, page.word_match, page.words_not_searched, page.words_searched) == (2, 'exact', 0, None)
    assert keys(search(index, 'renal-cell carcinoma', 'exact')) == ['sign']
    assert search(index, 'renal cell', 'exact').total == 0
    for word_match in ('exact', 'phrase'):
        signs = search(index, '+++', word_match)
        assert (signs.total, keys(signs)) == (1, ['code']), word_match


@pytest.mark.parametrize(
    ('preferred', 'order'),
    [(False, ['a', 'b', 'y', 'z']), (True, ['y', 'z', 'a', 'b'])],
    ids=['by-key', 'preferred-name-first'],
)
def test_exact_names_come_first_in_the_order_of_the_ranking(store: Store, preferred: bool, order: list[str]) -> None:
    index = serving(
        store,
        [
            entry('a', 'Other', ('synonym', 'Renal Tumor')),
            entry('b', 'Another', ('synonym', 'renal tumor')),
            entry('y', 'Renal tumor'),
            entry('z', 'Renal Tumor', ('synonym', 'renal tumor')),
            entry('0', 'Large renal tumor'),
        ],
        Ranking(preferred_name_first=preferred),
    )
    assert [hit.record.key for hit in search(index, 'renal tumor').hits] == [*order, '0']

    for word_match, rest in (('phrase', ['0']), ('exact', [])):
        page = search(index, 'renal tumor', word_match)
        assert [hit.record.key for hit in page.hits] == [*order, *rest], word_match
        assert [hit.score for hit in page.hits[:4]] == [1.0] * 4, word_match


@pytest.mark.parametrize('condition', [Filter(), ACTIVE], ids=['all', 'filtered'])
def test_every_page_has_the_exact_total_and_continues_past_the_exact_names(store: Store, condition: Filter) -> None:
    index = serving(
        store,
        [
            entry('E1', 'Ruby Teal'),
            entry('E2', 'Ruby Teal'),
            entry('E3', 'Ruby Teal', ('definition', 'ruby teal')),
            entry('E4', 'Ruby Teal', status='retired'),
            entry('W1', 'Jewel', ('synonym', 'Old ruby teal stone')),
            entry('W2', 'Gem', ('definition', 'a ruby teal thing')),
            entry('W3', 'Rock', ('synonym', 'ruby teal'), status='retired'),
            entry('W4', 'Bright ruby teal', status='retired'),
            entry('apart', 'Teal ruby'),
        ],
    )
    retired = not condition.any_of
    exact = ['E1', 'E2', 'E3', *(['E4', 'W3'] if retired else [])]
    for word_match, others in (('phrase', ['W1', 'W2', *(['W4'] if retired else [])]), ('exact', [])):
        total = len(exact) + len(others)
        found = []
        for offset in range(total + 2):
            page = search(index, 'ruby teal', word_match, limit=1, offset=offset, condition=condition)
            assert page.total == total, (word_match, offset)
            found += [hit.record.key for hit in page.hits]
        assert found[: len(exact)] == exact, word_match
        assert sorted(found[len(exact) :]) == others, word_match


def test_the_total_counts_exact_names_after_the_page_that_no_word_search_finds(store: Store) -> None:
    index = serving(
        store,
        [
            entry('code-1', 'Gem', ('code', 'Ruby Teal')),
            entry('code-2', 'Rock', ('code', 'ruby teal')),
            entry('phrase', 'Old ruby teal stone'),
        ],
    )
    for options in ({'word_match': 'phrase'}, {'word_match': 'any', 'names_only': True}):
        pages = [search(index, 'ruby teal', limit=1, offset=offset, **options) for offset in range(3)]
        assert [(page.total, *keys(page)) for page in pages] == [(3, 'code-1'), (3, 'code-2'), (3, 'phrase')], options


def test_names_only_leaves_out_the_records_and_the_texts_of_definitions(store: Store) -> None:
    index = serving(
        store,
        [
            entry('name', 'Ruby Teal Stone'),
            entry('synonym', 'Gem', ('synonym', 'Teal and ruby')),
            entry('definition', 'Rock', ('definition', 'ruby teal')),
            entry(
                'both',
                'Large and unusual mineral of the ruby teal family of the southern hills',
                ('definition', 'ruby teal'),
            ),
            entry('exact', 'Ruby Teal', status='retired'),
        ],
    )
    loose = search(index, 'ruby teal', include_matched_text=True)
    assert [hit.matched_on for hit in loose.hits if hit.record.key == 'both'] == ['definition']
    assert keys(loose) == ['both', 'definition', 'exact', 'name', 'synonym']

    for word_match, expected in (
        ('any', ['both', 'exact', 'name', 'synonym']),
        ('all', ['both', 'exact', 'name', 'synonym']),
        ('phrase', ['both', 'exact', 'name']),
        ('exact', ['exact']),
    ):
        page = search(index, 'ruby teal', word_match, names_only=True, include_matched_text=True)
        assert (keys(page), page.total) == (expected, len(expected)), word_match
        assert {hit.matched_on for hit in page.hits} <= {'name', 'synonym'}, word_match
        assert [hit.matched_text for hit in page.hits if hit.record.key == 'both'] == [
            'Large and unusual mineral of the ruby teal family of the southern hills'
        ] * ('both' in expected), word_match
        for offset in range(len(expected) + 1):
            one = search(index, 'ruby teal', word_match, names_only=True, limit=1, offset=offset)
            assert (one.total, len(one.hits)) == (len(expected), int(offset < len(expected))), (word_match, offset)
        active = search(index, 'ruby teal', word_match, names_only=True, condition=ACTIVE)
        assert (keys(active), active.total) == (
            [key for key in expected if key != 'exact'],
            len(expected) - 1,
        ), word_match


def test_the_matched_text_holds_the_phrase_or_is_the_exact_name(store: Store) -> None:
    index = serving(
        store,
        [
            entry(
                'phrase',
                'Stone',
                ('synonym', 'A long and rare kind of ruby teal from the southern hills'),
                ('definition', 'teal and ruby'),
            ),
            entry('exact', 'Other', ('synonym', 'Ruby  TEAL'), ('definition', 'ruby teal ruby teal')),
        ],
    )
    loose = search(index, 'ruby teal', include_matched_text=True)
    assert {hit.record.key: hit.matched_on for hit in loose.hits}['phrase'] == 'definition'

    page = search(index, 'ruby teal', 'phrase', include_matched_text=True)
    assert [(hit.record.key, hit.matched_on, hit.matched_text) for hit in page.hits] == [
        ('exact', 'synonym', 'Ruby  TEAL'),
        ('phrase', 'synonym', 'A long and rare kind of ruby teal from the southern hills'),
    ]
    only = search(index, 'ruby teal', 'exact', include_matched_text=True)
    assert [(hit.record.key, hit.matched_on, hit.matched_text) for hit in only.hits] == [
        ('exact', 'synonym', 'Ruby  TEAL')
    ]


def test_the_matched_text_is_not_one_of_equal_score_without_the_phrase(store: Store) -> None:
    index = serving(
        store,
        [entry('one', 'Gem', ('synonym', 'Teal ruby stone'), ('synonym', 'Ruby teal rock')), entry('two', 'Rock')],
    )

    page = search(index, 'ruby teal', 'phrase', include_matched_text=True)

    assert [hit.matched_text for hit in page.hits] == ['Ruby teal rock']


def test_a_phrase_takes_the_typed_words_also_with_english_plurals(store: Store) -> None:
    index = serving(
        store,
        [entry('singular', 'renal tumor'), entry('plural', 'renal tumors')],
        Ranking(plurals='english_v1'),
    )
    assert keys(search(index, 'renal tumors')) == ['plural', 'singular']

    page = search(index, 'renal tumors', 'phrase')

    assert (keys(page), page.total, page.words_searched) == (['plural'], 1, ('renal', 'tumors'))
    exact = search(index, 'renal tumors', 'exact')
    assert (keys(exact), exact.words_searched, exact.words_not_searched) == (['plural'], None, 0)


@pytest.mark.parametrize('options', [{'word_match': 'phrase'}, {'word_match': 'exact'}, {'names_only': True}], ids=str)
def test_the_new_choices_work_in_lexical_mode_and_in_no_other(tmp_path: Path, options: dict[str, Any]) -> None:
    index = serving(SqliteStore(tmp_path / 'index.sqlite3'), [entry('one', 'ruby')])
    assert keys(search(index, 'ruby', **options)) == ['one']

    for mode in ('vector', 'hybrid'):
        with pytest.raises(IndexQueryError) as error:
            _ = search(index, 'ruby', mode=mode, **options)
        assert error.value.code == 'invalid_query', mode


@pytest.mark.parametrize('value', [0, 1, None, 'true'])
def test_names_only_takes_only_a_boolean(tmp_path: Path, value: object) -> None:
    index = serving(SqliteStore(tmp_path / 'index.sqlite3'), [entry('one', 'ruby')])
    assert keys(search(index, 'ruby', names_only=False)) == ['one']

    with pytest.raises(IndexQueryError) as error:
        _ = search(index, 'ruby', names_only=value)

    assert error.value.code == 'invalid_query'


def test_a_phrase_refuses_words_that_it_would_leave_out_and_exact_does_not(tmp_path: Path) -> None:
    most = ' '.join(['ruby'] * 64)
    index = serving(SqliteStore(tmp_path / 'index.sqlite3'), [entry('one', most)])
    assert keys(search(index, most, 'phrase')) == ['one']

    for query in (most + ' ruby', 'ruby ' + 'x' * 256):
        assert search(index, query).words_not_searched == 1
        with pytest.raises(IndexQueryError) as error:
            _ = search(index, query, 'phrase')
        assert error.value.code == 'invalid_query'
        page = search(index, query, 'exact')
        assert (page.total, page.words_not_searched, page.words_searched) == (0, 0, None)


@pytest.mark.parametrize('options', [{'word_match': 'phrase'}, {'word_match': 'exact'}, {'names_only': True}], ids=str)
def test_a_blank_text_finds_nothing(store: Store, options: dict[str, Any]) -> None:
    index = serving(store, [entry('one', 'ruby')])

    page = search(index, ' \t ', **options)

    assert (page.total, page.hits) == (0, ())


class WithoutAbilities:
    """A store of one's own: it has what ``Store`` asks for and no optional ability."""

    def __init__(self, store: Store) -> None:
        self.store = store

    def __getattr__(self, name: str) -> object:
        if name not in vars(Store):
            raise AttributeError(name)
        return getattr(self.store, name)


def test_a_store_without_the_ability_refuses_a_phrase_and_finds_exact_names(tmp_path: Path) -> None:
    store = cast('Store', cast('object', WithoutAbilities(SqliteStore(tmp_path / 'index.sqlite3'))))
    index = serving(store, [entry('one', 'ruby teal'), entry('two', 'old ruby teal')])
    assert keys(search(index, 'ruby teal')) == ['one', 'two']

    with pytest.raises(IndexCapabilityError) as error:
        _ = search(index, 'ruby teal', 'phrase')

    assert error.value.code == 'missing_capability'
    assert keys(search(index, 'ruby teal', 'exact')) == ['one']


class ShowsTwo(SqliteStore):
    """Like OpenSearch, it shows only its best records, so the rows are not all that there are."""

    @property
    @override
    def window(self) -> int:
        return 2


def test_a_store_that_shows_only_its_best_records_refuses_what_it_cannot_count(tmp_path: Path) -> None:
    index = serving(ShowsTwo(tmp_path / 'index.sqlite3'), [entry('one', 'ruby teal'), entry('two', 'old ruby teal')])

    refused: list[dict[str, Any]] = [
        {'word_match': 'phrase'},
        {'names_only': True},
        {'word_match': 'all', 'names_only': True},
    ]
    for options in refused:
        with pytest.raises(IndexCapabilityError) as error:
            _ = search(index, 'ruby teal', limit=2, **options)
        assert error.value.code == 'missing_capability', options
    assert keys(search(index, 'ruby teal', 'exact', limit=2, names_only=True)) == ['one']


def test_opensearch_finds_exact_names_and_refuses_phrase_and_names_only() -> None:
    with closing(opensearch_subject.Server(opensearch_subject.server())) as server:
        index = serving(
            OpenSearchStore(server.send, server.prefix()),
            [entry('one', 'ruby teal'), entry('two', 'old ruby teal')],
        )
        exact = search(index, 'Ruby  Teal', 'exact')
        assert (keys(exact), exact.total) == (['one'], 1)

        for options in (
            {'word_match': 'phrase'},
            {'word_match': 'any', 'names_only': True},
            {'word_match': 'all', 'names_only': True},
        ):
            with pytest.raises(IndexCapabilityError) as error:
                _ = search(index, 'ruby teal', **options)
            assert error.value.code == 'missing_capability', options


def test_search_build_and_saved_pages_keep_the_new_choices(tmp_path: Path) -> None:
    index = opened(SqliteStore(tmp_path / 'index.sqlite3'))
    waiting = built(
        index,
        [entry('one', 'ruby teal'), entry('two', 'old ruby teal'), entry('three', 'x', ('definition', 'ruby teal'))],
        releases=RELEASES,
        profile=PROFILE,
    )
    assert index.get_active_manifest() is None

    for word_match, names_only, expected in (
        ('phrase', False, ['one', 'three', 'two']),
        ('phrase', True, ['one', 'two']),
        ('exact', False, ['one']),
    ):
        page = index.search_build(
            waiting.build_id,
            'ruby teal',
            mode='lexical',
            word_match=cast('Any', word_match),
            names_only=names_only,
        )
        assert (page.manifest, page.word_match, keys(page), page.total) == (
            waiting,
            word_match,
            expected,
            len(expected),
        )
        assert Page.from_dict(json.loads(json.dumps(page.to_dict()))) == page


def test_a_sqlite_build_made_by_the_installed_1_0_0_is_searched_as_it_is(tmp_path: Path) -> None:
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
    index = SemanticIndex(SqliteStore(path), HashingEmbeddingProvider(128))
    assert keys(search(index, 'renal cell carcinoma')) == ['kidney']

    for query, word_match, names_only, total in (
        ('cell carcinoma', 'phrase', False, 1),
        ('carcinoma cell', 'phrase', False, 0),
        ('renal cell carcinoma', 'exact', False, 1),
        ('carcinoma', 'any', True, 1),
    ):
        page = search(index, query, word_match, names_only=names_only)
        assert (page.total, page.manifest.build_id) == (total, outcome.stdout.strip()), (query, word_match)
    assert hashlib.sha256(path.read_bytes()).digest() == before


# A plain model of the rules, for small random collections. A record has at most one text of each kind, so that the store's
# raw score of a record and a kind is the score of that one text.


def plain_words(text: str) -> list[str]:
    bare = ''.join(sign for sign in unicodedata.normalize('NFD', text) if not unicodedata.combining(sign))
    return re.findall(r'[a-z]+', bare.lower())


KINDS = ('name', 'synonym', 'definition')
NAMES = (0, 1)
VOCABULARY = ('renal', 'cell', 'tumor', 'or', 'not')
TEXT = st.builds(
    lambda words, sign, styled: styled(sign.join(words)),
    st.lists(st.sampled_from(VOCABULARY), min_size=1, max_size=4),
    st.sampled_from((' ', ' ', '-', ', ')),
    st.sampled_from((str, str.title, lambda text: text.replace('renal', 'rénal'))),
)
# A build keeps a text of a record only once, so the texts of one record differ in more than case, accents and signs.
ROW = st.tuples(TEXT, st.none() | TEXT, st.none() | TEXT, st.booleans()).filter(
    lambda row: len({tuple(plain_words(text)) for text in row[:3] if text}) == sum(map(bool, row[:3]))
)
CHOICE = st.sampled_from((('phrase', False), ('phrase', True), ('exact', False), ('any', True), ('all', True)))


def qualifies(text: str, query: list[str], word_match: str) -> bool:
    words = plain_words(text)
    if word_match == 'phrase':
        return any(words[start : start + len(query)] == query for start in range(len(words)))
    if word_match == 'all':
        return set(query) <= set(words)
    return word_match == 'any' and bool(set(query) & set(words))


def agrees_with_the_plain_rules(  # noqa: C901, PLR0913, PLR0917 - one drawn example and its model
    store: Store,
    rows: list[tuple[str, str | None, str | None, bool]],
    query: list[str],
    choice: tuple[str, bool],
    preferred: bool,
    offset: int,
    limit: int,
) -> None:
    word_match, names_only = choice
    typed = ' '.join(query)
    records, texts = [], {}
    for number, (*given_texts, active) in enumerate(rows):
        identity = RecordId(str(number // 2), ('one', 'two')[number % 2])
        name, synonym, definition = given_texts
        assert name is not None
        other = [(kind, text) for kind, text in (('synonym', synonym), ('definition', definition)) if text is not None]
        status = 'active' if active else 'retired'
        records.append(entry(identity.key, name, *other, source=identity.source, status=status))
        if active:
            texts[identity] = {kind: text for kind, text in enumerate(given_texts) if text is not None}
    index = serving(store, records, Ranking(preferred_name_first=preferred))
    build = search(index, typed).manifest.build_id

    exact: dict[RecordId, int] = {}
    eligible: set[tuple[RecordId, int]] = set()
    for identity, by_kind in texts.items():
        for kind, text in by_kind.items():
            if kind in NAMES and text.casefold() == typed:
                _ = exact.setdefault(identity, kind)
            if (kind in NAMES or not names_only) and qualifies(text, query, word_match):
                eligible.add((identity, kind))
    with closing(store.words(build, tuple(query), Filter())) as fields:
        raw = [(identity, kind, score) for identity, kind, score in fields if (identity, kind) in eligible]
    assert {(identity, kind) for identity, kind, _ in raw} == eligible

    scores = [score for _, _, score in raw]
    low, high = min(scores, default=0.0), max(scores, default=0.0)
    best: dict[RecordId, tuple[float, int]] = {}
    for identity, kind, score in raw:
        if identity not in exact:
            best[identity] = min((-score, kind), best.get(identity, (float('inf'), 0)))
    expected = [
        (identity, kind, 1.0)
        for identity, kind in sorted(exact.items(), key=lambda one: (one[1] if preferred else 0, one[0]))
    ]
    expected += sorted(
        (
            (identity, kind, (-negative - low) / (high - low) if low != high else 1.0)
            for identity, (negative, kind) in best.items()
        ),
        key=lambda one: (-one[2], one[0]),
    )

    options: dict[str, Any] = {'names_only': True} if names_only else {}
    page = search(index, typed, word_match, condition=ACTIVE, offset=offset, limit=limit, **options)

    assert page.total == len(expected)
    assert [(hit.record.key, hit.record.source, hit.matched_on, hit.score) for hit in page.hits] == [
        (identity.key, identity.source, KINDS[kind], score)
        for identity, kind, score in expected[offset : offset + limit]
    ]


RANDOM: dict[str, st.SearchStrategy[Any]] = {
    'rows': st.lists(ROW, min_size=2, max_size=7),
    'query': st.lists(st.sampled_from(VOCABULARY), min_size=1, max_size=3),
    'choice': CHOICE,
    'preferred': st.booleans(),
    'offset': st.integers(min_value=0, max_value=4),
    'limit': st.integers(min_value=1, max_value=5),
}


@settings(max_examples=100, derandomize=True, report_multiple_bugs=False)
@given(**RANDOM)
def test_small_sqlite_collections_agree_with_the_plain_rules(
    tmp_path_factory: pytest.TempPathFactory, **example: Any
) -> None:
    with fresh_store('sqlite', tmp_path_factory.mktemp('match-types')) as store:
        agrees_with_the_plain_rules(store, **example)


@settings(max_examples=20, derandomize=True, report_multiple_bugs=False)
@given(**RANDOM)
def test_small_postgres_collections_agree_with_the_plain_rules(
    tmp_path_factory: pytest.TempPathFactory, **example: Any
) -> None:
    with fresh_store('postgres', tmp_path_factory.mktemp('match-types')) as store:
        agrees_with_the_plain_rules(store, **example)
