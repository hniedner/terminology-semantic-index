"""Lexical all-word and compound matching keep today's scores and require an eligible text."""

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from inspect import Parameter
from inspect import signature
import json
from random import Random
from typing import TYPE_CHECKING
from typing import Literal
from typing import cast
from typing import override

import pytest

from index_subject import PROFILE
from index_subject import RELEASE
from index_subject import SOURCE
from index_subject import built
from index_subject import opened
from index_subject import record
from index_subject import served
from memory_store import Database
from memory_store import MemoryStore
import opensearch_subject
from postgres_client import OWNER
import postgres_subject
from terminology_semantic_index.engine import IndexReader
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexQueryError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.fusion import MODES
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.results import Page
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.store import Store

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence
    from pathlib import Path

    from terminology_semantic_index.engine import SemanticIndex
    from terminology_semantic_index.fusion import Mode
    from terminology_semantic_index.ingest import SourceRecord
    from terminology_semantic_index.results import WordMatch as ResultWordMatch

type WordMatch = Literal['any', 'all']
type ScoredField = tuple[RecordId, int, float]
type ExactStore = SqliteStore | PostgresStore | OpenSearchStore


@pytest.fixture(params=('sqlite', 'postgres', 'opensearch'))
def exact_store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[ExactStore]:
    if request.param == 'sqlite':
        yield SqliteStore(tmp_path / 'names.sqlite3')
    elif request.param == 'postgres':
        with closing(postgres_subject.Server(postgres_subject.server())) as database:
            yield PostgresStore(database.connect, database.schema(), role=OWNER)
    else:
        with closing(opensearch_subject.Server(opensearch_subject.server())) as server:
            yield OpenSearchStore(server.send, server.prefix())


def random_texts(seed: int) -> list[SourceRecord]:
    generator = Random(seed)  # noqa: S311 - reproducible synthetic records
    vocabulary = ('ruby', 'teal', 'gold', 'mint', 'navy')
    statuses = ('Active', 'Retired', 'Withheld')
    records = []
    for number in range(24):
        texts = [
            f'{" ".join(generator.choices(vocabulary, k=generator.randint(1, 5)))} {tag}'
            for tag in ('title', 'alias', 'note')
        ]
        records.append(record(f'R{number:02}', *texts, status=generator.choice(statuses)))
    # Guaranteed overlap, split fields, a repeated query with one occurrence, and a filter exclusion.
    records += [
        record('exact', 'Ruby Teal', 'ruby teal stone'),
        record('split', 'ruby shell', 'teal glass'),
        record('both', 'shell', 'ruby teal glass'),
        record('excluded', 'ruby teal teal ruby', status='Withheld'),
    ]
    return records


def passes_filter(row: SourceRecord, condition: Filter) -> bool:
    attributes = row.attributes
    return all(set(values).intersection(attributes.get(name, ())) for name, values in condition.any_of.items()) and all(
        set(values).isdisjoint(attributes.get(name, ())) for name, values in condition.none_of.items()
    )


def plain_page_order(
    store: ExactStore, build: str, supplied: Sequence[SourceRecord], query: str, condition: Filter
) -> list[ScoredField]:
    """Use plain Python tokens for eligibility; ask today's store only for the raw disjunction scores."""
    words = tuple(query.split())
    needed = set(words)
    kinds = {kind.name: position for position, kind in enumerate(PROFILE.kinds)}
    texts = [
        (RecordId(row.key, SOURCE), kinds[kind], tuple(text.lower().split()))
        for row in supplied
        if passes_filter(row, condition)
        for kind, text in row.fields
    ]
    eligible = {(identity, kind) for identity, kind, tokens in texts if needed.issubset(tokens)}
    exact = {identity: kind for identity, kind, tokens in texts if kind == kinds['name'] and tokens == words}
    with closing(store.words(build, words, Filter())) as disjunction:
        raw = [(identity, kind, score) for identity, kind, score in disjunction if (identity, kind) in eligible]
    assert {(identity, kind) for identity, kind, _ in raw} == eligible
    return ordered_fields(raw, exact)


def ordered_fields(raw: Sequence[ScoredField], exact: dict[RecordId, int]) -> list[ScoredField]:
    best: dict[RecordId, tuple[float, int]] = {}
    for identity, kind, score in raw:
        best[identity] = max((score, -kind), best.get(identity, (-float('inf'), 0)))
    lowest = min((score for _, _, score in raw), default=0.0)
    highest = max((score for _, _, score in raw), default=0.0)
    ranked = [
        (identity, -negative_kind, (score - lowest) / (highest - lowest) if lowest != highest else 1.0)
        for identity, (score, negative_kind) in best.items()
        if identity not in exact
    ]
    return [(identity, exact[identity], 1.0) for identity in sorted(exact)] + sorted(
        ranked, key=lambda row: (-row[2], row[0])
    )


@pytest.mark.parametrize('seed', [62, 917])
def test_all_words_paged_results_agree_with_a_plain_single_text_oracle(exact_store: ExactStore, seed: int) -> None:
    store = exact_store
    index = opened(store)
    supplied = random_texts(seed)
    active = served(index, supplied)
    filtered = Filter(any_of={'status': ('Active', 'Retired')}, none_of={'status': ('Retired',)})
    for query in ('ruby teal', 'ruby ruby', 'teal unknown'):
        for condition in (Filter(), filtered):
            expected = plain_page_order(store, active.build_id, supplied, query, condition)
            for offset in range(0, len(expected) + 3, 3):
                page = index.search_page(
                    query, mode='lexical', word_match='all', condition=condition, offset=offset, limit=3
                )
                assert (page.manifest, page.total, page.word_match) == (active, len(expected), 'all')
                assert [
                    (hit.record.key, hit.record.source, hit.rank, hit.matched_on, hit.score, hit.lexical, hit.vector)
                    for hit in page.hits
                ] == [
                    (identity.key, identity.source, rank, PROFILE.kinds[kind].name, score, score, 0.0)
                    for rank, (identity, kind, score) in enumerate(expected[offset : offset + 3], start=offset + 1)
                ]


def test_exact_names_fill_the_first_page_without_hiding_the_larger_union_total(exact_store: ExactStore) -> None:
    store = exact_store
    index = opened(store)
    profile = replace(PROFILE, kinds=(replace(PROFILE.kinds[0], words=False), *PROFILE.kinds[1:]))
    active = served(
        index,
        [
            record('E1', 'Ruby Teal'),
            record('E2', 'Ruby Teal'),
            record('E3', 'Ruby Teal', 'ruby and teal'),
            record('W1', 'Jewels', 'ruby teal stone'),
            record('split', 'Colours', 'ruby', 'teal'),
        ],
        profile=profile,
    )

    for offset, expected in enumerate((['E1'], ['E2'], ['E3'], ['W1'], [])):
        page = index.search_page('Ruby  Teal', mode='lexical', word_match='all', limit=1, offset=offset)
        assert page.total == 4
        assert [hit.record.key for hit in page.hits] == expected
        if offset < 3:
            assert page.hits[0].matched_on == 'name' and page.hits[0].score == 1.0
    assert store.total_all(active.build_id, (('ruby',), ('teal',)), 'ruby teal', Filter()) == 4


def test_all_words_counts_only_filtered_records_when_exact_names_fill_the_page(exact_store: ExactStore) -> None:
    index = opened(exact_store)
    _ = served(
        index,
        [
            record('E1', 'Ruby Teal'),
            record('E2', 'Ruby Teal'),
            record('E3', 'Ruby Teal', status='Withheld'),
            record('W1', 'Jewels', 'ruby teal stone', status='Withheld'),
        ],
    )
    page = index.search_page(
        'Ruby Teal', mode='lexical', word_match='all', limit=1, condition=Filter(none_of={'status': ('Withheld',)})
    )

    assert (page.total, [hit.record.key for hit in page.hits]) == (2, ['E1'])


def test_all_words_counts_every_wordless_exact_name_when_the_page_is_full(exact_store: ExactStore) -> None:
    index = opened(exact_store)
    _ = served(index, [record('E1', '+++'), record('E2', '+++'), record('W1', 'ruby')])

    page = index.search_page(' +++ ', mode='lexical', word_match='all', limit=1)

    assert (page.total, [hit.record.key for hit in page.hits]) == (2, ['E1'])


def test_wordless_all_queries_match_only_nonblank_exact_names(tmp_path: Path) -> None:
    index = opened(SqliteStore(tmp_path / 'names.sqlite3'))
    _ = served(index, [record('signs', '+++'), record('text', 'ruby')])

    signs = index.search_page(' +++ ', mode='lexical', word_match='all')
    blank = index.search_page(' \t ', mode='lexical', word_match='all')

    assert (signs.total, [hit.record.key for hit in signs.hits]) == (1, ['signs'])
    assert (blank.total, blank.hits) == (0, ())


def test_search_build_uses_all_words_on_a_complete_build_that_has_not_served(tmp_path: Path) -> None:
    index = opened(SqliteStore(tmp_path / 'names.sqlite3'))
    waiting = built(index, [record('both', 'stone', 'ruby teal'), record('split', 'ruby', 'teal')])
    assert index.get_active_manifest() is None

    page = index.search_build(waiting.build_id, 'ruby teal', mode='lexical', word_match='all')

    assert (page.manifest, page.total, page.word_match) == (waiting, 1, 'all')
    assert [hit.record.key for hit in page.hits] == ['both']
    assert Page.from_dict(json.loads(json.dumps(page.to_dict()))) == page


@pytest.fixture
def two_names(tmp_path: Path) -> SemanticIndex:
    index = opened(SqliteStore(tmp_path / 'names.sqlite3'))
    _ = served(index, [record('one', 'ruby'), record('two', 'teal')])
    return index


def test_any_is_still_the_default_for_every_mode(two_names: SemanticIndex) -> None:
    lexical = two_names.search_page('ruby teal', mode='lexical')
    assert lexical.total == 2 and {hit.record.key for hit in lexical.hits} == {'one', 'two'}
    for mode in MODES:
        default = two_names.search_page('ruby teal', mode=mode)
        assert default.word_match == 'any'
        assert two_names.search_page('ruby teal', mode=mode, word_match='any') == default


def test_old_page_json_defaults_to_any(two_names: SemanticIndex) -> None:
    page = two_names.search_page('ruby', mode='lexical')
    previous = page.to_dict()
    _ = previous.pop('word_match', None)

    restored = Page.from_dict(json.loads(json.dumps(previous)))

    assert restored.word_match == 'any'
    assert restored == page


def test_word_match_is_returned_as_ordinary_text(two_names: SemanticIndex) -> None:
    class DescribedMatch(str):
        @override
        def __str__(self) -> str:
            return 'a description, not a choice'

    value = cast('object', DescribedMatch('all'))
    page = two_names.search_page('ruby', mode='lexical', word_match=cast('WordMatch', value))
    assert type(page.word_match) is str and page.word_match == 'all'


def test_all_words_is_keyword_only_on_readers() -> None:
    parameter = signature(IndexReader.search_page).parameters.get('word_match')
    assert parameter is not None
    assert (parameter.kind, parameter.default) == (Parameter.KEYWORD_ONLY, 'any')


def test_the_existing_store_protocol_needs_no_all_word_methods() -> None:
    assert not hasattr(Store, 'words_all') and not hasattr(Store, 'total_all')


def test_a_legacy_store_can_still_search_any_but_reports_missing_all_word_capability() -> None:
    index = opened(MemoryStore(Database('legacy-all-words')))
    _ = served(index, [record('split', 'ruby', 'teal')])
    assert index.search_page('ruby teal', mode='lexical').total == 1

    with pytest.raises(IndexCapabilityError) as error:
        _ = index.search_page('ruby teal', mode='lexical', word_match='all')

    assert error.value.code == 'missing_capability'


class GoneAfterTheNames(MemoryStore):
    """A store of somebody else that asks its server for the window, and loses it after the exact names."""

    is_gone = False

    @override
    def exact(self, build_id: str, name: str, condition: Filter, limit: int) -> Mapping[RecordId, int]:
        found = super().exact(build_id, name, condition, limit)
        self.is_gone = True
        return found

    @property
    @override
    def window(self) -> int | None:
        if self.is_gone:
            raise IndexStorageError('no window', location=self.location)
        return super().window

    @override
    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[ScoredField]:
        raise IndexStorageError('no words', location=self.location)


def test_the_window_of_a_store_is_not_asked_before_the_words_of_an_any_word_search() -> None:
    """Else the caller is told that the window failed, and not the search."""
    database = Database('window-after-words')
    _ = served(opened(MemoryStore(database)), [record('one', 'ruby')])

    with pytest.raises(IndexStorageError, match='no words'):
        _ = opened(GoneAfterTheNames(database)).search_page('teal', mode='lexical')


@pytest.mark.parametrize(
    ('match', 'mode'), [('both', 'lexical'), (None, 'lexical'), (1, 'lexical'), ('all', 'hybrid'), ('all', 'vector')]
)
def test_invalid_word_match_choices_and_nonlexical_all_are_query_errors(
    two_names: SemanticIndex, match: object, mode: Mode
) -> None:
    with pytest.raises(IndexQueryError) as error:
        _ = two_names.search_page('ruby teal', mode=mode, word_match=cast('WordMatch', match))
    assert error.value.code == 'invalid_query'


def test_exactly_64_typed_words_can_use_the_same_occurrence(two_names: SemanticIndex) -> None:
    page = two_names.search_page(' '.join(['ruby'] * 64), mode='lexical', word_match='all')
    assert (page.total, page.words_not_searched, [hit.record.key for hit in page.hits]) == (1, 0, ['one'])


@pytest.mark.parametrize('query', [' '.join(['ruby'] * 65), 'ruby ' + 'x' * 256], ids=['65', 'overlong'])
def test_all_words_refuses_any_omitted_typed_word(two_names: SemanticIndex, query: str) -> None:
    with pytest.raises(IndexQueryError) as error:
        _ = two_names.search_build(
            two_names.search_page('ruby', mode='lexical').manifest.build_id, query, mode='lexical', word_match='all'
        )
    assert error.value.code == 'invalid_query'


def test_overlapping_plural_groups_do_not_change_eligible_raw_scores(exact_store: ExactStore) -> None:
    store = exact_store
    index = opened(store, ranking=Ranking(plurals='english_v1'))
    active = served(
        index,
        [
            record('singular', 'neoplasm'),
            record('both', 'neoplasms neoplasm'),
            record('plural', 'neoplasms'),
            record('other', 'ruby'),
        ],
    )
    words = ('neoplasms', 'neoplasm')
    groups = (('neoplasms', 'neoplasm'), ('neoplasm',))
    with closing(store.words(active.build_id, words, Filter())) as fields:
        expected = sorted(field for field in fields if field[0].key in {'singular', 'both'})
    assert {field[0].key for field in expected} == {'singular', 'both'}

    with closing(store.words_all(active.build_id, words, groups, Filter())) as fields:
        assert sorted(fields) == expected


def test_a_singular_excluded_by_the_scoring_word_cap_is_not_an_alternative(tmp_path: Path) -> None:
    index = opened(SqliteStore(tmp_path / 'names.sqlite3'), ranking=Ranking(plurals='english_v1'))
    _ = served(
        index,
        [record('plural', 'neoplasms ruby'), record('singular', 'neoplasm ruby'), record('incomplete', 'neoplasms')],
    )
    no_room = ('neoplasms', *('ruby',) * 63)
    room_for_one = no_room[:-1]

    capped = index.search_page(' '.join(no_room), mode='lexical', word_match='all')
    uncapped = index.search_page(' '.join(room_for_one), mode='lexical', word_match='all')

    assert (capped.words_searched, capped.words_not_searched, capped.total) == (no_room, 0, 1)
    assert [hit.record.key for hit in capped.hits] == ['plural']
    assert (uncapped.words_searched, uncapped.words_not_searched, uncapped.total) == ((*room_for_one, 'neoplasm'), 0, 2)
    assert {hit.record.key for hit in uncapped.hits} == {'plural', 'singular'}


# The baseline type does not yet name this value. Keep the red at the public query boundary.
COMPOUND = cast('ResultWordMatch', cast('object', 'compound'))


def compound_keys(page: Page) -> set[str]:
    return {hit.record.key for hit in page.hits}


def test_compound_ors_complete_clauses_in_one_text(exact_store: ExactStore) -> None:
    index = opened(exact_store)
    split = record('split-synonyms', 'Other', 'IL marker')
    _ = served(
        index,
        [
            record('adjacent', 'IL 2 cytokine'),
            record('accent', 'ÍL/2 marker'),
            record('reversed', '2 IL marker'),
            record('apart', 'IL large 2 marker'),
            record('gap', f'IL {"x" * 256} 2 marker'),
            record('split-kinds', 'IL marker', '2 marker'),
            replace(split, fields=(*split.fields, ('synonym', '2 marker'))),
            record('left', 'IL chain'),
            record('right', '2 chain'),
            record('joined', 'IL2 marker'),
            record('receptor', 'Receptor marker'),
            record('slash', 'HER2 neu marker'),
            record('slash-left', 'HER2 chain'),
            record('dot', 'P V600E marker'),
            record('chain', 'P V600E HER2 marker'),
            record('chain-tail', 'V600E HER2 marker'),
            record('once', 'Cell line'),
            record('twice', 'Cell cell line'),
            record('separated', 'Cell to cell line'),
        ],
    )
    strict = {'adjacent', 'accent'}
    loose = strict | {'reversed', 'apart', 'gap', 'split-kinds', 'split-synonyms', 'left', 'right'}
    for query, expected in (
        ('(IL-2)', strict),
        ('IL[2]', loose),
        ('IL - 2', loose),
        ('IL--2', loose),
        ('IL2', {'joined'}),
        ('IL-2 receptor', strict | {'receptor'}),
        ('IL-2 HER2/neu', strict | {'slash'}),
        ('p.V600E', {'dot', 'chain'}),
        ('p.V600E-HER2', {'chain'}),
        ('cell-cell', {'twice'}),
    ):
        page = index.search_page(query, mode='lexical', word_match=COMPOUND)
        assert (compound_keys(page), page.total) == (expected, len(expected)), query


def test_plain_compound_queries_keep_any_scores_and_dropped_singletons(exact_store: ExactStore) -> None:
    index = opened(exact_store)
    _ = served(
        index,
        [record('one', 'IL marker'), record('two', '2 marker'), record('both', 'IL 2 marker')],
    )
    for query, dropped in (('IL 2', 0), (f'IL {"x" * 256} 2', 1)):
        default = index.search_page(query, mode='lexical', include_matched_text=True)
        assert (default.total, compound_keys(default), default.words_not_searched, default.word_match) == (
            3,
            {'one', 'two', 'both'},
            dropped,
            'any',
        )
        compound = index.search_page(query, mode='lexical', word_match=COMPOUND, include_matched_text=True)
        assert compound == replace(default, word_match=COMPOUND)

    for mode in MODES:
        default = index.search_page('IL-2 receptor', mode=mode)
        assert default.word_match == 'any'
        assert default == index.search_page('IL-2 receptor', mode=mode, word_match='any')
        assert compound_keys(default) == {'one', 'two', 'both'}


def test_compound_gives_preferred_exact_names_then_the_filtered_word_page(exact_store: ExactStore) -> None:
    other = 'another-source'
    profile = replace(
        PROFILE,
        kinds=(replace(PROFILE.kinds[0], words=False), replace(PROFILE.kinds[1], exact=True), PROFILE.kinds[2]),
        policies={**PROFILE.policies, other: PROFILE.policies[SOURCE]},
    )
    ordinary = opened(exact_store)
    active = served(
        ordinary,
        [
            record('a', 'Jewel', 'Ruby-Teal', source=SOURCE),
            record('y', 'Ruby-Teal', source=SOURCE),
            record('y', 'RUBY-TEAL', source=other),
            record('0', 'Gem', 'Bright ruby teal', 'Ruby teal stone', source=SOURCE),
            record('1', 'Another gem', 'Bright ruby teal', source=SOURCE),
            record('retired', 'Ruby-Teal', source=SOURCE, status='Retired'),
            record('withheld', 'Mineral', 'Bright ruby teal', source=SOURCE, status='Withheld'),
        ],
        profile=profile,
        releases=(RELEASE, SourceRelease(other, 'r1')),
    )
    condition = Filter(any_of={'status': ('Active', 'Retired')}, none_of={'status': ('Retired',)})
    first = ordinary.search_page('ruby-teal', mode='lexical', word_match=COMPOUND, condition=condition, limit=1)
    assert (first.total, [hit.record.key for hit in first.hits]) == (5, ['a'])

    preferred = opened(exact_store, ranking=Ranking(preferred_name_first=True))
    expected = [
        ('y', other, 'name', 'RUBY-TEAL'),
        ('y', SOURCE, 'name', 'Ruby-Teal'),
        ('a', SOURCE, 'synonym', 'Ruby-Teal'),
        ('0', SOURCE, 'synonym', 'Bright ruby teal'),
        ('1', SOURCE, 'synonym', 'Bright ruby teal'),
    ]
    for offset in (0, 2, 4, 5):
        page = preferred.search_page(
            'ruby-teal',
            mode='lexical',
            word_match=COMPOUND,
            condition=condition,
            offset=offset,
            limit=2,
            include_matched_text=True,
        )
        assert (page.manifest, page.total, page.word_match) == (active, 5, 'compound')
        found = [(hit.record.key, hit.record.source, hit.matched_on, hit.matched_text) for hit in page.hits]
        assert found == expected[offset : offset + 2]
        assert [hit.rank for hit in page.hits] == list(range(offset + 1, min(offset + 2, 5) + 1))
        assert all(hit.score == 1.0 for hit in page.hits if hit.rank <= 3)
    unfiltered = ordinary.search_page('ruby-teal', mode='lexical', word_match=COMPOUND)
    assert unfiltered.total == 7


def test_compound_keeps_flat_word_scores_scaled_over_eligible_fields(exact_store: ExactStore) -> None:
    index = opened(exact_store)
    active = served(
        index,
        [
            record('strong', 'Ruby teal ruby teal receptor'),
            record('middle', 'North ruby teal reef receptor isle'),
            record('weak', 'Of all the fine stones to be found there were two that were ruby teal'),
            record('decoy', 'Ruby ' + 'quiet ' * 40),
        ],
    )
    words = ('ruby', 'teal', 'ruby', 'teal', 'receptor')
    with closing(exact_store.words(active.build_id, words, Filter())) as fields:
        all_scores = list(fields)
    assert {identity.key for identity, _, _ in all_scores} == {'strong', 'middle', 'weak', 'decoy'}
    eligible = [row for row in all_scores if row[0].key != 'decoy']
    assert min(all_scores, key=lambda row: row[2])[0].key == 'decoy'
    expected = ordered_fields(eligible, {})
    assert len({score for _, _, score in expected}) == 3

    page = index.search_page('ruby-teal ruby-teal receptor', mode='lexical', word_match=COMPOUND)

    assert page.total == 3
    assert [(hit.record.key, hit.matched_on, hit.score, hit.lexical, hit.vector) for hit in page.hits] == [
        (identity.key, PROFILE.kinds[kind].name, score, score, 0.0) for identity, kind, score in expected
    ]


def test_compound_matched_text_ignores_ineligible_texts_of_the_winning_kind(exact_store: ExactStore) -> None:
    index = opened(exact_store)
    profile = replace(PROFILE, kinds=(PROFILE.kinds[0], replace(PROFILE.kinds[1], exact=True), PROFILE.kinds[2]))
    mineral = record('mineral', 'Mineral', 'Teal ruby stone', 'Ruby teal ore')
    _ = served(
        index,
        [
            replace(mineral, fields=(*mineral.fields, ('synonym', 'Ruby teal rock'))),
            record('definition-only', 'Metal', 'Unknown', 'Ruby teal ore'),
        ],
        profile=profile,
    )

    page = index.search_page(
        'ruby-teal', mode='lexical', word_match=COMPOUND, names_only=True, include_matched_text=True
    )

    assert page.total == 1
    assert [(hit.record.key, hit.matched_on, hit.matched_text) for hit in page.hits] == [
        ('mineral', 'synonym', 'Ruby teal rock')
    ]


def test_english_plurals_expand_compound_singletons_but_do_not_replace_phrase_parts(exact_store: ExactStore) -> None:
    index = opened(exact_store, ranking=Ranking(plurals='english_v1'))
    _ = served(
        index,
        [record('typed', 'Renal tumors there'), record('singular', 'Renal tumor here'), record('other', 'A neoplasm')],
    )

    page = index.search_page('renal-tumors neoplasms', mode='lexical', word_match=COMPOUND)

    assert (page.total, compound_keys(page)) == (2, {'typed', 'other'})
    assert page.words_searched == ('renal', 'tumors', 'neoplasms', 'tumor', 'neoplasm')


def test_a_trailing_sign_keeps_the_whole_exact_name_but_adds_no_compound_word(exact_store: ExactStore) -> None:
    index = opened(exact_store)
    waiting = built(index, [record('a', 'CD8-'), record('z', 'CD8+'), record('joined', 'CD8positive')])

    page = index.search_build(waiting.build_id, 'CD8+', mode='lexical', word_match=COMPOUND, include_matched_text=True)

    assert (page.manifest, page.total, page.word_match) == (waiting, 2, 'compound')
    assert [(hit.record.key, hit.matched_text) for hit in page.hits] == [('z', 'CD8+'), ('a', 'CD8-')]
    assert Page.from_dict(json.loads(json.dumps(page.to_dict()))) == page


def test_a_compound_can_use_the_last_two_words_but_is_never_shortened(tmp_path: Path) -> None:
    index = opened(SqliteStore(tmp_path / 'compound.sqlite3'))
    _ = served(index, [record('adjacent', 'Bright ruby teal'), record('ruby-only', 'Bright ruby')])
    before = 'miss ' * 62
    complete = index.search_page(f'{before}ruby-teal', mode='lexical', word_match=COMPOUND)
    assert (complete.total, compound_keys(complete), complete.words_not_searched) == (1, {'adjacent'}, 0)

    for query in (f'{before}miss ruby-teal', f'ruby-{"x" * 256}-teal'):
        with pytest.raises(IndexQueryError, match='compound part') as error:
            _ = index.search_page(query, mode='lexical', word_match=COMPOUND)
        assert error.value.code == 'invalid_query'


def test_compound_refuses_nonlexical_modes_and_a_store_without_the_capability() -> None:
    index = opened(MemoryStore(Database('legacy-compound')))
    _ = served(index, [record('split', 'Ruby', 'Teal')])
    assert compound_keys(index.search_page('ruby-teal', mode='lexical')) == {'split'}

    for mode in ('hybrid', 'vector'):
        with pytest.raises(IndexQueryError, match='needs lexical mode') as query_error:
            _ = index.search_page('ruby-teal', mode=mode, word_match=COMPOUND)
        assert query_error.value.code == 'invalid_query'
    for query in ('ruby-teal', 'ruby teal'):
        with pytest.raises(IndexCapabilityError, match='compound') as capability_error:
            _ = index.search_page(query, mode='lexical', word_match=COMPOUND)
        assert capability_error.value.code == 'missing_capability'


@pytest.mark.parametrize('exact_store', ('opensearch',), indirect=True)
def test_opensearch_compound_verifies_beyond_the_unfiltered_candidate_window(exact_store: ExactStore) -> None:
    index = opened(exact_store)
    _ = served(
        index,
        [record(f'decoy-{number:04}', 'Teal teal teal ruby ruby ruby') for number in range(1001)]
        + [record(f'valid-{number:04}', 'Ruby teal in an item with a long label') for number in range(1001)],
    )
    last = index.search_page('ruby-teal', mode='lexical', limit=1, offset=999)
    assert (last.window, last.total, compound_keys(last)) == (1000, 2002, {'decoy-0999'})

    page = index.search_page('ruby-teal', mode='lexical', word_match=COMPOUND, limit=1, offset=999)

    assert (page.window, page.total, compound_keys(page)) == (1000, 1001, {'valid-0999'})
