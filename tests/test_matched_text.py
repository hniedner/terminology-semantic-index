"""Opt-in matched text uses the winning stored field and leaves ordinary searches alone."""

from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from contextlib import contextmanager
from dataclasses import replace
from inspect import Parameter
from inspect import signature
import json
import math
from operator import attrgetter
from struct import pack
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override
from zlib import crc32

import numpy as np
import pytest

from index_subject import PROFILE
from index_subject import SOURCE
from index_subject import built
from index_subject import opened
from index_subject import record
from index_subject import served
from memory_store import Database
from memory_store import MemoryStore
from terminology_semantic_index.embeddings import EmbeddingProvider
from terminology_semantic_index.engine import IndexReader
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexQueryError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.fusion import MODES
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.results import Hit
from terminology_semantic_index.results import Page
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import Nearest
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.store import Store
from terminology_semantic_index.vectors import vector_bytes

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence
    from pathlib import Path

    from terminology_semantic_index.embeddings import Similarity
    from terminology_semantic_index.fusion import Mode
    from terminology_semantic_index.ingest import SourceRecord
    from terminology_semantic_index.store import Candidates
    from terminology_semantic_index.store import Narrowed

type FieldRequest = tuple[str, tuple[RecordId, ...], tuple[str, ...], bytes | None]
type RawScores = tuple[int, str | None, str | None]

FIRST = 'ruby wild twig'
SECOND = 'ruby smooth rock'
WINNER = 'RuBy \tRUBY  ruby'
_TEXT = attrgetter('matched_text')
_PAGE_FIELDS = attrgetter('page_fields')


class WatchedFields(SqliteStore):
    """Record the optional reads; use the real SQLite field data for their answers."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.asked: list[FieldRequest] = []
        self.change: Callable[[tuple[Any, ...]], tuple[Any, ...]] = tuple

    def page_fields(
        self, build_id: str, records: Sequence[RecordId], words: Sequence[str], vector: bytes | None
    ) -> tuple[Any, ...]:
        self.asked.append((build_id, tuple(records), tuple(words), vector))
        fields = _PAGE_FIELDS(super())(build_id, records, words, vector)
        return self.change(fields)


class Directed(EmbeddingProvider):
    """The dot product with the query is the assigned strength of a text."""

    name = 'test-directed'
    model = 'matched-text-two-dimensions'
    revision = '1'
    similarity: Similarity = 'dot'

    def __init__(self, strengths: dict[str, float]) -> None:
        self.strengths: dict[str, float] = strengths

    @override
    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        return [[self.strengths.get(text, 0.0), 1.0] for text in texts]

    @override
    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def aliases(key: str, name: str, *texts: str, **attributes: Any) -> SourceRecord:
    row = record(key, name, **attributes)
    return replace(row, fields=(('name', name), *(('synonym', text) for text in texts)))


def showing_text(index: IndexReader, query: str, **options: Any) -> Page:
    asked: dict[str, Any] = {'include_matched_text': True}
    asked.update(options)
    return index.search_page(query, **asked)


def without_matched_text(page: Page) -> dict[str, object]:
    document = page.to_dict()
    for hit in cast('list[dict[str, object]]', document['hits']):
        _ = hit.pop('matched_text', None)
    return document


@pytest.fixture
def three_aliases(tmp_path: Path) -> tuple[SemanticIndex, WatchedFields]:
    store = WatchedFields(tmp_path / 'aliases.sqlite3')
    exact_alias = ' '.join(['ruby'] * 9)
    strengths = {'Ruby': 16.0, exact_alias: 1.0, FIRST: 2.0, SECOND: 4.0, WINNER: 8.0, 'ruby pale grit': 1.0}
    index = SemanticIndex(store, Directed(strengths))
    _ = served(
        index,
        [
            aliases('exact', 'Ruby', exact_alias),
            aliases('later', 'Stone', FIRST, SECOND, WINNER),
            aliases('off-page', 'Gravel', 'ruby pale grit'),
        ],
    )
    return index, store


class Cut:
    """Keep the real scores of the leading fields, but carry the vector bounds of the whole query."""

    def __init__(self, fields: Candidates) -> None:
        self.fields = fields

    def nearest(self, fields: int) -> Nearest:
        found = self.fields
        kept = np.isfinite(found.lexical) | (found.similarity >= 1.0)
        assert fields > 0 and not kept.all()
        assert float(np.nanmin(found.similarity[kept])) > float(np.nanmin(found.similarity))
        return Nearest(
            record=found.record[kept],
            kind=found.kind[kept],
            lexical=found.lexical[kept],
            similarity=found.similarity[kept],
            threshold=1.0,
            lowest=float(np.nanmin(found.similarity)),
            highest=float(np.nanmax(found.similarity)),
            total=len(found.records),
        )

    def identify(self, numbers: Sequence[int]) -> list[RecordId]:
        return [self.fields.records[at] for at in numbers]


@pytest.mark.parametrize('mode', ['hybrid', 'vector'])
def test_matched_text_keeps_the_whole_search_scale_when_narrowing_omits_fields(
    three_aliases: tuple[SemanticIndex, WatchedFields], monkeypatch: pytest.MonkeyPatch, mode: Mode
) -> None:
    index, _ = three_aliases
    expected = showing_text(index, 'ruby', mode=mode, limit=1, offset=1)
    asked: list[str] = []

    @contextmanager
    def narrow(
        store: WatchedFields, build_id: str, words: Sequence[str], vector: bytes, condition: Filter
    ) -> Iterator[Narrowed]:
        asked.append(build_id)
        yield Cut(store.candidates(build_id, words, vector, condition))

    monkeypatch.setattr(WatchedFields, 'narrow', narrow, raising=False)
    page = showing_text(index, 'ruby', mode=mode, limit=1, offset=1)

    assert asked == [expected.manifest.build_id]
    assert page == expected
    assert (page.hits[0].matched_text, page.hits[0].vector) == (WINNER, 0.5)


@pytest.mark.parametrize('mode', MODES)
def test_a_later_alias_is_shown_only_on_request_and_only_the_page_is_read(
    three_aliases: tuple[SemanticIndex, WatchedFields], mode: Mode
) -> None:
    index, store = three_aliases
    before = index.search_page('ruby', mode=mode, limit=1, offset=1)
    assert (before.total, [hit.record.key for hit in before.hits]) == (3, ['later'])
    assert store.asked == []

    page = showing_text(index, 'ruby', mode=mode, limit=1, offset=1)
    disabled = showing_text(index, 'ruby', mode=mode, limit=1, offset=1, include_matched_text=False)

    [hit] = page.hits
    assert (hit.record.key, hit.rank, hit.matched_on, _TEXT(hit)) == ('later', 2, 'synonym', WINNER)
    assert _TEXT(before.hits[0]) is None and _TEXT(disabled.hits[0]) is None
    assert WINNER not in json.dumps(before.to_dict()) and WINNER not in json.dumps(disabled.to_dict())
    assert without_matched_text(page) == without_matched_text(before) == without_matched_text(disabled)
    # The off-page exact record supplies the global vector high; using only the page would choose a different alias.
    if mode != 'lexical':
        assert hit.vector == 0.5
    if mode != 'vector':
        assert 0.0 < hit.lexical < 1.0
    assert store.asked == [
        (
            before.manifest.build_id,
            (RecordId('later', SOURCE),),
            () if mode == 'vector' else ('ruby',),
            None if mode == 'lexical' else pack('<2f', 1.0, 0.0),
        )
    ]


def test_equal_raw_word_scores_in_hybrid_do_not_hide_the_better_similarity(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'equal-words.sqlite3')
    index = SemanticIndex(store, Directed({'ruby dune': 1.0, 'ruby slate': 3.0}))
    manifest = served(index, [aliases('one', 'Stone', 'ruby dune', 'ruby slate')])
    with closing(store.words(manifest.build_id, ('ruby',), Filter())) as words:
        first, second = [score for _, _, score in words]
    assert first == second

    [hit] = showing_text(index, 'ruby', mode='hybrid').hits

    assert (hit.matched_on, _TEXT(hit), hit.lexical, hit.vector) == ('synonym', 'ruby slate', 1.0, 1.0)


def test_a_hybrid_hit_that_only_its_meaning_found_shows_its_text(tmp_path: Path) -> None:
    index = SemanticIndex(SqliteStore(tmp_path / 'meaning.sqlite3'), Directed({'Ruby tree': 1.0, 'Pebble': 8.0}))
    _ = served(index, [record('words', 'Ruby tree'), record('meaning', 'Pebble')])

    page = showing_text(index, 'ruby', mode='hybrid')

    assert {hit.record.key: _TEXT(hit) for hit in page.hits} == {'words': 'Ruby tree', 'meaning': 'Pebble'}


def test_vector_raw_similarity_decides_when_scaling_makes_two_aliases_equal(tmp_path: Path) -> None:
    class WideQuery(Directed):
        @override
        def embed_query(self, text: str) -> list[float]:
            return [1e14, 0.0]

    store = SqliteStore(tmp_path / 'wide-scale.sqlite3')
    # The products span about ±1e28, but every input vector is inside the allowed length range.
    index = SemanticIndex(store, WideQuery({'low': -1e14, 'high': 1e14, 'ruby dune': 1e-14, 'ruby slate': 2e-14}))
    _ = served(index, [aliases('extremes', 'Range', 'high', 'low'), aliases('one', 'Stone', 'ruby dune', 'ruby slate')])
    [base] = index.search_page('ruby', mode='vector', offset=1, limit=1).hits
    assert (base.record.key, base.vector) == ('one', 0.5)

    [hit] = showing_text(index, 'ruby', mode='vector', offset=1, limit=1).hits

    assert (hit.record.key, hit.vector, _TEXT(hit)) == ('one', 0.5, 'ruby slate')


@pytest.mark.parametrize('mode', MODES)
def test_an_exact_name_is_shown_regardless_of_its_raw_scores(
    three_aliases: tuple[SemanticIndex, WatchedFields], mode: Mode
) -> None:
    index, _ = three_aliases

    [hit] = showing_text(index, 'ruby', mode=mode, limit=1).hits

    assert (hit.record.key, hit.score, hit.matched_on, _TEXT(hit)) == ('exact', 1.0, 'name', 'Ruby')


def test_an_empty_page_does_not_read_fields(three_aliases: tuple[SemanticIndex, WatchedFields]) -> None:
    index, store = three_aliases

    page = showing_text(index, 'ruby', mode='lexical', offset=10)

    assert (page.total, page.hits, store.asked) == (3, (), [])


def test_a_legacy_store_refuses_matched_text_even_for_an_empty_page() -> None:
    index = opened(MemoryStore(Database('legacy-empty-matched-text')))
    _ = served(index, [aliases('one', 'Stone', WINNER)])
    assert not index.search_page('ruby', mode='lexical', offset=10).hits

    with pytest.raises(IndexCapabilityError) as refused:
        _ = showing_text(index, 'ruby', mode='lexical', offset=10)

    assert refused.value.code == 'missing_capability'


@pytest.mark.parametrize('mode', MODES)
def test_tied_fields_show_the_earliest_position_even_when_the_store_returns_it_last(tmp_path: Path, mode: Mode) -> None:
    store = WatchedFields(tmp_path / 'tie.sqlite3')
    store.change = lambda fields: tuple(sorted(fields, key=attrgetter('position'), reverse=True))
    index = SemanticIndex(store, Directed({'ruby zulu': 4.0, 'ruby amber': 4.0}))
    _ = served(index, [aliases('one', 'Stone', 'ruby zulu', 'ruby amber')])

    [hit] = showing_text(index, 'ruby', mode=mode).hits

    assert (hit.matched_on, _TEXT(hit)) == ('synonym', 'ruby zulu')


def test_exact_and_all_groups_show_only_matching_original_fields(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'groups.sqlite3')
    index = opened(store, ranking=Ranking(plurals='english_v1'))
    profile = replace(PROFILE, kinds=(replace(PROFILE.kinds[0], words=False, single=False), *PROFILE.kinds[1:]))
    exact_text = 'Neoplasms \tTEAL'
    eligible_text = 'Néoplasm\t TEAL Stone'
    exact = replace(
        record('exact', 'Unrelated title'),
        fields=(('name', 'Unrelated title'), ('name', exact_text), ('name', 'NEOPLASMS TEAL')),
    )
    _ = served(
        index,
        [
            exact,
            aliases('eligible', 'Swatch', 'neoplasms neoplasms', eligible_text),
            aliases('split', 'Samples', 'neoplasm', 'teal'),
            record('filtered', 'neoplasms teal', status='Withheld'),
        ],
        profile=profile,
    )

    page = showing_text(
        index, 'neoplasms teal', mode='lexical', word_match='all', condition=Filter(none_of={'status': ('Withheld',)})
    )

    assert (page.total, page.words_searched) == (2, ('neoplasms', 'teal', 'neoplasm'))
    assert [(hit.record.key, hit.matched_on, _TEXT(hit)) for hit in page.hits] == [
        ('exact', 'name', exact_text),
        ('eligible', 'synonym', eligible_text),
    ]


@pytest.mark.parametrize('entry', [IndexReader.search_page, SemanticIndex.search_page, SemanticIndex.search_build])
def test_matched_text_is_a_keyword_only_opt_in(entry: Callable[..., Page]) -> None:
    parameter = signature(entry).parameters.get('include_matched_text')
    assert parameter is not None
    assert (parameter.kind, parameter.default) == (Parameter.KEYWORD_ONLY, False)


def test_search_build_can_show_text_before_activation(tmp_path: Path) -> None:
    index = opened(SqliteStore(tmp_path / 'unserved.sqlite3'))
    waiting = built(index, [aliases('one', 'Stone', WINNER)])
    assert index.get_active_manifest() is None

    asked: dict[str, Any] = {'mode': 'lexical', 'include_matched_text': True}
    page = index.search_build(waiting.build_id, 'ruby', **asked)

    assert page.manifest == waiting
    assert _TEXT(page.hits[0]) == WINNER


def test_old_page_and_hit_json_default_to_no_matched_text(three_aliases: tuple[SemanticIndex, WatchedFields]) -> None:
    index, _ = three_aliases
    original = index.search_page('ruby', mode='lexical', offset=1, limit=1)
    previous = json.loads(json.dumps(without_matched_text(original)))

    restored_page = Page.from_dict(previous)
    restored_hit = Hit.from_dict(previous['hits'][0])

    assert _TEXT(restored_page.hits[0]) is None and _TEXT(restored_hit) is None
    assert restored_page == original and restored_hit == original.hits[0]


def test_matched_text_survives_page_json(three_aliases: tuple[SemanticIndex, WatchedFields]) -> None:
    index, _ = three_aliases
    page = showing_text(index, 'ruby', mode='lexical', offset=1, limit=1)
    sent = json.loads(json.dumps(page.to_dict()))

    assert sent['hits'][0]['matched_text'] == WINNER
    assert Page.from_dict(sent) == page


@pytest.mark.parametrize('flag', [None, 1, 'true'])
def test_non_boolean_matched_text_is_an_invalid_query(
    three_aliases: tuple[SemanticIndex, WatchedFields], flag: object
) -> None:
    index, store = three_aliases
    with pytest.raises(IndexQueryError) as refused:
        _ = showing_text(index, 'ruby', mode='lexical', include_matched_text=flag)

    assert refused.value.code == 'invalid_query'
    assert store.asked == []


def test_legacy_store_can_search_but_refuses_requested_matched_text() -> None:
    assert not hasattr(Store, 'page_fields')
    index = opened(MemoryStore(Database('legacy-matched-text')))
    _ = served(index, [aliases('one', 'Stone', WINNER)])
    assert index.search_page('ruby', mode='lexical').total == 1

    with pytest.raises(IndexCapabilityError) as refused:
        _ = showing_text(index, 'ruby', mode='lexical')

    assert refused.value.code == 'missing_capability'


def damaged_field(field: Any, damage: str) -> Any:
    if field.text != WINNER:
        return field
    shifted = float(np.nextafter(np.float32(field.similarity), np.float32(math.inf)))
    return type(field)(
        record=field.record,
        position=field.position,
        kind=2 if damage == 'wrong kind' else field.kind,
        text=field.text,
        lexical=field.lexical,
        similarity=shifted if damage == 'near similarity' else field.similarity,
    )


@pytest.mark.parametrize('damage', ['missing winner', 'wrong kind', 'near similarity'])
def test_missing_or_inconsistent_fields_are_storage_errors(
    three_aliases: tuple[SemanticIndex, WatchedFields], damage: str
) -> None:
    index, store = three_aliases
    if damage == 'missing winner':
        store.change = lambda fields: tuple(field for field in fields if field.text != WINNER)
    else:
        store.change = lambda fields: tuple(damaged_field(field, damage) for field in fields)

    with pytest.raises(IndexStorageError) as refused:
        _ = showing_text(index, 'ruby', mode='vector', limit=1, offset=1)

    assert refused.value.code == 'storage'
    assert len(store.asked) == 1


class Dense(EmbeddingProvider):
    name = 'test-dense'
    revision = '1'

    def __init__(self, similarity: Similarity) -> None:
        self.similarity = similarity
        self.model = f'matched-text-dense-{similarity}'

    @override
    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        return [
            np.random.default_rng(crc32(text.encode())).standard_normal(768, dtype=np.float32).tolist()
            for text in texts
        ]


def bits(value: float | None) -> str | None:
    return None if value is None or math.isnan(value) else value.hex()


@pytest.mark.parametrize('similarity', ['dot', 'cosine'])
def test_sqlite_page_fields_agree_bit_for_bit_with_full_scoring(tmp_path: Path, similarity: Similarity) -> None:
    store = SqliteStore(tmp_path / 'precision.sqlite3')
    provider = Dense(similarity)
    index = SemanticIndex(store, provider)
    # The name has stored position zero but appears after the embedded aliases in full candidates.
    profile = replace(PROFILE, kinds=(replace(PROFILE.kinds[0], embedded=False), *PROFILE.kinds[1:]))
    rows = [
        aliases(f'K{i}', f'teal title {i}', f'ruby teal {i}', f'bare sand {i}', f'teal glass {i}') for i in range(13)
    ]
    manifest = served(index, rows, profile=profile)
    query = 'ruby teal'
    words = ('ruby', 'teal')
    vector = vector_bytes(provider.embed_query(query))
    page = index.search_page(query, mode='hybrid', limit=3, offset=2)
    selected = tuple(RecordId(hit.record.key, hit.record.source) for hit in page.hits)
    whole = store.candidates(manifest.build_id, words, vector, Filter())
    expected: dict[RecordId, list[RawScores]] = defaultdict(list)
    for number, kind, lexical, near in zip(whole.record, whole.kind, whole.lexical, whole.similarity, strict=True):
        identity = whole.records[int(number)]
        if identity in selected:
            expected[identity].append((int(kind), bits(float(lexical)), bits(float(near))))
    assert len(expected) == 3 < len(whole.records)
    assert all(len(scores) == 4 for scores in expected.values())

    fields = _PAGE_FIELDS(store)(manifest.build_id, selected, words, vector)
    actual: dict[RecordId, list[RawScores]] = defaultdict(list)
    for field in sorted(fields, key=lambda row: (row.similarity is None, row.position)):
        lexical = None if field.lexical is None else float(field.lexical).hex()
        near = None if field.similarity is None else float(field.similarity).hex()
        actual[field.record].append((field.kind, lexical, near))

    assert actual == expected
