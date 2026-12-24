"""What a search application sees of ``SemanticIndex``: the reads of ``IndexReader`` and ``search_build``."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import replace
import itertools
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override

import numpy as np
import pytest

from index_subject import KINDS
from index_subject import ORIGINAL
from index_subject import PROFILE
from index_subject import SOURCE
from index_subject import VERSION
from index_subject import Events
from index_subject import Hooked
from index_subject import Model
from index_subject import admit
from index_subject import built
from index_subject import edit
from index_subject import opened
from index_subject import record
from index_subject import records
from index_subject import served
from memory_store import Database
from memory_store import MemoryStore
from memory_store import NarrowingStore
from terminology_semantic_index import catalog
from terminology_semantic_index.catalog import Pin
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.errors import IndexModelRevisionError
from terminology_semantic_index.errors import IndexQueryError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import NoActiveIndexError
from terminology_semantic_index.errors import SemanticIndexError
from terminology_semantic_index.fusion import MODES
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import RecordId

if TYPE_CHECKING:
    from collections.abc import Iterator

    from terminology_semantic_index.fusion import Mode
    from terminology_semantic_index.results import Page
    from terminology_semantic_index.store import Store

RECORDED = json.loads((Path(__file__).parent / 'fixtures' / 'engine' / 'expected.json').read_text(encoding='utf-8'))
READS: dict[str, Callable[[SemanticIndex, str], object]] = {
    'get_active_manifest': lambda index, build: index.get_active_manifest(),
    'verify_active': lambda index, build: index.verify_active(),
    'get_record_snapshot': lambda index, build: index.get_record_snapshot('C1'),
    'search_page': lambda index, build: index.search_page('alpha'),
    'search_build': lambda index, build: index.search_build(build, 'alpha'),
    'list_builds': lambda index, build: index.list_builds(),
}


def keys(page: Page) -> list[str]:
    return [hit.record.key for hit in page.hits]


def recorded_rows(page: Page) -> list[list[object]]:
    return [
        [
            hit.record.key,
            hit.rank,
            hit.matched_on,
            hit.score.hex(),
            [['bm25', hit.lexical.hex()], ['vector', hit.vector.hex()]],
        ]
        for hit in page.hits
    ]


def test_sqlite_pages_keep_the_recorded_scores_to_the_last_bit(tmp_path: Path) -> None:
    # PRD-P4: the recorded sample keeps the scores of the original implementation to the last bit.
    index = opened(SqliteStore(tmp_path / 'index.sqlite3'), ranking=ORIGINAL)
    build = served(index).build_id

    found = []
    for old, mode in zip(('bm25', 'vector', 'hybrid'), MODES, strict=True):
        for offset in (0, 2, 4):
            page = index.search_page('alpha', limit=2, mode=mode, offset=offset)
            assert page.manifest.build_id == build and page.window is None
            found.append((old, offset, page.total, recorded_rows(page)))

    assert found == [(one['mode'], one['offset'], one['total'], one['rows']) for one in RECORDED['initial_pages']]


def test_sqlite_vector_search_of_two_words_keeps_the_donor_scores(tmp_path: Path) -> None:
    index = opened(SqliteStore(tmp_path / 'index.sqlite3'))
    _ = served(index)

    hits = index.search_page('alpha delta', mode='vector').hits

    assert [(hit.record.key, hit.matched_on, hit.score.hex(), hit.vector.hex()) for hit in hits] == [
        ('C1', 'definition', '0x1.0000000000000p+0', '0x1.0000000000000p+0'),
        ('C2', 'definition', '0x1.0000000000000p+0', '0x1.0000000000000p+0'),
        ('C3', 'synonym', '0x1.6a09e52bec35bp-1', '0x1.6a09e52bec35bp-1'),
        ('C4', 'definition', '0x1.0000000000000p-1', '0x1.0000000000000p-1'),
    ]


@pytest.mark.parametrize('read', READS)
def test_a_read_of_a_collection_that_does_not_exist_raises_and_creates_nothing(read: str) -> None:
    database = Database('empty')

    with pytest.raises(IndexStorageError):
        _ = READS[read](opened(MemoryStore(database)), '0' * 32)

    assert database.catalog is None and database.builds == {}


def test_without_an_active_build_there_is_no_manifest_and_no_page() -> None:
    index = opened(MemoryStore(Database('first')))
    build = built(index).build_id

    assert index.get_active_manifest() is None
    for read in ('verify_active', 'get_record_snapshot', 'search_page'):
        with pytest.raises(NoActiveIndexError):
            _ = READS[read](index, build)
    assert index.search_build(build, 'alpha').total == 4


def test_a_record_snapshot_holds_the_record_as_supplied_or_none_for_a_missing_key() -> None:
    index = opened(MemoryStore(Database('first')))
    manifest = served(index)

    found = index.get_record_snapshot('C3')
    missing = index.get_record_snapshot('C9')

    assert found.manifest == missing.manifest == manifest
    assert missing.record is None and found.record is not None
    assert (found.record.key, found.record.source, found.record.release) == ('C3', SOURCE, VERSION)
    assert found.record.payload == {'label': 'beta', 'nested': {'list': [1]}}


def test_with_several_sources_a_record_is_found_by_source_and_key_only() -> None:
    index = opened(MemoryStore(Database('first')))
    releases = (SourceRelease('one', '1'), SourceRelease('two', '2'))
    profile = Profile(
        kinds=KINDS, policies={name: TextPolicy(name='p') for name in ('one', 'two')}, attributes=('status',)
    )
    supplied = [record('C1', 'first', source='one'), record('C1', 'second', source='two')]
    _ = index.activate(built(index, supplied, releases, profile).build_id)

    found = index.get_record_snapshot('C1', source='two').record

    assert found is not None
    assert (found.source, found.release, found.payload['label']) == ('two', '2', 'second')
    assert [hit.record.source for hit in index.search_page('second', mode='lexical').hits] == ['two']
    for source in (None, 'three'):
        with pytest.raises(IndexQueryError):
            _ = index.get_record_snapshot('C1', source=source)


@pytest.mark.parametrize(
    ('identity', 'error'),
    [
        ({'name': 'other'}, IndexCompatibilityError),
        ({'model': 'other'}, IndexCompatibilityError),
        ({'similarity': 'dot'}, IndexCompatibilityError),
        ({'revision': 'hashing-v2'}, IndexModelRevisionError),
    ],
    ids=['name', 'model', 'similarity', 'revision'],
)
def test_another_model_is_refused_in_every_mode_before_anything_is_embedded(
    identity: dict[str, Any], error: type[Exception]
) -> None:
    database = Database('first')
    build = served(opened(MemoryStore(database))).build_id
    other = Model(**identity)
    index = opened(MemoryStore(database), other)
    reads: list[Callable[[], object]] = [index.verify_active]
    for mode in MODES:
        reads.append(lambda mode=mode: index.search_page('alpha', mode=mode))
        reads.append(lambda mode=mode: index.search_build(build, 'alpha', mode=mode))

    for read in reads:
        with pytest.raises(IndexCompatibilityError) as refused:
            _ = read()
        assert type(refused.value) is error

    assert other.calls == 0


def test_a_build_of_an_unknown_revision_is_served_and_reported_once_per_handle_and_build() -> None:
    database = Database('first')
    model = Model(revision=None)
    builder = opened(MemoryStore(database), model)
    first = served(builder).build_id
    events = Events()
    index = opened(MemoryStore(database), model, on_event=events)

    _ = index.verify_active()
    assert index.search_page('alpha').total == index.search_page('beta').total == 4
    assert len(events.named('index_model_revision_unknown')) == 1

    second = built(builder).build_id
    _ = index.search_build(second, 'alpha')
    _ = index.search_build(second, 'alpha')
    _ = index.search_build(first, 'alpha')
    assert len(events.named('index_model_revision_unknown')) == 2


@pytest.mark.parametrize('operation', ['search', 'build'])
def test_a_model_with_an_unknown_similarity_is_refused(operation: str) -> None:
    database = Database('first')
    _ = served(opened(MemoryStore(database)))
    before = database.catalog
    model = Model(similarity='euclidean')

    with pytest.raises(SemanticIndexError) as refused:
        index = opened(MemoryStore(database), model)
        _ = index.search_page('alpha') if operation == 'search' else built(index)

    assert refused.value.code == 'unknown_similarity'
    assert 'cosine, dot' in str(refused.value)
    assert database.catalog == before and model.calls == 0


def test_without_a_model_checking_and_word_search_work_and_vectors_are_refused() -> None:
    database = Database('first')
    build = served(opened(MemoryStore(database))).build_id
    index = SemanticIndex(MemoryStore(database))

    assert index.verify_active().modes == ('lexical',)
    assert keys(index.search_page('gamma', mode='lexical')) == ['C4']
    assert keys(index.search_build(build, 'gamma', mode='lexical')) == ['C4']
    for mode in ('vector', 'hybrid'):
        with pytest.raises(IndexCapabilityError, match='embedding provider'):
            _ = index.search_page('gamma', mode=mode)
        with pytest.raises(IndexCapabilityError, match='embedding provider'):
            _ = index.search_build(build, 'gamma', mode=mode)


def test_checking_the_active_build_names_every_mode_and_embeds_nothing() -> None:
    database = Database('first')
    manifest = served(opened(MemoryStore(database)))
    model = Model()

    ready = opened(MemoryStore(database), model).verify_active()

    assert ready.manifest == manifest and sorted(ready.modes) == sorted(MODES)
    assert model.calls == 0


# What is asked, and what the refusal has to tell about it.
REFUSED: dict[str, tuple[dict[str, Any], str]] = {
    'undeclared any_of': ({'condition': Filter(any_of={'colour': ('red',)})}, "'colour'"),
    'undeclared none_of': ({'condition': Filter(none_of={'colour': ('red',)})}, "'colour'"),
    'text for a tuple': ({'condition': Filter(any_of={'status': cast('Any', 'Active')})}, "'status'"),
    'NUL in a value': ({'condition': Filter(none_of={'status': ('a\0b',)})}, 'NUL'),
    'surrogate in a value': ({'condition': Filter(any_of={'status': ('\ud800',)})}, 'surrogate'),
    'NUL in the query': ({'query': 'al\0pha'}, 'NUL'),
    'surrogate in the query': ({'query': 'alpha \udc00'}, 'surrogate'),
    'query too long': ({'query': 'a' * 10_001}, '10000 characters'),
    'limit 0': ({'limit': 0}, 'limit'),
    'negative offset': ({'offset': -1}, 'offset'),
    'unknown mode': ({'mode': 'bm25'}, 'search mode'),
}


@pytest.mark.parametrize('case', REFUSED)
def test_a_search_that_cannot_be_answered_as_asked_is_refused(case: str) -> None:
    index = opened(MemoryStore(Database('first')))
    build = served(index).build_id
    refused, told = REFUSED[case]
    asked: dict[str, Any] = {'query': 'alpha'} | refused
    query = asked.pop('query')

    with pytest.raises(IndexQueryError, match=told):
        _ = index.search_page(query, **asked)
    if 'offset' not in asked:
        with pytest.raises(IndexQueryError, match=told):
            _ = index.search_build(build, query, **asked)


def test_a_filter_narrows_the_page_and_the_total_in_every_mode() -> None:
    index = opened(MemoryStore(Database('first')))
    build = served(index).build_id
    active = Filter(any_of={'status': ('Active',)})
    retired = Filter(none_of={'status': ('Active',)})

    for mode in MODES:
        page = index.search_page('alpha', mode=mode, condition=active)
        assert (page.total, keys(page)) == (3, ['C1', 'C2', 'C3'])
        assert keys(index.search_build(build, 'alpha', mode=mode, condition=retired)) == ['C4']


def test_a_query_of_the_longest_length_is_answered() -> None:
    index = opened(MemoryStore(Database('first')))
    _ = served(index)

    assert index.search_page(('gamma ' * 2000)[:10_000], mode='lexical').total == 1


@pytest.mark.parametrize(('before', 'total'), [(63, 1), (64, 0)], ids=['the 64th word', 'the 65th word'])
def test_only_the_first_64_words_of_a_query_are_searched(before: int, total: int) -> None:
    index = opened(MemoryStore(Database('first')))
    _ = served(index)

    query = ' '.join([*(f'w{number}' for number in range(before)), 'gamma'])

    assert index.search_page(query, mode='lexical').total == total


def test_a_blank_query_by_words_gives_an_empty_page() -> None:
    index = opened(MemoryStore(Database('first')))
    _ = served(index)

    page = index.search_page(' \t ', mode='lexical')

    assert (page.hits, page.total) == ((), 0)


def test_a_query_without_words_can_still_be_an_exact_name() -> None:
    index = opened(MemoryStore(Database('first')))
    _ = served(index, [*records(), record('C5', '++')])

    page = index.search_page(' ++ ', mode='lexical')

    assert (page.total, keys(page), page.hits[0].score, page.hits[0].matched_on) == (1, ['C5'], 1.0, 'name')


@pytest.mark.parametrize('mode', MODES)
def test_a_store_with_a_window_names_it_counts_all_matches_and_refuses_a_page_beyond_it(mode: Mode) -> None:
    index = opened(MemoryStore(Database('first'), window=2))
    build = served(index).build_id

    page = index.search_page('alpha', mode=mode, limit=1, offset=1)

    assert (page.window, page.total, keys(page)) == (2, 4, ['C2'])
    for read in (
        lambda: index.search_page('alpha', mode=mode, limit=2, offset=1),
        lambda: index.search_build(build, 'alpha', mode=mode, limit=3),
    ):
        with pytest.raises(IndexQueryError):
            _ = read()


def test_without_a_window_a_page_behind_the_last_record_is_empty_with_the_total() -> None:
    index = opened(MemoryStore(Database('first')))
    _ = served(index)

    page = index.search_page('gamma', mode='lexical', limit=5, offset=100)

    assert (page.hits, page.total, page.window) == ((), 1, None)


def test_a_pin_keeps_every_read_on_the_build_before_an_activation() -> None:
    index = opened(MemoryStore(Database('first')))
    old = served(index)
    new = served(index, [record('C9', 'alpha')], releases=(SourceRelease(SOURCE, 'release/b'),))

    for pin in (Pin(build_id=old.build_id), Pin(releases={SOURCE: VERSION})):
        assert index.search_page('alpha', pin=pin).manifest == old
        assert index.verify_active(pin=pin).manifest == old
        assert index.get_record_snapshot('C9', pin=pin).record is None
    assert index.search_page('alpha').manifest == new


def test_a_production_build_is_served_only_with_an_admitted_ranking() -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    build = built(index, kind='production').build_id
    admit(database, build)
    _ = index.activate(build)
    other = opened(MemoryStore(database), ranking=Ranking(lexical_weight=0.5, vector_weight=0.5))

    assert index.verify_active().manifest.build_id == build and index.search_page('alpha').total == 4
    assert other.get_active_manifest() == index.get_active_manifest()
    assert other.search_build(build, 'alpha').total == 4
    for read in (other.verify_active, lambda: other.search_page('alpha')):
        with pytest.raises(IndexEvaluationError, match=build):
            _ = read()


def test_a_change_of_what_a_caller_got_changes_no_later_answer() -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    build = built(index, kind='production').build_id
    admit(database, build)
    activated = index.activate(build).manifest

    for manifest in (activated, index.get_active_manifest(), index.search_page('alpha').manifest):
        assert manifest is not None
        cast('dict[str, object]', manifest.profile.policies).clear()
    for found in (index.get_record_snapshot('C1').record, index.search_page('alpha').hits[0].record):
        assert found is not None
        found.payload.clear()
    for report in index.list_builds()[0].reports.values():
        cast('dict[str, object]', report)['passed'] = False

    assert index.verify_active().manifest.profile == PROFILE
    assert index.search_page('alpha').manifest.profile == PROFILE
    kept = index.get_record_snapshot('C1').record
    assert kept is not None and kept.payload == {'label': 'alpha', 'nested': {'list': [1]}}
    assert [report['passed'] for report in index.list_builds()[0].reports.values()] == [True]


def test_the_rows_are_counted_once_for_each_handle_and_build() -> None:
    database = Database('first')
    build = served(opened(MemoryStore(database))).build_id
    store = Hooked(database)
    index = opened(store)

    _ = index.verify_active()
    _ = index.search_page('alpha')
    _ = index.get_record_snapshot('C1')
    _ = index.search_build(build, 'alpha')
    assert store.counted == [build]

    other = Hooked(database)
    _ = opened(other).search_page('alpha')
    assert other.counted == [build]


def test_an_unchanged_catalog_is_not_read_again_for_a_search() -> None:
    store = Hooked(Database('first'))
    index = opened(store)
    _ = served(index)
    _ = index.search_page('alpha')
    reads = store.catalog_reads

    _ = index.search_page('beta')

    assert store.catalog_reads == reads


@pytest.mark.parametrize('read', ['verify_active', 'get_record_snapshot', 'search_page', 'search_build'])
def test_a_build_that_has_lost_a_record_is_not_served(read: str) -> None:
    database = Database('first')
    build = served(opened(MemoryStore(database))).build_id
    database.lose_record(build, RecordId('C4', SOURCE))

    with pytest.raises(IndexStorageError):
        _ = READS[read](opened(MemoryStore(database)), build)


class Lagging(MemoryStore):
    lost: RecordId | None = None

    def read(self, build_id: str, records: Iterable[RecordId]) -> Mapping[RecordId, str]:
        return {one: text for one, text in super().read(build_id, records).items() if one != self.lost}


def test_a_hit_whose_record_is_gone_is_damage_also_after_the_count() -> None:
    store = Lagging(Database('first'))
    index = opened(store)
    _ = served(index)
    _ = index.verify_active()
    # The store still finds the record, as an index that lags behind its documents, but has no payload for it.
    store.lost = RecordId('C1', SOURCE)

    with pytest.raises(IndexStorageError, match=r'^Build \w+ has lost a record \(memory://first\)$'):
        _ = index.search_page('alpha')


@pytest.mark.parametrize('read', ['get_record_snapshot', 'search_page', 'search_build'])
def test_a_build_that_is_superseded_while_it_is_read_raises(read: str) -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    first = served(index).build_id
    second, third = built(index).build_id, built(index).build_id
    _ = index.verify_active()
    ranking = Ranking().identity(MemoryStore(database).ranking)

    def supersede() -> None:
        edit(database, lambda held: catalog.activate(catalog.activate(held, second, ranking), third, ranking))

    database.during_next_read(supersede)

    with pytest.raises(IndexStateError):
        _ = READS[read](index, first)


def test_one_activation_during_a_search_leaves_the_page_of_the_predecessor() -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    first = served(index)
    second = built(index, [record('C9', 'alpha')]).build_id
    _ = index.verify_active()

    def activate_the_next() -> None:
        _ = opened(MemoryStore(database)).activate(second)

    database.during_next_read(activate_the_next)

    page = index.search_page('alpha')

    assert (page.manifest, page.total) == (first, 4)
    assert keys(index.search_page('alpha')) == ['C9']


def test_a_search_without_a_mode_is_a_hybrid_search() -> None:
    index = opened(MemoryStore(Database('first')))
    build = served(index).build_id

    hybrid = index.search_page('alpha delta', mode='hybrid')

    assert index.search_page('alpha delta') == hybrid
    assert index.search_build(build, 'alpha delta') == hybrid
    assert hybrid.hits != index.search_page('alpha delta', mode='vector').hits
    assert hybrid.hits != index.search_page('alpha delta', mode='lexical').hits


@pytest.mark.parametrize('operation', ['search_build', 'rebuild'])
def test_a_build_id_that_names_no_complete_build_is_refused_before_anything_is_embedded(operation: str) -> None:
    database = Database('first')
    model = Model()
    index = opened(MemoryStore(database), model)
    _ = served(index)
    unfinished = 'cd' * 16
    started = catalog.Manifest(
        build_id=unfinished,
        kind='sample',
        releases=(SourceRelease(SOURCE, VERSION),),
        started_at='2026-01-01T00:00:00Z',
        profile=PROFILE,
    )
    edit(database, lambda held: catalog.start(held, started))
    calls = model.calls

    for build_id in ('0' * 32, 'no id at all', unfinished):
        with pytest.raises(IndexStateError):
            _ = index.search_build(build_id, 'alpha') if operation == 'search_build' else index.rebuild(build_id)

    assert model.calls == calls


def test_every_field_of_a_build_larger_than_one_scan_batch_is_scored(tmp_path: Path) -> None:
    # SQLite gives vectors 256 records at a time and word hits 2048 at a time. The needles are in the first, middle and
    # last place of the first batch of records, and in the second batch.
    def many(number: int) -> SourceRecord:
        synonyms = [f'filler {number} {place}' for place in range(16)]
        if number in {0, 150, 255, 257}:
            synonyms[-1] = 'needle'
        fields = (('name', f'name {number}'), *(('synonym', text) for text in synonyms))
        return SourceRecord(f'K{number:04}', fields)

    index = opened(SqliteStore(tmp_path / 'index.sqlite3'))
    _ = served(index, [many(number) for number in range(258)])

    hits = index.search_page('needle', limit=4)

    assert hits.total == 258
    assert [(hit.record.key, hit.matched_on, hit.lexical, hit.vector) for hit in hits.hits] == [
        (key, 'synonym', 1.0, 1.0) for key in ('K0000', 'K0150', 'K0255', 'K0257')
    ]
    assert index.search_page('filler', mode='lexical').total == 258


@pytest.mark.parametrize(('retired', 'scores'), [(True, {'C3': 1.0, 'C4': 0.0}), (False, {'C3': 1.0})])
def test_word_scores_are_scaled_over_the_records_that_pass_the_filter(
    tmp_path: Path, retired: bool, scores: dict[str, float]
) -> None:
    index = opened(SqliteStore(tmp_path / 'index.sqlite3'))
    _ = served(index)
    condition = Filter() if retired else Filter(none_of={'status': ('Retired',)})

    page = index.search_page('alpha', mode='lexical', condition=condition)

    assert {hit.record.key: hit.score for hit in page.hits if hit.record.key in {'C3', 'C4'}} == scores


def test_the_weakest_match_gets_the_score_0_among_those_that_pass_the_filter(tmp_path: Path) -> None:
    index = opened(SqliteStore(tmp_path / 'index.sqlite3'))
    texts = {'A1': 'red', 'A2': 'red blue', 'A3': 'red blue green', 'A4': 'red blue green white'}
    _ = served(index, [record(key, f'{key} {text}', status=key) for key, text in texts.items()])

    page = index.search_page('red', mode='lexical', condition=Filter(none_of={'status': ('A4',)}))

    assert [(hit.record.key, hit.score) for hit in page.hits][::2] == [('A1', 1.0), ('A3', 0.0)]


# A store that can narrow. The reference is the same data through a store that cannot.


class Asked(NarrowingStore):
    """Notes what a search asks a store that can narrow."""

    def __init__(self, database: Database, **options: Any) -> None:
        super().__init__(database, **options)
        self.reads: int = 0
        self.asked: list[int] = []
        self.answers: list[Any] = []
        self.identified: list[int] = []
        self.sent_all: int = 0

    def answer(self, found: Any, honest: Callable[[int], Any]) -> Any:
        """What the store sends instead of ``found``; ``honest`` makes the true answer for another number of fields."""
        return found

    @override
    @contextmanager
    def narrow(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Iterator[Any]:
        self.reads += 1
        with super().narrow(build_id, words, vector, condition) as read:

            def nearest(fields: int) -> Any:
                self.asked.append(fields)
                if len(self.asked) > 3:
                    pytest.fail(f'the engine asked more than three times: {self.asked}')
                self.answers.append(self.answer(read.nearest(fields), read.nearest))
                return self.answers[-1]

            def identify(numbers: Sequence[int]) -> list[RecordId]:
                self.identified += numbers
                return read.identify(numbers)

            yield SimpleNamespace(nearest=nearest, identify=identify)

    @override
    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Any:
        self.sent_all += 1
        return super().candidates(build_id, words, vector, condition)


class TooHighAtFirst(Asked):
    """The first guess keeps one field without a word, and says so."""

    @override
    def answer(self, found: Any, honest: Callable[[int], Any]) -> Any:
        return honest(1) if len(self.asked) == 1 else found


class TooHighTwice(Asked):
    @override
    def answer(self, found: Any, honest: Callable[[int], Any]) -> Any:
        return honest(1) if len(self.asked) < 3 else found


class TooHighUnlessAllAreAsked(Asked):
    """Every guess is as high as it can be. Only who asks for more than a build can hold gets everything."""

    @override
    def answer(self, found: Any, honest: Callable[[int], Any]) -> Any:
        return found if self.asked[-1] >= 2**31 - 1 else honest(1)


class FirstTen(Asked):
    @override
    def answer(self, found: Any, honest: Callable[[int], Any]) -> Any:
        return honest(10) if len(self.asked) == 1 else found


class FirstThree(Asked):
    """Its first threshold is exactly the third largest similarity."""

    @override
    def answer(self, found: Any, honest: Callable[[int], Any]) -> Any:
        return honest(3) if len(self.asked) == 1 else found


class NoNearestOne(Asked):
    """Its guess lies just above the largest similarity, so it sends only the fields with a word."""

    @override
    def answer(self, found: Any, honest: Callable[[int], Any]) -> Any:
        worded = ~np.isnan(found.lexical)
        values = {name: getattr(found, name)[worded] for name in ('record', 'kind', 'lexical', 'similarity')}
        threshold = float(np.nextafter(np.float32(found.highest), np.float32(np.inf)))
        others = {name: getattr(found, name) for name in ('lowest', 'highest', 'total')}
        return type(found)(**values, **others, threshold=threshold)


def same_page(store: Store, database: Database, query: str, **asked: Any) -> None:
    model = asked.pop('model', Model)
    ranking = asked.pop('ranking', Ranking())
    expected = opened(MemoryStore(database), model(), ranking=ranking).search_page(query, **asked)
    page = opened(store, model(), ranking=ranking).search_page(query, **asked)

    assert (page.hits, page.total) == (expected.hits, expected.total)


def narrowed_once(store: Asked) -> None:
    assert store.asked, 'the engine did not ask for the nearest fields'
    assert store.reads == 1, 'one search is one read of the build'
    assert store.sent_all == 0, 'the engine also asked for every field'


def many_records() -> list[SourceRecord]:
    """300 records with three texts, 30 of them with the same name."""
    draw = random.Random(3)  # noqa: S311 - the same records each time
    words = [f'w{one}' for one in range(60)]

    def text() -> str:
        return ' '.join(draw.sample(words, 4))

    return [
        record(
            f'C{one:03}',
            'twin' if one % 10 == 0 else text(),
            text(),
            text(),
            status='Retired' if one % 7 == 0 else 'Active',
        )
        for one in range(300)
    ]


@pytest.fixture(scope='module')
def many() -> Database:
    database = Database('many')
    _ = served(opened(MemoryStore(database)), many_records())
    return database


NARROW_PAGES: dict[str, tuple[str, dict[str, Any]]] = {
    'no word of the query is held': ('zzz', {'limit': 3}),
    'words': ('w1 w2', {'limit': 3}),
    'a later page': ('w1', {'limit': 3, 'offset': 6}),
    'filtered': ('w3', {'limit': 3, 'condition': Filter(none_of={'status': ('Retired',)})}),
    'more exact matches than the page holds': ('twin', {'limit': 5}),
    'after the exact matches': ('twin', {'limit': 5, 'offset': 28}),
}


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
@pytest.mark.parametrize('case', NARROW_PAGES)
def test_a_store_that_can_narrow_gives_the_same_page(many: Database, case: str, mode: Mode) -> None:
    store = Asked(many)
    query, asked = NARROW_PAGES[case]

    same_page(store, many, query, mode=mode, **asked)

    narrowed_once(store)


# Chosen similarities. ``code`` is searched by words and not embedded, ``note`` is embedded and not searched by words.

CHOSEN_PROFILE = Profile(
    kinds=(
        TextKind(name='code', embedded=False),
        TextKind(name='name', required=True, single=True, exact=True),
        TextKind(name='note', words=False),
    ),
    policies={SOURCE: TextPolicy(name='chosen-1')},
)
SIMILARITY = {
    'first': 0.1,
    'near': 1.0,
    'zulu alpha': 0.9,
    'zulu bravo': 0.8,
    'zulu gamma': 0.7,
    'last': 0.0,
} | {f'filler{one}': 0.1 + one * 0.004 for one in range(10, 70)}


class Chosen(Model):
    """The similarity of each text to every query is chosen; a query ``void`` is a vector of zeros."""

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        return [[SIMILARITY[text], math.sqrt(1 - SIMILARITY[text] ** 2)] for text in texts]

    @override
    def embed_query(self, text: str) -> Sequence[float]:
        return [0.0, 0.0] if text == 'void' else [1.0, 0.0]


class Flat(Chosen):
    """All texts have the same vector."""

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        return [[0.6, 0.8] for _ in texts]


def chosen_records() -> list[SourceRecord]:
    """``C0`` is nearest by a note, ``C1`` to ``C3`` hold ``zulu``, ``C4`` is last and has a code without a vector."""
    fields: dict[str, tuple[tuple[str, str], ...]] = {
        'C0': (('name', 'first'), ('note', 'near')),
        'C1': (('name', 'zulu alpha'),),
        'C2': (('name', 'zulu bravo'),),
        'C3': (('name', 'zulu gamma'),),
        'C4': (('code', 'kilo'), ('name', 'last')),
    } | {f'C{one}': (('name', f'filler{one}'),) for one in range(10, 70)}
    return [SourceRecord(key, texts, payload={}) for key, texts in fields.items()]


def chosen_database(model: type[Chosen]) -> Database:
    database = Database(model.__name__)
    index = opened(MemoryStore(database), model())
    manifest = index.build(
        chosen_records(), [SourceRelease(SOURCE, VERSION, '2026-01-02')], CHOSEN_PROFILE, kind='sample'
    )
    _ = index.activate(manifest.build_id)
    return database


@pytest.fixture(scope='module')
def chosen() -> Database:
    return chosen_database(Chosen)


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
def test_a_store_whose_first_answer_is_enough_is_asked_once(chosen: Database, mode: Mode) -> None:
    store = Asked(chosen)

    same_page(store, chosen, 'yankee', model=Chosen, mode=mode, limit=3)

    narrowed_once(store)
    assert len(store.asked) == 1, store.asked
    assert len(store.identified) < 30, 'the engine asked for the names of far more records than the page needs'


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
@pytest.mark.parametrize(('stand_in', 'times'), [(TooHighAtFirst, 2), (TooHighTwice, 3), (TooHighUnlessAllAreAsked, 3)])
def test_a_threshold_that_was_too_high_is_asked_again_for_more_fields_and_at_last_for_all(
    chosen: Database, stand_in: type[Asked], times: int, mode: Mode
) -> None:
    store = stand_in(chosen)

    same_page(store, chosen, 'yankee', model=Chosen, mode=mode, limit=3)

    narrowed_once(store)
    assert len(store.asked) == times, store.asked
    assert all(later > earlier for earlier, later in itertools.pairwise(store.asked)), store.asked


def test_the_scores_are_scaled_up_to_the_largest_similarity_also_if_its_field_is_not_sent(chosen: Database) -> None:
    store = NoNearestOne(chosen)

    same_page(store, chosen, 'zulu', model=Chosen, limit=3)

    narrowed_once(store)
    assert len(store.asked) == 1, 'the three records with the word already score above every missing field'


def test_a_missing_field_that_would_tie_with_the_last_place_is_asked_for(chosen: Database) -> None:
    store = FirstThree(chosen)

    same_page(store, chosen, 'yankee', model=Chosen, mode='vector', limit=3)

    narrowed_once(store)
    assert len(store.asked) == 2, store.asked


def test_records_that_tie_at_nought_with_missing_ones_are_taken_in_record_order(chosen: Database) -> None:
    """With the vector weight 0 every record without the word scores 0, so those not sent tie with the last place."""
    store = FirstTen(chosen)

    same_page(store, chosen, 'zulu', model=Chosen, ranking=Ranking(lexical_weight=1.0, vector_weight=0.0), limit=5)

    narrowed_once(store)
    assert len(store.asked) >= 2, store.asked


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
@pytest.mark.parametrize('limit', [3, 65])
def test_a_field_without_a_vector_and_without_a_word_need_not_be_sent(chosen: Database, limit: int, mode: Mode) -> None:
    store = Asked(chosen)

    same_page(store, chosen, 'yankee', model=Chosen, mode=mode, limit=limit)

    narrowed_once(store)
    assert bool(np.isnan(store.answers[-1].similarity).any()) == (limit == 65), 'whether the code was sent'


ENDS: dict[str, tuple[type[Chosen], str, dict[str, Any]]] = {
    'vector weight 0': (Chosen, 'zulu', {'limit': 10, 'ranking': Ranking(lexical_weight=1.0, vector_weight=0.0)}),
    'an offset beyond the end': (Chosen, 'zulu', {'offset': 1000}),
    'all vectors equal': (Flat, 'yankee', {'limit': 3}),
    'a query vector of zeros': (Chosen, 'void', {'limit': 3}),
    'a filter that nothing passes': (Chosen, 'zulu', {'condition': Filter(any_of={'status': ('unknown',)})}),
}


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
@pytest.mark.parametrize('stand_in', [Asked, TooHighUnlessAllAreAsked])
@pytest.mark.parametrize('case', ENDS)
def test_the_repeats_end_after_three_questions_at_most(case: str, stand_in: type[Asked], mode: Mode) -> None:
    model, query, asked = ENDS[case]
    profile = replace(CHOSEN_PROFILE, attributes=('status',))
    database = Database(case)
    index = opened(MemoryStore(database), model())
    releases = [SourceRelease(SOURCE, VERSION, '2026-01-02')]
    _ = index.activate(index.build(chosen_records(), releases, profile, kind='sample').build_id)
    store = stand_in(database)

    same_page(store, database, query, model=model, mode=mode, **asked)

    narrowed_once(store)  # a fourth question fails in ``Asked``
