"""What a search application sees of ``SemanticIndex``: the reads of ``IndexReader`` and ``search_build``."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait
from contextlib import closing
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from functools import partial
import itertools
import json
import math
import multiprocessing
from pathlib import Path
import pickle
import random
import re
import sqlite3
import sys
import threading
import time
from types import MappingProxyType
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override
import unicodedata

import numpy as np
import pytest

from index_subject import CALLS
from index_subject import CHANGES
from index_subject import KINDS
from index_subject import ORIGINAL
from index_subject import PROFILE
from index_subject import RELEASE
from index_subject import SOURCE
from index_subject import VERSION
from index_subject import Events
from index_subject import Hooked
from index_subject import Marking
from index_subject import Model
from index_subject import admit
from index_subject import answers_during
from index_subject import built
from index_subject import edit
from index_subject import fail
from index_subject import opened
from index_subject import record
from index_subject import records
from index_subject import seen_during_a_build
from index_subject import served
from index_subject import stepping
from memory_store import Database
from memory_store import MemoryStore
from memory_store import NarrowingStore
from terminology_semantic_index import catalog
from terminology_semantic_index.catalog import Counts
from terminology_semantic_index.catalog import Pin
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexCursorError
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.errors import IndexModelRevisionError
from terminology_semantic_index.errors import IndexQueryError
from terminology_semantic_index.errors import IndexReleaseError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import NoActiveIndexError
from terminology_semantic_index.errors import SemanticIndexError
from terminology_semantic_index.errors import StoreLockedError
from terminology_semantic_index.errors import StoreRoleError
from terminology_semantic_index.errors import StoreTimeoutError
from terminology_semantic_index.fusion import MODES
from terminology_semantic_index.fusion import Mode
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.results import Page
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import Marking as MarkingStore
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.store import StoredCatalog
from terminology_semantic_index.words import LONGEST_WORD
from with_keys import WITH_KEYS

if TYPE_CHECKING:
    from collections.abc import Iterator
    from concurrent.futures import Future

    from terminology_semantic_index.store import Candidates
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
    'number for a text': ({'condition': Filter(any_of={'status': cast('Any', (1,))})}, "'status'"),
    'none for a tuple': ({'condition': Filter(none_of={'status': cast('Any', None)})}, "'status'"),
    'bytes for a tuple': ({'condition': Filter(none_of={'status': cast('Any', b'Active')})}, "'status'"),
    'dictionary for a tuple': ({'condition': Filter(any_of={'status': cast('Any', {'Active': 1})})}, "'status'"),
    'empty dictionary for a tuple': ({'condition': Filter(none_of={'status': cast('Any', {})})}, "'status'"),
    'read-only mapping for a tuple': (
        {'condition': Filter(any_of={'status': cast('Any', MappingProxyType({'Active': 1}))})},
        "'status'",
    ),
    'counter for a tuple': ({'condition': Filter(none_of={'status': cast('Any', Counter(['Active']))})}, "'status'"),
    'message for a tuple': ({'condition': Filter(any_of={'status': cast('Any', WITH_KEYS[0])})}, "'status'"),
    'keys and items for a tuple': ({'condition': Filter(none_of={'status': cast('Any', WITH_KEYS[1])})}, "'status'"),
    'NUL in a value': ({'condition': Filter(none_of={'status': ('a\0b',)})}, 'NUL'),
    'surrogate in a value': ({'condition': Filter(any_of={'status': ('\ud800',)})}, 'surrogate'),
    'nothing as query': ({'query': None}, 'text'),
    'bytes as query': ({'query': b'alpha'}, 'text'),
    'nothing as condition': ({'condition': None}, 'Filter'),
    'dictionary as condition': ({'condition': {'status': ('Active',)}}, 'Filter'),
    'nothing in the condition': ({'condition': Filter(none_of=cast('Any', None))}, 'condition'),
    'too many attributes': (
        {'condition': Filter(any_of={f'a{n}': () for n in range(300)}, none_of={f'b{n}': () for n in range(201)})},
        '500 attributes',
    ),
    'as many attributes as allowed': (
        {'condition': Filter(any_of={f'a{n}': () for n in range(300)}, none_of={f'b{n}': () for n in range(200)})},
        "'a0'",
    ),
    'number for an attribute': ({'condition': Filter(any_of=cast('Any', {5: ('x',)}))}, '5'),
    'NUL in the query': ({'query': 'al\0pha'}, 'NUL'),
    'surrogate in the query': ({'query': 'alpha \udc00'}, 'surrogate'),
    'query too long': ({'query': 'a' * 10_001}, '10000 characters'),
    'limit 0': ({'limit': 0}, 'limit'),
    'negative offset': ({'offset': -1}, 'offset'),
    'limit true': ({'limit': True}, 'limit'),
    'limit none': ({'limit': None}, 'limit'),
    'limit with a fraction': ({'limit': 2.0}, 'limit'),
    'limit as text': ({'limit': '5'}, 'limit'),
    'limit infinite': ({'limit': math.inf}, 'limit'),
    'limit an array with a fraction': ({'limit': np.array(2.5)}, 'limit'),
    'limit an array with a truth value': ({'limit': np.array(True)}, 'limit'),
    'limit a list of one': ({'limit': np.array([2])}, 'limit'),
    'offset an array with a fraction': ({'offset': np.array(2.5)}, 'offset'),
    'offset an array with a truth value': ({'offset': np.array(True)}, 'offset'),
    'offset true': ({'offset': True}, 'offset'),
    'offset none': ({'offset': None}, 'offset'),
    'unknown mode': ({'mode': 'bm25'}, 'search mode'),
    'several modes': ({'mode': np.array(['vector', 'hybrid'])}, 'search mode'),
    'a list as mode': ({'mode': ['vector']}, 'search mode'),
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


def some_values(count: int, start: int = 0) -> tuple[str, ...]:
    return tuple(f'v{number}' for number in range(start, start + count))


@pytest.mark.parametrize('mode', MODES)
def test_a_filter_with_too_many_values_is_refused_before_anything_is_sent(mode: Mode) -> None:
    """All values count: of each attribute, and those that a record needs together with those that it must not have."""
    model = Model()
    database = Database('m')
    index = opened(MemoryStore(database), model)
    build = served(index).build_id
    condition = Filter(
        any_of={'status': some_values(40_000), 'other': some_values(20_000)}, none_of={'status': some_values(5_537)}
    )
    asked = model.calls
    database.catalog = None  # so that every question to the store ends with another error

    for search in (
        lambda: index.search_page('alpha', mode=mode, condition=condition),
        lambda: index.search_build(build, 'alpha', mode=mode, condition=condition),
    ):
        with pytest.raises(IndexQueryError, match=r'at most 65536 values.*65537') as refused:
            _ = search()
        assert (refused.value.code, refused.value.details) == ('invalid_query', {'limit': 65_536, 'values': 65_537})
        told = str(refused.value)  # and what to do instead
        assert 'at the build' in told and 'none_of' in told
    assert model.calls == asked


@pytest.mark.parametrize('mode', MODES)
def test_a_filter_with_as_many_values_as_allowed_is_answered_and_repeated_ones_do_not_count(mode: Mode) -> None:
    index = opened(MemoryStore(Database('m')))
    _ = served(index)
    condition = Filter(
        any_of={'status': ('Active', *some_values(65_000), *some_values(65_000), 'Active')},
        none_of={'status': some_values(535, 65_000)},
    )

    assert index.search_page('alpha', mode=mode, condition=condition).total == 3


class SlowCatalog(MemoryStore):
    """Counts how often the whole catalog is read, which waits until ``enough`` is set."""

    def __init__(self, database: Database) -> None:
        super().__init__(database)
        self.reads: int = 0
        self.looks: int = 0
        self.enough: threading.Event = threading.Event()

    @override
    def catalog_version(self) -> str | None:
        self.looks += 1
        return None if self._db.catalog is None else self._db.catalog.version

    @override
    def read_catalog(self) -> StoredCatalog | None:
        self.reads += 1
        assert self.enough.wait(20)
        return super().read_catalog()


def total_of(index: SemanticIndex) -> int:
    return index.search_page('alpha').total


def in_a_new_process(index: SemanticIndex) -> int:
    """As on macOS and Windows, where the arguments of a process are pickled."""
    with ProcessPoolExecutor(1, multiprocessing.get_context('spawn')) as pool:
        return pool.submit(total_of, index).result(60)


@pytest.mark.parametrize(
    'use',
    [
        lambda index: total_of(pickle.loads(pickle.dumps(index))),  # noqa: S301 - made here
        lambda index: total_of(deepcopy(index)),
        in_a_new_process,
    ],
    ids=['pickled', 'copied', 'in-a-new-process'],
)
def test_an_index_can_be_handed_to_another_process(tmp_path: Path, use: Callable[[SemanticIndex], int]) -> None:
    index = SemanticIndex(SqliteStore(tmp_path / 'index.sqlite3'), HashingEmbeddingProvider())
    _ = served(index)

    assert use(index) == total_of(index) == 4


def test_the_threads_of_an_index_read_a_changed_catalog_once() -> None:
    """Each reading it at the same moment can fill the memory of a small server."""
    database = Database('m')
    store = SlowCatalog(database)
    store.enough.set()
    index = opened(store)
    _ = served(index)
    latest = served(opened(MemoryStore(database))).build_id
    store.enough.clear()
    store.reads = store.looks = 0

    with ThreadPoolExecutor(8) as pool:
        pages = [pool.submit(index.search_page, 'alpha', mode='lexical') for _ in range(8)]
        end = time.monotonic() + 20
        while (store.looks < 8 or not store.reads) and time.monotonic() < end:
            time.sleep(0.001)
        time.sleep(0.05)
        store.enough.set()
        assert {page.result(20).manifest.build_id for page in pages} == {latest}

    assert store.reads == 1


def test_the_first_searches_of_an_index_read_the_catalog_once() -> None:
    """As after the start of a service, when no thread has read a catalog yet."""
    database = Database('m')
    build = served(opened(MemoryStore(database))).build_id
    store = SlowCatalog(database)
    index = opened(store)
    together = threading.Barrier(8)

    def first_search() -> str:
        _ = together.wait(20)
        return index.search_page('alpha', mode='lexical').manifest.build_id

    with ThreadPoolExecutor(8) as pool:
        pages = [pool.submit(first_search) for _ in range(8)]
        end = time.monotonic() + 20
        while not store.reads and time.monotonic() < end:
            time.sleep(0.001)
        time.sleep(0.05)
        store.enough.set()
        assert {page.result(20) for page in pages} == {build}

    assert store.reads == 1


def test_a_search_does_not_wait_for_ever_for_a_catalog_that_another_thread_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr('terminology_semantic_index.collection._PATIENCE', 0.05)
    database = Database('m')
    store = SlowCatalog(database)
    store.enough.set()
    index = opened(store)
    _ = served(index)
    _ = served(opened(MemoryStore(database)))
    store.enough.clear()
    store.reads = 0

    with ThreadPoolExecutor(2) as pool:
        pages = [pool.submit(index.search_page, 'alpha', mode='lexical') for _ in range(2)]
        end = time.monotonic() + 20
        while store.reads < 2 and time.monotonic() < end:
            time.sleep(0.001)
        assert store.reads == 2, 'the second one reads the catalog itself'
        store.enough.set()
        assert all(page.result(20).total == 4 for page in pages)


def test_a_filter_narrows_the_page_and_the_total_in_every_mode() -> None:
    index = opened(MemoryStore(Database('first')))
    build = served(index).build_id
    active = Filter(any_of={'status': ('Active',)})
    retired = Filter(none_of={'status': ('Active',)})

    for mode in MODES:
        page = index.search_page('alpha', mode=mode, condition=active)
        assert (page.total, keys(page)) == (3, ['C1', 'C2', 'C3'])
        assert keys(index.search_build(build, 'alpha', mode=mode, condition=retired)) == ['C4']


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
def test_a_store_that_states_another_width_than_the_catalog_is_damaged_and_the_model_is_not_wrong(
    tmp_path: Path, mode: Mode
) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    index = opened(store)
    build = served(index).build_id
    with closing(sqlite3.connect(store.path)) as connection, connection:
        _ = connection.execute('UPDATE builds SET dimensions = 5')

    with pytest.raises(IndexStorageError, match=f'^Build {build} is damaged: .* width') as refused:
        _ = index.search_page('alpha', mode=mode)

    assert refused.value.location == str(store.path)


class Positions:
    """What Python can iterate over only because it takes positions."""

    def __init__(self, values: tuple[str, ...]) -> None:
        self._values = values

    def __getitem__(self, position: int) -> str:
        return self._values[position]


def test_a_long_name_of_an_attribute_is_shown_in_part() -> None:
    index = opened(MemoryStore(Database('m')))
    _ = served(index)

    for values in (None, ('x',)):
        with pytest.raises(IndexQueryError) as refused:
            _ = index.search_page('alpha', condition=Filter(any_of={'n' * 5_000: cast('Any', values)}))
        assert len(str(refused.value)) < 400


SEVERAL: dict[str, Callable[[tuple[str, ...]], Any]] = {
    'list': list,
    'set': set,
    'keys': lambda values: dict.fromkeys(values).keys(),
    'array': np.array,
}


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('given', SEVERAL.values(), ids=SEVERAL)
def test_the_values_of_a_filter_can_be_any_collection_of_texts(
    tmp_path: Path, given: Callable[[tuple[str, ...]], Any], mode: Mode
) -> None:
    for store in (MemoryStore(Database('m')), SqliteStore(tmp_path / f'{mode}.sqlite3')):
        index = opened(store)
        _ = served(index)
        for kind in ('any_of', 'none_of'):
            right = index.search_page('alpha', mode=mode, condition=Filter(**{kind: {'status': ('Active',)}}))
            page = index.search_page('alpha', mode=mode, condition=Filter(**{kind: {'status': given(('Active',))}}))
            assert page.to_dict() == right.to_dict() and page.total > 0


@pytest.mark.parametrize('kind', ['any_of', 'none_of'])
@pytest.mark.parametrize('given', [iter, partial(map, str), Positions], ids=['iterator', 'map', 'positions'])
def test_values_that_could_be_gone_at_the_next_search_are_refused(
    given: Callable[[tuple[str, ...]], Any], kind: str
) -> None:
    """The next page, or the same call again after an error, would exclude nothing."""
    index = opened(MemoryStore(Database('m')))
    _ = served(index)
    condition = Filter(**{kind: {'status': given(('Active',))}})

    for _ in range(2):
        with pytest.raises(IndexQueryError, match="values of the attribute 'status'"):
            _ = index.search_page('alpha', condition=condition)


def test_a_bare_text_in_place_of_values_is_not_told_that_only_a_tuple_is_accepted() -> None:
    index = opened(MemoryStore(Database('m')))
    _ = served(index)

    with pytest.raises(IndexQueryError, match="'status'") as refused:
        _ = index.search_page('alpha', condition=Filter(any_of={'status': cast('Any', 'Active')}))

    said = str(refused.value)
    assert 'must be a tuple of texts' not in said
    assert re.search('list|collection|several', said), said


@pytest.mark.parametrize('kind', ['any_of', 'none_of'])
def test_a_mapping_in_place_of_values_is_told_what_is_accepted(kind: str) -> None:
    """Its keys would be taken as the values, also the key of a value that is mapped to false."""
    index = opened(MemoryStore(Database('m')))
    _ = served(index)

    with pytest.raises(IndexQueryError, match="'status'") as refused:
        _ = index.search_page('alpha', condition=Filter(**{kind: {'status': cast('Any', {'Active': False})}}))

    assert refused.value.code == 'invalid_query'
    assert re.search('list|collection|several', str(refused.value)), str(refused.value)


# Signs of format that show: they stand around or below the numbers after them (`Prepended_Concatenation_Mark`).
SHOWN = '\u0600\u0601\u0602\u0603\u0604\u0605\u06dd\u070f\u0890\u0891\u08e2\U000110bd\U000110cd'
# White space, and the other characters of the Unicode categories Cc and Cf. NUL has a refusal of its own.
UNSEEN = ''.join(
    one
    for one in map(chr, range(1, sys.maxunicode + 1))
    if one.isspace() or (unicodedata.category(one) in {'Cc', 'Cf'} and one not in SHOWN)
)
BLANK = {
    'empty': '',
    'spaces': '   ',
    'tab-and-line-end': '\t\n',
    'no-break-space': '\u00a0',
    'ideographic-space': '\u3000',
    'zero-width-space': '\u200b',
    'word-joiner': '\u2060',
    'byte-order-mark': '\ufeff',
    'soft-hyphen': '\u00ad',
    'control': '\x01',
    'delete': '\x7f',
    'empty-braille-pattern': '\u2800',
    'hangul-filler': '\u3164',
    'hangul-first-filler': '\u115f',
    'hangul-second-filler': '\u1160',
    'half-width-filler': '\uffa0',
    'grapheme-joiner': '\u034f',
    'khmer-vowels': '\u17b4\u17b5',
    'variations': '\u180b\u180d\u180f\ufe00\ufe0f\U000e0100\U000e01ef',
    'musical-null': '\U0001d159',
    'khitan-filler': '\U00016fe4',
    'not-assigned-and-ignored': '\u2065\ufff0\ufff8\U000e0000\U000e0fff',
    'mixed': ' \u200b\n\u200e ',
    'every-such-character': UNSEEN,
}
# Signs, and texts with a character that is neither white space nor in Cc or Cf.
NOT_BLANK = {
    'signs': '+++',
    'one-sign': '?',
    'zero-width-space-after': 'alpha\u200b',
    'zero-width-space-before': '\u200ba',
    'combining-mark': '\u0301',
    'private-use': '\ue000',
    'braille': '\u2801',
    'arabic-end-of-verse': '\u06dd',
    'arabic-number-sign': '\u0600',
    'syriac-abbreviation': '\u070f',
    'kaithi-number-sign': '\U000110bd',
    'variation-after-a-sign': '\u2764\ufe0f',
}


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
@pytest.mark.parametrize('query', BLANK.values(), ids=BLANK)
def test_a_blank_query_by_vector_is_refused_before_the_model_is_asked(query: str, mode: Mode) -> None:
    model = Model()
    index = opened(MemoryStore(Database('m')), model)
    _ = served(index)
    asked = model.calls

    with pytest.raises(IndexQueryError, match='cannot be blank') as refused:
        _ = index.search_page(query, mode=mode)

    assert refused.value.code == 'invalid_query'
    assert model.calls == asked


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
def test_a_blank_query_of_one_build_is_refused_before_the_model_is_asked(mode: Mode) -> None:
    model = Model()
    index = opened(MemoryStore(Database('m')), model)
    build_id = built(index).build_id
    asked = model.calls

    with pytest.raises(IndexQueryError) as refused:
        _ = index.search_build(build_id, '\u200b', mode=mode)

    assert refused.value.code == 'invalid_query'
    assert model.calls == asked


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
@pytest.mark.parametrize('query', NOT_BLANK.values(), ids=NOT_BLANK)
def test_a_query_of_signs_or_with_one_visible_character_is_answered(query: str, mode: Mode) -> None:
    index = opened(MemoryStore(Database('m')))
    _ = served(index)

    assert index.search_page(query, mode=mode).total == 4


@pytest.mark.parametrize('query', BLANK.values(), ids=BLANK)
def test_a_blank_query_by_words_finds_nothing(query: str) -> None:
    index = opened(MemoryStore(Database('m')))
    _ = served(index)

    page = index.search_page(query, mode='lexical')

    assert (page.total, page.hits) == (0, ())


def test_a_blank_query_by_words_finds_no_word_that_does_not_show() -> None:
    """The filler of Hangul counts as a letter, so between two blanks it is a word."""
    index = opened(MemoryStore(Database('m')))
    build_id = built(index, [record('C1', name='alpha \u3164')]).build_id

    assert index.search_build(build_id, 'alpha', mode='lexical').total == 1
    assert index.search_build(build_id, '\u3164', mode='lexical').total == 0


# --- a pin -----------------------------------------------------------------------------------------------------------


def never_existed(index: SemanticIndex) -> str:
    _ = served(index)
    return '0' * 32


def removed(index: SemanticIndex) -> str:
    first = served(index).build_id
    for _ in range(2):  # of which the second one supersedes the first build
        _ = served(index)
    return first


def never_activated(index: SemanticIndex) -> str:
    _ = served(index)
    return built(index).build_id


@pytest.mark.parametrize('unserved', [never_existed, removed, never_activated])
def test_a_pin_on_a_build_that_is_not_served_is_told_why_it_can_be(
    unserved: Callable[[SemanticIndex], str],
) -> None:
    index = opened(MemoryStore(Database('m')))
    build_id = unserved(index)

    with pytest.raises(IndexCursorError) as refused:
        _ = index.search_page('alpha', pin=Pin(build_id=build_id))

    assert (refused.value.code, refused.value.details['build_id']) == ('build_replaced', build_id)
    said = str(refused.value)
    for reason in ('not served', 'removed', 'never( been)? activated', 'never existed'):
        assert re.search(reason, said), (reason, said)


def test_a_pin_with_conflicting_releases_names_the_build_that_conflicts() -> None:
    index = opened(MemoryStore(Database('m')))
    first = served(index, releases=(SourceRelease(SOURCE, 'first'),))
    _ = served(index, releases=(SourceRelease(SOURCE, 'second'),))

    with pytest.raises(IndexReleaseError, match='without the pinned build ID') as refused:
        _ = index.search_page('alpha', mode='lexical', pin=Pin(build_id=first.build_id, releases={SOURCE: 'second'}))

    assert refused.value.code == 'other_release'
    assert refused.value.details == {
        'requested': {SOURCE: 'second'},
        'served': {SOURCE: 'second'},
        'build_id': first.build_id,
        'pinned': {SOURCE: 'first'},
    }


def test_a_value_that_a_filter_repeats_is_compared_once() -> None:
    class Noted(MemoryStore):
        given: Filter | None = None

        @override
        def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
            self.given = condition
            return super().candidates(build_id, words, vector, condition)

    store = Noted(Database('m'))
    index = opened(store)
    _ = served(index)

    page = index.search_page('alpha', mode='vector', condition=Filter(any_of={'status': ('Active', 'Old') * 10_000}))

    assert page.total and store.given == Filter(any_of={'status': ('Active', 'Old')})


class Apart(str):
    """A text that Python takes for another one than its content, but only as a key."""

    __slots__: tuple[()] = ()

    @override
    def __hash__(self) -> int:
        return 1


@pytest.mark.parametrize('kind', ['any_of', 'none_of'])
def test_a_filter_that_names_an_attribute_twice_is_refused(kind: str) -> None:
    index = opened(MemoryStore(Database('m')))
    _ = served(index)

    with pytest.raises(IndexQueryError, match='twice'):
        _ = index.search_page(
            'alpha', condition=Filter(**{kind: {Apart('status'): ('Active',), 'status': ('Retired',)}})
        )


@pytest.mark.parametrize('wrong', [None, 1, ['C1'], b'C1'], ids=str)
def test_a_key_or_a_build_id_that_is_no_text_is_refused(wrong: Any) -> None:
    index = opened(MemoryStore(Database('m')))
    _ = served(index)

    with pytest.raises(IndexQueryError, match='key'):
        _ = index.get_record_snapshot(wrong)
    with pytest.raises(IndexStateError, match='Unknown build'):
        _ = index.search_build(wrong, 'alpha')
    if wrong is not None:
        with pytest.raises(IndexQueryError, match='pin'):
            _ = index.search_page('alpha', pin=Pin(build_id=wrong))


@pytest.mark.parametrize('mode', MODES)
def test_a_filter_that_is_changed_during_a_search_does_not_change_the_answer(mode: Mode) -> None:
    class Meanwhile(Model):
        action: Callable[[], object] = staticmethod(lambda: None)

        @override
        def embed_query(self, text: str) -> Sequence[float]:
            _ = self.action()
            return super().embed_query(text)

    model = Meanwhile()
    index = opened(MemoryStore(Database('m')), model)
    _ = served(index)
    for kind in ('any_of', 'none_of'):
        for change in (lambda held: held.clear(), lambda held: held.update(status=('Other',), colour=('red',))):
            held = {'status': ('Active',)}
            right = index.search_page('alpha', mode=mode, condition=Filter(**{kind: dict(held)}))
            model.action = partial(change, held)
            page = index.search_page('alpha', mode=mode, condition=Filter(**{kind: held}))
            model.action = lambda: None
            assert page.to_dict() == right.to_dict()


@pytest.mark.parametrize(
    'pin',
    [
        None,
        Pin(releases=cast('Any', None)),
        {'releases': {}},
        Pin(releases={SOURCE: cast('Any', object())}),
        Pin(releases={cast('Any', 1): '1'}),
    ],
    ids=['none', 'no-releases', 'dictionary', 'version-no-text', 'source-no-text'],
)
def test_a_pin_of_another_type_is_refused_and_does_not_count_as_none(pin: Any) -> None:
    index = opened(MemoryStore(Database('m')))
    _ = served(index)

    for ask in (lambda: index.search_page('alpha', pin=pin), lambda: index.get_record_snapshot('C1', pin=pin)):
        with pytest.raises(IndexQueryError, match='pin'):
            _ = ask()


def test_a_limit_can_be_a_whole_number_of_numpy() -> None:
    index = opened(MemoryStore(Database('m')))
    build = served(index).build_id
    one, second = cast('Any', np.int64(1)), cast('Any', np.int32(1))

    for mode in MODES:
        page = index.search_page('alpha', mode=mode, limit=one, offset=second)
        assert json.dumps(page.to_dict()) == json.dumps(
            index.search_page('alpha', mode=mode, limit=1, offset=1).to_dict()
        )
        assert len(index.search_build(build, 'alpha', mode=mode, limit=one).hits) == 1


def test_a_small_number_type_of_numpy_does_not_overflow() -> None:
    """100 + 100 is -56 in eight bits."""
    index = opened(MemoryStore(Database('m')))
    many = [record(f'K{number:03}', 'alpha') for number in range(120)]
    index.activate(index.build(many, [RELEASE], PROFILE, kind='sample').build_id)
    small = cast('Any', np.int8(100))

    for mode in MODES:
        assert len(index.search_page('alpha', mode=mode, limit=small, offset=100).hits) == 20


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


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize(
    ('query', 'left_out'),
    [
        (' '.join(f'w{number}' for number in range(64)), 0),
        (' '.join(f'w{number}' for number in range(90)), 26),
        ('gamma ' + 'x' * (LONGEST_WORD + 1), 1),
        ('gamma ' * 65, 1),
    ],
    ids=['as-many-as-allowed', 'too-many', 'too-long', 'repeated'],
)
def test_a_page_says_how_many_words_of_the_query_were_not_searched(query: str, left_out: int, mode: Mode) -> None:
    """A search by meaning takes the whole query and no words of it."""
    index = opened(MemoryStore(Database('first')))
    manifest = served(index)
    expected = 0 if mode == 'vector' else left_out

    pages = index.search_page(query, mode=mode), index.search_build(manifest.build_id, query, mode=mode)

    assert [page.words_not_searched for page in pages] == [expected] * 2
    assert Page.from_dict(pages[0].to_dict()) == pages[0]


class Promising(MemoryStore):
    """A store whose user does not get every record that matches."""

    @override
    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        return super().total(build_id, words, name, condition) + 1


@pytest.mark.parametrize('mode', MODES)
def test_a_page_with_fewer_hits_than_its_total_promises_is_no_answer(mode: Mode) -> None:
    database = Database('first')
    _ = served(opened(MemoryStore(database, window=1000)))
    index = opened(Promising(database, window=1000))
    total = opened(MemoryStore(database, window=1000)).search_page('alpha', mode=mode).total
    assert total

    with pytest.raises(IndexStorageError, match=rf'{total} of {total + 1} .* \(memory://first\)$'):
        _ = index.search_page('alpha', mode=mode, limit=50)

    assert len(index.search_page('alpha', mode=mode, limit=total).hits) == total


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


class Checked(MemoryStore):
    """A store that can say whether a build is as it was made."""

    changed: bool = False

    def require_as_made(self, build_id: str) -> None:
        if self.changed:
            raise IndexCapabilityError(f'Build {build_id} is not as it was made')


@pytest.mark.parametrize('model', [True, False], ids=['with-model', 'without'])
def test_each_check_of_readiness_asks_whether_the_build_is_as_it_was_made(model: bool) -> None:
    database = Database('first')
    build = served(opened(MemoryStore(database))).build_id
    store = Checked(database)
    index = opened(store) if model else SemanticIndex(store)
    assert index.verify_active().manifest.build_id == build

    store.changed = True

    with pytest.raises(IndexCapabilityError, match=f'{build} is not as it was made'):
        _ = index.verify_active()


@pytest.mark.parametrize('mode', ['lexical', 'vector', 'hybrid'])
def test_no_search_answers_from_a_build_that_is_not_as_it_was_made(mode: Mode) -> None:
    database = Database('first')
    build = served(opened(MemoryStore(database))).build_id
    store = Checked(database)
    store.changed = True
    index = opened(store)

    for _ in range(2):  # a refusal is not remembered as a check
        with pytest.raises(IndexCapabilityError, match=f'{build} is not as it was made'):
            _ = index.search_page('gamma', mode=mode)
    with pytest.raises(IndexCapabilityError, match=f'{build} is not as it was made'):
        _ = index.get_record_snapshot('C1')


def test_a_build_that_is_not_as_it_was_made_does_not_replace_the_one_that_serves() -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    old = served(index)
    new = built(index, [record('C9', 'alpha')])
    store = Checked(database)
    store.changed = True

    with pytest.raises(IndexCapabilityError, match=f'{new.build_id} is not as it was made'):
        _ = opened(store).activate(new.build_id)

    assert index.search_page('gamma', mode='lexical').manifest == old
    assert {build.manifest.build_id: build.state for build in index.list_builds()} == dict.fromkeys(
        (old.build_id, new.build_id), 'complete'
    )


def test_a_rollback_does_not_return_to_a_build_that_is_not_as_it_was_made() -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    old = served(index)
    new = served(index, [record('C9', 'alpha')])
    store = Checked(database)
    store.changed = True

    with pytest.raises(IndexCapabilityError, match=f'{old.build_id} is not as it was made'):
        _ = opened(store).rollback(new.build_id)

    assert index.search_page('alpha', mode='lexical').manifest == new


def test_a_build_that_is_not_as_it_was_made_can_be_built_again_from_its_records() -> None:
    database = Database('first')
    old = served(opened(MemoryStore(database)))
    store = Checked(database)
    store.changed = True

    assert opened(store).rebuild(old.build_id).counts == old.counts


class Compared(Hooked):
    """A hooked store that can say whether a build is as it was made. The action ``compare`` runs each time, and
    ``count`` before the rows are counted."""

    def __init__(self, database: Database) -> None:
        super().__init__(database)
        self.compared: list[str] = []

    def require_as_made(self, build_id: str) -> None:
        self.compared.append(build_id)
        self._run('compare')

    @override
    def counts(self, build_id: str) -> Counts:
        self._run('count')
        return super().counts(build_id)


class Marked(Compared):
    """Also with a mark, which stays the same until the test sets another ``look``. The action ``mark`` runs each time."""

    look: str = 'first'

    def __init__(self, database: Database) -> None:
        super().__init__(database)
        self.marked: list[str] = []

    def mark(self, build_id: str) -> object:
        self.marked.append(build_id)
        self._run('mark')
        return build_id, self.look


def test_a_check_counts_the_rows_only_if_the_mark_is_not_that_of_the_last_full_check() -> None:
    database = Database('first')
    build = served(opened(MemoryStore(database))).build_id
    store = Marked(database)
    index = opened(store)
    counts = list[int]()

    for look in ('first', 'first', 'first', 'second', 'second', 'first', 'first'):
        store.look = look
        assert index.verify_active().manifest.build_id == build
        counts.append(len(store.counted))

    assert counts == [1, 1, 1, 2, 2, 3, 3]


def test_each_build_has_a_mark_of_its_own() -> None:
    store = Marked(Database('first'))
    index = opened(store)
    old, new = served(index).build_id, served(index).build_id
    store.counted.clear()

    for _ in range(2):
        assert index.verify_active(pin=Pin(build_id=old)).manifest.build_id == old
        assert index.verify_active().manifest.build_id == new

    assert store.counted == [], 'both were counted when they were activated'


@pytest.mark.parametrize('operation', ['activate', 'rollback'])
def test_a_switch_counts_the_rows_also_if_the_mark_is_still_the_same_and_the_next_check_does_not(
    operation: str,
) -> None:
    store = Marked(Database('first'))
    index = opened(store)
    old, new = served(index).build_id, served(index).build_id
    build = new if operation == 'activate' else old
    store.counted.clear()

    _ = index.activate(new) if operation == 'activate' else index.rollback(new)
    assert store.counted == [build]

    assert index.verify_active().manifest.build_id == build
    assert store.counted == [build]


def test_a_change_during_a_count_is_looked_at_by_the_next_check() -> None:
    database = Database('first')
    build = served(opened(MemoryStore(database))).build_id
    store = Marked(database)
    index = opened(store)

    def change() -> None:
        store.look = 'second'

    store.actions['count'] = change
    _ = index.verify_active()
    assert store.counted == [build]
    _ = index.verify_active()
    assert store.counted == [build] * 2, 'the mark was taken before the count, so it is an older one'
    _ = index.verify_active()
    assert store.counted == [build] * 2


def test_a_check_takes_the_mark_and_a_search_does_not() -> None:
    store = Marked(Database('first'))
    index = opened(store)
    build = served(index).build_id
    store.marked.clear()
    store.look = 'second'

    for mode in MODES:
        _ = index.search_page('alpha', mode=mode)
    _ = index.search_build(build, 'alpha')
    _ = index.get_record_snapshot('C1')
    assert store.marked == []

    _ = index.verify_active()
    assert set(store.marked) == {build}


@pytest.mark.parametrize('step', ['count', 'compare'])
def test_after_a_finding_each_check_is_full_until_one_passes_also_with_the_mark_from_before(step: str) -> None:
    store = Marked(Database('first'))
    index = opened(store)
    build = served(index).build_id
    store.look = 'second'
    store.actions[step] = fail(IndexStorageError('rows are lost'))
    with pytest.raises(IndexStorageError, match='rows are lost'):
        _ = index.verify_active()

    store.look = 'first'
    for _ in range(2):
        with pytest.raises(IndexStorageError, match='rows are lost'):
            _ = index.verify_active()

    del store.actions[step]
    store.counted.clear()
    _ = index.verify_active()
    assert store.counted == [build]
    _ = index.verify_active()
    assert store.counted == [build]


@pytest.mark.parametrize(
    'error',
    [IndexCapabilityError('the build is not as it was made'), IndexStorageError('the build is not as it was made')],
    ids=['capability', 'storage'],
)
def test_what_the_mark_finds_refuses_every_search_until_a_full_check_passes(error: SemanticIndexError) -> None:
    store = Marked(Database('first'))
    index = opened(store)
    build = served(index).build_id
    right = [index.search_page('alpha', mode=mode) for mode in MODES]
    store.actions['mark'] = fail(error)

    with pytest.raises(type(error), match='not as it was made'):
        _ = index.verify_active()
    for mode in MODES:
        with pytest.raises(type(error), match='not as it was made'):
            _ = index.search_page('alpha', mode=mode)

    del store.actions['mark']
    store.counted.clear()
    assert [index.search_page('alpha', mode=mode) for mode in MODES] == right
    assert store.counted == [build]


@pytest.mark.parametrize('operation', ['verify', 'activate', 'rollback'])
def test_after_a_build_was_found_changed_the_index_refuses_it_until_that_is_undone(operation: str) -> None:
    store = Compared(Database('first'))
    index, other = opened(store), opened(store)
    old, new = served(index).build_id, served(index).build_id
    build = new if operation == 'verify' else old
    calls: dict[str, Callable[[], object]] = {
        'verify': index.verify_active,
        'activate': lambda: index.activate(old),
        'rollback': lambda: index.rollback(new),
    }

    def pages(asked: SemanticIndex) -> list[Page]:
        return [asked.search_build(build, 'alpha', mode=mode) for mode in MODES]

    right = pages(index)
    assert pages(other) == right
    store.actions['compare'] = fail(IndexCapabilityError(f'Build {build} is not as it was made'))
    with pytest.raises(IndexCapabilityError):
        _ = calls[operation]()

    for mode in MODES:
        with pytest.raises(IndexCapabilityError, match=f'{build} is not as it was made'):
            _ = index.search_build(build, 'alpha', mode=mode)
    assert pages(other) == right, 'an index that has found nothing goes on'

    del store.actions['compare']
    assert pages(index) == right
    store.compared.clear()
    store.counted.clear()
    assert pages(index) == right
    assert (store.compared, store.counted) == ([], [])


class Cancelled(BaseException):
    """As an interrupt, which would end the whole test run if a later search raised it again."""


STEPS = pytest.mark.parametrize(
    ('kind', 'step'),
    [(Compared, 'count'), (Compared, 'compare'), (Marked, 'count'), (Marked, 'compare'), (Marked, 'mark')],
    ids=['count', 'compare', 'count-after-a-mark', 'compare-after-a-mark', 'mark'],
)


def changed_look(store: Compared) -> None:
    """So that the next check is a full one also if the store has a mark."""
    if isinstance(store, Marked):
        store.look = 'second'


@STEPS
@pytest.mark.parametrize(
    'error',
    [
        StoreTimeoutError('too long'),
        StoreLockedError('locked'),
        StoreRoleError('another role'),
        IndexStorageError('too much to do', code='store_overloaded'),
        Cancelled(),
    ],
    ids=['time-limit', 'lock', 'role', 'overload', 'cancelled'],
)
def test_a_check_that_did_not_end_forgets_nothing(error: BaseException, kind: type[Compared], step: str) -> None:
    store = kind(Database('first'))
    index = opened(store)
    _ = served(index)
    right = [index.search_page('alpha', mode=mode) for mode in MODES]
    changed_look(store)
    store.actions[step] = fail(error)
    with pytest.raises(type(error)):
        _ = index.verify_active()
    store.compared.clear()
    store.counted.clear()

    assert [index.search_page('alpha', mode=mode) for mode in MODES] == right
    assert (store.compared, store.counted) == ([], [])


@STEPS
def test_after_a_check_that_lost_its_connection_one_search_checks_again(kind: type[Compared], step: str) -> None:
    """The store cannot tell this from damage, so nobody knows yet whether the build is whole."""
    store = kind(Database('first'))
    index = opened(store)
    build = served(index).build_id
    right = [index.search_page('alpha', mode=mode) for mode in MODES]
    changed_look(store)
    store.actions[step] = fail(IndexStorageError('no connection'))
    with pytest.raises(IndexStorageError, match='no connection'):
        _ = index.verify_active()
    del store.actions[step]
    store.compared.clear()
    store.counted.clear()

    assert [index.search_page('alpha', mode=mode) for mode in MODES] == right
    assert (store.compared, store.counted) == ([build], [build])


def test_a_search_after_a_readiness_probe_loses_its_connection_refuses_missing_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = Database('first')
    active = served(opened(MemoryStore(database)))
    store = Marked(database)
    index = opened(store)
    assert index.verify_active().manifest == active
    right = index.search_page('alpha', mode='lexical')
    assert index.verify_active().manifest == active
    assert store.counted == [active.build_id]

    disconnected = IndexStorageError('the database connection was lost')

    def lose_connection(*_: object) -> None:
        raise disconnected

    with monkeypatch.context() as offline:
        offline.setattr(store, 'words', lose_connection)
        with pytest.raises(IndexStorageError) as failed:
            _ = index.verify_active()
        assert failed.value is disconnected

    rows = database.builds[active.build_id].rows
    lost = rows.pop(RecordId('C4', SOURCE))
    with pytest.raises(IndexStorageError, match='has lost rows'):
        _ = index.search_page('alpha', mode='lexical')

    rows[lost.id] = lost
    assert index.search_page('alpha', mode='lexical') == right


@pytest.mark.parametrize('step', ['count', 'compare'])
def test_the_mark_of_a_check_that_did_not_end_is_not_kept(step: str) -> None:
    store = Marked(Database('first'))
    index = opened(store)
    build = served(index).build_id
    store.look = 'second'
    store.actions[step] = fail(StoreTimeoutError('too long'))
    with pytest.raises(StoreTimeoutError):
        _ = index.verify_active()
    del store.actions[step]
    store.counted.clear()

    _ = index.verify_active()
    assert store.counted == [build]
    _ = index.verify_active()
    assert store.counted == [build]


class Held(MemoryStore):
    """The first count waits for ``go`` when it has its numbers."""

    def __init__(self, database: Database) -> None:
        super().__init__(database)
        self.inside, self.go = threading.Event(), threading.Event()

    @override
    def counts(self, build_id: str) -> Counts:
        found, is_first = super().counts(build_id), not self.inside.is_set()
        self.inside.set()
        if is_first:
            assert self.go.wait(60), 'nobody let the first count go on'
        return found


class HeldWithMark(Held, Marking):  # pyright: ignore[reportUnsafeMultipleInheritance] - only one has arguments
    pass


@pytest.mark.parametrize('kind', [Held, HeldWithMark], ids=['without-a-mark', 'with-a-mark'])
@pytest.mark.parametrize('older', ['verify_active', 'search_page'])
def test_the_good_end_of_an_older_check_does_not_undo_what_a_later_one_found(older: str, kind: type[Held]) -> None:
    database = Database('first')
    first = opened(MemoryStore(database))
    build = served(first).build_id
    right = first.search_page('alpha')
    store = kind(database)
    index = opened(store)

    with ThreadPoolExecutor(max_workers=2) as threads:
        try:
            passing = threads.submit(READS[older], index, build)
            assert store.inside.wait(30), 'the first count did not begin'
            lost = database.builds[build].rows.pop(RecordId('C4', SOURCE))
            finding = threads.submit(index.verify_active)
            _ = wait([finding], timeout=30)  # which ends early only if the index lets one check wait for the other
        finally:
            store.go.set()
        with pytest.raises(IndexStorageError, match='has lost rows'):
            _ = finding.result(timeout=30)
        _ = passing.result(timeout=30)

    for mode in MODES:
        with pytest.raises(IndexStorageError, match='has lost rows'):
            _ = index.search_page('alpha', mode=mode)
    database.builds[build].rows[lost.id] = lost
    assert index.search_page('alpha') == right


def test_two_searches_at_once_are_both_refused_while_a_build_is_changed_and_both_answer_after_that() -> None:
    """The second one runs as a whole while the first one asks whether the build is as it was made."""
    store = Compared(Database('first'))
    index = opened(store)
    build = served(index).build_id
    right = index.search_page('alpha')
    changed = fail(IndexCapabilityError(f'Build {build} is not as it was made'))
    store.actions['compare'] = changed
    with pytest.raises(IndexCapabilityError):
        _ = index.verify_active()

    def asked() -> Page | str:
        try:
            return index.search_page('alpha')
        except SemanticIndexError as error:
            return error.code

    def two_at_once(then: Callable[[], None]) -> list[Page | str]:
        with ThreadPoolExecutor(max_workers=1) as other:
            seconds: list[Future[Page | str]] = []

            def compare() -> None:
                store.actions['compare'] = then
                seconds.append(other.submit(asked))
                _ = wait(seconds, timeout=5)  # which ends early only if the index lets one search wait for the other
                then()

            store.actions['compare'] = compare
            return [asked(), *(one.result(timeout=30) for one in seconds)]

    assert two_at_once(changed) == ['missing_capability'] * 2
    assert two_at_once(lambda: None) == [right] * 2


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


def test_the_rows_are_counted_once_for_each_handle_and_build_and_in_each_check_of_a_store_without_a_mark() -> None:
    database = Database('first')
    build = served(opened(MemoryStore(database))).build_id
    store = Hooked(database)
    index = opened(store)

    _ = index.verify_active()
    _ = index.search_page('alpha')
    _ = index.get_record_snapshot('C1')
    _ = index.search_build(build, 'alpha')
    assert store.counted == [build]
    _ = index.verify_active()
    assert store.counted == [build] * 2, 'each check of readiness counts again, and once'
    _ = index.search_page('alpha')
    assert store.counted == [build] * 2

    for first in (lambda one: one.search_page('alpha'), lambda one: one.activate(build)):
        other = Hooked(database)
        index = opened(other)
        _ = first(index)
        _ = index.search_page('alpha')
        assert other.counted == [build]


def in_memory(
    _path: Path, kind: type[MemoryStore] = MemoryStore
) -> tuple[MemoryStore, Callable[[str], None], Callable[[str], None]]:
    """A store, and what takes the record C4 out of a build behind its back and puts it in again."""
    database, taken = Database('first'), dict[RecordId, Any]()
    lost = RecordId('C4', SOURCE)

    def lose(build: str) -> None:
        taken[lost] = database.builds[build].rows.pop(lost)

    return kind(database), lose, lambda build: database.builds[build].rows.update(taken)


def in_a_file(path: Path) -> tuple[SqliteStore, Callable[[str], None], Callable[[str], None]]:
    def turn_over(_build: str) -> None:
        with closing(sqlite3.connect(path / 'index.sqlite3')) as connection, connection:
            assert connection.execute("UPDATE records SET build = -build WHERE key = 'C4'").rowcount == 1

    return SqliteStore(path / 'index.sqlite3'), turn_over, turn_over


@pytest.mark.parametrize(
    'collection',
    [in_memory, partial(in_memory, kind=Marking), in_a_file],
    ids=['memory', 'memory-with-a-mark', 'sqlite'],
)
def test_an_index_in_use_refuses_a_build_from_the_check_that_misses_rows_until_they_are_back(
    collection: Callable[[Path], tuple[MemoryStore | SqliteStore, Callable[[str], None], Callable[[str], None]]],
    tmp_path: Path,
) -> None:
    store, lose, give_back = collection(tmp_path)
    index = opened(store)
    build = served(index).build_id
    right = [index.search_page('alpha', mode=mode) for mode in MODES]
    assert index.verify_active().modes == MODES
    lose(build)

    with pytest.raises(IndexStorageError, match='rows') as refused:
        _ = index.verify_active()
    assert refused.value.code == 'storage'
    for mode in MODES:
        with pytest.raises(IndexStorageError, match='rows'):
            _ = index.search_page('alpha', mode=mode)

    give_back(build)
    assert [index.search_page('alpha', mode=mode) for mode in MODES] == right, 'without another check'


def on_one_database(_path: Path) -> Callable[[], MemoryStore]:
    database = Database('first')
    return lambda: MemoryStore(database)


def with_a_mark(_path: Path) -> Callable[[], Marking]:
    database = Database('first')
    return lambda: Marking(database)


def on_one_file(path: Path) -> Callable[[], SqliteStore]:
    return lambda: SqliteStore(path / 'index.sqlite3')


class HalfRemoving(MemoryStore):
    """A removal takes one row and fails, as one that is still at work: the catalog names the build no more."""

    @override
    def remove(self, build_id: str) -> None:
        rows = self._db.builds[build_id].rows
        if rows:
            _ = rows.popitem()
        raise IndexStorageError('not all rows are deleted')


class HalfRemovingWithMark(HalfRemoving, Marking): ...


def with_half_a_removal(_path: Path, kind: type[HalfRemoving] = HalfRemoving) -> Callable[[], MemoryStore]:
    database = Database('first')
    return lambda: kind(database)


SHARED = pytest.mark.parametrize(
    'shared', [on_one_database, with_a_mark, on_one_file], ids=['memory', 'memory-with-a-mark', 'sqlite']
)
CHANGED = pytest.mark.parametrize(
    'shared',
    [
        on_one_database,
        with_a_mark,
        with_half_a_removal,
        partial(with_half_a_removal, kind=HalfRemovingWithMark),
        on_one_file,
    ],
    ids=['memory', 'memory-with-a-mark', 'half-a-removal', 'half-a-removal-with-a-mark', 'sqlite'],
)


@CHANGED
@pytest.mark.parametrize('change', CHANGES)
def test_no_change_by_another_index_during_a_check_or_a_search_is_taken_for_a_loss(
    shared: Callable[[Path], Callable[[], MemoryStore | SqliteStore]], tmp_path: Path, change: str
) -> None:
    """Else the check would stop all searches of a healthy service."""
    handle = shared(tmp_path)
    found = answers_during(lambda moment: stepping(handle(), moment), opened(handle()), change)

    assert {moment: said for moment, said in found.items() if said} == {}
    assert {*found} >= {'check 3', 'search 3', 'first check 3'}, 'the change came at too few moments'


class ReadinessFault(SqliteStore):
    """The store can still answer individual reads while the whole-build check reports a fault."""

    fault: str | None = None

    @override
    def mark(self, build_id: str) -> object:
        return super().mark(build_id), self.fault

    @override
    def counts(self, build_id: str) -> Counts:
        counts = super().counts(build_id)
        return replace(counts, records=counts.records - 1) if self.fault == 'lost' else counts

    def require_as_made(self, _build_id: str) -> None:
        if self.fault == 'hidden':
            raise IndexCapabilityError('The store cannot see a field of the build')


class WithoutReadinessMark:
    """The same fixture store, with the read abilities but no mark method."""

    def __init__(self, store: ReadinessFault) -> None:
        self.store = store
        self.require_as_made = store.require_as_made
        self.complete_names = store.complete_names
        self.words_all = store.words_all
        self.total_all = store.total_all
        self.page_fields = store.page_fields

    def __getattr__(self, name: str) -> Any:
        if name == 'mark':
            raise AttributeError(name)
        return getattr(self.store, name)


@pytest.mark.parametrize('operation', ['all-words', 'completion', 'matched-text'])
@pytest.mark.parametrize(('fault', 'code'), [('lost', 'storage'), ('hidden', 'missing_capability')])
@pytest.mark.parametrize('marked', [True, False], ids=['with-mark', 'without-mark'])
def test_new_reads_refuse_a_build_that_readiness_rejected_until_the_fault_is_gone(
    tmp_path: Path, operation: str, fault: str, code: str, marked: bool
) -> None:
    store = ReadinessFault(tmp_path / 'index.sqlite3')
    reading = store if marked else cast('Any', WithoutReadinessMark(store))
    assert isinstance(reading, MarkingStore) == marked
    index = opened(reading)
    _ = served(index)
    read = CALLS[operation]
    expected = read(index)  # Warm the handle before the whole-build check begins to fail.

    store.fault = fault
    with pytest.raises(SemanticIndexError) as rejected:
        _ = index.verify_active()
    assert rejected.value.code == code

    with pytest.raises(SemanticIndexError) as refused:
        _ = read(index)
    assert refused.value.code == code

    store.fault = None
    assert read(index) == expected  # Recovery does not require another explicit check.


@SHARED
def test_a_check_and_a_search_go_on_while_another_index_writes_a_build(
    shared: Callable[[Path], Callable[[], MemoryStore | SqliteStore]], tmp_path: Path
) -> None:
    handle = shared(tmp_path)
    index = opened(handle())
    active = served(index).build_id

    assert seen_during_a_build(index, opened(handle())) == [(active, 4)] * 2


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


@pytest.mark.parametrize('window', [None, 1000], ids=['all', 'window'])
@pytest.mark.parametrize('mode', MODES)
def test_a_name_that_very_many_records_share_costs_no_more_of_them_than_the_page(
    mode: Mode, window: int | None
) -> None:
    """The name holds no word, so that the total cannot come from the search by words."""
    asked = list[int]()

    class Asked(MemoryStore):
        @override
        def exact(self, build_id: str, name: str, condition: Filter, limit: int) -> Mapping[RecordId, int]:
            asked.append(limit)
            return super().exact(build_id, name, condition, limit)

    index = opened(Asked(Database('m'), window=window))
    build_id = built(index, [record(f'C{at:02}', name='+++') for at in range(20)]).build_id

    pages = [index.search_build(build_id, '+++', mode=mode, limit=limit) for limit in (1, 5, 20, 50)]

    assert asked == [1, 5, 20, 50]
    assert [page.total for page in pages] == [20] * 4
    assert [hit.record.key for hit in pages[1].hits] == ['C00', 'C01', 'C02', 'C03', 'C04']
    assert [len(page.hits) for page in pages] == [1, 5, 20, 20]


def test_a_page_that_a_shared_name_fills_reads_no_field_by_words() -> None:
    """The name holds a word here, and another record holds it too, which only the total tells."""

    class Unread(MemoryStore):
        @override
        def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Any:
            pytest.fail('the page needs no field')

    index = opened(Unread(Database('m')))
    supplied = [record(f'C{at:02}', name='alpha') for at in range(20)] + [record('A', name='alpha beta')]
    index.activate(built(index, supplied).build_id)

    page = index.search_page('alpha', mode='lexical', limit=3, offset=2)

    assert (page.total, [hit.record.key for hit in page.hits]) == (21, ['C02', 'C03', 'C04'])


def test_a_limit_beyond_what_a_database_can_count_to_is_answered(tmp_path: Path) -> None:
    index = opened(SqliteStore(tmp_path / 'index.sqlite3'))
    _ = served(index)

    assert (
        index.search_page('alpha', limit=10**30, mode='lexical').hits == index.search_page('alpha', mode='lexical').hits
    )


@pytest.mark.parametrize('with_provider', [True, False], ids=['provider', 'no-provider'])
@pytest.mark.parametrize('read', ['exact', 'words'])
def test_a_probe_searches_each_time_also_when_the_rows_were_counted(read: str, with_provider: bool) -> None:
    lost = list[str]()

    class Losing(MemoryStore):
        @override
        def exact(self, build_id: str, name: str, condition: Filter, limit: int) -> Mapping[RecordId, int]:
            self._look('exact')
            return super().exact(build_id, name, condition, limit)

        @override
        def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Any:
            self._look('words')  # as in a real store not before the first hit is asked for
            yield from super().words(build_id, words, condition)

        def _look(self, what: str) -> None:
            if what in lost:
                raise IndexStorageError('no such table')

    database = Database('m')
    _ = served(opened(MemoryStore(database)))
    index = SemanticIndex(Losing(database), Model() if with_provider else None)
    assert index.verify_active().modes == (MODES if with_provider else ('lexical',))

    lost.append(read)

    with pytest.raises(IndexStorageError, match='no such table'):
        _ = index.verify_active()


def test_an_array_without_a_length_is_refused_as_the_values_of_a_filter() -> None:
    index = opened(MemoryStore(Database('m')))
    _ = served(index)

    with pytest.raises(IndexQueryError, match='must be texts in a tuple, a list or a set'):
        _ = index.search_page('alpha', condition=Filter(any_of={'status': cast('Any', np.array('Active'))}))


def test_a_wrong_character_in_a_filter_is_told_of_the_filter() -> None:
    index = opened(MemoryStore(Database('m')))
    _ = served(index)

    with pytest.raises(IndexQueryError, match=r"^A value of the attribute 'status' cannot contain a NUL character"):
        _ = index.search_page('alpha', condition=Filter(any_of={'status': ('\0',)}))
    with pytest.raises(IndexQueryError, match=r'^A query cannot contain a NUL character'):
        _ = index.search_page('\0')


def test_a_key_that_no_record_can_have_is_not_sent_to_the_store() -> None:
    asked = list[int]()

    class Asked(MemoryStore):
        @override
        def read(self, build_id: str, records: Iterable[RecordId]) -> Mapping[RecordId, str]:
            wanted = list(records)
            asked.extend(len(one.key) for one in wanted)
            return super().read(build_id, wanted)

    index = opened(Asked(Database('m')))
    _ = served(index)

    assert index.get_record_snapshot('k' * 2_049).record is None
    assert index.get_record_snapshot('k' * 2_048).record is None
    assert asked == [2_048]


class Watched(MemoryStore):
    """Notes what it is asked for by name, and for a total."""

    def __init__(self, database: Database, *, window: int | None) -> None:
        super().__init__(database, window=window)
        self.named: list[tuple[str, int]] = []
        self.totals: int = 0

    @override
    def exact(self, build_id: str, name: str, condition: Filter, limit: int) -> Mapping[RecordId, int]:
        self.named.append((name, limit))
        return super().exact(build_id, name, condition, limit)

    @override
    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        self.totals += 1
        return super().total(build_id, words, name, condition)


def watched(*, window: int | None = None) -> tuple[SemanticIndex, Watched]:
    """An index with five records that hold the word `alpha`, of which one has it as its name."""
    store = Watched(Database('m'), window=window)
    index = opened(store)
    _ = served(index, [record('C0', name='alpha'), *(record(f'C{at}', name=f'alpha {at}') for at in range(1, 5))])
    store.named.clear()
    return index, store


def test_a_store_that_gives_all_records_is_asked_for_no_total() -> None:
    """The total would search by words once more."""
    index, store = watched()

    assert index.search_page('alpha', mode='lexical').total == 5
    assert store.totals == 0


def test_the_total_by_words_counts_beyond_the_window() -> None:
    index, _ = watched(window=2)

    assert index.search_page('alpha', mode='lexical', limit=2).total == 5


def test_a_blank_query_by_words_looks_for_no_name() -> None:
    index, store = watched()

    assert index.search_page(' ', mode='lexical').total == 0
    assert store.named == []


def test_a_probe_looks_for_one_record_of_one_name() -> None:
    index, store = watched()

    _ = index.verify_active()

    [(name, limit)] = store.named
    assert name and limit == 1


def test_a_key_whose_class_tells_another_length_is_found() -> None:
    class Odd(str):
        __slots__ = ()

        @override
        def __len__(self) -> int:
            return 5_000

    index, _ = watched()

    assert index.get_record_snapshot(Odd('C1')).record is not None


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


class OwnStore(MemoryStore):
    """A store of somebody else that says whether it can compare vectors: it raises ``refusal``, if it has one."""

    refusal: Exception | None = None
    asked: str | None = None

    def require_vectors(self, build_id: str) -> None:
        self.asked = build_id
        if self.refusal is not None:
            raise self.refusal


@pytest.mark.parametrize(
    ('store', 'refusal', 'modes'),
    [
        (MemoryStore, None, MODES),
        (OwnStore, None, MODES),
        (OwnStore, IndexCapabilityError('no vectors here'), ('lexical',)),
    ],
    ids=['without-the-ability', 'able', 'unable'],
)
def test_a_probe_names_the_modes_by_vector_only_if_the_store_can_compare_vectors(
    store: type[MemoryStore], refusal: Exception | None, modes: tuple[str, ...]
) -> None:
    database = Database('m')
    active = served(opened(MemoryStore(database))).build_id
    _ = built(opened(MemoryStore(database)))  # complete, and not the one that serves
    handle = store(database)
    if isinstance(handle, OwnStore):
        handle.refusal = refusal

    assert opened(handle).verify_active().modes == modes
    if isinstance(handle, OwnStore):
        assert handle.asked == active


def test_a_store_that_fails_while_it_is_asked_about_vectors_fails_the_probe() -> None:
    database = Database('m')
    _ = served(opened(MemoryStore(database)))
    handle = OwnStore(database)
    handle.refusal = failed = IndexStorageError('the server went away')

    with pytest.raises(IndexStorageError) as raised:
        _ = opened(handle).verify_active()

    assert raised.value is failed


def test_a_build_that_the_store_lost_is_damage_for_the_probe_as_for_a_search() -> None:
    database = Database('m')
    lost = served(opened(MemoryStore(database))).build_id
    handle = OwnStore(database)
    handle.refusal = BuildGoneError('the store holds no such build')

    with pytest.raises(IndexStorageError, match=lost) as raised:
        _ = opened(handle).verify_active()

    assert raised.value.code == 'storage'


class Hiding(Checked):
    """A change also hides rows, as a pipeline that filters the answers of a server does."""

    @override
    def counts(self, build_id: str) -> Counts:
        if self.changed:
            raise IndexStorageError(f'Build {build_id} has lost rows')
        return super().counts(build_id)


@pytest.mark.parametrize('operation', ['search', 'verify', 'activate', 'rollback', 'rebuild'])
def test_a_change_that_hides_rows_is_named_and_not_taken_for_a_loss(operation: str) -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    old, new = served(index), served(index, [record('C9', 'alpha')])
    store = Hiding(database)
    store.changed = True
    changed = opened(store)
    calls: dict[str, Callable[[], object]] = {
        'search': lambda: changed.search_page('alpha'),
        'verify': changed.verify_active,
        'activate': lambda: changed.activate(old.build_id),
        'rollback': lambda: changed.rollback(new.build_id),
        'rebuild': lambda: changed.rebuild(new.build_id),
    }

    asked = old if operation in {'activate', 'rollback'} else new
    with pytest.raises(IndexCapabilityError, match=f'Build {asked.build_id} is not as it was made'):
        _ = calls[operation]()


class Failing(Checked):
    """The rows cannot be counted, and neither can the store say whether the build was changed."""

    asked: int = 0

    def __init__(self, database: Database, counting: Exception, comparing: Exception) -> None:
        super().__init__(database)
        self.counting: Exception = counting
        self.comparing: Exception = comparing

    @override
    def counts(self, build_id: str) -> Counts:
        raise self.counting

    @override
    def require_as_made(self, build_id: str) -> None:
        self.asked += 1
        raise self.comparing


@pytest.mark.parametrize(
    'error',
    [
        StoreTimeoutError('too long'),
        StoreLockedError('locked'),
        IndexStorageError('too much to do', code='store_overloaded'),
    ],
    ids=['time-limit', 'lock', 'overload'],
)
def test_a_store_that_has_no_time_now_is_not_asked_whether_the_build_was_changed(error: IndexStorageError) -> None:
    database = Database('first')
    _ = served(opened(MemoryStore(database)))
    store = Failing(database, error, IndexCapabilityError('changed'))

    with pytest.raises(type(error)) as failed:
        _ = opened(store).search_page('alpha')

    assert (failed.value, store.asked) == (error, 0)


def test_a_read_overload_is_preserved_without_a_second_look_at_the_catalog() -> None:
    overload = IndexStorageError('too much to do', code='store_overloaded')

    class OverloadedRead(MemoryStore):
        busy: bool = False
        failed_read: bool = False

        @override
        def read(self, build_id: str, records: Iterable[RecordId]) -> Mapping[RecordId, str]:
            if self.busy:
                self.failed_read = True
                raise overload
            return super().read(build_id, records)

        @override
        def catalog_version(self) -> str | None:
            if self.failed_read and self.busy:
                raise IndexStorageError('the diagnostic also failed')
            return super().catalog_version()

    store = OverloadedRead(Database('overloaded reader'))
    index = opened(store)
    _ = served(index)
    original = index.get_record_snapshot('C1')
    assert original.record is not None
    store.busy = True

    with pytest.raises(IndexStorageError) as failed:
        _ = index.get_record_snapshot('C1')

    assert failed.value is overload
    store.busy = False
    assert index.get_record_snapshot('C1') == original


@pytest.mark.parametrize('comparing', [IndexStorageError('no answer'), BuildGoneError('gone')], ids=['failed', 'gone'])
def test_a_loss_is_told_if_nobody_can_say_whether_the_build_was_changed(comparing: Exception) -> None:
    database = Database('first')
    _ = served(opened(MemoryStore(database)))
    store = Failing(database, IndexStorageError('rows are lost'), comparing)

    with pytest.raises(IndexStorageError, match='rows are lost'):
        _ = opened(store).search_page('alpha')

    assert store.asked == 1


class Uneven(Model):
    """Products of very long and very short vectors: the scale from 0 to 1 cannot tell the small ones apart."""

    def __init__(self) -> None:
        super().__init__()
        self.similarity = 'dot'

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        return [[float(text), 1e-3] for text in texts]

    @override
    def embed_query(self, text: str) -> Sequence[float]:
        return [1.0, 0.0]


@pytest.mark.parametrize('limit', [1, 2, 3, 40])
def test_similarities_that_scale_to_one_score_keep_their_order_when_fields_are_left_out(limit: int) -> None:
    """The larger ones have the later keys, so the order of the keys would be the wrong one."""
    database = Database('uneven')
    texts = ['1e6', '-1e6', *(f'{number}e-9' for number in range(1, 60))]
    supplied = [record(f'C{number:02}', text) for number, text in enumerate(texts)]
    _ = served(opened(MemoryStore(database), Uneven()), supplied)
    store = Asked(database)

    for offset in (0, 1, 7):
        store.asked.clear()
        same_page(store, database, 'zzz', model=Uneven, mode='vector', limit=limit, offset=offset)
        assert len(store.asked) == 1, 'what is left out is compared by the same measure, so one question is enough'
    page = opened(store, Uneven()).search_page('zzz', mode='vector', limit=4)

    assert [hit.record.payload['label'] for hit in page.hits] == ['1e6', '59e-9', '58e-9', '57e-9']


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
def test_a_store_that_narrows_and_states_another_width_is_damaged_and_the_model_is_not_wrong(mode: Mode) -> None:
    class Damaged(NarrowingStore):
        @override
        def narrow(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Any:
            raise IndexCompatibilityError('Query embedding dimensions do not match the build')

    database = Database('m')
    build = served(opened(MemoryStore(database))).build_id

    with pytest.raises(IndexStorageError, match=f'^Build {build} is damaged: .* width') as refused:
        _ = opened(Damaged(database)).search_page('alpha', mode=mode)

    assert refused.value.location == 'memory://m'
