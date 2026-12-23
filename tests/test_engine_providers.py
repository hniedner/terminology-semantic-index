"""Offline contracts for embedding providers, the caller's and the hashing one, and for vector storage."""

from __future__ import annotations

from array import array
from collections.abc import Iterable
from collections.abc import Sequence
import json
import struct
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override

import numpy as np
import pytest

from terminology_semantic_index.embeddings import EmbeddingProvider
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.evaluation import EvaluationOptions
from terminology_semantic_index.evaluation import evaluate_build
from terminology_semantic_index.evaluation import evaluate_retrieval
from terminology_semantic_index.evaluation_sets import EvaluationSet
from terminology_semantic_index.evaluation_sets import GoldQuery
from terminology_semantic_index.evaluation_sets import load_set
from terminology_semantic_index.index import LocalIndex
from terminology_semantic_index.index import PageQuery
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.sources import SourceProfile
from terminology_semantic_index.storage import vector_bytes

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_hashing_provider_identity_and_packed_vectors() -> None:
    provider = HashingEmbeddingProvider(2)
    assert (provider.name, provider.model, provider.revision) == ('hashing', 'hashing-2', 'hashing-v1')
    [blank, alpha] = provider.embed(['', 'Alpha alpha'])
    assert vector_bytes(blank) == struct.pack('<ff', 0.0, 0.0)
    assert vector_bytes(alpha) == struct.pack('<ff', 0.0, 1.0)
    # A repeated word counts each time: two in one bucket against one in the other.
    [repeated] = provider.embed(['alpha alpha delta'])
    assert vector_bytes(repeated) == struct.pack('<ff', -(5**-0.5), 2 * 5**-0.5)


def test_hashing_provider_refuses_zero_dimensions() -> None:
    with pytest.raises(ValueError, match=r'^Hashing embedding dimensions must be at least 1$'):
        HashingEmbeddingProvider(0)


def array_row(values: Sequence[float]) -> Sequence[float]:
    return cast('Sequence[float]', cast('object', np.array(values, dtype='>f8')))


def test_caller_array_is_stored_as_little_endian_float32() -> None:
    assert vector_bytes(array_row([0.25, -0.5, 0.1, -0.0])) == struct.pack('<ffff', 0.25, -0.5, 0.1, -0.0)


def test_standard_library_array_is_stored_as_a_numeric_sequence() -> None:
    vector = array('f', [0.25, -0.5, -0.0])
    assert vector_bytes(vector) == struct.pack('<fff', 0.25, -0.5, -0.0)


@pytest.mark.filterwarnings('error')  # the refusal is the only report: NumPy must not warn as well
@pytest.mark.parametrize(
    ('value', 'message'),
    [
        (float('nan'), 'An embedding contains non-finite values'),
        (float('inf'), 'An embedding contains non-finite values'),
        (1e300, 'An embedding value cannot be stored as float32'),
    ],
)
def test_unstorable_list_and_array_embeddings_are_refused(value: float, message: str) -> None:
    for vector in ([value], array_row([value])):
        with pytest.raises(IndexCompatibilityError) as refused:
            vector_bytes(vector)
        assert str(refused.value) == message


SOURCE = 'plants'


class OtherModel(EmbeddingProvider):
    """Stands for a caller's own model: another vendor, model and number of dimensions than any packaged set."""

    name: str = 'hosted'
    model: str = 'example/other-model'

    def __init__(self, revision: str | None) -> None:
        self.revision: str | None = revision
        self.calls: list[list[str]] = []

    @override
    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        words = ('oak', 'fir', 'elm')
        return [[float(word in text) for word in words] for text in self.calls[-1]]


def trees(*names: str) -> list[SourceRecord]:
    return [SourceRecord(key=name.upper(), fields=(('name', name),), payload={}) for name in names]


def calibration(path: Path, revision: str, query: str = 'oak tree') -> EvaluationSet:
    floor = {'hit_at_5': 1.0, 'mrr_at_10': 1.0}
    stated = {
        'version': 'plants-1-other-model',
        'queries': [{'query': query, 'category': 'common name', 'expected_codes': ['OAK']}],
        'thresholds': {'semantic': floor, 'hybrid': floor},
        'terminology': SOURCE,
        'release': '1',
        'embedding_provider': 'hosted',
        'embedding_model': 'example/other-model',
        'embedding_revision': revision,
        'embedding_dimensions': 3,
        'test_only': False,
    }
    _ = path.write_text(json.dumps(stated), encoding='utf-8')
    return load_set(path)


def test_another_model_serves_production_with_its_own_calibration(tmp_path: Path) -> None:
    store = LocalIndex(tmp_path / 'store', profile=SourceProfile('plants.sqlite3'))
    provider = OtherModel('v3/mean/512')
    built = store.build(trees('oak', 'fir', 'elm'), SourceRelease(SOURCE, '1'), provider, build_kind='production')

    _ = evaluate_build(store, provider, calibration(tmp_path / 'set.json', 'v3/mean/512'), built.build_id)
    active = store.activate(built.build_id)

    assert (active.embedding_provider, active.embedding_model) == ('hosted', 'example/other-model')
    assert (active.embedding_revision, active.embedding_dimensions) == ('v3/mean/512', 3)
    assert [hit.record.key for hit in store.search('an oak', provider, 1, 'vector')] == ['OAK']


def test_a_provider_without_a_revision_serves_samples_but_not_production(tmp_path: Path) -> None:
    store = LocalIndex(tmp_path / 'store', profile=SourceProfile('plants.sqlite3'))
    provider = OtherModel(None)
    release = SourceRelease(SOURCE, '1')

    _ = store.upsert_records(trees('oak', 'fir'), release, provider)
    assert [hit.record.key for hit in store.search('an oak', provider, 1, 'vector')] == ['OAK']

    built = store.build(trees('oak', 'fir'), release, provider, build_kind='production')
    with pytest.raises(IndexEvaluationError, match='unknown revision'):
        _ = evaluate_build(store, provider, calibration(tmp_path / 'set.json', 'v3'), built.build_id)
    with pytest.raises(IndexEvaluationError, match='requires a passing evaluation'):
        _ = store.activate(built.build_id)


def test_a_sample_update_with_another_revision_embeds_every_record_again(tmp_path: Path) -> None:
    store = LocalIndex(tmp_path, profile=SourceProfile('plants.sqlite3'))
    release = SourceRelease(SOURCE, '1')
    _ = store.upsert_records(trees('oak', 'fir'), release, OtherModel('v3/mean'))
    provider = OtherModel('v3/cls')

    updated = store.upsert_records(trees('elm'), release, provider)

    assert updated.embedding_revision == 'v3/cls'
    assert sorted(text for call in provider.calls for text in call) == ['elm', 'fir', 'oak']


@pytest.mark.parametrize('changed', ['name', 'model'])
def test_a_sample_update_refuses_another_model_of_the_same_width(tmp_path: Path, changed: str) -> None:
    store = LocalIndex(tmp_path, profile=SourceProfile('plants.sqlite3'))
    release = SourceRelease(SOURCE, '1')
    built = store.upsert_records(trees('oak', 'fir'), release, OtherModel('v3'))
    provider = OtherModel('v3')
    setattr(provider, changed, 'another')

    with pytest.raises(IndexCompatibilityError, match=f'^Embedding mismatch; rebuild {built.build_id} '):
        _ = store.upsert_records(trees('elm'), release, provider)

    assert provider.calls == []
    assert store.list_builds() == [built]


def test_a_build_passes_the_texts_of_64_records_in_one_call(tmp_path: Path) -> None:
    store = LocalIndex(tmp_path, profile=SourceProfile('plants.sqlite3'))
    provider = OtherModel('v3')
    records = [
        SourceRecord(key=f'K{number:03}', fields=(('name', f'oak {number}'), ('synonym', f'fir {number}')), payload={})
        for number in range(65)
    ]

    _ = store.build(records, SourceRelease(SOURCE, '1'), provider)

    assert [len(call) for call in provider.calls] == [128, 2]


def test_embed_query_returns_by_default_what_embed_returns_for_that_one_text() -> None:
    provider = OtherModel('v3')

    assert list(provider.embed_query('an oak')) == [1.0, 0.0, 0.0]
    assert provider.calls == [['an oak']]


class InstructedModel(OtherModel):
    """A model with a query instruction: only ``embed_query`` knows that 'chene' asks for an oak."""

    def __init__(self) -> None:
        super().__init__('v3')
        self.queries: list[str] = []
        self.query_vector: list[float] | None = None

    @override
    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [float(text == 'chene'), 0.0, 0.0] if self.query_vector is None else self.query_vector


type Query = Callable[[LocalIndex, InstructedModel, str, Path], str]


def first_by_evaluate_retrieval(store: LocalIndex, provider: InstructedModel, build: str, work: Path) -> str:
    options = EvaluationOptions(('vector', 'hybrid'), build_id=build)
    results = evaluate_retrieval(store, provider, [GoldQuery('chene', ('OAK',))], options=options)
    [first] = {result.per_query[0].ranked_codes[0] for result in results}
    return first


def first_by_evaluate_build(store: LocalIndex, provider: InstructedModel, build: str, work: Path) -> str:
    judged = calibration(work / 'set.json', 'v3', query='chene')
    report = evaluate_build(store, provider, judged, build).evaluation_report
    assert report is not None
    results = cast('list[dict[str, Any]]', report['results'])
    [first] = {result['per_query'][0]['ranked_codes'][0] for result in results if result['mode'] != 'bm25'}
    return first


QUERIES: dict[str, Query] = {
    'search': lambda store, provider, build, work: store.search('chene', provider, 1, 'vector')[0].record.key,
    'search_page': lambda store, provider, build, work: (
        store.search_page(PageQuery('chene', 1, 'hybrid'), provider)[0][0].record.key
    ),
    'search_build': lambda store, provider, build, work: (
        store.search_build(build, 'chene', provider, 1, 'vector')[0][0].record.key
    ),
    'evaluate_retrieval': first_by_evaluate_retrieval,
    'evaluate_build': first_by_evaluate_build,
}


def serving(directory: Path, provider: InstructedModel) -> tuple[LocalIndex, str]:
    """A store that serves an evaluable build, with the calls of building it forgotten."""
    store = LocalIndex(directory, profile=SourceProfile('plants.sqlite3'))
    build = store.upsert_records(trees('oak', 'fir', 'elm'), SourceRelease(SOURCE, '1'), provider).build_id
    provider.calls.clear()
    return store, build


@pytest.mark.parametrize('operation', QUERIES)
def test_every_query_is_embedded_by_embed_query_and_ranks_by_its_vector(tmp_path: Path, operation: str) -> None:
    provider = InstructedModel()
    store, build = serving(tmp_path / 'store', provider)

    first = QUERIES[operation](store, provider, build, tmp_path)

    # Without the instruction every record scores the same and ELM, the lowest key, comes first.
    assert first == 'OAK'
    assert set(provider.queries) == {'chene'}
    assert provider.calls == []


def test_record_texts_are_embedded_by_embed_and_never_by_embed_query(tmp_path: Path) -> None:
    store = LocalIndex(tmp_path, profile=SourceProfile('plants.sqlite3'))
    provider = InstructedModel()
    release = SourceRelease(SOURCE, '1')

    built = store.build(trees('oak', 'fir'), release, provider, build_kind='sample')
    _ = store.rebuild(built.build_id, provider)
    _ = store.upsert_records(trees('elm'), release, provider)

    assert [sorted(call) for call in provider.calls] == [['fir', 'oak'], ['fir', 'oak'], ['elm']]
    assert provider.queries == []


def test_a_bm25_search_embeds_nothing(tmp_path: Path) -> None:
    provider = InstructedModel()
    store, _ = serving(tmp_path, provider)

    assert [hit.record.key for hit in store.search('oak', provider, 1, 'bm25')] == ['OAK']
    assert (provider.queries, provider.calls) == ([], [])


@pytest.mark.parametrize(
    ('vector', 'message'),
    [
        ([1.0], 'Query embedding dimensions do not match the active index'),
        ([float('nan'), 0.0, 0.0], 'The query embedding contains non-finite values'),
        ([float('inf'), 0.0, 0.0], 'The query embedding contains non-finite values'),
    ],
    ids=['width', 'nan', 'inf'],
)
def test_an_unusable_vector_from_embed_query_is_refused(tmp_path: Path, vector: list[float], message: str) -> None:
    provider = InstructedModel()
    store, _ = serving(tmp_path, provider)
    provider.query_vector = vector

    with pytest.raises(IndexCompatibilityError, match=f'^{message}$'):
        _ = store.search('chene', provider, mode='vector')
