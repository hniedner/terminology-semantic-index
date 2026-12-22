"""Offline contracts for embedding providers, the caller's and the hashing one, and for vector storage."""

from array import array
from collections.abc import Iterable
from collections.abc import Sequence
import json
import struct
from typing import TYPE_CHECKING
from typing import cast
from typing import override

import numpy as np
import pytest

from terminology_semantic_index.embeddings import EmbeddingProvider
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.evaluation import evaluate_build
from terminology_semantic_index.evaluation_sets import EvaluationSet
from terminology_semantic_index.evaluation_sets import load_set
from terminology_semantic_index.index import LocalIndex
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.sources import SourceProfile
from terminology_semantic_index.storage import vector_bytes

if TYPE_CHECKING:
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


def calibration(path: Path, revision: str) -> EvaluationSet:
    floor = {'hit_at_5': 1.0, 'mrr_at_10': 1.0}
    stated = {
        'version': 'plants-1-other-model',
        'queries': [{'query': 'oak tree', 'category': 'common name', 'expected_codes': ['OAK']}],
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
