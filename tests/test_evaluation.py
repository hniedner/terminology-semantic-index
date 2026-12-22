"""Outside-in retrieval evaluation and candidate report contracts."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Sequence
from contextlib import AbstractContextManager
from contextlib import closing
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
from datetime import timedelta
import gzip
import json
from pathlib import Path
import sqlite3
from typing import TypedDict
from typing import cast
from typing import override
from unittest.mock import patch

import pytest

from terminology_semantic_index.embeddings import EmbeddingProvider
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.evaluation import EvaluationOptions
from terminology_semantic_index.evaluation import evaluate_build
from terminology_semantic_index.evaluation import evaluate_retrieval
from terminology_semantic_index.evaluation_sets import EvaluationSet
from terminology_semantic_index.evaluation_sets import GoldQuery
from terminology_semantic_index.evaluation_sets import MetricFloor
from terminology_semantic_index.evaluation_sets import load_set
from terminology_semantic_index.index import LocalIndex
from terminology_semantic_index.records import Concept
from terminology_semantic_index.records import IndexManifest

FIXTURES = Path(__file__).parent / 'fixtures' / 'evaluation'
RELEASE = '26.09d'


class _Witness(TypedDict):
    records: list[dict[str, object]]
    vectors: dict[str, list[float]]
    report: dict[str, object]


class RecordedProvider(EmbeddingProvider):
    def __init__(self, vectors: dict[str, list[float]], *, name: str, model: str, revision: str | None = None) -> None:
        self.name = name
        self.model = model
        self.revision = revision
        self._vectors = vectors

    @override
    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        return [self._vectors[text] for text in texts]


class ObservedProvider(HashingEmbeddingProvider):
    def __init__(self) -> None:
        super().__init__()
        self.texts: list[str] = []

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        batch = list(texts)
        self.texts += batch
        return super().embed(batch)


def concept(code: str, name: str) -> Concept:
    return Concept(code, name, 'NCIt', 'ncit', RELEASE, None, '2026-10-02T00:00:00Z', 'active_cache')


def report_for(manifest: IndexManifest) -> dict[str, object]:
    assert manifest.evaluation_report is not None
    return manifest.evaluation_report


def dataset() -> EvaluationSet:
    floor = MetricFloor(1, 0.95)
    return EvaluationSet(
        'fixture-v1', (GoldQuery('alpha', ('C1',)),), floor, floor, 'hashing', 'hashing-128', 128, RELEASE, True
    )


def production(store: LocalIndex, provider: EmbeddingProvider) -> IndexManifest:
    return store.build([concept('C1', 'alpha'), concept('C2', 'beta')], None, provider, build_kind='production')


def test_recorded_candidate_matches_donor_report_and_activation(tmp_path: Path) -> None:
    # PRD-P5: recorded vectors reproduce the complete offline candidate evaluation and gate.
    witness = cast('_Witness', json.loads(gzip.decompress((FIXTURES / 'recorded-sample.json.gz').read_bytes())))
    records = [Concept.from_json(json.dumps(row)) for row in witness['records']]
    judgments = load_set(FIXTURES / 'test-only-v1.json')
    provider = RecordedProvider(witness['vectors'], name='hashing', model='hashing-128', revision='hashing-v1')
    store = LocalIndex(tmp_path)
    previous = store.upsert_concepts(records[:1], None, provider)
    candidate = store.build(records, None, provider, build_kind='production')
    with pytest.raises(IndexEvaluationError, match='passing evaluation'):
        _ = store.activate(candidate.build_id)

    evaluated = evaluate_build(store, provider, judgments, candidate.build_id)
    actual = report_for(evaluated)
    expected = witness['report'] | {'build_id': candidate.build_id, 'evaluated_at': actual['evaluated_at']}
    assert actual == expected and not evaluated.active
    assert datetime.fromisoformat(str(actual['evaluated_at'])).utcoffset() == timedelta(0)
    reopened = LocalIndex(tmp_path)
    assert reopened.verify_active(provider) == previous
    assert reopened.activate(candidate.build_id).evaluation_report == actual
    assert reopened.activate(previous.build_id) == previous


def test_metrics_use_the_first_relevant_rank_and_count_misses(tmp_path: Path) -> None:
    # Equal ranks are ordered by code; the sixth hit is just outside Hit@5 and the requested page.
    store = LocalIndex(tmp_path)
    provider = HashingEmbeddingProvider()
    _ = store.upsert_concepts([concept(f'C{i}', 'same') for i in range(1, 7)], None, provider)
    queries = [GoldQuery('same', ('C5', 'C2')), GoldQuery('same', ('C5',)), GoldQuery('same', ('C6',))]
    [hit] = evaluate_retrieval(store, provider, queries, options=EvaluationOptions(('bm25',), 5))
    assert [query.ranked_codes for query in hit.per_query] == [('C1', 'C2', 'C3', 'C4', 'C5')] * 3
    assert [query.first_expected_rank for query in hit.per_query] == [2, 5, None]
    assert (hit.query_count, hit.hit_at_1, hit.hit_at_5, hit.mean_reciprocal_rank) == (3, 0.0, 2 / 3, 0.7 / 3)


def test_padded_judgment_is_searched_stripped_and_reported_as_written(tmp_path: Path) -> None:
    store = LocalIndex(tmp_path)
    provider = ObservedProvider()
    _ = store.upsert_concepts([concept('C1', 'alpha beta')], None, provider)
    provider.texts.clear()
    judgment = GoldQuery(' \talpha  beta\n', ('C1',))

    results = evaluate_retrieval(store, provider, [judgment], options=EvaluationOptions(('vector', 'hybrid')))

    assert set(provider.texts) == {'alpha  beta'}
    reported = [(row.query, row.category) for result in results for row in result.per_query]
    assert reported == [(' \talpha  beta\n', 'furnished')] * 2


@pytest.mark.parametrize(
    ('queries', 'modes', 'limit', 'message'),
    [
        ([], ('bm25',), 10, 'queries must be nonempty'),
        ([GoldQuery('name', ('C1',))], (), 10, 'modes must be nonempty'),
        ([GoldQuery('name', ('C1',))], ('bm25',), 4, 'at least five'),
        ([GoldQuery('name', ('C1',))], ('bm25',), True, 'at least five'),
        ([GoldQuery('name', ('C1',))], ('bm25',), 5.0, 'at least five'),
        ([GoldQuery('name', ('C1',))], ('bm25',), 1001, 'between 1 and 1000'),
        ([GoldQuery('  ', ('C1',))], ('bm25',), 10, 'query must not be blank'),
        ([GoldQuery('name', ('C1',))], ('unknown',), 10, 'mode must be one of'),
    ],
    ids=[
        'no-queries',
        'no-modes',
        'short-page',
        'boolean-limit',
        'float-limit',
        'oversize-page',
        'blank-query',
        'unknown-mode',
    ],
)
def test_invalid_evaluation_requests_raise_before_search(
    tmp_path: Path, queries: list[GoldQuery], modes: tuple[str, ...], limit: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        options = EvaluationOptions(modes, cast('int', limit))
        _ = evaluate_retrieval(LocalIndex(tmp_path), HashingEmbeddingProvider(), queries, options=options)


def test_default_judgments_work_at_the_index_limit_without_embedding_the_query(tmp_path: Path) -> None:
    # The supplied vectors cover the indexed fields only; the base evaluator needs no query vector for BM25.
    store = LocalIndex(tmp_path)
    provider = RecordedProvider({'Neoplasm': [1.0, 0.0]}, name='fixture', model='recorded')
    _ = store.upsert_concepts([concept('C3262', 'Neoplasm')], None, provider)
    [result] = evaluate_retrieval(store, provider, options=EvaluationOptions(('BM25',), 1000))
    assert (result.mode, result.limit, result.query_count) == ('BM25', 1000, 12)
    exact = [query for query in result.per_query if query.query.lower() == 'neoplasm']
    assert len(exact) == 1 and exact[0].ranked_codes == ('C3262',)


@pytest.mark.parametrize('iterator_input', [False, True], ids=['list', 'iterator'])
def test_evaluation_options_keep_their_ordered_modes_across_uses(tmp_path: Path, iterator_input: bool) -> None:
    store = LocalIndex(tmp_path)
    provider = HashingEmbeddingProvider()
    _ = store.upsert_concepts([concept('C1', 'alpha')], None, provider)
    modes = ['BM25', 'bm25']
    options = EvaluationOptions(iter(modes) if iterator_input else modes)
    queries = [GoldQuery('alpha', ('C1',))]

    first = evaluate_retrieval(store, provider, queries, options=options)
    modes.append('vector')
    second = evaluate_retrieval(store, provider, queries, options=options)
    assert [result.mode for result in first] == ['BM25', 'bm25']
    assert second == first


@pytest.mark.parametrize('field', ['release', 'embedding_provider', 'embedding_model', 'embedding_dimensions'])
def test_calibration_identity_mismatch_never_commits_a_report(tmp_path: Path, field: str) -> None:
    store = LocalIndex(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = production(store, provider)
    mismatches = {
        'release': replace(dataset(), release='different'),
        'embedding_provider': replace(dataset(), embedding_provider='different'),
        'embedding_model': replace(dataset(), embedding_model='different'),
        'embedding_dimensions': replace(dataset(), embedding_dimensions=768),
    }
    with pytest.raises(IndexEvaluationError, match='calibration does not match'):
        _ = evaluate_build(store, provider, mismatches[field], candidate.build_id)
    assert store.list_builds() == [candidate]


@pytest.mark.parametrize(
    ('code', 'expected_mrr', 'floors', 'passed'),
    [
        ('C1', (0.5, 1.0), (1.0, 1.0), False),
        ('C2', (1.0, 0.5), (1.0, 1.0), False),
        ('C2', (1.0, 0.5), (1.0, 0.5), True),
    ],
    ids=['vector-fails', 'hybrid-fails', 'mode-specific-floors-pass'],
)
def test_each_mode_uses_its_own_floor_and_score_reports_the_weaker_mode(
    tmp_path: Path,
    code: str,
    expected_mrr: tuple[float, float],
    floors: tuple[float, float],
    passed: bool,
) -> None:
    vector_mrr, hybrid_mrr = expected_mrr
    vector_floor, hybrid_floor = floors
    store = LocalIndex(tmp_path)
    provider = RecordedProvider(
        {'query filler': [1.0, 0.0], 'target': [0.0, 1.0], 'query': [0.0, 1.0]}, name='fixture', model='orthogonal'
    )
    candidate = store.build(
        [concept('C1', 'query filler'), concept('C2', 'target')], None, provider, build_kind='production'
    )
    selected = EvaluationSet(
        'orthogonal-v1',
        (GoldQuery('query', (code,)),),
        MetricFloor(1, vector_floor),
        MetricFloor(1, hybrid_floor),
        provider.name,
        provider.model,
        2,
        RELEASE,
        True,
    )
    evaluated = evaluate_build(store, provider, selected, candidate.build_id)
    report = report_for(evaluated)
    modes = cast('list[dict[str, object]]', report['results'])
    assert {row['mode']: row['mean_reciprocal_rank'] for row in modes if row['mode'] != 'bm25'} == {
        'vector': vector_mrr,
        'hybrid': hybrid_mrr,
    }
    assert report['passed'] is passed and evaluated.evaluation_score == min(vector_mrr, hybrid_mrr)
    assert report['thresholds'] == {
        'vector': {'hit_at_5': 1, 'mrr_at_10': vector_floor},
        'hybrid': {'hit_at_5': 1, 'mrr_at_10': hybrid_floor},
    }


def test_hit_at_five_blocks_a_build_even_when_its_reciprocal_rank_passes(tmp_path: Path) -> None:
    store = LocalIndex(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = store.build([concept(f'C{i}', 'same') for i in range(1, 7)], None, provider, build_kind='production')
    selected = replace(
        dataset(), queries=(GoldQuery('same', ('C6',)),), semantic=MetricFloor(1, 0.1), hybrid=MetricFloor(1, 0.1)
    )
    evaluated = evaluate_build(store, provider, selected, candidate.build_id)
    assert evaluated.evaluation_score == 1 / 6
    assert report_for(evaluated)['passed'] is False
    with pytest.raises(IndexEvaluationError, match='passing evaluation'):
        _ = store.activate(candidate.build_id)


def test_missing_alternative_blocks_a_build_even_when_the_first_result_matches(tmp_path: Path) -> None:
    store = LocalIndex(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = production(store, provider)
    selected = replace(
        dataset(),
        queries=(GoldQuery('alpha', ('C1', 'C999', 'C3')), GoldQuery('beta', ('C2', 'C20', 'C100'))),
    )
    evaluated = evaluate_build(store, provider, selected, candidate.build_id)
    report = report_for(evaluated)
    assert evaluated.evaluation_score == 1.0
    assert (report['passed'], report['gold_codes_not_indexed']) == (False, ['C100', 'C20', 'C3', 'C999'])
    with pytest.raises(IndexEvaluationError, match='passing evaluation'):
        _ = store.activate(candidate.build_id)


def test_retention_can_remove_a_candidate_but_evaluation_cannot_resurrect_it(tmp_path: Path) -> None:
    store = LocalIndex(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = production(store, provider)
    successor = store.build([concept('C2', 'beta')], None, provider)
    record = store.record_evaluation

    def activate_before_commit(build_id: str, report: dict[str, object]) -> IndexManifest:
        _ = LocalIndex(tmp_path).activate(successor.build_id)
        return record(build_id, report)

    with (
        patch.object(store, 'record_evaluation', side_effect=activate_before_commit),
        pytest.raises(IndexEvaluationError, match='build is unavailable'),
    ):
        _ = evaluate_build(store, provider, dataset(), candidate.build_id)
    assert store.list_builds() == [replace(successor, active=True)]


@pytest.mark.parametrize(
    ('build_kind', 'expectation', 'recorded'),
    [
        ('production', nullcontext(), True),
        ('sample', nullcontext(), True),
        ('legacy', nullcontext(), True),
        ('unknown', pytest.raises(IndexEvaluationError, match='unknown classification'), False),
    ],
    ids=['production', 'sample', 'legacy', 'unknown'],
)
def test_only_a_recognised_build_classification_can_record_a_report(
    tmp_path: Path, build_kind: str, expectation: AbstractContextManager[object], recorded: bool
) -> None:
    store = LocalIndex(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = production(store, provider)
    with closing(sqlite3.connect(store.db_path)) as db, db:
        _ = db.execute("UPDATE manifests SET payload=json_set(payload,'$.build_kind',?)", (build_kind,))
    with expectation:
        _ = evaluate_build(store, provider, dataset(), candidate.build_id)
    [build] = store.list_builds()
    assert (build.evaluation_report is not None) is recorded
