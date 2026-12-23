"""Outside-in retrieval evaluation and candidate report contracts."""

from __future__ import annotations

from collections.abc import Callable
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
import re
import sqlite3
from typing import TYPE_CHECKING
from typing import TypedDict
from typing import cast
from typing import override
from unittest.mock import patch

import pytest

from stores import ncit_concept
from stores import ncit_index
from stores import supplied
from terminology_semantic_index.embeddings import EmbeddingProvider
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.errors import IndexBuildError
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.errors import NoActiveIndexError
from terminology_semantic_index.evaluation import EvaluationOptions
from terminology_semantic_index.evaluation import evaluate_build
from terminology_semantic_index.evaluation import evaluate_retrieval
from terminology_semantic_index.evaluation_sets import EvaluationSet
from terminology_semantic_index.evaluation_sets import GoldQuery
from terminology_semantic_index.evaluation_sets import MetricFloor
from terminology_semantic_index.evaluation_sets import load_set
from terminology_semantic_index.index import LocalIndex
from terminology_semantic_index.index import evaluation_identity

if TYPE_CHECKING:
    from terminology_semantic_index.ncit import Concept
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


class ActivatingProvider(HashingEmbeddingProvider):
    """Runs the pending action the first time it embeds after the action was set."""

    def __init__(self) -> None:
        super().__init__()
        self.pending: Callable[[], object] | None = None

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        action, self.pending = self.pending, None
        if action is not None:
            _ = action()
        return super().embed(texts)


def concept(code: str, name: str, terminology: str = 'ncit') -> Concept:
    return ncit_concept(code, name, 'NCIt', terminology, RELEASE, None, '2026-10-02T00:00:00Z', 'active_cache')


def report_for(manifest: IndexManifest) -> dict[str, object]:
    assert manifest.evaluation_report is not None
    return manifest.evaluation_report


def unbound_dataset() -> EvaluationSet:
    floor = MetricFloor(1, 0.95)
    return EvaluationSet(
        'fixture-v1',
        (GoldQuery('alpha', ('C1',)),),
        floor,
        floor,
        'hashing',
        'hashing-128',
        128,
        RELEASE,
        False,
        embedding_revision='hashing-v1',
    )


def dataset() -> EvaluationSet:
    return replace(unbound_dataset(), terminology='ncit')


def production(store: LocalIndex, provider: EmbeddingProvider) -> IndexManifest:
    return store.build(*supplied([concept('C1', 'alpha'), concept('C2', 'beta')]), provider, build_kind='production')


def build_fit_for(store: LocalIndex, provider: EmbeddingProvider, test_only: bool) -> IndexManifest:
    """A build of a kind the set may be evaluated on: a test-only set cannot reach a production build."""
    records = supplied([concept('C1', 'alpha'), concept('C2', 'beta')])
    return store.build(*records, provider, build_kind='sample' if test_only else 'production')


def test_recorded_candidate_matches_donor_report_and_activation(tmp_path: Path) -> None:
    # PRD-P5: recorded vectors reproduce the complete offline candidate evaluation and gate.
    witness = cast('_Witness', json.loads(gzip.decompress((FIXTURES / 'recorded-sample.json.gz').read_bytes())))
    records = [ncit_concept(**row) for row in witness['records']]
    loaded = load_set(FIXTURES / 'test-only-v1.json')
    # Both recorded files say test-only, which cannot approve a production build.
    assert loaded.test_only and witness['report']['test_only'] is True
    judgments = replace(loaded, terminology='ncit', embedding_revision='hashing-v1', test_only=False)
    provider = RecordedProvider(witness['vectors'], name='hashing', model='hashing-128', revision='hashing-v1')
    store = ncit_index(tmp_path)
    previous = store.upsert_records(*supplied(records[:1]), provider)
    candidate = store.build(*supplied(records), provider, build_kind='production')
    with pytest.raises(IndexEvaluationError, match='passing evaluation'):
        _ = store.activate(candidate.build_id)

    evaluated = evaluate_build(store, provider, judgments, candidate.build_id)
    actual = report_for(evaluated)
    # Beside the new build and time, two fields differ from the donor's report: the revision the floors were checked
    # against is added, and test_only is False because the set is evaluated here as one that may approve production.
    expected = witness['report'] | {
        'build_id': candidate.build_id,
        'evaluated_at': actual['evaluated_at'],
        'embedding_revision': 'hashing-v1',
        'test_only': False,
    }
    assert actual == expected and not evaluated.active
    assert datetime.fromisoformat(str(actual['evaluated_at'])).utcoffset() == timedelta(0)
    reopened = ncit_index(tmp_path)
    assert reopened.verify_active(provider) == previous
    assert reopened.activate(candidate.build_id).evaluation_report == actual
    assert reopened.activate(previous.build_id) == previous


def test_metrics_use_the_first_relevant_rank_and_count_misses(tmp_path: Path) -> None:
    # Equal ranks are ordered by code; the sixth hit is just outside Hit@5 and the requested page.
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    _ = store.upsert_records(*supplied([concept(f'C{i}', 'alpha beta gamma') for i in range(1, 7)]), provider)
    queries = [GoldQuery('alpha', ('C5', 'C2')), GoldQuery('beta', ('C5',)), GoldQuery('gamma', ('C6',))]
    [hit] = evaluate_retrieval(store, provider, queries, options=EvaluationOptions(('bm25',), 5))
    assert [query.ranked_codes for query in hit.per_query] == [('C1', 'C2', 'C3', 'C4', 'C5')] * 3
    assert [query.first_expected_rank for query in hit.per_query] == [2, 5, None]
    assert (hit.query_count, hit.hit_at_1, hit.hit_at_5, hit.mean_reciprocal_rank) == (3, 0.0, 2 / 3, 0.7 / 3)


def test_padded_judgment_is_searched_stripped_and_reported_as_written(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = ObservedProvider()
    _ = store.upsert_records(*supplied([concept('C1', 'alpha beta')]), provider)
    provider.texts.clear()
    judgment = GoldQuery(' \talpha  beta\n', ('C1',))

    results = evaluate_retrieval(store, provider, [judgment], options=EvaluationOptions(('vector', 'hybrid')))

    assert set(provider.texts) == {'alpha  beta'}
    reported = [(row.query, row.category) for result in results for row in result.per_query]
    assert reported == [(' \talpha  beta\n', 'furnished')] * 2


@pytest.mark.parametrize(
    ('queries', 'modes', 'limit', 'message'),
    [
        ([], ('bm25',), 10, r'^Evaluation queries must be nonempty$'),
        (
            [GoldQuery('name', ('C1',))],
            ('bm25',),
            4,
            r'^Evaluation limit must be an integer of at least five for Hit@5$',
        ),
        (
            [GoldQuery('name', ('C1',))],
            ('bm25',),
            True,
            r'^Evaluation limit must be an integer of at least five for Hit@5$',
        ),
        (
            [GoldQuery('name', ('C1',))],
            ('bm25',),
            5.0,
            r'^Evaluation limit must be an integer of at least five for Hit@5$',
        ),
        ([GoldQuery('name', ('C1',))], ('bm25',), 1001, 'between 1 and 1000'),
    ],
    ids=[
        'no-queries',
        'short-page',
        'boolean-limit',
        'float-limit',
        'oversize-page',
    ],
)
def test_invalid_evaluation_requests_raise_before_search(
    tmp_path: Path, queries: list[GoldQuery], modes: tuple[str, ...], limit: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        options = EvaluationOptions(modes, cast('int', limit))
        _ = evaluate_retrieval(ncit_index(tmp_path), HashingEmbeddingProvider(), queries, options=options)


def test_judgments_work_at_the_index_limit_without_embedding_the_query(tmp_path: Path) -> None:
    # The supplied vectors cover the indexed fields only; the base evaluator needs no query vector for BM25.
    store = ncit_index(tmp_path)
    provider = RecordedProvider({'Neoplasm': [1.0, 0.0]}, name='fixture', model='recorded')
    _ = store.upsert_records(*supplied([concept('C3262', 'Neoplasm')]), provider)
    queries = [GoldQuery('neoplasm', ('C3262',))]
    [result] = evaluate_retrieval(store, provider, queries, options=EvaluationOptions(('BM25',), 1000))
    assert (result.mode, result.limit, result.query_count) == ('BM25', 1000, 1)
    assert result.per_query[0].ranked_codes == ('C3262',)


def test_evaluate_retrieval_has_no_default_judgments(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    _ = store.upsert_records(*supplied([concept('C3262', 'Neoplasm')]), provider)
    untyped = cast('Callable[..., object]', evaluate_retrieval)

    with pytest.raises(TypeError, match='gold_queries'):
        _ = untyped(store, provider)


@pytest.mark.parametrize('iterator_input', [False, True], ids=['list', 'iterator'])
def test_evaluation_options_keep_their_ordered_modes_across_uses(tmp_path: Path, iterator_input: bool) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    _ = store.upsert_records(*supplied([concept('C1', 'alpha')]), provider)
    modes = ['BM25', 'bm25', 'Vector', 'HYBRID']
    options = EvaluationOptions(iter(modes) if iterator_input else modes)
    queries = [GoldQuery('alpha', ('C1',))]

    first = evaluate_retrieval(store, provider, queries, options=options)
    modes.append('vector')
    second = evaluate_retrieval(store, provider, queries, options=options)
    assert [result.mode for result in first] == ['BM25', 'bm25', 'Vector', 'HYBRID']
    assert second == first


@pytest.mark.parametrize(
    ('modes', 'message'),
    [
        ((), 'must be nonempty'),
        ([], 'must be nonempty'),
        ('bm25', r"such as \('bm25',\)"),
        ('hybrid', r"such as \('hybrid',\)"),
        *[
            (modes, 'one of: bm25, vector, hybrid$')
            for modes in (('unknown',), ('bm25', 'unknown'), (' bm25',), (None,))
        ],
    ],
    ids=['empty-tuple', 'empty-list', 'bare-bm25', 'bare-hybrid', 'unknown', 'late-unknown', 'padded', 'nontext'],
)
def test_options_refuse_invalid_modes_at_construction(modes: object, message: str) -> None:
    with pytest.raises(ValueError, match=f'^Evaluation modes? .*{message}'):
        _ = EvaluationOptions(cast('Iterable[str]', modes))


def test_repeated_judgments_are_refused_before_anything_is_embedded(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = ObservedProvider()
    _ = store.upsert_records(*supplied([concept('C1', 'alpha'), concept('C2', 'beta')]), provider)
    provider.texts.clear()
    queries = [GoldQuery('alpha', ('C1',)), GoldQuery('beta', ('C2',)), GoldQuery(' alpha\t', ('C2',))]

    with pytest.raises(ValueError, match='queries must be distinct'):
        _ = evaluate_retrieval(store, provider, queries, options=EvaluationOptions(('vector', 'hybrid')))

    assert provider.texts == []


def test_one_run_scores_the_build_that_was_active_when_it_started(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = ActivatingProvider()
    _ = store.upsert_records(*supplied([concept('C1', 'alpha'), concept('C2', 'beta')]), provider)
    successor = store.build(*supplied([concept('C3', 'alpha'), concept('C4', 'beta')]), provider)
    provider.pending = lambda: ncit_index(tmp_path).activate(successor.build_id)
    queries = [GoldQuery('alpha', ('C1',)), GoldQuery('beta', ('C2',))]

    results = evaluate_retrieval(store, provider, queries)

    assert replace(successor, active=True) in store.list_builds()
    ranked = [(result.mode, row.query, set(row.ranked_codes)) for result in results for row in result.per_query]
    assert [entry for entry in ranked if not entry[2] <= {'C1', 'C2'}] == []
    assert [result.hit_at_1 for result in results] == [1.0, 1.0, 1.0]


def test_a_run_whose_build_is_removed_meanwhile_is_refused(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = ActivatingProvider()
    _ = store.upsert_records(*supplied([concept('C1', 'alpha')]), provider)

    def replace_twice() -> None:
        other = ncit_index(tmp_path)  # activation keeps one predecessor, so the second removes the evaluated build
        for code in ('C2', 'C3'):
            _ = other.activate(other.build(*supplied([concept(code, 'alpha')]), provider).build_id)

    provider.pending = replace_twice
    queries = [GoldQuery('alpha', ('C1',)), GoldQuery('beta', ('C1',))]

    with pytest.raises(IndexEvaluationError, match='build is unavailable'):
        _ = evaluate_retrieval(store, provider, queries, options=EvaluationOptions(('vector',)))


def test_evaluation_without_an_active_build_is_refused_before_embedding(tmp_path: Path) -> None:
    provider = ObservedProvider()
    judgments = [GoldQuery('alpha', ('C1',))]
    with pytest.raises(NoActiveIndexError):
        _ = evaluate_retrieval(ncit_index(tmp_path), provider, judgments, options=EvaluationOptions(('vector',)))
    assert provider.texts == []


@pytest.mark.parametrize('test_only', [True, False], ids=['test-only-sample', 'measured-production'])
@pytest.mark.parametrize('terminology', [None, 'mondo'], ids=['unbound', 'other-terminology'])
def test_a_set_not_bound_to_the_build_terminology_records_nothing(
    tmp_path: Path, terminology: str | None, test_only: bool
) -> None:
    store = ncit_index(tmp_path)
    provider = ObservedProvider()
    candidate = build_fit_for(store, provider, test_only)
    provider.texts.clear()
    selected = replace(unbound_dataset(), test_only=test_only)
    if terminology is not None:
        selected = replace(selected, terminology=terminology)

    message = 'judges mondo, but the build holds ncit' if terminology else 'names no terminology'
    with pytest.raises(IndexEvaluationError, match=f'^Evaluation set fixture-v1 {message}'):
        _ = evaluate_build(store, provider, selected, candidate.build_id)

    assert provider.texts == []
    assert store.list_builds() == [candidate]


def test_a_set_bound_to_another_terminology_evaluates_that_terminology_with_its_own_codes(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = store.build(*supplied([concept('MONDO:0000001', 'alpha', 'mondo')]), provider, build_kind='production')
    selected = replace(unbound_dataset(), queries=(GoldQuery('alpha', ('MONDO:0000001',)),), terminology='mondo')

    evaluated = evaluate_build(store, provider, selected, candidate.build_id)

    assert report_for(evaluated)['passed'] is True


@pytest.mark.parametrize('field', ['release', 'embedding_provider', 'embedding_model', 'embedding_dimensions'])
def test_calibration_identity_mismatch_never_commits_a_report(tmp_path: Path, field: str) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = production(store, provider)
    mismatches = {
        'release': replace(dataset(), release='different'),
        'embedding_provider': replace(dataset(), embedding_provider='different'),
        'embedding_model': replace(dataset(), embedding_model='different'),
        'embedding_dimensions': replace(dataset(), embedding_dimensions=768),
    }
    with pytest.raises(
        IndexEvaluationError,
        match=r'^Evaluation calibration does not match the build provider, model, dimensions or release\. ',
    ):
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
    store = ncit_index(tmp_path)
    provider = RecordedProvider(
        {'query filler': [1.0, 0.0], 'target': [0.0, 1.0], 'query': [0.0, 1.0]},
        name='fixture',
        model='orthogonal',
        revision='orthogonal-v1',
    )
    candidate = store.build(
        *supplied([concept('C1', 'query filler'), concept('C2', 'target')]), provider, build_kind='production'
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
        False,
        terminology='ncit',
        embedding_revision='orthogonal-v1',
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
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = store.build(
        *supplied([concept(f'C{i}', 'same') for i in range(1, 7)]), provider, build_kind='production'
    )
    selected = replace(
        dataset(), queries=(GoldQuery('same', ('C6',)),), semantic=MetricFloor(1, 0.1), hybrid=MetricFloor(1, 0.1)
    )
    evaluated = evaluate_build(store, provider, selected, candidate.build_id)
    assert evaluated.evaluation_score == 1 / 6
    assert report_for(evaluated)['passed'] is False
    with pytest.raises(IndexEvaluationError, match='passing evaluation'):
        _ = store.activate(candidate.build_id)


def test_missing_alternative_blocks_a_build_even_when_the_first_result_matches(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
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
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = production(store, provider)
    successor = store.build(*supplied([concept('C2', 'beta')]), provider)
    record = store.record_evaluation

    def activate_before_commit(build_id: str, report: dict[str, object]) -> IndexManifest:
        _ = ncit_index(tmp_path).activate(successor.build_id)
        return record(build_id, report)

    with (
        patch.object(store, 'record_evaluation', side_effect=activate_before_commit),
        pytest.raises(IndexEvaluationError, match='build is unavailable'),
    ):
        _ = evaluate_build(store, provider, dataset(), candidate.build_id)
    assert store.list_builds() == [replace(successor, active=True)]


@pytest.mark.parametrize(
    ('build_kind', 'test_only', 'expectation', 'recorded'),
    [
        ('production', False, nullcontext(), True),
        ('sample', True, nullcontext(), True),
        ('legacy', True, nullcontext(), True),
        ('unknown', True, pytest.raises(IndexEvaluationError, match='unknown classification'), False),
    ],
    ids=['production', 'sample', 'legacy', 'unknown'],
)
def test_only_a_recognised_build_classification_can_record_a_report(
    tmp_path: Path, build_kind: str, test_only: bool, expectation: AbstractContextManager[object], recorded: bool
) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = production(store, provider)
    with closing(sqlite3.connect(store.db_path)) as db, db:
        _ = db.execute("UPDATE manifests SET payload=json_set(payload,'$.build_kind',?)", (build_kind,))
    with expectation:
        _ = evaluate_build(store, provider, replace(dataset(), test_only=test_only), candidate.build_id)
    [build] = store.list_builds()
    assert (build.evaluation_report is not None) is recorded
    if recorded:
        assert report_for(build)['test_only'] is test_only


@pytest.mark.parametrize('admitted', [False, True], ids=['never-evaluated', 'active-with-a-report'])
def test_a_test_only_set_cannot_approve_a_production_build(tmp_path: Path, admitted: bool) -> None:
    store = ncit_index(tmp_path)
    provider = ObservedProvider()
    candidate = production(store, provider)
    if admitted:
        _ = evaluate_build(store, provider, dataset(), candidate.build_id)
        _ = store.activate(candidate.build_id)
    before = store.list_builds()
    provider.texts.clear()
    selected = replace(dataset(), version='engineering-v9', test_only=True)
    message = (
        f'Evaluation set engineering-v9 is for tests only and cannot approve production build {candidate.build_id}'
    )

    with pytest.raises(IndexEvaluationError, match=f'^{re.escape(message)}$'):
        _ = evaluate_build(store, provider, selected, candidate.build_id)

    assert provider.texts == []
    assert store.list_builds() == before


@pytest.mark.parametrize('test_only', [True, False], ids=['test-only-sample', 'measured-production'])
@pytest.mark.parametrize(
    ('built_with', 'measured_with', 'message'),
    [
        ('hashing-v1', None, 'names no embedding revision$'),
        (None, 'hashing-v1', r'measured with embedding revision hashing-v1, but .* unknown revision; rebuild it'),
        (None, None, 'names no embedding revision$'),
        ('hashing-v1', 'hashing-v0', r'measured with embedding revision hashing-v0, but .* with hashing-v1\.'),
    ],
    ids=['set-without-revision', 'build-without-revision', 'neither-has-one', 'different-revision'],
)
def test_floors_measured_on_another_or_unknown_revision_record_nothing(
    tmp_path: Path, built_with: str | None, measured_with: str | None, message: str, test_only: bool
) -> None:
    store = ncit_index(tmp_path)
    provider = ObservedProvider()
    provider.revision = built_with
    candidate = build_fit_for(store, provider, test_only)
    provider.texts.clear()
    selected = replace(dataset(), embedding_revision=measured_with, test_only=test_only)

    with pytest.raises(IndexEvaluationError, match=message):
        _ = evaluate_build(store, provider, selected, candidate.build_id)

    assert provider.texts == []
    assert store.list_builds() == [candidate]


def regressed_dataset(version: str = 'fixture-v2') -> EvaluationSet:
    """Fails on the two-concept production build: one code is missing and the other ranks second."""
    return replace(dataset(), version=version, queries=(GoldQuery('alpha', ('C2', 'C999')),))


def admission(manifest: IndexManifest) -> object:
    return manifest.to_dict().get('admission_report')


def stored(store: LocalIndex, build_id: str) -> IndexManifest:
    [build] = [build for build in ncit_index(store.data_dir).list_builds() if build.build_id == build_id]
    return build


def evaluated_candidate(store: LocalIndex, provider: EmbeddingProvider) -> IndexManifest:
    return evaluate_build(store, provider, dataset(), production(store, provider).build_id)


def activate_successor(store: LocalIndex, provider: EmbeddingProvider) -> None:
    _ = store.activate(store.build(*supplied([concept('C3', 'gamma')]), provider).build_id)


def rewrite_payload(store: LocalIndex, build_id: str, expression: str, *values: str) -> None:
    """Put a stored manifest into a state the public API of this version does not write."""
    with closing(sqlite3.connect(store.db_path)) as db, db:
        _ = db.execute(f'UPDATE manifests SET payload={expression} WHERE build_id=?', (*values, build_id))  # noqa: S608


def forget_admission(store: LocalIndex, build_id: str) -> None:
    """A manifest written before admission evidence existed."""
    rewrite_payload(store, build_id, "json_remove(payload, '$.admission_report')")


def test_activation_keeps_the_report_the_build_was_admitted_on(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = evaluated_candidate(store, provider)
    admitted_on = report_for(candidate)

    assert admission(store.activate(candidate.build_id)) == admitted_on
    assert admission(stored(store, candidate.build_id)) == admitted_on

    later = evaluate_build(store, provider, replace(dataset(), version='fixture-v2'), candidate.build_id)
    assert report_for(later)['passed'] is True and report_for(later) != admitted_on
    assert admission(store.activate(candidate.build_id)) == admitted_on
    activate_successor(store, provider)
    assert admission(store.activate(candidate.build_id)) == admitted_on
    assert admission(stored(store, candidate.build_id)) == admitted_on


@pytest.mark.parametrize('build_kind', ['sample', 'legacy'])
def test_a_build_that_needs_no_evaluation_gets_no_admission_report(tmp_path: Path, build_kind: str) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = production(store, provider)
    rewrite_payload(store, candidate.build_id, "json_set(payload, '$.build_kind', ?)", build_kind)
    _ = evaluate_build(store, provider, dataset(), candidate.build_id)

    assert admission(store.activate(candidate.build_id)) is None
    assert admission(stored(store, candidate.build_id)) is None


def test_a_failed_reevaluation_replaces_the_latest_report_but_not_the_admission_report(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = evaluated_candidate(store, provider)
    admitted_on = report_for(store.activate(candidate.build_id))

    returned = evaluate_build(store, provider, regressed_dataset(), candidate.build_id)

    latest = report_for(returned)
    assert (latest['passed'], latest['evaluation_version']) == (False, 'fixture-v2')
    assert (returned.evaluation_version, returned.evaluation_score) == ('fixture-v2', 0.5)
    assert admission(returned) == admitted_on
    assert stored(store, candidate.build_id) == returned


def test_an_activated_build_stays_a_rollback_target_after_a_failed_reevaluation(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = evaluated_candidate(store, provider)
    admitted_on = report_for(store.activate(candidate.build_id))
    failed = report_for(evaluate_build(store, provider, regressed_dataset(), candidate.build_id))

    assert store.activate(candidate.build_id).active
    activate_successor(store, provider)
    rolled_back = store.activate(candidate.build_id)

    assert store.verify_active(provider).build_id == candidate.build_id
    assert (rolled_back.evaluation_report, admission(rolled_back)) == (failed, admitted_on)


@pytest.mark.parametrize(
    ('changes', 'expectation'),
    [
        pytest.param({}, nullcontext(), id='valid'),
        *[
            pytest.param(changes, pytest.raises(IndexEvaluationError, match='passing evaluation'), id=name)
            for name, changes in [
                ('failed', {'passed': False}),
                ('passed-is-not-true', {'passed': 1}),
                ('no-version', {'evaluation_version': None}),
                ('empty-version', {'evaluation_version': ''}),
                ('another-build', {'build_id': 'another'}),
                ('another-release', {'release': 'another'}),
                ('another-provider', {'embedding_provider': 'another'}),
                ('another-model', {'embedding_model': 'another'}),
                ('other-dimensions', {'embedding_dimensions': 64}),
                ('other-concept-count', {'concept_count': 3}),
            ]
        ],
    ],
)
def test_only_a_valid_admission_report_outlasts_a_failed_latest_report(
    tmp_path: Path, changes: dict[str, object], expectation: AbstractContextManager[object]
) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = evaluate_build(store, provider, regressed_dataset(), production(store, provider).build_id)
    evidence = evaluation_identity(candidate) | {'evaluation_version': 'admitted-v1', 'passed': True} | changes
    rewrite_payload(store, candidate.build_id, "json_set(payload, '$.admission_report', json(?))", json.dumps(evidence))

    with expectation:
        assert store.activate(candidate.build_id).active


def test_a_build_never_activated_is_blocked_by_a_failed_reevaluation(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = evaluated_candidate(store, provider)
    assert admission(candidate) is None

    failed = evaluate_build(store, provider, regressed_dataset(), candidate.build_id)

    assert admission(failed) is None
    with pytest.raises(IndexEvaluationError, match='passing evaluation'):
        _ = store.activate(candidate.build_id)


def test_reevaluating_the_active_build_of_an_older_store_keeps_its_passing_report(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = evaluated_candidate(store, provider)
    admitted_on = report_for(store.activate(candidate.build_id))
    forget_admission(store, candidate.build_id)

    first = evaluate_build(store, provider, regressed_dataset(), candidate.build_id)
    second = evaluate_build(store, provider, regressed_dataset('fixture-v3'), candidate.build_id)

    assert [admission(first), admission(second)] == [admitted_on, admitted_on]
    activate_successor(store, provider)
    assert store.activate(candidate.build_id).active


def test_replacing_the_active_build_of_an_older_store_keeps_its_passing_report(tmp_path: Path) -> None:
    events: list[tuple[str, dict[str, object]]] = []
    store = ncit_index(tmp_path, on_event=lambda name, details: events.append((name, details)))
    provider = HashingEmbeddingProvider()
    candidate = evaluated_candidate(store, provider)
    admitted_on = report_for(store.activate(candidate.build_id))
    forget_admission(store, candidate.build_id)
    activate_successor(store, provider)

    assert admission(stored(store, candidate.build_id)) == admitted_on
    _ = evaluate_build(store, provider, regressed_dataset(), candidate.build_id)
    assert len(regressions(events)) == 1
    assert store.activate(candidate.build_id).active


def test_activating_the_active_build_of_an_older_store_keeps_its_passing_report(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = evaluated_candidate(store, provider)
    admitted_on = report_for(store.activate(candidate.build_id))
    forget_admission(store, candidate.build_id)

    assert admission(store.activate(candidate.build_id)) == admitted_on
    assert admission(stored(store, candidate.build_id)) == admitted_on


@pytest.mark.parametrize('older', ['inactive', 'sample', 'legacy', 'latest-report-failed'])
def test_an_older_store_gains_admission_evidence_only_for_an_active_passing_production_build(
    tmp_path: Path, older: str
) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = evaluated_candidate(store, provider)
    _ = store.activate(candidate.build_id)
    if older == 'inactive':
        activate_successor(store, provider)
    forget_admission(store, candidate.build_id)
    if older == 'latest-report-failed':
        rewrite_payload(store, candidate.build_id, "json_set(payload, '$.evaluation_report.passed', json('false'))")
    elif older != 'inactive':
        rewrite_payload(store, candidate.build_id, "json_set(payload, '$.build_kind', ?)", older)

    recorded = evaluate_build(store, provider, regressed_dataset(), candidate.build_id)

    assert admission(recorded) is None
    assert admission(stored(store, candidate.build_id)) is None


def test_a_failed_write_never_loses_the_passing_report_of_an_older_store(tmp_path: Path) -> None:
    events: list[str] = []
    store = ncit_index(tmp_path, on_event=lambda name, _: events.append(name))
    provider = HashingEmbeddingProvider()
    candidate = evaluated_candidate(store, provider)
    admitted_on = report_for(store.activate(candidate.build_id))
    forget_admission(store, candidate.build_id)
    before = stored(store, candidate.build_id)
    with closing(sqlite3.connect(store.db_path)) as db, db:
        # The write that would keep the passing report fails; the report it replaces must then survive.
        _ = db.execute(
            'CREATE TRIGGER refuse_admission BEFORE UPDATE ON manifests '
            "WHEN json_extract(NEW.payload, '$.admission_report') IS NOT NULL "
            "BEGIN SELECT RAISE(ABORT, 'injected write failure'); END"
        )
    events.clear()

    with pytest.raises(sqlite3.IntegrityError, match='injected write failure'):
        _ = evaluate_build(store, provider, regressed_dataset(), candidate.build_id)

    assert stored(store, candidate.build_id) == before
    assert report_for(before) == admitted_on
    assert events == []


def regressions(events: list[tuple[str, dict[str, object]]]) -> list[dict[str, object]]:
    return [details for name, details in events if name == 'index_evaluation_regressed']


@pytest.mark.parametrize('older_store', [False, True], ids=['admitted-now', 'admitted-before'])
def test_each_failed_report_on_an_admitted_build_is_announced(tmp_path: Path, older_store: bool) -> None:
    events: list[tuple[str, dict[str, object]]] = []
    store = ncit_index(tmp_path, on_event=lambda name, details: events.append((name, details)))
    provider = HashingEmbeddingProvider()
    candidate = evaluated_candidate(store, provider)
    _ = store.activate(candidate.build_id)
    if older_store:
        forget_admission(store, candidate.build_id)

    _ = evaluate_build(store, provider, dataset(), candidate.build_id)
    assert regressions(events) == []
    _ = evaluate_build(store, provider, regressed_dataset(), candidate.build_id)
    activate_successor(store, provider)
    _ = evaluate_build(store, provider, regressed_dataset('fixture-v3'), candidate.build_id)

    assert regressions(events) == [
        {'build_id': candidate.build_id, 'evaluation_version': version} for version in ('fixture-v2', 'fixture-v3')
    ]


def test_a_regression_is_announced_after_its_report_is_stored(tmp_path: Path) -> None:
    seen: list[object] = []

    def look(name: str, details: dict[str, object]) -> None:
        if name == 'index_evaluation_regressed':
            [build] = ncit_index(tmp_path).list_builds()
            seen.append((build.build_id == details['build_id'], report_for(build)['evaluation_version']))

    store = ncit_index(tmp_path, on_event=look)
    provider = HashingEmbeddingProvider()
    candidate = evaluated_candidate(store, provider)
    _ = store.activate(candidate.build_id)
    _ = evaluate_build(store, provider, regressed_dataset(), candidate.build_id)

    assert seen == [(True, 'fixture-v2')]


def test_a_report_that_states_another_revision_than_the_build_is_not_recorded(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    evaluated = evaluated_candidate(store, provider)

    with pytest.raises(IndexBuildError, match='Evaluation identity does not match'):
        _ = store.record_evaluation(evaluated.build_id, report_for(evaluated) | {'embedding_revision': 'hashing-v0'})

    assert store.list_builds() == [evaluated]


@pytest.mark.parametrize('build_kind', ['production', 'sample', 'legacy'])
def test_a_failed_report_without_admission_evidence_is_not_announced(tmp_path: Path, build_kind: str) -> None:
    events: list[tuple[str, dict[str, object]]] = []
    store = ncit_index(tmp_path, on_event=lambda name, details: events.append((name, details)))
    provider = HashingEmbeddingProvider()
    candidate = evaluated_candidate(store, provider)
    if build_kind != 'production':
        rewrite_payload(store, candidate.build_id, "json_set(payload, '$.build_kind', ?)", build_kind)
        _ = store.activate(candidate.build_id)

    _ = evaluate_build(store, provider, regressed_dataset(), candidate.build_id)

    assert regressions(events) == []


def test_reports_stored_before_revisions_were_recorded_still_admit_activation_and_rollback(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = production(store, provider)
    # Spelled out rather than taken from evaluation_identity: this is what an older version wrote.
    older = {
        'build_id': candidate.build_id,
        'release': RELEASE,
        'embedding_provider': 'hashing',
        'embedding_model': 'hashing-128',
        'embedding_dimensions': 128,
        'concept_count': 2,
        'evaluation_version': 'fixture-v1',
        'evaluation_score': 1.0,
        'passed': True,
    }
    rewrite_payload(
        store,
        candidate.build_id,
        "json_set(payload, '$.evaluation_report', json(?), '$.evaluation_version', 'fixture-v1')",
        json.dumps(older),
    )

    assert store.activate(candidate.build_id).active
    activate_successor(store, provider)
    assert store.activate(candidate.build_id).active


def test_a_stored_test_only_report_still_admits_activation_and_rollback(tmp_path: Path) -> None:
    # An earlier version let a test-only set approve a production build; the refusal applies to new evaluations only.
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = evaluated_candidate(store, provider)
    rewrite_payload(store, candidate.build_id, "json_set(payload, '$.evaluation_report.test_only', json('true'))")
    assert report_for(stored(store, candidate.build_id))['test_only'] is True

    assert store.activate(candidate.build_id).active
    assert ncit_index(tmp_path).verify_active(provider).build_id == candidate.build_id
    activate_successor(store, provider)
    rolled_back = store.activate(candidate.build_id)

    assert rolled_back.active
    assert report_for(rolled_back)['test_only'] is True
    assert cast('dict[str, object]', admission(rolled_back))['test_only'] is True


def test_a_rebuild_starts_without_any_evaluation_evidence(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    candidate = evaluated_candidate(store, provider)
    _ = store.activate(candidate.build_id)

    rebuilt = store.rebuild(candidate.build_id, provider)

    assert (rebuilt.evaluation_report, admission(rebuilt)) == (None, None)
    assert (rebuilt.evaluation_version, rebuilt.evaluation_score) == (None, None)
    with pytest.raises(IndexEvaluationError, match='passing evaluation'):
        _ = store.activate(rebuilt.build_id)
