"""Offline retrieval evaluation with caller-supplied embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .errors import IndexEvaluationError
from .evaluation_sets import GoldQuery
from .evaluation_sets import require_distinct
from .index import PageQuery
from .index import evaluation_identity
from .index import evaluation_next_step
from .records import utc_now_iso
from .scoring import SEARCH_MODES

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .embeddings import EmbeddingProvider
    from .evaluation_sets import EvaluationSet
    from .evaluation_sets import MetricFloor
    from .index import LocalIndex
    from .records import IndexManifest
    from .records import SearchHit

__all__ = ['EvaluationOptions', 'EvaluationResult', 'GoldQuery', 'QueryResult', 'evaluate_build', 'evaluate_retrieval']

_HIT_CUTOFF = 5
# Bounds the ranking work of each query; callers can set a smaller bound.
_MAX_EVALUATION_LIMIT = 1000


@dataclass(frozen=True, slots=True)
class EvaluationOptions:
    """Select modes and depth for the active snapshot or one completed build."""

    modes: Iterable[str] = ('bm25', 'vector', 'hybrid')
    limit: int = 10
    build_id: str | None = None

    def __post_init__(self) -> None:
        if type(self.limit) is not int or self.limit < _HIT_CUTOFF:
            raise ValueError('Evaluation limit must be an integer of at least five for Hit@5')
        if self.limit > _MAX_EVALUATION_LIMIT:
            raise ValueError(f'Search limit must be between 1 and {_MAX_EVALUATION_LIMIT}')
        object.__setattr__(self, 'modes', _modes(self.modes))


def _modes(value: Iterable[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        raise ValueError(f'Evaluation modes must be a collection of modes, such as ({value!r},)')
    modes = tuple(value)
    if not modes:
        raise ValueError('Evaluation modes must be nonempty')
    if not all(_is_mode(mode) for mode in modes):
        raise ValueError(f'Evaluation mode must be one of: {", ".join(SEARCH_MODES)}')
    return modes


def _is_mode(value: object) -> bool:
    return isinstance(value, str) and value.lower() in SEARCH_MODES


_DEFAULT_OPTIONS = EvaluationOptions()


@dataclass(frozen=True, slots=True)
class QueryResult:
    query: str
    category: str
    expected_codes: tuple[str, ...]
    ranked_codes: tuple[str, ...]
    first_expected_rank: int | None

    def to_dict(self) -> dict[str, object]:
        return {
            'query': self.query,
            'category': self.category,
            'expected_codes': list(self.expected_codes),
            'ranked_codes': list(self.ranked_codes),
            'first_expected_rank': self.first_expected_rank,
        }


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    mode: str
    query_count: int
    hit_at_1: float
    hit_at_5: float
    mean_reciprocal_rank: float
    limit: int
    per_query: tuple[QueryResult, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            'mode': self.mode,
            'query_count': self.query_count,
            'hit_at_1': self.hit_at_1,
            'hit_at_5': self.hit_at_5,
            'mean_reciprocal_rank': self.mean_reciprocal_rank,
            'limit': self.limit,
            'per_query': [query.to_dict() for query in self.per_query],
        }


@dataclass(frozen=True, slots=True)
class _Target:
    index: LocalIndex
    provider: EmbeddingProvider
    build_id: str

    def search(self, page: PageQuery) -> list[SearchHit]:
        return self.index.search_build(self.build_id, page.query, self.provider, page.limit, page.mode)[0]


def _first_expected_rank(ranked_codes: tuple[str, ...], expected: tuple[str, ...]) -> int | None:
    for rank, code in enumerate(ranked_codes, start=1):
        if code in expected:
            return rank
    return None


def _evaluate_query(target: _Target, gold: GoldQuery, mode: str, limit: int) -> QueryResult:
    page = PageQuery(gold.query.strip(), limit, mode.lower())
    codes = tuple(hit.record.key for hit in target.search(page))
    return QueryResult(
        gold.query, gold.category, gold.expected_codes, codes, _first_expected_rank(codes, gold.expected_codes)
    )


def _evaluate_mode(target: _Target, queries: list[GoldQuery], mode: str, limit: int) -> EvaluationResult:
    per_query = tuple(_evaluate_query(target, gold, mode, limit) for gold in queries)
    ranks = [item.first_expected_rank for item in per_query]
    hit_1, hit_5, mrr = _metrics(ranks)
    return EvaluationResult(mode, len(queries), hit_1, hit_5, mrr, limit, per_query)


def _metrics(ranks: list[int | None]) -> tuple[float, float, float]:
    # A missing expected result contributes zero without shrinking the denominator.
    denominator = len(ranks)
    hits = [rank for rank in ranks if rank is not None]
    return (
        hits.count(1) / denominator,
        sum(rank <= _HIT_CUTOFF for rank in hits) / denominator,
        sum(1 / rank for rank in hits) / denominator,
    )


def evaluate_retrieval(
    index: LocalIndex,
    embedding_provider: EmbeddingProvider,
    gold_queries: Iterable[GoldQuery],
    *,
    options: EvaluationOptions = _DEFAULT_OPTIONS,
) -> list[EvaluationResult]:
    """Score judgments against one build.

    Without ``options.build_id`` the run scores the build that is active when it starts, also if another build is
    activated meanwhile; if that build is removed, the next query raises. Every returned rank comes from that one build.
    The results do not name it; pass its id to choose it.
    """
    queries = list(gold_queries)
    if not queries:
        raise ValueError('Evaluation queries must be nonempty')
    require_distinct(queries)
    manifest, _ = index.evaluation_inputs(options.build_id, set())
    target = _Target(index, embedding_provider, manifest.build_id)
    return [_evaluate_mode(target, queries, mode, options.limit) for mode in options.modes]


def _require_permitted(dataset: EvaluationSet, manifest: IndexManifest) -> None:
    if manifest.build_kind not in {'sample', 'legacy', 'production'}:
        raise IndexEvaluationError(f'Build {manifest.build_id} has an unknown classification; rebuild and evaluate it')
    if dataset.test_only and manifest.build_kind == 'production':
        raise IndexEvaluationError(
            f'Evaluation set {dataset.version} is for tests only and cannot approve '
            f'production build {manifest.build_id}'
        )


def _require_terminology(dataset: EvaluationSet, manifest: IndexManifest) -> None:
    if dataset.terminology is None:
        raise IndexEvaluationError(f'Evaluation set {dataset.version} names no terminology')
    if dataset.terminology != manifest.terminology:
        raise IndexEvaluationError(
            f'Evaluation set {dataset.version} judges {dataset.terminology}, but the build holds {manifest.terminology}'
        )


def evaluate_build(
    index: LocalIndex,
    provider: EmbeddingProvider,
    dataset: EvaluationSet,
    build_id: str,
) -> IndexManifest:
    """Evaluate a completed candidate and commit its report without activating it."""
    codes = {code for query in dataset.queries for code in query.expected_codes}
    manifest, missing = index.evaluation_inputs(build_id, codes)
    _require_permitted(dataset, manifest)
    _require_terminology(dataset, manifest)
    calibrated = (dataset.embedding_provider, dataset.embedding_model, dataset.embedding_dimensions, dataset.release)
    actual = (
        manifest.embedding_provider,
        manifest.embedding_model,
        manifest.embedding_dimensions,
        manifest.release_version,
    )
    if calibrated != actual:
        raise IndexEvaluationError(
            'Evaluation calibration does not match the build provider, model, dimensions or release. '
            + evaluation_next_step(manifest)
        )
    _require_measured_revision(dataset, manifest)
    results = evaluate_retrieval(index, provider, dataset.queries, options=EvaluationOptions(build_id=build_id))
    return index.record_evaluation(build_id, _build_report(manifest, dataset, results, missing))


def _require_measured_revision(dataset: EvaluationSet, manifest: IndexManifest) -> None:
    measured, embedded = dataset.embedding_revision, manifest.embedding_revision
    if measured is None:
        raise IndexEvaluationError(f'Evaluation set {dataset.version} names no embedding revision')
    if embedded is None:
        raise IndexEvaluationError(
            f'Evaluation set {dataset.version} was measured with embedding revision {measured}, but build '
            f'{manifest.build_id} has an unknown revision; rebuild it with a provider that reports one'
        )
    if measured != embedded:
        raise IndexEvaluationError(
            f'Evaluation set {dataset.version} was measured with embedding revision {measured}, '
            f'but the build was embedded with {embedded}. ' + evaluation_next_step(manifest)
        )


def _passes_floor(result: EvaluationResult, floor: MetricFloor) -> bool:
    return result.hit_at_5 >= floor.hit_at_5 and result.mean_reciprocal_rank >= floor.mrr_at_10


def _floor_payload(floor: MetricFloor) -> dict[str, float]:
    return {'hit_at_5': floor.hit_at_5, 'mrr_at_10': floor.mrr_at_10}


def _build_report(
    manifest: IndexManifest,
    dataset: EvaluationSet,
    results: list[EvaluationResult],
    missing: list[str],
) -> dict[str, object]:
    by_mode = {result.mode: result for result in results}
    vector, hybrid = by_mode['vector'], by_mode['hybrid']
    return evaluation_identity(manifest) | {
        'evaluation_version': dataset.version,
        'evaluation_score': min(vector.mean_reciprocal_rank, hybrid.mean_reciprocal_rank),
        'evaluated_at': utc_now_iso(),
        'passed': not missing and _passes_floor(vector, dataset.semantic) and _passes_floor(hybrid, dataset.hybrid),
        'test_only': dataset.test_only,
        'embedding_revision': dataset.embedding_revision,
        'gold_codes_not_indexed': missing,
        'thresholds': {'vector': _floor_payload(dataset.semantic), 'hybrid': _floor_payload(dataset.hybrid)},
        'results': [result.to_dict() for result in results],
    }
