"""Offline retrieval evaluation with caller-supplied embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .errors import IndexEvaluationError
from .evaluation_sets import GoldQuery
from .evaluation_sets import production_set
from .index import PageQuery
from .index import evaluation_identity
from .index import evaluation_next_step
from .records import utc_now_iso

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
# Preserve the donor evaluator's indexed-search bound, not the smaller MCP CLI bound.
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
        object.__setattr__(self, 'modes', tuple(self.modes))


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
    build_id: str | None

    def search(self, page: PageQuery) -> list[SearchHit]:
        if self.build_id is None:
            return self.index.search_page(page, self.provider)[0]
        return self.index.search_build(self.build_id, page.query, self.provider, page.limit, page.mode)[0]


def _first_expected_rank(ranked_codes: tuple[str, ...], expected: tuple[str, ...]) -> int | None:
    for rank, code in enumerate(ranked_codes, start=1):
        if code in expected:
            return rank
    return None


def _evaluate_query(target: _Target, gold: GoldQuery, mode: str, limit: int) -> QueryResult:
    query = gold.query.strip()
    if not query:
        raise ValueError('Search query must not be blank')
    codes = tuple(hit.concept.code for hit in target.search(PageQuery(query, limit, mode.lower())))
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
    gold_queries: Iterable[GoldQuery] | None = None,
    *,
    options: EvaluationOptions = _DEFAULT_OPTIONS,
) -> list[EvaluationResult]:
    """Score explicit judgments or the shipped NCIt set against an active or selected build."""
    queries = list(production_set().queries if gold_queries is None else gold_queries)
    selected_modes = list(options.modes)
    if not queries:
        raise ValueError('Evaluation queries must be nonempty')
    if not selected_modes:
        raise ValueError('Evaluation modes must be nonempty')
    target = _Target(index, embedding_provider, options.build_id)
    return [_evaluate_mode(target, queries, mode, options.limit) for mode in selected_modes]


def evaluate_build(
    index: LocalIndex,
    provider: EmbeddingProvider,
    dataset: EvaluationSet,
    build_id: str,
) -> IndexManifest:
    """Evaluate a completed candidate and commit its report without activating it."""
    codes = {code for query in dataset.queries for code in query.expected_codes}
    manifest, missing = index.evaluation_inputs(build_id, codes)
    if manifest.build_kind not in {'sample', 'legacy', 'production'}:
        raise IndexEvaluationError(f'Build {build_id} has an unknown classification; rebuild and evaluate it')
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
    results = evaluate_retrieval(index, provider, dataset.queries, options=EvaluationOptions(build_id=build_id))
    return index.record_evaluation(build_id, _build_report(manifest, dataset, results, missing))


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
        'gold_codes_not_indexed': missing,
        'thresholds': {'vector': _floor_payload(dataset.semantic), 'hybrid': _floor_payload(dataset.hybrid)},
        'results': [result.to_dict() for result in results],
    }
