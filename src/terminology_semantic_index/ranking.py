"""Rules that rank the candidates of any store: scaling, weights, the best field of a record, ties and pages."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from importlib import import_module
from typing import TYPE_CHECKING
from typing import NamedTuple

from .errors import IndexCapabilityError

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Sequence

    import numpy as np

    type Array[Scalar: np.generic] = np.ndarray[tuple[int], np.dtype[Scalar]]

_WEIGHTS = {'bm25': (1.0, 0.0), 'vector': (0.0, 1.0), 'hybrid': (0.55, 0.45)}
SEARCH_MODES = tuple(_WEIGHTS)
# Holds for every way two tokenizers can disagree on what one token is.
MAX_QUERY_LENGTH = 10_000


class FieldScore(NamedTuple):
    score: float
    bm25: float
    vector: float
    kind: str


def require_bounded(query: str) -> None:
    if len(query) > MAX_QUERY_LENGTH:
        raise ValueError(f'A query can have at most {MAX_QUERY_LENGTH} characters')


@dataclass(frozen=True, slots=True)
class PageQuery:
    """A ranked page with a positive limit, nonnegative offset and supported scoring mode.

    With a ``status``, only records whose stored status equals it are ranked and counted.
    """

    query: str
    limit: int
    mode: str
    offset: int = 0
    status: str | None = None

    def __post_init__(self) -> None:
        require_bounded(self.query)
        if self.limit < 1:
            raise ValueError('Page limit must be positive')
        if self.offset < 0:
            raise ValueError('Page offset must be nonnegative')
        if self.mode not in _WEIGHTS:
            raise ValueError(f'Search mode must be one of: {", ".join(_WEIGHTS)}')


@dataclass(frozen=True, slots=True)
class LexicalScores:
    """What the words of a query matched: the range of all scores, and the records whose name equals the query."""

    limits: tuple[float, float]
    exact: Collection[str]


@dataclass(frozen=True, slots=True)
class Candidates:
    """The fields that compete for a page, one entry of each array for a field.

    ``keys`` are the records that match the filter, in order. ``records`` holds positions in ``keys``, and ``kinds``
    positions in the order of priority of the field kinds. A field without a word of the query has the lexical score 0.
    Every key needs a field: a store that returns only some of the candidates is not supported yet.
    """

    keys: Sequence[str]
    records: Array[np.int32]
    kinds: Array[np.int8]
    cosines: Array[np.float32]
    lexical: Array[np.float64]


# Use the real NumPy stubs while loading the optional module only for vector scoring.
if TYPE_CHECKING:

    def load_numpy():
        return np

else:

    def load_numpy():
        try:
            return import_module('numpy')
        except ImportError:
            raise IndexCapabilityError(
                "Exact indexed search needs NumPy. Install the 'index' extra and retry.",
                capability='semantic/hybrid index scoring',
            ) from None


def _normal(value: float, limits: tuple[float, float]) -> float:
    low, high = limits
    return (value - low) / (high - low) if high != low else 1.0


def _normal_array(values: Array[np.float32] | Array[np.float64], limits: tuple[float, float]) -> Array[np.float64]:
    numpy = load_numpy()
    low, high = limits
    if low == high:
        return numpy.ones(len(values), dtype=numpy.float64)
    return (values.astype(numpy.float64) - low) / (high - low)


def _winners(
    scores: Array[np.float64], fields: Candidates, last_kind: int
) -> tuple[Array[np.float64], Array[np.int64]]:
    numpy = load_numpy()
    records, kinds, count = fields.records, fields.kinds, len(fields.keys)
    best = numpy.full(count, -numpy.inf, dtype=numpy.float64)
    numpy.maximum.at(best, records, scores)
    matches = numpy.equal(scores, best[records])
    best_kind = numpy.full(count, last_kind, dtype=numpy.int8)
    numpy.minimum.at(best_kind, records[matches], kinds[matches])
    _ = numpy.logical_and(matches, numpy.equal(kinds, best_kind[records]), out=matches)
    winning = numpy.full(count, len(scores), dtype=numpy.int64)
    numpy.minimum.at(winning, records[matches], numpy.flatnonzero(matches))
    return best, winning


def _page_indices(scores: Array[np.float64], exact: Array[np.bool_], offset: int, limit: int) -> Array[np.intp]:
    numpy = load_numpy()
    count = min(offset + limit, len(scores))
    partition = numpy.argpartition(scores, len(scores) - count)[-count:]
    threshold = scores[partition].min()
    above = numpy.flatnonzero(scores > threshold)
    # argpartition alone picks arbitrary equal scores. Resolve the entire boundary
    # tie using the already lexicographically ordered record indices.
    tied = numpy.equal(scores, threshold)
    boundary = numpy.concatenate((numpy.flatnonzero(tied & exact), numpy.flatnonzero(tied & ~exact)))
    selected = numpy.concatenate((above, boundary[: count - len(above)]))
    order = numpy.lexsort((selected, ~exact[selected], -scores[selected]))
    return selected[order][offset:]


def rank_fields(
    fields: Candidates, words: LexicalScores, page: PageQuery, kinds: Sequence[str]
) -> tuple[list[tuple[str, FieldScore]], int]:
    """A page of records in vector or hybrid mode, with the number of records that match the filter."""
    numpy = load_numpy()
    if not len(fields.cosines):
        return [], 0
    vector = _normal_array(fields.cosines, (float(fields.cosines.min()), float(fields.cosines.max())))
    lexical = numpy.where(numpy.equal(fields.lexical, 0), 0.0, _normal_array(fields.lexical, words.limits))
    lexical_weight, vector_weight = _WEIGHTS[page.mode]
    best, winning = _winners(lexical_weight * lexical + vector_weight * vector, fields, len(kinds))
    exact = numpy.fromiter((key in words.exact for key in fields.keys), dtype=numpy.bool_)
    best[exact] = 1.0
    ranked: list[tuple[str, FieldScore]] = []
    selected: list[int] = _page_indices(best, exact, page.offset, page.limit).tolist()
    for index in selected:
        field = winning.item(index)
        score = FieldScore(best.item(index), lexical.item(field), vector.item(field), kinds[fields.kinds.item(field)])
        if exact[index]:
            score = FieldScore(1.0, float(page.mode != 'vector'), 1.0, kinds[0])
        ranked.append((fields.keys[index], score))
    return ranked, len(fields.keys)


def rank_words(
    fields: Iterable[tuple[str, int, float]], words: LexicalScores, page: PageQuery, kinds: Sequence[str]
) -> tuple[list[tuple[str, FieldScore]], int]:
    """A page of records in lexical mode, with the number of records that match. A field is its key, kind and score."""
    best: dict[str, tuple[float, int]] = {}
    for key, kind, value in fields:
        candidate = (-_normal(value, words.limits), kind)
        best[key] = min(best.get(key, candidate), candidate)
    best.update(dict.fromkeys(words.exact, (-1.0, 0)))
    selected = heapq.nsmallest(
        page.offset + page.limit, best, key=lambda key: (best[key][0], key not in words.exact, key)
    )
    ranked: list[tuple[str, FieldScore]] = []
    for key in selected[page.offset :]:
        score, kind = best[key]
        ranked.append((key, FieldScore(-score, -score, 0.0, kinds[kind])))
    return ranked, len(best)
