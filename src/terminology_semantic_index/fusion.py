"""How the scores of a store become a page: scaled, weighed, the best field of each record, exact matches first.

The rules are those of the section "Rules for every store" on the design page.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
import heapq
import json
import math
from typing import TYPE_CHECKING
from typing import Literal
from typing import NamedTuple
from typing import cast

from .arrays import load_numpy
from .words import ANALYSER

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence

    import numpy as np

    from .arrays import Array
    from .store import Candidates
    from .store import RecordId

__all__ = ['MODES', 'Mode', 'Ranked', 'Ranking', 'Span', 'rank_by_places', 'rank_candidates', 'rank_matches']

type Mode = Literal['lexical', 'vector', 'hybrid']

MODES: tuple[Mode, ...] = ('lexical', 'vector', 'hybrid')

# Part of the identity of a ranking. Raise it with every change of this module that alters a score or an order.
_VERSION = 1
_MOST_KINDS = 127


@dataclass(frozen=True, slots=True, kw_only=True)
class Ranking:
    """The weights of the two scores in hybrid search. ``ValueError`` unless both are 0 to 1 and their sum is 1."""

    lexical_weight: float = 0.3
    vector_weight: float = 0.7

    def __post_init__(self) -> None:
        # The identity is JSON, which has no numbers of NumPy and no decimal ones.
        weights = _float(self.lexical_weight), _float(self.vector_weight)
        if not all(0 <= weight <= 1 for weight in weights) or not math.isclose(sum(weights), 1):
            raise ValueError('The weights of a ranking must be 0 to 1, and their sum must be 1')
        for name, weight in zip(('lexical_weight', 'vector_weight'), weights, strict=True):
            object.__setattr__(self, name, weight)

    def identity(self, store: str) -> str:
        """The identity of everything that decides scores and their order, for a store with the ranking ``store``.

        Canonical JSON: equal settings give equal text.
        """
        # The sum makes a float of a whole number, and 0 of minus 0.
        parts = {
            'store': store,
            'fusion': _VERSION,
            'words': ANALYSER,
            'lexical_weight': self.lexical_weight + 0.0,
            'vector_weight': self.vector_weight + 0.0,
        }
        return json.dumps(parts, sort_keys=True, separators=(',', ':'))


def _float(weight: object) -> float:
    """A number of any type with 64 bits, or NaN for what is none."""
    try:
        return float(cast('float', weight)) if hasattr(weight, '__float__') else math.nan
    except (TypeError, ValueError, OverflowError):  # such as an array, or a whole number of more than 308 digits
        return math.nan


class Span(NamedTuple):
    """The part of a ranking that is asked for."""

    offset: int
    limit: int


class Ranked(NamedTuple):
    """A record on the page. ``kind`` is the position of the kind of its best field in the order of priority."""

    record: RecordId
    score: float
    lexical: float
    vector: float
    kind: int


def _scaled(values: Array[np.float32] | Array[np.float64]) -> Array[np.float64]:
    """From 0 to 1 over the values that are there. A missing one, which is NaN, becomes 0."""
    numpy = load_numpy()
    missing = numpy.isnan(values)
    if missing.all():
        return numpy.zeros(len(values), dtype=numpy.float64)
    there: Array[np.floating] = values[~missing]
    low, high = float(there.min()), float(there.max())
    if low == high:
        return numpy.where(missing, 0.0, 1.0)
    scaled = (values.astype(numpy.float64) - low) / (high - low)
    scaled[missing] = 0.0
    return scaled


def rank_candidates(
    fields: Candidates, exact: Mapping[RecordId, int], ranking: Ranking, mode: Literal['vector', 'hybrid'], span: Span
) -> list[Ranked]:
    """A page in vector or hybrid mode.

    ``exact`` are the records with a field that equals the query and pass the filter, with the kind of that field. They
    come first in the order of ``RecordId`` with score 1, also if they are not among the candidates; their vector score
    is 1, and their lexical score is 1 in hybrid mode and 0 in vector mode.

    The others: each of the two scores is scaled to 0 to 1 over all fields that have it (1 if all are equal). A field
    without a word of the query has the lexical score 0. A field without a vector has the vector score 0 and does not
    compete in vector mode. A record has the score of its best field, on equal scores of the kind that comes first.
    Records with equal scores are in the order of ``RecordId``.
    """
    numpy = load_numpy()
    lexical, vector = _scaled(fields.lexical), _scaled(fields.similarity)
    if mode == 'vector':
        scores = vector
        # Not the scores: products of very different sizes can be scaled to one number.
        compared = numpy.where(numpy.isnan(fields.similarity), -numpy.inf, fields.similarity).astype(numpy.float64)
    else:
        scores = compared = ranking.lexical_weight * lexical + ranking.vector_weight * vector
    best, winning = _winners(compared, fields)
    best[_positions(fields.records, exact)] = -numpy.inf  # never on the page twice
    first, rest = _split(exact, span)
    page = [Ranked(record, 1.0, float(mode == 'hybrid'), 1.0, exact[record]) for record in first]
    for index in _best_first(best, rest):
        field = winning.item(index)
        page.append(
            Ranked(
                fields.records[index],
                scores.item(field),
                lexical.item(field),
                vector.item(field),
                fields.kind.item(field),
            )
        )
    return page


def rank_by_places(fields: Candidates, constant: int, limit: int) -> list[RecordId]:
    """The first records by reciprocal rank fusion: the sum of 1 / (``constant`` + place) over two lists.

    One list orders the records by their best lexical score and one by their best similarity. Records with the same
    score share the best place, as in 1, 1, 3. A record that is in neither list is left out.
    """
    numpy = load_numpy()
    words, vectors = _places(fields, fields.lexical), _places(fields, fields.similarity)
    rough: Array[np.float64] = numpy.where(words > 0, 1 / (constant + words), 0) + numpy.where(
        vectors > 0, 1 / (constant + vectors), 0
    )
    listed = rough[rough > 0]
    if not len(listed):
        return []
    # Binary numbers give equal sums of other places different last bits, so what is close to the last one on the list
    # and all before it are compared exactly.
    last = max(len(listed) - limit, 0)
    least = numpy.partition(listed, last).item(last) * (1 - 1e-12)
    near = numpy.flatnonzero(rough >= least).tolist()
    exact = {index: _reciprocal(constant, words.item(index), vectors.item(index)) for index in near}
    return [fields.records[index] for index in sorted(exact, key=lambda index: (-exact[index], index))[:limit]]


def _reciprocal(constant: int, *places: int) -> Fraction:
    return sum((Fraction(1, constant + place) for place in places if place), Fraction(0))


def _places(fields: Candidates, values: Array[np.float32] | Array[np.float64]) -> Array[np.int64]:
    """The place of each record by its best value, from 1, and 0 for one without a value."""
    numpy = load_numpy()
    there = ~numpy.isnan(values)
    best = numpy.full(len(fields.records), -numpy.inf, dtype=numpy.float64)
    numpy.maximum.at(best, fields.record[there], values[there])
    falling = -best
    places = 1 + numpy.searchsorted(numpy.sort(falling), falling)
    return numpy.where(numpy.isfinite(best), places, 0)


def _winners(scores: Array[np.float64], fields: Candidates) -> tuple[Array[np.float64], Array[np.int64]]:
    """The best score of each record, and the number of the field that has it."""
    numpy = load_numpy()
    records, kinds, count = fields.record, fields.kind, len(fields.records)
    best = numpy.full(count, -numpy.inf, dtype=numpy.float64)
    numpy.maximum.at(best, records, scores)
    matches = numpy.equal(scores, best[records])
    best_kind = numpy.full(count, _MOST_KINDS, dtype=numpy.int8)
    numpy.minimum.at(best_kind, records[matches], kinds[matches])
    _ = numpy.logical_and(matches, numpy.equal(kinds, best_kind[records]), out=matches)
    winning = numpy.full(count, len(scores), dtype=numpy.int64)
    numpy.minimum.at(winning, records[matches], numpy.flatnonzero(matches))
    return best, winning


def _positions(records: Sequence[RecordId], wanted: Iterable[RecordId]) -> list[int]:
    """Where the wanted records are among the others, which are in their order. One that is not there is left out."""
    places = ((bisect_left(records, record), record) for record in wanted)
    return [place for place, record in places if place < len(records) and records[place] == record]


def _split(exact: Iterable[RecordId], span: Span) -> tuple[list[RecordId], Span]:
    """The exact matches on the page, and what is left to take from the other records."""
    first = sorted(exact)
    end = span.offset + span.limit
    offset = max(span.offset - len(first), 0)
    return first[span.offset : end], Span(offset, max(end - len(first) - offset, 0))


def _best_first(scores: Array[np.float64], span: Span) -> list[int]:
    """The positions of the scores on a page. Equal scores keep their order, and one of minus infinity is on none."""
    numpy = load_numpy()
    end = min(span.offset + span.limit, int(numpy.count_nonzero(numpy.isfinite(scores))))
    if end <= span.offset:
        return []
    threshold = numpy.partition(scores, len(scores) - end).item(len(scores) - end)
    # A partition alone picks any of several equal scores, so the last ones are taken in their order.
    above = numpy.flatnonzero(scores > threshold)
    tied = numpy.flatnonzero(numpy.equal(scores, threshold))
    selected = numpy.concatenate((above, tied[: end - len(above)]))
    order = numpy.lexsort((selected, -scores[selected]))
    return cast('list[int]', selected[order][span.offset :].tolist())


def rank_matches(
    fields: Iterable[tuple[RecordId, int, float]], exact: Mapping[RecordId, int], span: Span
) -> tuple[list[Ranked], int]:
    """A page in lexical mode, without NumPy, and the number of all records in ``fields`` or ``exact``.

    A field is its record, kind and lexical score, in any order. Scaling, ties and exact matches are as in
    ``rank_candidates``. The vector score is 0, and an exact match has the lexical score 1.
    """
    best, scale = _best_fields(fields)
    total = len(best.keys() | exact.keys())
    others = {record: field for record, field in best.items() if record not in exact}
    first, rest = _split(exact, span)
    page = [Ranked(record, 1.0, 1.0, 0.0, exact[record]) for record in first]
    selected = heapq.nsmallest(
        rest.offset + rest.limit, others, key=lambda record: (-scale.of(others[record][0]), record)
    )
    for record in selected[rest.offset :]:
        value, kind = others[record]
        page.append(Ranked(record, scale.of(value), scale.of(value), 0.0, kind))
    return page, total


class _Scale(NamedTuple):
    low: float
    high: float

    def of(self, value: float) -> float:
        return (value - self.low) / (self.high - self.low) if self.high != self.low else 1.0


def _best_fields(
    fields: Iterable[tuple[RecordId, int, float]],
) -> tuple[dict[RecordId, tuple[float, int]], _Scale]:
    """The best score of each record with its kind, and the range of the scores of all fields."""
    best: dict[RecordId, tuple[float, int]] = {}
    low, high = math.inf, -math.inf
    for record, kind, score in fields:
        low, high = min(low, score), max(high, score)
        held = best.get(record)
        if held is None or (-score, kind) < (-held[0], held[1]):
            best[record] = (score, kind)
    return best, _Scale(low, high)
