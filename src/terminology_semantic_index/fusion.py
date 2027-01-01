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
from operator import itemgetter
from typing import TYPE_CHECKING
from typing import Literal
from typing import NamedTuple
from typing import cast
from typing import overload

from .arrays import load_numpy
from .words import ANALYSER

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence

    import numpy as np

    from .arrays import Array
    from .store import Candidates
    from .store import Nearest
    from .store import RecordId
    from .store import WordPage

__all__ = [
    'MODES',
    'Asked',
    'Mode',
    'Ranked',
    'Ranking',
    'Span',
    'rank_by_places',
    'rank_candidates',
    'rank_matches',
    'rank_nearest',
    'rank_page',
    'rest_of',
]

type Mode = Literal['lexical', 'vector', 'hybrid']
type PluralRule = Literal['off', 'english_v1']

MODES: tuple[Mode, ...] = ('lexical', 'vector', 'hybrid')
PLURAL_RULES: tuple[PluralRule, ...] = ('off', 'english_v1')

# Part of the identity of a ranking. Raise it with every change of this module that alters a score or an order.
_VERSION = 1
_MOST_KINDS = 127


@dataclass(frozen=True, slots=True, kw_only=True)
class Ranking:
    """The hybrid weights and optional lexical plural rule.

    Weights must be from 0 to 1 and sum to 1. An unknown plural rule raises ``ValueError``.
    """

    lexical_weight: float = 0.3
    vector_weight: float = 0.7
    plurals: PluralRule = 'off'
    preferred_name_first: bool = False

    def __post_init__(self) -> None:
        _check_options(self.plurals, self.preferred_name_first)
        # The identity is JSON, which has no numbers of NumPy and no decimal ones.
        weights = _checked_weights(self.lexical_weight, self.vector_weight)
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
        if self.plurals != 'off':
            parts['plurals'] = self.plurals
        if self.preferred_name_first:
            parts['preferred_name_first'] = True
        return json.dumps(parts, sort_keys=True, separators=(',', ':'))


def _check_options(plurals: object, preferred_name_first: object) -> None:
    if not isinstance(plurals, str) or plurals not in PLURAL_RULES:
        raise ValueError('plurals must be off or english_v1')
    if not isinstance(preferred_name_first, bool):
        raise ValueError('preferred_name_first must be a boolean')


def _checked_weights(lexical: object, vector: object) -> tuple[float, float]:
    weights = _float(lexical), _float(vector)
    if not all(0 <= weight <= 1 for weight in weights) or not math.isclose(sum(weights), 1):
        raise ValueError('The weights of a ranking must be 0 to 1, and their sum must be 1')
    return weights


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


class Asked(NamedTuple):
    """What decides a page in vector or hybrid mode, besides the scores of the fields."""

    exact: Mapping[RecordId, int]
    ranking: Ranking
    mode: Literal['vector', 'hybrid']
    span: Span


class Ranked(NamedTuple):
    """A record on the page. ``kind`` is the position of the kind of its best field in the order of priority."""

    record: RecordId
    score: float
    lexical: float
    vector: float
    kind: int


@dataclass(slots=True)
class PageScales:
    """The whole search's bounds for matching the winning text after ranking."""

    lexical: _Scale | None = None
    vector: _Scale | None = None


@overload
def _project(value: float, low: float, high: float) -> float: ...


@overload
def _project(value: Array[np.float64], low: float, high: float) -> Array[np.float64]: ...


def _project(value: float | Array[np.float64], low: float, high: float) -> float | Array[np.float64]:
    return (value - low) / (high - low)


def _scaled(
    values: Array[np.float32] | Array[np.float64],
    scales: PageScales | None = None,
    *,
    part: Literal['lexical', 'vector'] = 'lexical',
) -> Array[np.float64]:
    """From 0 to 1 over the values that are there. A missing one, which is NaN, becomes 0."""
    numpy = load_numpy()
    there: Array[np.floating] = values[~numpy.isnan(values)]
    low, high = (float(there.min()), float(there.max())) if len(there) else (math.nan, math.nan)
    if scales is not None:
        setattr(scales, part, _Scale(low, high) if len(there) else None)
    return _placed(values, low, high)


def _placed(values: Array[np.float32] | Array[np.float64], low: float, high: float) -> Array[np.float64]:
    """Where each value is between two others, from 0 to 1. A missing one becomes 0."""
    numpy = load_numpy()
    missing = numpy.isnan(values)
    if low == high:
        return numpy.where(missing, 0.0, 1.0)
    scaled = _project(values.astype(numpy.float64), low, high)
    scaled[missing] = 0.0
    return scaled


def rank_candidates(  # noqa: PLR0913 - rank inputs and optional bounds for the page
    fields: Candidates,
    exact: Mapping[RecordId, int],
    ranking: Ranking,
    mode: Literal['vector', 'hybrid'],
    span: Span,
    *,
    scales: PageScales | None = None,
) -> list[Ranked]:
    """A page in vector or hybrid mode.

    ``exact`` are the records with a field that equals the query and pass the filter, with the kind of that field. They
    come first with score 1, also if they are not among the candidates. They are ordered by kind then ``RecordId`` if
    ``preferred_name_first`` is set, otherwise by ``RecordId`` alone. Their vector score is 1, and their lexical score
    is 1 in hybrid mode and 0 in vector mode.

    The others: each of the two scores is scaled to 0 to 1 over all fields that have it (1 if all are equal). A field
    without a word of the query has the lexical score 0. A field without a vector has the vector score 0 and does not
    compete in vector mode. A record has the score of its best field, on equal scores of the kind that comes first.
    Records with equal scores are in the order of ``RecordId``.
    """
    asked = Asked(exact, ranking, mode, span)
    scores = _scores(fields, _scaled(fields.similarity, scales, part='vector'), asked, scales)
    best, winning = _winners(scores.compared, fields.record, fields.kind, len(fields.records))
    return _page(_Best(fields.records, best, winning), scores, fields.kind, asked)


def rank_nearest(
    fields: Nearest, identify: Callable[[list[int]], list[RecordId]], asked: Asked, *, scales: PageScales | None = None
) -> list[Ranked] | None:
    """The page of ``rank_candidates`` from a part of the fields, or None if a missing field could change it.

    A missing field reaches at most the score of the threshold. So the page is right if as many records as it needs
    score above that. An exact match among these is on the page itself, or before it, so none is lost by it.
    """
    numpy = load_numpy()
    numbers: Array[np.int32] = numpy.unique(fields.record)
    record = numpy.searchsorted(numbers, fields.record)
    # All fields with a word score are retained. The vector bounds include fields that were not retained.
    if scales is not None:
        scales.vector = _Scale(fields.lowest, fields.highest) if not math.isnan(fields.lowest) else None
    scores = _scores(fields, _placed(fields.similarity, fields.lowest, fields.highest), asked, scales)
    winners = _winners(scores.compared, record, fields.kind, len(numbers))
    last = _score_at(winners.compared, asked.span.offset + asked.span.limit)
    if last <= _reach(fields, asked) and fields.threshold > -math.inf:
        return None
    found = _leading_by_name(numbers, winners, last, identify)
    return _page(found, scores, fields.kind, asked)


def _leading_by_name(
    numbers: Array[np.int32], winners: _Winners, last: float, identify: Callable[[list[int]], list[RecordId]]
) -> _Best:
    """The records that score at least ``last``, in the order of their keys and sources."""
    numpy = load_numpy()
    best, winning = winners
    # All that tie with the last one, because their keys and sources decide.
    leading = numpy.flatnonzero(numpy.logical_and(best >= last, numpy.isfinite(best)))
    names = identify(cast('list[int]', numbers[leading].tolist()))
    order = sorted(range(len(names)), key=names.__getitem__)
    leading = leading[order]
    return _Best([names[at] for at in order], best[leading], winning[leading])


def _score_at(best: Array[np.float64], place: int) -> float:
    """The score at this place from 1 on, or minus infinity if there are fewer records."""
    at = len(best) - place
    return load_numpy().partition(best, at).item(at) if at >= 0 else -math.inf


def _reach(fields: Nearest, asked: Asked) -> float:
    """What a missing field is compared by at most, by the same steps as the others, so that rounding turns no order."""
    if asked.mode == 'vector':
        return fields.threshold
    threshold = load_numpy().array([fields.threshold], dtype='f4')
    return asked.ranking.vector_weight * _placed(threshold, fields.lowest, fields.highest).item(0)


class _Scores(NamedTuple):
    """Of each field."""

    lexical: Array[np.float64]
    vector: Array[np.float64]
    shown: Array[np.float64]
    # What decides the order.
    compared: Array[np.float64]


class _Winners(NamedTuple):
    """Of each record: its best score, and the number of the field that has it."""

    compared: Array[np.float64]
    fields: Array[np.int64]


class _Best(NamedTuple):
    """Records in the order of ``RecordId``, with what each is compared by and the number of the field that has it."""

    records: Sequence[RecordId]
    compared: Array[np.float64]
    fields: Array[np.int64]


def _scores(
    fields: Candidates | Nearest, vector: Array[np.float64], asked: Asked, scales: PageScales | None = None
) -> _Scores:
    numpy = load_numpy()
    lexical = _scaled(fields.lexical, scales)
    if asked.mode == 'vector':
        # Not the scores: products of very different sizes can be scaled to one number.
        compared = numpy.where(numpy.isnan(fields.similarity), -numpy.inf, fields.similarity).astype(numpy.float64)
        return _Scores(lexical, vector, vector, compared)
    total = asked.ranking.lexical_weight * lexical + asked.ranking.vector_weight * vector
    return _Scores(lexical, vector, total, total)


def _page(found: _Best, scores: _Scores, kinds: Array[np.int8], asked: Asked) -> list[Ranked]:
    exact, best = asked.exact, found.compared
    best[_positions(found.records, exact)] = -math.inf  # never on the page twice
    first, rest = _split(exact, asked.span, preferred_name_first=asked.ranking.preferred_name_first)
    page = [Ranked(record, 1.0, float(asked.mode == 'hybrid'), 1.0, exact[record]) for record in first]
    for index in _best_first(best, rest):
        field = found.fields.item(index)
        page.append(
            Ranked(
                found.records[index],
                scores.shown.item(field),
                scores.lexical.item(field),
                scores.vector.item(field),
                kinds.item(field),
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


def _winners(scores: Array[np.float64], records: Array[np.integer], kinds: Array[np.int8], count: int) -> _Winners:
    """The best score of each record, and the number of the field that has it."""
    numpy = load_numpy()
    best = numpy.full(count, -numpy.inf, dtype=numpy.float64)
    numpy.maximum.at(best, records, scores)
    matches = numpy.equal(scores, best[records])
    best_kind = numpy.full(count, _MOST_KINDS, dtype=numpy.int8)
    numpy.minimum.at(best_kind, records[matches], kinds[matches])
    _ = numpy.logical_and(matches, numpy.equal(kinds, best_kind[records]), out=matches)
    winning = numpy.full(count, len(scores), dtype=numpy.int64)
    numpy.minimum.at(winning, records[matches], numpy.flatnonzero(matches))
    return _Winners(best, winning)


def _positions(records: Sequence[RecordId], wanted: Iterable[RecordId]) -> list[int]:
    """Where the wanted records are among the others, which are in their order. One that is not there is left out."""
    places = ((bisect_left(records, record), record) for record in wanted)
    return [place for place, record in places if place < len(records) and records[place] == record]


def _split(exact: Mapping[RecordId, int], span: Span, *, preferred_name_first: bool) -> tuple[list[RecordId], Span]:
    """The exact matches on the page, and what is left to take from the other records."""
    first = sorted(exact, key=lambda record: (exact[record], record)) if preferred_name_first else sorted(exact)
    return first[span.offset : span.offset + span.limit], rest_of(exact, span)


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
    fields: Iterable[tuple[RecordId, int, float]],
    exact: Mapping[RecordId, int],
    span: Span,
    *,
    scales: PageScales | None = None,
    preferred_name_first: bool = False,
) -> tuple[list[Ranked], int]:
    """A page in lexical mode, without NumPy, and the number of all records in ``fields`` or ``exact``.

    A field is its record, kind and lexical score, in any order. Scaling, ties and exact matches are as in
    ``rank_candidates``. The vector score is 0, and an exact match has the lexical score 1.
    """
    best, scale = _best_fields(fields)
    if scales is not None:
        scales.lexical = scale
    # Exact hits have already contributed to the scale; remove them without copying the candidate map.
    for record in exact:
        _ = best.pop(record, None)
    total = len(best) + len(exact)
    first, rest = _split(exact, span, preferred_name_first=preferred_name_first)
    page = [Ranked(record, 1.0, 1.0, 0.0, exact[record]) for record in first]
    for record in _word_page(best, scale, rest):
        value, kind = best[record]
        score = scale.of(value)
        page.append(Ranked(record, score, score, 0.0, kind))
    return page, total


def rank_page(
    page: WordPage,
    exact: Mapping[RecordId, int],
    span: Span,
    *,
    scales: PageScales | None = None,
    preferred_name_first: bool = False,
) -> tuple[list[Ranked], int]:
    """As ``rank_matches``, but the store has ranked the texts: ``page`` is ``rest_of`` this span."""
    scale = _Scale(page.lowest, page.highest)
    if scales is not None:
        scales.lexical = scale
    first, _ = _split(exact, span, preferred_name_first=preferred_name_first)
    ranked = [Ranked(record, 1.0, 1.0, 0.0, exact[record]) for record in first]
    for record, kind, value in page.rows:
        score = scale.of(value)
        ranked.append(Ranked(record, score, score, 0.0, kind))
    return ranked, page.total + len(exact)


def rest_of(exact: Mapping[RecordId, int], span: Span) -> Span:
    """What is left of a page for the records that are no exact match."""
    offset = max(span.offset - len(exact), 0)
    return Span(offset, max(span.offset + span.limit - len(exact) - offset, 0))


def _word_page(best: dict[RecordId, tuple[float, int]], scale: _Scale, span: Span) -> list[RecordId]:
    if not span.limit or span.offset >= len(best):
        return []
    need = span.offset + span.limit
    low, high = scale
    if low == high:
        leading = heapq.nsmallest(need, best)  # all scaled scores are 1
    else:
        width = high - low
        # Use the same division as _Scale.of: distinct raw scores can round to a tie.
        leading = heapq.nsmallest(need, best, key=lambda record: (-((best[record][0] - low) / width), record))
    return leading[span.offset :]


class _Scale(NamedTuple):
    low: float
    high: float

    def of(self, value: float) -> float:
        return _project(value, self.low, self.high) if self.high != self.low else 1.0


def _best_fields(
    fields: Iterable[tuple[RecordId, int, float]],
) -> tuple[dict[RecordId, tuple[float, int]], _Scale]:
    """The best score of each record with its kind, and the range of the scores of all fields.

    The loop calls no function of Python for a field, because a common word has very many.
    """
    best: dict[RecordId, tuple[float, int]] = {}
    low = math.inf
    for record, kind, score in fields:
        if score < low:  # noqa: PLR1730 - avoid a function call per matching field
            low = score
        held = best.get(record)
        # A higher score, or an equal one of a kind that comes first.
        if held is None or (score, -kind) > (held[0], -held[1]):
            best[record] = (score, kind)
    return best, _Scale(low, max(map(itemgetter(0), best.values()), default=-math.inf))
