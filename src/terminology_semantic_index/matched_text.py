"""Read and identify the winning text after a page has been ranked."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from dataclasses import field
import math
from typing import TYPE_CHECKING
from typing import Protocol

from .errors import IndexCapabilityError
from .errors import IndexStorageError
from .fusion import PageScales
from .store import PageFields
from .words import holds_phrase
from .words import name_key
from .words import split_words

if TYPE_CHECKING:
    from .fusion import Mode
    from .fusion import Ranked
    from .store import PageField
    from .store import RecordId
    from .store import Store


class _Scale(Protocol):
    def of(self, value: float) -> float: ...


@dataclass(slots=True)
class TextTrace:
    """The parts of a search needed after ranking, only when the caller asks for text."""

    reader: PageFields
    scales: PageScales = field(default_factory=PageScales)
    exact: frozenset[RecordId] = frozenset()
    words: tuple[str, ...] = ()
    groups: tuple[tuple[str, ...], ...] = ()
    phrase: tuple[str, ...] = ()
    vector: bytes | None = None


def trace_text(store: Store, requested: bool) -> TextTrace | None:
    if not requested:
        return None
    if not isinstance(store, PageFields):
        raise IndexCapabilityError('This store cannot give matched text')
    return TextTrace(store)


def matched_texts(trace: TextTrace, build_id: str, mode: Mode, name: str, ranked: list[Ranked]) -> dict[RecordId, str]:
    if not ranked:
        return {}
    wanted = {hit.record: hit for hit in ranked}
    fields = trace.reader.page_fields(build_id, tuple(wanted), trace.words, trace.vector)
    grouped = _by_record(wanted, fields)
    return {record: _matched(hit, grouped.get(record, []), mode, name, trace) for record, hit in wanted.items()}


def _by_record(wanted: dict[RecordId, Ranked], fields: tuple[PageField, ...]) -> dict[RecordId, list[PageField]]:
    grouped: dict[RecordId, list[PageField]] = defaultdict(list)
    seen: set[tuple[RecordId, int]] = set()
    for row in fields:
        key = row.record, row.position
        if _is_unexpected(row, wanted, seen):
            raise IndexStorageError('The store returned an unexpected field for the page')
        if not _has_finite_scores(row):
            raise IndexStorageError('A page field has a non-finite score')
        seen.add(key)
        grouped[row.record].append(row)
    return grouped


def _is_unexpected(row: PageField, wanted: dict[RecordId, Ranked], seen: set[tuple[RecordId, int]]) -> bool:
    return row.record not in wanted or row.position < 0 or (row.record, row.position) in seen


def _has_finite_scores(row: PageField) -> bool:
    return all(score is None or math.isfinite(score) for score in (row.lexical, row.similarity))


def _matched(hit: Ranked, fields: list[PageField], mode: Mode, name: str, trace: TextTrace) -> str:
    same_kind = [row for row in fields if row.kind == hit.kind]
    exact = hit.record in trace.exact
    choices = _named(same_kind, name) if exact else _searched_fields(hit, same_kind, mode, trace)
    if not choices:
        raise IndexStorageError('The store has lost the field that matched a hit')
    return _first_choice(choices, mode, exact=exact).text


def _named(fields: list[PageField], name: str) -> list[PageField]:
    return [row for row in fields if name_key(row.text) == name]


def _first_choice(choices: list[PageField], mode: Mode, *, exact: bool) -> PageField:
    return min(choices, key=lambda row: (0.0, row.position) if exact else _priority(row, mode))


def _searched_fields(hit: Ranked, fields: list[PageField], mode: Mode, trace: TextTrace) -> list[PageField]:
    choices = [row for row in fields if _eligible(row, mode, trace)]
    if len(choices) > 1:
        choices = _with_the_scores(choices, hit, trace.scales)
    return choices


def _with_the_scores(fields: list[PageField], hit: Ranked, scales: PageScales) -> list[PageField]:
    return [row for row in fields if _same_scores(row, hit, scales)]


def _eligible(row: PageField, mode: Mode, trace: TextTrace) -> bool:
    if mode == 'vector':
        return row.similarity is not None
    if mode == 'lexical' and row.lexical is None:
        return False
    return _holds_the_query(row.text, trace)


def _holds_the_query(text: str, trace: TextTrace) -> bool:
    """Whether a text has the phrase, or a word of each group, if the search asks for one of these."""
    if trace.phrase:
        return holds_phrase(text, trace.phrase)
    if trace.groups:
        held = set(split_words(text))
        return all(not held.isdisjoint(group) for group in trace.groups)
    return True


def _same_scores(row: PageField, hit: Ranked, scales: PageScales) -> bool:
    lexical = _scaled_score(row.lexical, scales.lexical)
    vector = _scaled_score(row.similarity, scales.vector)
    return lexical == hit.lexical and vector == hit.vector


def _scaled_score(raw: float | None, scale: _Scale | None) -> float | None:
    """0 for a field without the score, and None if the search has no bounds for it."""
    if raw is None:
        return 0.0
    return scale.of(raw) if scale is not None else None


def _priority(row: PageField, mode: Mode) -> tuple[float, int]:
    raw = row.lexical if mode == 'lexical' else row.similarity if mode == 'vector' else None
    return (-raw if raw is not None else 0.0), row.position
