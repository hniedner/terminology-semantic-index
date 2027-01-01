"""The optional store ability for completing exact-enabled names."""

from __future__ import annotations

from heapq import nsmallest
from itertools import groupby
from operator import attrgetter
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import Protocol
from typing import cast
from typing import runtime_checkable

from .words import split_words

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Sequence

    from .store import Filter
    from .store import RecordId

__all__ = ['NameCompletion', 'NameMatch']

# Four bytes per code point at most. A PostgreSQL B-tree can hold this even when it cannot hold the full name.
HEAD_LENGTH = 256
_LAST_SCALAR = 0x10FFFF
_LAST_BEFORE_SURROGATES = 0xD7FF
_FIRST_AFTER_SURROGATES = 0xE000


class NameMatch(NamedTuple):
    """The record, profile kind number and original text of a suggestion."""

    record: RecordId
    kind: int
    text: str


def enough_word_starts(rows: Sequence[NameMatch], prefixes: tuple[str, ...], limit: int) -> bool:
    """The extra whole-name winner proves there are more, but only if every winner matches by words too."""
    return len(rows) > limit and all(_matches_words(row.text, prefixes) for row in rows)


def _matches_words(text: str, prefixes: tuple[str, ...]) -> bool:
    words = split_words(text)
    return all(any(word.startswith(prefix) for word in words) for prefix in prefixes)


class NameRow(NamedTuple):
    """A store candidate, including the keys used to sort names and break ties."""

    head: str
    name: str
    record: RecordId
    kind: int
    position: int
    text: str


@runtime_checkable
class NameCompletion(Protocol):
    def complete_names(self, build_id: str, prefix: str, condition: Filter, limit: int) -> tuple[NameMatch, ...]:
        """Complete a prefix already normalized as an exact name.

        Apply ``condition`` before taking up to ``limit`` suggestions (the caller supplies 1 to 100). Sort by
        normalized name, record key, then source in Unicode code-point order. Return one entry per normalized name
        and record, choosing the first kind in profile order and then the first text of that kind.

        An empty prefix returns no suggestions but still checks the build's completion capability. Raise
        ``IndexCapabilityError`` if the build lacks completion data, or ``IndexStorageError`` if data is lost;
        never return a short list because data was lost.
        """
        ...


def after_prefix(prefix: str) -> str | None:
    """The exclusive upper bound among Unicode scalar strings, if there is one."""
    for position in range(len(prefix) - 1, -1, -1):
        point = ord(prefix[position])
        if point < _LAST_SCALAR:
            following = _FIRST_AFTER_SURROGATES if point == _LAST_BEFORE_SURROGATES else point + 1
            return prefix[:position] + chr(following)
    return None


def first_names(rows: Iterable[NameRow], prefix: str, limit: int) -> tuple[NameMatch, ...]:
    """Take whole equal-head groups, since a shortened sort key can hide a better name or tie winner."""
    found: list[NameMatch] = []
    head = cast('Callable[[NameRow], str]', attrgetter('head'))
    for _, group in groupby(rows, key=head):
        winners = _name_winners(group, prefix)
        for key in nsmallest(limit - len(found), winners):
            row = winners[key]
            found.append(NameMatch(row.record, row.kind, row.text))
        if len(found) == limit:
            break
    return tuple(found)


def _name_winners(group: Iterable[NameRow], prefix: str) -> dict[tuple[str, RecordId], NameRow]:
    winners: dict[tuple[str, RecordId], NameRow] = {}
    for row in group:
        if row.name.startswith(prefix):
            key = row.name, row.record
            before = winners.get(key)
            if before is None or (row.kind, row.position) < (before.kind, before.position):
                winners[key] = row
    return winners
