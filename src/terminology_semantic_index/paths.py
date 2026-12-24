"""Paths into a JSON document, as the file of a source writes them: keys joined by dots, with one step into a list."""

from __future__ import annotations

from dataclasses import dataclass
import re

from .decoding import read_list
from .decoding import read_object
from .decoding import read_text

__all__ = ['Path', 'read_path']

_KEY = r'[A-Za-z0-9_-]+'
_PRINTABLE = r'[ -Z\\^-~]+'  # ASCII without brackets
_KEYS = rf'{_KEY}(?:\.{_KEY})*'
_PATH = re.compile(
    rf'(?:(?P<before>{_KEYS})|(?=\[\]))(?P<entries>\[(?:(?P<key>{_KEY})=(?P<text>{_PRINTABLE}))?\])?(?P<after>(?(entries)(?:\.{_KEY})*|))'
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Path:
    """``text`` is the path as it was written. ``condition`` is the key and the text that an entry of the list needs."""

    text: str
    before: tuple[str, ...]
    entries: bool
    condition: tuple[str, str] | None
    after: tuple[str, ...]

    def find(self, document: object) -> list[object]:
        """What is there, without what is null. ``TypeError`` if a step meets a value of another type."""
        return [value for value in self.every(document) if value is not None]

    def every(self, document: object) -> list[object]:
        """As ``find``, with None for each entry of the list that has nothing there."""
        value = _follow(document, self.before)
        if not self.entries:
            return [value]
        if value is None:
            return []
        return [_follow(entry, self.after) for entry in read_list(value) if self._takes(entry)]

    def _takes(self, entry: object) -> bool:
        if self.condition is None:
            return True
        key, text = self.condition
        found = read_object(entry).get(key)
        return found is not None and read_text(found) == text


def _follow(value: object, keys: tuple[str, ...]) -> object:
    for key in keys:
        value = read_object(value).get(key)
        if value is None:
            return None
    return value


def read_path(text: str) -> Path | None:
    """A path from its text, or None if it is not written as a path."""
    parts = _PATH.fullmatch(text)
    if parts is None:
        return None
    return Path(
        text=text,
        before=tuple(_keys(parts['before'])),
        entries=parts['entries'] is not None,
        condition=None if parts['key'] is None else (parts['key'], parts['text']),
        after=tuple(_keys(parts['after'])),
    )


def _keys(text: str | None) -> list[str]:
    return re.findall(_KEY, text or '')
