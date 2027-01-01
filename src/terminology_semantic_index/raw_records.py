"""From a raw record of a source to a ``SourceRecord``, along the paths of the file that describes the source."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import cast

from .decoding import read_text
from .errors import shown
from .ingest import IngestError
from .ingest import SourceRecord
from .words import is_blank
from .words import is_storable

if TYPE_CHECKING:
    from collections.abc import Mapping
    import re

    from .ingest import SourceRelease
    from .paths import Path
    from .profile import TextKind

__all__ = ['Layout']


@dataclass(frozen=True, slots=True, kw_only=True)
class Layout:
    """Where the parts of a record are. ``source`` and ``release`` must equal those of the build."""

    key: Path
    key_pattern: re.Pattern[str] | None
    texts: tuple[tuple[TextKind, Path], ...]
    attributes: Mapping[str, Path]
    source: Path | None
    release: Path | None

    def read(self, raw: object, number: int, release: SourceRelease) -> SourceRecord:
        """The record, or ``IngestError``. ``number`` names it until its key is known."""
        payload = _object(raw, number, self.key)
        key = self._key(raw, number)
        _require_equal(raw, key, self.source, release.source)
        _require_equal(raw, key, self.release, release.version)
        return SourceRecord(
            key,
            tuple((kind.name, text) for kind, path in self.texts for text in _of_kind(raw, key, kind, path)),
            payload=payload,
            source=release.source,
            attributes={name: tuple(_texts(raw, key, path)) for name, path in self.attributes.items()},
        )

    def _key(self, raw: object, number: int) -> str:
        keys = _texts(raw, number, self.key)
        if len(keys) != 1:
            raise _refused(number, self.key, 'needs exactly one key')
        if self.key_pattern and not self.key_pattern.fullmatch(keys[0]):
            raise _refused(keys[0], self.key, 'has a key that does not match key_pattern')
        return keys[0]


def _object(raw: object, number: int, key: Path) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise _refused(number, key, 'is not an object')
    return cast('dict[str, object]', raw)


def _require_equal(raw: object, key: str, path: Path | None, expected: str) -> None:
    if path and _texts(raw, key, path) != [expected]:
        raise _refused(key, path, f'needs the value {expected!r}')


def _of_kind(raw: object, key: str, kind: TextKind, path: Path) -> list[str]:
    values = _texts(raw, key, path)
    if not all(map(is_storable, values)):
        raise _refused(key, path, 'has a text with a NUL or a lone surrogate')
    texts = [text for text in values if not is_blank(text)]
    _require_count(texts, key, kind, path)
    return texts


def _require_count(texts: list[str], key: str, kind: TextKind, path: Path) -> None:
    """As many texts as the kind needs and allows."""
    if kind.required and not texts:
        raise _refused(key, path, f'has no text of the kind {kind.name!r}')
    if kind.single and len(texts) > 1:
        raise _refused(key, path, f'has several texts of the kind {kind.name!r}')


def _texts(raw: object, record: str | int, path: Path) -> list[str]:
    try:
        return [text for text in map(read_text, path.find(raw)) if text.strip()]
    except TypeError:
        raise _refused(record, path, 'has a value of a wrong type') from None


def _refused(record: str | int, path: Path, reason: str) -> IngestError:
    told = record[:200] if isinstance(record, str) else record
    return IngestError(
        f'Record {shown(record)} {reason} at the path {path.text}', code='invalid_record', record=told, path=path.text
    )
