"""A source that a file describes: it reads records from lines of JSON, or from pages over the caller's connection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import cast
from urllib.parse import quote

from .decoding import RepeatedKeyError
from .decoding import place_of_repeated_key
from .decoding import read_list
from .decoding import read_positive
from .decoding import read_text
from .decoding import read_written_json
from .errors import ConfigurationError
from .errors import shown
from .ingest import IngestError
from .ingest import SourcePage
from .ingest import SourceRelease
from .ingest import reconcile_pages
from .ingest import require_pinned_release
from .ingest import utc_now
from .words import is_storable

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from contextlib import AbstractContextManager

    from .ingest import SourceRecord
    from .paths import Path
    from .profile import TextKind
    from .profile import TextPolicy
    from .raw_records import Layout

__all__ = ['Fetch', 'Pages', 'Releases', 'Source']

type Fetch = Callable[[str], bytes]


@dataclass(frozen=True, slots=True, kw_only=True)
class Releases:
    """Where the newest release is named."""

    address: str
    version: Path
    date: Path | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Pages:
    """Where the pages of a release are."""

    address: str
    size: int
    total: Path
    records: Path


@dataclass(frozen=True, slots=True, kw_only=True)
class Source:
    """A source as ``read_source`` gives it. ``policy`` has the digest of the text and attribute sections."""

    name: str
    kinds: tuple[TextKind, ...]
    policy: TextPolicy
    attributes: tuple[str, ...]
    layout: Layout
    releases: Releases | None
    pages: Pages | None

    def read_lines(self, lines: Iterable[bytes], release: SourceRelease) -> Iterator[SourceRecord]:
        """The records of a JSON Lines file, one after the other. ``IngestError`` for one that does not fit."""
        require_pinned_release(release)
        self._require_own(release)
        return (self.layout.read(_line(line, number), number, release) for number, line in enumerate(lines, start=1))

    def latest_release(self, fetch: Fetch) -> SourceRelease:
        """The release that the source offers now. ``fetch`` takes an address and returns the bytes of the answer."""
        if self.releases is None:
            raise ConfigurationError(f'The file of the source {self.name!r} has no [release]')
        began = utc_now()
        answer = _answer(fetch(self.releases.address))
        version = _optional_text(answer, self.releases.version)
        if version is None:
            raise _unreadable(self.releases.version)
        date = None if self.releases.date is None else _optional_text(answer, self.releases.date)
        return SourceRelease(self.name, version, date, began)

    def read_pages(
        self,
        release: SourceRelease,
        fetch: Fetch,
        *,
        progress: Callable[[int, int, int], None] | None = None,
    ) -> AbstractContextManager[Iterator[SourceRecord]]:
        """The records of a release, but only after all its pages were read and fit together, else ``IngestError``.

        ``progress`` gets the numbers of pages and records so far, and of all records.
        """
        self._require_own(release)
        if self.pages is None:
            raise ConfigurationError(f'The file of the source {self.name!r} has no [pages]')
        pages = self.pages
        if release.version in {'.', '..'}:  # which are steps in an address, also if they are encoded
            raise IngestError('A release with this name cannot be part of an address', code='invalid_release')
        return reconcile_pages(
            release, lambda cursor: self._page(pages, release, fetch, int(cursor or 0)), progress=progress
        )

    def _page(self, pages: Pages, release: SourceRelease, fetch: Fetch, offset: int) -> SourcePage:
        answer = _answer(fetch(_filled(pages.address, release.version, offset, pages.size)))
        total = _read(pages.total, answer, lambda found: read_positive(_only(found)))
        raw = _raw_records(pages.records, answer)
        end = offset + len(raw)
        return SourcePage(
            release,
            tuple(self.layout.read(one, number, release) for number, one in enumerate(raw, start=offset + 1)),
            total,
            continuation=str(end) if end < total else None,
            expected_count=min(pages.size, total - offset),
        )

    def _require_own(self, release: SourceRelease) -> None:
        if release.source != self.name:
            raise IngestError(
                f'The release is one of the source {release.source!r}, not of {self.name!r}', code='invalid_release'
            )


def _line(line: bytes, number: int) -> object:
    try:
        return read_written_json(line.decode())
    except RepeatedKeyError as error:
        raise IngestError(
            f'Record {number} has the key {shown(error.key)} twice in one object', code='invalid_record', record=number
        ) from None
    except (ValueError, RecursionError):
        raise IngestError(f'Record {number} is not JSON in UTF-8', code='invalid_record', record=number) from None


def _answer(content: bytes) -> object:
    if not isinstance(cast('object', content), bytes):
        raise IngestError('The function that fetches must return the bytes of the answer', code='invalid_page')
    try:
        try:
            return read_written_json(content.decode())
        except RepeatedKeyError as error:
            key, place = error.key, place_of_repeated_key(content.decode(), error.key)
    except (ValueError, RecursionError):
        raise IngestError('The answer of the source is not JSON in UTF-8', code='invalid_page') from None
    raise IngestError(
        f'The answer of the source has the key {shown(key)} twice in one object, in object {place} of those '
        'with this key',
        code='invalid_page',
    )


def _read[Value](path: Path, answer: object, read: Callable[[list[object]], Value]) -> Value:
    try:
        return read(path.find(answer))
    except (TypeError, ValueError):
        raise _unreadable(path) from None


def _raw_records(path: Path, answer: object) -> list[object]:
    """All entries, also those that are no records, which are refused later and never left out."""
    if not path.entries:
        return _read(path, answer, lambda found: read_list(_only(found)))
    try:
        found = path.every(answer)
    except (TypeError, ValueError):
        raise _unreadable(path) from None
    if not found:
        raise _unreadable(path)
    return found


def _unreadable(path: Path) -> IngestError:
    return IngestError(
        f'The answer of the source has no usable value at the path {path.text}', code='invalid_page', path=path.text
    )


def _only(found: list[object]) -> object:
    [value] = found
    return value


def _optional_text(answer: object, path: Path) -> str | None:
    texts = _read(path, answer, lambda found: [text for text in map(read_text, found) if text.strip()])
    match texts:
        case []:
            return None
        case [text] if is_storable(text):
            return text
        case _:
            raise _unreadable(path)


def _filled(address: str, release: str, offset: int, size: int) -> str:
    values = {'release': quote(release, safe=''), 'offset': str(offset), 'size': str(size)}
    for name, value in values.items():  # an encoded value holds no brace
        address = address.replace(f'{{{name}}}', value)
    return address
