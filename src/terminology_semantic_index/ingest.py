"""Source records at the index ingestion boundary, before storage projection."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field
from datetime import UTC
from datetime import datetime
import json
from reprlib import recursive_repr
from tempfile import TemporaryFile
from typing import TextIO
from typing import TypedDict
from typing import cast
from typing import override

from .errors import SemanticIndexError
from .errors import shown

__all__ = [
    'DuplicateKeyError',
    'IngestError',
    'SourcePage',
    'SourceRecord',
    'SourceRelease',
    'reconcile_pages',
]


def utc_now() -> str:
    """The time in UTC, as a manifest and a release state it."""
    return datetime.now(UTC).isoformat().replace('+00:00', 'Z')


@dataclass(frozen=True, slots=True)
class SourceRelease:
    """The versioned identity and optional release date supplied by a source.

    Reconciliation compares only source and version. The date remains available
    to consumers that write the snapshot's release metadata. ``retrieved_at`` is
    the time at which reading the release began.
    """

    source: str
    version: str
    date: str | None = None
    retrieved_at: str | None = None

    @override
    @recursive_repr()
    def __repr__(self) -> str:
        return (
            f'{type(self).__qualname__}(source={self.source!r}, version={self.version!r}, date={self.date!r}, '
            f'retrieved_at={self.retrieved_at!r})'
        )


@dataclass(frozen=True, slots=True)
class SourceRecord:
    key: str
    fields: tuple[tuple[str, str], ...]
    payload: dict[str, object] = field(default_factory=dict)
    source: str | None = None
    attributes: Mapping[str, tuple[str, ...]] = field(default_factory=dict[str, tuple[str, ...]])


@dataclass(frozen=True, slots=True)
class SourcePage:
    release: SourceRelease
    records: tuple[SourceRecord, ...]
    total: int
    continuation: str | None = None
    expected_count: int | None = None


class IngestError(SemanticIndexError, ValueError):  # pyright: ignore[reportUnsafeMultipleInheritance]
    """The supplied pages do not establish a complete, single-source release.

    ``incomplete_release``: the pages do not add up, so read them again. ``invalid_record``: a record is refused as
    it is. ``invalid_release``: the release that was asked for is blank or of another source.
    """

    code: str = 'incomplete_release'


class DuplicateKeyError(IngestError):
    """One key appears twice in the release."""

    code: str = 'duplicate_key'


def _validate_page(page: SourcePage, release: SourceRelease) -> None:
    if (page.release.source, page.release.version) != (release.source, release.version):
        raise IngestError('index page source or version did not match the selected release')
    if page.expected_count is not None and len(page.records) != page.expected_count:
        raise IngestError('index page was incomplete or exceeded its total; retry the build')


def _append(records: tuple[SourceRecord, ...], seen: set[str], spool: TextIO) -> None:
    for record in records:
        if not record.key:
            raise IngestError('index page contains a missing record key', code='invalid_record')
        if record.key in seen:
            raise DuplicateKeyError('index pages contain a duplicate record key')
        _require_tuples(record)
        seen.add(record.key)
        _ = spool.write(_line(record) + '\n')


def _line(record: SourceRecord) -> str:
    try:
        if not has_text_keys(record.payload):
            raise _refused(record, 'has a key that is no text')
        return json.dumps(_record_fields(record))
    except IngestError:
        raise
    except (TypeError, ValueError):  # whose text and notes can hold a part of the payload
        raise _refused(record, 'is not JSON') from None
    except RecursionError:
        raise _refused(record, 'is nested too deeply') from None


def _refused(record: SourceRecord, reason: str) -> IngestError:
    return IngestError(f'The payload of record {shown(record.key)} {reason}', code='invalid_record')


def has_text_keys(value: object) -> bool:
    """``json`` writes the key 1 as ``'1'``, so the payload would not come back as it was."""
    if isinstance(value, dict):
        members = cast('dict[object, object]', value)
        return all(isinstance(key, str) for key in members) and all(map(has_text_keys, members.values()))
    return not isinstance(value, list | tuple) or all(map(has_text_keys, cast('Sequence[object]', value)))


def _require_tuples(record: SourceRecord) -> None:
    for name, values in record.attributes.items():
        if isinstance(values, (str, Mapping)):  # JSON would give back the characters of one, and the keys of the other
            raise IngestError(f'the attribute {shown(name)} of a record needs a tuple of texts', code='invalid_record')


def _check_end(page: SourcePage, size: int, cursors: set[str]) -> None:
    cursor = page.continuation
    if cursor is not None:
        _require_progress(cursor, page.records, cursors)
    if size > page.total or (cursor is None) != (size == page.total):
        raise IngestError('index page was incomplete or exceeded its total; retry the build')


def _require_progress(cursor: str, records: tuple[SourceRecord, ...], cursors: set[str]) -> None:
    if not cursor or cursor in cursors or not records:
        raise IngestError('index page continuation stalled before completion')


def _check_total(total: int, expected: int) -> None:
    if type(total) is not int or total < 1:
        raise IngestError('index search page has no positive integer total')
    if total != expected:
        raise IngestError('index page total changed during the build; retry the build')


def _reconcile(
    release: SourceRelease,
    read_page: Callable[[str | None], SourcePage],
    spool: TextIO,
    progress: Callable[[int, int, int], None] | None,
) -> None:
    seen: set[str] = set()
    cursors: set[str] = set()
    page = read_page(None)
    total = page.total
    pages = 0
    while True:
        _check_total(page.total, total)
        _validate_page(page, release)
        _append(page.records, seen, spool)
        _check_end(page, len(seen), cursors)
        pages += 1
        _progress(progress, pages, len(seen), total)
        if page.continuation is None:
            return
        cursors.add(page.continuation)
        page = read_page(page.continuation)


def _progress(callback: Callable[[int, int, int], None] | None, pages: int, size: int, total: int) -> None:
    if callback and (pages % 10 == 0 or size == total):
        callback(pages, size, total)


class _RecordFields(TypedDict):
    key: str
    fields: Sequence[Sequence[str]]
    payload: dict[str, object]
    source: str | None
    attributes: Mapping[str, Sequence[str]]


def _record_fields(record: SourceRecord) -> _RecordFields:
    return {
        'key': record.key,
        'fields': record.fields,
        'payload': record.payload,
        'source': record.source,
        'attributes': dict(record.attributes),
    }


def _record(line: str) -> SourceRecord:
    # Only _append writes this private spool; JSON restores tuples as arrays.
    record = cast('_RecordFields', json.loads(line))
    return SourceRecord(
        record['key'],
        tuple((label, text) for label, text in record['fields']),
        record['payload'],
        record['source'],
        {name: tuple(values) for name, values in record['attributes'].items()},
    )


@contextmanager
def reconcile_pages(
    release: SourceRelease,
    read_page: Callable[[str | None], SourcePage],
    *,
    progress: Callable[[int, int, int], None] | None = None,
) -> Generator[Iterator[SourceRecord]]:
    """Expose records only after every page reconciles, without opening an index."""
    if not release.source.strip() or not release.version.strip():
        raise IngestError('index source and release version must be pinned', code='invalid_release')
    with TemporaryFile(mode='w+t', encoding='utf-8') as spool:
        _reconcile(release, read_page, spool, progress)
        _ = spool.seek(0)
        yield (_record(line) for line in spool)
