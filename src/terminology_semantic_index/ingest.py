"""Source records at the index ingestion boundary, before storage projection."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterable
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
from .words import is_pair
from .words import own_texts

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
    it is. ``invalid_release``: the release that was asked for is blank, of another
    source or no ``SourceRelease``. ``invalid_page``: the answer is not what the source file says, or no ``SourcePage``.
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


def _append(records: tuple[SourceRecord, ...], source: str, seen: set[str], spool: TextIO) -> None:
    for record in records:
        _require_of_release(record, source)
        if record.key in seen:
            raise DuplicateKeyError('index pages contain a duplicate record key')
        seen.add(record.key)
        _ = spool.write(_line(record) + '\n')


def _require_of_release(record: SourceRecord, source: str) -> None:
    """A record with a key, which names no other source than that of the release."""
    _require_record(record)
    if not record.key:
        raise IngestError('index page contains a missing record key', code='invalid_record')
    if record.source is not None and record.source != source:
        raise _wrong(record, 'names another source than its page release')


def _require_record(record: SourceRecord) -> None:
    if not isinstance(cast('object', record), SourceRecord):
        raise IngestError('A record of a page must be a SourceRecord', code='invalid_record')
    if not isinstance(cast('object', record.key), str):
        raise IngestError('A record of a page has a key that is no text', code='invalid_record')
    if not isinstance(cast('object', record.payload), dict):
        raise _wrong(record, 'has a payload that is no dictionary')
    if not isinstance(cast('object', record.source), str | None):
        raise _wrong(record, 'has a source that is no text')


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


def _wrong(record: SourceRecord, reason: str) -> IngestError:
    return IngestError(f'Record {shown(record.key)} {reason}', code='invalid_record')


def _own_fields(record: SourceRecord) -> list[tuple[str, str]]:
    given = cast('object', record.fields)
    pairs = list(record.fields) if isinstance(given, Iterable) else [None]
    if not all(map(_is_pair_of_texts, pairs)):
        raise _wrong(record, 'needs pairs of a kind and a text as its fields')
    return [(kind, text) for kind, text in cast('list[tuple[str, str]]', pairs)]


def _is_pair_of_texts(pair: object) -> bool:
    return is_pair(pair) and all(isinstance(one, str) for one in cast('Iterable[object]', pair))


def _own_attributes(record: SourceRecord) -> dict[str, tuple[str, ...]]:
    """The values as a build takes them, because JSON knows no set and would give a text back as its characters."""
    if not isinstance(cast('object', record.attributes), Mapping):
        raise _wrong(record, 'needs a mapping of names to texts as its attributes')
    if not all(isinstance(name, str) for name in cast('Iterable[object]', record.attributes)):
        raise _wrong(record, 'has an attribute whose name is no text')
    return {name: _own_values(name, values) for name, values in record.attributes.items()}


def _own_values(name: str, values: object) -> tuple[str, ...]:
    texts = own_texts(values)
    if texts is None:
        raise IngestError(
            f'the attribute {shown(name)} of a record needs texts in a tuple, a list or a set', code='invalid_record'
        )
    return texts


def _check_end(page: SourcePage, size: int, cursors: set[str], *, advanced: bool) -> None:
    cursor = page.continuation
    if _is_stalled(cursor, cursors, advanced=advanced):
        raise IngestError('index page continuation stalled before completion')
    if size > page.total or (cursor is None) != (size == page.total):
        raise IngestError('index page was incomplete or exceeded its total; retry the build')


def _is_stalled(cursor: str | None, cursors: set[str], *, advanced: bool) -> bool:
    """Whether more pages are announced, but the cursor or the records do not lead further."""
    return cursor is not None and (not cursor or cursor in cursors or not advanced)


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
    page = _page(read_page, None)
    total = page.total
    pages = 0
    while True:
        _check_total(page.total, total)
        _validate_page(page, release)
        before = len(seen)
        _append(page.records, release.source, seen, spool)
        _check_end(page, len(seen), cursors, advanced=len(seen) > before)
        pages += 1
        _progress(progress, pages, len(seen), total)
        if page.continuation is None:
            return
        cursors.add(page.continuation)
        page = _page(read_page, page.continuation)


def _page(read_page: Callable[[str | None], SourcePage], cursor: str | None) -> SourcePage:
    page = read_page(cursor)
    given = cast('object', page)
    if not (
        isinstance(given, SourcePage)
        and isinstance(cast('object', given.release), SourceRelease)
        and isinstance(cast('object', given.continuation), str | None)
        and _can_be_read(given)
    ):
        raise IngestError(
            'read_page must return a SourcePage with its release, its records and a text or None as its continuation. '
            'To be compared with expected_count, the records need a length',
            code='invalid_page',
        )
    return page


def _can_be_read(page: SourcePage) -> bool:
    is_counted = page.expected_count is None or hasattr(page.records, '__len__')
    return is_counted and any(hasattr(page.records, way) for way in ('__iter__', '__getitem__'))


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
        'fields': _own_fields(record),
        'payload': record.payload,
        'source': record.source,
        'attributes': _own_attributes(record),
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


def require_pinned_release(release: SourceRelease) -> None:
    if not isinstance(cast('object', release), SourceRelease):
        raise IngestError('The release must be a SourceRelease', code='invalid_release')
    _require_names((release.source, release.version))


def _require_names(names: tuple[str, str]) -> None:
    if not all(isinstance(cast('object', name), str) for name in names):
        raise IngestError('The source and version of a release must be texts', code='invalid_release')
    if not all(name.strip() for name in names):
        raise IngestError('index source and release version must be pinned', code='invalid_release')


@contextmanager
def reconcile_pages(
    release: SourceRelease,
    read_page: Callable[[str | None], SourcePage],
    *,
    progress: Callable[[int, int, int], None] | None = None,
) -> Generator[Iterator[SourceRecord]]:
    """Expose records only after every page reconciles, without opening an index."""
    require_pinned_release(release)
    with TemporaryFile(mode='w+t', encoding='utf-8') as spool:
        _reconcile(release, read_page, spool, progress)
        _ = spool.seek(0)
        yield (_record(line) for line in spool)
