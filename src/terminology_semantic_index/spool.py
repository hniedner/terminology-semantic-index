"""Records of a build in a private temporary file, because a store is not written while it is read."""

from __future__ import annotations

from contextlib import closing
from contextlib import contextmanager
from itertools import chain
import json
from tempfile import TemporaryFile
from typing import TYPE_CHECKING
from typing import cast

from .entries import Entry
from .errors import IndexStorageError
from .searching import read_payload
from .store import RecordId
from .words import is_storable

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Iterable
    from collections.abc import Iterator
    from typing import TextIO

    from .catalog import Manifest
    from .store import RecordRow
    from .store import Store

__all__ = ['spooled', 'stored_entries']

type _Line = tuple[list[str], str, list[tuple[int, str]], dict[str, list[str]]]


def stored_entries(store: Store, manifest: Manifest) -> Generator[Entry]:
    """The records of a build as they were prepared for it, or an error at the end if some are lost."""
    records = fields = 0
    with closing(store.scan(manifest.build_id)) as rows:
        for row in rows:
            records, fields = records + 1, fields + len(row.fields)
            yield _entry(store, manifest, row)
    if manifest.counts is not None and (records, fields) != (manifest.counts.records, manifest.counts.fields):
        raise IndexStorageError(f'Build {manifest.build_id} has lost records or texts', location=store.location)


def _entry(store: Store, manifest: Manifest, row: RecordRow) -> Entry:
    texts = tuple((field.kind, field.text) for field in row.fields)
    if row.id.source not in manifest.profile.policies:
        raise IndexStorageError('Stored records have an unknown source', location=store.location)
    if not all(0 <= kind < len(manifest.profile.kinds) for kind, _ in texts):
        raise IndexStorageError('Stored fields have an unknown kind', location=store.location)
    _require_storable(store, row)
    _ = read_payload(store, row.payload)
    return Entry(row.id, row.payload, texts, row.attributes)


def _require_storable(store: Store, row: RecordRow) -> None:
    texts = chain(row.id, (field.text for field in row.fields), *row.attributes.values())
    if not all(map(is_storable, texts)):
        raise IndexStorageError('A stored text holds a character that no build writes', location=store.location)


@contextmanager
def spooled(entries: Iterable[Entry]) -> Generator[Iterator[Entry]]:
    """Read all entries first, and then give them again."""
    with TemporaryFile(mode='w+t', encoding='utf-8') as file:
        for entry in entries:
            _ = file.write(json.dumps((entry.id, entry.payload, entry.texts, dict(entry.attributes))) + '\n')
        _ = file.seek(0)
        yield _entries(file)


def _entries(file: TextIO) -> Iterator[Entry]:
    # Only this module writes the file; JSON gives tuples back as lists.
    for line in file:
        (key, source), payload, texts, attributes = cast('_Line', json.loads(line))
        yield Entry(
            RecordId(key, source),
            payload,
            tuple((kind, text) for kind, text in texts),
            {name: tuple(values) for name, values in attributes.items()},
        )
