"""Records of a build in a private temporary file, because a store is not written while it is read."""

from __future__ import annotations

from contextlib import closing
from contextlib import contextmanager
import json
from tempfile import TemporaryFile
from typing import TYPE_CHECKING
from typing import cast

from .catalog import Counts
from .entries import Entry
from .entries import embedded_kinds
from .entries import is_prepared
from .errors import IndexStorageError
from .profile import has_kind
from .searching import read_payload
from .store import RecordId

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Iterator
    from typing import TextIO

    from .catalog import Manifest
    from .profile import Profile
    from .store import RecordRow
    from .store import Store

__all__ = ['spooled', 'stored_entries']

type _Line = tuple[list[str], str, list[tuple[int, str]], dict[str, list[str]]]


def stored_entries(store: Store, manifest: Manifest) -> Generator[Entry]:
    """The records of a build as they were prepared for it, or an error at the end if some are lost."""
    before, found = None, Counts(records=0, fields=0, vectors=0)
    with closing(store.scan(manifest.build_id)) as rows:
        for row in rows:
            if row.id == before:  # in their order, so an equal one comes next
                raise IndexStorageError('A stored record is there twice', location=store.location)
            entry = _entry(store, manifest, row)
            before, found = row.id, _with(found, entry, manifest.profile)
            yield entry
    if manifest.counts not in {None, found}:
        raise IndexStorageError(f'Build {manifest.build_id} has lost records or texts', location=store.location)


def _with(found: Counts, entry: Entry, profile: Profile) -> Counts:
    return Counts(
        records=found.records + 1,
        fields=found.fields + len(entry.texts),
        vectors=found.vectors + len(embedded_kinds(entry, profile)),
    )


def _entry(store: Store, manifest: Manifest, row: RecordRow) -> Entry:
    _require_known(store, manifest.profile, row)
    entry = Entry(row.id, row.payload, tuple((field.kind, field.text) for field in row.fields), row.attributes)
    if not is_prepared(entry, manifest.profile):
        raise IndexStorageError('A stored record is not as a build writes it', location=store.location)
    _ = read_payload(store, row.payload)
    return entry


def _require_known(store: Store, profile: Profile, row: RecordRow) -> None:
    if row.id.source not in profile.policies:
        raise IndexStorageError('Stored records have an unknown source', location=store.location)
    if not all(has_kind(profile, field.kind) for field in row.fields):
        raise IndexStorageError('Stored fields have an unknown kind', location=store.location)


@contextmanager
def spooled(entries: Generator[Entry]) -> Generator[Iterator[Entry]]:
    """Read all entries, closing the owned iterator even if writing the file fails."""
    with closing(entries), TemporaryFile(mode='w+t', encoding='utf-8') as file:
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
