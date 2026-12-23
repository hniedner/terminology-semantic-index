"""Snapshot schema and explicit migration of the legacy concatenated index."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import replace
from importlib import import_module
from itertools import groupby
import json
import math
import sqlite3
import struct
from typing import TYPE_CHECKING
from typing import Literal
from typing import Protocol
from typing import cast
from typing import runtime_checkable
import unicodedata
from uuid import uuid4

from .errors import IndexBuildError
from .errors import IndexCapabilityError
from .errors import IndexCompatibilityError
from .errors import IndexStorageError
from .records import IndexManifest
from .records import is_build_id

if TYPE_CHECKING:
    from pathlib import Path

    from numpy import errstate

    from .ingest import SourceRecord
    from .sources import Projection

SCHEMA_VERSION = 6
FIELD_KINDS = ('name', 'synonym', 'definition')


@runtime_checkable
class _ArrayRow(Protocol):
    def astype(self, _dtype: str, /) -> _ArrayRow: ...
    def tobytes(self) -> bytes: ...


class _FiniteMask(Protocol):
    def all(self) -> bool: ...


def vector_bytes(vector: Sequence[float]) -> bytes:
    """Round all providers consistently to the stored little-endian float32 format."""
    if isinstance(vector, _ArrayRow):  # NumPy row, not just a byte-exporting sequence
        return _array_bytes(vector)
    if not all(math.isfinite(value) for value in vector):
        raise IndexCompatibilityError('An embedding contains non-finite values')
    try:
        return struct.pack(f'<{len(vector)}f', *vector)
    except (OverflowError, struct.error):
        raise IndexCompatibilityError('An embedding value cannot be stored as float32') from None


def _array_bytes(vector: _ArrayRow) -> bytes:
    np = import_module('numpy')  # an array exists only where NumPy is installed
    isfinite: Callable[[_ArrayRow], _FiniteMask] = cast('Callable[[_ArrayRow], _FiniteMask]', np.isfinite)
    suppress_overflow = cast('type[errstate]', np.errstate)
    if not isfinite(vector).all():
        raise IndexCompatibilityError('An embedding contains non-finite values')
    with suppress_overflow(over='ignore'):
        rounded = vector.astype('<f4')
    if not isfinite(rounded).all():
        raise IndexCompatibilityError('An embedding value cannot be stored as float32')
    return rounded.tobytes()


def name_key(text: str) -> str:
    """Exact names ignore case and collapsed whitespace after Unicode NFC."""
    return ' '.join(unicodedata.normalize('NFC', text).casefold().split())


_CALLER_NOTE = 'Raised by code of the caller, not by the index store'


@contextmanager
def caller_code() -> Generator[None]:
    """Mark a database error of code that the caller supplied: it can use an SQLite file of its own."""
    try:
        yield
    except sqlite3.Error as error:
        error.add_note(_CALLER_NOTE)
        raise


def is_from_caller(error: sqlite3.Error) -> bool:
    return _CALLER_NOTE in getattr(error, '__notes__', ())


def projected(project: Projection, payload: dict[str, object], code: str) -> SourceRecord:
    try:
        with caller_code():
            record = project(payload)
    except Exception as error:
        error.add_note(f'The projection failed on record {code}')
        raise
    if record.key != code:
        raise IndexBuildError(f'The projection of record {code} names another key')
    return record


def indexed_fields(fields: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Order fields as name, synonym, definition, and embed identical text once, under the first of these kinds."""
    by_text: dict[str, str] = {}
    for kind, text in _ordered_fields(fields):
        _ = by_text.setdefault(text, kind)
    return [(kind, text) for text, kind in by_text.items()]


def _ordered_fields(fields: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    kept = sorted((field for field in fields if _is_indexed(*field)), key=lambda field: FIELD_KINDS.index(field[0]))
    if len(kept) > 1 and kept[1][0] == FIELD_KINDS[0]:
        raise IndexBuildError('A record can have only one indexed name')
    return kept


def _is_indexed(kind: str, text: str) -> bool:
    if kind not in FIELD_KINDS:
        raise IndexBuildError(f'Indexed field kinds must be one of: {", ".join(FIELD_KINDS)}')
    return bool(text.strip())


def field_name(fields: Sequence[tuple[str, str]]) -> str:
    """The name among indexed fields, or no text; a name is always the first of them."""
    return fields[0][1] if fields and fields[0][0] == FIELD_KINDS[0] else ''


def fts_table(build_id: str) -> str:
    """Only internal hexadecimal ids can form SQL identifiers, never caller input."""
    if not is_build_id(build_id):
        raise IndexStorageError('Invalid stored index build identifier')
    return f'fts_{build_id}'


def create_fts(conn: sqlite3.Connection, build_id: str) -> None:
    # Per-build FTS keeps an inactive snapshot from changing active BM25 statistics.
    _ = conn.execute(
        f'CREATE VIRTUAL TABLE {fts_table(build_id)} USING fts5('
        "code UNINDEXED, kind UNINDEXED, text, tokenize = 'unicode61')"
    )


_FIELD_TABLE = (
    'CREATE TABLE fields (id INTEGER PRIMARY KEY, build_id TEXT NOT NULL, '
    'code TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL, position INTEGER NOT NULL)'
)
_VECTOR_TABLE = (
    'CREATE TABLE concept_vectors (build_id TEXT NOT NULL, code TEXT NOT NULL, '
    'kinds BLOB NOT NULL, vector BLOB NOT NULL, PRIMARY KEY (build_id, code))'
)
_FIELD_INDEX = 'CREATE INDEX fields_concept ON fields(build_id, code)'
_VECTOR_SCAN = 'CREATE INDEX concept_vectors_scan ON concept_vectors(build_id)'
_STATUS_INDEX = 'CREATE INDEX concepts_status ON concepts(build_id, status, code)'


def create_schema(conn: sqlite3.Connection) -> None:
    statements = (
        (
            'CREATE TABLE manifests (build_id TEXT PRIMARY KEY, payload TEXT NOT NULL, '
            "active INTEGER NOT NULL DEFAULT 0, state TEXT NOT NULL DEFAULT 'complete', "
            "CHECK (active = 0 OR state = 'complete'))"
        ),
        'CREATE UNIQUE INDEX manifests_single_active ON manifests(active) WHERE active = 1',
        (
            'CREATE TABLE concepts (build_id TEXT NOT NULL, code TEXT NOT NULL, '
            'payload TEXT NOT NULL, name_key TEXT NOT NULL, status TEXT, '
            'PRIMARY KEY (build_id, code))'
        ),
        'CREATE INDEX concepts_name ON concepts(build_id, name_key)',
        _STATUS_INDEX,
        _FIELD_TABLE,
        _FIELD_INDEX,
        _VECTOR_TABLE,
        _VECTOR_SCAN,
    )
    for statement in statements:
        _ = conn.execute(statement)


def holds_index(conn: sqlite3.Connection) -> bool:
    """Whether the file already held an index of any schema, as opposed to being new and empty."""
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'manifests'").fetchone() is not None


def require_own_file(conn: sqlite3.Connection) -> None:
    """Refuse a database of something else before anything is written to it."""
    # Every schema has a manifests table with these two columns. One statement, because another opener can create the
    # store between two.
    if conn.execute(
        'SELECT 1 WHERE EXISTS (SELECT 1 FROM sqlite_master) AND '
        "(SELECT count(*) FROM pragma_table_info('manifests') WHERE name IN ('payload', 'active')) < 2"
    ).fetchone():
        raise IndexStorageError('The file is a database of something else, not an index store')


_NO_PROJECTION = 'This store has an older schema, and the source profile has no projection to migrate it'


def require_migratable(conn: sqlite3.Connection, project: Projection | None) -> None:
    """Refuse an older store before anything is written to it, its journal mode included."""
    if project is not None or not holds_index(conn):
        return
    # Another opener can create or migrate the store between two reads, so this version is the later one.
    (version,) = cast('tuple[int]', conn.execute('PRAGMA user_version').fetchone())
    if version != SCHEMA_VERSION:
        raise IndexCapabilityError(_NO_PROJECTION)


def migrate(conn: sqlite3.Connection, project: Projection | None) -> None:
    """Retain every legacy record and manifest, without relabelling its vectors."""
    if not holds_index(conn):
        create_schema(conn)
        return
    if project is None:  # an older version of the package created the store after require_migratable looked
        raise IndexCapabilityError(_NO_PROJECTION)
    if conn.execute("SELECT 1 FROM pragma_table_info('manifests') WHERE name = 'build_id'").fetchone():
        _migrate_field_vectors(conn, project)
        return
    _migrate_legacy(conn, project)


def _migrate_legacy(conn: sqlite3.Connection, project: Projection) -> None:
    _ = conn.execute('ALTER TABLE manifests RENAME TO legacy_manifests')
    _ = conn.execute('ALTER TABLE concepts RENAME TO legacy_concepts')
    for name in ('manifests_single_active', 'vector_lsh_lookup'):
        _ = conn.execute(f'DROP INDEX IF EXISTS {name}')
    for name in ('concepts_fts', 'vector_lsh'):
        _ = conn.execute(f'DROP TABLE IF EXISTS {name}')
    create_schema(conn)
    rows = list(
        _rows(conn.execute('SELECT release_version, active, payload FROM legacy_manifests ORDER BY release_version'))
    )
    selected = _legacy_active(rows)
    for row in rows:
        _migrate_build(conn, row, selected, project)
    if conn.execute(
        'SELECT 1 WHERE (SELECT COUNT(*) FROM legacy_concepts) != (SELECT COUNT(*) FROM concepts)'
    ).fetchone():
        raise IndexCompatibilityError('Legacy index has records without a manifest; repair before migration')
    _ = conn.execute('DROP TABLE legacy_concepts')
    _ = conn.execute('DROP TABLE legacy_manifests')


def _migrate_field_vectors(conn: sqlite3.Connection, project: Projection) -> None:
    """Preserve schema-5 field ids/FTS, snapshots and activation while changing vector encoding."""
    for statement in (
        'ALTER TABLE fields RENAME TO json_fields',
        'DROP INDEX fields_concept',
        _FIELD_TABLE,
        _VECTOR_TABLE,
        _VECTOR_SCAN,
    ):
        _ = conn.execute(statement)
    rows = _rows(
        conn.execute('SELECT id, build_id, code, kind, text, vector FROM json_fields ORDER BY build_id, code, id')
    )
    for build, build_rows in groupby(rows, lambda row: _text(row, 'build_id')):
        width = _legacy_field_width(conn, build)
        for code, fields in groupby(build_rows, lambda row: _text(row, 'code')):
            width = _migrate_concept_vectors(conn, build, code, fields, width)
    for statement in (
        'DROP TABLE json_fields',
        'DROP TABLE vector_lsh',
        _FIELD_INDEX,
        'ALTER TABLE concepts ADD COLUMN status TEXT',
        _STATUS_INDEX,
    ):
        _ = conn.execute(statement)
    _store_statuses(conn, project)


def _projected_row(project: Projection, row: sqlite3.Row) -> SourceRecord:
    payload = cast('dict[str, object]', json.loads(_text(row, 'payload')))
    return projected(project, payload, _text(row, 'code'))


def _store_statuses(conn: sqlite3.Connection, project: Projection) -> None:
    last = -(2**63)
    while rows := conn.execute(
        'SELECT rowid, code, payload FROM concepts WHERE rowid > ? ORDER BY rowid LIMIT 1000', (last,)
    ).fetchall():
        statuses = [
            (_projected_row(project, row).status, cast('int', row['rowid'])) for row in cast('list[sqlite3.Row]', rows)
        ]
        _ = conn.executemany('UPDATE concepts SET status = ? WHERE rowid = ?', statuses)
        last = statuses[-1][1]


def _legacy_field_width(conn: sqlite3.Connection, build: str) -> int | None:
    # A scalar subquery is NULL also for field rows that have no manifest.
    [(width,)] = cast(
        'list[tuple[object]]',
        conn.execute(
            "SELECT (SELECT json_extract(payload, '$.embedding_dimensions') FROM manifests WHERE build_id = ?)",
            (build,),
        ).fetchall(),
    )
    if width is not None and not isinstance(width, int):
        raise IndexCompatibilityError('Schema-5 manifest has invalid field vector width; repair before migration')
    return width


def _migrate_concept_vectors(
    conn: sqlite3.Connection,
    build: str,
    code: str,
    rows: Iterable[sqlite3.Row],
    width: int | None,
) -> int | None:
    vectors: list[bytes] = []
    kinds: list[int] = []
    for position, row in enumerate(rows):
        kind = _text(row, 'kind')
        vector = cast('list[float]', json.loads(_text(row, 'vector')))
        if not vector or (width is not None and len(vector) != width):
            raise IndexCompatibilityError(
                'Schema-5 field vector width does not match its build; repair before migration'
            )
        width = len(vector)  # Check the whole build without rewriting a manifest that records no width.
        _ = conn.execute(
            'INSERT INTO fields VALUES (?, ?, ?, ?, ?, ?)',
            (cast('int', row['id']), build, code, kind, _text(row, 'text'), position),
        )
        vectors.append(vector_bytes(vector))
        kinds.append(FIELD_KINDS.index(kind))
    _ = conn.execute(
        'INSERT INTO concept_vectors VALUES (?, ?, ?, ?)',
        (build, code, bytes(kinds), b''.join(vectors)),
    )
    return width


def _legacy_active(rows: list[sqlite3.Row]) -> str | None:
    active = [_text(row, 'release_version') for row in rows if cast('object', row['active'])]
    return active[-1] if active else None


def _migrate_build(conn: sqlite3.Connection, row: sqlite3.Row, active: str | None, project: Projection) -> None:
    release = _text(row, 'release_version')
    payload = cast('dict[str, object]', json.loads(_text(row, 'payload')))
    manifest = replace(
        IndexManifest.from_payload(payload),
        build_id=uuid4().hex,
        needs_rebuild=True,
        active=release == active,
    )
    if manifest.embedding_dimensions is None:
        rows = _rows(conn.execute('SELECT vector FROM legacy_concepts WHERE release_version = ? LIMIT 1', (release,)))
        vector = next(rows, None)
        if vector is not None:
            dimensions = len(cast('list[object]', json.loads(_text(vector, 'vector'))))
            manifest = replace(manifest, embedding_dimensions=dimensions)
    _ = conn.execute(
        'INSERT INTO manifests(build_id, payload, active) VALUES (?, ?, ?)',
        (manifest.build_id, json.dumps(manifest.to_dict()), int(manifest.active)),
    )
    _migrate_legacy_concepts(conn, release, manifest.build_id, project)


def _migrate_legacy_concepts(conn: sqlite3.Connection, release: str, build_id: str, project: Projection) -> None:
    rows = _rows(conn.execute('SELECT code, payload FROM legacy_concepts WHERE release_version = ?', (release,)))
    for item in rows:
        payload = _text(item, 'payload')
        record = _projected_row(project, item)
        _ = conn.execute(
            'INSERT INTO concepts VALUES (?, ?, ?, ?, ?)',
            (
                build_id,
                _text(item, 'code'),
                payload,
                name_key(field_name(indexed_fields(record.fields))),
                record.status,
            ),
        )


def _rows(cursor: sqlite3.Cursor) -> Iterator[sqlite3.Row]:
    """Storage callers set sqlite3.Row on the index connection."""
    return cast('Iterator[sqlite3.Row]', cursor)


def _text(row: sqlite3.Row, field: str) -> str:
    return cast('str', row[field])  # the index writes these columns as text


def delete_build(conn: sqlite3.Connection, build_id: str, *, state: Literal['building', 'superseded']) -> None:
    """Under the store write lock, delete only a build still in the caller's discardable state."""
    removed = conn.execute('DELETE FROM manifests WHERE build_id = ? AND state = ? AND active = 0', (build_id, state))
    if removed.rowcount == 0:
        return
    for statement in (
        'DELETE FROM concepts WHERE build_id = ?',
        'DELETE FROM fields WHERE build_id = ?',
        'DELETE FROM concept_vectors WHERE build_id = ?',
    ):
        _ = conn.execute(statement, (build_id,))
    _ = conn.execute(f'DROP TABLE IF EXISTS {fts_table(build_id)}')


@contextmanager
def build_lease(directory: Path, build_id: str) -> Generator[None]:
    """A separate SQLite lock distinguishes a running writer from a stale build.

    No lock on the index is held while embedding. SQLite releases this small
    sidecar lock even after process death, on every supported operating system.
    """
    _ = fts_table(build_id)
    path = directory / f'build-{build_id}.sqlite3'
    lock = _open_lease(path)
    try:
        yield
    finally:
        lock.close()
        path.unlink(missing_ok=True)


def _open_lease(path: Path) -> sqlite3.Connection:
    lock = None
    try:
        lock = sqlite3.connect(str(path), timeout=0)
        _ = lock.execute('BEGIN EXCLUSIVE')
    except sqlite3.Error as exc:
        if lock is not None:
            lock.close()
        if exc.sqlite_errorcode == sqlite3.SQLITE_BUSY:
            raise
        raise IndexStorageError(str(exc), index_file=path) from exc
    return lock


def clean_stale_builds(conn: sqlite3.Connection, directory: Path) -> None:
    """Called under the index write lock; a live builder keeps its private lease."""
    rows = list(_rows(conn.execute("SELECT build_id FROM manifests WHERE state = 'building'")))
    for row in rows:
        build_id = _text(row, 'build_id')
        try:
            with build_lease(directory, build_id):
                delete_build(conn, build_id, state='building')
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
