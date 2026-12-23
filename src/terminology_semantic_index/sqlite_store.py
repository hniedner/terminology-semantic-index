"""An index in one SQLite file: the store interface, with an exact scan of all vectors."""

from __future__ import annotations

from collections.abc import Generator
from collections.abc import Iterator
from contextlib import closing
from contextlib import contextmanager
from contextlib import suppress
from itertools import count
from itertools import groupby
import json
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING
from typing import cast

from .catalog import Counts
from .errors import IndexCompatibilityError
from .errors import IndexStateError
from .errors import IndexStorageError
from .records import is_build_id
from .sqlite_errors import require_sqlite
from .sqlite_errors import storage_errors
from .sqlite_scan import NO_SLOT
from .sqlite_scan import Selection
from .sqlite_scan import scan
from .storage import build_lease
from .store import BuildGoneError
from .store import CatalogConflictError
from .store import FieldRow
from .store import RecordId
from .store import RecordRow
from .store import StoredCatalog

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from .store import Candidates
    from .store import Filter
    from .store import Layout

__all__ = ['SqliteStore']

# Above 1000 while 1.0.0 is developed, so that no released version reads such a file. The released schema is 7.
SCHEMA_VERSION = 1007
# Raised by every change that alters a score or the order of equal scores.
_RANKING_VERSION = 1
_CHUNK = 2048

_SCHEMA = (
    (
        'CREATE TABLE catalog (one INTEGER PRIMARY KEY CHECK (one = 1), version INTEGER NOT NULL, '
        'document TEXT NOT NULL) STRICT'
    ),
    (
        'CREATE TABLE builds (build TEXT PRIMARY KEY, dimensions INTEGER NOT NULL, similarity TEXT NOT NULL, '
        "state TEXT NOT NULL DEFAULT 'open', totals TEXT) STRICT"
    ),
    (
        'CREATE TABLE records (id INTEGER PRIMARY KEY, build TEXT NOT NULL, key TEXT NOT NULL, source TEXT NOT NULL, '
        'payload TEXT NOT NULL) STRICT'
    ),
    'CREATE UNIQUE INDEX records_identity ON records(build, key, source)',
    # `slot` is the place of the field's vector among the vectors of its record, NULL if it has none.
    (
        'CREATE TABLE fields (id INTEGER PRIMARY KEY, record INTEGER NOT NULL, position INTEGER NOT NULL, '
        'kind INTEGER NOT NULL, text TEXT NOT NULL, searched INTEGER NOT NULL, name TEXT, slot INTEGER) STRICT'
    ),
    'CREATE UNIQUE INDEX fields_record ON fields(record, position)',
    'CREATE INDEX fields_name ON fields(name) WHERE name IS NOT NULL',
    'CREATE INDEX fields_plain ON fields(record) WHERE slot IS NULL',
    # `kinds` holds one byte for each vector. All vectors of a record are one value, because a search reads them all.
    (
        'CREATE TABLE vectors (record INTEGER PRIMARY KEY, build TEXT NOT NULL, kinds BLOB NOT NULL, '
        'vector BLOB NOT NULL) STRICT'
    ),
    'CREATE INDEX vectors_build ON vectors(build)',
    (
        'CREATE TABLE attributes (record INTEGER NOT NULL, name TEXT NOT NULL, position INTEGER NOT NULL, '
        'value TEXT NOT NULL, build TEXT NOT NULL, PRIMARY KEY (record, name, position)) STRICT, WITHOUT ROWID'
    ),
    'CREATE INDEX attributes_value ON attributes(build, name, value, record)',
)


class SqliteStore:
    """A collection in the file at ``path``. The first catalog creates the file and its directory."""

    def __init__(self, path: Path) -> None:
        require_sqlite()
        self.path: Path = Path(path)

    @property
    def location(self) -> str:
        return str(self.path)

    @property
    def ranking(self) -> str:
        return f'sqlite/{_RANKING_VERSION} search=exact'

    @property
    def window(self) -> int | None:
        return None

    # The catalog

    def catalog_version(self) -> str | None:
        stored = self._catalog('version')
        return None if stored is None else str(stored[0])

    def read_catalog(self) -> StoredCatalog | None:
        stored = self._catalog('version, document')
        return None if stored is None else StoredCatalog(str(stored[0]), cast('str', stored[1]))

    def _catalog(self, columns: str) -> tuple[object, ...] | None:
        if not self._exists():
            return None
        with self._connect() as conn:
            if _is_empty(conn):
                return None
            stored = _row(conn, f'SELECT {columns} FROM catalog')  # noqa: S608 - the names above
            if stored is None:
                raise IndexStorageError('The store has lost its catalog')
            return stored

    def _exists(self) -> bool:
        try:
            _ = self.path.stat()
        except FileNotFoundError:
            return False
        except OSError as error:
            raise IndexStorageError('The data directory is not usable', index_file=self.path) from error
        return True

    def replace_catalog(self, document: str, expected: str | None) -> str:
        if expected is None:
            return self._create_collection(document)
        if not self._exists():
            raise CatalogConflictError('The collection does not exist')
        with self._write() as conn:
            replaced = conn.execute(
                'UPDATE catalog SET version = version + 1, document = ? WHERE CAST(version AS TEXT) = ?',
                (document, expected),
            )
            if replaced.rowcount != 1:
                raise CatalogConflictError('The catalog changed since it was read')
        return str(int(expected) + 1)

    def _create_collection(self, document: str) -> str:
        self._make_directory()
        with self._connect(create=True) as conn:
            if _is_empty(conn):
                # Larger pages avoid overflow-page reads for the vectors of a record.
                _ = conn.execute('PRAGMA page_size = 65536')
                _use_wal(conn)
            _ = conn.execute('BEGIN IMMEDIATE')
            # Another process may have created the collection while this one waited for the lock.
            if not _is_empty(conn):
                raise CatalogConflictError('The collection exists already')
            for statement in _SCHEMA:
                _ = conn.execute(statement)
            _ = conn.execute('INSERT INTO catalog VALUES (1, 1, ?)', (document,))
            _ = conn.execute(f'PRAGMA user_version = {SCHEMA_VERSION}')
        return '1'

    def _make_directory(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise IndexStorageError('The data directory is not usable', index_file=self.path) from error

    # Connections

    @contextmanager
    def _connect(self, *, create: bool = False) -> Generator[sqlite3.Connection]:
        """Commit or roll back, and close."""
        # Only the first catalog creates the file: a store that disappeared is an error, not a new empty one.
        uri = f'{self.path.absolute().as_uri()}?mode={"rwc" if create else "rw"}'
        with storage_errors(self.path), closing(sqlite3.connect(uri, uri=True)) as conn, conn:
            # Closing the last connection writes a leftover log into the file. Not into a file that is refused.
            _ = conn.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, True)
            _require_schema(conn)
            _ = conn.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, False)
            yield conn

    @contextmanager
    def _read(self, build: str) -> Generator[sqlite3.Connection]:
        """One snapshot of the file, in which the build exists."""
        _ = _words(build)
        with self._connect() as conn:
            _ = conn.execute('BEGIN')
            _require_build(conn, build)
            yield conn

    @contextmanager
    def _write(self) -> Generator[sqlite3.Connection]:
        with self._connect() as conn:
            _ = conn.execute('BEGIN IMMEDIATE')
            yield conn

    # Building

    @contextmanager
    def lease(self, build_id: str) -> Generator[None]:
        _ = _words(build_id)
        self._make_directory()  # the first build takes its lease before the collection exists
        try:
            with build_lease(self.path.parent, build_id):
                yield
        except IndexStorageError as error:
            error.index_file = self.path
            raise

    def is_abandoned(self, build_id: str) -> bool:
        try:
            with self.lease(build_id):
                return True
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
            return False

    def create(self, build_id: str, layout: Layout) -> None:
        with self._write() as conn:
            if _row(conn, 'SELECT 1 FROM builds WHERE build = ?', (build_id,)) is not None:
                raise IndexStateError(f'Build {build_id} exists already')
            _ = conn.execute(
                'INSERT INTO builds(build, dimensions, similarity) VALUES (?, ?, ?)',
                (build_id, layout.dimensions, layout.similarity),
            )
            # One table for each build, so that another build does not change its word statistics. Of the tokenizers of
            # FTS5 only `ascii` leaves words alone: it splits at ASCII punctuation and spaces, and folds only A to Z.
            _ = conn.execute(f"CREATE VIRTUAL TABLE {_words(build_id)} USING fts5(words, tokenize = 'ascii')")

    def write(self, build_id: str, rows: Sequence[RecordRow]) -> None:
        _ = _words(build_id)
        try:
            with self._write() as conn:
                _require_open(conn, build_id)
                for row in rows:
                    _store_record(conn, build_id, row)
        except BaseException:
            self._spoil(build_id)
            raise

    def _spoil(self, build_id: str) -> None:
        """Remember that rows are missing. If that fails too, the counts of the build still show it."""
        with suppress(IndexStorageError), self._write() as conn:
            _ = conn.execute("UPDATE builds SET state = 'spoiled' WHERE build = ? AND state = 'open'", (build_id,))

    def finish(self, build_id: str) -> None:
        _ = _words(build_id)
        with self._write() as conn:
            _require_open(conn, build_id)
            _ = conn.execute(
                "UPDATE builds SET state = 'finished', totals = ? WHERE build = ?",
                (json.dumps(_totals(conn, build_id)), build_id),
            )

    def counts(self, build_id: str) -> Counts:
        with self._read(build_id) as conn:
            totals = _totals(conn, build_id)
            written = _row(conn, 'SELECT totals FROM builds WHERE build = ?', (build_id,))
        if written != (json.dumps(totals),):
            raise IndexStorageError(f'Build {build_id} has lost rows since it was finished')
        records, *_, fields, vectors = totals
        return Counts(records=records, fields=fields, vectors=vectors)

    def remove(self, build_id: str) -> None:
        with self._write() as conn:
            _ = conn.execute('DELETE FROM builds WHERE build = ?', (build_id,))
            _ = conn.execute('DELETE FROM fields WHERE record IN (SELECT id FROM records WHERE build = ?)', (build_id,))
            _ = conn.execute('DELETE FROM attributes WHERE build = ?', (build_id,))
            _ = conn.execute('DELETE FROM vectors WHERE build = ?', (build_id,))
            _ = conn.execute('DELETE FROM records WHERE build = ?', (build_id,))
            _ = conn.execute(f'DROP TABLE IF EXISTS {_words(build_id)}')

    # Reading

    def read(self, build_id: str, records: Iterable[RecordId]) -> Mapping[RecordId, str]:
        with self._read(build_id) as conn:
            found = {
                record: _row(
                    conn,
                    'SELECT payload FROM records WHERE build = ? AND key = ? AND source = ?',
                    (build_id, record.key, record.source),
                )
                for record in records
            }
        return {record: cast('str', row[0]) for record, row in found.items() if row is not None}

    def scan(self, build_id: str) -> Generator[RecordRow]:
        with self._read(build_id) as conn:
            rows = cast(
                'Iterable[tuple[int, str, str, str, int, str, str | None]]',
                conn.execute(
                    'SELECT r.id, r.key, r.source, r.payload, f.kind, f.text, f.name FROM records r '
                    'CROSS JOIN fields f ON f.record = r.id WHERE r.build = ? ORDER BY r.key, r.source, f.position',
                    (build_id,),
                ),
            )
            for (number, key, source, payload), fields in groupby(rows, lambda row: row[:4]):
                yield RecordRow(
                    id=RecordId(key, source),
                    payload=payload,
                    fields=tuple(
                        FieldRow(kind=kind, text=text, words=None, name=name, vector=None)
                        for *_, kind, text, name in fields
                    ),
                    attributes=_attributes(conn, number),
                )

    def exact(self, build_id: str, name: str, condition: Filter) -> Mapping[RecordId, int]:
        passes, values = _condition(build_id, condition)
        with self._read(build_id) as conn:
            rows = cast(
                'Iterable[tuple[str, str, int]]',
                conn.execute(
                    'SELECT r.key, r.source, min(f.kind) FROM fields f CROSS JOIN records r ON r.id = f.record '  # noqa: S608
                    f'WHERE f.name = ? AND r.build = ?{passes} GROUP BY r.id',
                    (name, build_id, *values),
                ),
            )
            return {RecordId(key, source): kind for key, source, kind in rows}

    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        passes, values = _condition(build_id, condition)
        matches = _matches(build_id, f'r.build = ?{passes}')
        with self._read(build_id) as conn:
            rows = conn.execute(
                f'SELECT r.key, r.source, f.kind, -bm25({_words(build_id)}) {matches}',
                (_match(words), build_id, *values),
            )
            while chunk := cast('list[tuple[str, str, int, float]]', rows.fetchmany(_CHUNK)):
                for key, source, kind, score in chunk:
                    yield RecordId(key, source), kind, score

    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        passes, values = _condition(build_id, condition)
        query = f'SELECT count(*) FROM records r WHERE r.build = ?{passes}'  # noqa: S608
        searched: tuple[str | None, ...] = ()
        table = _words(build_id)
        if words is not None or name is not None:
            query += (
                f' AND (r.id IN (SELECT f.record FROM {table} CROSS JOIN fields f ON f.id = {table}.rowid '  # noqa: S608
                f'WHERE {table} MATCH ?) OR r.id IN (SELECT record FROM fields WHERE name = ?))'
            )
            searched = (_match(words or ()), name)  # nothing is equal to NULL
        with self._read(build_id) as conn:
            (total,) = cast('tuple[int]', _row(conn, query, (build_id, *values, *searched)))
        return total

    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        passes, values = _condition(build_id, condition)
        with self._read(build_id) as conn:
            similarity, dimensions = cast(
                'tuple[str, int]', _row(conn, 'SELECT similarity, dimensions FROM builds WHERE build = ?', (build_id,))
            )
            if len(vector) != 4 * dimensions:
                raise IndexCompatibilityError('Query embedding dimensions do not match the build')
            selection = Selection(conn, f'r.build = ?{passes}', (build_id, *values))
            return scan(selection, vector, similarity, self._hits(selection, build_id, words))

    @staticmethod
    def _hits(selection: Selection, build_id: str, words: Sequence[str]) -> Iterator[tuple[int, int, int, float]]:
        if words:
            rows = selection.conn.execute(
                f'SELECT f.record, f.id, coalesce(f.slot, {NO_SLOT}), -bm25({_words(build_id)}) '
                f'{_matches(build_id, selection.condition)}',
                (_match(words), *selection.values),
            )
            while chunk := cast('list[tuple[int, int, int, float]]', rows.fetchmany(_CHUNK)):
                yield from chunk


# A damaged index can hold rows that the table lost, or the other way round. So every number is counted twice: through
# the index or the join that a search uses, and in the table.
_TOTALS = (
    'SELECT (SELECT count(*) FROM records INDEXED BY records_identity WHERE build = :build), count(r.payload), '
    '(SELECT count(*) FROM {words}), coalesce(sum(held.searched), 0), '
    '(SELECT count(*) FROM fields f INDEXED BY fields_name CROSS JOIN records r ON r.id = f.record '
    'WHERE f.name IS NOT NULL AND r.build = :build), coalesce(sum(held.names), 0), '
    '(SELECT count(*) FROM attributes INDEXED BY attributes_value WHERE build = :build), '
    '(SELECT count(*) FROM records r CROSS JOIN attributes a ON a.record = r.id WHERE r.build = :build), '
    'coalesce(sum(held.fields), 0), coalesce(sum(length(v.kinds)), 0) '
    'FROM vectors v CROSS JOIN records r ON r.id = v.record CROSS JOIN '
    '(SELECT record, count(text) AS fields, sum(searched) AS searched, count(name) AS names '
    'FROM fields GROUP BY record) held ON held.record = v.record WHERE v.build = :build'
)


def _totals(conn: sqlite3.Connection, build_id: str) -> tuple[int, ...]:
    """The numbers of records, entries of the word index, names, attributes, fields and vectors of a build."""
    found = cast('tuple[int, ...]', _row(conn, _TOTALS.format(words=_words(build_id)), {'build': build_id}))
    pairs, rest = found[:8], found[8:]
    if pairs[::2] != pairs[1::2]:
        raise IndexStorageError(f'The rows of build {build_id} do not match each other')
    return (*pairs[::2], *rest)


def _is_empty(conn: sqlite3.Connection) -> bool:
    """Whether the file holds no table, as after a creation that was interrupted."""
    return _row(conn, 'SELECT 1 FROM sqlite_master LIMIT 1') is None


def _use_wal(conn: sqlite3.Connection) -> None:
    try:
        # It returns a row; finish the statement before the write lock is taken.
        conn.execute('PRAGMA journal_mode = WAL').close()
    except sqlite3.OperationalError as error:
        # Another process creates the collection at this moment. Whoever waits for its lock finds it there.
        if error.sqlite_errorcode & 0xFF != sqlite3.SQLITE_BUSY:
            raise


def _require_schema(conn: sqlite3.Connection) -> None:
    # One statement, because another process can create the collection between two.
    version, tables, own = cast(
        'tuple[int, int, int]',
        _row(
            conn,
            'SELECT (SELECT user_version FROM pragma_user_version), count(*), '
            # `builds` is a table since schema 7, `manifests` was one before.
            "coalesce(sum(name IN ('builds', 'manifests')), 0) FROM sqlite_master",
        ),
    )
    if not tables:
        return
    if not own:
        raise IndexStorageError('The file is a database of something else, not an index store')
    if version != SCHEMA_VERSION:
        advice = 'Build the index again from the source' if version < SCHEMA_VERSION else 'Install a newer version'
        raise IndexCompatibilityError(
            f'The file has schema {version}, and this version of the package reads {SCHEMA_VERSION}. {advice}'
        )


def _row(
    conn: sqlite3.Connection, query: str, values: Sequence[object] | Mapping[str, object] = ()
) -> tuple[object, ...] | None:
    return cast('tuple[object, ...] | None', conn.execute(query, values).fetchone())


def _require_build(conn: sqlite3.Connection, build_id: str) -> None:
    if _row(conn, 'SELECT 1 FROM builds WHERE build = ?', (build_id,)) is None:
        raise BuildGoneError(f'The store holds no build {build_id}')


def _require_open(conn: sqlite3.Connection, build_id: str) -> None:
    state = _row(conn, 'SELECT state FROM builds WHERE build = ?', (build_id,))
    if state is None:
        raise BuildGoneError(f'The store holds no build {build_id}')
    if state != ('open',):
        raise IndexStateError(f'Build {build_id} is {state[0]} and takes no more records')


def _words(build_id: str) -> str:
    """The name of a table. Only a hexadecimal id can become part of a statement."""
    if not is_build_id(build_id):
        raise ValueError('A build id has 32 lowercase hexadecimal characters')
    return f'fts_{build_id}'


def _match(words: Sequence[str]) -> str:
    """A query for any of the words. Inside quotes, nothing but a quote has a meaning for FTS5."""
    return ' OR '.join('"' + word.replace('"', '""') + '"' for word in words) or '""'


def _matches(build_id: str, condition: str) -> str:
    # The order is fixed, because bm25 needs the full-text table to be the outer loop.
    table = _words(build_id)
    return (
        f'FROM {table} CROSS JOIN fields f ON f.id = {table}.rowid CROSS JOIN records r ON r.id = f.record '
        f'WHERE {table} MATCH ? AND {condition}'
    )


def _condition(build_id: str, condition: Filter) -> tuple[str, list[str]]:
    """The filter as further conditions on a record `r`, with their values."""
    query, values = '', list[str]()
    for operator, attributes in (('IN', condition.any_of), ('NOT IN', condition.none_of)):
        for name, wanted in attributes.items():
            query += (
                f' AND r.id {operator} (SELECT record FROM attributes '  # noqa: S608 - only IN or NOT IN
                'WHERE build = ? AND name = ? AND value IN (SELECT value FROM json_each(?)))'
            )
            values += [build_id, name, json.dumps(wanted)]
    return query, values


def _store_record(conn: sqlite3.Connection, build_id: str, row: RecordRow) -> None:
    record = conn.execute(
        'INSERT INTO records(build, key, source, payload) VALUES (?, ?, ?, ?)',
        (build_id, row.id.key, row.id.source, row.payload),
    ).lastrowid
    _store_vectors(conn, build_id, record, row)
    slots = count()
    for position, field in enumerate(row.fields):
        slot = None if field.vector is None else next(slots)
        _store_field(conn, build_id, (record, position, slot), field)
    _ = conn.executemany(
        'INSERT INTO attributes(record, name, position, value, build) VALUES (?, ?, ?, ?, ?)',
        [
            (record, name, position, value, build_id)
            for name, values in row.attributes.items()
            for position, value in enumerate(values)
        ],
    )


def _store_vectors(conn: sqlite3.Connection, build_id: str, record: int | None, row: RecordRow) -> None:
    embedded = [(field.kind, field.vector) for field in row.fields if field.vector is not None]
    _ = conn.execute(
        'INSERT INTO vectors VALUES (?, ?, ?, ?)',
        (record, build_id, bytes(kind for kind, _ in embedded), b''.join(vector for _, vector in embedded)),
    )


def _store_field(
    conn: sqlite3.Connection, build_id: str, place: tuple[int | None, int, int | None], field: FieldRow
) -> None:
    number = conn.execute(
        'INSERT INTO fields(record, position, slot, kind, text, searched, name) VALUES (?, ?, ?, ?, ?, ?, ?)',
        (*place, field.kind, field.text, field.words is not None, field.name),
    ).lastrowid
    if field.words is not None:
        _ = conn.execute(
            f'INSERT INTO {_words(build_id)}(rowid, words) VALUES (?, ?)',  # noqa: S608
            (number, ' '.join(field.words)),
        )


def _attributes(conn: sqlite3.Connection, record: int) -> dict[str, tuple[str, ...]]:
    rows = cast(
        'Iterable[tuple[str, str]]',
        conn.execute('SELECT name, value FROM attributes WHERE record = ? ORDER BY name, position', (record,)),
    )
    return {name: tuple(value for _, value in values) for name, values in groupby(rows, lambda row: row[0])}
