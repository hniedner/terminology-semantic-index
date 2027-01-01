"""An index in one SQLite file: the store interface, with an exact scan of all vectors."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Generator
from collections.abc import Iterator
from contextlib import closing
from contextlib import contextmanager
from contextlib import suppress
from itertools import count
from itertools import groupby
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING
from typing import Literal
from typing import NamedTuple
from typing import cast
from uuid import uuid4

from .addresses import is_no_file
from .catalog import Counts
from .completion import NameMatch
from .completion import NameRow
from .completion import after_prefix
from .completion import enough_word_starts
from .completion import first_names
from .embeddings import SIMILARITIES
from .errors import IndexCapabilityError
from .errors import IndexCompatibilityError
from .errors import IndexStateError
from .errors import IndexStorageError
from .errors import StoreLockedError
from .published_sqlite import PublishedFile
from .sqlite_errors import repeated
from .sqlite_errors import require_sqlite
from .sqlite_errors import storage_errors
from .sqlite_errors import wal_reset_bug
from .sqlite_scan import NO_SLOT
from .sqlite_scan import Selection
from .sqlite_scan import require_right_products
from .sqlite_scan import scan
from .sqlite_turns import rows_of
from .store import CatalogConflictError
from .store import FieldRow
from .store import PageField
from .store import RecordId
from .store import RecordRow
from .store import StoredCatalog
from .store import gone
from .store import require_build_id

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence

    import numpy as np

    from .store import Candidates
    from .store import Filter
    from .store import Layout

__all__ = ['SqliteStore']

# 1 to 6 are those of the original code. 1.0.0 was developed under numbers above 1000, which no version reads.
SCHEMA_VERSION = 7
_DEVELOPMENT = 1000
# Raised by every change that alters a score or the order of equal scores.
_RANKING_VERSION = 1
# No vector has as many numbers. SQLite could not take their bytes as a value of a statement.
_NO_WIDTH = 2**31
# How long a writer waits for another one. The longest transaction removes a build, which takes seconds.
_PATIENCE = 60.0
_PUBLISHED_PATIENCE = 5.0
# Processes that create the same file at once can disturb each other, but one of them always comes through.
_ATTEMPTS = 20

# Numbers of builds and records are never used again, so rows that a lost one left are in nobody's way. `build` is the
# number of a build in this file. Every table and index starts with it or can be found by it, so that the rows of other
# builds cost nothing, and a removal finds the rows of a damaged build.
_SCHEMA = (
    (
        'CREATE TABLE catalog (one INTEGER PRIMARY KEY CHECK (one = 1), version TEXT NOT NULL, '
        'document TEXT NOT NULL) STRICT'
    ),
    (
        'CREATE TABLE builds (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE, '
        "dimensions INTEGER NOT NULL, similarity TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'open', totals TEXT) STRICT"
    ),
    (
        'CREATE TABLE records (id INTEGER PRIMARY KEY AUTOINCREMENT, build INTEGER NOT NULL, key TEXT NOT NULL, '
        'source TEXT NOT NULL, payload TEXT NOT NULL) STRICT'
    ),
    'CREATE UNIQUE INDEX records_identity ON records(build, key, source)',
    # `slot` is the place of the field's vector among the vectors of its record, NULL if it has none.
    (
        'CREATE TABLE fields (id INTEGER PRIMARY KEY, build INTEGER NOT NULL, record INTEGER NOT NULL, '
        'position INTEGER NOT NULL, kind INTEGER NOT NULL, text TEXT NOT NULL, searched INTEGER NOT NULL, name TEXT, '
        'slot INTEGER) STRICT'
    ),
    'CREATE UNIQUE INDEX fields_record ON fields(build, record, position)',
    'CREATE INDEX fields_name ON fields(build, name, record) WHERE name IS NOT NULL',
    'CREATE INDEX fields_plain ON fields(build, record) WHERE slot IS NULL',
    # `kinds` holds one byte for each vector. All vectors of a record are one value, because a search reads them all.
    (
        'CREATE TABLE vectors (record INTEGER PRIMARY KEY, build INTEGER NOT NULL, kinds BLOB NOT NULL, '
        'vector BLOB NOT NULL) STRICT'
    ),
    'CREATE INDEX vectors_build ON vectors(build)',
    (
        'CREATE TABLE attributes (build INTEGER NOT NULL, record INTEGER NOT NULL, name TEXT NOT NULL, '
        'position INTEGER NOT NULL, value TEXT NOT NULL, PRIMARY KEY (build, record, name, position)) '
        'STRICT, WITHOUT ROWID'
    ),
    'CREATE INDEX attributes_value ON attributes(build, name, value, record)',
)
_TABLES = ('fields', 'attributes', 'vectors', 'records')

# What a connection is for. `create` may make the file, and begins its transaction itself.
type _Use = Literal['read', 'write', 'create']


# The types of all values that a statement gets.
_BOUND = (str, int, float, bytes, bool, type(None))


class SqliteStore:
    """A collection in the file at ``path``. With ``published``, read only and verify the receipt's SHA-256."""

    def __init__(self, path: Path, *, published: str | None = None) -> None:
        require_sqlite()
        try:
            named = Path(path)
        except TypeError:
            raise ValueError('The path of a store is a `Path` or a text') from None
        if is_no_file(os.fspath(path), Path()):  # or else an error, and a new file, would have it as its name
            raise ValueError('The path of a store is that of a file, and this is the address of a server')
        if not named.name:
            raise ValueError('The path of a store names a file')
        self.path: Path = named.absolute()
        self._published: PublishedFile | None = None if published is None else PublishedFile(self.path, published)
        self._failed: set[str] = set()

    @property
    def location(self) -> str:
        return str(self.path)

    @property
    def ranking(self) -> str:
        return f'sqlite/{_RANKING_VERSION} search=exact'

    @property
    def window(self) -> int | None:
        return None

    def danger(self) -> str | None:
        return wal_reset_bug()

    def _require_writable(self) -> None:
        if self._published is not None:
            raise IndexCapabilityError('A published SQLite store can only be read')

    # The catalog

    def catalog_version(self) -> str | None:
        stored = self._catalog("''")
        return None if stored is None else stored.version

    def read_catalog(self) -> StoredCatalog | None:
        return self._catalog('document')

    def _catalog(self, document: str) -> StoredCatalog | None:
        # As a whole: only the pages written last are still in the log, and the catalog is among them.
        if self._published is not None or self._exists():
            return repeated(lambda: self._stored_catalog(document))
        return None

    def _stored_catalog(self, document: str) -> StoredCatalog | None:
        with self._connect('read') as conn:
            if _is_empty(conn):
                return None
            stored = _row(conn, f'SELECT version, {document} FROM catalog')  # noqa: S608 - from above
        if stored is None:
            raise IndexStorageError('The store has lost its catalog', location=str(self.path))
        return StoredCatalog(*cast('tuple[str, str]', stored))

    def _exists(self, file: Path | None = None) -> bool:
        try:
            _ = (file or self.path).stat()
        except FileNotFoundError:
            return False
        except OSError as error:
            raise self._unusable() from error
        return True

    def _unusable(self) -> IndexStorageError:
        return IndexStorageError('The data directory is not usable', location=str(self.path))

    def replace_catalog(self, document: str, expected: str | None) -> str:
        self._require_writable()
        if expected is None:
            return self._create_collection(document)
        if not self._exists():
            raise CatalogConflictError('The collection does not exist')
        return repeated(lambda: self._replaced(document, expected))

    def _replaced(self, document: str, expected: str) -> str:
        version = _new_version()
        with self._write() as conn:
            if _is_empty(conn):
                raise CatalogConflictError('The collection does not exist')
            replaced = conn.execute(
                'UPDATE catalog SET version = ?, document = ? WHERE version = ?', (version, document, expected)
            )
            if replaced.rowcount != 1:
                raise CatalogConflictError('The catalog changed since it was read')
        return version

    def _create_collection(self, document: str) -> str:
        self._make_directory()
        version = _new_version()
        for _ in range(_ATTEMPTS):
            if self._created(version, document):
                return version
        raise StoreLockedError('Another program uses the new file; try again', location=str(self.path))

    def _created(self, version: str, document: str) -> bool:
        """Whether the file was free to become this collection."""
        with self._connect('create') as conn:
            has_log = _is_empty(conn) and self._prepare_file(conn)
            _ = conn.execute('BEGIN IMMEDIATE')
            # Another process may have created the collection while this one waited for the lock.
            if not _is_empty(conn):
                raise CatalogConflictError('The collection exists already')
            if not has_log:
                return False
            for statement in _SCHEMA:
                _ = conn.execute(statement)
            _ = conn.execute('INSERT INTO catalog VALUES (1, ?, ?)', (version, document))
            _ = conn.execute(f'PRAGMA user_version = {SCHEMA_VERSION}')
        return True

    def _prepare_file(self, conn: sqlite3.Connection) -> bool:
        """Whether the new file now has a write-ahead log, which lets others read while one writes."""
        # Larger pages avoid overflow pages for the vectors of a record.
        _ = conn.execute('PRAGMA page_size = 65536')
        try:
            is_logged = conn.execute('PRAGMA journal_mode = WAL').fetchall() == [('wal',)]
        except sqlite3.OperationalError as error:
            # Another process creates the collection at this moment. Whoever waits for its lock finds it there.
            if error.sqlite_errorcode & 0xFF != sqlite3.SQLITE_BUSY:
                raise
            return False
        if not is_logged:
            raise IndexStorageError('SQLite can keep no write-ahead log here', location=str(self.path))
        return True

    def _make_directory(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise IndexStorageError('The data directory is not usable', location=str(self.path)) from error

    # Connections

    @contextmanager
    def _connect(self, use: _Use) -> Generator[sqlite3.Connection]:
        """Commit or roll back, and close."""
        with storage_errors(self.path), closing(repeated(lambda: self._open(use))) as conn, conn:
            try:
                yield conn
            finally:
                if self._published is not None:
                    self._published.check()

    def _open(self, use: _Use) -> sqlite3.Connection:
        # Only the first catalog creates the file: a store that disappeared is an error, not a new empty one.
        _require_plain_types()
        published = self._published
        if published is None:
            require_one_name(self.path, use)
            uri = f'{self.path.as_uri()}?mode={"rwc" if use == "create" else "rw"}'
            # One thread after another can take the rows of a read. No connection is used in two at once.
            conn = sqlite3.connect(uri, uri=True, timeout=_PATIENCE, check_same_thread=False)
        else:
            conn = self._open_published(published)
        try:
            _begin(conn, use)
        except BaseException:
            conn.close()
            raise
        return conn

    def _open_published(self, published: PublishedFile) -> sqlite3.Connection:
        published.check()
        try:
            conn = sqlite3.connect(
                f'{self.path.as_uri()}?mode=ro', uri=True, timeout=_PUBLISHED_PATIENCE, check_same_thread=False
            )
        except sqlite3.Error:
            published.check()
            raise
        try:
            published.check()
        except BaseException:
            conn.close()
            raise
        return conn

    @contextmanager
    def _read(self, build_id: str) -> Generator[tuple[sqlite3.Connection, int]]:
        """One snapshot of the file, and the number of the build in it."""
        _ = _words(build_id)
        with self._connect('read') as conn:
            yield conn, _number(conn, build_id)

    @contextmanager
    def _write(self) -> Generator[sqlite3.Connection]:
        with self._connect('write') as conn:
            yield conn

    # Building

    def _lease_file(self, build_id: str) -> Path:
        """Beside the real file, so that every link to it leads to the same lease."""
        _ = _words(build_id)
        file = self.path.resolve()
        return file.with_name(f'{file.name}.{build_id}.lease')

    @contextmanager
    def lease(self, build_id: str) -> Generator[None]:
        """A lock on a file of its own. SQLite gives it back when the process dies, on every operating system."""
        self._require_writable()
        file = self._lease_file(build_id)
        self._make_directory()  # the first build takes its lease before the collection exists
        taken = False
        try:
            with self._locked(file, 'rwc') as taken:
                if not taken:
                    raise IndexStateError(f'Another process holds the lease of build {build_id}')
                yield
        finally:
            if taken:
                _delete(file)

    def is_abandoned(self, build_id: str) -> bool:
        file = self._lease_file(build_id)
        if self._published is not None or not self._exists(file):
            # No builder can hold a lease in a published snapshot.
            return True
        return self._is_lease_free(file)

    def _is_lease_free(self, file: Path) -> bool:
        """Whether nobody holds the lock of this lease: it is taken for a moment to find out."""
        try:
            with self._locked(file, 'rw') as taken:
                return taken
        except IndexStorageError:
            if self._exists(file):
                raise
            return True  # the owner has just finished

    @contextmanager
    def _locked(self, file: Path, mode: str) -> Generator[bool]:
        """Try to lock the file; close the connection even if acquisition is interrupted."""
        with storage_errors(self.path):
            lock = sqlite3.connect(f'{file.as_uri()}?mode={mode}', uri=True, timeout=0)
        with closing(lock):
            with storage_errors(self.path):
                try:
                    _ = lock.execute('BEGIN EXCLUSIVE')
                except sqlite3.Error as error:
                    if error.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                        raise
                    taken = False
                else:
                    taken = True
            yield taken

    def create(self, build_id: str, layout: Layout) -> None:
        self._require_writable()
        table = _words(build_id)
        with self._write() as conn:
            if _row(conn, 'SELECT 1 FROM builds WHERE name = ?', (build_id,)) is not None:
                raise IndexStateError(f'Build {build_id} exists already')
            _ = conn.execute(
                'INSERT INTO builds(name, dimensions, similarity) VALUES (?, ?, ?)',
                (build_id, layout.dimensions, layout.similarity),
            )
            # One table for each build, so that another build does not change its word statistics. Of the tokenizers of
            # FTS5 only `ascii` leaves words alone: it splits at ASCII punctuation and spaces, and folds only A to Z.
            _ = conn.execute(f"CREATE VIRTUAL TABLE {table} USING fts5(words, tokenize = 'ascii')")
        self._failed.discard(build_id)  # from a write before the build existed

    def write(self, build_id: str, rows: Sequence[RecordRow]) -> None:
        self._require_writable()
        _ = _words(build_id)
        try:
            with self._write() as conn:
                build = self._require_open(conn, build_id)
                for row in rows:
                    _store_record(conn, build_id, build, row)
        except BaseException:
            self._spoil(build_id)
            raise

    def _spoil(self, build_id: str) -> None:
        """Remember that rows are missing: in the file for every process, and here if the file cannot be written."""
        self._failed.add(build_id)
        with suppress(IndexStorageError), self._write() as conn:
            build = _known_number(conn, build_id)
            _ = conn.execute("UPDATE builds SET state = 'spoiled' WHERE id = ? AND state = 'open'", (build,))

    def _require_open(self, conn: sqlite3.Connection, build_id: str) -> int:
        build = _number(conn, build_id)
        (state,) = cast('tuple[str]', _row(conn, 'SELECT state FROM builds WHERE id = ?', (build,)))
        if state == 'open' and build_id in self._failed:
            state = 'spoiled'
        if state != 'open':
            raise IndexStateError(f'Build {build_id} is {state} and takes no more records')
        return build

    def finish(self, build_id: str) -> None:
        self._require_writable()
        # Counting takes seconds. A build has one builder, so nothing changes until the lock is taken.
        with self._read(build_id) as (conn, build):
            totals = _totals(conn, build_id, build)
        with self._write() as conn:
            build = self._require_open(conn, build_id)
            _ = conn.execute("UPDATE builds SET state = 'finished', totals = ? WHERE id = ?", (totals, build))

    def counts(self, build_id: str) -> Counts:
        with self._read(build_id) as (conn, build):
            totals = _totals(conn, build_id, build)
            written = _row(conn, 'SELECT totals FROM builds WHERE id = ?', (build,))
        if written != (totals,):
            raise IndexStorageError(f'Build {build_id} has lost rows since it was finished', location=str(self.path))
        numbers = cast('dict[str, int]', json.loads(totals))
        return Counts(records=numbers['records'], fields=numbers['fields'], vectors=numbers['vectors'])

    def mark(self, build_id: str) -> object:
        """The numbers of rows in the indexes, and which file it is. A row that is deleted leaves its indexes too."""
        with self._read(build_id) as (conn, build):
            try:
                file = self.path.stat()
            except OSError as error:  # such as a file that is taken away now
                raise self._unusable() from error
            return file.st_dev, file.st_ino, _row(conn, _LOOK.format(table=_words(build_id)), {'build': build})

    def remove(self, build_id: str) -> None:
        self._require_writable()
        table = _words(build_id)
        with self._write() as conn:
            build = _known_number(conn, build_id)
            for name in _TABLES:
                _ = conn.execute(f'DELETE FROM {name} WHERE build = ?', (build,))  # noqa: S608
            _ = conn.execute('DELETE FROM builds WHERE id = ?', (build,))
            _ = conn.execute(f'DROP TABLE IF EXISTS {table}')
        if self.is_abandoned(build_id):
            _delete(self._lease_file(build_id))

    # Reading

    def read(self, build_id: str, records: Iterable[RecordId]) -> Mapping[RecordId, str]:
        wanted = list(records)  # outside, so that an error of the caller's iterator is not taken for one of the store
        with self._read(build_id) as (conn, build):
            found = {
                record: _row(
                    conn,
                    'SELECT payload FROM records WHERE build = ? AND key = ? AND source = ?',
                    (build, record.key, record.source),
                )
                for record in wanted
            }
        return {record: cast('str', row[0]) for record, row in found.items() if row is not None}

    def scan(self, build_id: str) -> Generator[RecordRow]:
        with self._read(build_id) as (conn, build):
            records = cast(
                'Iterable[tuple[int, str, str, str]]',
                conn.execute(
                    'SELECT id, key, source, payload FROM records WHERE build = ? ORDER BY key, source', (build,)
                ),
            )
            # Keep both cursors on the same snapshot. The field cursor never copies the record payload.
            fields = cast(
                'Iterable[tuple[int, int | None, str, str | None]]',
                conn.execute(
                    'SELECT r.id, f.kind, f.text, f.name FROM records r '
                    'LEFT JOIN fields f ON f.build = r.build AND f.record = r.id WHERE r.build = ? '
                    'ORDER BY r.key, r.source, f.position',
                    (build,),
                ),
            )
            for record, held in zip_longest(records, groupby(fields, lambda row: row[0])):
                yield _scanned_row(conn, build, record, held)

    def embedded(self, build_id: str) -> Generator[tuple[RecordId, int, str, bytes]]:
        with self._read(build_id) as (conn, build):
            (dimensions,) = cast('tuple[int]', _row(conn, 'SELECT dimensions FROM builds WHERE id = ?', (build,)))
            if not 0 < dimensions < _NO_WIDTH:
                raise IndexStorageError('The stored width of the vectors is impossible')
            rows = cast(
                'Iterable[tuple[str, str, int, str, bytes | None]]',
                conn.execute(
                    'SELECT r.key, r.source, f.kind, f.text, substr(v.vector, f.slot * :size + 1, :size) '
                    'FROM records r CROSS JOIN vectors v ON v.record = r.id '
                    'CROSS JOIN fields f ON f.build = r.build AND f.record = r.id '
                    'WHERE r.build = :build AND f.slot IS NOT NULL ORDER BY r.key, r.source, f.position',
                    {'build': build, 'size': 4 * dimensions},
                ),
            )
            for key, source, kind, text, vector in rows:
                yield RecordId(key, source), kind, text, vector or b''  # `substr` gives None for a part of nothing

    def require_vectors(self, build_id: str) -> None:
        """Every version of SQLite can do what the comparison needs, so only NumPy or the table can be at fault."""
        require_right_products()
        with self._read(build_id) as (conn, build):
            _ = _row(conn, 'SELECT EXISTS (SELECT vector FROM vectors WHERE build = ?)', (build,))

    def exact(self, build_id: str, name: str, condition: Filter, limit: int) -> Mapping[RecordId, int]:
        with self._read(build_id) as (conn, build):
            passes, values = _condition(build, condition)
            rows = cast(
                'Iterable[tuple[str, str, int]]',
                conn.execute(
                    'SELECT r.key, r.source, min(f.kind) FROM fields f CROSS JOIN records r ON r.id = f.record '  # noqa: S608
                    f'WHERE f.build = ? AND f.name = ? AND {passes} GROUP BY r.id ORDER BY r.key, r.source LIMIT ?',
                    (build, name, *values, limit),
                ),
            )
            return {RecordId(key, source): kind for key, source, kind in rows}

    def complete_names(self, build_id: str, prefix: str, condition: Filter, limit: int) -> tuple[NameMatch, ...]:
        with self._read(build_id) as (conn, build):
            if not prefix:
                return ()
            where, bounds = _name_range(prefix)
            passes, values = _condition(build, condition)
            cursor = conn.execute(
                'SELECT f.name, r.key, r.source, f.kind, f.position, f.text '  # noqa: S608
                'FROM fields f INDEXED BY fields_name CROSS JOIN records r ON r.id = f.record '
                f'WHERE f.build = ? AND f.name IS NOT NULL AND {where} AND {passes} ORDER BY f.name',
                (build, *bounds, *values),
            )
            rows = cast('Iterator[tuple[str, str, str, int, int, str]]', rows_of(cursor))
            return first_names(
                (
                    NameRow(name, name, RecordId(key, source), kind, position, text)
                    for name, key, source, kind, position, text in rows
                ),
                prefix,
                limit,
            )

    def complete_word_starts(
        self, build_id: str, prefix: str, words: tuple[str, ...], condition: Filter, limit: int
    ) -> tuple[NameMatch, ...]:
        with self._read(build_id) as (conn, build):
            passes, values = _condition(build, condition)
            names, bounds = _name_range(prefix)
            first = (
                'FROM fields f INDEXED BY fields_name CROSS JOIN records r ON r.id = f.record '
                f'WHERE f.build = ? AND f.name IS NOT NULL AND f.searched = 1 AND {names} AND {passes}'
            )
            chosen = _word_start_rows(conn, first, '0', (build, *bounds, *values), limit)
            if enough_word_starts(chosen, words, limit):
                return chosen
            terms = ' AND '.join(_match((word,)) + '*' for word in words)
            full = _matches(_words(build_id), f'f.name IS NOT NULL AND {passes}')
            return _word_start_rows(
                conn, full, f'CASE WHEN {names} THEN 0 ELSE 1 END', (*bounds, terms, *values), limit
            )

    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        yield from self._score_words(build_id, _match(words), condition)

    def words_all(
        self, build_id: str, words: Sequence[str], groups: Sequence[Sequence[str]], condition: Filter
    ) -> Generator[tuple[RecordId, int, float]]:
        yield from self._score_words(build_id, _match(words), condition, groups=_match_groups(groups))

    def words_phrase(
        self, build_id: str, words: tuple[str, ...], condition: Filter, names_only: bool
    ) -> Generator[tuple[RecordId, int, float]]:
        # One quoted text of several words is a phrase for FTS5.
        phrase = _match((' '.join(words),))
        yield from self._score_words(build_id, _match(words), condition, groups=phrase, names_only=names_only)

    def _score_words(
        self, build_id: str, match: str, condition: Filter, *, groups: str | None = None, names_only: bool = False
    ) -> Generator[tuple[RecordId, int, float]]:
        table = _words(build_id)
        with self._read(build_id) as (conn, build):
            passes, values = _condition(build, condition)
            checked = ''
            if groups is not None:
                # The table is a validated hexadecimal build id with a fixed prefix; the groups are bound.
                checked = f' AND +{table}.rowid IN (SELECT rowid FROM {table} WHERE {table} MATCH ?)'  # noqa: S608
                values.append(groups)
            if names_only:
                checked += ' AND f.name IS NOT NULL'
            rows = conn.execute(
                f'SELECT r.key, r.source, f.kind, -bm25({table}) {_matches(table, passes)}{checked}', (match, *values)
            )
            for key, source, kind, score in cast('Iterable[tuple[str, str, int, float]]', rows_of(rows)):
                yield RecordId(key, source), kind, score

    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        match = _match(words or ()) if words is not None or name is not None else None
        return self._total(build_id, match, name, condition)

    def total_all(self, build_id: str, groups: Sequence[Sequence[str]], name: str | None, condition: Filter) -> int:
        return self._total(build_id, _match_groups(groups), name, condition)

    def _total(self, build_id: str, match: str | None, name: str | None, condition: Filter) -> int:
        table = _words(build_id)
        with self._read(build_id) as (conn, build):
            passes, values = _condition(build, condition)
            query = f'SELECT count(*) FROM records r WHERE {passes}'  # noqa: S608
            if match is not None:
                query += (
                    f' AND (r.id IN (SELECT f.record FROM {table} CROSS JOIN fields f ON f.id = {table}.rowid '  # noqa: S608
                    f'WHERE {table} MATCH ?) OR r.id IN (SELECT record FROM fields WHERE build = ? AND name = ?))'
                )
                values += [match, build, name]  # nothing is equal to NULL
            (total,) = cast('tuple[int]', _row(conn, query, values))
        return total

    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        with self._read(build_id) as (conn, build):
            similarity = _similarity(conn, build, vector)
            passes, values = _condition(build, condition)
            hits = _scored_slots(conn, build_id, words, passes, values)
            return scan(Selection(conn, build, passes, values), vector, similarity, hits)

    def page_fields(
        self, build_id: str, records: Sequence[RecordId], words: Sequence[str], vector: bytes | None
    ) -> tuple[PageField, ...]:
        wanted = json.dumps(records)
        selected = (
            "(r.key, r.source) IN (SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]') FROM json_each(?))"
        )
        passes = f'r.build = ? AND {selected}'
        with self._read(build_id) as (conn, build):
            rows = _page_rows_in_scan_order(conn, passes, (build, wanted))
            hits = _scored_slots(conn, build_id, words, passes, (build, wanted))
            if vector is None:
                lexical = {number: score for _, number, _, score in hits}
                return tuple(row.page_field(lexical.get(row.number), None) for row in rows)
            similarity = _similarity(conn, build, vector)
            candidates = scan(Selection(conn, build, selected, (wanted,)), vector, similarity, hits)
            return _scored_page(rows, candidates)


def _similarity(conn: sqlite3.Connection, build: int, vector: bytes) -> str:
    similarity, dimensions = cast(
        'tuple[str, int]', _row(conn, 'SELECT similarity, dimensions FROM builds WHERE id = ?', (build,))
    )
    if similarity not in SIMILARITIES:
        raise IndexStorageError('The stored similarity of the vectors is unknown')
    if len(vector) != 4 * dimensions:
        raise IndexCompatibilityError('Query embedding dimensions do not match the build')
    return similarity


def _scored_slots(
    conn: sqlite3.Connection, build_id: str, words: Sequence[str], passes: str, values: Sequence[object]
) -> Iterator[tuple[int, int, int, float]]:
    if not words:
        return iter(())
    table = _words(build_id)
    query = f'SELECT f.record, f.id, coalesce(f.slot, {NO_SLOT}), -bm25({table}) {_matches(table, passes)}'
    return cast('Iterator[tuple[int, int, int, float]]', rows_of(conn.execute(query, (_match(words), *values))))


class _PageRow(NamedTuple):
    record: RecordId
    number: int
    position: int
    kind: int
    text: str
    slot: int | None

    def page_field(self, lexical: float | None, similarity: float | None) -> PageField:
        return PageField(
            record=self.record,
            position=self.position,
            kind=self.kind,
            text=self.text,
            lexical=lexical,
            similarity=similarity,
        )


def _page_rows_in_scan_order(conn: sqlite3.Connection, passes: str, values: Sequence[object]) -> tuple[_PageRow, ...]:
    query = (
        'SELECT r.key, r.source, f.id, f.position, f.kind, f.text, f.slot FROM records r '  # noqa: S608
        f'JOIN fields f ON f.build = r.build AND f.record = r.id WHERE {passes} '
        'ORDER BY r.key, r.source, f.slot IS NULL, f.slot, f.id'
    )
    rows = cast('Iterable[tuple[str, str, int, int, int, str, int | None]]', conn.execute(query, values))
    return tuple(
        _PageRow(RecordId(key, source), number, position, kind, text, slot)
        for key, source, number, position, kind, text, slot in rows
    )


def _page_groups(rows: tuple[_PageRow, ...]) -> dict[RecordId, list[_PageRow]]:
    ordered: dict[RecordId, list[_PageRow]] = defaultdict(list)
    for row in rows:
        fields = ordered[row.record]
        if row.slot is not None and row.slot != len(fields):
            raise IndexStorageError('The stored fields do not match the vector slots')
        fields.append(row)
    return ordered


def _ranked_field(fields: Sequence[_PageRow], at: int, kind: np.int8, vector: np.float32) -> _PageRow:
    """The stored field that stands at this place of the ranked vectors."""
    if at >= len(fields) or fields[at].kind != kind or (fields[at].slot is None) != math.isnan(vector):
        raise IndexStorageError('The stored fields do not match the ranked vectors')
    return fields[at]


def _score_or_none(score: float | np.float32) -> float | None:
    """NaN stands for no score."""
    return None if math.isnan(score) else float(score)


def _scored_page(rows: tuple[_PageRow, ...], candidates: Candidates) -> tuple[PageField, ...]:
    ordered = _page_groups(rows)
    next_field: dict[RecordId, int] = defaultdict(int)
    found = list[PageField]()
    for number, kind, word, vector in zip(
        candidates.record, candidates.kind, candidates.lexical, candidates.similarity, strict=True
    ):
        record = candidates.records[int(number)]
        field = _ranked_field(ordered[record], next_field[record], kind, vector)
        next_field[record] += 1
        found.append(field.page_field(_score_or_none(word), _score_or_none(vector)))
    if len(found) != len(rows):
        raise IndexStorageError('The stored fields do not match the page scores')
    return tuple(found)


# A damaged index can hold rows that the table lost, or the other way round. So numbers are counted twice: through the
# index or the join that a search uses, and in the table. The word index is made of tables of its own, and a search that
# misses a row of them finds less without an error.
_TOTALS = """
WITH held AS (
    SELECT count(r.payload) AS records, sum(length(v.kinds)) AS vectors
    FROM vectors v CROSS JOIN records r ON r.id = v.record WHERE v.build = :build AND r.build = :build
), stored AS (
    SELECT count(text) AS fields, sum(searched) AS searched, count(name) AS names, count(DISTINCT record) AS records
    FROM fields INDEXED BY fields_record WHERE build = :build
)
SELECT json_object(
    'records', held.records, 'fields', stored.fields, 'vectors', coalesce(held.vectors, 0), 'names', stored.names,
    'attributes', (SELECT count(*) FROM attributes INDEXED BY attributes_value WHERE build = :build),
    'words', json_array(
        (SELECT count(*) FROM {table}_data), (SELECT count(*) FROM {table}_idx), (SELECT count(*) FROM {table}_docsize)
    )
),
held.records = (SELECT count(*) FROM records INDEXED BY records_identity WHERE build = :build)
AND held.records = stored.records
AND coalesce(stored.searched, 0) = (SELECT count(*) FROM {table})
AND (SELECT count(*) FROM attributes INDEXED BY attributes_value WHERE build = :build)
    = (SELECT count(*) FROM attributes INDEXED BY sqlite_autoindex_attributes_1 WHERE build = :build)
AND stored.names = (SELECT count(*) FROM fields INDEXED BY fields_name WHERE build = :build AND name IS NOT NULL)
AND stored.fields - coalesce(held.vectors, 0)
    = (SELECT count(*) FROM fields INDEXED BY fields_plain WHERE build = :build AND slot IS NULL)
FROM held, stored
"""


# Not the tables: the vectors are in the pages of theirs, which are gigabytes in a large build.
_LOOK = """
SELECT (SELECT count(*) FROM records INDEXED BY records_identity WHERE build = :build),
    (SELECT count(*) FROM vectors INDEXED BY vectors_build WHERE build = :build),
    (SELECT count(*) FROM fields INDEXED BY fields_record WHERE build = :build),
    (SELECT count(*) FROM fields INDEXED BY fields_name WHERE build = :build AND name IS NOT NULL),
    (SELECT count(*) FROM attributes INDEXED BY attributes_value WHERE build = :build),
    (SELECT count(*) FROM attributes INDEXED BY sqlite_autoindex_attributes_1 WHERE build = :build),
    (SELECT count(*) FROM {table}_data), (SELECT count(*) FROM {table}_idx), (SELECT count(*) FROM {table}_docsize)
"""


def _totals(conn: sqlite3.Connection, build_id: str, build: int) -> str:
    """The numbers of rows of a build as JSON, if its tables and indexes agree."""
    table = _words(build_id)
    totals, agree = cast('tuple[str, int]', _row(conn, _TOTALS.format(table=table), {'build': build}))
    if not agree:
        raise IndexStorageError(f'The rows of build {build_id} do not match each other')
    return totals


def _is_empty(conn: sqlite3.Connection) -> bool:
    """Whether the file holds no table, as after a creation that was interrupted."""
    return _row(conn, 'SELECT 1 FROM sqlite_master LIMIT 1') is None


def _delete(lease: Path) -> None:
    """A lease that nobody holds. One that stays, because its directory cannot be written, says nothing else."""
    # SQLite leaves the second file if the process was killed while it held the lock.
    for file in (lease, lease.with_name(f'{lease.name}-journal')):
        with suppress(OSError):
            file.unlink()


def _new_version() -> str:
    """Random, so that a version never names two documents, also not in a new file or after an old copy was restored."""
    return uuid4().hex


def _require_plain_types() -> None:
    """An adapter holds for the whole process, and changes keys and vectors on their way into the file."""
    adapted = [kind.__name__ for kind in _BOUND if (kind, sqlite3.PrepareProtocol) in sqlite3.adapters]
    if adapted:
        raise IndexCapabilityError(
            f'This process has called sqlite3.register_adapter for {", ".join(adapted)}, which changes what is stored '
            'and searched. An index needs these types as they are'
        )


def require_one_name(path: Path, use: _Use) -> None:
    """SQLite names the log after the path, so with two names there are two logs, and each hides what the other has.

    A published copy has no log and is not written, so it may have several names, as in some images and backups.
    """
    with suppress(OSError):  # which SQLite tells better, and a file that is not there is made
        if path.stat().st_nlink > 1 and (use != 'read' or _has_log(path)):
            raise IndexStorageError(
                'The file has a second name by a hard link, and what is written under one name is not seen under the '
                'other. Remove the other name, or make a copy'
            )


def _has_log(path: Path) -> bool:
    """Whether the header of the file asks for a write-ahead log.

    Only for a file with a second name: closing it here drops every lock that this process holds on it.
    """
    with path.open('rb') as file:
        return file.read(19)[18:] == b'\x02'


def _begin(conn: sqlite3.Connection, use: _Use) -> None:
    """Check the file, and begin the transaction. All that is read sees one state of the file, the check included."""
    # Closing the last connection writes a leftover log into the file. Not into a file that is refused.
    _ = conn.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, True)
    if use == 'read':
        _ = conn.execute('BEGIN')
    _require_schema(conn)
    _ = conn.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, False)
    if use == 'write':
        _ = conn.execute('BEGIN IMMEDIATE')


def _require_schema(conn: sqlite3.Connection) -> None:
    # One statement, because another process can create the collection between two.
    version, encoding, tables, own = cast(
        'tuple[int, str, int, int]',
        _row(
            conn,
            'SELECT (SELECT user_version FROM pragma_user_version), (SELECT encoding FROM pragma_encoding), count(*), '
            # `builds` is a table since schema 7, `manifests` was one before.
            "coalesce(sum(name IN ('builds', 'manifests')), 0) FROM sqlite_master",
        ),
    )
    if tables and not (own and version):  # every index has a version
        raise IndexStorageError('The file is a database of something else, not an index store')
    _require_encoding(encoding)
    if tables:
        _require_version(version)


def _require_encoding(encoding: str) -> None:
    if encoding != 'UTF-8':
        # SQLite compares the bytes of texts. Only those of UTF-8 have the order of the characters, which pages rely on.
        raise IndexStorageError(
            f'The file keeps texts as {encoding}, and an index needs UTF-8. Somebody made it before the index. Take '
            'another path, or delete the file and build again from the source'
        )


def _require_version(version: int) -> None:
    if version != SCHEMA_VERSION:
        advice = (
            'Install a newer version'
            if SCHEMA_VERSION < version < _DEVELOPMENT
            else 'Build the index again from the source'
        )
        raise IndexCompatibilityError(
            f'The file has schema {version}, and this version of the package reads {SCHEMA_VERSION}. {advice}',
            code='unsupported_format',
        )


def _row(
    conn: sqlite3.Connection, query: str, values: Sequence[object] | Mapping[str, object] = ()
) -> tuple[object, ...] | None:
    return cast('tuple[object, ...] | None', conn.execute(query, values).fetchone())


def _number(conn: sqlite3.Connection, build_id: str) -> int:
    number = _known_number(conn, build_id)
    if number is None:
        raise gone(build_id)
    return number


def _known_number(conn: sqlite3.Connection, build_id: str) -> int | None:
    """Not through the index: if that is damaged, it can lead to another build, or to one without rows.

    The plus keeps SQLite 3.37 from it too, which searches this index in spite of ``NOT INDEXED``.
    """
    found = _row(conn, 'SELECT id FROM builds NOT INDEXED WHERE +name = ?', (build_id,))
    return None if found is None else cast('int', found[0])


def _words(build_id: str) -> str:
    """The name of a table."""
    require_build_id(build_id)
    return f'fts_{build_id}'


def _match(words: Sequence[str]) -> str:
    """A query for any of the words. Inside quotes, nothing but a quote has a meaning for FTS5."""
    return ' OR '.join('"' + word.replace('"', '""') + '"' for word in words) or '""'


def _match_groups(groups: Sequence[Sequence[str]]) -> str:
    return ' AND '.join(f'({_match(group)})' for group in groups) or '""'


def _matches(table: str, condition: str) -> str:
    # The order is fixed, because bm25 needs the full-text table to be the outer loop.
    return (
        f'FROM {table} CROSS JOIN fields f ON f.id = {table}.rowid CROSS JOIN records r ON r.id = f.record '
        f'WHERE {table} MATCH ? AND {condition}'
    )


def _condition(build: int, condition: Filter) -> tuple[str, list[object]]:
    """The build and the filter as conditions on a record `r`, with their values."""
    query, values = 'r.build = ?', list[object]([build])
    for operator, attributes in (('IN', condition.any_of), ('NOT IN', condition.none_of)):
        for name, wanted in attributes.items():
            query += (
                f' AND r.id {operator} (SELECT record FROM attributes '  # noqa: S608 - only IN or NOT IN
                'WHERE build = ? AND name = ? AND value IN (SELECT value FROM json_each(?)))'
            )
            values += [build, name, json.dumps(wanted)]
    return query, values


def _name_range(prefix: str) -> tuple[str, tuple[str, ...]]:
    upper = after_prefix(prefix)
    if upper is None:
        return 'f.name >= ?', (prefix,)
    return 'f.name >= ? AND f.name < ?', (prefix, upper)


def _word_start_rows(
    conn: sqlite3.Connection, source: str, whole: str, values: tuple[object, ...], limit: int
) -> tuple[NameMatch, ...]:
    rows = cast(
        'Iterable[tuple[str, str, int, str]]',
        conn.execute(
            'WITH names AS (SELECT f.record, r.key, r.source, f.kind, f.text, f.position, '  # noqa: S608
            f'{whole} AS whole, length(f.text) AS chars {source}), '
            'ranked AS (SELECT *, row_number() OVER (PARTITION BY record '
            'ORDER BY whole, kind, chars, text COLLATE BINARY, position) AS best FROM names) '
            'SELECT key, source, kind, text FROM ranked WHERE best = 1 '
            'ORDER BY whole, kind, chars, text COLLATE BINARY, key COLLATE BINARY, source COLLATE BINARY LIMIT ?',
            (*values, limit + 1),
        ),
    )
    return tuple(NameMatch(RecordId(key, source), kind, text) for key, source, kind, text in rows)


def _store_record(conn: sqlite3.Connection, build_id: str, build: int, row: RecordRow) -> None:
    record = conn.execute(
        'INSERT INTO records(build, key, source, payload) VALUES (?, ?, ?, ?)',
        (build, row.id.key, row.id.source, row.payload),
    ).lastrowid
    embedded = [(field.kind, field.vector) for field in row.fields if field.vector is not None]
    _ = conn.execute(
        'INSERT INTO vectors(record, build, kinds, vector) VALUES (?, ?, ?, ?)',
        (record, build, bytes(kind for kind, _ in embedded), b''.join(vector for _, vector in embedded)),
    )
    _store_fields(conn, build_id, (build, record), row)
    _store_attributes(conn, build, record, row)


def _store_fields(conn: sqlite3.Connection, build_id: str, owner: tuple[int, int | None], row: RecordRow) -> None:
    slots = count()
    for position, field in enumerate(row.fields):
        slot = None if field.vector is None else next(slots)
        number = conn.execute(
            'INSERT INTO fields(build, record, position, slot, kind, text, searched, name) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            (*owner, position, slot, field.kind, field.text, field.words is not None, field.name),
        ).lastrowid
        _index_words(conn, build_id, number, field.words)


def _index_words(conn: sqlite3.Connection, build_id: str, field: int | None, words: tuple[str, ...] | None) -> None:
    if words is not None:
        _ = conn.execute(
            f'INSERT INTO {_words(build_id)}(rowid, words) VALUES (?, ?)',  # noqa: S608
            (field, ' '.join(words)),
        )


def _store_attributes(conn: sqlite3.Connection, build: int, record: int | None, row: RecordRow) -> None:
    _ = conn.executemany(
        'INSERT INTO attributes(build, record, name, position, value) VALUES (?, ?, ?, ?, ?)',
        [
            (build, record, name, position, value)
            for name, values in row.attributes.items()
            for position, value in enumerate(values)
        ],
    )


def _scanned_row(
    conn: sqlite3.Connection,
    build: int,
    record: tuple[int, str, str, str] | None,
    held: tuple[int, Iterator[tuple[int, int | None, str, str | None]]] | None,
) -> RecordRow:
    """The row of a record and its group of fields, which the two cursors of a scan give side by side."""
    if record is None or held is None or record[0] != held[0]:
        raise IndexStorageError('The records and their fields do not match')
    number, key, source, payload = record
    _, group = held
    return RecordRow(
        id=RecordId(key, source),
        payload=payload,
        fields=tuple(_field(kind, text, name) for _, kind, text, name in group),
        attributes=_attributes(conn, build, number),
    )


def _field(kind: int | None, text: str, name: str | None) -> FieldRow:
    if kind is None:
        raise IndexStorageError('A record has lost its fields')
    return FieldRow(kind=kind, text=text, words=None, name=name, vector=None)


def _attributes(conn: sqlite3.Connection, build: int, record: int) -> dict[str, tuple[str, ...]]:
    rows = cast(
        'Iterable[tuple[str, str]]',
        conn.execute(
            'SELECT name, value FROM attributes WHERE build = ? AND record = ? ORDER BY name, position', (build, record)
        ),
    )
    return {name: tuple(value for _, value in values) for name, values in groupby(rows, lambda row: row[0])}
