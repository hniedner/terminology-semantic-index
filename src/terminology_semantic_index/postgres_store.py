"""An index in one schema of PostgreSQL with pgvector: the store interface, with an exact scan of all vectors."""

from __future__ import annotations

from collections import Counter
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Iterator
from contextlib import contextmanager
from contextlib import nullcontext
from contextlib import suppress
from itertools import batched
import json
import math
import re
import struct
import time
from typing import TYPE_CHECKING
from typing import cast
import uuid

from .catalog import Counts
from .errors import IndexCapabilityError
from .errors import IndexCompatibilityError
from .errors import IndexStateError
from .errors import IndexStorageError
from .errors import StoreLockedError
from .errors import StoreRoleError
from .errors import StoreTimeoutError
from .postgres_connection import READ
from .postgres_connection import WRITE
from .postgres_connection import Access
from .postgres_connection import is_unknown_name
from .postgres_connection import milliseconds
from .postgres_connection import role_name
from .postgres_connection import settle
from .postgres_connection import tell_the_first
from .postgres_connection import transaction
from .postgres_connection import without_space
from .postgres_scan import Part
from .postgres_scan import mismatch
from .postgres_scan import scan
from .store import BuildGoneError
from .store import CatalogConflictError
from .store import FieldRow
from .store import RecordId
from .store import RecordRow
from .store import StoredCatalog
from .store import gone
from .store import require_build_id
from .store import stored_attributes
from .store import stored_fields
from .words import plain

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence
    from contextlib import AbstractContextManager

    from .postgres_connection import Connect
    from .postgres_connection import Statements
    from .store import Candidates
    from .store import Filter
    from .store import Layout

__all__ = ['PostgresStore']

# Of the tables. A catalog of another format is refused.
FORMAT = 1
# Raised by every change that alters a score or the order of equal scores.
_RANKING_VERSION = 1
# The oldest versions on which the conformance suite passed.
MINIMUM_SERVER = (15, 0)
MINIMUM_VECTOR = (0, 8)
# Records in one statement: a vector of 768 numbers is about 10,000 characters long.
CHUNK = 200
_FETCHED = 2048
# Records with their payloads that are fetched at once: as many as a build holds in memory anyway while it writes.
_WHOLE = 64
# Of one word in one tsvector.
_MOST_PLACES = 256

# "C" compares by the bytes of UTF-8, whose order is that of the code points.
_COLLECTION = (
    'CREATE TABLE {catalog} (version text NOT NULL, document text NOT NULL, format integer NOT NULL)',
    # `written` counts the records, and gives the next one its number. `searched` is the number of fields with words,
    # and `length` how many words they have on average. `totals` is what `counts` found at the end of the build.
    (
        'CREATE TABLE {builds} (build text PRIMARY KEY, dimensions integer NOT NULL, similarity text NOT NULL, '
        "state text NOT NULL DEFAULT 'open', written integer NOT NULL DEFAULT 0, "
        'searched bigint NOT NULL DEFAULT 0, length double precision NOT NULL DEFAULT 0, totals text)'
    ),
)
_BUILD = (
    # A search reads every row without the payload, so that is kept apart if the row is longer than this. It compares
    # `fields`, the number of fields, with the rows that it found.
    (
        'CREATE TABLE {records} (number integer PRIMARY KEY, key text COLLATE "C" NOT NULL, '
        'source text COLLATE "C" NOT NULL, payload text NOT NULL, attributes jsonb NOT NULL, fields integer NOT NULL, '
        'UNIQUE (key, source)) '
        'WITH (toast_tuple_target = 256)'
    ),
    (
        'CREATE TABLE {fields} (record integer NOT NULL, position integer NOT NULL, kind smallint NOT NULL, '
        'text text NOT NULL, name text COLLATE "C", words tsvector, length integer NOT NULL, '
        'PRIMARY KEY (record, position))'
    ),
    # One row for each field, also without a vector. Apart from the texts, because word search does not read vectors.
    (
        'CREATE TABLE {vectors} (record integer NOT NULL, position integer NOT NULL, kind smallint NOT NULL, '
        'embedding vector({dimensions}), PRIMARY KEY (record, position))'
    ),
    # In the row, as long as one fits into a page. By default each would be cut in pieces and stored elsewhere.
    'ALTER TABLE {vectors} ALTER embedding SET STORAGE MAIN',
)
_FINISH = (
    # Not an ordinary index, which refuses a long name.
    'CREATE INDEX ON {fields} USING hash (name) WHERE name IS NOT NULL',
    'CREATE INDEX ON {fields} USING gin (words)',
    (
        'CREATE TABLE {words} AS SELECT word COLLATE "C" AS word, ndoc AS holders '
        "FROM ts_stat('SELECT words FROM {fields}')"
    ),
    'ALTER TABLE {words} ADD PRIMARY KEY (word)',
    'ANALYZE {records}, {fields}, {vectors}, {words}',
)
# What a search could miss without an error. The fields are counted through the joins that a search uses, and the words
# both in the fields and in their statistics.
_TOTALS = """
WITH held AS (
    SELECT count(*) AS fields, count(v.embedding) AS vectors, count(f.name) AS names, count(f.words) AS searched,
        sum(length(f.words)) AS words
    FROM {records} r JOIN {fields} f ON f.record = r.number JOIN {vectors} v USING (record, position)
)
SELECT json_build_object(
    'records', (SELECT count(*) FROM {records}), 'written', (SELECT coalesce(sum(r.fields), 0) FROM {records} r),
    'fields', held.fields, 'vectors', held.vectors, 'names', held.names,
    'attributes', (SELECT sum(jsonb_array_length(a.value)) FROM {records} r CROSS JOIN jsonb_each(r.attributes) a),
    'searched', held.searched, 'words', held.words,
    'statistics', (SELECT json_build_array(count(*), sum(w.holders)) FROM {words} w)
)::text FROM held
"""
_LOOK = (
    'SELECT EXISTS (SELECT FROM {records}), EXISTS (SELECT FROM {fields}), EXISTS (SELECT embedding FROM {vectors}), '
    'EXISTS (SELECT FROM {words})'
)
_FINISHED = (
    "UPDATE {builds} b SET state = 'finished', totals = %s, searched = held.fields, length = held.length FROM "
    '(SELECT count(*) AS fields, coalesce(avg(length), 0) AS length FROM {fields} WHERE words IS NOT NULL) held '
    'WHERE b.build = %s'
)

# Vectors of a cosine build are stored with the length 1, so its similarity is the dot product too. A vector of zeros
# stays one, and has the product 0 with every other. `<#>` is the negative product, and faster than `<=>`.
_STORED = {'cosine': 'l2_normalize(v.embedding)', 'dot': 'v.embedding'}
_COMPARED = {
    'cosine': "coalesce(-(v.embedding <#> l2_normalize(%s::vector)), 'NaN')::real",
    'dot': "coalesce(-(v.embedding <#> %s::vector), 'NaN')::real",
}
# BM25 with the constants and the steps of `bm25` in SQLite, so both give the same number except for rounding.
# PostgreSQL's own `ts_rank` knows neither how rare a word is nor how long the average text is. Fields with the same
# words add their parts in the same order, that of the tsvector, so equal fields have equal scores.
_BM25 = (
    '(SELECT sum((%s::float8[])[array_position(%s::text[], h.lexeme)] * (h.times * 2.2::float8 / '
    '(h.times + 1.2::float8 * (0.25::float8 + 0.75::float8 * f.length / %s::float8)))) '
    'FROM (SELECT lexeme, cardinality(positions)::float8 AS times FROM unnest(f.words) '
    'WHERE lexeme = ANY(%s::text[])) h)'
)

# A cursor of the server. Without one, a driver keeps the whole answer in memory.
_DECLARE = 'DECLARE answer NO SCROLL CURSOR FOR'

# PostgreSQL can hold no text with one of these, so none is found.
_NEVER_STORED = re.compile('[\0\ud800-\udfff]')


class PostgresStore:
    """A collection in the schema ``schema``, which the first catalog creates if it does not exist.

    ``connect`` returns a DB-API connection to the primary server whose driver takes ``%s`` parameters, outside of
    autocommit mode and with rows as sequences. Each operation takes one, uses it alone and closes it, so a pool can
    lend it if ``close`` gives it back. The search path is a setting of the connection, and has to hold the type
    ``vector``.

    ``role`` is the role of PostgreSQL with whose rights every transaction runs: the login of the connection, or a role
    that was granted to it. The store sets it itself and looks at it, and raises ``StoreRoleError`` if it does not hold.
    ``statement_timeout`` ends each statement that takes longer than this many seconds. Without it, the store promises
    no limit: what ``connect`` has set can be lost without a sign.

    A removal waits for the reads of that build that already began.
    """

    def __init__(self, connect: Connect, schema: str, *, role: str, statement_timeout: float | None = None) -> None:
        if not isinstance(schema, str) or not re.fullmatch(r'[a-z_][a-z0-9_]{0,62}', schema):  # pyright: ignore[reportUnnecessaryIsInstance] - None from settings
            raise ValueError(
                'The name of a schema has 1 to 63 of the characters a-z, 0-9 and _, and starts with no digit'
            )
        if not callable(connect):
            raise ValueError('`connect` must be a function that returns a connection')  # pyright: ignore[reportUnreachable]
        self._access: Access = Access(connect, role_name(role), milliseconds(statement_timeout))
        self._schema: str = plain(schema)
        self._failed: set[str] = set()

    @property
    def location(self) -> str:
        return f'PostgreSQL schema {self._schema}'

    @property
    def ranking(self) -> str:
        """Asks the server for its version each time, because it can be upgraded while this handle is open."""
        with self._transaction(READ) as run:
            major, _ = _server(run)
        return f'postgresql/{_RANKING_VERSION} words=bm25 search=exact server={major}'

    @property
    def window(self) -> int | None:
        return None

    # Transactions

    def _transaction(self, mode: str, build: str | None = None) -> AbstractContextManager[Statements]:
        names = {name: self._table(name) for name in ('catalog', 'builds')}
        names['schema'] = f'"{self._schema}"'
        if build is not None:
            names |= {name: self._table(f'{name}_{build}') for name in ('records', 'fields', 'vectors', 'words')}
        return transaction(self._access, mode, names, self.location)

    def require_vectors(self, build_id: str) -> None:
        """The type ``vector`` belongs to the connection and not to a build: it has to be on its search path.

        The column can be missing too, because dropping the extension with everything that uses it takes it along.
        """
        with self._read(build_id) as run:
            _ = _require_vector(run)
            _ = run.row('SELECT EXISTS (SELECT embedding FROM {vectors})')

    @contextmanager
    def _comparing(self) -> Generator[None]:
        """For what needs the type ``vector``. If that is missing, the error says so."""
        try:
            yield
        except IndexStorageError as error:
            if is_unknown_name(error):
                # If nobody can ask now, the first failure is what counts.
                with suppress(IndexStorageError), self._transaction(READ) as run:
                    _ = _require_vector(run)
            raise

    def _table(self, name: str) -> str:
        return f'"{self._schema}".{name}'

    def _has_catalog(self, run: Statements) -> bool:
        """Whether the collection exists. A replica can lag, and would give an old catalog without a sign."""
        if run.row('SELECT pg_is_in_recovery()') != (False,):
            raise IndexStorageError('The server is a replica, and the store needs the primary one')
        return self._has(run, 'catalog')

    def _has(self, run: Statements, name: str) -> bool:
        return run.row('SELECT to_regclass(%s) IS NOT NULL', self._table(name)) == (True,)

    def _knows(self, run: Statements, build: str) -> bool:
        """Whether anything is left of a build. A removal takes its row and its tables in one transaction."""
        if self._has(run, f'records_{build}'):
            return True
        return self._has(run, 'builds') and run.row('SELECT 1 FROM {builds} WHERE build = %s', build) is not None

    def _once_more[Answer](self, call: Callable[[bool], Answer]) -> Answer:
        """A whole call, and once more without parallel workers if the server had no space for it.

        The workers take their shared memory from what a container has, which many calls at once can use up. Without
        workers a call needs hardly any, but takes longer, so only the second try is without them. It can fail too:
        the server itself can need some when a build makes its last tables, probably for its statistics.
        """
        try:
            return call(False)
        except IndexStorageError as error:
            first = without_space(error)
            if first is None:
                raise
        try:
            return call(True)
        except IndexStorageError as error:
            tell_the_first(error, first)
            raise

    @contextmanager
    def _build(self, build: str, mode: str, *, alone: bool = False) -> Generator[Statements]:
        """A transaction on the tables of a build. If it fails and nothing is left of the build, the error says so.

        ``alone``: without parallel workers.
        """
        require_build_id(build)
        try:
            with self._transaction(mode, build) as run:
                if alone:
                    _ = run.run('SET LOCAL max_parallel_workers_per_gather = 0')
                yield run
        except (StoreLockedError, StoreTimeoutError, StoreRoleError):
            raise
        except IndexStorageError:
            with self._transaction(READ) as run:
                if self._knows(run, build):
                    raise
            raise gone(build) from None

    @contextmanager
    def _read(self, build: str, *, alone: bool = False) -> Generator[Statements]:
        """One snapshot of a build. A removal waits until it ends, so no table can go away in between."""
        with self._build(build, READ, alone=alone) as run:
            # The first table that `remove` drops. The snapshot is taken after the lock, by the first query.
            _ = run.run('LOCK TABLE {records} IN ACCESS SHARE MODE')
            settle(run)
            yield run

    # The catalog

    def catalog_version(self) -> str | None:
        stored = self._catalog('version')
        return None if stored is None else stored[0]

    def read_catalog(self) -> StoredCatalog | None:
        stored = self._catalog('version, document')
        return None if stored is None else StoredCatalog(*stored)

    def _catalog(self, columns: str) -> tuple[str, ...] | None:
        stored = self._stored(columns)
        if stored == ():
            # Another process may have created the collection meanwhile: `to_regclass` sees its table at once, but the
            # snapshot, which was taken before, does not hold its row. A new snapshot does.
            stored = self._stored(columns)
        if stored is None:
            return None
        if not stored:
            raise IndexStorageError('The collection has lost its catalog', location=self.location)
        if stored[0] != FORMAT:
            raise IndexCompatibilityError(
                f'{self.location} has format {stored[0]}, and this version of the package reads {FORMAT}',
                code='unsupported_format',
            )
        return cast('tuple[str, ...]', stored[1:])

    def _stored(self, columns: str) -> tuple[object, ...] | None:
        """The row of the catalog, an empty one if it is not there, or None if the table is not there."""
        with self._transaction(READ) as run:
            if not self._has_catalog(run):
                return None
            return run.row(f'SELECT format, {columns} FROM {{catalog}}') or ()  # noqa: S608 - the names above

    def replace_catalog(self, document: str, expected: str | None) -> str:
        # Not a number that is counted up: that would come back after the schema was dropped or an old copy restored.
        version = str(uuid.uuid4())
        with self._transaction(WRITE) as run:
            if expected is None:
                self._create_collection(run)
                _ = run.run('INSERT INTO {catalog} VALUES (%s, %s, %s)', version, document, FORMAT)
            elif not self._replaced(run, version, document, expected):
                raise CatalogConflictError('The catalog changed since it was read')
        return version

    def _replaced(self, run: Statements, version: str, document: str, expected: str) -> bool:
        if not self._has_catalog(run):
            return False
        update = 'UPDATE {catalog} SET version = %s, document = %s WHERE version = %s'
        return run.run(update, version, document, expected).rowcount == 1

    def _create_collection(self, run: Statements) -> None:
        _require_server(run)
        # Until the end of the transaction. Whoever waits for it finds the collection there. The key stays the same in
        # 1.x: two versions with different keys would not wait for each other.
        _ = run.run('SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))', self._table('catalog'))
        # Not with `to_regclass` alone: a session that has looked before, such as one of a pool, can still remember that
        # the table is not there, because waiting for this lock does not refresh that.
        found = run.row('SELECT 1 FROM pg_tables WHERE schemaname = %s AND tablename = %s', self._schema, 'catalog')
        if self._has_catalog(run) or found is not None:
            raise CatalogConflictError('The collection exists already')
        # Not `IF NOT EXISTS`, which needs the right to create a schema also if it is there.
        if run.row('SELECT 1 FROM pg_namespace WHERE nspname = %s', self._schema) is None:
            _ = run.run('CREATE SCHEMA {schema}')
        for statement in _COLLECTION:
            _ = run.run(statement)

    # Building

    def lease(self, build_id: str) -> AbstractContextManager[None]:
        """Does nothing: the builder can run on another host, and a lost connection would not prove that it is dead."""
        require_build_id(build_id)
        return nullcontext()

    def is_abandoned(self, build_id: str) -> bool | None:
        """Unknown, for the same reason."""
        require_build_id(build_id)
        return None

    def create(self, build_id: str, layout: Layout) -> None:
        require_build_id(build_id)
        with self._comparing(), self._transaction(WRITE, build_id) as run:
            added = run.run(
                'INSERT INTO {builds} (build, dimensions, similarity) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING',
                build_id,
                layout.dimensions,
                layout.similarity,
            )
            if added.rowcount != 1:
                raise IndexStateError(f'Build {build_id} exists already')
            for statement in _BUILD:
                _ = run.run(statement.replace('{dimensions}', str(int(layout.dimensions))))
        self._failed.discard(build_id)  # from a write before the build existed

    def write(self, build_id: str, rows: Sequence[RecordRow]) -> None:
        try:
            with self._comparing():
                self._write(build_id, rows)
        except BaseException:
            # The database may know nothing of it, for example if there was no connection.
            self._failed.add(build_id)
            raise

    def _write(self, build_id: str, rows: Sequence[RecordRow]) -> None:
        # The mark is stored first and goes only together with the rows, so it stays whatever stops the write after it.
        with self._build(build_id, WRITE) as run:
            state, first, similarity = _locked(run, build_id)
            self._require_open(build_id, state)
            _ = run.run("UPDATE {builds} SET state = 'writing' WHERE build = %s", build_id)
        with self._build(build_id, WRITE) as run:
            # Locks the row, so that a removal waits.
            added = run.run(
                "UPDATE {builds} SET state = 'open', written = written + %s WHERE build = %s", len(rows), build_id
            )
            if added.rowcount != 1:
                raise _lost(build_id)
            for chunk in batched(enumerate(rows, first), CHUNK):
                _store(run, chunk, similarity)

    def finish(self, build_id: str) -> None:
        self._once_more(lambda alone: self._finish(build_id, alone=alone))

    def _finish(self, build_id: str, *, alone: bool) -> None:
        with self._build(build_id, WRITE, alone=alone) as run:
            if alone:  # those that make an index
                _ = run.run('SET LOCAL max_parallel_maintenance_workers = 0')
            state, written, _ = _locked(run, build_id)
            if state == 'finished':
                return
            self._require_open(build_id, state)
            for statement in _FINISH:
                _ = run.run(statement)
            totals = _totals(run)
            # The build knows how many records it was given, and each record how many fields.
            if (totals['records'], totals['fields']) != (written, totals['written']):
                raise IndexStorageError(f'Build {build_id} has lost rows before it was finished')
            _ = run.run(_FINISHED, json.dumps(totals), build_id)

    def _require_open(self, build: str, state: str) -> None:
        if state == 'open' and build not in self._failed:
            return
        reason = 'is finished' if state == 'finished' else 'lacks the records of a write that failed'
        raise IndexStateError(f'Build {build} {reason}, so it takes no more')

    def counts(self, build_id: str) -> Counts:
        with self._read(build_id) as run:
            (written,) = cast('tuple[str | None]', _entry(run, build_id, 'totals'))
            # Each thread of a service counts a new build. With workers, one count took 23 MB of shared memory, and a
            # container has 64 MB of it unless somebody gives it more.
            _ = run.run('SET LOCAL max_parallel_workers_per_gather = 0')
            totals = _totals(run)
        if _read_totals(written) != totals:
            raise IndexStorageError(f'Build {build_id} has lost rows since it was finished', location=self.location)
        return Counts(**{name: cast('int', totals[name]) for name in ('records', 'fields', 'vectors')})

    def mark(self, build_id: str) -> object:
        """That each table can be read, and the minute, so that the rows are counted again in the next one.

        PostgreSQL cannot count them quickly. Without a right, or with a policy for the role, the statement fails.
        """
        minute = int(time.monotonic() // 60)
        with self._read(build_id) as run:
            return minute, run.row(_LOOK)

    def remove(self, build_id: str) -> None:
        with suppress(BuildGoneError), self._build(build_id, WRITE) as run:
            _ = run.run('DELETE FROM {builds} WHERE build = %s', build_id)
            _ = run.run('DROP TABLE IF EXISTS {records}, {fields}, {vectors}, {words}')

    # Reading

    def read(self, build_id: str, records: Iterable[RecordId]) -> Mapping[RecordId, str]:
        asked = list(filter(_is_possible, records))
        with self._read(build_id) as run:
            rows = run.rows(
                'SELECT r.key, r.source, r.payload FROM unnest(%s::text[], %s::text[]) asked(key, source) '
                'JOIN {records} r USING (key, source)',
                [record.key for record in asked],
                [record.source for record in asked],
            )
        return {RecordId(key, source): payload for key, source, payload in cast('list[tuple[str, str, str]]', rows)}

    def scan(self, build_id: str) -> Generator[RecordRow]:
        with self._read(build_id) as run:
            # JSON brings all fields of a record in one value that every driver reads in the same way.
            _ = run.run(
                f'{_DECLARE} SELECT r.key, r.source, r.payload, r.attributes::text, '  # noqa: S608
                '(SELECT json_agg(json_build_array(f.kind, f.text, f.name) ORDER BY f.position)::text '
                'FROM {fields} f WHERE f.record = r.number) FROM {records} r ORDER BY r.key, r.source'
            )
            yield from map(_record, cast('Iterator[tuple[str, str, str, str, str | None]]', _fetched(run, _WHOLE)))

    def embedded(self, build_id: str) -> Generator[tuple[RecordId, int, str, bytes]]:
        with self._read(build_id) as run:
            # In pieces, because PostgreSQL would sort all the vectors with the records.
            order = run.rows('SELECT number FROM {records} ORDER BY key, source')
            for some in batched(cast('list[tuple[int]]', order), CHUNK):
                rows = run.rows(
                    'SELECT r.key, r.source, f.kind, f.text, v.embedding::text FROM {records} r '
                    'JOIN {fields} f ON f.record = r.number JOIN {vectors} v USING (record, position) '
                    'WHERE r.number = ANY(%s::integer[]) AND v.embedding IS NOT NULL '
                    'ORDER BY r.key, r.source, f.position',
                    [number for (number,) in some],
                )
                run.require_same()
                for key, source, kind, text, vector in cast('list[tuple[str, str, int, str, str]]', rows):
                    yield RecordId(key, source), kind, text, _packed(vector)

    def exact(self, build_id: str, name: str, condition: Filter, limit: int) -> Mapping[RecordId, int]:
        passes = _condition(condition)
        with self._read(build_id) as run:
            rows = run.rows(
                'SELECT r.key, r.source, min(f.kind) FROM {fields} f JOIN {records} r ON r.number = f.record '  # noqa: S608
                f'WHERE f.name = %s AND {passes.text} GROUP BY r.number ORDER BY r.key, r.source LIMIT %s',
                _name(name),
                *passes.values,
                limit,
            )
        return {RecordId(key, source): kind for key, source, kind in cast('list[tuple[str, str, int]]', rows)}

    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        with self._read(build_id) as run:
            hits = _hits(run, build_id, words, 'r.key, r.source, f.kind', _condition(condition))
            if hits is None:
                return
            # All rows are wanted. For a cursor, PostgreSQL otherwise takes the plan that gives the first tenth soonest.
            _ = run.run('SET LOCAL cursor_tuple_fraction = 1')
            _ = run.run(f'{_DECLARE} {hits.text}', *hits.values)
            for key, source, kind, score in cast('Iterator[tuple[str, str, int, float]]', _fetched(run)):
                yield RecordId(key, source), kind, score

    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        return self._once_more(lambda alone: self._candidates(build_id, words, vector, condition, alone=alone))

    def _candidates(
        self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter, *, alone: bool
    ) -> Candidates:
        passes = _condition(condition)
        with self._comparing(), self._read(build_id, alone=alone) as run:
            similarity, dimensions = cast('tuple[str, int | None]', _entry(run, build_id, 'similarity, dimensions'))
            if similarity not in _COMPARED or dimensions is None:
                raise _damaged(build_id)
            if len(vector) != 4 * dimensions:
                raise IndexCompatibilityError('Query embedding dimensions do not match the build')
            hits = _hits(run, build_id, words, 'f.record, f.position', passes)
            return scan(run, passes, Part(_COMPARED[similarity], (_vector(vector),)), hits)

    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        passes = _condition(condition)
        query, values = f'SELECT count(*) FROM {{records}} r WHERE {passes.text}', passes.values  # noqa: S608
        if words is not None or name is not None:
            query += (
                ' AND r.number IN (SELECT record FROM {fields} WHERE words @@ %s::tsquery '
                'UNION ALL SELECT record FROM {fields} WHERE name = %s)'
            )
            values = (*values, _any_of(words or ()), _name(name))

        def counted(alone: bool) -> int:
            with self._read(build_id, alone=alone) as run:
                (total,) = cast('tuple[int]', run.row(query, *values))
            return total

        return self._once_more(counted)


def _server(run: Statements) -> tuple[int, int]:
    """The major and the minor version of the server."""
    (number,) = cast('tuple[int]', run.row("SELECT current_setting('server_version_num')::integer"))
    return divmod(number, 10_000)


def _require_server(run: Statements) -> None:
    _require_version('PostgreSQL', _server(run), MINIMUM_SERVER)
    (encoding,) = cast('tuple[str]', run.row("SELECT current_setting('server_encoding')"))
    if encoding != 'UTF8':
        raise IndexCapabilityError(f'The index needs a database with the encoding UTF8; this one has {encoding}')
    major, minor = map(int, _require_vector(run).split('.')[:2])
    _require_version('pgvector', (major, minor), MINIMUM_VECTOR)


def _require_vector(run: Statements) -> str:
    """The version of pgvector, whose type this connection can use."""
    version, found = cast(
        'tuple[str | None, bool]',
        run.row(
            "SELECT (SELECT extversion FROM pg_extension WHERE extname = 'vector'), EXISTS (SELECT 1 FROM pg_depend d "
            "JOIN pg_extension e ON e.oid = d.refobjid AND e.extname = 'vector' WHERE d.objid = to_regtype('vector') "
            "AND d.classid = 'pg_type'::regclass AND d.refclassid = 'pg_extension'::regclass AND d.deptype = 'e')"
        ),
    )
    if version is None:
        raise IndexCapabilityError('The database lacks pgvector. An administrator runs: CREATE EXTENSION vector')
    if not found:
        raise IndexCapabilityError(
            'The connection does not find the type vector of pgvector. The schema of the extension has to be on the '
            'search path of the connection, before any other type or table with the name vector, and the role needs '
            'USAGE on that schema'
        )
    return version


def _require_version(what: str, found: tuple[int, int], minimum: tuple[int, int]) -> None:
    if found < minimum:
        raise IndexCapabilityError(
            f'The index needs {what} {minimum[0]}.{minimum[1]} or later; this server has {found[0]}.{found[1]}'
        )


def _locked(run: Statements, build: str) -> tuple[str, int, str]:
    """The state of a build, the number of its records and its similarity. A removal then waits for this transaction."""
    return cast('tuple[str, int, str]', _entry(run, build, 'state, written, similarity', ' FOR UPDATE'))


def _entry(run: Statements, build: str, columns: str, lock: str = '') -> tuple[object, ...]:
    row = run.row(f'SELECT {columns} FROM {{builds}} WHERE build = %s{lock}', build)  # noqa: S608 - names of the store
    if row is None:
        raise _lost(build)
    return row


def _lost(build: str) -> IndexStorageError:
    """Damage, or a build that was removed: ``PostgresStore._build`` finds out which."""
    return IndexStorageError(f'The store has lost what it knew about build {build}')


def _damaged(build: str) -> IndexStorageError:
    return IndexStorageError(f'What the store knows about build {build} is damaged')


def _read_totals(written: str | None) -> object:
    """What was written at the end of the build. Whatever is no JSON equals no totals."""
    try:
        return cast('object', json.loads(written or ''))
    except (ValueError, RecursionError):
        return None


def _totals(run: Statements) -> dict[str, object]:
    (totals,) = cast('tuple[str]', run.row(_TOTALS))
    return cast('dict[str, object]', json.loads(totals))


def _fetched(run: Statements, size: int = _FETCHED) -> Iterator[Sequence[object]]:
    """The rows of the declared query, in pieces."""
    while chunk := run.rows(f'FETCH {size} FROM answer'):
        run.require_same()  # now, because whoever stops early does not come to the end of the transaction
        yield from chunk


def _can_be_stored(text: str) -> bool:
    return _NEVER_STORED.search(text) is None


def _is_possible(record: RecordId) -> bool:
    return _can_be_stored(''.join(record))


def _name(text: str | None) -> str | None:
    """What a stored name has to equal. Nothing equals NULL."""
    return text if text is None or _can_be_stored(text) else None


def _condition(condition: Filter) -> Part:
    """The filter as a condition on a record ``r``."""
    text, values = 'true', list[object]()
    # A missing attribute gives NULL, which passes no condition. Only the second one has to test for it: in the first
    # one the test would hide from PostgreSQL that few records pass, and it would score every field that holds a word.
    held = 'r.attributes -> %s::text ?| %s::text[]'
    for passes, attributes in ((held, condition.any_of), (f'NOT coalesce({held}, false)', condition.none_of)):
        for name, wanted in attributes.items():
            text += f' AND {passes}'
            values += [name, [value for value in wanted if _can_be_stored(value)]]
    return Part(text, values)


def _lexeme(word: str) -> str:
    """A word as a constant of a tsvector or tsquery. Inside the quotes, only a quote and a backslash have a meaning."""
    quoted = word.replace('\\', '\\\\').replace("'", "''")
    return f"'{quoted}'"


def _any_of(words: Iterable[str]) -> str | None:
    """A tsquery for any of the words, or NULL, which matches nothing."""
    return ' | '.join(map(_lexeme, words)) or None


def _indexed(words: Sequence[str]) -> str:
    """A tsvector of these words. The places are only counted, so each word has its own from 1 on."""
    return ' '.join(
        f'{_lexeme(word)}:{",".join(map(str, range(1, min(times, _MOST_PLACES) + 1)))}'
        for word, times in Counter(words).items()
    )


def _searched(run: Statements, build: str) -> tuple[int, float]:
    """How many fields of a build are searched by words, and their mean length."""
    searched, length = cast('tuple[int | None, float | None]', _entry(run, build, 'searched, length'))
    if searched is None or length is None or not math.isfinite(length):
        raise _damaged(build)
    return searched, length


def _hits(run: Statements, build: str, words: Sequence[str], columns: str, passes: Part) -> Part | None:
    """A query for the fields ``f`` of records ``r`` that hold one of the words, or None if no field does."""
    searched, length = _searched(run, build)
    rows = cast(
        'list[tuple[str, int]]',
        run.rows('SELECT word, holders FROM {words} WHERE word = ANY(%s::text[])', [*words]),
    )
    if not rows:
        return None
    # As in SQLite, a word that the query holds twice counts twice.
    asked = Counter(words)
    held = [word for word, _ in rows]
    weights = [asked[word] * _rarity(searched, holders) for word, holders in rows]
    return Part(
        f'SELECT {columns}, {_BM25} AS score FROM {{fields}} f JOIN {{records}} r ON r.number = f.record '  # noqa: S608
        f'WHERE f.words @@ %s::tsquery AND {passes.text}',
        (weights, held, length, held, _any_of(held), *passes.values),
    )


def _rarity(fields: int, holders: int) -> float:
    """The weight of a word. One that more than half of the fields hold keeps a small weight, as in SQLite."""
    if not 0 <= holders <= fields:
        raise mismatch()
    weight = math.log((fields - holders + 0.5) / (holders + 0.5))
    return weight if weight > 0 else 1e-6


def _vector(packed: bytes) -> str:
    """The text of a vector. Nine digits are enough to give the same number again."""
    numbers = struct.unpack(f'<{len(packed) // 4}f', packed)
    return f'[{",".join(["%.9g"] * len(numbers)) % numbers}]'


def _packed(text: str) -> bytes:
    numbers = cast('list[float]', json.loads(text))
    return struct.pack(f'<{len(numbers)}f', *numbers)


def _columns(rows: Iterable[Sequence[object]]) -> list[list[object]]:
    """The values of each column, as the parameters of one statement for all rows."""
    return [list(column) for column in zip(*rows, strict=True)]


def _store(run: Statements, rows: Sequence[tuple[int, RecordRow]], similarity: str) -> None:
    records = _columns(
        (number, *row.id, row.payload, json.dumps(dict(row.attributes)), len(row.fields)) for number, row in rows
    )
    _ = run.run(
        'INSERT INTO {records} SELECT * FROM '
        'unnest(%s::integer[], %s::text[], %s::text[], %s::text[], %s::jsonb[], %s::integer[])',
        *records,
    )
    *fields, vectors = _columns(
        (number, position, *_field(field)) for number, row in rows for position, field in enumerate(row.fields)
    )
    _ = run.run(
        'INSERT INTO {fields} SELECT * FROM unnest(%s::integer[], %s::integer[], %s::smallint[], '
        '%s::text[], %s::text[], %s::tsvector[], %s::integer[])',
        *fields,
    )
    _ = run.run(
        f'INSERT INTO {{vectors}} SELECT v.record, v.position, v.kind, {_STORED[similarity]} '  # noqa: S608
        'FROM unnest(%s::integer[], %s::integer[], %s::smallint[], %s::vector[]) v(record, position, kind, embedding)',
        *fields[:3],
        vectors,
    )


def _field(field: FieldRow) -> tuple[object, ...]:
    """The columns of a field, and last its vector."""
    words = None if field.words is None else _indexed(field.words)
    vector = None if field.vector is None else _vector(field.vector)
    return field.kind, field.text, field.name, words, len(field.words or ()), vector


def _record(row: tuple[str, str, str, str, str | None]) -> RecordRow:
    key, source, payload, attributes, fields = row
    if fields is None:
        raise IndexStorageError('A record of the build has lost its fields')
    try:
        return RecordRow(
            id=RecordId(key, source),
            payload=payload,
            fields=stored_fields(cast('object', json.loads(fields))),
            attributes=stored_attributes(cast('object', json.loads(attributes))),
        )
    except (TypeError, ValueError, RecursionError):
        raise IndexStorageError('A stored record is damaged') from None
