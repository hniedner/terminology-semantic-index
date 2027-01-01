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
import sys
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
from .postgres_completion import complete_names
from .postgres_completion import complete_word_starts
from .postgres_completion import finish_completion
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
from .postgres_scan import Hits
from .postgres_scan import NarrowedScan
from .postgres_scan import Part
from .postgres_scan import find_passing
from .postgres_scan import mismatch
from .postgres_scan import scan
from .store import BuildGoneError
from .store import CatalogConflictError
from .store import FieldRow
from .store import PageField
from .store import RecordId
from .store import RecordRow
from .store import StoredCatalog
from .store import WordPage
from .store import gone
from .store import require_build_id
from .store import stored_attributes
from .store import stored_fields
from .words import holds_phrase
from .words import plain

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Sequence
    from contextlib import AbstractContextManager

    from .completion import NameMatch
    from .postgres_connection import Connect
    from .postgres_connection import Statements
    from .store import Candidates
    from .store import Filter
    from .store import Layout
    from .store import Narrowed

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
_LOOK_WITH_PARTS = _LOOK + ', EXISTS (SELECT part FROM {parts})'  # noqa: S608 - fixed table template
_STATISTICS = (
    'UPDATE {builds} b SET totals = %s, searched = held.fields, length = held.length FROM '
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
# The unweighted factor of _BM25, with the same float8 operations and parentheses.
_MAKE_PARTS = (
    'CREATE TABLE {parts} AS SELECT h.lexeme COLLATE "C" AS word, f.record, f.position, '
    'h.times * 2.2::float8 / (h.times + 1.2::float8 * (0.25::float8 + 0.75::float8 * f.length / b.length)) AS part '
    'FROM {fields} f JOIN {builds} b ON b.build = %s CROSS JOIN LATERAL '
    '(SELECT lexeme, cardinality(positions)::float8 AS times FROM unnest(f.words)) h'
)
# Damage checksum of the term and its field key, not a proof of equality. Sum as numeric to avoid bigint overflow.
_PART_CHECKSUM = (
    'coalesce(sum(hashtextextended(word COLLATE "C", (record::bigint << 32) | '
    '(position::bigint & 4294967295))::numeric), 0)::text'
)
_COUNT_PARTS = (
    'SELECT count(*) AS parts, '  # noqa: S608
    "count(*) FILTER (WHERE (part > 0 AND part < 'Infinity'::float8) IS NOT TRUE) AS invalid, "
    f'{_PART_CHECKSUM} AS checksum FROM {{parts}}'
)
_COUNT_FIELD_TERMS = (
    f'SELECT count(*) AS terms, {_PART_CHECKSUM} AS checksum '  # noqa: S608
    'FROM (SELECT record, position, (unnest(words)).lexeme AS word FROM {fields}) terms'
)
_QUERIED_PARTS = 'SELECT word, count(*) FROM {parts} WHERE word = ANY(%s::text[]) GROUP BY word'
_PARTS_MARKER = 'terminology-semantic-index word-score parts'
_ORPHANS = """
SELECT c.relname::text FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = %s AND c.relkind = 'r'
AND c.relowner = (SELECT oid FROM pg_roles WHERE rolname = current_user)
AND c.relname::text COLLATE "C" ~ '^parts_[0-9a-f]{{32}}$'
AND obj_description(c.oid, 'pg_class') = %s
AND NOT EXISTS (SELECT FROM {builds} b WHERE b.build = substring(c.relname::text FROM 7))
AND NOT EXISTS (
    SELECT FROM pg_class base
    WHERE base.relnamespace = c.relnamespace AND base.relname::text IN (
        'records_' || substring(c.relname::text FROM 7), 'fields_' || substring(c.relname::text FROM 7),
        'vectors_' || substring(c.relname::text FROM 7), 'words_' || substring(c.relname::text FROM 7)
    )
)
ORDER BY c.relname
"""

# One page of the fields in {hits}, ranked as `rank_matches` does. `best` has each record once, with the number of its
# fields. `cut` is the last scaled score on the page: only the records that reach it are looked up for their
# keys. `lost` counts those that are gone, also on the pages before, and the records with a text that has no score: a
# NULL would come first and move the cut. The first four columns are there also if the page is empty.
_PAGE = """
WITH best AS MATERIALIZED (
    SELECT record, max(score) AS top, min(score) AS low, count(*) AS texts, count(score) AS scored
    FROM ({hits}) h GROUP BY record
),
edge AS (SELECT min(low) AS low, max(top) AS high FROM best),
rest AS (
    SELECT b.record, b.top, b.texts,
        CASE WHEN e.high = e.low THEN 1 ELSE (b.top - e.low) / (e.high - e.low) END AS scaled
    FROM best b CROSS JOIN edge e WHERE b.record <> ALL(%s::integer[])
),
cut AS (SELECT min(scaled) AS scaled FROM (SELECT scaled FROM rest ORDER BY scaled DESC LIMIT %s) x),
reached AS (
    SELECT rest.record, r.key, r.source, rest.top, rest.texts, rest.scaled
    FROM rest JOIN cut ON rest.scaled >= cut.scaled LEFT JOIN {{records}} r ON r.number = rest.record
),
page AS (SELECT * FROM reached ORDER BY scaled DESC, key, source LIMIT %s OFFSET %s)
SELECT e.low, e.high, (SELECT count(*) FROM rest) AS total,
    (SELECT count(*) FROM reached WHERE key IS NULL) + (SELECT count(*) FROM best WHERE scored < texts) AS lost,
    p.record, p.key, p.source, p.top, p.texts
FROM edge e LEFT JOIN page p ON true ORDER BY p.scaled DESC, p.key, p.source
"""
# Of each record in {hits}: the best score, the number of its fields, and the lowest kind with that score.
_BEST = """
SELECT h.number, max(h.score) AS top, count(*) AS texts, (array_agg(h.kind ORDER BY h.score DESC, h.kind))[1] AS kind
FROM ({hits}) h GROUP BY h.number
"""

# A cursor of the server. Without one, a driver keeps the whole answer in memory.
_DECLARE = 'DECLARE answer NO SCROLL CURSOR FOR'

_EVERY = Part('true')

# PostgreSQL can hold no text with one of these, so none is found.
_NEVER_STORED = re.compile('[\0\ud800-\udfff]')


class PostgresStore:
    """A collection in the schema ``schema``, which the first catalog creates if it does not exist.

    ``connect`` returns a DB-API connection to the primary server whose driver takes ``%s`` parameters, reports an
    idle transaction state, and returns rows as sequences. Autocommit must be off. Each operation takes one connection,
    uses it alone and closes it, so a pool can lend it if ``close`` gives it back. The search path is a setting of the
    connection, and has to hold the type ``vector``.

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
        self._parts_access: dict[str, bool] = {}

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
            names |= {
                name: self._table(f'{name}_{build}') for name in ('records', 'fields', 'vectors', 'words', 'parts')
            }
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

    def _has_word_parts(self, build_id: str) -> bool:
        known = self._parts_access.get(build_id)
        if known is not None:
            return known
        with self._read(build_id) as run:
            return self._readable_parts(run, build_id)

    def _readable_parts(self, run: Statements, build_id: str) -> bool:
        # Concurrent first reads may both look; the cache does not need a lock that could survive a fork.
        known = self._parts_access.get(build_id)
        if known is not None:
            return known
        row = run.row(
            "SELECT coalesce(has_table_privilege(to_regclass(%s), 'SELECT'), false) "
            "FROM {builds} WHERE build = %s AND state = 'finished'",
            self._table(f'parts_{build_id}'),
            build_id,
        )
        if row is None:
            return False  # an unfinished build must be checked again after finish
        readable = row == (True,)
        self._parts_access[build_id] = readable
        return readable

    def _knows(self, run: Statements, build: str) -> bool:
        """Whether anything is left of a build. A removal takes its row and its tables in one transaction."""
        if self._has(run, f'records_{build}'):
            return True
        return self._has(run, 'builds') and run.row('SELECT 1 FROM {builds} WHERE build = %s', build) is not None

    def _probe_found_gone(self, build: str) -> bool:
        """Only a successful probe can say that the build is gone."""
        try:
            with self._transaction(READ) as run:
                return not self._knows(run, build)
        except StoreTimeoutError:
            raise  # A timeout interrupts the call; other probe failures leave its first error in place.
        except IndexStorageError:
            return False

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
        ready = False
        try:
            with self._transaction(mode, build) as run:
                ready = True
                if alone:
                    _ = run.run('SET LOCAL max_parallel_workers_per_gather = 0')
                yield run
        except (StoreLockedError, StoreTimeoutError, StoreRoleError):
            raise
        except IndexStorageError:
            # Setup failed before a transaction could query the build. Do not mask that error with a probe.
            if ready:
                self._tell_if_gone(build)
            raise

    def _tell_if_gone(self, build: str) -> None:
        if self._probe_found_gone(build):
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
            finish_completion(run)
            _ = run.run('ANALYZE {records}, {fields}, {vectors}, {words}')
            totals = _totals(run)
            # The build knows how many records it was given, and each record how many fields.
            if (totals['records'], totals['fields']) != (written, totals['written']):
                raise IndexStorageError(f'Build {build_id} has lost rows before it was finished')
            _ = run.run(_STATISTICS, json.dumps(totals), build_id)
            _make_parts(run, build_id)
            _ = run.run("UPDATE {builds} SET state = 'finished' WHERE build = %s", build_id)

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
            if _read_totals(written) != totals or not self._has_every_part(run, build_id, totals):
                raise IndexStorageError(f'Build {build_id} has lost rows since it was finished', location=self.location)
        return Counts(**{name: cast('int', totals[name]) for name in ('records', 'fields', 'vectors')})

    def _has_every_part(self, run: Statements, build_id: str, totals: dict[str, object]) -> bool:
        """Whether no row of word scores is lost, by their number. True also if there is no table of them to read.

        A score that is missing in its row is not noticed here, but by the search that needs it.
        """
        if not self._readable_parts(run, build_id):
            return True
        _, holders = cast('list[int | None]', totals['statistics'])
        return run.row('SELECT count(*) FROM {parts}') == (holders or 0,)

    def mark(self, build_id: str) -> object:
        """That each table can be read, and the minute, so that the rows are counted again in the next one.

        PostgreSQL cannot count them quickly. Without a right, or with a policy for the role, the statement fails.
        """
        minute = int(time.monotonic() // 60)
        with self._read(build_id) as run:
            look = _LOOK_WITH_PARTS if self._readable_parts(run, build_id) else _LOOK
            return minute, run.row(look)

    def remove(self, build_id: str) -> None:
        with suppress(BuildGoneError), self._build(build_id, WRITE) as run:
            _ = run.run('DELETE FROM {builds} WHERE build = %s', build_id)
            _ = run.run('DROP TABLE IF EXISTS {records}, {fields}, {vectors}, {words}, {parts}')
        _ = self._parts_access.pop(build_id, None)
        self._sweep_parts()

    def _sweep_parts(self) -> None:
        """Older writers drop only their four tables. An orphan must not delay or undo a removal."""
        with suppress(IndexStorageError), self._transaction(WRITE) as run:
            names = cast('list[tuple[str]]', run.rows(_ORPHANS, self._schema, _PARTS_MARKER))
            tables = ', '.join(self._table(name) for (name,) in names if re.fullmatch(r'parts_[0-9a-f]{32}', name))
            if tables:
                _ = run.run(f'LOCK TABLE {tables} IN ACCESS EXCLUSIVE MODE NOWAIT')
                # READ COMMITTED checks the marker again on the table that the name pointed to when locked.
                if names == run.rows(_ORPHANS, self._schema, _PARTS_MARKER):
                    _ = run.run(f'DROP TABLE {tables}')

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

    def complete_names(self, build_id: str, prefix: str, condition: Filter, limit: int) -> tuple[NameMatch, ...]:
        passes = _condition(condition)

        def find(alone: bool) -> tuple[NameMatch, ...]:
            with self._read(build_id, alone=alone) as run:
                return complete_names(run, prefix, passes.text, passes.values, limit)

        return self._once_more(find)

    def complete_word_starts(
        self, build_id: str, prefix: str, words: tuple[str, ...], condition: Filter, limit: int
    ) -> tuple[NameMatch, ...]:
        passes = _condition(condition)
        terms = ' & '.join(_lexeme(word) + ':*' for word in words)

        def find(alone: bool) -> tuple[NameMatch, ...]:
            with self._read(build_id, alone=alone) as run:
                return complete_word_starts(run, prefix, words, passes, limit, term=terms)

        return self._once_more(find)

    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        return self._word_scores(build_id, words, condition)

    def words_all(
        self, build_id: str, words: Sequence[str], groups: Sequence[Sequence[str]], condition: Filter
    ) -> Generator[tuple[RecordId, int, float]]:
        return self._word_scores(build_id, words, condition, groups=groups)

    def _word_scores(
        self, build_id: str, words: Sequence[str], condition: Filter, *, groups: Sequence[Sequence[str]] | None = None
    ) -> Generator[tuple[RecordId, int, float]]:
        with self._read(build_id) as run:
            passes = _condition(condition)
            if groups is not None:
                # Eligibility uses every group, including words with no statistics. The flat query still scores.
                passes = Part(f'{passes.text} AND f.words @@ %s::tsquery', (*passes.values, _all_of(groups)))
            rows = _scored(run, _hits(run, build_id, words, 'r.key, r.source, f.kind', passes))
            for key, source, kind, score in cast('Iterator[tuple[str, str, int, float]]', rows):
                yield RecordId(key, source), kind, score

    def words_page(  # noqa: PLR0913 - what one page depends on
        self,
        build_id: str,
        words: Sequence[str],
        condition: Filter,
        *,
        groups: Sequence[Sequence[str]] | None,
        kinds: Collection[int] | None,
        without: Collection[RecordId],
        offset: int,
        limit: int,
    ) -> WordPage | None:
        """Ranked in the server from the parts of the word scores, which a build of 1.0 does not have."""

        def ranked(alone: bool) -> WordPage | None:
            with self._read(build_id, alone=alone) as run:
                if not self._readable_parts(run, build_id):
                    return None
                hits = _parts_hits(run, build_id, words, _condition(condition), groups=groups)
                if hits is None:
                    return WordPage(rows=(), lowest=math.nan, highest=math.nan, total=0)
                low, high, total, page = _ranked(run, _of_kinds(hits, kinds), _numbers(run, without), offset, limit)
                found = _best_kinds(run, build_id, words, page, _texts(groups, kinds))
                return WordPage(
                    rows=tuple((record, found[number], top) for number, record, top, _ in page),
                    lowest=low,
                    highest=high,
                    total=total,
                )

        return self._once_more(ranked)

    def words_phrase(
        self, build_id: str, words: tuple[str, ...], condition: Filter, names_only: bool
    ) -> Generator[tuple[RecordId, int, float]]:
        """The places in ``words`` only count, so the texts that hold all words are read and looked at here."""
        with self._read(build_id) as run:
            passes = _condition(condition)
            named = ' AND f.name IS NOT NULL' if names_only else ''
            all_words = _all_of([(word,) for word in words])
            passes = Part(f'{passes.text}{named} AND f.words @@ %s::tsquery', (*passes.values, all_words))
            rows = _scored(run, _hits(run, build_id, words, 'r.key, r.source, f.kind, f.text', passes))
            for key, source, kind, text, score in cast('Iterator[tuple[str, str, int, str, float]]', rows):
                if holds_phrase(text, words):
                    yield RecordId(key, source), kind, score

    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        return self._once_more(lambda alone: self._candidates(build_id, words, vector, condition, alone=alone))

    def _candidates(
        self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter, *, alone: bool
    ) -> Candidates:
        passes = _condition(condition)
        with self._comparing(), self._read(build_id, alone=alone) as run:
            compared = _compared(run, build_id, vector)
            return scan(run, passes, compared, _hits(run, build_id, words, 'f.record, f.position', passes))

    def narrow(
        self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter
    ) -> AbstractContextManager[NarrowedScan]:
        return self._narrow(build_id, words, vector, condition, alone=False)

    @contextmanager
    def _narrow(
        self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter, *, alone: bool
    ) -> Generator[NarrowedScan]:
        passes = _condition(condition)
        with self._comparing(), self._read(build_id, alone=alone) as run:
            compared = _compared(run, build_id, vector)
            passing = find_passing(run, passes)
            if (passing.records + passing.others,) != _entry(run, build_id, 'written'):
                raise mismatch()
            hits = (
                _parts_hits(run, build_id, words, only=passing.condition('p.record'))
                if words and self._readable_parts(run, build_id)
                else _hits(run, build_id, words, 'f.record, f.position, 1 AS terms', passes)
            )
            yield NarrowedScan(run, passing, compared, hits)

    def _run_narrowed[Answer](  # noqa: PLR0913 - the narrow arguments and the replayable page
        self,
        build_id: str,
        words: Sequence[str],
        vector: bytes,
        condition: Filter,
        *,
        hybrid: bool,
        prepare: Callable[[], Callable[[Narrowed], Answer]],
    ) -> Answer | None:
        if hybrid and not self._has_word_parts(build_id):
            return None
        page = prepare()

        def find(alone: bool) -> Answer:
            read = (
                self._narrow(build_id, words, vector, condition, alone=True)
                if alone
                else self.narrow(build_id, words, vector, condition)
            )
            with read as narrowed:
                return page(narrowed)

        return self._once_more(find)

    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        match = None if words is None and name is None else (_any_of(words or ()), _name(name))
        return self._total(build_id, condition, match)

    def total_all(self, build_id: str, groups: Sequence[Sequence[str]], name: str | None, condition: Filter) -> int:
        return self._total(build_id, condition, (_all_of(groups), _name(name)))

    def _total(self, build_id: str, condition: Filter, match: tuple[str | None, str | None] | None) -> int:
        passes = _condition(condition)
        query, values = f'SELECT count(*) FROM {{records}} r WHERE {passes.text}', passes.values  # noqa: S608
        if match is not None:
            query += (
                ' AND r.number IN (SELECT record FROM {fields} WHERE words @@ %s::tsquery '
                'UNION ALL SELECT record FROM {fields} WHERE name = %s)'
            )
            values = (*values, *match)

        def counted(alone: bool) -> int:
            with self._read(build_id, alone=alone) as run:
                (total,) = cast('tuple[int]', run.row(query, *values))
            return total

        return self._once_more(counted)

    def page_fields(
        self, build_id: str, records: Sequence[RecordId], words: Sequence[str], vector: bytes | None
    ) -> tuple[PageField, ...]:
        if not records:
            return ()
        selected = Part(
            '(r.key, r.source) IN (SELECT * FROM unnest(%s::text[], %s::text[]))',
            ([record.key for record in records], [record.source for record in records]),
        )

        def find(alone: bool) -> tuple[PageField, ...]:
            comparing = self._comparing() if vector is not None else nullcontext()
            with comparing, self._read(build_id, alone=alone) as run:
                compared = _compared(run, build_id, vector) if vector is not None else None
                # From the texts of these few records. The stored parts give the same scores to the last bit, but the
                # server would read them for every field that holds a word.
                hits = _hits(run, build_id, words, 'f.record, f.position', selected) if words else None
                return _page_fields(run, selected, compared, hits, set(records))

        return self._once_more(find)


def _page_fields(
    run: Statements, selected: Part, compared: Part | None, hits: Part | None, wanted: set[RecordId]
) -> tuple[PageField, ...]:
    lexical, similarity, joins = _score_columns(compared, hits)
    rows = run.rows(
        f'SELECT r.key, r.source, r.fields, f.position, f.kind, f.text, {lexical} AS lexical, '  # noqa: S608
        f'{similarity} AS similarity FROM {{records}} r JOIN {{fields}} f ON r.number = f.record{joins} '
        f'WHERE {selected.text} ORDER BY r.key, r.source, f.position',
        *(compared.values if compared else ()),
        *(hits.values if hits else ()),
        *selected.values,
    )
    return _checked_page_fields(
        cast('list[tuple[str, str, int, int, int, str, bytes | None, bytes | None]]', rows), wanted
    )


def _score_columns(compared: Part | None, hits: Part | None) -> tuple[str, str, str]:
    """The columns with the bits of the word score and of the similarity, NULL if not asked, and the joins for them."""
    lexical = 'float8send(h.score)' if hits is not None else 'NULL::bytea'
    similarity = f'float4send({compared.text})' if compared is not None else 'NULL::bytea'
    joins = ' JOIN {vectors} v USING (record, position)' if compared is not None else ''
    if hits is not None:
        joins += f' LEFT JOIN ({hits.text}) h USING (record, position)'
    return lexical, similarity, joins


def _checked_page_fields(
    rows: list[tuple[str, str, int, int, int, str, bytes | None, bytes | None]], wanted: set[RecordId]
) -> tuple[PageField, ...]:
    counts: dict[RecordId, int] = {}
    seen: Counter[RecordId] = Counter()
    fields: list[PageField] = []
    for key, source, count, position, kind, text, word_bits, vector_bits in rows:
        record = RecordId(key, source)
        counts[record] = count
        if position != seen[record]:
            raise mismatch()
        seen[record] += 1
        lexical, similarity = _unpacked_scores(word_bits, vector_bits)
        fields.append(
            PageField(record=record, position=position, kind=kind, text=text, lexical=lexical, similarity=similarity)
        )
    if counts.keys() != wanted or seen != counts:
        raise mismatch()
    return tuple(fields)


def _unpacked_scores(word_bits: bytes | None, vector_bits: bytes | None) -> tuple[float | None, float | None]:
    word = struct.unpack('>d', word_bits)[0] if word_bits is not None else None
    vector = struct.unpack('>f', vector_bits)[0] if vector_bits is not None else math.nan
    return word, None if math.isnan(vector) else vector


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


def _make_parts(run: Statements, build_id: str) -> None:
    _ = run.run(_MAKE_PARTS, build_id)
    if not _parts_match(run):
        raise IndexStorageError(f'Build {build_id} has damaged word-score parts before it was finished')
    _ = run.run(f"COMMENT ON TABLE {{parts}} IS '{_PARTS_MARKER}'")
    _ = run.run('CREATE INDEX ON {parts} (word)')
    _ = run.run('ANALYZE {parts}')


def _parts_match(run: Statements) -> bool:
    count, invalid, checksum = cast('tuple[int, int, str]', run.row(_COUNT_PARTS))
    fields = run.row(_COUNT_FIELD_TERMS)
    return invalid == 0 and fields == (count, checksum)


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


def _all_of(groups: Sequence[Sequence[str]]) -> str | None:
    """A tsquery for a text holding one alternative from every nonempty group."""
    if not groups or any(not group for group in groups):
        return None
    return ' & '.join(f'({_any_of(group)})' for group in groups)


def _indexed(words: Sequence[str]) -> str:
    """A tsvector of these words. The places are only counted, so each word has its own from 1 on."""
    return ' '.join(
        f'{_lexeme(word)}:{",".join(map(str, range(1, min(times, _MOST_PLACES) + 1)))}'
        for word, times in Counter(words).items()
    )


def _compared(run: Statements, build: str, vector: bytes) -> Part:
    """The similarity of a vector ``v`` to that of the query."""
    similarity, dimensions = cast('tuple[str, int | None]', _entry(run, build, 'similarity, dimensions'))
    if similarity not in _COMPARED or dimensions is None:
        raise _damaged(build)
    if len(vector) != 4 * dimensions:
        raise IndexCompatibilityError('Query embedding dimensions do not match the build')
    return Part(_COMPARED[similarity], (_vector(vector),))


def _searched(run: Statements, build: str) -> tuple[int, float]:
    """How many fields of a build are searched by words, and their mean length."""
    searched, length = cast('tuple[int | None, float | None]', _entry(run, build, 'searched, length'))
    if searched is None or length is None or not math.isfinite(length):
        raise _damaged(build)
    return searched, length


def _hits(run: Statements, build: str, words: Sequence[str], columns: str, passes: Part) -> Hits | None:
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
    return Hits(
        f'SELECT {columns}, {_BM25} AS score FROM {{fields}} f JOIN {{records}} r ON r.number = f.record '  # noqa: S608
        f'WHERE f.words @@ %s::tsquery AND {passes.text}',
        (weights, held, length, held, _any_of(held), *passes.values),
        entries=sum(holders for _, holders in rows),
    )


def _scored(run: Statements, hits: Part | None) -> Iterator[Sequence[object]]:
    if hits is None:
        return
    # All rows are wanted. For a cursor, PostgreSQL otherwise takes the plan that gives the first tenth soonest.
    _ = run.run('SET LOCAL cursor_tuple_fraction = 1')
    _ = run.run(f'{_DECLARE} {hits.text}', *hits.values)
    yield from _fetched(run)


def _numbers(run: Statements, records: Collection[RecordId]) -> list[int]:
    if not records:
        return []
    rows = run.rows(
        'SELECT r.number FROM {records} r JOIN unnest(%s::text[], %s::text[]) asked(key, source) USING (key, source)',
        *_keys_and_sources(records),
    )
    if len(rows) != len(records):
        raise mismatch()
    return [number for (number,) in cast('list[tuple[int]]', rows)]


def _keys_and_sources(records: Collection[RecordId]) -> tuple[list[str], list[str]]:
    return [record.key for record in records], [record.source for record in records]


def _of_kinds(hits: Part, kinds: Collection[int] | None) -> Part:
    """A lost field stays in, so that a page that would show it can notice that."""
    if kinds is None:
        return hits
    return Part(
        f'SELECT s.record, s.position, s.score FROM ({hits.text}) s LEFT JOIN {{fields}} f USING (record, position) '  # noqa: S608
        'WHERE f.kind IS NULL OR f.kind = ANY(%s::integer[])',
        (*hits.values, sorted(kinds)),
    )


def _ranked(
    run: Statements, hits: Part, without: list[int], offset: int, limit: int
) -> tuple[float, float, int, list[tuple[int, RecordId, float, int]]]:
    """The lowest and the highest score, the number of records, and those on the page: best score, number of texts."""
    end, limit, offset = (min(number, sys.maxsize) for number in (offset + limit, limit, offset))  # as `bigint` can
    rows = cast(
        'list[tuple[float | None, float | None, int, int, int | None, str, str, float, int]]',
        run.rows(_PAGE.format(hits=hits.text), *hits.values, without, end, limit, offset),
    )
    low, high, total, lost, *_ = rows[0]
    page = _hits_on_page(rows)
    if lost or len(page) != min(limit, max(total - offset, 0)):
        raise mismatch()
    return _or_nan(low), _or_nan(high), total, page


def _hits_on_page(
    rows: list[tuple[float | None, float | None, int, int, int | None, str, str, float, int]],
) -> list[tuple[int, RecordId, float, int]]:
    """An empty page has one row without a record."""
    return [
        (number, RecordId(key, source), top, texts)
        for *_, number, key, source, top, texts in rows
        if number is not None
    ]


def _or_nan(score: float | None) -> float:
    return math.nan if score is None else score


def _texts(groups: Sequence[Sequence[str]] | None, kinds: Collection[int] | None) -> Part:
    """A condition on a field ``f``: it holds a word from every group, and has one of the kinds."""
    text, values = 'true', list[object]()
    if groups is not None:
        text += ' AND f.words @@ %s::tsquery'
        values.append(_all_of(groups))
    if kinds is not None:
        text += ' AND f.kind = ANY(%s::integer[])'
        values.append(sorted(kinds))
    return Part(text, values)


def _best_kinds(
    run: Statements, build: str, words: Sequence[str], page: Sequence[tuple[int, RecordId, float, int]], texts: Part
) -> dict[int, int]:
    """The lowest kind of the texts with the best score of each record.

    The texts themselves have to give the same best score and the same number of texts as their parts.
    """
    from_parts = {number: (top, count) for number, _, top, count in page}
    from_texts = _best_texts(run, build, words, [*from_parts], texts)
    if {number: (top, count) for number, top, count, _ in from_texts} != from_parts:
        raise mismatch()
    return {number: kind for number, _, _, kind in from_texts}


def _best_texts(
    run: Statements, build: str, words: Sequence[str], numbers: list[int], texts: Part
) -> Sequence[tuple[int, float, int, int]]:
    """Of each of these records: the number, the best score, how many texts qualify, and the lowest kind of the best."""
    if not numbers:
        return ()
    passes = Part(f'r.number = ANY(%s::integer[]) AND {texts.text}', (numbers, *texts.values))
    hits = _hits(run, build, words, 'r.number, f.kind', passes)
    rows = () if hits is None else run.rows(_BEST.format(hits=hits.text), *hits.values)
    return cast('Sequence[tuple[int, float, int, int]]', rows)


def _held_words(run: Statements, words: Sequence[str]) -> dict[str, int]:
    """How many fields hold each of the words that the build has. Every one of them needs a row in the parts."""
    rows = run.rows('SELECT word, holders FROM {words} WHERE word = ANY(%s::text[])', [*words])
    holders = dict(cast('Sequence[tuple[str, int]]', rows))
    if holders:
        counts = run.rows(_QUERIED_PARTS, [*holders])
        if dict(cast('Sequence[tuple[str, int]]', counts)) != holders:
            raise mismatch()
    return holders


def _parts_hits(  # noqa: PLR0913 - the words, and what may hold them
    run: Statements,
    build: str,
    words: Sequence[str],
    passes: Part = _EVERY,
    *,
    only: Part | None = None,
    groups: Sequence[Sequence[str]] | None = None,
) -> Hits | None:
    """Word scores from the stored factors, for fields of records that pass the filter.

    ``only``: the filter as a condition on ``p.record``, if the numbers are known. ``groups``: only fields that hold a
    word from every group.
    """
    searched, _ = _searched(run, build)
    holders = _held_words(run, words)
    held = [*holders]
    held_groups = _held_groups(groups, holders)
    if not held or not all(held_groups):
        return None
    asked = Counter(words)
    weights = [asked[word] * _rarity(searched, count) for word, count in holders.items()]
    source = _parts_source(passes, held, only)
    if len(held) == 1:
        scores = Part(
            f'SELECT p.record, p.position, %s::float8 * p.part AS score, 1 AS terms FROM {{parts}} p{source.text}',  # noqa: S608
            (weights[0], *source.values),
        )
    else:
        scores = _summed_parts(held, weights, held_groups, source)
    return Hits(scores.text, scores.values, entries=sum(holders.values()))


def _held_groups(groups: Sequence[Sequence[str]] | None, holders: Collection[str]) -> list[list[str]]:
    """The groups with only the words that the build has."""
    return [[word for word in group if word in holders] for group in groups or ()]


def _summed_parts(held: list[str], weights: list[float], groups: list[list[str]], source: Part) -> Part:
    """The score of each field from the factors of several words, with a word from every group."""
    having = ' AND '.join(['bool_or(p.word = ANY(%s::text[]))'] * len(groups))
    having = f' HAVING {having}' if having else ''
    return Part(
        'SELECT p.record, p.position, count(*) AS terms, '  # noqa: S608
        # A missing part makes the score NULL, and not only smaller.
        'CASE WHEN count(p.part) = count(*) THEN sum(q.weight * p.part ORDER BY p.word COLLATE "C") END AS score '
        'FROM {parts} p JOIN unnest(%s::text[], %s::float8[]) q(word, weight) USING (word)'
        f'{source.text} GROUP BY p.record, p.position{having}',
        (held, weights, *source.values, *groups),
    )


def _parts_source(passes: Part, held: list[str], only: Part | None) -> Part:
    """The joins and conditions of the parts ``p``, and their values."""
    source = f' JOIN {{records}} r ON r.number = p.record AND {passes.text}' if passes.values else ''
    # Also with the join of the words: without this condition the server expects far too few rows.
    source += ' WHERE p.word = ANY(%s::text[])'
    values: list[object] = [*passes.values, held]
    if only is not None:
        source += f' AND {only.text}'
        values += only.values
    return Part(source, values)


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
