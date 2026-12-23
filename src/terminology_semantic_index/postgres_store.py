"""An index in one schema of PostgreSQL with pgvector: the store interface, with an exact scan of all vectors."""

from __future__ import annotations

from collections import Counter
from collections.abc import Generator
from collections.abc import Iterable
from contextlib import contextmanager
from contextlib import nullcontext
from contextlib import suppress
from itertools import batched
import json
import math
import re
import struct
from typing import TYPE_CHECKING
from typing import cast
import uuid

from .catalog import Counts
from .errors import IndexCapabilityError
from .errors import IndexCompatibilityError
from .errors import IndexStateError
from .errors import IndexStorageError
from .postgres_connection import READ
from .postgres_connection import WRITE
from .postgres_connection import transaction
from .postgres_scan import Part
from .postgres_scan import scan
from .records import is_build_id
from .store import BuildGoneError
from .store import CatalogConflictError
from .store import FieldRow
from .store import RecordId
from .store import RecordRow
from .store import StoredCatalog

if TYPE_CHECKING:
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
# Of one word in one tsvector.
_MOST_PLACES = 256

# "C" compares by the bytes of UTF-8, whose order is that of the code points.
_COLLECTION = (
    'CREATE TABLE {catalog} (version text NOT NULL, document text NOT NULL, format integer NOT NULL)',
    # `written` counts the records, and gives the next one its number. `searched` is the number of fields with words,
    # and `length` how many words they have on average.
    (
        'CREATE TABLE {builds} (build text PRIMARY KEY, dimensions integer NOT NULL, similarity text NOT NULL, '
        "state text NOT NULL DEFAULT 'open', written integer NOT NULL DEFAULT 0, "
        'searched bigint NOT NULL DEFAULT 0, length double precision NOT NULL DEFAULT 0)'
    ),
)
_BUILD = (
    # A search reads every row without the payload, so that is kept apart if the row is longer than this.
    (
        'CREATE TABLE {records} (number integer PRIMARY KEY, key text COLLATE "C" NOT NULL, '
        'source text COLLATE "C" NOT NULL, payload text NOT NULL, attributes jsonb NOT NULL, UNIQUE (key, source)) '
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
_FINISHED = (
    "UPDATE {builds} b SET state = 'finished', searched = held.fields, length = held.length FROM "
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

# PostgreSQL can hold no text with one of these, so none is found.
_NEVER_STORED = re.compile('[\0\ud800-\udfff]')


class PostgresStore:
    """A collection in the schema ``schema``, which the first catalog creates if it does not exist.

    ``connect`` returns a DB-API connection to the primary server whose driver takes ``%s`` parameters, outside of
    autocommit mode and with rows as sequences. Each operation takes one, uses it alone and closes it, so ``close`` can
    give it back to a pool. Time limits are settings of the connection, and so is the search path, on which the type
    ``vector`` has to be.

    A removal waits for the reads of that build that already began.
    """

    def __init__(self, connect: Connect, schema: str) -> None:
        if not re.fullmatch(r'[a-z_][a-z0-9_]{0,62}', schema):
            raise ValueError(
                'The name of a schema has 1 to 63 of the characters a-z, 0-9 and _, and starts with no digit'
            )
        self._connect: Connect = connect
        self._schema: str = schema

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
        return transaction(self._connect, mode, names, self.location)

    def _table(self, name: str) -> str:
        return f'"{self._schema}".{name}'

    def _has(self, run: Statements, name: str) -> bool:
        return run.row('SELECT to_regclass(%s) IS NOT NULL', self._table(name)) == (True,)

    @contextmanager
    def _build(self, build: str, mode: str) -> Generator[Statements]:
        """A transaction on the tables of a build. If it fails because the build is not there, the error says so."""
        _require_id(build)
        try:
            with self._transaction(mode, build) as run:
                yield run
        except IndexStorageError:
            with self._transaction(READ) as run:
                if self._has(run, f'records_{build}'):
                    raise
            raise _gone(build) from None

    @contextmanager
    def _read(self, build: str) -> Generator[Statements]:
        """One snapshot of a build. A removal waits until it ends, so no table can go away in between."""
        with self._build(build, READ) as run:
            # The first table that `remove` drops. The snapshot is taken after the lock, by the first query.
            _ = run.run('LOCK TABLE {records} IN ACCESS SHARE MODE')
            yield run

    # The catalog

    def catalog_version(self) -> str | None:
        stored = self._catalog('version')
        return None if stored is None else stored[0]

    def read_catalog(self) -> StoredCatalog | None:
        stored = self._catalog('version, document')
        return None if stored is None else StoredCatalog(*stored)

    def _catalog(self, columns: str) -> tuple[str, ...] | None:
        with self._transaction(READ) as run:
            if not self._has(run, 'catalog'):
                return None
            stored = run.row(f'SELECT format, {columns} FROM {{catalog}}')  # noqa: S608 - the names above
        if stored is None:
            raise IndexStorageError(f'{self.location} has lost its catalog')
        if stored[0] != FORMAT:
            raise IndexCompatibilityError(
                f'{self.location} has format {stored[0]}, and this version of the package reads {FORMAT}'
            )
        return cast('tuple[str, ...]', stored[1:])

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
        if not self._has(run, 'catalog'):
            return False
        update = 'UPDATE {catalog} SET version = %s, document = %s WHERE version = %s'
        return run.run(update, version, document, expected).rowcount == 1

    def _create_collection(self, run: Statements) -> None:
        _require_server(run)
        # Until the end of the transaction. Whoever waits for it finds the collection there.
        _ = run.run('SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))', self._table('catalog'))
        if self._has(run, 'catalog'):
            raise CatalogConflictError('The collection exists already')
        # Not `IF NOT EXISTS`, which needs the right to create a schema also if it is there.
        if run.row('SELECT 1 FROM pg_namespace WHERE nspname = %s', self._schema) is None:
            _ = run.run('CREATE SCHEMA {schema}')
        for statement in _COLLECTION:
            _ = run.run(statement)

    # Building

    def lease(self, build_id: str) -> AbstractContextManager[None]:
        """Does nothing: the builder can run on another host, and a lost connection would not prove that it is dead."""
        _require_id(build_id)
        return nullcontext()

    def is_abandoned(self, build_id: str) -> bool | None:
        """Unknown, for the same reason."""
        _require_id(build_id)
        return None

    def create(self, build_id: str, layout: Layout) -> None:
        _require_id(build_id)
        with self._transaction(WRITE, build_id) as run:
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

    def write(self, build_id: str, rows: Sequence[RecordRow]) -> None:
        # The mark is stored first and goes only together with the rows, so it stays whatever stops the write.
        with self._build(build_id, WRITE) as run:
            state, first, similarity = _locked(run, build_id)
            _require_open(build_id, state)
            _ = run.run("UPDATE {builds} SET state = 'writing' WHERE build = %s", build_id)
        with self._build(build_id, WRITE) as run:
            # Locks the row, so that a removal waits.
            added = run.run(
                "UPDATE {builds} SET state = 'open', written = written + %s WHERE build = %s", len(rows), build_id
            )
            if added.rowcount != 1:
                raise _gone(build_id)
            for chunk in batched(enumerate(rows, first), CHUNK):
                _store(run, chunk, similarity)

    def finish(self, build_id: str) -> None:
        with self._build(build_id, WRITE) as run:
            state, _, _ = _locked(run, build_id)
            if state == 'finished':
                return
            _require_open(build_id, state)
            for statement in _FINISH:
                _ = run.run(statement)
            _ = run.run(_FINISHED, build_id)

    def counts(self, build_id: str) -> Counts:
        with self._read(build_id) as run:
            found = run.row(
                'SELECT (SELECT count(*) FROM {records}), count(*), count(v.embedding) FROM {records} r '
                'JOIN {fields} f ON f.record = r.number JOIN {vectors} v USING (record, position)'
            )
        records, fields, vectors = cast('tuple[int, int, int]', found)
        return Counts(records=records, fields=fields, vectors=vectors)

    def remove(self, build_id: str) -> None:
        with suppress(BuildGoneError), self._build(build_id, WRITE) as run:
            _ = run.run('DELETE FROM {builds} WHERE build = %s', build_id)
            _ = run.run('DROP TABLE IF EXISTS {records}, {fields}, {vectors}, {words}')

    # Reading

    def read(self, build_id: str, records: Iterable[RecordId]) -> Mapping[RecordId, str]:
        asked = list(filter(_is_possible, records))
        with self._read(build_id) as run:
            rows = run.run(
                'SELECT r.key, r.source, r.payload FROM unnest(%s::text[], %s::text[]) asked(key, source) '
                'JOIN {records} r USING (key, source)',
                [record.key for record in asked],
                [record.source for record in asked],
            ).fetchall()
        return {RecordId(key, source): payload for key, source, payload in cast('list[tuple[str, str, str]]', rows)}

    def scan(self, build_id: str) -> Generator[RecordRow]:
        with self._read(build_id) as run:
            # A cursor of the server, because a driver keeps the whole answer in memory otherwise. JSON brings all
            # fields of a record in one value that every driver reads in the same way.
            _ = run.run(
                'DECLARE scan NO SCROLL CURSOR FOR SELECT r.key, r.source, r.payload, r.attributes::text, '
                '(SELECT json_agg(json_build_array(f.kind, f.text, f.name) ORDER BY f.position)::text '
                'FROM {fields} f WHERE f.record = r.number) FROM {records} r ORDER BY r.key, r.source'
            )
            while chunk := run.run(f'FETCH {_FETCHED} FROM scan').fetchall():
                yield from map(_record, cast('list[tuple[str, str, str, str, str | None]]', chunk))

    def exact(self, build_id: str, name: str, condition: Filter) -> Mapping[RecordId, int]:
        passes = _condition(condition)
        with self._read(build_id) as run:
            rows = run.run(
                'SELECT r.key, r.source, min(f.kind) FROM {fields} f JOIN {records} r ON r.number = f.record '  # noqa: S608
                f'WHERE f.name = %s AND {passes.text} GROUP BY r.number',
                _name(name),
                *passes.values,
            ).fetchall()
        return {RecordId(key, source): kind for key, source, kind in cast('list[tuple[str, str, int]]', rows)}

    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        with self._read(build_id) as run:
            hits = _hits(run, build_id, words, 'r.key, r.source, f.kind', _condition(condition))
            if hits is None:
                return
            rows = run.run(hits.text, *hits.values)
            while chunk := cast('list[tuple[str, str, int, float]]', rows.fetchmany(_FETCHED)):
                for key, source, kind, score in chunk:
                    yield RecordId(key, source), kind, score

    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        passes = _condition(condition)
        with self._read(build_id) as run:
            similarity, dimensions = cast(
                'tuple[str, int]', run.row('SELECT similarity, dimensions FROM {builds} WHERE build = %s', build_id)
            )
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
        with self._read(build_id) as run:
            (total,) = cast('tuple[int]', run.row(query, *values))
        return total


def _require_id(build: str) -> None:
    """Only a hexadecimal id can become part of a statement."""
    if not is_build_id(build):
        raise ValueError('A build id has 32 lowercase hexadecimal characters')


def _gone(build: str) -> BuildGoneError:
    return BuildGoneError(f'The store holds no build {build}')


def _server(run: Statements) -> tuple[int, int]:
    """The major and the minor version of the server."""
    (number,) = cast('tuple[int]', run.row("SELECT current_setting('server_version_num')::integer"))
    return divmod(number, 10_000)


def _require_server(run: Statements) -> None:
    _require_version('PostgreSQL', _server(run), MINIMUM_SERVER)
    encoding, extension = cast(
        'tuple[str, str | None]',
        run.row(
            "SELECT current_setting('server_encoding'), (SELECT extversion FROM pg_extension WHERE extname = 'vector')"
        ),
    )
    if encoding != 'UTF8':
        raise IndexCapabilityError(f'The index needs a database with the encoding UTF8; this one has {encoding}')
    if extension is None:
        raise IndexCapabilityError('The database lacks pgvector. An administrator runs: CREATE EXTENSION vector')
    major, minor = map(int, extension.split('.')[:2])
    _require_version('pgvector', (major, minor), MINIMUM_VECTOR)


def _require_version(what: str, found: tuple[int, int], minimum: tuple[int, int]) -> None:
    if found < minimum:
        raise IndexCapabilityError(
            f'The index needs {what} {minimum[0]}.{minimum[1]} or later; this server has {found[0]}.{found[1]}'
        )


def _locked(run: Statements, build: str) -> tuple[str, int, str]:
    """The state of a build, the number of its records and its similarity. A removal then waits for this transaction."""
    row = run.row('SELECT state, written, similarity FROM {builds} WHERE build = %s FOR UPDATE', build)
    if row is None:
        raise _gone(build)
    return cast('tuple[str, int, str]', row)


def _require_open(build: str, state: str) -> None:
    if state != 'open':
        reason = 'is finished' if state == 'finished' else 'lacks the records of a write that failed'
        raise IndexStateError(f'Build {build} {reason}, so it takes no more')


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


def _hits(run: Statements, build: str, words: Sequence[str], columns: str, passes: Part) -> Part | None:
    """A query for the fields ``f`` of records ``r`` that hold one of the words, or None if no field does."""
    rows = cast(
        'list[tuple[str, int, int, float]]',
        run.run(
            'SELECT w.word, w.holders, b.searched, b.length FROM {words} w CROSS JOIN {builds} b '
            'WHERE w.word = ANY(%s::text[]) AND b.build = %s',
            list(words),
            build,
        ).fetchall(),
    )
    if not rows:
        return None
    # As in SQLite, a word that the query holds twice counts twice.
    asked = Counter(words)
    held = [word for word, *_ in rows]
    weights = [asked[word] * _rarity(searched, holders) for word, holders, searched, _ in rows]
    return Part(
        f'SELECT {columns}, {_BM25} AS score FROM {{fields}} f JOIN {{records}} r ON r.number = f.record '  # noqa: S608
        f'WHERE f.words @@ %s::tsquery AND {passes.text}',
        (weights, held, rows[0][3], held, _any_of(held), *passes.values),
    )


def _rarity(fields: int, holders: int) -> float:
    """The weight of a word. One that more than half of the fields hold keeps a small weight, as in SQLite."""
    weight = math.log((fields - holders + 0.5) / (holders + 0.5))
    return weight if weight > 0 else 1e-6


def _vector(packed: bytes) -> str:
    """The text of a vector. Nine digits are enough to give the same number again."""
    numbers = struct.unpack(f'<{len(packed) // 4}f', packed)
    return f'[{",".join(["%.9g"] * len(numbers)) % numbers}]'


def _columns(rows: Iterable[Sequence[object]]) -> list[list[object]]:
    """The values of each column, as the parameters of one statement for all rows."""
    return [list(column) for column in zip(*rows, strict=True)]


def _store(run: Statements, rows: Sequence[tuple[int, RecordRow]], similarity: str) -> None:
    records = _columns((number, *row.id, row.payload, json.dumps(dict(row.attributes))) for number, row in rows)
    _ = run.run(
        'INSERT INTO {records} SELECT * FROM unnest(%s::integer[], %s::text[], %s::text[], %s::text[], %s::jsonb[])',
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
    return RecordRow(
        id=RecordId(key, source),
        payload=payload,
        fields=tuple(
            FieldRow(kind=kind, text=text, words=None, name=name, vector=None)
            for kind, text, name in cast('list[tuple[int, str, str | None]]', json.loads(fields))
        ),
        attributes={
            name: tuple(values) for name, values in cast('dict[str, list[str]]', json.loads(attributes)).items()
        },
    )
