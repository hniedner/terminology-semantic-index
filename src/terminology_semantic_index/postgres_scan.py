"""The exact scan of a build in PostgreSQL: every field of every record that passes the filter, as arrays.

The server computes the scores and sends each column as one value with the binary numbers of all rows. Rows of a DB-API
cursor would be a Python object for each number.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math
import sys
from typing import TYPE_CHECKING
from typing import cast

from .arrays import load_numpy
from .errors import IndexStorageError
from .store import Candidates
from .store import Nearest
from .store import RecordId

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

    import numpy as np

    from .arrays import Array
    from .postgres_connection import Statements

__all__ = ['Hits', 'NarrowedScan', 'Part', 'find_passing', 'mismatch', 'scan']

# The functions of PostgreSQL that give the binary form of a number, most significant byte first.
_SENT = {'i4': 'int4send', 'i2': 'int2send', 'f4': 'float4send', 'f8': 'float8send'}
_NONE = -1


@dataclass(frozen=True, slots=True)
class Part:
    """A piece of a statement, with the values of its parameters."""

    text: str
    values: Sequence[object] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class Hits(Part):
    """A query for the fields that hold a word: ``record``, ``position``, ``score`` and ``terms``.

    ``terms`` is how many of the words the field holds. ``entries`` adds up for each word how many fields of the build
    hold it.
    """

    entries: int


def scan(run: Statements, condition: Part, compared: Part, hits: Part | None) -> Candidates:
    """The records ``r`` that pass the condition, with the scores of all their fields.

    ``compared`` is the similarity of a vector ``v``. ``hits`` is a query for the fields that hold a word: ``record``,
    ``position`` and ``score``.
    """
    numpy = load_numpy()
    records, selected, held = _records(run, condition)
    # The numbers and not the condition: PostgreSQL cannot know how many records pass that. If it guesses too few, it
    # reads the vectors of most records one by one through an index.
    only = ' WHERE v.record = ANY(%s::integer[])' if condition.values else ''
    fields = Part(
        f'SELECT v.record, v.position, v.kind, {compared.text} AS similarity FROM {{vectors}} v{only}',  # noqa: S608
        (*compared.values, *([selected] if only else ())),
    )
    placed = _Places(selected)
    numbers, positions, kinds, similarities = cast(
        'tuple[Array[np.int32], Array[np.int32], Array[np.int16], Array[np.float32]]',
        _columns(run, fields, record='i4', position='i4', kind='i2', similarity='f4'),
    )
    record = placed.of(numbers)
    if not numpy.array_equal(numpy.bincount(record, minlength=len(records)), held):
        raise mismatch()
    # The server can read a table at several places at once, so the rows come in any order.
    order = numpy.lexsort((positions, record))
    record = record[order]
    lexical = numpy.full(len(order), numpy.nan, dtype=numpy.float64)
    if hits is not None:
        matched, at, scores = cast(
            'tuple[Array[np.int32], Array[np.int32], Array[np.float64]]',
            _columns(run, hits, record='i4', position='i4', score='f8'),
        )
        lexical[_found(_joined(record, positions[order]), _joined(placed.of(matched), at))] = scores
    return Candidates(
        records=records,
        record=record,
        kind=kinds[order].astype(numpy.int8),
        lexical=lexical,
        similarity=similarities[order].astype(numpy.float32),
    )


def mismatch() -> IndexStorageError:
    return IndexStorageError('The tables of the build do not match each other')


def _records(run: Statements, condition: Part) -> tuple[list[RecordId], list[int], list[int]]:
    """The records in order, with the number of each and the number of its fields."""
    rows = cast(
        'list[tuple[int, int, str, str]]',
        run.rows(
            f'SELECT r.number, r.fields, r.key, r.source FROM {{records}} r '  # noqa: S608
            f'WHERE {condition.text} ORDER BY r.key, r.source',
            *condition.values,
        ),
    )
    # One text for each source, not one for each record: a large build has very many records.
    records = [RecordId(key, sys.intern(source)) for _, _, key, source in rows]
    return records, [number for number, *_ in rows], [fields for _, fields, *_ in rows]


class _Places:
    """The place in the answer of each number of a record. No table by the number, which a damaged row can make huge."""

    def __init__(self, selected: list[int]) -> None:
        numpy = load_numpy()
        numbers = numpy.array(selected, dtype=numpy.int32)
        order = numpy.argsort(numbers)
        self._places: Array[np.int32] = order.astype(numpy.int32)
        self._numbers: Array[np.int32] = numbers[order]

    def of(self, numbers: Array[np.int32]) -> Array[np.int32]:
        return self._places[_found(self._numbers, numbers)]


def _columns(run: Statements, rows: Part, **types: str) -> tuple[object, ...]:
    """Each column of a query as an array. All have the same order, because one pass over the rows makes them."""
    numpy = load_numpy()
    sent = ', '.join(f"string_agg({_SENT[kind]}({name}), '') AS {name}" for name, kind in types.items())
    values = run.row(f'SELECT {sent} FROM ({rows.text}) x', *rows.values) or ()  # noqa: S608
    return tuple(
        numpy.frombuffer(cast('bytes', value or b''), dtype=f'>{kind}')
        for value, kind in zip(values, types.values(), strict=True)
    )


def _joined(record: Array[np.int32], position: Array[np.int32]) -> Array[np.int64]:
    """Record and position as one number, in their order."""
    return record.astype('i8') << 32 | position


def _found[Number: (np.int32, np.int64)](sorted_: Array[Number], wanted: Array[Number]) -> Array[np.intp]:
    """Where these numbers are among all, which are sorted."""
    numpy = load_numpy()
    at = numpy.searchsorted(sorted_, wanted)
    if at.max(initial=_NONE) >= len(sorted_) or not numpy.array_equal(sorted_[at], wanted):
        raise mismatch()
    return at


# A field that is sent, as one binary value: with one aggregate for each column, the server would compute the similarity
# of every field once more for each of them.
_FIELD = [('record', '>i4'), ('position', '>i4'), ('kind', '>i2'), ('similarity', '>f4'), ('lexical', '>f8')]
_PACKED = (
    'int4send(record) || int4send(position) || int2send(kind) || float4send(similarity) '
    "|| float8send(coalesce(score, 'NaN'))"
)
# Check how the scanned fields are distributed across records, not just how many there are.
# A sum of these 64-bit numbers is too large for a bigint.
_CHECKSUM = 'coalesce(sum({times}hashint4extended({number}, 0)::numeric), 0)::text'
# The shorter list of record numbers, preferring matches on a tie.
_SHORTER_NUMBERS = (
    'coalesce(CASE WHEN 2 * count(*) FILTER (WHERE passes) > count(*) THEN array_agg(number) FILTER (WHERE NOT passes) '
    "ELSE array_agg(number) FILTER (WHERE passes) END, '{{}}')::text"
)
# Records whose fields are compared first, to guess a threshold, and the least number of them that has to be above it.
_SAMPLE = 1000
_LEAST = 5
# From this many entries on, the words are looked up once and not by each process of a parallel scan. Left to itself,
# the server hashes all vectors, and writes them to the disk, for a single word that it knows to be frequent. In a
# trial with 930,000 fields that began between 1,000 and 1,500 entries.
_MANY = 1000


@dataclass(frozen=True, slots=True)
class Passing:
    """The records that pass the filter: how many, their fields and the checksum. With a filter also a list of numbers.

    That is the shorter one, because the server compares every field with it: of the records that pass, or if
    ``excluded``, of the ``others``, which do not.
    """

    records: int
    fields: int
    checksum: str
    others: int
    numbers: str | None

    @property
    def excluded(self) -> bool:
        """Whether the list holds nonmatches. Like _SHORTER_NUMBERS, it uses matches on a tie."""
        return self.records > self.others

    def condition(self, column: str) -> Part | None:
        """The filter as a condition on the number of a record, or None if there is no filter."""
        if self.numbers is None:
            return None
        return Part(f'{column} {"<> ALL" if self.excluded else "= ANY"}(%s::integer[])', (self.numbers,))

    def sample(self) -> list[int]:
        """Some of the numbers, spread evenly. The same ones each time."""
        listed = _listed(self.numbers)
        places = range(0, self.records, -(-self.records // _SAMPLE))
        if self.numbers is None or self.excluded:
            return _numbers_beside(listed, places)
        return [listed[place] for place in places]


def _numbers_beside(others: list[int], places: Iterable[int]) -> list[int]:
    """The numbers at these places among the records that are not in ``others``, which is sorted."""
    # So many pass before each of the others. A place among those that pass is moved by the others before it.
    before = [number - at for at, number in enumerate(others)]
    return [place + bisect_right(before, place) for place in places]


def _listed(numbers: str | None) -> list[int]:
    return sorted(map(int, numbers[1:-1].split(','))) if numbers and numbers != '{}' else []


class NarrowedScan:
    """One search that sends the fields with a word and the nearest others, as ``store.Narrowed`` promises."""

    def __init__(self, run: Statements, passing: Passing, compared: Part, hits: Hits | None) -> None:
        self._run: Statements = run
        self._compared: Part = compared
        self._hits: Hits | None = hits
        self._passing: Passing = passing

    def nearest(self, fields: int) -> Nearest:
        numpy = load_numpy()
        passing, threshold = self._passing, self._threshold(fields)
        lowest, packed = self._scanned(threshold)
        rows = numpy.frombuffer(packed or b'', dtype=_FIELD)
        rows = rows[numpy.lexsort((rows['position'], rows['record']))]
        similarity = rows['similarity'].astype(numpy.float32)
        there = similarity[~numpy.isnan(similarity)]
        return Nearest(
            record=rows['record'].astype(numpy.int32),
            kind=rows['kind'].astype(numpy.int8),
            lexical=rows['lexical'].astype(numpy.float64),
            similarity=similarity,
            threshold=threshold if len(rows) < passing.fields else -math.inf,
            lowest=_real(lowest),
            # The threshold is the similarity of a field that passes, so the nearest field is always among these.
            highest=float(there.max()) if len(there) else math.nan,
            total=passing.records,
        )

    def _scanned(self, threshold: float) -> tuple[bytes | None, bytes | None]:
        """The lowest similarity of all and the fields that are kept, out of one scan of the vectors."""
        kept = Part('true')
        if threshold > -math.inf:
            kept = Part('score IS NOT NULL OR (embedded AND similarity >= %s::real)', (threshold,))
        words, fields = self._words(), self._scored()
        row = self._run.row(
            f'{words.text} SELECT {_CHECKSUM.format(times="", number="record")} AS checksum, '  # noqa: S608
            'coalesce(sum(terms) FILTER (WHERE score IS NOT NULL), 0)::bigint AS found, '
            '(SELECT coalesce(sum(terms), 0)::bigint FROM w) AS expected, '
            'float4send(min(similarity)) AS lowest, '
            f"string_agg({_PACKED}, '') FILTER (WHERE {kept.text}) AS packed FROM ({fields.text}) x",
            *words.values,
            *kept.values,
            *fields.values,
        )
        checksum, found, expected, lowest, packed = cast('tuple[str, int, int, bytes | None, bytes | None]', row)
        if (checksum, found) != (self._passing.checksum, expected):
            raise mismatch()
        return lowest, packed

    def _has_many(self) -> bool:
        return self._hits is not None and self._hits.entries >= _MANY

    def _words(self) -> Part:
        """The fields with a word, as ``w``. A helper of the server cannot read what is materialized."""
        hits = self._hits
        if hits is None:
            return Part('WITH w AS (SELECT 0 AS terms WHERE false)')
        once = 'MATERIALIZED' if self._has_many() else 'NOT MATERIALIZED'
        return Part(f'WITH w AS {once} ({hits.text})', hits.values)

    def _scored(self) -> Part:
        """A query for every field that passes the filter, with its similarity and the score of its words.

        With many words, the similarity is computed before the join (``OFFSET 0``), by helpers if there are some: so no
        vector is kept for the join. The server overrates what it costs to send these small rows.
        """
        compared, only = self._compared, self._passing.condition('v.record')
        fields = (
            'SELECT v.record, v.position, v.kind, v.embedding IS NOT NULL AS embedded, '  # noqa: S608
            f'{compared.text} AS similarity FROM {{vectors}} v'
        )
        values = [*compared.values]
        if only is not None:
            fields += f' WHERE {only.text}'
            values += only.values
        if self._hits is None:
            return Part(f'SELECT s.*, NULL::float8 AS score, 0 AS terms FROM ({fields}) s', values)  # noqa: S608
        if self._has_many():
            _ = self._run.run('SET LOCAL parallel_tuple_cost = 0')
            fields += ' OFFSET 0'
        return Part(
            f'SELECT s.*, w.score, w.terms FROM ({fields}) s '  # noqa: S608
            'LEFT JOIN w ON w.record = s.record AND w.position = s.position',
            values,
        )

    def _threshold(self, fields: int) -> float:
        """A similarity that about this many fields reach, as far as a sample tells."""
        passing = self._passing
        if fields >= passing.fields:
            return -math.inf
        sample = passing.sample()
        above = max(math.ceil(fields * len(sample) / passing.records), _LEAST)
        found, least = cast(
            'tuple[int, bytes | None]',
            self._run.row(
                'SELECT count(*) AS found, float4send(min(similarity)) AS least FROM ('  # noqa: S608
                f'SELECT {self._compared.text} AS similarity FROM {{vectors}} v '
                'WHERE v.record = ANY(%s::integer[]) AND v.embedding IS NOT NULL '
                'ORDER BY similarity DESC LIMIT %s) x',
                *self._compared.values,
                sample,
                above,
            ),
        )
        return _real(least) if found == above else -math.inf

    def identify(self, numbers: Sequence[int]) -> list[RecordId]:
        rows = cast(
            'list[tuple[int, str, str]]',
            self._run.rows('SELECT number, key, source FROM {records} WHERE number = ANY(%s::integer[])', [*numbers]),
        )
        names = {number: RecordId(key, source) for number, key, source in rows}
        if not names.keys() >= set(numbers):
            raise mismatch()
        return [names[number] for number in numbers]


def find_passing(run: Statements, condition: Part) -> Passing:
    """The records ``r`` that pass the condition."""
    # Without the OFFSET, the server would look at the attributes once more for each of the columns.
    once, numbers = (' OFFSET 0', _SHORTER_NUMBERS) if condition.values else ('', 'NULL')
    checksum = _CHECKSUM.format(times='passes::integer * fields * ', number='number')
    row = run.row(
        'SELECT count(*) FILTER (WHERE passes) AS records, '  # noqa: S608
        f'coalesce(sum(fields) FILTER (WHERE passes), 0) AS fields, {checksum} AS checksum, '
        f'count(*) FILTER (WHERE NOT passes) AS others, {numbers} AS numbers '
        f'FROM (SELECT r.number, r.fields, coalesce({condition.text}, false) AS passes FROM {{records}} r{once}) x',
        *condition.values,
    )
    return Passing(*cast('tuple[int, int, str, int, str | None]', row))


def _real(sent: bytes | None) -> float:
    """A number in the binary form of the server, which no setting of a connection rounds. NaN if there is none."""
    return math.nan if sent is None else cast('float', load_numpy().frombuffer(sent, dtype='>f4').item())
