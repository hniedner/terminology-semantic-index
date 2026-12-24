"""The exact scan of a build in PostgreSQL: every field of every record that passes the filter, as arrays.

The server computes the scores and sends each column as one value with the binary numbers of all rows. Rows of a DB-API
cursor would be a Python object for each number.
"""

from __future__ import annotations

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
    from collections.abc import Sequence

    import numpy as np

    from .arrays import Array
    from .postgres_connection import Statements

__all__ = ['NarrowedScan', 'Part', 'scan']

# The functions of PostgreSQL that give the binary form of a number, most significant byte first.
_SENT = {'i4': 'int4send', 'i2': 'int2send', 'f4': 'float4send', 'f8': 'float8send'}
_NONE = -1


@dataclass(frozen=True, slots=True)
class Part:
    """A piece of a statement, with the values of its parameters."""

    text: str
    values: Sequence[object] = ()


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
    places = _places(selected)
    numbers, positions, kinds, similarities = cast(
        'tuple[Array[np.int32], Array[np.int32], Array[np.int16], Array[np.float32]]',
        _columns(run, fields, record='i4', position='i4', kind='i2', similarity='f4'),
    )
    record = _placed(places, numbers)
    if not numpy.array_equal(numpy.bincount(record, minlength=len(records)), held):
        raise _mismatch()
    # The server can read a table at several places at once, so the rows come in any order.
    order = numpy.lexsort((positions, record))
    record = record[order]
    lexical = numpy.full(len(order), numpy.nan, dtype=numpy.float64)
    if hits is not None:
        matched, at, scores = cast(
            'tuple[Array[np.int32], Array[np.int32], Array[np.float64]]',
            _columns(run, hits, record='i4', position='i4', score='f8'),
        )
        lexical[_found(_joined(record, positions[order]), _joined(_placed(places, matched), at))] = scores
    return Candidates(
        records=records,
        record=record,
        kind=kinds[order].astype(numpy.int8),
        lexical=lexical,
        similarity=similarities[order].astype(numpy.float32),
    )


def _mismatch() -> IndexStorageError:
    return IndexStorageError('The tables of the build do not match each other')


def _records(run: Statements, condition: Part) -> tuple[list[RecordId], list[int], list[int]]:
    """The records in order, with the number of each and the number of its fields."""
    rows = cast(
        'list[tuple[int, int, str, str]]',
        run.run(
            f'SELECT r.number, r.fields, r.key, r.source FROM {{records}} r '  # noqa: S608
            f'WHERE {condition.text} ORDER BY r.key, r.source',
            *condition.values,
        ).fetchall(),
    )
    # One text for each source, not one for each record: a large build has very many records.
    records = [RecordId(key, sys.intern(source)) for _, _, key, source in rows]
    return records, [number for number, *_ in rows], [fields for _, fields, *_ in rows]


def _places(selected: list[int]) -> Array[np.int32]:
    """For each number of a record its place in the answer."""
    numpy = load_numpy()
    numbers = numpy.array(selected, dtype=numpy.int32)
    places = numpy.full(numbers.max(initial=_NONE) + 1, _NONE, dtype=numpy.int32)
    places[numbers] = numpy.arange(len(numbers), dtype=numpy.int32)
    return places


def _columns(run: Statements, rows: Part, **types: str) -> tuple[object, ...]:
    """Each column of a query as an array. All have the same order, because one pass over the rows makes them."""
    numpy = load_numpy()
    sent = ', '.join(f"string_agg({_SENT[kind]}({name}), '')" for name, kind in types.items())
    values = run.row(f'SELECT {sent} FROM ({rows.text}) x', *rows.values) or ()  # noqa: S608
    return tuple(
        numpy.frombuffer(cast('bytes', value or b''), dtype=f'>{kind}')
        for value, kind in zip(values, types.values(), strict=True)
    )


def _placed(places: Array[np.int32], numbers: Array[np.int32]) -> Array[np.int32]:
    if numbers.max(initial=_NONE) >= len(places) or (found := places[numbers]).min(initial=0) == _NONE:
        raise _mismatch()
    return found


def _joined(record: Array[np.int32], position: Array[np.int32]) -> Array[np.int64]:
    """Record and position as one number, in their order."""
    return record.astype('i8') << 32 | position


def _found(fields: Array[np.int64], wanted: Array[np.int64]) -> Array[np.intp]:
    """Where these fields are among all, which are sorted."""
    numpy = load_numpy()
    at = numpy.searchsorted(fields, wanted)
    if at.max(initial=_NONE) >= len(fields) or not numpy.array_equal(fields[at], wanted):
        raise _mismatch()
    return at


# A field that is sent, as one binary value: with one aggregate for each column, the server would compute the similarity
# of every field once more for each of them.
_FIELD = [('record', '>i4'), ('position', '>i4'), ('kind', '>i2'), ('similarity', '>f4'), ('lexical', '>f8')]
_PACKED = (
    'int4send(record) || int4send(position) || int2send(kind) || float4send(similarity) '
    "|| float8send(coalesce(score, 'NaN'))"
)
# Equal on both sides only if every record has as many fields as were written. Not a count, in which a field too many of
# one record hides a lost one of another. A sum of these 64-bit numbers is too large for a bigint.
_CHECKSUM = 'coalesce(sum({times}hashint4extended({number}, 0)::numeric), 0)::text'
# Records whose fields are compared first, to guess a threshold, and the least number of them that has to be above it.
_SAMPLE = 1000
_LEAST = 5


@dataclass(frozen=True, slots=True)
class _Passing:
    """The records that pass the filter: how many, their fields, the checksum, and with a filter their numbers."""

    records: int
    fields: int
    checksum: str
    numbers: str | None

    def sample(self) -> list[int]:
        """Some of the numbers, spread evenly. The same ones each time."""
        step = -(-self.records // _SAMPLE)
        if self.numbers is None:
            return list(range(0, self.records, step))
        return sorted(map(int, self.numbers[1:-1].split(',')))[::step]


class NarrowedScan:
    """One search that sends the fields with a word and the nearest others, as ``store.Narrowed`` promises."""

    def __init__(self, run: Statements, condition: Part, compared: Part, hits: Part | None) -> None:
        self._run: Statements = run
        self._compared: Part = compared
        self._hits: Part | None = hits
        self._passing: _Passing = _passing(run, condition)
        self._found: int = 0 if hits is None else _count(run, hits)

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
        """The lowest similarity of all and the fields that are kept, out of one scan of the vectors.

        It has no ``OFFSET 0``, with which PostgreSQL would not aggregate in parallel.
        """
        kept = Part('true')
        if threshold > -math.inf:
            kept = Part('score IS NOT NULL OR (embedded AND similarity >= %s::real)', (threshold,))
        fields = self._scored()
        row = self._run.row(
            f'SELECT {_CHECKSUM.format(times="", number="record")}, count(score), float4send(min(similarity)), '  # noqa: S608
            f"string_agg({_PACKED}, '') FILTER (WHERE {kept.text}) FROM ({fields.text}) x",
            *kept.values,
            *fields.values,
        )
        checksum, found, lowest, packed = cast('tuple[str, int, bytes | None, bytes | None]', row)
        if (checksum, found) != (self._passing.checksum, self._found):
            raise _mismatch()
        return lowest, packed

    def _scored(self) -> Part:
        """A query for every field that passes the filter, with its similarity and the score of its words."""
        compared, hits, numbers = self._compared, self._hits, self._passing.numbers
        text = (
            'SELECT v.record, v.position, v.kind, v.embedding IS NOT NULL AS embedded, '  # noqa: S608
            f'{compared.text} AS similarity, {"h.score" if hits else "NULL::float8 AS score"} FROM {{vectors}} v'
        )
        values = [*compared.values]
        if hits is not None:
            text += f' LEFT JOIN ({hits.text}) h ON h.record = v.record AND h.position = v.position'
            values += hits.values
        if numbers is not None:
            text += ' WHERE v.record = ANY(%s::integer[])'
            values.append(numbers)
        return Part(text, values)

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
                'SELECT count(*), float4send(min(similarity)) FROM ('  # noqa: S608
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
            self._run.run(
                'SELECT number, key, source FROM {records} WHERE number = ANY(%s::integer[])', [*numbers]
            ).fetchall(),
        )
        names = {number: RecordId(key, source) for number, key, source in rows}
        if not names.keys() >= set(numbers):
            raise _mismatch()
        return [names[number] for number in numbers]


def _passing(run: Statements, condition: Part) -> _Passing:
    numbers = "coalesce(array_agg(r.number), '{{}}')::text" if condition.values else 'NULL'
    checksum = _CHECKSUM.format(times='r.fields * ', number='r.number')
    row = run.row(
        f'SELECT count(*), coalesce(sum(r.fields), 0), {checksum}, {numbers} FROM {{records}} r '  # noqa: S608
        f'WHERE {condition.text}',
        *condition.values,
    )
    return _Passing(*cast('tuple[int, int, str, str | None]', row))


def _count(run: Statements, hits: Part) -> int:
    (count,) = cast('tuple[int]', run.row(f'SELECT count(*) FROM ({hits.text}) x', *hits.values))  # noqa: S608
    return count


def _real(sent: bytes | None) -> float:
    """A number in the binary form of the server, which no setting of a connection rounds. NaN if there is none."""
    return math.nan if sent is None else cast('float', load_numpy().frombuffer(sent, dtype='>f4').item())
