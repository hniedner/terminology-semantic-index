"""The exact scan of a build in PostgreSQL: every field of every record that passes the filter, as arrays.

The server computes the scores and sends each column as one value with the binary numbers of all rows. Rows of a DB-API
cursor would be a Python object for each number.
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import TYPE_CHECKING
from typing import cast

from .errors import IndexStorageError
from .ranking import load_numpy
from .store import Candidates
from .store import RecordId

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

    from .postgres_connection import Statements
    from .ranking import Array

__all__ = ['Part', 'scan']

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
