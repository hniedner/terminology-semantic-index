"""The exact scan of a SQLite build: every field of every record that passes the filter, as arrays."""

from __future__ import annotations

from array import array
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
import sys
from typing import TYPE_CHECKING
from typing import cast

from .arrays import load_numpy
from .errors import IndexCapabilityError
from .errors import IndexCompatibilityError
from .errors import IndexStorageError
from .sqlite_turns import blocks
from .sqlite_turns import rows_of
from .store import Candidates
from .store import RecordId

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence
    import sqlite3

    import numpy as np

    from .arrays import Array

__all__ = ['NO_SLOT', 'Selection', 'require_right_products', 'scan']

_ROWS = 256
# Vectors of which the lengths are computed at once.
_CHUNK = 2048
# The slot of a field that has no vector.
NO_SLOT = -1
_PLAIN = [('record', 'i8'), ('field', 'i8'), ('kind', 'i1')]
_HIT = [('record', 'i8'), ('field', 'i8'), ('slot', 'i8'), ('score', 'f8')]


@dataclass(frozen=True, slots=True)
class Selection:
    """The records of a build that pass a filter: a condition on a record ``r`` and the values it needs."""

    conn: sqlite3.Connection
    build: int
    condition: str
    values: Sequence[object]

    def rows(self, query: str) -> sqlite3.Cursor:
        """The query names the build in its own table with the first value, so that no row of another one is read."""
        return self.conn.execute(query.format(condition=self.condition), (self.build, *self.values))


@dataclass(frozen=True, slots=True)
class _Places:
    """Where each row is in the order of the answer, found by its number in the database."""

    numbers: Array[np.int64]
    order: Array[np.intp]

    def of(self, records: Array[np.int64]) -> Array[np.intp]:
        numpy = load_numpy()
        found = numpy.searchsorted(self.numbers, records)
        found[found == len(self.numbers)] = 0
        if len(records) and not (len(self.numbers) and numpy.array_equal(self.numbers[found], records)):
            raise IndexStorageError('The search structures of the build do not match its rows')
        return self.order[found]


@dataclass(frozen=True, slots=True)
class _Fields:
    """The embedded fields, then the plain ones.

    The embedded ones of the record at place ``n`` are ``sizes[n]`` entries from ``starts[n]`` on.
    """

    record: Array[np.int32]
    kind: Array[np.int8]
    similarity: Array[np.float32]
    starts: Array[np.int64]
    sizes: Array[np.int64]


def scan(
    selection: Selection, query: bytes, similarity: str, hits: Iterable[tuple[int, int, int, float]]
) -> Candidates:
    """Compare the query with every vector, and give the fields in ``hits`` their lexical score.

    A hit is the number of the record and of the field, the slot of the field's vector or ``NO_SLOT``, and the score.
    """
    numpy = load_numpy()
    records, places = _records(selection)
    try:
        plain = numpy.fromiter(_plain(selection), dtype=_PLAIN)
    except OverflowError:
        raise IndexStorageError('Stored fields have an unknown kind') from None
    # Tiny components can round to zero when computing float32 norms or products.
    with numpy.errstate(under='ignore'):
        fields = _compare(selection, places, len(plain), numpy.frombuffer(query, dtype='<f4'), similarity)
    first = len(fields.record) - len(plain)
    fields.record[first:] = places.of(plain['record'])
    fields.kind[first:] = plain['kind']
    fields.similarity[first:] = numpy.nan
    return Candidates(
        records=records,
        record=fields.record,
        kind=fields.kind,
        lexical=_lexical(hits, places, fields, plain['field']),
        similarity=fields.similarity,
    )


def _records(selection: Selection) -> tuple[list[RecordId], _Places]:
    numpy = load_numpy()
    numbers = array('q')
    records = list[RecordId]()
    rows = selection.rows(
        'SELECT r.id, r.key, r.source FROM records r WHERE r.build = ? AND {condition} ORDER BY r.key, r.source'
    )
    for number, key, source in cast('Iterable[tuple[int, str, str]]', rows_of(rows)):
        numbers.append(number)
        # One text for each source, not one for each record: a large build has very many records.
        records.append(RecordId(key, sys.intern(source)))
    listed = numpy.frombuffer(numbers, dtype=numpy.int64)
    order = numpy.argsort(listed)
    return records, _Places(listed[order], order)


def _whole(numbers: Iterable[int]) -> Array[np.int64]:
    numpy = load_numpy()
    return numpy.fromiter(numbers, dtype=numpy.int64)


def _plain(selection: Selection) -> Iterable[tuple[int, int, int]]:
    """The fields without a vector: the number of the record and of the field, and the kind."""
    rows = selection.rows(
        'SELECT f.record, f.id, f.kind FROM fields f INDEXED BY fields_plain CROSS JOIN records r ON r.id = f.record '
        'WHERE f.build = ? AND f.slot IS NULL AND {condition} ORDER BY f.id'
    )
    return cast('Iterable[tuple[int, int, int]]', rows_of(rows))


def _compare(selection: Selection, places: _Places, plain: int, query: Array[np.float32], similarity: str) -> _Fields:
    """Every embedded field, and after them room for the plain ones, so that no array is copied to append them."""
    numpy = load_numpy()
    require_right_products()
    joined = 'FROM vectors v CROSS JOIN records r ON r.id = v.record WHERE v.build = ? AND {condition}'
    (size,) = cast('tuple[int]', selection.rows(f'SELECT coalesce(sum(length(v.kinds)), 0) {joined}').fetchone())
    fields = _Fields(
        record=numpy.empty(size + plain, dtype=numpy.int32),
        kind=numpy.empty(size + plain, dtype=numpy.int8),
        similarity=numpy.empty(size + plain, dtype=numpy.float32),
        starts=numpy.zeros(len(places.numbers), dtype=numpy.int64),
        sizes=numpy.zeros(len(places.numbers), dtype=numpy.int64),
    )
    compared = _unit(query) if similarity == 'cosine' else query
    start = 0
    for numbers, kinds, blobs in _batches(selection.rows(f'SELECT v.record, v.kinds, v.vector {joined}'), len(query)):
        place = places.of(_whole(numbers))
        sizes = _whole(map(len, kinds))
        ends = start + numpy.cumsum(sizes)
        end = start + int(sizes.sum())
        fields.starts[place], fields.sizes[place] = ends - sizes, sizes
        fields.record[start:end] = numpy.repeat(place, sizes)
        fields.kind[start:end] = numpy.frombuffer(b''.join(kinds), dtype=numpy.int8)
        fields.similarity[start:end] = _similarities(b''.join(blobs), compared, similarity)
        start = end
    if not fields.sizes.all():
        raise IndexStorageError('A record has lost its vectors')
    return fields


def _similarities(blobs: bytes, query: Array[np.float32], similarity: str) -> Array[np.float32]:
    if similarity == 'cosine':
        return _cosines(blobs, query)
    numpy = load_numpy()
    matrix = numpy.frombuffer(blobs, dtype='<f4').reshape(-1, len(query))
    if not numpy.isfinite(matrix).all():
        raise IndexStorageError('Stored vectors contain non-finite values')
    return _products(matrix, query)


def _batches(
    rows: sqlite3.Cursor, width: int
) -> Iterator[tuple[tuple[int, ...], tuple[bytes, ...], tuple[bytes, ...]]]:
    for chunk in cast('Iterable[list[tuple[int, bytes, bytes]]]', blocks(rows, _ROWS)):
        numbers, kinds, blobs = cast(
            'tuple[tuple[int, ...], tuple[bytes, ...], tuple[bytes, ...]]', tuple(zip(*chunk, strict=True))
        )
        if any(len(blob) != len(kind) * width * 4 for kind, blob in zip(kinds, blobs, strict=True)):
            raise IndexStorageError('Stored vector length does not match the build')
        yield numbers, kinds, blobs


def _lexical(
    hits: Iterable[tuple[int, int, int, float]], places: _Places, fields: _Fields, plain: Array[np.int64]
) -> Array[np.float64]:
    numpy = load_numpy()
    rows = numpy.fromiter(hits, dtype=_HIT)
    embedded = rows[rows['slot'] != NO_SLOT]
    place = places.of(embedded['record'])
    if not ((embedded['slot'] >= 0) & (embedded['slot'] < fields.sizes[place])).all():
        raise IndexStorageError('A stored field position does not match the vectors of its record')
    lexical = numpy.full(len(fields.record), numpy.nan, dtype=numpy.float64)
    lexical[fields.starts[place] + embedded['slot']] = embedded['score']
    others = rows[rows['slot'] == NO_SLOT]
    last = _Places(plain, numpy.arange(len(lexical) - len(plain), len(lexical)))
    lexical[last.of(others['field'])] = others['score']
    return lexical


@cache  # which keeps no error, so a wrong one is found each time
def require_right_products() -> None:
    """Refuse a NumPy whose products are wrong without an error, as with OpenBLAS 0.3.33 on Linux with an ARM processor.

    There, products were wrong from 2 rows of 64 numbers on. It takes wider ones, because another processor can begin
    later. The rows differ, or the fault could hide. 32 bits hold these whole numbers and their sums without rounding.
    """
    numpy = load_numpy()
    rows, query = numpy.arange(1, 2049).reshape(2, 1024) % 1009 + 1, numpy.arange(1024) % 11 + 1
    matrix = numpy.frombuffer(rows.astype('<f4').tobytes(), dtype='<f4').reshape(2, 1024)
    if not numpy.array_equal(_products(matrix, query.astype(numpy.float32)), (rows * query).sum(axis=1)):
        raise IndexCapabilityError(
            'NumPy, or the library OpenBLAS that it uses, computes wrong similarities on this machine. Install '
            'numpy>=2.5.2 from PyPI, or another version of OpenBLAS',
            capability='semantic/hybrid index scoring',
        )


def _products(matrix: np.ndarray[tuple[int, int], np.dtype[np.float32]], query: Array[np.float32]) -> Array[np.float32]:
    """The dot product of each row on its own.

    ``matrix @ query`` gives the last bits of a row by its place and the number of rows, so equal vectors would not tie.
    """
    return cast('Array[np.float32]', load_numpy().vecdot(matrix, query))


def _cosines(blobs: bytes, query: Array[np.float32]) -> Array[np.float32]:
    numpy = load_numpy()
    width = len(query)
    matrix = numpy.frombuffer(blobs, dtype='<f4').reshape(-1, width)
    if not numpy.isfinite(matrix).all():
        raise IndexStorageError('Stored vectors contain non-finite values')
    scores = numpy.zeros(len(matrix), dtype=numpy.float32)
    for start in range(0, len(matrix), _CHUNK):
        chunk = matrix[start : start + _CHUNK]
        norms = numpy.linalg.norm(chunk, axis=1)
        products, there = _products(chunk, query), numpy.not_equal(norms, 0)
        _ = numpy.divide(products, norms, out=scores[start : start + len(chunk)], where=there)
    return scores


def _unit(values: Sequence[float] | Array[np.float32]) -> Array[np.float32]:
    numpy = load_numpy()
    # Not a type made anew with `newbyteorder`: the norm below would keep it in memory after every search.
    query: Array[np.float32] = numpy.asarray(values, dtype='<f4')
    if not numpy.isfinite(query).all():
        raise IndexCompatibilityError('The query embedding contains non-finite values')
    norm = numpy.linalg.norm(query)
    return query / norm if norm else query
