"""Exact field scoring with one vector scan and compact per-query numeric arrays."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from importlib import import_module
import re
from typing import TYPE_CHECKING
from typing import NamedTuple

from .errors import IndexCapabilityError
from .errors import IndexCompatibilityError
from .errors import IndexStorageError
from .storage import FIELD_KINDS
from .storage import fts_table
from .storage import name_key

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence
    import sqlite3

    import numpy as np

    from .records import IndexManifest

    type _Array[Scalar: np.generic] = np.ndarray[tuple[int], np.dtype[Scalar]]

CHUNK_SIZE = 2048
_VECTOR_BATCH_SIZE = 256
_PRIORITY = {kind: number for number, kind in enumerate(FIELD_KINDS)}
_ORDINALS = bytes(_PRIORITY.values())
_WEIGHTS = {'bm25': (1.0, 0.0), 'vector': (0.0, 1.0), 'hybrid': (0.55, 0.45)}
SEARCH_MODES = tuple(_WEIGHTS)
_BM25_INSERT = 'INSERT INTO query_bm25 SELECT rowid, -bm25({table}) FROM {table} WHERE {table} MATCH ?'

# The owner-approved 64-token prefix bounds SQLite OR-expression work, not vector input.
# Review real query workloads and SQLite expression cost before increasing this ceiling.
MAX_LEXICAL_TOKENS = 64
# Holds for every way two tokenizers can disagree on what one token is.
MAX_QUERY_LENGTH = 10_000
# The characters that Python counts as part of a word and FTS5's unicode61 as a separator.
_WORD = re.compile(r'[^\W_\u19b0-\u19c0\u19c8\u19c9\u1cf2\u1cf3]+')


class FieldScore(NamedTuple):
    score: float
    bm25: float
    vector: float
    kind: str


def require_bounded(query: str) -> None:
    if len(query) > MAX_QUERY_LENGTH:
        raise ValueError(f'A query can have at most {MAX_QUERY_LENGTH} characters')


@dataclass(frozen=True, slots=True)
class PageQuery:
    """A ranked page with a positive limit, nonnegative offset and supported scoring mode.

    With a ``status``, only records whose stored status equals it are ranked and counted.
    """

    query: str
    limit: int
    mode: str
    offset: int = 0
    status: str | None = None

    def __post_init__(self) -> None:
        require_bounded(self.query)
        if self.limit < 1:
            raise ValueError('Page limit must be positive')
        if self.offset < 0:
            raise ValueError('Page offset must be nonnegative')
        if self.mode not in _WEIGHTS:
            raise ValueError(f'Search mode must be one of: {", ".join(_WEIGHTS)}')


@dataclass(frozen=True, slots=True)
class _LexicalMatches:
    limits: tuple[float, float]
    exact: set[str]


@dataclass(frozen=True, slots=True)
class _VectorFields:
    cosines: _Array[np.float32]
    concepts: _Array[np.int32]
    kinds: _Array[np.int8]
    bm25: _Array[np.float64]


# Use the real NumPy stubs while loading the optional module only for vector scoring.
if TYPE_CHECKING:

    def _numpy():
        return np

else:

    def _numpy():
        try:
            return import_module('numpy')
        except ImportError:
            raise IndexCapabilityError(
                "Exact indexed search needs NumPy. Install the 'index' extra and retry.",
                capability='semantic/hybrid index scoring',
            ) from None


def _lexical_match(query: str) -> str:
    # unicode61 folds case and diacritics; quote every token so FTS syntax is inert.
    # A token that FTS5 splits again would be a phrase of any length, and pass the bound as one.
    tokens: list[str] = _WORD.findall(query.lower())
    return ' OR '.join(f'"{token}"' for token in tokens[:MAX_LEXICAL_TOKENS])


def _bm25(conn: sqlite3.Connection, build: str, query: str, mode: str) -> tuple[float, float]:
    # SQLite's temporary storage is file-backed; matching field scores are never
    # collected as a full Python ranking or retained between calls.
    _ = conn.execute('CREATE TEMP TABLE query_bm25 (id INTEGER PRIMARY KEY, score REAL NOT NULL)')
    if mode != 'vector' and (match := _lexical_match(query)):
        _ = conn.execute(_BM25_INSERT.format(table=fts_table(build)), (match,))
    rows: list[tuple[float | None, float | None]] = conn.execute(
        'SELECT min(score), max(score) FROM query_bm25'
    ).fetchall()
    low, high = rows[0]
    return low or 0.0, high or 0.0


def _bm25_rows(
    conn: sqlite3.Connection,
    build: str,
    status: str | None,
) -> Iterator[tuple[str, str, float]]:
    rows = conn.execute(
        'SELECT f.code, f.kind, b.score AS bm25 FROM fields f '
        'JOIN query_bm25 b ON b.id = f.id '
        'WHERE f.build_id = ? AND (? IS NULL OR f.code IN '
        '(SELECT code FROM concepts WHERE build_id = ? AND status = ?))',
        (build, status, build, status),
    )
    while chunk := rows.fetchmany(CHUNK_SIZE):
        batch: list[tuple[str, str, float]] = chunk
        yield from batch


def _vector_row(row: tuple[str, object, object], width: int) -> tuple[str, bytes, bytes]:
    code, kinds, vector = row
    if not isinstance(kinds, bytes) or not isinstance(vector, bytes) or len(vector) != len(kinds) * width * 4:
        raise IndexStorageError('Stored vector length does not match the manifest')
    if kinds.translate(None, _ORDINALS):
        raise IndexStorageError('Stored vectors contain an unknown field ordinal')
    return code, kinds, vector


def _cosines(blobs: bytes, query: _Array[np.float32]) -> _Array[np.float32]:
    numpy = _numpy()
    width = len(query)
    float32_le = numpy.dtype(numpy.float32).newbyteorder('<')
    matrix = numpy.frombuffer(blobs, dtype=float32_le).reshape(-1, width)
    if not numpy.isfinite(matrix).all():
        raise IndexStorageError('Stored vectors contain non-finite values')
    scores = numpy.zeros(len(matrix), dtype=numpy.float32)
    for start in range(0, len(matrix), CHUNK_SIZE):
        chunk = matrix[start : start + CHUNK_SIZE]
        norms = numpy.linalg.norm(chunk, axis=1)
        _ = numpy.divide(chunk @ query, norms, out=scores[start : start + len(chunk)], where=numpy.not_equal(norms, 0))
    return scores


def _query(values: Sequence[float]) -> _Array[np.float32]:
    numpy = _numpy()
    float32_le = numpy.dtype(numpy.float32).newbyteorder('<')
    query = numpy.asarray(values, dtype=float32_le)
    if not numpy.isfinite(query).all():
        raise IndexCompatibilityError('The query embedding contains non-finite values')
    norm = numpy.linalg.norm(query)
    return query / norm if norm else query


def _normal(value: float, limits: tuple[float, float]) -> float:
    low, high = limits
    return (value - low) / (high - low) if high != low else 1.0


def _exact(conn: sqlite3.Connection, build: str, query: str, status: str | None) -> set[str]:
    rows = conn.execute(
        'SELECT code FROM concepts WHERE build_id = ? AND name_key = ? AND (? IS NULL OR status = ?)',
        (build, name_key(query), status, status),
    )
    return set(_concept_codes(rows))


def _concept_codes(rows: Iterator[tuple[str]]) -> Iterator[str]:
    for (code,) in rows:
        yield code


def _scan(
    conn: sqlite3.Connection,
    manifest: IndexManifest,
    status: str | None,
    query: _Array[np.float32],
    codes: dict[str, int],
) -> _VectorFields:
    numpy = _numpy()
    scanned = (
        'FROM concept_vectors WHERE build_id = ? AND (? IS NULL OR code IN '
        '(SELECT code FROM concepts WHERE build_id = ? AND status = ?))'
    )
    arguments = (manifest.build_id, status, manifest.build_id, status)
    count_rows: list[tuple[int]] = conn.execute(
        f'SELECT coalesce(sum(length(kinds)), 0) {scanned}',
        arguments,
    ).fetchall()
    count = count_rows[0][0]
    cosines = numpy.empty(count, dtype=numpy.float32)
    concepts = numpy.empty(count, dtype=numpy.int32)
    kinds = numpy.empty(count, dtype=numpy.int8)
    bm25 = numpy.zeros(count, dtype=numpy.float64)
    offset = 0
    slots: dict[str, range] = {}
    cursor = conn.execute(f'SELECT code, kinds, vector {scanned}', arguments)
    for row_codes, encoded_kinds, vectors in _vector_batches(cursor, len(query)):
        scores = _cosines(b''.join(vectors), query)
        lengths = numpy.fromiter(map(len, encoded_kinds), dtype=numpy.int32)
        end = offset + int(lengths.sum())
        cosines[offset:end] = scores
        concepts[offset:end] = numpy.fromiter(map(codes.__getitem__, row_codes), dtype=numpy.int32).repeat(lengths)
        kinds[offset:end] = numpy.frombuffer(b''.join(encoded_kinds), dtype=numpy.int8)
        ends = numpy.cumsum(lengths, dtype=numpy.intp).reshape(-1) + offset
        slots.update(zip(row_codes, map(range, ends - lengths, ends, strict=True), strict=True))
        offset = end
    lexical_rows = conn.execute('SELECT f.code, f.position, b.score FROM query_bm25 b JOIN fields f ON f.id = b.id')
    _scatter_bm25(lexical_rows, bm25, slots)
    return _VectorFields(cosines, concepts, kinds, bm25)


def _vector_batches(cursor: sqlite3.Cursor, width: int) -> Iterator[tuple[list[str], list[bytes], list[bytes]]]:
    while chunk := cursor.fetchmany(_VECTOR_BATCH_SIZE):
        rows: list[tuple[str, object, object]] = chunk
        codes: list[str] = []
        kinds: list[bytes] = []
        vectors: list[bytes] = []
        for row in rows:
            code, encoded_kinds, vector = _vector_row(row, width)
            codes.append(code)
            kinds.append(encoded_kinds)
            vectors.append(vector)
        yield codes, kinds, vectors


def _scatter_bm25(rows: Iterator[tuple[str, int, float]], bm25: _Array[np.float64], slots: dict[str, range]) -> None:
    for code, position, score in rows:
        if code in slots:
            bm25[_slot(slots[code], position)] = score


def _slot(slots: range, position: object) -> int:
    """The place of a field among all vectors; damage can store a position of any type or size."""
    if not isinstance(position, int) or not 0 <= position < len(slots):
        raise IndexStorageError('A stored field position does not match the vectors of its record')
    return slots[position]


def _normal_array(values: _Array[np.float32] | _Array[np.float64], limits: tuple[float, float]) -> _Array[np.float64]:
    numpy = _numpy()
    low, high = limits
    if low == high:
        return numpy.ones(len(values), dtype=numpy.float64)
    return (values.astype(numpy.float64) - low) / (high - low)


def _winners(
    scores: _Array[np.float64], fields: _VectorFields, count: int
) -> tuple[_Array[np.float64], _Array[np.int64]]:
    numpy = _numpy()
    concepts, kinds = fields.concepts, fields.kinds
    best = numpy.full(count, -numpy.inf, dtype=numpy.float64)
    numpy.maximum.at(best, concepts, scores)
    matches = numpy.equal(scores, best[concepts])
    best_kind = numpy.full(count, len(_PRIORITY), dtype=numpy.int8)
    numpy.minimum.at(best_kind, concepts[matches], kinds[matches])
    _ = numpy.logical_and(matches, numpy.equal(kinds, best_kind[concepts]), out=matches)
    winning = numpy.full(count, len(scores), dtype=numpy.int64)
    numpy.minimum.at(winning, concepts[matches], numpy.flatnonzero(matches))
    return best, winning


def _page_indices(scores: _Array[np.float64], exact: _Array[np.bool_], offset: int, limit: int) -> _Array[np.intp]:
    numpy = _numpy()
    count = min(offset + limit, len(scores))
    partition = numpy.argpartition(scores, len(scores) - count)[-count:]
    threshold = scores[partition].min()
    above = numpy.flatnonzero(scores > threshold)
    # argpartition alone picks arbitrary equal scores. Resolve the entire boundary
    # tie using the already lexicographically ordered concept indices.
    tied = numpy.equal(scores, threshold)
    boundary = numpy.concatenate((numpy.flatnonzero(tied & exact), numpy.flatnonzero(tied & ~exact)))
    selected = numpy.concatenate((above, boundary[: count - len(above)]))
    order = numpy.lexsort((selected, ~exact[selected], -scores[selected]))
    return selected[order][offset:]


def _eligible_codes(conn: sqlite3.Connection, build: str, status: str | None) -> list[str]:
    # The primary key also orders this query today; make the page tie-break explicit.
    rows = conn.execute(
        'SELECT code FROM concepts WHERE build_id = ? AND (? IS NULL OR status = ?) ORDER BY code',
        (build, status, status),
    )
    return list(_concept_codes(rows))


def _vector_page(
    conn: sqlite3.Connection,
    manifest: IndexManifest,
    values: Sequence[float],
    page: PageQuery,
    lexical: _LexicalMatches,
) -> tuple[list[tuple[str, FieldScore]], int]:
    numpy = _numpy()
    vector = _query(values)
    codes = _eligible_codes(conn, manifest.build_id, page.status)
    fields = _scan(conn, manifest, page.status, vector, dict(zip(codes, range(len(codes)), strict=True)))
    raw, bm25 = fields.cosines, fields.bm25
    if not len(raw):
        return [], 0
    normalized = _normal_array(raw, (float(raw.min()), float(raw.max())))
    matched = numpy.not_equal(bm25, 0)
    bm25[matched] = _normal_array(bm25[matched], lexical.limits)
    bm25_weight, vector_weight = _WEIGHTS[page.mode]
    scores = bm25_weight * bm25 + vector_weight * normalized
    best, winning = _winners(scores, fields, len(codes))
    exact_mask = numpy.fromiter((code in lexical.exact for code in codes), dtype=numpy.bool_)
    best[exact_mask] = 1.0
    selected = _page_indices(best, exact_mask, page.offset, page.limit)
    names = tuple(_PRIORITY)
    results: list[tuple[str, FieldScore]] = []
    for index in selected:
        field = winning.item(index)
        score = FieldScore(best.item(index), bm25.item(field), normalized.item(field), names[fields.kinds.item(field)])
        if exact_mask[index]:
            score = FieldScore(1.0, float(page.mode != 'vector'), 1.0, 'name')
        results.append((codes[index], score))
    return results, len(codes)


def _require_kind(kind: str) -> None:
    if kind not in _PRIORITY:
        raise IndexStorageError('Stored fields contain an unknown field kind')


def _bm25_page(
    conn: sqlite3.Connection,
    manifest: IndexManifest,
    page: PageQuery,
    lexical: _LexicalMatches,
) -> tuple[list[tuple[str, FieldScore]], int]:
    best: dict[str, FieldScore] = {}
    for code, kind, value in _bm25_rows(conn, manifest.build_id, page.status):
        _require_kind(kind)
        score = _normal(value, lexical.limits)
        candidate = FieldScore(score, score, 0.0, kind)
        previous = best.get(code, FieldScore(float('-inf'), 0.0, 0.0, 'definition'))
        if (-score, _PRIORITY[candidate.kind]) < (-previous.score, _PRIORITY[previous.kind]):
            best[code] = candidate
    best.update({code: FieldScore(1.0, 1.0, 0.0, 'name') for code in lexical.exact})
    selected = heapq.nsmallest(
        page.offset + page.limit,
        iter(best),
        key=lambda code: (-best[code].score, code not in lexical.exact, code),
    )
    return [(code, best[code]) for code in selected[page.offset :]], len(best)


def rank_page(
    conn: sqlite3.Connection,
    manifest: IndexManifest,
    page: PageQuery,
    vector: Sequence[float] | None,
) -> tuple[list[tuple[str, FieldScore]], int]:
    """Keep numeric field scores, never the full vector matrix or a sorted full ranking."""
    lexical = _LexicalMatches(
        _bm25(conn, manifest.build_id, page.query, page.mode),
        _exact(conn, manifest.build_id, page.query, page.status),
    )
    if vector is None:
        return _bm25_page(conn, manifest, page, lexical)
    return _vector_page(conn, manifest, vector, page, lexical)
