"""Candidate fields of a SQLite store: one vector scan and compact per-query numeric arrays."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .errors import IndexCompatibilityError
from .errors import IndexStorageError
from .ranking import Candidates
from .ranking import LexicalScores
from .ranking import load_numpy
from .ranking import rank_fields
from .ranking import rank_words
from .storage import FIELD_KINDS
from .storage import fts_table
from .storage import name_key

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence
    import sqlite3

    import numpy as np

    from .ranking import Array
    from .ranking import FieldScore
    from .ranking import PageQuery
    from .records import IndexManifest

CHUNK_SIZE = 2048
_VECTOR_BATCH_SIZE = 256
_PRIORITY = {kind: number for number, kind in enumerate(FIELD_KINDS)}
_ORDINALS = bytes(_PRIORITY.values())
_BM25_INSERT = 'INSERT INTO query_bm25 SELECT rowid, -bm25({table}) FROM {table} WHERE {table} MATCH ?'

# The owner-approved 64-token prefix bounds SQLite OR-expression work, not vector input.
# Review real query workloads and SQLite expression cost before increasing this ceiling.
MAX_LEXICAL_TOKENS = 64
# The characters that Python counts as part of a word and FTS5's unicode61 as a separator.
_WORD = re.compile(r'[^\W_\u19b0-\u19c0\u19c8\u19c9\u1cf2\u1cf3]+')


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
) -> Iterator[tuple[str, int, float]]:
    rows = conn.execute(
        'SELECT f.code, f.kind, b.score AS bm25 FROM fields f '
        'JOIN query_bm25 b ON b.id = f.id '
        'WHERE f.build_id = ? AND (? IS NULL OR f.code IN '
        '(SELECT code FROM concepts WHERE build_id = ? AND status = ?))',
        (build, status, build, status),
    )
    while chunk := rows.fetchmany(CHUNK_SIZE):
        batch: list[tuple[str, str, float]] = chunk
        for code, kind, score in batch:
            yield code, _ordinal(kind), score


def _ordinal(kind: str) -> int:
    if kind not in _PRIORITY:
        raise IndexStorageError('Stored fields contain an unknown field kind')
    return _PRIORITY[kind]


def _vector_row(row: tuple[str, object, object], width: int) -> tuple[str, bytes, bytes]:
    code, kinds, vector = row
    if not isinstance(kinds, bytes) or not isinstance(vector, bytes) or len(vector) != len(kinds) * width * 4:
        raise IndexStorageError('Stored vector length does not match the manifest')
    if kinds.translate(None, _ORDINALS):
        raise IndexStorageError('Stored vectors contain an unknown field ordinal')
    return code, kinds, vector


def cosines(blobs: bytes, query: Array[np.float32]) -> Array[np.float32]:
    numpy = load_numpy()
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


def unit_query(values: Sequence[float] | Array[np.float32]) -> Array[np.float32]:
    numpy = load_numpy()
    float32_le = numpy.dtype(numpy.float32).newbyteorder('<')
    query = numpy.asarray(values, dtype=float32_le)
    if not numpy.isfinite(query).all():
        raise IndexCompatibilityError('The query embedding contains non-finite values')
    norm = numpy.linalg.norm(query)
    return query / norm if norm else query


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
    query: Array[np.float32],
) -> Candidates:
    numpy = load_numpy()
    keys = _eligible_codes(conn, manifest.build_id, status)
    codes = dict(zip(keys, range(len(keys)), strict=True))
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
    similarity = numpy.empty(count, dtype=numpy.float32)
    concepts = numpy.empty(count, dtype=numpy.int32)
    kinds = numpy.empty(count, dtype=numpy.int8)
    bm25 = numpy.zeros(count, dtype=numpy.float64)
    offset = 0
    slots: dict[str, range] = {}
    cursor = conn.execute(f'SELECT code, kinds, vector {scanned}', arguments)
    for row_codes, encoded_kinds, vectors in _vector_batches(cursor, len(query)):
        scores = cosines(b''.join(vectors), query)
        lengths = numpy.fromiter(map(len, encoded_kinds), dtype=numpy.int32)
        end = offset + int(lengths.sum())
        similarity[offset:end] = scores
        concepts[offset:end] = numpy.fromiter(map(codes.__getitem__, row_codes), dtype=numpy.int32).repeat(lengths)
        kinds[offset:end] = numpy.frombuffer(b''.join(encoded_kinds), dtype=numpy.int8)
        ends = numpy.cumsum(lengths, dtype=numpy.intp).reshape(-1) + offset
        slots.update(zip(row_codes, map(range, ends - lengths, ends), strict=True))
        offset = end
    lexical_rows = conn.execute('SELECT f.code, f.position, b.score FROM query_bm25 b JOIN fields f ON f.id = b.id')
    _scatter_bm25(lexical_rows, bm25, slots)
    return Candidates(keys, concepts, kinds, similarity, bm25)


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


def _scatter_bm25(rows: Iterator[tuple[str, int, float]], bm25: Array[np.float64], slots: dict[str, range]) -> None:
    for code, position, score in rows:
        if code in slots:
            bm25[_slot(slots[code], position)] = score


def _slot(slots: range, position: object) -> int:
    """The place of a field among all vectors; damage can store a position of any type or size."""
    if not isinstance(position, int) or not 0 <= position < len(slots):
        raise IndexStorageError('A stored field position does not match the vectors of its record')
    return slots[position]


def _eligible_codes(conn: sqlite3.Connection, build: str, status: str | None) -> list[str]:
    # The primary key also orders this query today; make the page tie-break explicit.
    rows = conn.execute(
        'SELECT code FROM concepts WHERE build_id = ? AND (? IS NULL OR status = ?) ORDER BY code',
        (build, status, status),
    )
    return list(_concept_codes(rows))


def rank_page(
    conn: sqlite3.Connection,
    manifest: IndexManifest,
    page: PageQuery,
    vector: Sequence[float] | None,
) -> tuple[list[tuple[str, FieldScore]], int]:
    """Keep numeric field scores, never the full vector matrix or a sorted full ranking."""
    words = LexicalScores(
        _bm25(conn, manifest.build_id, page.query, page.mode),
        _exact(conn, manifest.build_id, page.query, page.status),
    )
    if vector is None:
        return rank_words(_bm25_rows(conn, manifest.build_id, page.status), words, page, FIELD_KINDS)
    return rank_fields(_scan(conn, manifest, page.status, unit_query(vector)), words, page, FIELD_KINDS)
