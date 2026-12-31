"""PostgreSQL name completion on the existing per-build fields and records tables."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

from .completion import HEAD_LENGTH
from .completion import NameMatch
from .completion import NameRow
from .completion import after_prefix
from .completion import enough_word_starts
from .completion import first_names
from .errors import IndexCapabilityError
from .errors import IndexStorageError
from .store import RecordId

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from .postgres_connection import Statements
    from .postgres_scan import Part

_MARK = 'tsi.name_completion=1'
_EXPRESSION = f'left(name, {HEAD_LENGTH})'
_KEY = f'{_EXPRESSION} COLLATE "C"'
_CURSOR = 'tsi_name_completion'
_FETCH = 128

_STATUS = """
SELECT obj_description('{fields}'::regclass, 'pg_class'), EXISTS (
    SELECT FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
    JOIN pg_am a ON a.oid = c.relam JOIN pg_opclass o ON o.oid = i.indclass[0]
    WHERE i.indrelid = '{fields}'::regclass AND i.indisvalid AND i.indisready AND i.indislive
      AND i.indnatts = 1 AND i.indnkeyatts = 1 AND a.amname = 'btree' AND o.opcname = 'text_ops'
      AND i.indcollation[0] = '"C"'::regcollation AND i.indoption[0] = 0
      AND translate(pg_get_expr(i.indexprs, i.indrelid, true), '" ()', '') = %s
      AND translate(pg_get_expr(i.indpred, i.indrelid, true), '" ()', '') = 'nameISNOTNULL'
)
"""


def finish_completion(run: Statements) -> None:
    """Inside the writer's locked finish transaction, before marking a new build finished."""
    _ = run.run(f'CREATE INDEX ON {{fields}} ({_KEY}) WHERE name IS NOT NULL')
    _ = run.run(f"COMMENT ON TABLE {{fields}} IS '{_MARK}'")


def complete_names(
    run: Statements, prefix: str, condition_sql: str, condition_values: Sequence[object], limit: int
) -> tuple[NameMatch, ...]:
    """Inside the existing locked read; the condition is the store's parameterized SQL for record alias `r`."""
    if not _has_index(run):
        raise IndexCapabilityError('This build has no name completion index; build again')
    if not prefix:
        return ()

    name_range, bounds = _range(f'({_KEY})', prefix[:HEAD_LENGTH])
    # Favor the plan that gives the first ordered rows sooner; the cursor can stop before scanning the whole prefix.
    _ = run.run('SET LOCAL cursor_tuple_fraction = 0.01')
    _ = run.run(
        f'DECLARE {_CURSOR} NO SCROLL CURSOR FOR '  # noqa: S608
        f'SELECT {_KEY}, f.name, r.key, r.source, f.kind, f.position, f.text '
        'FROM {fields} f JOIN {records} r ON r.number = f.record '
        f'WHERE f.name IS NOT NULL AND {name_range} AND ({condition_sql}) ORDER BY {_KEY}',
        *bounds,
        *condition_values,
    )
    return first_names(_rows(run), prefix, limit)


def _has_index(run: Statements) -> bool:
    expected = _EXPRESSION.translate(str.maketrans('', '', '" ()'))
    status = run.row(_STATUS, expected)
    if status is None:
        raise IndexStorageError('PostgreSQL did not describe the name completion index')
    mark, indexed = status
    if indexed is not True and mark == _MARK:
        raise IndexStorageError('The build has lost its name completion index')
    return indexed is True  # whatever else the comment says is of somebody else


def _range(expression: str, prefix: str) -> tuple[str, tuple[str, ...]]:
    upper = after_prefix(prefix)
    lower = f'{expression} >= %s'
    return (lower, (prefix,)) if upper is None else (f'{lower} AND {expression} < %s', (prefix, upper))


def complete_word_starts(  # noqa: PLR0913 - fixed read and bound terms
    run: Statements, prefix: str, words: tuple[str, ...], condition: Part, limit: int, *, term: str
) -> tuple[NameMatch, ...]:
    joins = 'FROM {fields} f JOIN {records} r ON r.number = f.record WHERE f.name IS NOT NULL'
    whole, bounds = _range('f.name COLLATE "C"', prefix)
    if _has_index(run):
        head, head_bounds = _range(f'({_KEY})', prefix[:HEAD_LENGTH])
        if len(prefix) > HEAD_LENGTH:
            head = f'({head}) AND ({whole})'
            head_bounds += bounds
        first = f'{joins} AND f.words IS NOT NULL AND ({head}) AND ({condition.text})'
        chosen = _word_start_rows(run, first, '0', (*head_bounds, *condition.values), limit)
        if enough_word_starts(chosen, words, limit):
            return chosen
    full = f'{joins} AND f.words @@ %s::tsquery AND ({condition.text})'
    return _word_start_rows(
        run, full, f'CASE WHEN {whole} THEN 0 ELSE 1 END', (*bounds, term, *condition.values), limit
    )


def _word_start_rows(
    run: Statements, source: str, whole: str, values: tuple[object, ...], limit: int
) -> tuple[NameMatch, ...]:
    rows = cast(
        'Sequence[tuple[str, str, int, str]]',
        run.rows(
            'WITH names AS (SELECT f.record, r.key, r.source, f.kind, f.text, f.position, '  # noqa: S608
            f'{whole} AS whole, char_length(f.text) AS chars {source}), '
            'chosen AS (SELECT DISTINCT ON (record) record, key, source, kind, text, whole, chars '
            'FROM names ORDER BY record, whole, kind, chars, text COLLATE "C", position) '
            'SELECT key, source, kind, text FROM chosen '
            'ORDER BY whole, kind, chars, text COLLATE "C", key COLLATE "C", source COLLATE "C" LIMIT %s',
            *values,
            limit + 1,
        ),
    )
    return tuple(NameMatch(RecordId(key, source), kind, text) for key, source, kind, text in rows)


def _rows(run: Statements) -> Iterator[NameRow]:
    while rows := run.rows(f'FETCH FORWARD {_FETCH} FROM {_CURSOR}'):
        for row in rows:
            head, name, key, source, kind, position, text = cast('tuple[str, str, str, str, int, int, str]', tuple(row))
            if head != name[:HEAD_LENGTH]:
                raise IndexStorageError('A name completion key disagrees with its stored name')
            yield NameRow(head, name, RecordId(key, source), kind, position, text)
