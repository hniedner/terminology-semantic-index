"""Count work, not time, on two SQLite indexes. Change a figure only in the PR that changes the work, and say why.

We count ordinary Python functions: CPython versions differ in whether profiling counts the last resume of a generator.
These counts do not see a slow statement, a loop inside one function, or work done inside another library.
"""

from __future__ import annotations

from collections import Counter
from cProfile import Profile as Profiler
from functools import partial
from inspect import CO_GENERATOR
import os
from pathlib import Path
import sqlite3
from types import CodeType
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override

import terminology_semantic_index
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator

    import pytest

    from terminology_semantic_index.fusion import Mode

PACKAGE = str(Path(terminology_semantic_index.__file__).parent) + os.sep
SIZES = (16, 32)
LIMIT = 5
SOURCE = 'sample'
MODES: tuple[Mode, ...] = ('lexical', 'vector', 'hybrid')
# Fixed calls, calls for the additional 16 records, and SQL statements not tied to each record.
RECORDED = {
    'build': (694, 817, 56),
    'lexical': (207, 0, 24),
    'vector': (251, 0, 28),
    'hybrid': (263, 0, 29),
    'suggestions': (108, 0, 12),
    'read': (80, 0, 12),
}
# SQLite already sends four writes for each newly built record; the other statements must not grow with the index.
BUILD_WRITES_PER_RECORD = 4
# 52 source-changing merges checked, 43 with this API: 39 of 42 comparisons moved fixed calls by at most 3.66%,
# and the other three by at least 8.6%. Suggestions first appeared at #131 and give only one comparison.
MARGIN = 0.05


class _Cursor(sqlite3.Cursor):
    @override
    def execute(self, sql: str, parameters: Any = (), /) -> Any:
        cast('_Connection', self.connection).sent += 1
        return super().execute(sql, parameters)

    @override
    def executemany(self, sql: str, seq_of_parameters: Iterable[Any], /) -> Any:
        return super().executemany(sql, cast('_Connection', self.connection).bindings(seq_of_parameters))

    @override
    def executescript(self, sql_script: str, /) -> Any:
        raise AssertionError('Count statements in SQLite scripts before using them here')


class _Connection(sqlite3.Connection):
    sent: int = 0

    def bindings(self, parameters: Iterable[Any]) -> Iterator[Any]:
        for values in parameters:
            self.sent += 1
            yield values

    @override
    def cursor(self, factory: Any = _Cursor) -> Any:
        assert factory is _Cursor, 'A custom SQLite cursor would skip statement counting'
        return super().cursor(factory)

    @override
    def execute(self, sql: str, parameters: Any = (), /) -> Any:
        return self.cursor().execute(sql, parameters)

    @override
    def executemany(self, sql: str, seq_of_parameters: Iterable[Any], /) -> Any:
        return self.cursor().executemany(sql, seq_of_parameters)

    @override
    def executescript(self, sql_script: str, /) -> Any:
        return self.cursor().executescript(sql_script)


def workload(index: SemanticIndex, rows: int) -> Iterator[tuple[str, Callable[[], object], object]]:
    """One fresh build, then uses of the serving build after its first check."""
    records = [SourceRecord(f'R{i:03}', (('name', f'alpha {i:03}'),)) for i in range(rows)]
    layout = Profile(kinds=(TextKind(name='name', exact=True),), policies={SOURCE: TextPolicy(name='sample')})
    release = SourceRelease(SOURCE, 'one', '2026-01-02')
    build = ''

    def make() -> int:
        nonlocal build
        manifest = index.build(records, [release], layout, kind='sample')
        build = manifest.build_id
        assert manifest.counts is not None
        return manifest.counts.records

    def search(mode: Mode) -> tuple[int, int]:
        page = index.search_page('alpha', mode=mode, limit=LIMIT)
        return (page.total, len(page.hits))

    def read() -> str:
        record = index.get_record_snapshot('R000', source=SOURCE).record
        assert record is not None
        return record.key

    yield 'build', make, rows
    _ = index.activate(build)
    _ = index.verify_active()
    for mode in MODES:
        yield mode, partial(search, mode), (rows, LIMIT)
    yield 'suggestions', lambda: len(index.complete('alp', limit=LIMIT).suggestions), LIMIT
    yield 'read', read, 'R000'


def counted(
    action: Callable[[], object], expected: object, monkeypatch: pytest.MonkeyPatch
) -> tuple[Counter[str], int]:
    # Count SQL sent by the package, not the driver's transaction commands or SQL run inside SQLite.
    connections: list[_Connection] = []
    connect = sqlite3.connect

    def watch(*args: Any, **kwargs: Any) -> _Connection:
        connection = connect(*args, factory=_Connection, **kwargs)
        connections.append(connection)
        return connection

    profile = Profiler()
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, 'connect', watch)
        assert profile.runcall(action) == expected
    calls = Counter[str]()
    for entry in profile.getstats():
        code = entry.code
        if isinstance(code, CodeType) and code.co_filename.startswith(PACKAGE) and not code.co_flags & CO_GENERATOR:
            calls[f'{Path(code.co_filename).name}:{code.co_qualname}'] += entry.callcount
    return calls, sum(conn.sent for conn in connections)


def test_common_operations_do_the_recorded_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    figures = []
    for rows in SIZES:
        index = SemanticIndex(SqliteStore(tmp_path / f'{rows}.sqlite'), HashingEmbeddingProvider())
        figures.append(
            {name: counted(action, expected, monkeypatch) for name, action, expected in workload(index, rows)}
        )
    small, large = figures
    for name, (once, sent) in small.items():
        twice, sent_twice = large[name]
        grown = {key: (once[key], count) for key, count in twice.items() if count > 2 * once[key]}
        assert not grown, (name, 'calls grow faster than the records', grown)
        extra = twice.total() - once.total()
        fixed, extra_recorded, sql = RECORDED[name]
        writes = BUILD_WRITES_PER_RECORD if name == 'build' else 0
        statements = tuple(sql + writes * rows for rows in SIZES)
        assert (sent, sent_twice) == statements, (name, 'SQLite statements', (sent, sent_twice), statements)
        assert extra == extra_recorded, (name, 'calls for the extra records', extra, extra_recorded)
        assert abs(once.total() - extra - fixed) <= MARGIN * fixed, (name, 'fixed calls', once.total() - extra, fixed)
