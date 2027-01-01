"""Count work, not time, on two SQLite indexes. Change a figure only in the PR that changes the work, and say why.

These counts do not see a slow statement, a loop inside one function, or work done inside another library.
"""

from __future__ import annotations

from collections import Counter
from cProfile import Profile as Profiler
from functools import partial
import os
from pathlib import Path
from types import CodeType
from typing import TYPE_CHECKING

import terminology_semantic_index
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.sqlite_store import SqliteStore
from test_sqlite_store import statements_of

if TYPE_CHECKING:
    from collections.abc import Callable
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
    'build': (1094, 5297, 68),
    'lexical': (255, 48, 30),
    'vector': (561, 32, 33),
    'hybrid': (582, 48, 35),
    'suggestions': (141, 0, 15),
    'read': (97, 0, 15),
}
# SQLite already sends four writes for each newly built record; the other statements must not grow with the index.
BUILD_WRITES_PER_RECORD = 4
# 52 source-changing merges checked, 43 with this API: 38 of 42 comparisons moved fixed calls by at most 3.45%,
# and the other four by 6.75% or more. Suggestions first appeared at #131 and give only one comparison.
MARGIN = 0.05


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
    profile = Profiler()
    answers: list[object] = []
    statements = statements_of(monkeypatch, lambda: answers.append(profile.runcall(action)))
    assert answers == [expected]
    calls = Counter[str]()
    for entry in profile.getstats():
        code = entry.code
        if isinstance(code, CodeType) and code.co_filename.startswith(PACKAGE):
            calls[f'{Path(code.co_filename).name}:{code.co_qualname}'] += entry.callcount
    # Older SQLite can report this internal FTS5 check without the usual comment prefix.
    return calls, sum(sql != "PRAGMA 'main'.data_version" for sql in statements)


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
