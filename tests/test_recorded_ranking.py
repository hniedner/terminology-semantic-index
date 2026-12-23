"""The answers of the original code to real questions about NCIt."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import pytest

from recorded_sample import SAMPLE
from recorded_sample import RecordedModel
from recorded_sample import recorded_build
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    from pathlib import Path

    from terminology_semantic_index.fusion import Mode

RESULTS: dict[str, Any] = {result['mode']: result for result in SAMPLE['report']['results']}


@pytest.mark.parametrize(('mode', 'recorded'), [('lexical', 'bm25'), ('vector', 'vector'), ('hybrid', 'hybrid')])
def test_every_question_gets_the_records_of_the_original_code_in_their_order(
    tmp_path: Path, mode: Mode, recorded: str
) -> None:
    # PRD-P5: the rankings that an evaluation measures. The evaluation itself is being written anew (#50).
    index = SemanticIndex(SqliteStore(tmp_path / 'index.sqlite3'), RecordedModel())
    build_id = recorded_build(index).build_id

    answers = [
        [hit.record.key for hit in index.search_build(build_id, asked['query'], mode=mode).hits]
        for asked in RESULTS[recorded]['per_query']
    ]

    assert answers == [asked['ranked_codes'] for asked in RESULTS[recorded]['per_query']]
