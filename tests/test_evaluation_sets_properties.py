"""Rules of the evaluation-set parser that hold for every value and every file. It refuses with ``ValueError``."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from typing import Any

from hypothesis import given
from hypothesis import strategies as st
import pytest

from json_documents import JSON
from json_documents import edited
from terminology_semantic_index.evaluation_sets import EvaluationSet
from terminology_semantic_index.evaluation_sets import GoldQuery
from terminology_semantic_index.evaluation_sets import MetricFloor
from terminology_semantic_index.evaluation_sets import load_set
from terminology_semantic_index.evaluation_sets import parse_set

if TYPE_CHECKING:
    from pathlib import Path

_TEXT = st.text(min_size=1, max_size=8).filter(lambda text: bool(text.strip()))
_FRACTION = st.floats(0, 1) | st.integers(0, 1)
_FLOOR = st.fixed_dictionaries({'hit_at_5': _FRACTION, 'mrr_at_10': _FRACTION})
_QUERY = st.fixed_dictionaries(
    {'query': _TEXT, 'expected_codes': st.lists(_TEXT, min_size=1, max_size=3, unique=True), 'category': _TEXT}
)
VALID = st.fixed_dictionaries(
    {
        'version': _TEXT,
        'queries': st.lists(_QUERY, min_size=1, max_size=3, unique_by=lambda query: str(query['query']).strip()),
        'thresholds': st.fixed_dictionaries({'semantic': _FLOOR, 'hybrid': _FLOOR}),
        'embedding_provider': _TEXT,
        'embedding_model': _TEXT,
        'embedding_dimensions': st.integers(1, 5000),
        'release': _TEXT,
        'test_only': st.booleans(),
    },
    optional={'terminology': _TEXT, 'embedding_revision': _TEXT},
)


def _query(query: GoldQuery) -> dict[str, object]:
    return {'query': query.query, 'expected_codes': list(query.expected_codes), 'category': query.category}


def _floor(floor: MetricFloor) -> dict[str, float]:
    return {'hit_at_5': floor.hit_at_5, 'mrr_at_10': floor.mrr_at_10}


def written(judgments: EvaluationSet) -> dict[str, object]:
    """The set as the file states it."""
    bindings = {'terminology': judgments.terminology, 'embedding_revision': judgments.embedding_revision}
    stated: dict[str, object] = {
        'version': judgments.version,
        'queries': [_query(query) for query in judgments.queries],
        'thresholds': {'semantic': _floor(judgments.semantic), 'hybrid': _floor(judgments.hybrid)},
        'embedding_provider': judgments.embedding_provider,
        'embedding_model': judgments.embedding_model,
        'embedding_dimensions': judgments.embedding_dimensions,
        'release': judgments.release,
        'test_only': judgments.test_only,
    }
    return stated | {key: value for key, value in bindings.items() if value is not None}


@pytest.fixture(scope='module')
def file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp('sets') / 'set.json'


@given(VALID)
def test_a_valid_file_gives_exactly_what_it_states(file: Path, payload: dict[str, Any]) -> None:
    _ = file.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')

    assert written(load_set(file)) == payload


@given(edited(VALID) | JSON)
def test_a_value_is_taken_as_it_is_stated_or_refused(payload: Any) -> None:
    try:
        judgments = parse_set(payload)
    except ValueError:
        return
    assert written(judgments) == payload


@given(VALID, st.binary(max_size=4), st.data())
def test_a_file_with_any_bytes_gives_a_set_or_is_refused(
    file: Path, payload: dict[str, Any], inserted: bytes, data: st.DataObject
) -> None:
    content = json.dumps(payload, ensure_ascii=False).encode()
    start = data.draw(st.integers(0, len(content)))
    end = data.draw(st.integers(start, min(start + 4, len(content))))
    changed = content[:start] + inserted + content[end:]
    _ = file.write_bytes(changed)
    try:
        judgments = load_set(file)
    except ValueError:
        return
    assert written(judgments) == json.loads(changed.decode())


@pytest.mark.xfail(strict=True, raises=RecursionError, reason='#66: load_set does not handle the RecursionError')
def test_a_file_that_is_nested_too_deep_is_refused(file: Path) -> None:
    _ = file.write_text('[' * 1_000_000, encoding='utf-8')

    with pytest.raises(ValueError):
        _ = load_set(file)
