"""Rules of the evaluation-set reader that hold for every file. It refuses with ``EvaluationSetError``."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from typing import Any
import unicodedata

from hypothesis import given
from hypothesis import strategies as st
import pytest

from json_documents import JSON
from json_documents import edited
from terminology_semantic_index.errors import EvaluationSetError
from terminology_semantic_index.evaluation_sets import EvaluationSet
from terminology_semantic_index.evaluation_sets import read_set

_CHARACTERS = st.characters(codec='utf-8', exclude_characters='\0')
_TEXT = st.text(_CHARACTERS, min_size=1, max_size=8).filter(lambda text: bool(text.strip()))
# A query needs a sign that shows.
_QUERY = _TEXT.filter(lambda text: any(unicodedata.category(sign)[0] not in 'CZ' for sign in text))
# A floor of 0 is only allowed in a set for tests.
_FRACTION = st.floats(0, 1, exclude_min=True) | st.just(1)
_FLOOR = st.fixed_dictionaries({'hit_at_5': _FRACTION, 'mrr_at_10': _FRACTION})
_MODEL = st.fixed_dictionaries(
    {
        'provider': _TEXT,
        'model': _TEXT,
        'revision': _TEXT,
        'dimensions': st.integers(1, 5000),
        'similarity': st.sampled_from(['cosine', 'dot']),
    }
)


@st.composite
def _documents(draw: st.DrawFn) -> dict[str, Any]:
    sources = draw(st.lists(_TEXT, min_size=1, max_size=2, unique=True))
    named = st.fixed_dictionaries({'source': st.sampled_from(sources), 'key': _TEXT})
    record = named | _TEXT if len(sources) == 1 else named

    def identity(item: Any) -> tuple[str, str]:
        return (sources[0], item) if isinstance(item, str) else (item['source'], item['key'])

    query = st.fixed_dictionaries(
        {'query': _QUERY, 'category': _TEXT, 'expected': st.lists(record, min_size=1, max_size=3, unique_by=identity)}
    )
    return draw(
        st.fixed_dictionaries(
            {
                'format': st.just(1),
                'version': _TEXT,
                'test_only': st.booleans(),
                'releases': st.fixed_dictionaries(
                    {source: st.none() | st.lists(_TEXT, min_size=1, max_size=2, unique=True) for source in sources}
                ),
                'model': _MODEL,
                'profile': _TEXT,
                'ranking': st.dictionaries(_TEXT, _TEXT | st.integers(-9, 9) | st.floats(0, 1), max_size=3),
                'floors': st.fixed_dictionaries({'vector': _FLOOR, 'hybrid': _FLOOR}),
                'queries': st.lists(query, min_size=1, max_size=3, unique_by=lambda one: str(one['query']).strip()),
            }
        )
    )


VALID = _documents()


def written(judged: EvaluationSet) -> dict[str, Any]:
    """The set as a file states it, with the source of every record."""
    return {
        'format': 1,
        'version': judged.version,
        'test_only': judged.test_only,
        'releases': {source: None if one is None else list(one) for source, one in judged.releases.items()},
        'model': asdict(judged.model),
        'profile': judged.profile,
        'ranking': json.loads(judged.ranking),
        'floors': {'vector': asdict(judged.vector), 'hybrid': asdict(judged.hybrid)},
        'queries': [
            {
                'query': one.query,
                'category': one.category,
                'expected': [{'source': record.source, 'key': record.key} for record in one.expected],
            }
            for one in judged.judgments
        ],
    }


def with_sources(document: Any) -> Any:
    """A document with a bare key written out; only a file with one source may have one."""
    result = deepcopy(document)
    sources = list(result['releases'])
    for one in result['queries']:
        one['expected'] = [
            {'source': sources[0], 'key': item} if isinstance(item, str) and len(sources) == 1 else item
            for item in one['expected']
        ]
    return result


@given(VALID)
def test_a_valid_file_gives_exactly_what_it_states(document: dict[str, Any]) -> None:
    judged = read_set(json.dumps(document, ensure_ascii=False).encode())

    assert written(judged) == with_sources(document)
    assert judged.ranking == json.dumps(document['ranking'], sort_keys=True, separators=(',', ':'))


@given(edited(VALID) | JSON)
def test_a_document_is_taken_as_it_is_stated_or_refused(document: Any) -> None:
    try:
        judged = read_set(json.dumps(document).encode())
    except EvaluationSetError:
        return
    assert written(judged) == with_sources(document)


@given(VALID, st.binary(max_size=4), st.data())
def test_a_file_with_any_bytes_gives_a_set_or_is_refused(
    document: dict[str, Any], inserted: bytes, data: st.DataObject
) -> None:
    content = json.dumps(document, ensure_ascii=False).encode()
    start = data.draw(st.integers(0, len(content)))
    end = data.draw(st.integers(start, min(start + 4, len(content))))
    changed = content[:start] + inserted + content[end:]
    try:
        judged = read_set(changed)
    except EvaluationSetError:
        return
    assert written(judged) == with_sources(json.loads(changed.decode()))


def test_a_file_that_is_nested_too_deep_is_refused() -> None:
    with pytest.raises(EvaluationSetError):
        _ = read_set(b'[' * 1_000_000)
