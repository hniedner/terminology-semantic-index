"""The file of an evaluation set: what ``read_set`` takes from it, and what it refuses."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import pytest

from terminology_semantic_index import evaluation_sets
from terminology_semantic_index.catalog import Embedding
from terminology_semantic_index.errors import EvaluationSetError
from terminology_semantic_index.evaluation_sets import EvaluationSet
from terminology_semantic_index.evaluation_sets import Floor
from terminology_semantic_index.evaluation_sets import Judgment
from terminology_semantic_index.evaluation_sets import load_set
from terminology_semantic_index.evaluation_sets import read_set
from terminology_semantic_index.store import RecordId

if TYPE_CHECKING:
    from collections.abc import Callable

DOCUMENT: dict[str, Any] = {
    'format': 1,
    'version': 'engineering-1',
    'test_only': True,
    'releases': {'ncit': ['26.09d', '26.11e']},
    'model': {'provider': 'hashing', 'model': 'h-128', 'revision': 'v1', 'dimensions': 128, 'similarity': 'cosine'},
    'profile': 'ab12',
    'ranking': {'words': 'words-1', 'store': 'sqlite/1', 'fusion': 1, 'lexical_weight': 0.55, 'vector_weight': 0.45},
    'floors': {'vector': {'hit_at_5': 1, 'mrr_at_10': 0.95}, 'hybrid': {'hit_at_5': 0.8, 'mrr_at_10': 0}},
    'queries': [
        {'query': ' Neoplasm ', 'category': 'name', 'expected': ['C1', {'source': 'ncit', 'key': 'C3262'}]},
        {'query': 'neoplasm', 'category': 'synonym', 'expected': ['C3262']},
    ],
}
TWO_SOURCES: dict[str, Any] = DOCUMENT | {
    'releases': {'ncit': None, 'mondo': ['1']},
    'queries': [
        {
            'query': 'alpha',
            'category': 'name',
            'expected': [{'source': 'ncit', 'key': 'C1'}, {'source': 'mondo', 'key': 'C1'}],
        }
    ],
}
DROP = object()


def encoded(document: object) -> bytes:
    return json.dumps(document, ensure_ascii=False).encode()


def changed(path: tuple[str | int, ...], value: object, document: dict[str, Any] = DOCUMENT) -> bytes:
    """The document with one value replaced, added or dropped."""
    result = deepcopy(document)
    node: Any = result
    for step in path[:-1]:
        node = node[step]
    if value is DROP:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return encoded(result)


def test_a_file_gives_the_set_that_it_states(tmp_path: Path) -> None:
    content = encoded(DOCUMENT)
    path = tmp_path / 'set.json'
    _ = path.write_bytes(content)

    assert (
        load_set(path)
        == load_set(cast('Any', str(path)))
        == read_set(content)
        == EvaluationSet(
            version='engineering-1',
            digest=hashlib.sha256(content).hexdigest(),
            test_only=True,
            releases={'ncit': ('26.09d', '26.11e')},
            model=Embedding(provider='hashing', model='h-128', revision='v1', dimensions=128, similarity='cosine'),
            profile='ab12',
            ranking='{"fusion":1,"lexical_weight":0.55,"store":"sqlite/1","vector_weight":0.45,"words":"words-1"}',
            vector=Floor(hit_at_5=1, mrr_at_10=0.95),
            hybrid=Floor(hit_at_5=0.8, mrr_at_10=0),
            judgments=(
                Judgment(
                    query=' Neoplasm ',
                    category='name',
                    expected=(RecordId('C1', 'ncit'), RecordId('C3262', 'ncit')),
                ),
                Judgment(query='neoplasm', category='synonym', expected=(RecordId('C3262', 'ncit'),)),
            ),
        )
    )


def test_one_key_in_two_sources_is_two_records_and_a_source_can_accept_any_version() -> None:
    judged = read_set(encoded(TWO_SOURCES))

    assert judged.releases == {'ncit': None, 'mondo': ('1',)}
    assert judged.judgments[0].expected == (RecordId('C1', 'ncit'), RecordId('C1', 'mondo'))


_OBJECTS: tuple[tuple[str | int, ...], ...] = (
    (),
    ('model',),
    ('floors',),
    ('floors', 'vector'),
    ('floors', 'hybrid'),
    ('queries', 0),
    ('queries', 0, 'expected', 1),
)


def _keys() -> list[tuple[str | int, ...]]:
    """Every key of every object of the form; ``ranking`` and ``releases`` have keys that the form does not fix."""
    found: list[tuple[str | int, ...]] = []
    for path in _OBJECTS:
        node: Any = DOCUMENT
        for step in path:
            node = node[step]
        found += [(*path, key) for key in node]
    return found


def place(path: tuple[str | int, ...]) -> str:
    """How a refusal names what is at this path. The records of a question have the place of their list."""
    return ''.join(f'[{step}]' if isinstance(step, int) else f'.{step}' for step in path[:3]).lstrip('.')


def keys_needed(path: tuple[str | int, ...]) -> str:
    return rf'^{re.escape(place(path) or "The set")} needs exactly the keys '


@pytest.mark.parametrize('path', _keys(), ids=str)
def test_every_key_is_needed(path: tuple[str | int, ...]) -> None:
    with pytest.raises(EvaluationSetError, match=keys_needed(path[:-1])):
        _ = read_set(changed(path, DROP))


@pytest.mark.parametrize('path', _OBJECTS, ids=str)
def test_no_other_key_is_allowed(path: tuple[str | int, ...]) -> None:
    with pytest.raises(EvaluationSetError, match=keys_needed(path)):
        _ = read_set(changed((*path, 'note'), 'x'))


_WRONG: dict[str, tuple[tuple[str | int, ...], tuple[object, ...]]] = {
    'format': (('format',), (2, '1', True, None)),
    'version': (('version',), ('', ' \n', 3, None)),
    'test_only': (('test_only',), ('false', 0, 1, None)),
    'releases': (('releases',), (None, [], 'ncit', {})),
    'versions': (('releases', 'ncit'), ('26.09d', [''], [26], {})),
    'model': (('model',), (None, 'hashing')),
    'provider': (('model', 'provider'), ('', None, 1)),
    'model-name': (('model', 'model'), (' ', None)),
    'revision': (('model', 'revision'), (None, '', 1)),
    'dimensions': (('model', 'dimensions'), (128.0, '128', True, None)),
    'similarity': (('model', 'similarity'), ('euclid', '', None)),
    'profile': (('profile',), ('', None, {})),
    'ranking': (('ranking',), (None, '{}', [], 1)),
    'part-of-the-ranking': (('ranking', 'fusion'), (None, True, [], {})),
    'hit_at_5': (('floors', 'vector', 'hit_at_5'), (True, '0.9', None, -0.1, 1.01, 10**400)),
    'mrr_at_10': (('floors', 'hybrid', 'mrr_at_10'), (True, '0.9', None, -0.1, 1.01)),
    'queries': (('queries',), ([], {}, None, ['neoplasm'])),
    'query': (('queries', 0, 'query'), ('', ' \t\n', None, 3, 'x' * 10_001)),
    'category': (('queries', 0, 'category'), ('', None, 3)),
    'expected': (('queries', 0, 'expected'), ([], 'C1', None, [''], [1], [None])),
    'twice': (('queries', 0, 'expected'), (['C1', 'C1'], ['C1', {'source': 'ncit', 'key': 'C1'}])),
    'other-source': (('queries', 0, 'expected', 1, 'source'), ('mondo', '', None, ['ncit'], {'a': 1})),
    'key': (('queries', 0, 'expected', 1, 'key'), (' ', 7, None)),
    'same-query': (('queries', 1, 'query'), ('Neoplasm', '\tNeoplasm\n')),
}


@pytest.mark.parametrize(
    ('path', 'value'),
    [(path, value) for path, values in _WRONG.values() for value in values],
    ids=[f'{name}-{number}' for name, (_, values) in _WRONG.items() for number in range(len(values))],
)
def test_a_wrong_value_is_refused_by_its_place(path: tuple[str | int, ...], value: object) -> None:
    with pytest.raises(EvaluationSetError) as refusal:
        _ = read_set(changed(path, value))

    start = f'The set has the format {value!r};' if path == ('format',) else place(path)
    message = str(refusal.value)
    assert message.startswith(start) or message == "queries holds the query 'Neoplasm' twice"


@pytest.mark.parametrize('source', ['', ' '])
def test_a_source_without_a_name_is_refused(source: str) -> None:
    with pytest.raises(EvaluationSetError, match=r'^A source '):
        _ = read_set(changed(('releases', source), None))


def test_a_set_that_code_changes_still_needs_the_revision_of_its_model() -> None:
    judged = read_set(changed(('version',), 'set-1'))

    with pytest.raises(EvaluationSetError, match=r'^model\.revision '):
        _ = replace(judged, model=replace(judged.model, revision=None))


@pytest.mark.parametrize('name', ['hit_at_5', 'mrr_at_10'])
@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
def test_only_a_set_for_tests_may_have_a_floor_of_0(mode: str, name: str) -> None:
    both = json.loads(changed(('floors', 'hybrid', 'mrr_at_10'), 0.5))
    content = changed(('floors', mode, name), 0, both)
    assert read_set(content).test_only
    refused = rf'^floors\.{mode}\.{name} must be above 0'

    with pytest.raises(EvaluationSetError, match=refused):
        _ = replace(read_set(content), test_only=False)
    below = Floor(**{'hit_at_5': 0.5, 'mrr_at_10': 0.5, name: -1.0})
    with pytest.raises(EvaluationSetError, match=refused):
        _ = replace(read_set(content), test_only=False, **{mode: below})
    with pytest.raises(EvaluationSetError, match=refused):
        _ = read_set(content.replace(b'"test_only": true', b'"test_only": false'))


def test_a_repeated_key_and_a_number_that_is_none_are_named() -> None:
    for wrong, named in (
        (_TEXT.replace('"fusion": 1', '"fusion": 1, "fusion": 1'), 'fusion'),
        (_TEXT.replace('"fusion": 1', '"fusion": NaN'), 'NaN'),
        (_TEXT.replace('"fusion": 1', '"fusion": 1e999'), '1e999'),
    ):
        with pytest.raises(EvaluationSetError, match=named):
            _ = read_set(wrong.encode())


def test_with_several_sources_a_record_needs_its_source() -> None:
    with pytest.raises(EvaluationSetError):
        _ = read_set(changed(('queries', 0, 'expected'), ['C1'], TWO_SOURCES))


def test_the_longest_query_of_a_search_is_allowed_with_blanks_around_it() -> None:
    query = ' ' + 'x' * 10_000 + '\n'

    assert read_set(changed(('queries', 0, 'query'), query)).judgments[0].query == query


@pytest.mark.parametrize('query', ['', ' \n', '\u200b', '\u2060 \ufeff'])
def test_a_query_in_which_nothing_shows_is_refused_when_the_set_is_read(query: str) -> None:
    """A search refuses it, so the evaluation would end in the middle."""
    with pytest.raises(EvaluationSetError, match='must be a text that is not blank'):
        _ = read_set(changed(('queries', 0, 'query'), query))


def test_a_key_in_which_nothing_shows_is_allowed_as_in_a_build() -> None:
    judgments = read_set(changed(('queries', 0, 'expected', 0), '\x1b')).judgments

    assert '\x1b' in {record.key for record in judgments[0].expected}


_TEXT = json.dumps(DOCUMENT)


@pytest.mark.parametrize(
    'content',
    [
        *[
            _TEXT.replace(field, f'{field}, {field}', 1).encode()
            for field in ('"version": "engineering-1"', '"hit_at_5": 1', '"fusion": 1', '"key": "C3262"')
        ],
        _TEXT.replace('"fusion": 1', '"fusion": NaN').encode(),
        _TEXT.encode('utf-16'),
        _TEXT.replace('Neoplasm', 'Sj\xf6gren').encode('latin-1'),
        _TEXT[:-1].encode(),
        b'null',
        b'',
    ],
    ids=[
        'twice-top',
        'twice-floor',
        'twice-ranking',
        'twice-record',
        'nan',
        'utf-16',
        'latin-1',
        'cut',
        'null',
        'empty',
    ],
)
def test_a_file_that_is_not_strict_utf_8_json_of_a_set_is_refused(content: bytes) -> None:
    with pytest.raises(EvaluationSetError) as refusal:
        _ = read_set(content)

    assert isinstance(refusal.value, ValueError) and refusal.value.code == 'invalid_evaluation_set'


def test_a_set_is_read_as_utf_8_whatever_the_locale(tmp_path: Path) -> None:
    path = tmp_path / 'set.json'
    _ = path.write_bytes(changed(('queries', 0, 'query'), 'Sj\xf6gren'))
    # A new interpreter in the C locale with UTF-8 mode off: its default text encoding is ASCII.
    settings = {
        'LC_ALL': 'C',
        'PYTHONUTF8': '0',
        'PYTHONCOERCECLOCALE': '0',
        'PYTHONPATH': str(Path(evaluation_sets.__file__).parents[1]),
    }
    script = (
        'import pathlib, sys\n'
        'from terminology_semantic_index.evaluation_sets import load_set\n'
        'print(ascii(load_set(pathlib.Path(sys.argv[1])).judgments[0].query))\n'
    )

    loaded = subprocess.run(  # noqa: S603
        [sys.executable, '-c', script, str(path)],
        env=os.environ | settings,
        capture_output=True,
        text=True,
        check=False,
    )

    assert (loaded.returncode, loaded.stdout.strip()) == (0, ascii('Sj\xf6gren')), loaded.stderr


# The file of the questions of a comparison

QUESTIONS: dict[str, Any] = {
    'format': 1,
    'version': 'questions-1',
    'sources': ['ncit'],
    'queries': [
        {'query': ' Neoplasm ', 'category': 'name', 'expected': ['C1', 'C3262']},
        {'query': 'neoplasm', 'category': 'synonym', 'expected': ['C3262']},
    ],
}


@pytest.mark.parametrize('read', [evaluation_sets.read_set, evaluation_sets.read_questions])
@pytest.mark.parametrize('depth', [500, 80_000])
def test_a_deeply_nested_format_is_refused_and_not_repeated(read: Callable[[bytes], object], depth: int) -> None:
    document = DOCUMENT if read is evaluation_sets.read_set else QUESTIONS
    content = encoded(document).replace(b'"format": 1', b'"format": ' + b'[' * depth + b']' * depth, 1)

    with pytest.raises(EvaluationSetError) as refusal:
        _ = read(content)

    assert len(str(refusal.value)) < 300


def test_a_file_of_questions_is_read_with_the_digest_of_its_bytes(tmp_path: Path) -> None:
    content = json.dumps(QUESTIONS, indent=1).encode()
    path = tmp_path / 'questions.json'
    _ = path.write_bytes(content)

    read = evaluation_sets.read_questions(content)

    assert read == evaluation_sets.Questions(
        version='questions-1',
        digest=hashlib.sha256(content).hexdigest(),
        judgments=(
            Judgment(query=' Neoplasm ', category='name', expected=(RecordId('C1', 'ncit'), RecordId('C3262', 'ncit'))),
            Judgment(query='neoplasm', category='synonym', expected=(RecordId('C3262', 'ncit'),)),
        ),
    )
    assert evaluation_sets.load_questions(path) == read
    assert evaluation_sets.load_questions(cast('Any', str(path))) == read


def test_questions_about_several_sources_name_the_source_of_each_record() -> None:
    document = QUESTIONS | {'sources': ['ncit', 'mondo'], 'queries': TWO_SOURCES['queries']}

    read = evaluation_sets.read_questions(encoded(document))

    assert read.judgments[0].expected == (RecordId('C1', 'ncit'), RecordId('C1', 'mondo'))
    with pytest.raises(EvaluationSetError, match='source'):
        _ = evaluation_sets.read_questions(changed(('queries', 0, 'expected'), ['C1'], document))


@pytest.mark.parametrize(
    'path',
    [
        ('format',),
        ('version',),
        ('sources',),
        ('queries',),
        ('queries', 0, 'query'),
        ('queries', 0, 'category'),
        ('queries', 0, 'expected'),
    ],
    ids=str,
)
def test_every_key_of_a_file_of_questions_is_needed(path: tuple[str | int, ...]) -> None:
    with pytest.raises(EvaluationSetError):
        _ = evaluation_sets.read_questions(changed(path, DROP, QUESTIONS))


@pytest.mark.parametrize('path', [('floors',), ('test_only',), ('releases',), ('queries', 0, 'note')], ids=str)
def test_no_other_key_is_allowed_in_a_file_of_questions(path: tuple[str | int, ...]) -> None:
    with pytest.raises(EvaluationSetError):
        _ = evaluation_sets.read_questions(changed(path, {}, QUESTIONS))


_WRONG_QUESTIONS: dict[str, tuple[tuple[str | int, ...], tuple[object, ...]]] = {
    'format': (('format',), (2, '1', True)),
    'version': (('version',), ('', 3)),
    'sources': (('sources',), ([], 'ncit', {}, None, [''], [1], ['ncit', 'ncit'])),
    'queries': (('queries',), ([], None, ['neoplasm'])),
    'query': (('queries', 0, 'query'), (' ', 3, 'x' * 10_001)),
    'category': (('queries', 0, 'category'), ('', None)),
    'expected': (
        ('queries', 0, 'expected'),
        ([], 'C1', [''], ['C1', 'C1'], [{'source': 'mondo', 'key': 'C1'}], [{'key': 'C1'}]),
    ),
    'same-query': (('queries', 1, 'query'), ('Neoplasm',)),
}


@pytest.mark.parametrize(
    ('path', 'value'),
    [(path, value) for path, values in _WRONG_QUESTIONS.values() for value in values],
    ids=[f'{name}-{number}' for name, (_, values) in _WRONG_QUESTIONS.items() for number in range(len(values))],
)
def test_a_wrong_value_in_a_file_of_questions_is_refused_by_its_key(path: tuple[str | int, ...], value: object) -> None:
    with pytest.raises(EvaluationSetError, match=rf'^(A name in |The set has the )?{path[0]}'):
        _ = evaluation_sets.read_questions(changed(path, value, QUESTIONS))


@pytest.mark.parametrize(
    'content',
    [
        json.dumps(QUESTIONS).replace('"format": 1', '"format": 1, "format": 1').encode(),
        json.dumps(QUESTIONS).encode('utf-16'),
        b'null',
        b'',
    ],
    ids=['key-twice', 'utf-16', 'null', 'empty'],
)
def test_a_file_of_questions_that_is_not_strict_utf_8_json_is_refused(content: bytes) -> None:
    with pytest.raises(EvaluationSetError):
        _ = evaluation_sets.read_questions(content)
