"""The generic versioned-set parser and value contract; the NCIt calibrations are in test_ncit.py."""

from __future__ import annotations

from dataclasses import replace
from importlib.resources import files
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from terminology_semantic_index import evaluation_sets
from terminology_semantic_index.evaluation_sets import EvaluationSet
from terminology_semantic_index.evaluation_sets import GoldQuery
from terminology_semantic_index.evaluation_sets import MetricFloor
from terminology_semantic_index.evaluation_sets import load_set
from terminology_semantic_index.evaluation_sets import parse_set


@pytest.mark.parametrize(
    'present',
    [
        {},
        {'terminology': 'mondo'},
        {'embedding_revision': 'abc'},
        {'terminology': 'mondo', 'embedding_revision': 'abc'},
    ],
    ids=['neither', 'terminology', 'revision', 'both'],
)
def test_parse_set_keeps_the_optional_binding_keys(present: dict[str, str]) -> None:
    result = parse_set(_sample_payload(**present))
    assert (result.terminology, result.embedding_revision) == (
        present.get('terminology'),
        present.get('embedding_revision'),
    )


def _query(**overrides: object) -> dict[str, object]:
    return {'query': ' Neoplasm ', 'expected_codes': ['C1', 'C3262'], 'category': ' name '} | overrides


def _thresholds(**overrides: object) -> dict[str, object]:
    return {'semantic': {'hit_at_5': 1, 'mrr_at_10': 0.95}, 'hybrid': {'hit_at_5': 0.8, 'mrr_at_10': 0}} | overrides


def _sample_payload(**overrides: object) -> dict[str, object]:
    return {
        'version': 'engineering-test-v1',
        'queries': [_query(), _query(query='neoplasm', expected_codes=['C3262'], category='synonym')],
        'thresholds': _thresholds(),
        'embedding_provider': 'hashing',
        'embedding_model': 'hashing-128',
        'embedding_dimensions': 128,
        'release': '26.09d',
        'test_only': True,
    } | overrides


def test_load_set_preserves_explicit_calibration(tmp_path: Path) -> None:
    path = tmp_path / 'set.json'
    _ = path.write_text(json.dumps(_sample_payload()), encoding='utf-8')
    assert load_set(path) == EvaluationSet(
        'engineering-test-v1',
        (GoldQuery(' Neoplasm ', ('C1', 'C3262'), ' name '), GoldQuery('neoplasm', ('C3262',), 'synonym')),
        MetricFloor(1.0, 0.95),
        MetricFloor(0.8, 0.0),
        'hashing',
        'hashing-128',
        128,
        '26.09d',
        True,
    )


def test_load_set_rejects_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / 'set.json'
    _ = path.write_text('{"version":', encoding='utf-8')
    with pytest.raises(json.JSONDecodeError, match='Expecting value'):
        load_set(path)


@pytest.mark.parametrize(('key', 'original'), [('version', 'engineering-test-v1'), ('hit_at_5', 1)])
def test_load_set_rejects_duplicate_keys(tmp_path: Path, key: str, original: object) -> None:
    path = tmp_path / 'set.json'
    field = f'{json.dumps(key)}: {json.dumps(original)}'
    payload = json.dumps(_sample_payload()).replace(field, f'{field}, {field}', 1)
    _ = path.write_text(payload, encoding='utf-8')
    with pytest.raises(ValueError) as caught:
        load_set(path)
    assert str(caught.value) == f'Evaluation JSON repeats key {key!r}'


@pytest.mark.parametrize(
    ('payload', 'scope'),
    [
        pytest.param(None, 'set', id='nonobject'),
        pytest.param({}, 'set', id='missing-set-fields'),
        pytest.param(_sample_payload(typo=True), 'set', id='unknown-set-field'),
        pytest.param(_sample_payload(queries=[None]), 'query', id='nonobject-query'),
        pytest.param(_sample_payload(queries=[{'query': 'Neoplasm'}]), 'query', id='missing-query-fields'),
        pytest.param(_sample_payload(queries=[_query(note='extra')]), 'query', id='unknown-query-field'),
        pytest.param(_sample_payload(thresholds={'semantic': {}}), 'thresholds', id='missing-mode'),
        pytest.param(_sample_payload(thresholds=_thresholds(bm25={})), 'thresholds', id='unknown-mode'),
        pytest.param(_sample_payload(thresholds=_thresholds(hybrid=None)), 'floor', id='nonobject-floor'),
        pytest.param(_sample_payload(thresholds=_thresholds(hybrid={'mrr_at_10': 0.0})), 'floor', id='missing-metric'),
        pytest.param(
            _sample_payload(thresholds=_thresholds(hybrid={'hit_at_5': 1, 'mrr_at_10': 1, 'hit_at_1': 1})),
            'floor',
            id='unknown-metric',
        ),
    ],
)
def test_parse_set_rejects_nonexact_objects(payload: object, scope: str) -> None:
    with pytest.raises(ValueError, match=f'^Evaluation {scope} must contain exactly '):
        parse_set(payload)


@pytest.mark.parametrize(
    ('payload', 'label'),
    [
        pytest.param(_sample_payload(version=' '), 'version', id='blank-version'),
        pytest.param(_sample_payload(embedding_provider='\t'), 'embedding provider', id='blank-provider'),
        pytest.param(_sample_payload(embedding_model=None), 'embedding model', id='nontext-model'),
        pytest.param(_sample_payload(release=''), 'release', id='empty-release'),
        pytest.param(_sample_payload(queries=[_query(query='\n')]), 'query', id='blank-query'),
        pytest.param(_sample_payload(queries=[_query(category=3)]), 'category', id='nontext-category'),
        pytest.param(_sample_payload(terminology=' '), 'terminology', id='blank-terminology'),
        pytest.param(_sample_payload(terminology=None), 'terminology', id='null-terminology'),
        pytest.param(_sample_payload(embedding_revision=''), 'embedding revision', id='empty-revision'),
        pytest.param(_sample_payload(embedding_revision=3), 'embedding revision', id='nontext-revision'),
    ],
)
def test_parse_set_rejects_invalid_text(payload: object, label: str) -> None:
    with pytest.raises(ValueError) as caught:
        parse_set(payload)
    assert str(caught.value) == f'Evaluation {label} must be nonempty text'


@pytest.mark.parametrize('invalid', [0, -1, True, 128.0, '128', None])
def test_parse_set_rejects_invalid_dimensions(invalid: object) -> None:
    with pytest.raises(ValueError, match=r'^Evaluation embedding dimensions must be a positive integer$'):
        parse_set(_sample_payload(embedding_dimensions=invalid))


@pytest.mark.parametrize('invalid', ['false', 0, 1, None])
def test_parse_set_rejects_nonboolean_test_label(invalid: object) -> None:
    with pytest.raises(ValueError, match=r'^Evaluation test_only must be a boolean$'):
        parse_set(_sample_payload(test_only=invalid))


@pytest.mark.parametrize(
    ('overrides', 'reason'),
    [
        pytest.param({'queries': []}, 'queries must be a nonempty list', id='empty-queries'),
        pytest.param({'queries': {}}, 'queries must be a nonempty list', id='nonlist-queries'),
        pytest.param({'queries': [_query(), _query()]}, 'queries must be distinct', id='duplicate-query'),
        pytest.param(
            {'queries': [_query(), _query(query='Neoplasm')]}, 'queries must be distinct', id='padded-duplicate-query'
        ),
        pytest.param(
            {'queries': [_query(expected_codes=[])]}, 'expected_codes must be a nonempty list', id='empty-codes'
        ),
        pytest.param(
            {'queries': [_query(expected_codes='C3262')]}, 'expected_codes must be a nonempty list', id='nonlist-codes'
        ),
        pytest.param(
            {'queries': [_query(expected_codes=['C1', 'C1'])]}, 'expected_codes must be distinct', id='duplicate-code'
        ),
    ],
)
def test_parse_set_rejects_invalid_judgments(overrides: dict[str, object], reason: str) -> None:
    with pytest.raises(ValueError) as caught:
        parse_set(_sample_payload(**overrides))
    assert str(caught.value) == f'Evaluation {reason}'


@pytest.mark.parametrize('code', ['MONDO:0000001', 'C01', 'c1', 'two words'])
def test_without_a_pattern_any_nonblank_text_is_a_code(code: str) -> None:
    result = parse_set(_sample_payload(queries=[_query(expected_codes=[code, 'C1'])]))
    assert result.queries[0].expected_codes == (code, 'C1')


@pytest.mark.parametrize('options', [{}, {'code_pattern': re.compile('(?s).*')}], ids=['no-pattern', 'any-pattern'])
@pytest.mark.parametrize('invalid', ['', ' \t\n', None, 1, True])
def test_a_code_that_is_not_nonblank_text_is_refused_whatever_the_pattern(
    options: dict[str, re.Pattern[str]], invalid: object
) -> None:
    with pytest.raises(ValueError, match=r'^Evaluation expected[ _]code') as caught:
        parse_set(_sample_payload(queries=[_query(expected_codes=['C3262', invalid])]), **options)
    assert 'NCIt' not in str(caught.value)


# No anchors: only a complete match refuses the codes that merely start with, or hold, a match.
_PATTERN = re.compile(r'x:[0-9]+', re.IGNORECASE)


def _coded_payload(last: object) -> dict[str, object]:
    queries = [_query(expected_codes=['x:1']), _query(query='other', expected_codes=['X:22', last])]
    return _sample_payload(queries=queries)


def test_a_code_pattern_accepts_the_codes_it_matches_completely() -> None:
    result = parse_set(_coded_payload('x:333'), code_pattern=_PATTERN)
    assert [query.expected_codes for query in result.queries] == [('x:1',), ('X:22', 'x:333')]


@pytest.mark.parametrize('invalid', ['C3262', 'x:3y', 'ax:3', 'x:3\n'])
def test_a_code_pattern_refuses_any_code_it_does_not_match_completely(invalid: str) -> None:
    with pytest.raises(ValueError, match=r'expected[ _]code'):
        parse_set(_coded_payload(invalid), code_pattern=_PATTERN)


def test_load_set_applies_the_code_pattern(tmp_path: Path) -> None:
    path = tmp_path / 'set.json'
    _ = path.write_text(json.dumps(_coded_payload('x:333')), encoding='utf-8')
    assert load_set(path, code_pattern=_PATTERN).queries[1].expected_codes == ('X:22', 'x:333')
    _ = path.write_text(json.dumps(_coded_payload('x:3y')), encoding='utf-8')
    with pytest.raises(ValueError, match=r'expected[ _]code'):
        load_set(path, code_pattern=_PATTERN)


_PACKAGED = ['ncit-26.09d-sapbert-v1', 'ncit-26.11e-sapbert-v1']


@pytest.mark.parametrize(
    'present', [{}, {'terminology': 'mondo', 'embedding_revision': 'abc'}], ids=['absent', 'other']
)
@pytest.mark.parametrize('version', _PACKAGED)
def test_the_generic_parser_takes_a_packaged_version_as_stated(version: str, present: dict[str, str]) -> None:
    result = parse_set(_sample_payload(version=version, **present))
    assert (result.terminology, result.embedding_revision) == (
        present.get('terminology'),
        present.get('embedding_revision'),
    )


@pytest.mark.parametrize('version', _PACKAGED)
def test_the_generic_loader_adds_no_binding_to_a_packaged_file(version: str) -> None:
    packaged = files('terminology_semantic_index').joinpath('data', f'{version}.json')
    result = load_set(Path(str(packaged)))
    assert (result.version, result.terminology, result.embedding_revision) == (version, None, None)


@pytest.mark.parametrize('version', _PACKAGED)
def test_a_set_built_in_code_under_a_packaged_version_keeps_its_own_binding(version: str) -> None:
    built = replace(_SET, version=version, terminology='mondo', embedding_revision='abc')
    assert (built.terminology, built.embedding_revision) == ('mondo', 'abc')


@pytest.mark.parametrize('mode', ['semantic', 'hybrid'])
@pytest.mark.parametrize(('key', 'label'), [('hit_at_5', 'Hit@5'), ('mrr_at_10', 'MRR@10')])
@pytest.mark.parametrize(
    ('invalid', 'reason'),
    [
        (True, 'a finite fraction'),
        ('0.9', 'a finite fraction'),
        (None, 'a finite fraction'),
        (float('nan'), 'between zero and one'),
        (float('inf'), 'between zero and one'),
        (-0.1, 'between zero and one'),
        (1.01, 'between zero and one'),
        (10**400, 'between zero and one'),
    ],
)
def test_parse_set_rejects_invalid_metric_fractions(
    mode: str, key: str, label: str, invalid: object, reason: str
) -> None:
    floor = {'hit_at_5': 1, 'mrr_at_10': 0.5} | {key: invalid}
    with pytest.raises(ValueError) as caught:
        parse_set(_sample_payload(thresholds=_thresholds(**{mode: floor})))
    assert str(caught.value) == f'Evaluation {label} floor must be {reason}'


_JUDGMENT = GoldQuery('alpha', ('C1',), 'name')
_LABELS = {
    'expected_codes': '(expected_codes|expected code)',
    'hit_at_5': 'Hit@5 floor',
    'mrr_at_10': 'MRR@10 floor',
    'test_only': 'test_only',
    'semantic': 'floors',
    'hybrid': 'floors',
}


def _names(field: str) -> str:
    """The start of an error that names the refused field."""
    return f'^Evaluation {_LABELS.get(field, field.replace("_", " "))} must '


_FLOOR = MetricFloor(1, 0.5)
_SET = EvaluationSet('v1', (_JUDGMENT,), _FLOOR, _FLOOR, 'hashing', 'hashing-128', 128, '26.09d', True)


@pytest.mark.parametrize(
    ('field', 'invalid'),
    [
        *[(field, value) for field in ('query', 'category') for value in ('', ' \t\n', None, 3)],
        *[('expected_codes', value) for value in ((), ('C1', 'C1'), ('',), ('C1', ' '), (1,), ('C1', None), 'C4817')],
    ],
)
def test_a_judgment_refuses_invalid_values_at_construction(field: str, invalid: object) -> None:
    with pytest.raises(ValueError, match=_names(field)):
        replace(_JUDGMENT, **{field: invalid})


@pytest.mark.parametrize(
    'invalid', [True, False, '0.9', None, float('nan'), float('inf'), -0.1, 1.01, pytest.param(10**400, id='huge')]
)
@pytest.mark.parametrize('field', ['hit_at_5', 'mrr_at_10'])
def test_a_floor_refuses_invalid_values_at_construction(field: str, invalid: object) -> None:
    with pytest.raises(ValueError, match=_names(field)):
        replace(_FLOOR, **{field: invalid})


@pytest.mark.parametrize(
    ('field', 'invalid'),
    [
        *[
            (field, value)
            for field in ('version', 'embedding_provider', 'embedding_model', 'release')
            for value in ('', ' \n', None, 3)
        ],
        *[('embedding_dimensions', value) for value in (0, -1, True, 128.0, '128', None)],
        *[('test_only', value) for value in ('false', 0, 1, None)],
        *[(field, value) for field in ('semantic', 'hybrid') for value in (None, (0, 0), 1.0)],
        *[('queries', value) for value in ((), [_JUDGMENT], ('alpha',), (_JUDGMENT, None), None)],
        ('queries', (_JUDGMENT, _JUDGMENT)),
        ('queries', (_JUDGMENT, GoldQuery(' alpha\t', ('C2',)))),
        ('terminology', ' '),
        ('embedding_revision', ''),
    ],
)
def test_a_set_refuses_invalid_values_at_construction(field: str, invalid: object) -> None:
    with pytest.raises(ValueError, match=_names(field)):
        replace(_SET, **{field: invalid})


def test_direct_construction_accepts_boundary_values_and_non_ncit_codes() -> None:
    judgments = (GoldQuery('alpha', ('MONDO:0000001', 'x')), GoldQuery('Alpha', ('C1',)))
    floor = MetricFloor(0, 1)
    built = replace(_SET, queries=judgments, semantic=floor, hybrid=MetricFloor(0.0, 1.0), embedding_dimensions=1)
    assert (built.queries, built.semantic, built.embedding_dimensions) == (judgments, floor, 1)


def test_a_set_is_read_as_utf_8_whatever_the_locale(tmp_path: Path) -> None:
    path = tmp_path / 'set.json'
    payload = _sample_payload(queries=[_query(query='Sjögren')])
    _ = path.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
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
        'print(ascii(load_set(pathlib.Path(sys.argv[1])).queries[0].query))\n'
    )

    loaded = subprocess.run(  # noqa: S603
        [sys.executable, '-c', script, str(path)],
        env=os.environ | settings,
        capture_output=True,
        text=True,
        check=False,
    )

    assert (loaded.returncode, loaded.stdout.strip()) == (0, ascii('Sjögren')), loaded.stderr


def test_a_judgment_that_no_search_would_accept_is_refused_when_it_is_made() -> None:
    # The evaluator strips a query before it searches, so padding does not count.
    assert GoldQuery('x' * 10_000 + ' ', ('C1',)).query.endswith(' ')
    with pytest.raises(ValueError, match=r'^A query can have at most 10000 characters$'):
        _ = GoldQuery('x' * 10_001, ('C1',))
