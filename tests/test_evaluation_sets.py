"""Published calibration evidence and the versioned-set parser contract."""

from dataclasses import replace
from hashlib import sha256
from importlib.resources import as_file
from importlib.resources import files
import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from terminology_semantic_index.evaluation_sets import EvaluationSet
from terminology_semantic_index.evaluation_sets import GoldQuery
from terminology_semantic_index.evaluation_sets import MetricFloor
from terminology_semantic_index.evaluation_sets import load_set
from terminology_semantic_index.evaluation_sets import parse_set
from terminology_semantic_index.evaluation_sets import production_set

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable

NCIT_BINDING = {'terminology': 'ncit', 'embedding_revision': '090663c3ae57bf35ffe4d0d468a2a88d03051a4d'}
_MEASURED = f'terminology ncit and embedding revision {NCIT_BINDING["embedding_revision"]}; it accepts no other$'


def _calibration(release: str) -> Traversable:
    return files('terminology_semantic_index').joinpath('data', f'ncit-{release}-sapbert-v1.json')


@pytest.fixture
def report() -> dict[str, object]:
    receipt = Path(__file__).with_name('fixtures') / 'evaluation' / 'ncit-26.11e-sapbert-v1-report.json'
    return json.loads(receipt.read_text(encoding='utf-8'))


@pytest.mark.parametrize(
    ('release', 'pinned_sha256'),
    [
        ('26.09d', '9acdeb91640da19765b65a685adbcb0a0b8702b5e787dffb1c43ba0434e0a0b2'),
        ('26.11e', 'b9f9a03efd6d6af806490d06c544ff91af575fd0d91ed98306e550e72535f113'),
    ],
)
def test_packaged_calibrations_match_pinned_bytes(release: str, pinned_sha256: str) -> None:
    # MCP 954ffd687bb768a74010e9a64a9a916bcce1c10c:src/nci_sip_mcp/data/
    assert sha256(_calibration(release).read_bytes()).hexdigest() == pinned_sha256


def test_production_set_matches_recorded_build(report: dict[str, object]) -> None:
    result = production_set()
    build = report['build']
    assert isinstance(build, dict)
    manifest = build['manifest']
    assert (manifest['concept_count'], manifest['active'], manifest['build_kind']) == (213_992, False, 'production')
    assert (result.version, result.test_only) == ('ncit-26.11e-sapbert-v1', False)
    assert (result.release, result.embedding_provider, result.embedding_model, result.embedding_dimensions) == (
        manifest['release_version'],
        manifest['embedding_provider'],
        manifest['embedding_model'],
        manifest['embedding_dimensions'],
    )
    assert (result.terminology, result.embedding_revision) == (
        manifest['terminology'],
        manifest['embedding_revision'],
    )


@pytest.mark.parametrize('release', ['26.09d', '26.11e'])
def test_a_copy_of_a_packaged_calibration_stays_bound(tmp_path: Path, release: str) -> None:
    path = tmp_path / 'copied.json'
    _ = path.write_bytes(_calibration(release).read_bytes())
    result = load_set(path)
    assert (result.terminology, result.embedding_revision) == tuple(NCIT_BINDING.values())


@pytest.mark.parametrize('key', ['terminology', 'embedding_revision'])
@pytest.mark.parametrize('release', ['26.09d', '26.11e'])
def test_a_packaged_version_accepts_only_its_own_binding(release: str, key: str) -> None:
    payload = _sample_payload(version=f'ncit-{release}-sapbert-v1')
    bound = parse_set(payload | {key: NCIT_BINDING[key]})
    assert (bound.terminology, bound.embedding_revision) == tuple(NCIT_BINDING.values())
    with pytest.raises(ValueError, match=_MEASURED):
        parse_set(payload | {key: 'other'})


@pytest.mark.parametrize('changes', [{'terminology': 'mondo'}, {'terminology': None}, {'embedding_revision': None}])
def test_a_packaged_calibration_cannot_be_rebound_in_code(changes: dict[str, str | None]) -> None:
    with pytest.raises(ValueError, match=_MEASURED):
        replace(production_set(), **changes)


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


@pytest.fixture
def measurements(report: dict[str, object]) -> dict[str, dict[str, object]]:
    results = report['results']
    assert isinstance(results, list)
    return {entry['mode']: entry for entry in results}


def test_production_judgments_match_old_calibration_and_recorded_run(
    measurements: dict[str, dict[str, object]],
) -> None:
    with as_file(_calibration('26.09d')) as path:
        historical = load_set(path)
    recorded = measurements['vector']['per_query']
    assert isinstance(recorded, list)
    measured_queries = tuple(GoldQuery(row['query'], tuple(row['expected_codes']), row['category']) for row in recorded)
    assert production_set().queries == historical.queries == measured_queries


@pytest.mark.parametrize(('mode', 'measured_mode'), [('semantic', 'vector'), ('hybrid', 'hybrid')])
def test_production_floors_apply_recorded_engineering_margins(
    mode: str, measured_mode: str, measurements: dict[str, dict[str, object]]
) -> None:
    floor = getattr(production_set(), mode)
    recorded = measurements[measured_mode]
    hit_at_5 = recorded['hit_at_5']
    mrr_at_10 = recorded['mean_reciprocal_rank']
    query_count = 12
    assert recorded['query_count'] == query_count
    assert isinstance(hit_at_5, float)
    assert isinstance(mrr_at_10, float)
    hit_count = round(hit_at_5 * query_count)
    assert floor == MetricFloor((hit_count - 1) / query_count, mrr_at_10 - 0.05)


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


@pytest.mark.parametrize('invalid', [True, 123, 'C', 'C0', 'C01', 'c1', 'C\u0661', 'C1\u0663', 'C1\n', 'C1x'])
def test_parse_set_rejects_noncanonical_ncit_codes(invalid: object) -> None:
    with pytest.raises(ValueError, match=r'^Evaluation expected_codes must contain NCIt concept codes$'):
        parse_set(_sample_payload(queries=[_query(expected_codes=['C3262', invalid])]))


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
