"""The NCIt calibrations: packaged evidence, packaged bindings and the NCIt code pattern.

Each test imports ``ncit`` itself, so that a missing module fails that test and not the collection of the file.
"""

from __future__ import annotations

from hashlib import sha256
from importlib.resources import as_file
from importlib.resources import files
import json
from pathlib import Path
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from terminology_semantic_index import evaluation_sets
from terminology_semantic_index.evaluation_sets import GoldQuery
from terminology_semantic_index.evaluation_sets import MetricFloor

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable

NCIT_BINDING = {'terminology': 'ncit', 'embedding_revision': '090663c3ae57bf35ffe4d0d468a2a88d03051a4d'}
_MEASURED = f'terminology ncit and embedding revision {NCIT_BINDING["embedding_revision"]}; it accepts no other$'


def _calibration(release: str) -> Traversable:
    return files('terminology_semantic_index').joinpath('data', f'ncit-{release}-sapbert-v1.json')


def _query(*codes: object) -> dict[str, object]:
    return {'query': 'Neoplasm', 'expected_codes': list(codes), 'category': 'name'}


def _payload(**overrides: object) -> dict[str, object]:
    floor = {'hit_at_5': 1, 'mrr_at_10': 0.5}
    return {
        'version': 'engineering-test-v1',
        'queries': [_query('C1', 'C10', 'C3262')],
        'thresholds': {'semantic': floor, 'hybrid': floor},
        'embedding_provider': 'hashing',
        'embedding_model': 'hashing-128',
        'embedding_dimensions': 128,
        'release': '26.09d',
        'test_only': True,
    } | overrides


def _written(tmp_path: Path, text: str) -> Path:
    path = tmp_path / 'set.json'
    _ = path.write_text(text, encoding='utf-8')
    return path


@pytest.fixture
def report() -> dict[str, object]:
    receipt = Path(__file__).with_name('fixtures') / 'evaluation' / 'ncit-26.11e-sapbert-v1-report.json'
    return json.loads(receipt.read_text(encoding='utf-8'))


@pytest.fixture
def measurements(report: dict[str, object]) -> dict[str, dict[str, object]]:
    results = report['results']
    assert isinstance(results, list)
    return {entry['mode']: entry for entry in results}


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
    from terminology_semantic_index import ncit

    result = ncit.production_set()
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


def test_production_judgments_match_old_calibration_and_recorded_run(
    measurements: dict[str, dict[str, object]],
) -> None:
    from terminology_semantic_index import ncit

    with as_file(_calibration('26.09d')) as path:
        historical = ncit.load_set(path)
    recorded = measurements['vector']['per_query']
    assert isinstance(recorded, list)
    measured_queries = tuple(GoldQuery(row['query'], tuple(row['expected_codes']), row['category']) for row in recorded)
    assert ncit.production_set().queries == historical.queries == measured_queries


@pytest.mark.parametrize(('mode', 'measured_mode'), [('semantic', 'vector'), ('hybrid', 'hybrid')])
def test_production_floors_apply_recorded_engineering_margins(
    mode: str, measured_mode: str, measurements: dict[str, dict[str, object]]
) -> None:
    from terminology_semantic_index import ncit

    floor = getattr(ncit.production_set(), mode)
    recorded = measurements[measured_mode]
    hit_at_5 = recorded['hit_at_5']
    mrr_at_10 = recorded['mean_reciprocal_rank']
    query_count = 12
    assert recorded['query_count'] == query_count
    assert isinstance(hit_at_5, float)
    assert isinstance(mrr_at_10, float)
    hit_count = round(hit_at_5 * query_count)
    assert floor == MetricFloor((hit_count - 1) / query_count, mrr_at_10 - 0.05)


@pytest.mark.parametrize('release', ['26.09d', '26.11e'])
def test_a_copy_of_a_packaged_calibration_stays_bound(tmp_path: Path, release: str) -> None:
    from terminology_semantic_index import ncit

    path = tmp_path / 'copied.json'
    _ = path.write_bytes(_calibration(release).read_bytes())
    result = ncit.load_set(path)
    assert (result.terminology, result.embedding_revision) == tuple(NCIT_BINDING.values())


@pytest.mark.parametrize('key', ['terminology', 'embedding_revision'])
@pytest.mark.parametrize('release', ['26.09d', '26.11e'])
def test_a_packaged_version_accepts_only_its_own_binding(release: str, key: str) -> None:
    from terminology_semantic_index import ncit

    payload = _payload(version=f'ncit-{release}-sapbert-v1')
    bound = ncit.parse_set(payload | {key: NCIT_BINDING[key]})
    assert (bound.terminology, bound.embedding_revision) == tuple(NCIT_BINDING.values())
    with pytest.raises(ValueError, match=_MEASURED):
        ncit.parse_set(payload | {key: 'other'})


@pytest.mark.parametrize('present', [{}, {'terminology': 'mondo', 'embedding_revision': 'abc'}], ids=['absent', 'both'])
def test_another_version_keeps_the_binding_it_states(present: dict[str, str]) -> None:
    from terminology_semantic_index import ncit

    result = ncit.parse_set(_payload(**present))
    assert result.queries == (GoldQuery('Neoplasm', ('C1', 'C10', 'C3262'), 'name'),)
    assert (result.terminology, result.embedding_revision) == (
        present.get('terminology'),
        present.get('embedding_revision'),
    )


@pytest.mark.parametrize(
    ('invalid', 'message'),
    [
        *[(value, 'expected code must be nonempty text') for value in (True, 123, '')],
        *[
            (value, r'expected_codes must match C\[1-9\]\[0-9\]\*')
            for value in ('C', 'C0', 'C01', 'c1', 'C\u0661', 'C1\u0663', 'C1\n', 'C1x')
        ],
    ],
)
def test_parse_set_rejects_noncanonical_ncit_codes(invalid: object, message: str) -> None:
    from terminology_semantic_index import ncit

    with pytest.raises(ValueError, match=f'^Evaluation {message}$'):
        ncit.parse_set(_payload(queries=[_query('C3262', invalid)]))


@pytest.mark.parametrize(
    ('payload', 'message'),
    [
        pytest.param(None, r'^Evaluation set must contain exactly ', id='nonobject'),
        pytest.param(_payload(typo=True), r'^Evaluation set must contain exactly ', id='unknown-field'),
        pytest.param(_payload(version=['v1']), r'^Evaluation version must be nonempty text$', id='unhashable-version'),
        pytest.param(
            _payload(version='ncit-26.11e-sapbert-v1', terminology=None),
            r'^Evaluation terminology must be nonempty text$',
            id='packaged-null-terminology',
        ),
        pytest.param(
            _payload(version='ncit-26.11e-sapbert-v1', embedding_revision=''),
            r'^Evaluation embedding revision must be nonempty text$',
            id='packaged-empty-revision',
        ),
    ],
)
def test_parse_set_refuses_a_malformed_set_with_the_generic_message(payload: object, message: str) -> None:
    from terminology_semantic_index import ncit

    with pytest.raises(ValueError, match=message):
        ncit.parse_set(payload)


@pytest.mark.parametrize(
    ('old', 'new', 'message'),
    [
        ('"C10"', '"C01"', r'^Evaluation expected_codes must match C\[1-9\]\[0-9\]\*$'),
        ('"test_only": true', '"test_only": false, "test_only": true', r"^Evaluation JSON repeats key 'test_only'$"),
    ],
    ids=['noncanonical-code', 'repeated-key'],
)
def test_load_set_refuses_what_the_parser_and_json_contract_refuse(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    from terminology_semantic_index import ncit

    text = json.dumps(_payload())
    assert old in text
    with pytest.raises(ValueError, match=message):
        ncit.load_set(_written(tmp_path, text.replace(old, new)))


def test_the_generic_module_no_longer_offers_the_ncit_production_set() -> None:
    assert not hasattr(evaluation_sets, 'production_set')
    assert 'production_set' not in evaluation_sets.__all__


@pytest.mark.parametrize('module', ['evaluation', 'evaluation_sets'])
def test_importing_the_engine_evaluation_does_not_load_the_ncit_module(module: str) -> None:
    # A fresh interpreter: this process has already imported ncit for the other tests.
    script = f"""
from importlib.util import find_spec
import sys
import terminology_semantic_index.{module}

assert find_spec('terminology_semantic_index.ncit') is not None, 'there is no ncit module'
assert 'terminology_semantic_index.ncit' not in sys.modules, 'importing {module} loaded ncit'
"""
    run = subprocess.run([sys.executable, '-I', '-c', script], capture_output=True, text=True, check=False, timeout=60)  # noqa: S603
    assert run.returncode == 0, run.stderr


def test_the_profile_projects_names_synonyms_definitions_and_the_concept_status() -> None:
    from terminology_semantic_index.ncit import PROFILE

    assert PROFILE.project is not None
    stored: dict[str, object] = {
        'code': 'C1',
        'preferred_name': 'Neoplasm',
        'evidence': {
            'definitions': [{'definition': 'A growth.'}],
            'synonyms': [{'name': 'Tumor'}, {'name': 'Tumour'}],
        },
        'raw': {'conceptStatus': 'Retired_Concept'},
    }
    projected = PROFILE.project(stored)
    bare = PROFILE.project({'code': 'C2', 'preferred_name': 'Cell'})

    assert projected.fields == (
        ('name', 'Neoplasm'),
        ('synonym', 'Tumor'),
        ('synonym', 'Tumour'),
        ('definition', 'A growth.'),
    )
    assert (projected.status, bare.fields, bare.status) == ('Retired_Concept', (('name', 'Cell'),), None)


_STORED_CONCEPT: dict[str, object] = {
    'code': 'C1',
    'preferred_name': 'Neoplasm',
    'source_vocabulary': 'NCI Thesaurus',
    'terminology': 'ncit',
    'release_version': 'r1',
    'release_date': None,
    'retrieved_at': '2026-01-02T00:00:00Z',
    'source': 'active_cache',
}


def test_a_concept_gives_the_record_the_profile_projects_from_its_stored_shape() -> None:
    from terminology_semantic_index.ncit import Concept

    evidence: dict[str, object] = {
        'synonyms': [{'name': 'Tumor'}, {'name': 'Tumor'}, {'name': ' '}],
        'definitions': [{'definition': 'A growth.'}],
    }
    raw: dict[str, object] = {'conceptStatus': 'Retired_Concept'}
    concept = Concept(**(_STORED_CONCEPT | {'evidence': evidence, 'raw': raw}))  # pyright: ignore[reportArgumentType]

    record = concept.to_record()

    # As projected: the engine, not the adapter, drops blank and repeated text.
    fields = (('name', 'Neoplasm'), ('synonym', 'Tumor'), ('synonym', 'Tumor'), ('synonym', ' '))
    assert (record.key, record.fields, record.status) == (
        'C1',
        (*fields, ('definition', 'A growth.')),
        'Retired_Concept',
    )
    # The order of the keys is the order of the stored bytes.
    assert list(record.payload.items()) == list((_STORED_CONCEPT | {'evidence': evidence, 'raw': raw}).items())


@pytest.mark.parametrize(
    'optional',
    [{}, {'evidence': {'synonyms': [{'name': 'Tumor'}]}, 'raw': {'conceptStatus': 'Retired_Concept'}}],
    ids=['without-optional-keys', 'with-optional-keys'],
)
def test_a_concept_is_restored_from_a_stored_record(optional: dict[str, object]) -> None:
    from terminology_semantic_index.ncit import Concept
    from terminology_semantic_index.records import StoredRecord

    stored = StoredRecord(key='C1', source='ncit', release='r1', payload=_STORED_CONCEPT | optional)

    restored = Concept.from_record(stored)

    assert restored.to_stored() == _STORED_CONCEPT | {'evidence': {}, 'raw': {}} | optional


def test_the_record_of_a_concept_without_evidence_or_raw_stores_them_empty() -> None:
    from terminology_semantic_index.ncit import Concept

    record = Concept(**_STORED_CONCEPT).to_record()  # pyright: ignore[reportArgumentType]

    # The writer has always stored both keys, so leaving one out would change the stored bytes.
    assert list(record.payload.items()) == list((_STORED_CONCEPT | {'evidence': {}, 'raw': {}}).items())
    assert (record.fields, record.status) == ((('name', 'Neoplasm'),), None)
