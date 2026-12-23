"""Damaged, missing and foreign store files fail with `IndexStorageError`, which names the store that is open.

Stores are built through the public API and then edited with SQL, as damage or an outside writer would leave them.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from contextlib import closing
from contextlib import nullcontext
import json
from pathlib import Path
import shutil
import sqlite3
import struct
import traceback
from unittest.mock import patch

import pytest

from stores import ncit_index
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.evaluation import evaluate_build
from terminology_semantic_index.evaluation_sets import EvaluationSet
from terminology_semantic_index.evaluation_sets import GoldQuery
from terminology_semantic_index.evaluation_sets import MetricFloor
from terminology_semantic_index.index import LocalIndex
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.sources import Projection
from terminology_semantic_index.sources import SourceProfile

FILE = 'store.sqlite3'
RELEASE = SourceRelease('demo', '1')
PROVIDER = HashingEmbeddingProvider()
# Text that only the store holds. A traceback prints source lines, so no line may spell the value out again.
STORED = 'zq7stored'
MIGRATION = Path(__file__).parent / 'fixtures' / 'engine' / 'migration'
INCOMPLETE = '^Build {build} is incomplete'
DAMAGED_MANIFEST = '^A stored build manifest is damaged'

type Operation = Callable[[LocalIndex, str], object]


def record(code: str, name: str, synonym: str) -> SourceRecord:
    return SourceRecord(code, (('name', name), ('synonym', synonym)), None, {'note': STORED})


RECORDS = [
    record('C1', 'alpha one', 'alpha uno'),
    record('C2', 'beta two', 'alpha deux'),
    record('C3', 'gamma three', 'alpha tres'),
]


def opened(directory: Path, project: Projection | None = None) -> LocalIndex:
    return LocalIndex(directory, profile=SourceProfile(FILE, project=project))


def active_and_candidate(directory: Path) -> tuple[LocalIndex, str, str]:
    """A healthy store with an active sample and a completed build that was never activated."""
    store = opened(directory)
    active = store.upsert_records(RECORDS, RELEASE, PROVIDER).build_id
    candidate = store.build(RECORDS, RELEASE, PROVIDER).build_id
    return store, active, candidate


def change(path: Path, sql: str, *parameters: object) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        _ = db.execute(sql, parameters)


def rows(path: Path, sql: str) -> list[tuple[object, ...]]:
    with closing(sqlite3.connect(path)) as db:
        return db.execute(sql).fetchall()


def manifests(path: Path) -> list[tuple[object, ...]]:
    return rows(path, 'SELECT build_id, CAST(payload AS BLOB), active, state FROM manifests ORDER BY build_id')


def assert_names(error: IndexStorageError, path: Path) -> None:
    assert error.location == str(path)
    assert str(path) in str(error)


def evaluate(store: LocalIndex, build: str) -> object:
    floor = MetricFloor(1, 1)
    judgments = EvaluationSet(
        'v1',
        (GoldQuery('alpha one', ('C1',)),),
        floor,
        floor,
        PROVIDER.name,
        PROVIDER.model,
        128,
        RELEASE.version,
        False,
        terminology=RELEASE.source,
        embedding_revision=PROVIDER.revision,
    )
    return evaluate_build(store, PROVIDER, judgments, build)


def search(mode: str) -> Operation:
    return lambda store, build: store.search('alpha', PROVIDER, mode=mode)


OPERATIONS: dict[str, Operation] = {
    'get_active_manifest': lambda store, build: store.get_active_manifest(),
    'list_builds': lambda store, build: store.list_builds(),
    'get_record_snapshot': lambda store, build: store.get_record_snapshot('C1'),
    'search-bm25': search('bm25'),
    'search-vector': search('vector'),
    'search-hybrid': search('hybrid'),
    'search_build': lambda store, build: store.search_build(build, 'alpha', PROVIDER),
    'verify_active': lambda store, build: store.verify_active(PROVIDER),
    'activate': lambda store, build: store.activate(build),
    'evaluate_build': evaluate,
    'build': lambda store, build: store.build(RECORDS, RELEASE, PROVIDER),
    'rebuild': lambda store, build: store.rebuild(build, PROVIDER),
    'upsert_records': lambda store, build: store.upsert_records([record('C9', 'nine', 'neuf')], RELEASE, PROVIDER),
}
# These read the active build; every other operation is given a build that is not active.
ON_ACTIVE = {'search-bm25', 'search-vector', 'search-hybrid', 'verify_active', 'upsert_records'}
CHECKED = [*sorted(ON_ACTIVE - {'upsert_records'}), 'search_build', 'activate', 'evaluate_build']

# Rows that no other check reads: every operation must count them to notice.
UNSEEN_BY_A_COPY = {
    'concept-row-lost': "DELETE FROM concepts WHERE build_id = '{build}' AND code = 'C2'",
    'every-concept-row-lost': "DELETE FROM concepts WHERE build_id = '{build}'",
    'search-text-row-lost': "DELETE FROM fts_{build} WHERE code = 'C2' AND kind = 'synonym'",
    'search-text-row-added': "INSERT INTO fts_{build}(code, kind, text) VALUES ('C2', 'synonym', 'more')",
    'more-records-than-recorded': (
        "UPDATE manifests SET payload = json_set(payload, '$.concept_count', 2) WHERE build_id = '{build}'"
    ),
}
# A rebuild and a sample update refuse these record by record, see test_record_contract.py.
SEEN_BY_A_COPY = {
    'vector-row-lost': "DELETE FROM concept_vectors WHERE build_id = '{build}' AND code = 'C2'",
    'every-vector-row-lost': "DELETE FROM concept_vectors WHERE build_id = '{build}'",
    'field-row-lost': "DELETE FROM fields WHERE build_id = '{build}' AND code = 'C2' AND kind = 'synonym'",
}
INCOMPLETE_CASES = [
    *(
        pytest.param(sql, name, id=f'{damage}-{name}')
        for damage, sql in (UNSEEN_BY_A_COPY | SEEN_BY_A_COPY).items()
        for name in CHECKED
    ),
    *(
        pytest.param(sql, name, id=f'{damage}-{name}')
        for damage, sql in UNSEEN_BY_A_COPY.items()
        for name in ('rebuild', 'upsert_records')
    ),
]


@pytest.mark.parametrize(('damage', 'operation'), INCOMPLETE_CASES)
def test_an_incomplete_build_is_refused_before_anything_is_embedded_or_stored(
    tmp_path: Path, damage: str, operation: str
) -> None:
    store, active, candidate = active_and_candidate(tmp_path)
    build = active if operation in ON_ACTIVE else candidate
    change(store.db_path, damage.format(build=build))
    before = manifests(store.db_path)

    with patch.object(PROVIDER, 'embed', wraps=PROVIDER.embed) as embed:
        for _ in range(2):  # a refusal is not forgotten after the first call
            with pytest.raises(IndexStorageError, match=INCOMPLETE.format(build=build)) as refused:
                _ = OPERATIONS[operation](store, build)
            assert_names(refused.value, store.db_path)
            assert '. Restore the store from a copy, or build again from the source' in str(refused.value)
        embed.assert_not_called()

    assert manifests(store.db_path) == before


def lose_from_key_index(path: Path, build: str) -> None:
    """Leave the row of C2 in the table and in the status index, but not in the index that finds a record by its key.

    A zeroed block of that index does the same. SQLite does not notice, because no page has a checksum.
    """
    where = f"build_id = '{build}' AND code = 'C2'"
    [table] = rows(path, "SELECT sql FROM sqlite_schema WHERE name = 'concepts'")
    [index] = rows(path, "SELECT * FROM sqlite_schema WHERE name = 'sqlite_autoindex_concepts_1'")
    [row] = rows(path, f'SELECT * FROM concepts WHERE {where}')  # noqa: S608
    change(path, f'DELETE FROM concepts WHERE {where}')  # noqa: S608
    unkeyed = str(table[0]).replace(', PRIMARY KEY (build_id, code)', '')
    assert unkeyed != table[0]
    schema_change(path, "UPDATE sqlite_schema SET sql = ? WHERE name = 'concepts'", unkeyed)
    schema_change(path, "DELETE FROM sqlite_schema WHERE name = 'sqlite_autoindex_concepts_1'")
    change(path, 'INSERT INTO concepts VALUES (?, ?, ?, ?, ?)', *row)
    schema_change(path, 'INSERT INTO sqlite_schema VALUES (?, ?, ?, ?, ?)', *index)
    schema_change(path, "UPDATE sqlite_schema SET sql = ? WHERE name = 'concepts'", table[0])


def schema_change(path: Path, sql: str, *parameters: object) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        _ = db.execute('PRAGMA writable_schema = ON')
        _ = db.execute(sql, parameters)


@pytest.mark.parametrize('operation', [*CHECKED, 'rebuild', 'upsert_records', 'get_record_snapshot'])
def test_a_record_that_its_key_no_longer_finds_makes_a_build_incomplete(tmp_path: Path, operation: str) -> None:
    store, active, candidate = active_and_candidate(tmp_path)
    build = active if operation in ON_ACTIVE | {'get_record_snapshot'} else candidate
    lose_from_key_index(store.db_path, build)

    with pytest.raises(IndexStorageError, match=INCOMPLETE.format(build=build)):
        _ = OPERATIONS[operation](store, build)


def behind_an_index(path: Path, index: str, sql: str) -> None:
    """Change a table while SQLite does not see the index, which then no longer agrees with the table."""
    [entry] = rows(path, f"SELECT * FROM sqlite_schema WHERE name = '{index}'")  # noqa: S608
    schema_change(path, 'DELETE FROM sqlite_schema WHERE name = ?', index)
    change(path, sql)
    schema_change(path, 'INSERT INTO sqlite_schema VALUES (?, ?, ?, ?, ?)', *entry)


@pytest.mark.parametrize('operation', [*CHECKED, 'rebuild', 'upsert_records'])
def test_a_field_that_only_its_index_still_holds_is_a_storage_error(tmp_path: Path, operation: str) -> None:
    store, _, candidate = active_and_candidate(tmp_path)
    behind_an_index(store.db_path, 'fields_concept', "DELETE FROM fields WHERE code = 'C2' AND kind = 'synonym'")

    with pytest.raises(IndexStorageError) as refused:
        _ = OPERATIONS[operation](store, candidate)

    assert_names(refused.value, store.db_path)


def lose_the_active_index_entry(path: Path, active: str) -> None:
    change(path, 'UPDATE manifests SET active = 0')
    behind_an_index(
        path,
        'manifests_single_active',
        f"UPDATE manifests SET active = 1 WHERE build_id = '{active}'",  # noqa: S608
    )


def test_the_active_build_is_found_when_its_index_lost_it(tmp_path: Path) -> None:
    store, active, _ = active_and_candidate(tmp_path)
    lose_the_active_index_entry(store.db_path, active)

    assert store.verify_active(PROVIDER).build_id == active
    assert store.get_record_snapshot('C1')[1] is not None


@pytest.mark.parametrize('operation', ['activate', 'upsert_records'])
def test_activation_is_refused_when_the_index_lost_the_active_build(tmp_path: Path, operation: str) -> None:
    store, active, candidate = active_and_candidate(tmp_path)
    lose_the_active_index_entry(store.db_path, active)

    with pytest.raises(IndexStorageError) as refused:
        _ = OPERATIONS[operation](store, candidate)

    assert_names(refused.value, store.db_path)
    assert rows(store.db_path, 'SELECT build_id FROM manifests NOT INDEXED WHERE active = 1') == [(active,)]


@pytest.mark.parametrize('operation', [*CHECKED, 'rebuild', 'upsert_records'])
@pytest.mark.parametrize(
    'damage', ['DELETE FROM fts_{build}_config', 'DROP TABLE fts_{build}_config'], ids=['no-version', 'no-table']
)
def test_search_text_that_sqlite_cannot_open_is_a_storage_error(tmp_path: Path, damage: str, operation: str) -> None:
    store, active, candidate = active_and_candidate(tmp_path)
    build = active if operation in ON_ACTIVE else candidate
    change(store.db_path, damage.format(build=build))

    with pytest.raises(IndexStorageError, match=f'^The search text of build {build} cannot be read') as refused:
        _ = OPERATIONS[operation](store, build)

    assert_names(refused.value, store.db_path)


STRAY = {
    'record': "UPDATE concepts SET code = 'C7', payload = json_set(payload, '$.code', 'C7') WHERE code = 'C2'",
    'vectors': "UPDATE concept_vectors SET code = 'C7' WHERE code = 'C2'",
    'fields': "UPDATE fields SET code = 'C7' WHERE code = 'C2'",
}


@pytest.mark.parametrize('operation', ['search-bm25', 'search-vector', 'search-hybrid', 'search_build'])
@pytest.mark.parametrize('damage', STRAY.values(), ids=STRAY)
def test_rows_of_a_record_that_the_build_does_not_hold_are_never_served(
    tmp_path: Path, damage: str, operation: str
) -> None:
    store, _, candidate = active_and_candidate(tmp_path)
    change(store.db_path, damage)

    with pytest.raises(IndexStorageError) as refused:
        _ = OPERATIONS[operation](store, candidate)

    assert_names(refused.value, store.db_path)


@pytest.mark.parametrize('operation', ['activate', 'rebuild', 'upsert_records'])
def test_activation_and_rebuild_check_a_build_that_a_search_already_checked(tmp_path: Path, operation: str) -> None:
    store, active, _ = active_and_candidate(tmp_path)
    served = store.search('alpha', PROVIDER, mode='bm25')
    change(store.db_path, f"DELETE FROM fts_{active} WHERE code = 'C2' AND kind = 'name'")  # noqa: S608

    # A search keeps its verdict while the store is open (docs/index.md, "Stored checks").
    assert store.search('alpha', PROVIDER, mode='bm25') == served
    with pytest.raises(IndexStorageError, match=INCOMPLETE.format(build=active)):
        _ = OPERATIONS[operation](store, active)


def test_a_healthy_store_serves_every_operation_on_each_of_its_builds(tmp_path: Path) -> None:
    store = opened(tmp_path)
    _ = store.upsert_records(RECORDS, RELEASE, PROVIDER)
    sample = store.upsert_records([record('C9', 'alpha nine', 'alpha neuf')], RELEASE, PROVIDER).build_id
    candidate = store.build(RECORDS, RELEASE, PROVIDER).build_id

    for build in (candidate, sample):
        assert store.search_build(build, 'alpha', PROVIDER)[0]
        _ = evaluate(store, build)
    assert store.activate(candidate).active
    rebuilt = store.rebuild(candidate, PROVIDER).build_id
    assert store.activate(rebuilt).active
    for name in ('search-bm25', 'search-vector', 'search-hybrid', 'verify_active'):
        assert OPERATIONS[name](store, rebuilt)
    assert store.activate(candidate).active


def _project(payload: Mapping[str, object]) -> SourceRecord:
    raise AssertionError('not used: the store is migrated under the NCIt profile')


@pytest.mark.parametrize('version', [4, 5])
def test_every_build_of_a_migrated_store_can_still_be_activated_and_rebuilt(tmp_path: Path, version: int) -> None:
    with closing(sqlite3.connect(tmp_path / 'nci_si.sqlite3')) as db, db:
        _ = db.executescript((MIGRATION / f'schema{version}.sql').read_text(encoding='utf-8'))
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider(2)

    for manifest in store.list_builds():
        assert store.activate(manifest.build_id).active
        rebuilt = store.rebuild(manifest.build_id, provider).build_id
        # A build of schema 4 has no field rows: it is exempt, and only its rebuild can be searched.
        searchable = [rebuilt] if manifest.needs_rebuild else [rebuilt, manifest.build_id]
        for build in searchable:
            for mode in ('bm25', 'vector', 'hybrid'):
                assert store.search_build(build, 'a', provider, mode=mode)[1].build_id == build


REQUIRED_KEYS = {
    'terminology': 5,
    'release_version': 5,
    'release_date': 5,
    'embedding_provider': 5,
    'embedding_model': 5,
    'concept_count': '3',
    'built_at': 5,
    'index_path': 5,
    'build_id': 5,
}


def damage_manifest(path: Path, build: str, damage: Callable[[dict[str, object]], str]) -> None:
    [(payload,)] = rows(path, f"SELECT payload FROM manifests WHERE build_id = '{build}'")  # noqa: S608
    manifest = json.loads(str(payload)) | {'note': STORED}
    change(path, 'UPDATE manifests SET payload = ? WHERE build_id = ?', damage(manifest), build)


def without(key: str) -> Callable[[dict[str, object]], str]:
    return lambda manifest: json.dumps({name: value for name, value in manifest.items() if name != key})


def mistyped(key: str) -> Callable[[dict[str, object]], str]:
    return lambda manifest: json.dumps(manifest | {key: REQUIRED_KEYS[key]})


MANIFEST_DAMAGE: dict[str, Callable[[dict[str, object]], str]] = {
    'not-json': lambda manifest: json.dumps(manifest)[:-1],
    'array': lambda manifest: json.dumps([manifest]),
    'text': lambda manifest: json.dumps(json.dumps(manifest)),
    'null': lambda manifest: 'null',
    'number': lambda manifest: '7',
    'key-lacking': without('embedding_model'),
    'wrong-type': mistyped('concept_count'),
    'nested-too-deep': lambda manifest: '[' * 100_000,
    'other-build-id': lambda manifest: json.dumps(manifest | {'build_id': 'not one of ours'}),
}


def assert_damaged_manifest(store: LocalIndex, operation: str, build: str) -> None:
    with pytest.raises(IndexStorageError, match=DAMAGED_MANIFEST) as refused:
        _ = OPERATIONS[operation](store, build)
    assert_names(refused.value, store.db_path)
    assert STORED not in ''.join(traceback.format_exception(refused.value))


@pytest.mark.parametrize('operation', ['get_active_manifest', 'list_builds', 'search-hybrid', 'activate'])
@pytest.mark.parametrize('damage', MANIFEST_DAMAGE.values(), ids=MANIFEST_DAMAGE)
def test_a_damaged_manifest_is_a_storage_error(
    tmp_path: Path, damage: Callable[[dict[str, object]], str], operation: str
) -> None:
    store, active, candidate = active_and_candidate(tmp_path)
    build = candidate if operation == 'activate' else active
    damage_manifest(store.db_path, build, damage)
    before = manifests(store.db_path)

    assert_damaged_manifest(store, operation, build)

    assert manifests(store.db_path) == before


@pytest.mark.parametrize(
    'damage',
    [*map(without, REQUIRED_KEYS), *map(mistyped, REQUIRED_KEYS)],
    ids=[f'{fault}-{key}' for fault in ('lacking', 'mistyped') for key in REQUIRED_KEYS],
)
def test_every_required_manifest_key_is_checked(tmp_path: Path, damage: Callable[[dict[str, object]], str]) -> None:
    store, active, _ = active_and_candidate(tmp_path)
    damage_manifest(store.db_path, active, damage)

    assert_damaged_manifest(store, 'get_active_manifest', active)


def test_a_manifest_with_only_the_required_keys_is_served(tmp_path: Path) -> None:
    store, active, _ = active_and_candidate(tmp_path)
    [(payload,)] = rows(store.db_path, f"SELECT payload FROM manifests WHERE build_id = '{active}'")  # noqa: S608
    required = {key: json.loads(str(payload))[key] for key in REQUIRED_KEYS}
    change(store.db_path, 'UPDATE manifests SET payload = ? WHERE build_id = ?', json.dumps(required), active)

    hits = store.search('alpha', PROVIDER, mode='bm25')

    assert {hit.record.key for hit in hits} == {'C1', 'C2', 'C3'}


@pytest.mark.parametrize('operation', ['activate', 'build', 'rebuild'])
def test_an_unreadable_manifest_beside_the_build_is_named(tmp_path: Path, operation: str) -> None:
    store, active, candidate = active_and_candidate(tmp_path)
    damage_manifest(store.db_path, active, MANIFEST_DAMAGE['not-json'])

    with pytest.raises(IndexStorageError, match=f'^A stored build manifest is damaged: {active}'):
        _ = OPERATIONS[operation](store, candidate)


def test_a_manifest_of_another_build_is_damaged(tmp_path: Path) -> None:
    store, active, candidate = active_and_candidate(tmp_path)
    damage_manifest(store.db_path, active, lambda manifest: json.dumps(manifest | {'build_id': candidate}))

    assert_damaged_manifest(store, 'search-hybrid', active)


def test_an_error_of_the_event_handler_is_not_a_storage_error(tmp_path: Path) -> None:
    _ = active_and_candidate(tmp_path)
    error = sqlite3.OperationalError('no such table: audit_log')

    def fail(name: str, details: dict[str, object]) -> None:
        raise error

    store = LocalIndex(tmp_path, profile=SourceProfile(FILE), on_event=fail)
    provider = HashingEmbeddingProvider()
    provider.revision = 'another'
    with pytest.raises(sqlite3.OperationalError) as raised:
        _ = store.verify_active(provider)
    assert raised.value is error


def test_an_error_of_the_projection_is_not_a_storage_error(tmp_path: Path) -> None:
    error = sqlite3.OperationalError('no such table: names')

    def fail(payload: Mapping[str, object]) -> SourceRecord:
        raise error

    with closing(sqlite3.connect(tmp_path / FILE)) as db, db:
        _ = db.executescript((MIGRATION / 'schema5.sql').read_text(encoding='utf-8'))
    with pytest.raises(sqlite3.OperationalError) as raised:
        _ = opened(tmp_path, fail)
    assert raised.value is error


MISSING_TABLES = [
    *(('manifests', name) for name in ('get_active_manifest', 'list_builds', 'search-hybrid', 'activate')),
    *(('concepts', name) for name in ('search-hybrid', 'get_record_snapshot', 'rebuild')),
    *(('concept_vectors', name) for name in ('search-vector', 'rebuild')),
    *(('fields', name) for name in ('search-hybrid', 'rebuild')),
    *(('fts_{build}', name) for name in ('search-bm25', 'activate')),
]


@pytest.mark.parametrize(('table', 'operation'), MISSING_TABLES)
def test_a_missing_table_is_a_storage_error(tmp_path: Path, table: str, operation: str) -> None:
    store, active, candidate = active_and_candidate(tmp_path)
    build = active if operation in ON_ACTIVE else candidate
    change(store.db_path, f'DROP TABLE {table.format(build=build)}')

    with pytest.raises(IndexStorageError) as refused:
        _ = OPERATIONS[operation](store, build)

    assert_names(refused.value, store.db_path)
    assert isinstance(refused.value.__cause__, sqlite3.OperationalError)


def not_utf8(path: Path, table: str, column: str, where: str) -> None:
    """Put a byte that no UTF-8 text holds behind the stored text, which stays otherwise as it was."""
    [(stored,)] = rows(path, f'SELECT CAST({column} AS BLOB) FROM {table} WHERE {where}')  # noqa: S608
    assert isinstance(stored, bytes)
    damaged = stored.replace(STORED.encode(), STORED.encode() + b'\xff') if STORED.encode() in stored else None
    change(path, f'UPDATE {table} SET {column} = CAST(? AS TEXT) WHERE {where}', damaged or stored + b'\xff')  # noqa: S608


def spoil_payload(path: Path, build: str) -> None:
    not_utf8(path, 'concepts', 'payload', f"build_id = '{build}' AND code = 'C1'")


def spoil_code(path: Path, build: str) -> None:
    """The same code in every table and in the payload, so that only reading it can fail."""
    code = STORED.encode() + b'\xff'
    for table in ('concepts', 'concept_vectors', 'fields', f'fts_{build}'):
        only = '' if table.startswith('fts_') else f" AND build_id = '{build}'"
        change(path, f"UPDATE {table} SET code = CAST(? AS TEXT) WHERE code = 'C1'{only}", code)  # noqa: S608
    [(payload,)] = rows(
        path,
        f"SELECT CAST(payload AS BLOB) FROM concepts WHERE build_id = '{build}' AND code = CAST(x'{code.hex()}' AS TEXT)",  # noqa: S608
    )
    assert isinstance(payload, bytes)
    change(
        path,
        f"UPDATE concepts SET payload = CAST(? AS TEXT) WHERE build_id = '{build}' AND code = CAST(? AS TEXT)",  # noqa: S608
        payload.replace(b'"C1"', b'"' + code + b'"'),
        code,
    )


def spoil_field_text(path: Path, build: str) -> None:
    where = f"build_id = '{build}' AND code = 'C1' AND kind = 'synonym'"
    change(path, f'UPDATE fields SET text = ? WHERE {where}', STORED)  # noqa: S608
    not_utf8(path, 'fields', 'text', where)


def spoil_manifest(path: Path, build: str) -> None:
    where = f"build_id = '{build}'"
    damage_manifest(path, build, json.dumps)
    not_utf8(path, 'manifests', 'payload', where)


UNDECODABLE = [
    *(
        pytest.param(spoil_payload, name, id=f'payload-{name}')
        for name in ('search-hybrid', 'search_build', 'get_record_snapshot', 'rebuild', 'upsert_records')
    ),
    *(
        pytest.param(spoil_code, name, id=f'code-{name}')
        for name in ('search-bm25', 'search-vector', 'search_build', 'rebuild', 'upsert_records')
    ),
    *(pytest.param(spoil_field_text, name, id=f'field-text-{name}') for name in ('rebuild', 'upsert_records')),
    *(pytest.param(spoil_manifest, name, id=f'manifest-{name}') for name in ('get_active_manifest', 'list_builds')),
]


@pytest.mark.parametrize(('spoil', 'operation'), UNDECODABLE)
def test_text_that_is_not_utf8_is_a_storage_error_that_does_not_repeat_it(
    tmp_path: Path, spoil: Callable[[Path, str], None], operation: str
) -> None:
    store, active, candidate = active_and_candidate(tmp_path)
    build = active if operation in ON_ACTIVE | {'get_record_snapshot', 'get_active_manifest'} else candidate
    spoil(store.db_path, build)

    with pytest.raises(IndexStorageError) as refused:
        _ = OPERATIONS[operation](store, build)

    assert_names(refused.value, store.db_path)
    assert STORED not in ''.join(traceback.format_exception(refused.value))


def locked() -> sqlite3.Error:
    """What a provider meets that keeps its vectors in a database of its own."""
    with closing(sqlite3.connect('file:provider?mode=memory&cache=shared', uri=True)) as holder:
        _ = holder.execute('CREATE TABLE vectors (value)')
        _ = holder.execute('BEGIN EXCLUSIVE')
        with closing(sqlite3.connect('file:provider?mode=memory&cache=shared', uri=True, timeout=0)) as other:
            try:
                _ = other.execute('SELECT * FROM vectors')
            except sqlite3.Error as error:
                return error
    raise AssertionError('the provider database was not locked')


@pytest.mark.parametrize(
    ('method', 'operation'),
    [
        *(('embed', name) for name in ('search-hybrid', 'search_build', 'build', 'rebuild', 'upsert_records')),
        *(('embed_query', name) for name in ('search-hybrid', 'search_build', 'evaluate_build')),
    ],
)
@pytest.mark.parametrize(
    'failure',  # a new error each time, because the engine adds a note to it
    [
        lambda: RuntimeError('the provider failed'),
        lambda: KeyError('the provider failed'),
        lambda: sqlite3.OperationalError('no such table: vectors'),
        locked,
    ],
    ids=['runtime', 'key', 'own-table', 'own-lock'],
)
def test_a_failure_of_the_embedding_provider_is_not_a_storage_error(
    tmp_path: Path, failure: Callable[[], Exception], method: str, operation: str
) -> None:
    store, _, candidate = active_and_candidate(tmp_path)
    error = failure()

    with patch.object(PROVIDER, method, side_effect=error), pytest.raises(type(error)) as raised:
        _ = OPERATIONS[operation](store, candidate)

    assert raised.value is error


@pytest.mark.parametrize(
    'operation',
    [
        'get_active_manifest',
        'list_builds',
        'get_record_snapshot',
        'search-hybrid',
        'search_build',
        'verify_active',
        'activate',
        'build',
        'rebuild',
        'upsert_records',
    ],
)
def test_a_store_file_that_was_removed_is_not_replaced_by_a_new_one(tmp_path: Path, operation: str) -> None:
    store, _, candidate = active_and_candidate(tmp_path)
    for path in tmp_path.glob(f'{FILE}*'):
        path.unlink()

    for _ in range(2):
        with pytest.raises(IndexStorageError) as refused:
            _ = OPERATIONS[operation](store, candidate)
        assert_names(refused.value, store.db_path)
        assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('name', ['what? a #1 %41', 'relative'])
def test_a_store_is_created_and_served_under_any_directory_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    directory = Path(name) if name == 'relative' else tmp_path / name

    store, _, _ = active_and_candidate(directory)

    assert store.search('alpha', PROVIDER)
    assert [path.name for path in tmp_path.iterdir()] == [name]
    assert (tmp_path / name / FILE).is_file()


def vectors(value: bytes) -> str:
    return f"UPDATE concept_vectors SET vector = x'{value.hex()}' WHERE code = 'C1'"  # noqa: S608


SCORING_DAMAGE = {
    'vector-length': (vectors(b'\x00\x00'), 'vector', '^Stored vector length'),
    # Text as long as the record's field kinds, so that the counts of the build still match.
    'kinds-as-text': ("UPDATE concept_vectors SET kinds = 'ab' WHERE code = 'C1'", 'vector', '^Stored vector length'),
    'non-finite': (vectors(struct.pack('<f', float('nan')) * 256), 'vector', '^Stored vectors contain non-finite'),
    'unknown-ordinal': (
        "UPDATE concept_vectors SET kinds = x'0909' WHERE code = 'C1'",
        'vector',
        '^Stored vectors contain an unknown field ordinal',
    ),
    'unknown-kind': ("UPDATE fields SET kind = 'bogus'", 'bm25', '^Stored fields contain an unknown field kind'),
}


def copy_of_a_store(directory: Path) -> tuple[LocalIndex, str, Path]:
    """A store opened in a copy of the directory it was built in, with the path it was built at."""
    built, active, _ = active_and_candidate(directory / 'built')
    _ = shutil.copytree(directory / 'built', directory / 'served')
    return opened(directory / 'served'), active, built.db_path


@pytest.mark.parametrize(('damage', 'mode', 'message'), SCORING_DAMAGE.values(), ids=SCORING_DAMAGE)
def test_a_scoring_error_names_the_opened_copy_not_where_the_build_was_made(
    tmp_path: Path, damage: str, mode: str, message: str
) -> None:
    store, _, built_at = copy_of_a_store(tmp_path)
    change(store.db_path, damage)

    with pytest.raises(IndexStorageError, match=message) as refused:
        _ = store.search('alpha', PROVIDER, mode=mode)

    assert_names(refused.value, store.db_path)
    assert str(built_at) not in str(refused.value)


# Each record has two vectors, at the positions 0 and 1.
BAD_POSITIONS = {'negative': -1, 'one-past': 2, 'far-past': 99, 'fraction': 0.5, 'text': 'first', 'blob': b'\x01'}


@pytest.mark.parametrize('code', ['C1', 'C3'], ids=['first-record', 'last-record'])
@pytest.mark.parametrize('position', BAD_POSITIONS.values(), ids=BAD_POSITIONS)
def test_a_field_position_outside_the_stored_vectors_is_a_storage_error(
    tmp_path: Path, position: object, code: str
) -> None:
    store, active, _ = copy_of_a_store(tmp_path)
    change(
        store.db_path,
        'UPDATE fields SET position = ? WHERE build_id = ? AND code = ? AND position = 1',  # it says 'alpha'
        position,
        active,
        code,
    )

    message = '^A stored field position does not match the vectors of its record'
    with pytest.raises(IndexStorageError, match=message) as refused:
        _ = store.search('alpha', PROVIDER)

    assert_names(refused.value, store.db_path)


def database(path: Path, *statements: str) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        for statement in statements:
            _ = db.execute(statement)


@pytest.mark.parametrize('project', [None, _project], ids=['no-projection', 'projection'])
@pytest.mark.parametrize('version', [0, 5, 6])
@pytest.mark.parametrize('table', ['theirs', 'manifests'])
def test_a_database_of_something_else_is_refused_and_left_as_it_was(
    tmp_path: Path, table: str, version: int, project: Projection | None
) -> None:
    path = tmp_path / FILE
    database(path, f'CREATE TABLE {table} (value TEXT)', f"INSERT INTO {table} VALUES ('kept')")  # noqa: S608
    database(path, f'PRAGMA user_version = {version}')
    before = path.read_bytes()

    message = '^The file is a database of something else, not an index store'
    with pytest.raises(IndexStorageError, match=message) as refused:
        _ = opened(tmp_path, project)

    assert_names(refused.value, path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    'statements', [None, ('PRAGMA journal_mode = WAL',)], ids=['empty-file', 'database-without-tables']
)
def test_a_file_that_holds_no_table_becomes_a_store(tmp_path: Path, statements: tuple[str, ...] | None) -> None:
    """The second is what a first opening leaves behind if it stops before it commits the tables."""
    path = tmp_path / FILE
    if statements is None:
        path.touch()
    else:
        database(path, *statements)
        assert path.stat().st_size > 0

    store, active, _ = active_and_candidate(tmp_path)

    assert store.verify_active(PROVIDER).build_id == active


@pytest.mark.parametrize('place', ['data-directory', 'its-parent'])
def test_a_file_in_place_of_the_data_directory_is_a_storage_error(tmp_path: Path, place: str) -> None:
    blocker = tmp_path / 'taken'
    _ = blocker.write_text('theirs')
    directory = blocker if place == 'data-directory' else blocker / 'data'

    with pytest.raises(IndexStorageError) as refused:
        _ = opened(directory)

    assert_names(refused.value, directory / FILE)
    assert isinstance(refused.value.__cause__, OSError)
    assert blocker.read_text() == 'theirs'


def test_a_data_directory_that_may_not_be_created_is_a_storage_error(tmp_path: Path) -> None:
    denied = PermissionError(13, 'Permission denied')

    # Patched, because a process that may write anywhere, such as root in CI, would not be refused.
    with patch.object(Path, 'mkdir', side_effect=denied), pytest.raises(IndexStorageError) as refused:
        _ = opened(tmp_path / 'data')

    assert_names(refused.value, tmp_path / 'data' / FILE)
    assert refused.value.__cause__ is denied


@pytest.mark.parametrize(('version', 'accepted'), [((3, 37, 2), True), ((3, 37, 1), False), ((3, 7, 17), False)])
def test_an_sqlite_older_than_the_tested_ones_is_refused_at_opening(
    tmp_path: Path, version: tuple[int, int, int], accepted: bool
) -> None:
    expected = (
        nullcontext() if accepted else pytest.raises(IndexCapabilityError, match=r'needs SQLite 3\.37\.2 or later')
    )

    with patch.object(sqlite3, 'sqlite_version_info', version), expected:
        _ = opened(tmp_path)

    assert (tmp_path / FILE).exists() is accepted
