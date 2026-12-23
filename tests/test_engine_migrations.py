"""Package-only migration and build-lock contracts from MCP 50b1bdca."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import struct
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from unittest.mock import patch

import pytest

from stores import ncit_concept
from stores import ncit_index
from stores import supplied
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.index import LocalIndex
from terminology_semantic_index.index import PageQuery
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.sources import SourceProfile
from terminology_semantic_index.storage import SCHEMA_VERSION
from terminology_semantic_index.storage import delete_build

if TYPE_CHECKING:
    from terminology_semantic_index.ncit import Concept
    from terminology_semantic_index.records import IndexManifest

FIXTURES = Path(__file__).parent / 'fixtures' / 'engine' / 'migration'
ACTIVE = 'a' * 32
BACKUP = 'b' * 32


def _legacy_file(directory: Path, version: int) -> Path:
    path = directory / 'nci_si.sqlite3'
    with closing(sqlite3.connect(path)) as db, db:
        _ = db.executescript((FIXTURES / f'schema{version}.sql').read_text(encoding='utf-8'))
    return path


def _rollback_schema_five(directory: Path) -> Path:
    path = _legacy_file(directory, 5)
    with closing(sqlite3.connect(path)) as db, closing(db.execute('PRAGMA journal_mode=DELETE')) as cursor:
        assert cursor.fetchone() == ('delete',)
    return path


def _contents(path: Path) -> tuple[object, list[str]]:
    with closing(sqlite3.connect(path)) as db:
        return db.execute('PRAGMA user_version').fetchone(), list(db.iterdump())


def test_schema_five_preserves_field_positions_packed_bytes_and_fts_rowids(tmp_path: Path) -> None:
    db_path = _legacy_file(tmp_path, 5)
    _ = ncit_index(tmp_path)
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute(
            'SELECT id, kind, position FROM fields WHERE code = ? ORDER BY position', ('C2',)
        ).fetchall() == [
            (3, 'synonym', 0),
            (7, 'name', 1),
            (12, 'definition', 2),
        ]
        vector = db.execute('SELECT kinds, vector FROM concept_vectors WHERE code = ?', ('C2',)).fetchone()
        assert vector == (b'\x01\x00\x02', struct.pack('<6f', -0.0, 0.1, 0.0, -1.0, 0.25, -1.0))
        assert db.execute(
            'SELECT rowid, code, kind FROM fts_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa WHERE text MATCH ?', ('Kinase',)
        ).fetchall() == [(3, 'C2', 'synonym')]


@pytest.mark.parametrize('mode', ['bm25', 'vector', 'hybrid'])
def test_schema_five_build_remains_searchable(tmp_path: Path, mode: str) -> None:
    _ = _legacy_file(tmp_path, 5)
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider(2)
    first = store.search('Kinase', provider, mode=mode)[0]
    assert (first.record.key, first.matched_on) == ('C2', 'synonym')


def test_schema_five_keeps_status_filter_and_rollback_target(tmp_path: Path) -> None:
    _ = _legacy_file(tmp_path, 5)
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider(2)
    assert {(item.build_id, item.release_version, item.active) for item in store.list_builds()} == {
        (ACTIVE, 'r2', True),
        (BACKUP, 'r1', False),
    }
    retired, total, manifest = store.search_page(PageQuery('Kinase', 10, 'hybrid', status='retired-test'), provider)
    assert ([hit.record.key for hit in retired], total, manifest.build_id) == (['C1'], 1, ACTIVE)
    _ = store.activate(BACKUP)
    previous = store.search('Older', provider)[0]
    assert (previous.record.key, previous.record.release) == ('C3', 'r1')


def test_migration_reports_start_before_commit_and_finish_once_after_commit(tmp_path: Path) -> None:
    path = _rollback_schema_five(tmp_path)
    events: list[tuple[str, dict[str, object], object]] = []

    def observe(name: str, details: dict[str, object]) -> None:
        with closing(sqlite3.connect(path, timeout=0)) as db:
            events.append((name, details, db.execute('PRAGMA user_version').fetchone()))

    with patch('terminology_semantic_index.index.monotonic', side_effect=[10.0, 12.5]):
        _ = ncit_index(tmp_path, on_event=observe)
    _ = ncit_index(tmp_path, on_event=observe)
    assert events == [
        ('index_migration_started', {'from_version': 5, 'to_version': SCHEMA_VERSION}, (5,)),
        (
            'index_migration_finished',
            {'from_version': 5, 'to_version': SCHEMA_VERSION, 'elapsed_seconds': 2.5},
            (SCHEMA_VERSION,),
        ),
    ]


def test_first_opener_uses_the_migration_a_second_opener_commits(tmp_path: Path) -> None:
    _ = _rollback_schema_five(tmp_path)
    connect = sqlite3.connect
    completed: list[IndexManifest | None] = []
    first_events: list[str] = []
    second_events: list[str] = []

    class InterleavedConnection(sqlite3.Connection):
        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            if sql == 'BEGIN IMMEDIATE':
                # Let the second opener finish after the first selects WAL but before it takes the write lock.
                with patch.object(sqlite3, 'connect', lambda path, **options: connect(path, timeout=0, **options)):
                    other = ncit_index(tmp_path, on_event=lambda name, _: second_events.append(name))
                    completed.append(other.get_active_manifest())
            return super().execute(sql, parameters)

    with patch.object(
        sqlite3, 'connect', lambda path, **options: connect(path, timeout=0, factory=InterleavedConnection, **options)
    ):
        store = ncit_index(tmp_path, on_event=lambda name, _: first_events.append(name))

    (active,) = completed
    assert active is not None and active.build_id == ACTIVE
    assert store.get_active_manifest() == active
    assert second_events == ['index_migration_started', 'index_migration_finished'] and first_events == []


def test_an_older_store_that_appears_while_opening_is_refused_without_a_projection(tmp_path: Path) -> None:
    # An older version of the package can create the store after this one found the directory empty.
    path = tmp_path / 'nci_si.sqlite3'
    connect = sqlite3.connect

    class InterleavedConnection(sqlite3.Connection):
        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            if sql == 'BEGIN IMMEDIATE':
                with closing(connect(path)) as older, older:
                    _ = older.executescript((FIXTURES / 'schema5.sql').read_text(encoding='utf-8'))
            return super().execute(sql, parameters)

    with (
        patch.object(
            sqlite3, 'connect', lambda path, **options: connect(path, factory=InterleavedConnection, **options)
        ),
        pytest.raises(IndexCapabilityError, match=r'has no projection to migrate it$'),
    ):
        _ = LocalIndex(tmp_path, profile=SourceProfile(path.name))

    assert ncit_index(tmp_path).get_active_manifest() is not None


def test_schema_four_preserves_raw_payloads_and_status(tmp_path: Path) -> None:
    path = _legacy_file(tmp_path, 4)
    with closing(sqlite3.connect(path)) as db:
        before = db.execute('SELECT payload FROM concepts ORDER BY release_version').fetchall()
    _ = ncit_index(tmp_path)
    with closing(sqlite3.connect(path)) as db:
        after = db.execute(
            "SELECT payload FROM concepts ORDER BY json_extract(payload, '$.release_version')"
        ).fetchall()
        assert after == before
        assert db.execute('SELECT name_key, status FROM concepts WHERE status IS NOT NULL').fetchall() == [
            ('café cell', 'Retired_Concept')
        ]


def test_schema_four_keeps_recorded_width_and_requires_rebuild_for_search(tmp_path: Path) -> None:
    path = _legacy_file(tmp_path, 4)
    store = ncit_index(tmp_path)
    assert {(m.release_version, m.embedding_dimensions, m.active, m.needs_rebuild) for m in store.list_builds()} == {
        ('r1', 768, False, True),
        ('r2', 2, True, True),
    }
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT * FROM concept_vectors').fetchall() == []
    with pytest.raises(
        IndexCapabilityError, match=r'^Rebuild this build and activate the result to enable field search$'
    ):
        _ = store.search('café cell', HashingEmbeddingProvider(2))


def test_rebuild_reads_each_multiline_migrated_payload_as_one_record(tmp_path: Path) -> None:
    _ = _legacy_file(tmp_path, 4)
    store = ncit_index(tmp_path)
    active, original = store.get_record_snapshot('C1')
    assert active is not None and original is not None
    provider = HashingEmbeddingProvider(2)

    rebuilt = store.rebuild(active.build_id, provider)
    hits, found = store.search_build(rebuilt.build_id, 'café cell', provider, mode='bm25')
    restore = type(_record('C1')).from_record
    assert [restore(hit.record) for hit in hits] == [restore(original)]
    assert found == rebuilt and not found.needs_rebuild
    assert store.get_active_manifest() == active


def test_schema_four_orphan_aborts_migration_without_losing_data(tmp_path: Path) -> None:
    path = _legacy_file(tmp_path, 4)
    with closing(sqlite3.connect(path)) as db, db:
        _ = db.execute("UPDATE concepts SET release_version = 'orphan' WHERE release_version = 'r2'")
    before = _contents(path)
    events: list[tuple[str, dict[str, object]]] = []
    with pytest.raises(
        IndexCompatibilityError, match=r'^Legacy index has records without a manifest; repair before migration$'
    ):
        _ = ncit_index(tmp_path, on_event=lambda name, details: events.append((name, details)))
    assert events == [('index_migration_started', {'from_version': 4, 'to_version': SCHEMA_VERSION})]
    assert _contents(path) == before


@pytest.mark.parametrize(
    ('vector', 'error', 'message'),
    [
        ('invalid JSON', json.JSONDecodeError, 'Expecting value'),
        ('[Infinity,0]', IndexCompatibilityError, 'An embedding contains non-finite values'),
        ('[1e39,0]', IndexCompatibilityError, 'An embedding value cannot be stored as float32'),
    ],
    ids=['malformed', 'non-finite', 'overflow'],
)
def test_schema_five_rejects_bad_vectors_without_partial_migration(
    tmp_path: Path, vector: str, error: type[Exception], message: str
) -> None:
    path = _legacy_file(tmp_path, 5)
    with closing(sqlite3.connect(path)) as db, db:
        _ = db.execute('UPDATE fields SET vector = ? WHERE id = 12', (vector,))
    before = _contents(path)
    with pytest.raises(error, match=message):
        _ = ncit_index(tmp_path)
    assert _contents(path) == before


@pytest.mark.parametrize('case', ['repartitioned', 'empty', 'unknown-width', 'invalid-manifest-width'])
def test_schema_five_refuses_field_width_mismatches_without_losing_json(tmp_path: Path, case: str) -> None:
    path = _legacy_file(tmp_path, 5)
    with closing(sqlite3.connect(path)) as db, db:
        if case == 'repartitioned':
            # The concatenated length is correct even though both field boundaries are wrong.
            _ = db.executemany('UPDATE fields SET vector = ? WHERE id = ?', [('[1]', 3), ('[2,3,4]', 7)])
        elif case == 'empty':
            _ = db.execute("UPDATE fields SET vector = '[]' WHERE id = 12")
        elif case == 'unknown-width':
            _ = db.execute("UPDATE manifests SET payload=json_remove(payload, '$.embedding_dimensions')")
            _ = db.execute("UPDATE fields SET vector = '[1]' WHERE id = 2")
        else:
            _ = db.execute("UPDATE manifests SET payload=json_set(payload, '$.embedding_dimensions', '2')")
    before = _contents(path)

    problem = (
        'manifest has invalid field vector width'
        if case == 'invalid-manifest-width'
        else 'field vector width does not match its build'
    )
    with pytest.raises(IndexCompatibilityError, match=f'^Schema-5 {problem}; repair before migration$'):
        _ = ncit_index(tmp_path)
    assert _contents(path) == before


def test_schema_five_checks_each_build_without_recording_an_unknown_width(tmp_path: Path) -> None:
    path = _legacy_file(tmp_path, 5)
    with closing(sqlite3.connect(path)) as db, db:
        _ = db.execute("UPDATE manifests SET payload=json_remove(payload, '$.embedding_dimensions')")
        _ = db.execute("UPDATE fields SET vector = '[-1,0,0]' WHERE id = 15")
    _ = ncit_index(tmp_path)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT json_type(payload, '$.embedding_dimensions') FROM manifests").fetchall() == [
            (None,),
            (None,),
        ]
        assert db.execute('SELECT vector FROM concept_vectors WHERE build_id = ?', (BACKUP,)).fetchall() == [
            (struct.pack('<3f', -1.0, 0.0, 0.0),)
        ]


def _schema_names(path: Path) -> set[tuple[str, str]]:
    """Tables and indexes, but for the full-text tables that each build has of its own."""
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute(r"SELECT type, name FROM sqlite_schema WHERE name NOT LIKE 'fts\_%' ESCAPE '\'")
        return {(kind, name.lower()) for kind, name in rows}  # SQLite names have no case


@pytest.mark.parametrize('version', [4, 5], ids=['schema4', 'schema5'])
def test_a_migrated_store_holds_the_tables_and_indexes_of_a_new_one(tmp_path: Path, version: int) -> None:
    (tmp_path / 'fresh').mkdir()
    fresh = ncit_index(tmp_path / 'fresh').db_path
    path = _legacy_file(tmp_path, version)

    _ = ncit_index(tmp_path)

    assert _schema_names(path) == _schema_names(fresh)


def test_a_legacy_store_that_never_activated_a_build_is_migrated_without_one(tmp_path: Path) -> None:
    path = _legacy_file(tmp_path, 4)
    with closing(sqlite3.connect(path)) as db, db:
        _ = db.execute('UPDATE manifests SET active = 0')

    store = ncit_index(tmp_path)

    assert {(build.release_version, build.active) for build in store.list_builds()} == {('r1', False), ('r2', False)}
    assert store.get_active_manifest() is None


def test_fields_that_score_alike_are_reported_as_the_first_kind_whatever_their_stored_order(tmp_path: Path) -> None:
    # A schema-5 store keeps the order its fields were written in: C2 has its synonym before its name.
    path = _legacy_file(tmp_path, 5)
    with closing(sqlite3.connect(path)) as db, db:
        _ = db.execute("UPDATE fields SET vector = '[1,0]' WHERE code = 'C2'")
    store = ncit_index(tmp_path)

    hits = store.search('unrelated', HashingEmbeddingProvider(2), mode='vector')

    assert {hit.record.key: hit.matched_on for hit in hits}['C2'] == 'name'


def test_newer_schema_is_refused_without_mutation(tmp_path: Path) -> None:
    path = _legacy_file(tmp_path, 5)
    with closing(sqlite3.connect(path)) as db, db:
        _ = db.execute(f'PRAGMA user_version = {SCHEMA_VERSION + 1}')
    before = _contents(path)
    with pytest.raises(IndexCompatibilityError, match=rf'newer than supported {SCHEMA_VERSION}$'):
        _ = ncit_index(tmp_path)
    assert _contents(path) == before


def _record(code: str) -> Concept:
    return ncit_concept(code, f'Record {code}', 'NCIt', 'ncit', 'r1', None, '2026-01-02T00:00:00Z', 'active_cache')


def _build_storage(store: LocalIndex, build: str) -> tuple[object, ...]:
    with closing(sqlite3.connect(store.db_path)) as db:
        row = db.execute(
            'SELECT (SELECT state FROM manifests WHERE build_id = :build), '
            '(SELECT COUNT(*) FROM concepts WHERE build_id = :build), '
            '(SELECT COUNT(*) FROM fields WHERE build_id = :build), '
            '(SELECT COUNT(*) FROM concept_vectors WHERE build_id = :build), '
            '(SELECT COUNT(*) FROM sqlite_schema WHERE name = :fts)',
            {'build': build, 'fts': f'fts_{build}'},
        ).fetchone()
    assert row is not None
    return row


def test_running_build_survives_cleanup_then_retry_removes_its_abandoned_rows(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider(2)
    live = store.upsert_records(*supplied([_record('active')]), provider)

    class CancelledError(RuntimeError):
        pass

    interrupted: list[str] = []

    def cancel_after_competing_write() -> Iterator[Concept]:
        # The next read happens after the first 64-concept transaction commits.
        yield from (_record(f'partial-{number}') for number in range(64))
        [lease] = tmp_path.glob('build-*.sqlite3')
        build = lease.stem.removeprefix('build-')
        interrupted.append(build)
        candidate = store.build(*supplied([_record('other writer')]), provider)
        assert _build_storage(store, build) == ('building', 64, 64, 64, 1)
        assert {item.build_id for item in store.list_builds()} == {live.build_id, candidate.build_id}
        raise CancelledError('interrupted input')

    with pytest.raises(CancelledError, match='interrupted input'):
        records = (item.to_record() for item in cancel_after_competing_write())
        _ = store.build(records, SourceRelease('ncit', 'r1'), provider)
    [build] = interrupted
    assert list(tmp_path.glob('build-*.sqlite3')) == []
    assert _build_storage(store, build) == ('building', 64, 64, 64, 1)
    retry = store.build(*supplied([_record('partial-0')]), provider)
    assert _build_storage(store, build) == (None, 0, 0, 0, 0)
    assert retry.concept_count == 1 and store.verify_active(provider) == live


@pytest.mark.parametrize(
    ('stored_state', 'active', 'caller_state'),
    [
        ('complete', 1, 'superseded'),
        ('complete', 0, 'superseded'),
        ('complete', 0, 'building'),
        ('building', 0, 'superseded'),
        ('superseded', 0, 'building'),
    ],
)
def test_delete_build_removes_nothing_outside_the_callers_discardable_state(
    tmp_path: Path, stored_state: str, active: int, caller_state: Literal['building', 'superseded']
) -> None:
    """Direct storage contract: no public call asks to delete a build in another state."""
    store = ncit_index(tmp_path)
    build = store.build(*supplied([_record('kept')]), HashingEmbeddingProvider(2)).build_id
    with closing(sqlite3.connect(store.db_path)) as db, db:
        _ = db.execute('UPDATE manifests SET state = ?, active = ? WHERE build_id = ?', (stored_state, active, build))
    before = _contents(store.db_path)

    with closing(sqlite3.connect(store.db_path)) as db, db:
        delete_build(db, build, state=caller_state)

    assert _contents(store.db_path) == before


def test_delete_build_keeps_an_active_build_of_a_migrated_store_whatever_its_state(tmp_path: Path) -> None:
    """A store migrated from schema 5 keeps a manifests table without the CHECK that makes this state impossible."""
    db_path = _legacy_file(tmp_path, 5)
    _ = ncit_index(tmp_path)
    with closing(sqlite3.connect(db_path)) as db, db:
        assert db.execute("UPDATE manifests SET state = 'superseded' WHERE active = 1").rowcount == 1
    before = _contents(db_path)

    with closing(sqlite3.connect(db_path)) as db, db:
        delete_build(db, ACTIVE, state='superseded')

    assert _contents(db_path) == before


@pytest.fixture
def stale_build(tmp_path: Path) -> tuple[LocalIndex, str]:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider(2)
    _ = store.upsert_records(*supplied([_record('active')]), provider)
    stale = store.build(*supplied([_record('abandoned')]), provider)
    with closing(sqlite3.connect(store.db_path)) as db, db:
        _ = db.execute("UPDATE manifests SET state = 'building' WHERE build_id = ?", (stale.build_id,))
    return store, stale.build_id


def test_unusable_stale_lease_reports_the_file_and_leaves_existing_builds(stale_build: tuple[LocalIndex, str]) -> None:
    store, stale = stale_build
    lease = store.data_dir / f'build-{stale}.sqlite3'
    lease.mkdir()
    before = _contents(store.db_path)
    with pytest.raises(IndexStorageError) as refused:
        _ = store.build(*supplied([_record('replacement')]), HashingEmbeddingProvider(2))
    assert refused.value.location == str(lease)
    assert 'unable to open database file' in str(refused.value)
    assert _contents(store.db_path) == before


def test_nonbusy_sql_failure_during_stale_cleanup_propagates_and_rolls_back(
    stale_build: tuple[LocalIndex, str],
) -> None:
    store, _stale = stale_build
    with closing(sqlite3.connect(store.db_path)) as db, db:
        # Not damage that the engine maps to a storage error: the statement itself no longer fits the schema.
        _ = db.execute('ALTER TABLE fields RENAME COLUMN build_id TO gone')
    before = _contents(store.db_path)
    with pytest.raises(sqlite3.OperationalError, match='no such column: build_id') as refused:
        _ = store.build(*supplied([_record('replacement')]), HashingEmbeddingProvider(2))
    assert refused.value.sqlite_errorcode == sqlite3.SQLITE_ERROR
    assert _contents(store.db_path) == before
    assert list(store.data_dir.glob('build-*.sqlite3')) == []


def test_cleanup_refuses_invalid_persisted_build_identifier(stale_build: tuple[LocalIndex, str]) -> None:
    store, stale = stale_build
    with closing(sqlite3.connect(store.db_path)) as db, db:
        _ = db.execute("UPDATE manifests SET build_id = 'not-hex' WHERE build_id = ?", (stale,))
    before = _contents(store.db_path)
    with pytest.raises(IndexStorageError, match=r'^Invalid stored index build identifier'):
        _ = store.build(*supplied([_record('replacement')]), HashingEmbeddingProvider(2))
    assert _contents(store.db_path) == before
    assert list(store.data_dir.glob('build-*.sqlite3')) == []


def _payloads(path: Path, build: str) -> dict[str, str]:
    with closing(sqlite3.connect(path)) as db:
        return dict(db.execute('SELECT code, payload FROM concepts WHERE build_id = ?', (build,)).fetchall())


def _indexed(path: Path, build: str) -> tuple[list[tuple[object, ...]], list[tuple[object, ...]]]:
    with closing(sqlite3.connect(path)) as db:
        return (
            db.execute(
                'SELECT code, kind, text, position FROM fields WHERE build_id = ? ORDER BY code, position', (build,)
            ).fetchall(),
            db.execute(
                'SELECT code, name_key, status FROM concepts WHERE build_id = ? ORDER BY code', (build,)
            ).fetchall(),
        )


def _concept_payloads(path: Path, build: str) -> dict[str, dict[str, object]]:
    """Parsed payloads as the NCIt concept reads them: an omitted optional key is an empty one."""
    return {code: {'evidence': {}, 'raw': {}} | json.loads(text) for code, text in _payloads(path, build).items()}


_REBUILT_SCHEMA_FIVE = {
    'r2': (
        [
            ('C1', 'name', 'Alpha', 0),
            ('C2', 'name', 'Beta', 0),
            ('C2', 'synonym', 'Kinase', 1),
            ('C2', 'definition', 'Catalysis', 2),
        ],
        [('C1', 'alpha', 'retired-test'), ('C2', 'beta', None)],
    ),
    'r1': ([('C3', 'name', 'Older', 0)], [('C3', 'older', None)]),
}
_REBUILT_SCHEMA_FOUR = {
    'r2': (
        [('C1', 'name', '  CAFE\u0301\t cell  ', 0)],
        [('C1', 'café cell', 'Retired_Concept')],
    ),
    'r1': ([('C1', 'name', 'Former record', 0)], [('C1', 'former record', None)]),
}


@pytest.mark.parametrize(
    ('version', 'expected'), [(4, _REBUILT_SCHEMA_FOUR), (5, _REBUILT_SCHEMA_FIVE)], ids=['schema4', 'schema5']
)
def test_rebuilding_a_migrated_build_keeps_its_payloads_fields_in_kind_order_and_statuses(
    tmp_path: Path, version: int, expected: dict[str, tuple[list[tuple[object, ...]], list[tuple[object, ...]]]]
) -> None:
    path = _legacy_file(tmp_path, version)
    store = ncit_index(tmp_path)
    builds = store.list_builds()
    assert {build.release_version for build in builds} == set(expected)

    for build in builds:
        rebuilt = store.rebuild(build.build_id, HashingEmbeddingProvider(2))

        assert _concept_payloads(path, rebuilt.build_id) == _concept_payloads(path, build.build_id)
        assert _indexed(path, rebuilt.build_id) == expected[build.release_version]


def test_a_rebuilt_schema_five_build_stores_the_payload_bytes_it_had(tmp_path: Path) -> None:
    path = _legacy_file(tmp_path, 5)
    store = ncit_index(tmp_path)
    stored = _payloads(path, ACTIVE)
    assert '\n' in stored['C1']  # the fixture's payloads are not in the writer's own JSON form

    rebuilt = store.rebuild(ACTIVE, HashingEmbeddingProvider(2))

    assert _payloads(path, rebuilt.build_id) == stored


def test_a_record_of_a_migrated_store_that_omits_the_optional_keys_loads_as_a_concept(tmp_path: Path) -> None:
    _ = _legacy_file(tmp_path, 5)
    _, record = ncit_index(tmp_path).get_record_snapshot('C1')
    assert record is not None and 'evidence' not in record.payload

    restored = type(_record('C1')).from_record(record)

    assert (restored.code, restored.evidence, restored.raw) == ('C1', {}, {'conceptStatus': 'retired-test'})
