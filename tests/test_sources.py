"""The source profile: the store's file, the identity paths and the projection, through ``LocalIndex``.

Each test imports ``sources`` through ``source_profile``, so that a missing module fails that test and not the
collection of the file.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from contextlib import closing
from dataclasses import FrozenInstanceError
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import patch

import pytest

from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.errors import IndexBuildError
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexIdentityError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.index import LocalIndex
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.records import Concept
from terminology_semantic_index.records import IndexManifest
from terminology_semantic_index.storage import require_migratable

if TYPE_CHECKING:
    from terminology_semantic_index.sources import SourceProfile

FIXTURES = Path(__file__).parent / 'fixtures' / 'engine'
SOURCE = 'ncit'
RELEASE = 'r1'
_ABSENT = object()

type Projection = Callable[[Mapping[str, object]], SourceRecord]


def source_profile(
    file_name: str = 'store.sqlite3',
    identity_paths: Any = (),
    project: Projection | None = None,
) -> SourceProfile:
    from terminology_semantic_index.sources import SourceProfile

    return SourceProfile(file_name, identity_paths=identity_paths, project=project)


def projection(fields_key: str = 'fields', status_key: str = 'state') -> Projection:
    """A projection that reads its (kind, text) pairs and status from the record's raw values."""

    def project(payload: Mapping[str, object]) -> SourceRecord:
        raw = cast('dict[str, Any]', payload['raw'])
        pairs = raw.get(fields_key, [['name', payload['preferred_name']]])
        return SourceRecord(
            key=str(payload['code']),
            fields=tuple((kind, text) for kind, text in pairs),
            status=raw.get(status_key),
        )

    return project


def opened(directory: Path, *, identity_paths: Any = (), project: Projection | None = None) -> LocalIndex:
    profile = source_profile(identity_paths=identity_paths, project=project or projection())
    return LocalIndex(directory, profile=profile)


def concept(code: str = 'C1', *, raw: dict[str, object] | None = None, evidence: Any = None) -> Concept:
    return Concept(
        code,
        'alpha',
        'Vocabulary',
        SOURCE,
        RELEASE,
        None,
        '2026-01-02T00:00:00Z',
        'active_cache',
        evidence=evidence or {},
        raw=raw or {},
    )


def rows(store: LocalIndex, sql: str, build: str) -> list[tuple[object, ...]]:
    with closing(sqlite3.connect(store.db_path)) as db:
        return db.execute(sql, (build,)).fetchall()


def rewrite_stored(store: LocalIndex, build: str, change: Callable[[dict[str, Any]], None]) -> None:
    with closing(sqlite3.connect(store.db_path)) as db, db:
        [(text,)] = db.execute('SELECT payload FROM concepts WHERE build_id = ?', (build,)).fetchall()
        payload = json.loads(text)
        change(payload)
        _ = db.execute('UPDATE concepts SET payload = ? WHERE build_id = ?', (json.dumps(payload), build))


@pytest.mark.parametrize(
    'file_name', ['', '   ', '.', '..', 'a/b', '../store.db', '/store.db', 'store/', 'a\\b', 'a\0b']
)
def test_a_profile_file_name_that_is_not_a_plain_name_is_refused(file_name: str) -> None:
    from terminology_semantic_index.sources import SourceProfile

    with pytest.raises(ValueError, match=r'^A source profile needs a plain file name, without a directory$'):
        _ = SourceProfile(file_name)


@pytest.mark.parametrize(
    'entry',
    [
        ((), 'source'),
        (('',), 'source'),
        (('raw', ''), 'version'),
        (('raw', 1), 'source'),
        ('raw.version', 'version'),
        (['raw', 'version'], 'version'),
        (('raw', 'version'), 'release'),
        (('raw', 'version'),),
        # SQLite releases differ on escapes in a path, so a key that needs one could go unchecked.
        (('raw', 'say "hi"'), 'source'),
        (('raw', 'back\\slash'), 'source'),
        (('raw', 'line\nbreak'), 'source'),
        (('raw', 'é'), 'source'),
    ],
    ids=[
        'empty-path',
        'empty-key',
        'empty-nested-key',
        'non-text-key',
        'text-as-path',
        'list-as-path',
        'unknown-name',
        'no-name',
        'double-quotes',
        'backslash',
        'control-character',
        'non-ascii',
    ],
)
def test_malformed_identity_paths_are_refused_at_construction(entry: object) -> None:
    from terminology_semantic_index.sources import SourceProfile

    valid = (('raw', 'terminology'), 'source')
    message = (
        '^Identity paths must be pairs of a tuple of keys and "source" or "version"; '
        'a key is nonempty printable ASCII text without quotation marks or backslashes$'
    )
    with pytest.raises(ValueError, match=message):
        _ = SourceProfile('store.db', identity_paths=cast('Any', (valid, entry)))


@pytest.mark.parametrize('file_name', ['store.sqlite3', '..store', 'a store.db'])
def test_a_plain_file_name_is_accepted_and_the_profile_cannot_be_changed(file_name: str) -> None:
    profile = source_profile(file_name, identity_paths=((('raw', 'a.b'), 'version'),))
    assert profile.file_name == file_name
    with pytest.raises(FrozenInstanceError):
        setattr(profile, 'file_name', '../elsewhere')  # noqa: B010


def test_opening_a_store_without_a_profile_is_a_type_error_that_creates_no_file(tmp_path: Path) -> None:
    unprofiled = cast('Callable[[Path], object]', LocalIndex)
    with pytest.raises(TypeError):
        _ = unprofiled(tmp_path / 'data')
    assert [path for path in tmp_path.rglob('*') if path.is_file()] == []


def test_the_store_is_the_profile_file_in_the_data_directory(tmp_path: Path) -> None:
    store = opened(tmp_path)
    built = store.build([concept()], None, HashingEmbeddingProvider())
    assert store.db_path == tmp_path / 'store.sqlite3'
    assert built.index_path == str(store.db_path)
    assert [path.name for path in tmp_path.iterdir()] == ['store.sqlite3']


def written_by(operation: str, directory: Path, records: list[Concept], project: Projection) -> IndexManifest:
    """Write ``records`` under ``project``; a sample update and a rebuild start from rows of another projection."""
    provider = HashingEmbeddingProvider()
    store = opened(directory, project=project)
    if operation == 'build':
        return store.build(records, None, provider)
    if operation == 'upsert_concepts':
        _ = opened(directory).upsert_concepts(records[:1], None, provider)
        return store.upsert_concepts(records[1:], None, provider)
    old = opened(directory).build(records, None, provider)
    return store.rebuild(old.build_id, provider)


@pytest.mark.parametrize('operation', ['build', 'upsert_concepts', 'rebuild'])
def test_every_build_takes_its_fields_and_status_from_the_projection(tmp_path: Path, operation: str) -> None:
    raw: dict[str, object] = {
        'fields': [['name', 'old name']],
        'state': 'old',
        'conceptStatus': 'ignored',
        'other': [['name', 'new name'], ['synonym', 'new synonym']],
    }
    records = [concept('C1', raw=raw | {'new_state': 'gone'}), concept('C2', raw=raw)]
    seen: list[Mapping[str, object]] = []
    project = projection('other', 'new_state')

    def observed(payload: Mapping[str, object]) -> SourceRecord:
        seen.append(payload)
        return project(payload)

    built = written_by(operation, tmp_path, records, observed)

    store = opened(tmp_path)
    assert rows(
        store, 'SELECT code, kind, text FROM fields WHERE build_id = ? ORDER BY code, position', built.build_id
    ) == [
        ('C1', 'name', 'new name'),
        ('C1', 'synonym', 'new synonym'),
        ('C2', 'name', 'new name'),
        ('C2', 'synonym', 'new synonym'),
    ]
    assert rows(store, 'SELECT code, status FROM concepts WHERE build_id = ? ORDER BY code', built.build_id) == [
        ('C1', 'gone'),
        ('C2', None),
    ]
    assert all(record.to_stored() in seen for record in records)


@pytest.mark.parametrize('operation', ['build', 'upsert_concepts', 'rebuild'])
def test_a_build_without_a_projection_is_refused_before_embedding(tmp_path: Path, operation: str) -> None:
    provider = HashingEmbeddingProvider()
    old = opened(tmp_path).upsert_concepts([concept()], None, provider)
    store = LocalIndex(tmp_path, profile=source_profile())
    calls: dict[str, Callable[[], IndexManifest]] = {
        'build': lambda: store.build([concept()], None, provider),
        'upsert_concepts': lambda: store.upsert_concepts([concept('C2')], None, provider),
        'rebuild': lambda: store.rebuild(old.build_id, provider),
    }

    with patch.object(provider, 'embed', wraps=provider.embed) as embed:
        with pytest.raises(IndexBuildError) as refused:
            _ = calls[operation]()
        embed.assert_not_called()

    assert 'no indexable text' not in str(refused.value)  # the record has text; the profile has no projection
    assert store.list_builds() == [old]


@pytest.mark.parametrize(
    ('fields', 'message'),
    [
        ([['name', 'alpha'], ['label', 'beta']], '^Indexed field kinds must be one of: name, synonym, definition$'),
        ([['name', 'alpha'], ['name', 'beta']], '^A record can have only one indexed name$'),
    ],
    ids=['unknown-kind', 'two-names'],
)
def test_projected_fields_that_break_the_kind_rules_are_refused(
    tmp_path: Path, fields: list[list[str]], message: str
) -> None:
    store = opened(tmp_path)
    with pytest.raises(IndexBuildError, match=message):
        _ = store.build([concept(raw={'fields': fields})], None, HashingEmbeddingProvider())
    assert store.list_builds() == []


@pytest.mark.parametrize('step', [1, -1], ids=['name-first', 'name-last'])
def test_identical_projected_text_is_indexed_once_under_the_first_kind(tmp_path: Path, step: int) -> None:
    fields = [
        ['name', 'shared by all'],
        ['synonym', 'shared by all'],
        ['synonym', 'shared by two'],
        ['definition', 'shared by all'],
        ['definition', 'shared by two'],
        ['definition', 'its own'],
        ['synonym', ' \t\n'],
        ['definition', ''],
    ]
    store = opened(tmp_path)

    built = store.build([concept(raw={'fields': fields[::step]})], None, HashingEmbeddingProvider())

    assert sorted(rows(store, 'SELECT kind, text FROM fields WHERE build_id = ?', built.build_id)) == [
        ('definition', 'its own'),
        ('name', 'shared by all'),
        ('synonym', 'shared by two'),
    ]


def test_a_record_without_a_name_is_not_an_exact_name_match(tmp_path: Path) -> None:
    store = opened(tmp_path)
    records = [concept('C1', raw={'fields': [['synonym', 'beta']]}), concept('C2', raw={'fields': [['name', 'beta']]})]
    built = store.build(records, None, HashingEmbeddingProvider())
    hits, _ = store.search_build(built.build_id, 'beta', HashingEmbeddingProvider(), mode='bm25')
    assert [(hit.concept.code, hit.matched_on) for hit in hits] == [('C2', 'name'), ('C1', 'synonym')]
    names = rows(store, 'SELECT code, name_key FROM concepts WHERE build_id = ? ORDER BY code', built.build_id)
    assert names == [('C1', ''), ('C2', 'beta')]


def test_a_projection_that_names_another_record_is_refused(tmp_path: Path) -> None:
    def project(payload: Mapping[str, object]) -> SourceRecord:
        return SourceRecord(key=f'{payload["code"]}x', fields=(('name', 'alpha'),))

    store = opened(tmp_path, project=project)
    with pytest.raises(IndexBuildError, match=r'^The projection of record C1 names another key$'):
        _ = store.build([concept()], None, HashingEmbeddingProvider())
    assert store.list_builds() == []


def test_a_projection_cannot_change_what_is_stored(tmp_path: Path) -> None:
    def project(payload: Mapping[str, object]) -> SourceRecord:
        record = projection()(payload)
        cast('dict[str, object]', payload).clear()
        return record

    supplied = concept(raw={'state': 'kept'})
    store = opened(tmp_path, project=project)
    built = store.upsert_concepts([supplied], None, HashingEmbeddingProvider())
    assert store.get_concept_snapshot('C1') == (built, supplied)


def test_a_projection_cannot_hide_a_record_of_another_release(tmp_path: Path) -> None:
    def project(payload: Mapping[str, object]) -> SourceRecord:
        cast('dict[str, object]', payload)['release_version'] = RELEASE
        return projection()(payload)

    store = opened(tmp_path, project=project)
    records = [concept(), replace(concept('C2'), release_version='another')]
    with pytest.raises(IndexBuildError, match='Cannot mix concept release versions'):
        _ = store.build(records, None, HashingEmbeddingProvider())
    assert store.list_builds() == []


@pytest.mark.parametrize('version', [4, 5], ids=['schema4', 'schema5'])
def test_a_migration_refuses_a_projection_that_names_another_record(tmp_path: Path, version: int) -> None:
    path = legacy_store(tmp_path, version)
    with closing(sqlite3.connect(path)) as db:
        before = list(db.iterdump())
    project: Projection = lambda payload: SourceRecord(key=f'{payload["code"]}x', fields=())  # noqa: E731
    with pytest.raises(IndexBuildError, match=r'^The projection of record C\d+ names another key$'):
        _ = LocalIndex(tmp_path, profile=source_profile('nci_si.sqlite3', project=project))
    with closing(sqlite3.connect(path)) as db:
        assert list(db.iterdump()) == before


def broken_projection(payload: Mapping[str, object]) -> SourceRecord:
    raise KeyError('missing')


def test_a_failing_projection_names_the_record_of_a_build(tmp_path: Path) -> None:
    store = opened(tmp_path, project=broken_projection)
    with pytest.raises(KeyError, match='missing') as failed:
        _ = store.build([concept()], None, HashingEmbeddingProvider())
    assert failed.value.__notes__ == ['The projection failed on record C1']
    assert store.list_builds() == []


@pytest.mark.parametrize('version', [4, 5], ids=['schema4', 'schema5'])
def test_a_failing_projection_names_the_record_of_a_migration_and_keeps_the_store(tmp_path: Path, version: int) -> None:
    path = legacy_store(tmp_path, version)
    with closing(sqlite3.connect(path)) as db:
        before = list(db.iterdump())
    with pytest.raises(KeyError, match='missing') as failed:
        _ = LocalIndex(tmp_path, profile=source_profile('nci_si.sqlite3', project=broken_projection))
    assert len(failed.value.__notes__) == 1
    assert failed.value.__notes__[0].startswith('The projection failed on record C')
    with closing(sqlite3.connect(path)) as db:
        assert list(db.iterdump()) == before


def test_a_status_that_cannot_be_stored_raises_the_database_error(tmp_path: Path) -> None:
    store = opened(tmp_path)
    with pytest.raises(sqlite3.ProgrammingError, match=r'type .list. is not supported'):
        _ = store.build([concept(raw={'state': ['a', 'b']})], None, HashingEmbeddingProvider())


def test_a_store_created_while_it_is_opened_without_a_projection_is_not_called_older(tmp_path: Path) -> None:
    def created_meanwhile(conn: sqlite3.Connection, project: Projection | None) -> None:
        with patch('terminology_semantic_index.index.require_migratable', require_migratable):
            _ = opened(tmp_path)
        require_migratable(conn, project)

    with patch('terminology_semantic_index.index.require_migratable', created_meanwhile):
        store = LocalIndex(tmp_path, profile=source_profile())
    assert store.get_active_manifest() is None


@pytest.mark.parametrize('code', ['UBERON:0001460', '8140/3', '2002:1.0', "x' OR 1=1 --"])
def test_a_record_key_is_free_text(tmp_path: Path, code: str) -> None:
    store = opened(tmp_path)
    _ = store.upsert_concepts([concept(code)], None, HashingEmbeddingProvider())
    assert [hit.concept.code for hit in store.search('alpha', HashingEmbeddingProvider())] == [code]
    _, found = store.get_concept_snapshot(code)
    assert found == concept(code)


def test_handles_under_different_profiles_do_not_share_an_identity_verdict(tmp_path: Path) -> None:
    lenient = opened(tmp_path)
    built = lenient.build([deep_concept(vocabulary='another')], None, HashingEmbeddingProvider())
    assert lenient.search_build(built.build_id, 'alpha', HashingEmbeddingProvider())[1] == built

    require_refused(opened(tmp_path, identity_paths=DEEP_PATHS), built.build_id)
    assert lenient.search_build(built.build_id, 'alpha', HashingEmbeddingProvider())[1] == built


DEEP_PATHS = ((('raw', 'origin', 'vocabulary'), 'source'), (('evidence', 'pinned'), 'version'))


def deep_concept(vocabulary: object = SOURCE, pinned: object = RELEASE) -> Concept:
    origin = {} if vocabulary is _ABSENT else {'vocabulary': vocabulary}
    evidence = {} if pinned is _ABSENT else {'pinned': pinned}
    return concept(raw={'origin': origin}, evidence=evidence)


CONFLICTS = [
    {'vocabulary': None},
    {'vocabulary': RELEASE},
    {'pinned': None},
    {'pinned': SOURCE},
    {'pinned': [RELEASE]},
]
CONFLICT_IDS = ['null-source', 'other-source', 'null-version', 'other-version', 'list-version']


@pytest.mark.parametrize('values', CONFLICTS, ids=CONFLICT_IDS)
def test_a_build_refuses_a_value_at_an_identity_path_that_differs(tmp_path: Path, values: dict[str, object]) -> None:
    store = opened(tmp_path, identity_paths=DEEP_PATHS)
    with pytest.raises(IndexBuildError, match='conflicting raw identity'):
        _ = store.build([deep_concept(**values)], None, HashingEmbeddingProvider())
    assert store.list_builds() == []


def require_served(store: LocalIndex, build: str) -> None:
    """The stored checks of a candidate's search, its activation and its rebuild all pass."""
    provider = HashingEmbeddingProvider()
    hits, _ = store.search_build(build, 'alpha', provider)
    assert [hit.concept.code for hit in hits] == ['C1']
    assert store.activate(build).active
    assert store.rebuild(build, provider).concept_count == 1


def require_refused(store: LocalIndex, build: str) -> None:
    provider = HashingEmbeddingProvider()
    with pytest.raises(IndexIdentityError, match='stored records that do not match'):
        _ = store.search_build(build, 'alpha', provider)
    with pytest.raises(IndexStateError, match='stored records that do not match'):
        _ = store.activate(build)
    with pytest.raises(IndexStateError, match='stored records that do not match'):
        _ = store.rebuild(build, provider)


def test_a_record_that_omits_the_identity_keys_is_built_and_served(tmp_path: Path) -> None:
    store = opened(tmp_path, identity_paths=DEEP_PATHS)
    built = store.build([deep_concept(_ABSENT, _ABSENT)], None, HashingEmbeddingProvider())
    require_served(store, built.build_id)


@pytest.mark.parametrize('values', CONFLICTS, ids=CONFLICT_IDS)
def test_a_stored_value_at_an_identity_path_that_differs_is_refused(tmp_path: Path, values: dict[str, object]) -> None:
    store = opened(tmp_path, identity_paths=DEEP_PATHS)
    built = store.build([deep_concept()], None, HashingEmbeddingProvider())

    def conflict(payload: dict[str, Any]) -> None:
        stored = deep_concept(**values).to_stored()
        payload['raw'], payload['evidence'] = stored['raw'], stored['evidence']

    rewrite_stored(store, built.build_id, conflict)

    require_refused(store, built.build_id)


@pytest.mark.parametrize(
    ('once', 'repeated'),
    [
        ('"vocabulary": "ncit"', '"vocabulary": "ncit", "vocabulary": "another"'),
        ('"origin": {"vocabulary": "ncit"}', '"origin": {"vocabulary": "ncit"}, "origin": {"vocabulary": "another"}'),
        ('"raw": {', '"raw": {"origin": {"vocabulary": "ncit"}}, "raw": {'),
        ('"pinned": "r1"', '"pinned": "r1", "pinned": "r1"'),
    ],
    ids=['last-key', 'inner-object', 'outer-object', 'equal-values'],
)
def test_a_stored_record_that_repeats_a_key_of_an_identity_path_is_refused(
    tmp_path: Path, once: str, repeated: str
) -> None:
    """SQLite reads the first of two equal keys and Python the last, so a match on one says nothing about the other."""
    store = opened(tmp_path, identity_paths=DEEP_PATHS)
    built = store.build([deep_concept()], None, HashingEmbeddingProvider())
    with closing(sqlite3.connect(store.db_path)) as db, db:
        changed = db.execute(
            'UPDATE concepts SET payload = replace(payload, ?, ?) WHERE instr(payload, ?)', (once, repeated, once)
        )
        assert changed.rowcount == 1

    require_refused(store, built.build_id)


@pytest.mark.parametrize(
    'key',
    ['a.b', "x') OR 1=1 --", '$[0]'],
    ids=['dots', 'sql-text', 'path-syntax'],
)
def test_an_identity_path_key_is_only_ever_a_key(tmp_path: Path, key: str) -> None:
    store = opened(tmp_path, identity_paths=((('raw', key), 'source'),))
    # What the key would name if it were read as path syntax holds another value, and is not looked at.
    record = concept(raw={key: SOURCE, 'a': {'b': 'another'}})
    built = store.build([record], None, HashingEmbeddingProvider())
    require_served(store, built.build_id)
    with pytest.raises(IndexBuildError, match='conflicting raw identity'):
        _ = store.build([concept(raw={key: 'another'})], None, HashingEmbeddingProvider())

    corrupt = store.build([record], None, HashingEmbeddingProvider())
    rewrite_stored(store, corrupt.build_id, lambda payload: payload['raw'].update({key: 'another'}))

    require_refused(store, corrupt.build_id)


def test_a_profile_without_identity_paths_accepts_conflicting_raw_values(tmp_path: Path) -> None:
    store = opened(tmp_path)
    record = concept(raw={'terminology': 'another', 'version': None})
    built = store.build([record], None, HashingEmbeddingProvider())
    require_served(store, built.build_id)


def legacy_store(directory: Path, version: int) -> Path:
    """A schema-4 or schema-5 fixture; 0 is the schema-4 layout of a file that records no version."""
    path = directory / 'nci_si.sqlite3'
    script = (FIXTURES / 'migration' / f'schema{version or 4}.sql').read_text(encoding='utf-8')
    with closing(sqlite3.connect(path)) as db, db:
        _ = db.executescript(script)
        if not version:
            _ = db.execute('PRAGMA user_version = 0')
    return path


@pytest.mark.parametrize('version', [0, 4, 5], ids=['unversioned', 'schema4', 'schema5'])
def test_an_older_store_is_not_opened_without_a_projection_and_stays_as_it_was(tmp_path: Path, version: int) -> None:
    path = legacy_store(tmp_path, version)
    before = path.read_bytes()
    profile = source_profile('nci_si.sqlite3')

    message = '^This store has an older schema, and the source profile has no projection to migrate it$'
    with pytest.raises(IndexCapabilityError, match=message):
        _ = LocalIndex(tmp_path, profile=profile)

    assert path.read_bytes() == before
    assert [entry.name for entry in tmp_path.iterdir()] == ['nci_si.sqlite3']


def test_a_migration_stores_the_projected_status_of_every_record(tmp_path: Path) -> None:
    path = legacy_store(tmp_path, 5)
    with closing(sqlite3.connect(path)) as db, db:
        [(build, columns)] = db.execute(
            "SELECT build_id, (SELECT group_concat(name) FROM pragma_table_info('concepts')) FROM manifests LIMIT 1"
        ).fetchall()
        assert columns == 'build_id,code,payload,name_key'
        _ = db.executemany(
            'INSERT INTO concepts VALUES (?, ?, ?, ?)', [(build, f'X{number}', '{}', 'x') for number in range(2500)]
        )
        payload = json.dumps({'preferred_name': 'x', 'raw': {'state': 'kept'}})
        _ = db.execute("UPDATE concepts SET payload = json_set(?, '$.code', code)", (payload,))

    _ = LocalIndex(tmp_path, profile=source_profile('nci_si.sqlite3', project=projection()))

    with closing(sqlite3.connect(path)) as db:
        statuses = db.execute('SELECT status, count(*) > 2500 FROM concepts GROUP BY status').fetchall()
    assert statuses == [('kept', 1)]


def test_a_current_store_is_opened_and_searched_without_a_projection(tmp_path: Path) -> None:
    built = opened(tmp_path).upsert_concepts([concept()], None, HashingEmbeddingProvider())
    store = LocalIndex(tmp_path, profile=source_profile())
    [hit] = store.search('alpha', HashingEmbeddingProvider())
    assert (hit.concept.code, store.get_active_manifest()) == ('C1', built)
