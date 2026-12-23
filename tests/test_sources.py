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
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.storage import require_migratable

if TYPE_CHECKING:
    from terminology_semantic_index.sources import SourceProfile

FIXTURES = Path(__file__).parent / 'fixtures' / 'engine'
SOURCE = 'ncit'
RELEASE = 'r1'
SUPPLIED = SourceRelease(SOURCE, RELEASE)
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


def record(
    code: str = 'C1',
    *,
    raw: dict[str, object] | None = None,
    evidence: dict[str, object] | None = None,
    fields: tuple[tuple[str, str], ...] = (('name', 'alpha'),),
) -> SourceRecord:
    return SourceRecord(
        key=code, fields=fields, payload={'preferred_name': 'alpha', 'raw': raw or {}, 'evidence': evidence or {}}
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


@pytest.mark.parametrize('file_name', ['store.sqlite3', '..store', 'a store.db', 'X.sqlite3'])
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
    directory = tmp_path / 'not' / 'yet'  # the data directory and its parent are created
    store = opened(directory)
    built = store.build([record()], SUPPLIED, HashingEmbeddingProvider())
    assert store.db_path == directory / 'store.sqlite3'
    assert built.index_path == str(store.db_path)
    assert [path.name for path in directory.iterdir()] == ['store.sqlite3']


@pytest.mark.parametrize(
    ('fields', 'message'),
    [
        ((('name', 'alpha'), ('label', 'beta')), '^Indexed field kinds must be one of: name, synonym, definition$'),
        ((('name', 'alpha'), ('name', 'beta')), '^A record can have only one indexed name$'),
    ],
    ids=['unknown-kind', 'two-names'],
)
def test_supplied_fields_that_break_the_kind_rules_are_refused(
    tmp_path: Path, fields: tuple[tuple[str, str], ...], message: str
) -> None:
    store = opened(tmp_path)
    with pytest.raises(IndexBuildError, match=message):
        _ = store.build([record(fields=fields)], SUPPLIED, HashingEmbeddingProvider())
    assert store.list_builds() == []


@pytest.mark.parametrize('step', [1, -1], ids=['name-first', 'name-last'])
def test_identical_supplied_text_is_indexed_once_under_the_first_kind(tmp_path: Path, step: int) -> None:
    fields = (
        ('name', 'shared by all'),
        ('synonym', 'shared by all'),
        ('synonym', 'shared by two'),
        ('definition', 'shared by all'),
        ('definition', 'shared by two'),
        ('definition', 'its own'),
        ('synonym', ' \t\n'),
        ('definition', ''),
    )
    store = opened(tmp_path)

    built = store.build([record(fields=fields[::step])], SUPPLIED, HashingEmbeddingProvider())

    assert sorted(rows(store, 'SELECT kind, text FROM fields WHERE build_id = ?', built.build_id)) == [
        ('definition', 'its own'),
        ('name', 'shared by all'),
        ('synonym', 'shared by two'),
    ]


def test_a_record_without_a_name_is_not_an_exact_name_match(tmp_path: Path) -> None:
    store = opened(tmp_path)
    records = [record('C1', fields=(('synonym', 'beta'),)), record('C2', fields=(('name', 'beta'),))]
    built = store.build(records, SUPPLIED, HashingEmbeddingProvider())
    hits, _ = store.search_build(built.build_id, 'beta', HashingEmbeddingProvider(), mode='bm25')
    assert [(hit.record.key, hit.matched_on) for hit in hits] == [('C2', 'name'), ('C1', 'synonym')]
    names = rows(store, 'SELECT code, name_key FROM concepts WHERE build_id = ? ORDER BY code', built.build_id)
    assert names == [('C1', ''), ('C2', 'beta')]


def marked_for_rebuild(directory: Path) -> str:
    """The id of a build whose manifest says its fields and status must come from the projection again."""
    build = opened(directory).build([record()], SUPPLIED, HashingEmbeddingProvider()).build_id
    with closing(sqlite3.connect(directory / 'store.sqlite3')) as db, db:
        _ = db.execute("UPDATE manifests SET payload = json_set(payload, '$.needs_rebuild', json('true'))")
    return build


def test_a_projection_that_names_another_record_is_refused(tmp_path: Path) -> None:
    def project(payload: Mapping[str, object]) -> SourceRecord:
        return SourceRecord(key=f'{payload["code"]}x', fields=(('name', 'alpha'),))

    build = marked_for_rebuild(tmp_path)
    store = opened(tmp_path, project=project)
    before = store.list_builds()
    with pytest.raises(IndexBuildError, match=r'^The projection of record C1 names another key$'):
        _ = store.rebuild(build, HashingEmbeddingProvider())
    assert store.list_builds() == before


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


def test_a_failing_projection_names_the_record_of_a_rebuild(tmp_path: Path) -> None:
    build = marked_for_rebuild(tmp_path)
    store = opened(tmp_path, project=broken_projection)
    before = store.list_builds()
    with pytest.raises(KeyError, match='missing') as failed:
        _ = store.rebuild(build, HashingEmbeddingProvider())
    assert failed.value.__notes__ == ['The projection failed on record C1']
    assert store.list_builds() == before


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
    unstorable = replace(record(), status=cast('str', cast('object', ['a', 'b'])))
    with pytest.raises(sqlite3.ProgrammingError, match=r'type .list. is not supported'):
        _ = store.build([unstorable], SUPPLIED, HashingEmbeddingProvider())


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
    _ = store.upsert_records([record(code)], SUPPLIED, HashingEmbeddingProvider())
    assert [hit.record.key for hit in store.search('alpha', HashingEmbeddingProvider())] == [code]
    _, found = store.get_record_snapshot(code)
    assert found is not None
    assert (found.key, found.payload['code']) == (code, code)


def test_handles_under_different_profiles_do_not_share_an_identity_verdict(tmp_path: Path) -> None:
    lenient = opened(tmp_path)
    built = lenient.build([deep_record(vocabulary='another')], SUPPLIED, HashingEmbeddingProvider())
    assert lenient.search_build(built.build_id, 'alpha', HashingEmbeddingProvider())[1] == built

    require_refused(opened(tmp_path, identity_paths=DEEP_PATHS), built.build_id)
    assert lenient.search_build(built.build_id, 'alpha', HashingEmbeddingProvider())[1] == built


DEEP_PATHS = ((('raw', 'origin', 'vocabulary'), 'source'), (('evidence', 'pinned'), 'version'))


def deep_record(vocabulary: object = SOURCE, pinned: object = RELEASE) -> SourceRecord:
    origin = {} if vocabulary is _ABSENT else {'vocabulary': vocabulary}
    evidence = {} if pinned is _ABSENT else {'pinned': pinned}
    return record(raw={'origin': origin}, evidence=evidence)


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
    provider = HashingEmbeddingProvider()
    # A good record of the same batch comes first: nothing of the batch may be embedded.
    batch = [record('C0'), deep_record(**values)]
    with patch.object(provider, 'embed', wraps=provider.embed) as embed:
        with pytest.raises(IndexBuildError, match='another source or version at an identity path'):
            _ = store.build(batch, SUPPLIED, provider)
        embed.assert_not_called()
    assert store.list_builds() == []


def require_served(store: LocalIndex, build: str) -> None:
    """The stored checks of a candidate's search, its activation and its rebuild all pass."""
    provider = HashingEmbeddingProvider()
    hits, _ = store.search_build(build, 'alpha', provider)
    assert [hit.record.key for hit in hits] == ['C1']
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
    built = store.build([deep_record(_ABSENT, _ABSENT)], SUPPLIED, HashingEmbeddingProvider())
    require_served(store, built.build_id)


@pytest.mark.parametrize('values', CONFLICTS, ids=CONFLICT_IDS)
def test_a_stored_value_at_an_identity_path_that_differs_is_refused(tmp_path: Path, values: dict[str, object]) -> None:
    store = opened(tmp_path, identity_paths=DEEP_PATHS)
    built = store.build([deep_record()], SUPPLIED, HashingEmbeddingProvider())

    def conflict(payload: dict[str, Any]) -> None:
        stored = deep_record(**values).payload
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
    built = store.build([deep_record()], SUPPLIED, HashingEmbeddingProvider())
    with closing(sqlite3.connect(store.db_path)) as db, db:
        changed = db.execute(
            'UPDATE concepts SET payload = replace(payload, ?, ?) WHERE instr(payload, ?)', (once, repeated, once)
        )
        assert changed.rowcount == 1

    require_refused(store, built.build_id)


@pytest.mark.parametrize(
    'key',
    ['a.b', "x') OR 1=1 --", '$[0]', 'X'],
    ids=['dots', 'sql-text', 'path-syntax', 'letter'],
)
def test_an_identity_path_key_is_only_ever_a_key(tmp_path: Path, key: str) -> None:
    store = opened(tmp_path, identity_paths=((('raw', key), 'source'),))
    # What the key would name if it were read as path syntax holds another value, and is not looked at.
    supplied = record(raw={key: SOURCE, 'a': {'b': 'another'}})
    built = store.build([supplied], SUPPLIED, HashingEmbeddingProvider())
    require_served(store, built.build_id)
    with pytest.raises(IndexBuildError, match='another source or version at an identity path'):
        _ = store.build([record(raw={key: 'another'})], SUPPLIED, HashingEmbeddingProvider())

    corrupt = store.build([supplied], SUPPLIED, HashingEmbeddingProvider())
    rewrite_stored(store, corrupt.build_id, lambda payload: payload['raw'].update({key: 'another'}))

    require_refused(store, corrupt.build_id)


def test_a_profile_without_identity_paths_accepts_conflicting_raw_values(tmp_path: Path) -> None:
    store = opened(tmp_path)
    supplied = record(raw={'terminology': 'another', 'version': None})
    built = store.build([supplied], SUPPLIED, HashingEmbeddingProvider())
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
    built = opened(tmp_path).upsert_records([record()], SUPPLIED, HashingEmbeddingProvider())
    store = LocalIndex(tmp_path, profile=source_profile())
    [hit] = store.search('alpha', HashingEmbeddingProvider())
    assert (hit.record.key, store.get_active_manifest()) == ('C1', built)
