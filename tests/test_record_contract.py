"""The record contract of ``LocalIndex``: what it takes, what it stores and what it gives back, for any source.

Tests that rebuild or read an existing store start from the recorded schema-6 fixture, so that they need no build of
the version under test.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from copy import deepcopy
from dataclasses import FrozenInstanceError
import gzip
import json
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any
from typing import cast
from unittest.mock import patch

import pytest

from terminology_semantic_index import records as records_module
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.errors import IndexBuildError
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.index import LocalIndex
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.sources import Projection
from terminology_semantic_index.sources import SourceProfile

FIXTURE = Path(__file__).parent / 'fixtures' / 'engine' / 'schema6.sqlite3.gz'
SOURCE = 'reference-source'
RELEASE = SourceRelease(SOURCE, 'release/a', '2026-01-02')
FIXTURE_BUILD = 'ad07ae34e30d46c1ad6be695d0c46141'
OPERATIONS = ['build', 'upsert_records']


def refuse_projection(payload: Mapping[str, object]) -> SourceRecord:
    raise AssertionError('the projection was called')


def opened(directory: Path, project: Projection | None = None) -> LocalIndex:
    return LocalIndex(directory, profile=SourceProfile('store.sqlite3', project=project))


def recorded(directory: Path, project: Projection | None = None) -> LocalIndex:
    _ = (directory / 'store.sqlite3').write_bytes(gzip.decompress(FIXTURE.read_bytes()))
    return opened(directory, project)


def written(store: LocalIndex, operation: str, records: list[SourceRecord], release: SourceRelease = RELEASE) -> str:
    provider = HashingEmbeddingProvider()
    write = store.build if operation == 'build' else store.upsert_records
    return write(records, release, provider).build_id


def record(
    key: str = 'K1',
    *,
    fields: tuple[tuple[str, str], ...] = (('name', 'alpha'),),
    status: str | None = None,
    payload: dict[str, object] | None = None,
) -> SourceRecord:
    return SourceRecord(key=key, fields=fields, status=status, payload={} if payload is None else payload)


def query(store: LocalIndex, sql: str, *parameters: str) -> list[tuple[Any, ...]]:
    with closing(sqlite3.connect(store.db_path)) as db:
        return db.execute(sql, parameters).fetchall()


def change(store: LocalIndex, sql: str, *parameters: object) -> None:
    with closing(sqlite3.connect(store.db_path)) as db, db:
        _ = db.execute(sql, parameters)


def concept_rows(store: LocalIndex, build: str) -> list[tuple[Any, ...]]:
    return query(store, 'SELECT code, payload, name_key, status FROM concepts WHERE build_id = ? ORDER BY code', build)


def field_rows(store: LocalIndex, build: str) -> list[tuple[Any, ...]]:
    sql = 'SELECT code, kind, text FROM fields WHERE build_id = ? ORDER BY code, position'
    return query(store, sql, build)


@pytest.mark.parametrize('project', [None, refuse_projection], ids=['no-projection', 'projection-unused'])
@pytest.mark.parametrize('operation', OPERATIONS)
def test_a_build_indexes_the_supplied_fields_and_status(
    tmp_path: Path, operation: str, project: Projection | None
) -> None:
    fields = (
        ('definition', 'second definition'),
        ('synonym', 'second synonym'),
        ('name', 'The Name'),
        ('synonym', 'first synonym'),
        ('definition', 'first definition'),
        ('synonym', '  '),
        ('definition', 'The Name'),
    )
    supplied = [
        record('K1', fields=fields, status=' Mixed Case '),
        record('K2', status=''),
        record('K3'),
    ]
    store = opened(tmp_path, project)

    build = written(store, operation, supplied)

    assert [row for row in field_rows(store, build) if row[0] == 'K1'] == [
        ('K1', 'name', 'The Name'),
        ('K1', 'synonym', 'second synonym'),
        ('K1', 'synonym', 'first synonym'),
        ('K1', 'definition', 'second definition'),
        ('K1', 'definition', 'first definition'),
    ]
    assert [(row[0], row[2], row[3]) for row in concept_rows(store, build)] == [
        ('K1', 'the name', ' Mixed Case '),
        ('K2', 'alpha', ''),
        ('K3', 'alpha', None),
    ]


@pytest.mark.parametrize('date', ['2026-01-02', None], ids=['dated', 'undated'])
@pytest.mark.parametrize('operation', OPERATIONS)
def test_a_build_is_named_after_the_supplied_release(tmp_path: Path, operation: str, date: str | None) -> None:
    store = opened(tmp_path)

    build = written(store, operation, [record()], SourceRelease('a-source', 'v/1', date))

    [manifest] = store.list_builds()
    assert (manifest.build_id, manifest.terminology, manifest.release_version, manifest.release_date) == (
        build,
        'a-source',
        'v/1',
        date,
    )


@pytest.mark.parametrize(
    ('release', 'message'),
    [
        (SourceRelease('', 'v1'), 'must include a source'),
        (SourceRelease(' \t', 'v1'), 'must include a source'),
        (SourceRelease('a-source', ''), 'must include a release version'),
        (SourceRelease('a-source', ' \n'), 'must include a release version'),
    ],
    ids=['empty-source', 'blank-source', 'empty-version', 'blank-version'],
)
@pytest.mark.parametrize('operation', OPERATIONS)
def test_a_release_with_a_blank_source_or_version_is_refused(
    tmp_path: Path, operation: str, release: SourceRelease, message: str
) -> None:
    store = opened(tmp_path)

    with pytest.raises(IndexBuildError, match=message):
        _ = written(store, operation, [record()], release)

    assert store.list_builds() == []


@pytest.mark.parametrize(
    ('supplied', 'stored'),
    [
        ({}, {'code': 'K1', 'terminology': SOURCE, 'release_version': 'release/a'}),
        (
            {'zeta': 'é', 'terminology': SOURCE, 'alpha': [None]},
            {'zeta': 'é', 'terminology': SOURCE, 'alpha': [None], 'code': 'K1', 'release_version': 'release/a'},
        ),
        (
            {'release_version': 'release/a', 'code': 'K1', 'terminology': SOURCE, 'last': 1},
            {'release_version': 'release/a', 'code': 'K1', 'terminology': SOURCE, 'last': 1},
        ),
    ],
    ids=['all-missing', 'some-present', 'all-present'],
)
@pytest.mark.parametrize('operation', OPERATIONS)
def test_the_stored_payload_is_the_supplied_one_with_the_missing_identity_keys_appended(
    tmp_path: Path, operation: str, supplied: dict[str, object], stored: dict[str, object]
) -> None:
    payload = deepcopy(supplied)
    store = opened(tmp_path)

    build = written(store, operation, [record(payload=payload)])

    assert query(store, 'SELECT payload FROM concepts WHERE build_id = ?', build) == [(json.dumps(stored),)]
    assert list(payload.items()) == list(supplied.items())  # the caller's object, its key order included


@pytest.mark.parametrize(
    'payload',
    [
        {'code': 'another'},
        {'code': None},
        {'terminology': 'another'},
        {'terminology': None},
        {'release_version': 'another'},
        {'release_version': None},
    ],
    ids=['other-code', 'null-code', 'other-source', 'null-source', 'other-version', 'null-version'],
)
@pytest.mark.parametrize('operation', OPERATIONS)
def test_a_reserved_payload_key_with_another_value_is_refused_before_its_batch_is_embedded(
    tmp_path: Path, operation: str, payload: dict[str, object]
) -> None:
    store = opened(tmp_path)
    provider = HashingEmbeddingProvider()
    write = store.build if operation == 'build' else store.upsert_records

    with patch.object(provider, 'embed', wraps=provider.embed) as embed:
        with pytest.raises(IndexBuildError):
            _ = write([record('K0'), record('K1', payload=payload)], RELEASE, provider)
        embed.assert_not_called()

    assert store.list_builds() == []


def test_a_snapshot_and_a_hit_give_the_stored_record(tmp_path: Path) -> None:
    from terminology_semantic_index.records import StoredRecord

    store = recorded(tmp_path)
    [(text,)] = query(store, "SELECT payload FROM concepts WHERE code = 'C3'")

    manifest, found = store.get_record_snapshot('C3')
    hits = store.search('beta epsilon', HashingEmbeddingProvider(), mode='bm25')

    expected = StoredRecord(key='C3', source=SOURCE, release='release/a', payload=json.loads(text))
    assert manifest == store.get_active_manifest()
    assert found == expected
    assert hits[0].record == expected
    assert store.get_record_snapshot('C99') == (manifest, None)
    with pytest.raises(FrozenInstanceError):
        setattr(found, 'key', 'C4')  # noqa: B010


def test_the_engine_no_longer_offers_the_concept_names(tmp_path: Path) -> None:
    store = opened(tmp_path)

    offered = [
        name
        for owner, name in [
            (records_module, 'Concept'),
            (store, 'upsert_concepts'),
            (store, 'get_concept_snapshot'),
            (records_module.SearchHit, 'concept'),
            (record(), 'preferred_field'),
        ]
        if name in getattr(owner, '__slots__', ()) or hasattr(owner, name)
    ]

    assert offered == []


PRETTY_STATUS = 'stored-status'


def rewritten(store: LocalIndex) -> None:
    """Give C1 of the fixture rows that no projection of its payload would give.

    The payload is valid JSON in another form than the writer's. The field rows are inserted out of position order,
    and the search text rows are replaced with them, so that the build stays complete.
    """
    [(text,)] = query(store, "SELECT payload FROM concepts WHERE code = 'C1'")
    pretty = json.dumps(json.loads(text) | {'preferred_name': 'é'}, indent=2, ensure_ascii=False)
    change(store, "UPDATE concepts SET payload = ?, status = ? WHERE code = 'C1'", pretty, PRETTY_STATUS)
    change(store, "UPDATE concepts SET status = NULL WHERE code = 'C2'")
    change(store, "DELETE FROM fields WHERE code = 'C1'")
    change(store, f"DELETE FROM fts_{FIXTURE_BUILD} WHERE code = 'C1'")  # noqa: S608
    for kind, field, position in [
        ('definition', 'stored definition', 2),
        ('synonym', 'later synonym', 1),
        ('synonym', 'earlier synonym', 0),
        ('name', 'Stored  Name', 3),
    ]:
        change(
            store,
            "INSERT INTO fields(build_id, code, kind, text, position) VALUES (?, 'C1', ?, ?, ?)",
            FIXTURE_BUILD,
            kind,
            field,
            position,
        )
        change(store, f"INSERT INTO fts_{FIXTURE_BUILD}(code, kind, text) VALUES ('C1', ?, ?)", kind, field)  # noqa: S608
    [(kinds, vector)] = query(store, "SELECT kinds, vector FROM concept_vectors WHERE code = 'C1'")
    width = len(vector) // len(kinds)
    change(
        store,
        "UPDATE concept_vectors SET kinds = ?, vector = ? WHERE code = 'C1'",
        bytes([1, 1, 2, 0]),
        vector[:width] * 4,
    )


REWRITTEN_FIELDS = [
    ('C1', 'name', 'Stored  Name'),
    ('C1', 'synonym', 'earlier synonym'),
    ('C1', 'synonym', 'later synonym'),
    ('C1', 'definition', 'stored definition'),
]


@pytest.mark.parametrize('project', [None, refuse_projection], ids=['no-projection', 'projection-unused'])
def test_a_rebuild_copies_the_stored_rows_without_the_projection(tmp_path: Path, project: Projection | None) -> None:
    store = recorded(tmp_path, project)
    rewritten(store)
    before = concept_rows(store, FIXTURE_BUILD)
    untouched = [row for row in field_rows(store, FIXTURE_BUILD) if row[0] != 'C1']

    build = store.rebuild(FIXTURE_BUILD, HashingEmbeddingProvider()).build_id

    assert concept_rows(store, build) == [
        (code, text, 'stored name' if code == 'C1' else name, status) for code, text, name, status in before
    ]
    assert field_rows(store, build) == REWRITTEN_FIELDS + untouched


DAMAGE = {
    'every-row-lost': "DELETE FROM fields WHERE code = 'C1'",
    'name-lost': "DELETE FROM fields WHERE code = 'C1' AND kind = 'name'",
    'synonym-lost': "DELETE FROM fields WHERE code = 'C1' AND kind = 'synonym'",
    'row-of-another-key': "UPDATE fields SET code = 'C0' WHERE code = 'C1' AND kind = 'synonym'",
    'unknown-kind': "UPDATE fields SET kind = 'other' WHERE code = 'C1' AND kind = 'synonym'",
    'second-name': "UPDATE fields SET kind = 'name' WHERE code = 'C1' AND kind = 'synonym'",
    'blank-text': "UPDATE fields SET text = ' ' WHERE code = 'C1' AND kind = 'synonym'",
    'kinds-changed': "UPDATE fields SET kind = 'definition' WHERE code = 'C1' AND kind = 'synonym'",
    'kinds-swapped': "UPDATE fields SET position = 3 - position WHERE code = 'C1' AND position > 0",
    'extra-row': 'INSERT INTO fields(build_id, code, kind, text, position) '
    "SELECT build_id, code, 'synonym', 'more', 3 FROM concepts WHERE code = 'C1'",
    'extra-blank-row': 'INSERT INTO fields(build_id, code, kind, text, position) '
    "SELECT build_id, code, 'synonym', ' ', 3 FROM concepts WHERE code = 'C1'",
    'extra-repeated-row': 'INSERT INTO fields(build_id, code, kind, text, position) '
    "SELECT build_id, code, 'synonym', 'alpha twin', 3 FROM concepts WHERE code = 'C1'",
    'extra-binary-row': 'INSERT INTO fields(build_id, code, kind, text, position) '
    "SELECT build_id, code, 'synonym', x'ff', 3 FROM concepts WHERE code = 'C1'",
    'binary-text': "UPDATE fields SET text = x'ff' WHERE code = 'C1' AND kind = 'synonym'",
    'vectors-lost': "DELETE FROM concept_vectors WHERE code = 'C1'",
    'rows-and-vectors-lost': "DELETE FROM fields WHERE code = 'C1'; DELETE FROM concept_vectors WHERE code = 'C1'",
}


@pytest.mark.parametrize('operation', ['rebuild', 'upsert_records'])
@pytest.mark.parametrize('damage', DAMAGE.values(), ids=DAMAGE)
def test_field_rows_that_do_not_match_the_stored_vectors_are_not_copied(
    tmp_path: Path, damage: str, operation: str
) -> None:
    store = recorded(tmp_path, refuse_projection)
    for statement in damage.split(';'):
        change(store, statement)
    before = store.list_builds()
    provider = HashingEmbeddingProvider()

    with patch.object(provider, 'embed', wraps=provider.embed) as embed:
        message = '^The field rows of record C1 do not match its stored vectors'
        with pytest.raises(IndexStorageError, match=message) as refused:
            _ = (
                store.rebuild(FIXTURE_BUILD, provider)
                if operation == 'rebuild'
                else store.upsert_records([record('C9')], RELEASE, provider)
            )
        embed.assert_not_called()

    assert refused.value.index_file == store.db_path
    assert store.list_builds() == before


def mark_needs_rebuild(store: LocalIndex) -> None:
    change(store, "UPDATE manifests SET payload = json_set(payload, '$.needs_rebuild', json('true'))")


def test_a_marked_build_is_rebuilt_with_the_projection(tmp_path: Path) -> None:
    def project(payload: Mapping[str, object]) -> SourceRecord:
        key = str(payload['code'])
        cast('dict[str, object]', payload).clear()  # a projection cannot change what is stored
        return SourceRecord(key=key, fields=(('name', f'projected {key}'),), status='projected')

    store = recorded(tmp_path, project)
    mark_needs_rebuild(store)
    change(store, 'DELETE FROM fields')  # a marked build may have no rows
    before = concept_rows(store, FIXTURE_BUILD)

    build = store.rebuild(FIXTURE_BUILD, HashingEmbeddingProvider()).build_id

    assert concept_rows(store, build) == [
        (code, text, f'projected {code.lower()}', 'projected') for code, text, _, _ in before
    ]
    assert field_rows(store, build) == [(code, 'name', f'projected {code}') for code, *_ in before]


def test_a_marked_build_is_not_rebuilt_without_a_projection(tmp_path: Path) -> None:
    store = recorded(tmp_path)
    mark_needs_rebuild(store)
    before = store.list_builds()
    provider = HashingEmbeddingProvider()

    with patch.object(provider, 'embed', wraps=provider.embed) as embed:
        message = '^This build has no field rows, and the source profile has no projection for them$'
        with pytest.raises(IndexCapabilityError, match=message):
            _ = store.rebuild(FIXTURE_BUILD, provider)
        embed.assert_not_called()

    assert store.list_builds() == before


def test_a_sample_update_keeps_the_stored_rows_and_replaces_by_key(tmp_path: Path) -> None:
    store = recorded(tmp_path, refuse_projection)
    rewritten(store)
    before = {row[0]: row for row in concept_rows(store, FIXTURE_BUILD)}
    kept_fields = [row for row in field_rows(store, FIXTURE_BUILD) if row[0] in {'C3', 'C4'}]
    supplied = [
        record('C2', fields=(('name', 'replaced'),), status='new', payload={'own': 1}),
        record('C9', fields=(('name', 'first'),)),
        record('C9', fields=(('name', 'last'),)),
    ]

    build = store.upsert_records(supplied, RELEASE, HashingEmbeddingProvider()).build_id

    identity = {'terminology': SOURCE, 'release_version': 'release/a'}
    assert concept_rows(store, build) == [
        (*before['C1'][:2], 'stored name', PRETTY_STATUS),
        ('C2', json.dumps({'own': 1, 'code': 'C2'} | identity), 'replaced', 'new'),
        before['C3'],
        before['C4'],
        ('C9', json.dumps({'code': 'C9'} | identity), 'last', None),
    ]
    assert field_rows(store, build) == [
        *REWRITTEN_FIELDS,
        ('C2', 'name', 'replaced'),
        *kept_fields,
        ('C9', 'name', 'last'),
    ]


def test_a_sample_update_refuses_a_stored_record_of_another_release_before_embedding(tmp_path: Path) -> None:
    store = recorded(tmp_path)
    change(store, "UPDATE concepts SET payload = json_set(payload, '$.release_version', 'release/b') WHERE code = 'C2'")
    before = store.list_builds()
    provider = HashingEmbeddingProvider()

    with patch.object(provider, 'embed', wraps=provider.embed) as embed:
        with pytest.raises(IndexStateError):
            _ = store.upsert_records([record('C9')], RELEASE, provider)
        embed.assert_not_called()

    assert store.list_builds() == before


@pytest.mark.parametrize('number', [float('nan'), float('inf'), float('-inf')])
@pytest.mark.parametrize('operation', OPERATIONS)
def test_a_payload_number_that_json_cannot_hold_is_refused_before_embedding(
    tmp_path: Path, operation: str, number: float
) -> None:
    store = opened(tmp_path)

    with patch.object(HashingEmbeddingProvider, 'embed') as embed:
        with pytest.raises(ValueError, match='JSON compliant'):
            _ = written(store, operation, [record(payload={'own': [number]})])
        embed.assert_not_called()

    assert store.list_builds() == []


@pytest.mark.parametrize(
    ('build_kind', 'rebuilt_kind'),
    [('sample', 'sample'), ('production', 'production'), ('legacy', 'production')],
)
def test_a_rebuild_keeps_the_release_and_names_an_unclassified_origin(
    tmp_path: Path, build_kind: str, rebuilt_kind: str
) -> None:
    store = recorded(tmp_path)
    change(store, "UPDATE manifests SET payload = json_set(payload, '$.build_kind', ?)", build_kind)
    change(store, "UPDATE manifests SET payload = json_set(payload, '$.release_date', '2026-01-02')")

    rebuilt = store.rebuild(FIXTURE_BUILD, HashingEmbeddingProvider())

    assert SourceRelease(rebuilt.terminology, rebuilt.release_version, rebuilt.release_date) == RELEASE
    assert rebuilt.build_kind == rebuilt_kind
    assert rebuilt.unclassified_source_build == (FIXTURE_BUILD if build_kind == 'legacy' else None)


def test_a_sample_update_for_another_release_starts_without_the_stored_records(tmp_path: Path) -> None:
    store = recorded(tmp_path)

    built = store.upsert_records([record('K1')], SourceRelease(SOURCE, 'release/b'), HashingEmbeddingProvider())

    assert (built.release_version, built.concept_count) == ('release/b', 1)
    assert [row[0] for row in concept_rows(store, built.build_id)] == ['K1']


def test_a_sample_update_refuses_vectors_of_another_width_than_the_stored_ones(tmp_path: Path) -> None:
    store = recorded(tmp_path)
    before = store.list_builds()
    provider = HashingEmbeddingProvider()
    provider.dimensions = 2  # the same model name, but other vectors

    with pytest.raises(
        IndexCompatibilityError,
        match=f'^Embedding mismatch; rebuild {FIXTURE_BUILD} with this provider and activate the result before updating the sample$',
    ):
        _ = store.upsert_records([record('C9')], RELEASE, provider)

    assert store.list_builds() == before


def test_a_long_build_reports_its_progress(tmp_path: Path) -> None:
    events: list[tuple[str, dict[str, object]]] = []
    store = LocalIndex(
        tmp_path,
        profile=SourceProfile('store.sqlite3'),
        on_event=lambda name, details: events.append((name, details)),
    )
    records = [record(f'K{number}') for number in range(64 * 16 + 1)]

    build = store.build(records, RELEASE, HashingEmbeddingProvider(2)).build_id

    progress = [details for name, details in events if name == 'index_embedding_progress']
    assert progress == [{'build_id': build, 'records': 1024, 'batches': 16}]


def fts5_separators_that_look_like_letters() -> list[str]:
    """Every character that Python counts as part of a word and the SQLite in use does not."""
    word = [chr(number) for number in range(sys.maxunicode + 1) if re.fullmatch(r'\w', chr(number))]
    with closing(sqlite3.connect(':memory:')) as db:
        _ = db.execute("CREATE VIRTUAL TABLE pairs USING fts5(text, tokenize = 'unicode61')")
        _ = db.execute("CREATE VIRTUAL TABLE tokens USING fts5vocab(pairs, 'instance')")
        _ = db.executemany(
            'INSERT INTO pairs(rowid, text) VALUES (?, ?)', ((ord(char) + 1, f'a{char}b') for char in word)
        )
        split = db.execute('SELECT doc FROM tokens GROUP BY doc HAVING count(*) > 1').fetchall()
    return [chr(number - 1) for (number,) in split]


def test_only_the_first_64_words_of_a_query_are_matched_whatever_joins_them(tmp_path: Path) -> None:
    # FTS5 makes a phrase of any length from one quoted text, so what it splits must be split before the bound.
    store = opened(tmp_path)
    build = written(store, 'build', [record('K1', fields=(('name', 'alpha'), ('synonym', 'beta')))])
    provider = HashingEmbeddingProvider()
    fillers = [f'x{number}' for number in range(63)]
    separators = [' ', '-', *fts5_separators_that_look_like_letters()]
    assert '_' in separators

    def found(words: list[str]) -> dict[str, list[str]]:
        return {
            separator: [
                hit.record.key for hit in store.search_build(build, separator.join(words), provider, mode='bm25')[0]
            ]
            for separator in separators
        }

    assert found([*fillers, 'alpha']) == {separator: ['K1'] for separator in separators}
    assert found([*fillers, 'x63', 'alpha']) == {separator: [] for separator in separators}


def test_a_query_of_more_than_10000_characters_is_refused_before_embedding(tmp_path: Path) -> None:
    store = opened(tmp_path)
    provider = HashingEmbeddingProvider()
    _ = store.upsert_records([record('K1')], RELEASE, provider)

    assert [hit.record.key for hit in store.search('alpha ' + 'x' * 9994, provider)] == ['K1']
    with patch.object(provider, 'embed', wraps=provider.embed) as embed:
        with pytest.raises(ValueError, match=r'^A query can have at most 10000 characters$'):
            _ = store.search('alpha ' + 'x' * 9995, provider)
        embed.assert_not_called()


@pytest.mark.parametrize(
    ('key', 'release'),
    [
        ('K\0', RELEASE),
        ('K1', SourceRelease(f'{SOURCE}\0', 'release/a')),
        ('K1', SourceRelease(SOURCE, 'release\0a')),
    ],
    ids=['key', 'source', 'version'],
)
@pytest.mark.parametrize('operation', OPERATIONS)
def test_a_name_with_a_nul_character_is_refused_before_embedding(
    tmp_path: Path, operation: str, key: str, release: SourceRelease
) -> None:
    # SQLite 3.40 would refuse to activate the finished build; later versions accept it.
    store = opened(tmp_path)

    with patch.object(HashingEmbeddingProvider, 'embed') as embed:
        with pytest.raises(IndexBuildError, match=r'^A record key, source or version cannot contain a NUL character$'):
            _ = written(store, operation, [record(key)], release)
        embed.assert_not_called()

    assert store.list_builds() == []
