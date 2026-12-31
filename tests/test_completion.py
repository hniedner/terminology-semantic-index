"""Name suggestions through the serving handle on each supported store."""

from __future__ import annotations

from contextlib import closing
from dataclasses import asdict
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override
import uuid

import pg8000.dbapi  # pyright: ignore[reportMissingTypeStubs]
import pytest

from index_subject import built
from index_subject import opened
from index_subject import served
from memory_store import Database
from memory_store import MemoryStore
import opensearch_subject
from postgres_client import OWNER
from postgres_client import connect
import postgres_subject
from terminology_semantic_index import catalog
from terminology_semantic_index import engine as engine_module
from terminology_semantic_index.catalog import Pin
from terminology_semantic_index.completion import NameMatch
from terminology_semantic_index.engine import IndexReader
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexCursorError
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.errors import IndexQueryError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.fusion import MODES
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.store import Store

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from terminology_semantic_index.results import Completions
    from terminology_semantic_index.store import RecordRow

PROFILE = Profile(
    kinds=(
        TextKind(name='name', required=True, single=True, exact=True),
        TextKind(name='alias', exact=True),
        TextKind(name='definition'),
    ),
    policies={'one': TextPolicy(name='test'), 'two': TextPolicy(name='test')},
    attributes=('status',),
)
RELEASES = (SourceRelease('one', 'r1'), SourceRelease('two', 'r1'))
HEAD = 'l' * 255
BACKENDS = ('sqlite', 'postgres', 'opensearch')
type Backend = tuple[str, Store, str, Any]


def entry(key: str, name: str, *, source: str = 'one', status: str = 'common') -> SourceRecord:
    return SourceRecord(key, (('name', name),), source=source, attributes={'status': (status,)})


@pytest.fixture(params=BACKENDS)
def backend(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Backend]:
    kind = request.param
    if kind == 'sqlite':
        path = tmp_path / 'names.sqlite3'
        yield kind, SqliteStore(path), str(path), None
    elif kind == 'postgres':
        with closing(postgres_subject.Server(postgres_subject.server())) as database:
            schema = database.schema()
            yield kind, PostgresStore(database.connect, schema, role=OWNER), schema, database
    else:
        with closing(opensearch_subject.Server(opensearch_subject.server())) as server:
            prefix = server.prefix()
            yield kind, OpenSearchStore(server.send, prefix), prefix, server


@pytest.mark.parametrize('backend', ('postgres',), indirect=True)
def test_postgres_answers_word_start_suggestions(backend: Backend) -> None:
    _, store, _, _ = backend
    active = served(opened(store), [entry('kidney', 'Renal Carcinoma')], releases=RELEASES, profile=PROFILE)

    result = SemanticIndex(store).complete('carc ren', match='word_starts')

    assert result.manifest == active
    assert [(hit.key, hit.text) for hit in result.suggestions] == [('kidney', 'Renal Carcinoma')]


@pytest.mark.parametrize('backend', ('opensearch',), indirect=True)
def test_opensearch_reports_missing_word_start_capability(backend: Backend) -> None:
    _, store, _, _ = backend
    _ = served(opened(store), [entry('kidney', 'Renal Carcinoma')], releases=RELEASES, profile=PROFILE)
    reader = SemanticIndex(store)
    assert [hit.key for hit in reader.complete('ren').suggestions] == ['kidney']

    with pytest.raises(IndexCapabilityError) as error:
        _ = reader.complete('ren', match='word_starts')
    assert error.value.code == 'missing_capability'


def test_starts_of_exact_names_use_the_same_normalization_and_literal_signs(backend: Backend) -> None:
    _, store, _, _ = backend
    index = opened(store)
    active = served(
        index,
        [
            entry('percent', 'A% sign'),
            entry('underscore', 'a_ sign'),
            entry('decoy', 'ax sign'),
            entry('accent', 'É   Clair'),
            entry('lung', 'Lungs'),
            entry('inside', 'A lung disease'),
            SourceRecord('saying', (('name', 'Noun'), ('definition', 'lung illness')), source='one'),
        ],
        releases=RELEASES,
        profile=PROFILE,
    )
    reader = SemanticIndex(store)  # No provider is needed for an admitted build.
    for query, expected in (
        (' A% ', [('percent', 'A% sign')]),
        ('a_', [('underscore', 'a_ sign')]),
        (' E\u0301\u00ad\t CL ', [('accent', 'É   Clair')]),
        ('e cl', []),
        ('lung ', [('lung', 'Lungs')]),
        ('illness', []),
        ('\u00ad\t ', []),
        ('', []),
    ):
        result = reader.complete(query)
        assert result.manifest == active
        assert isinstance(result.suggestions, tuple)
        assert [(hit.key, hit.text) for hit in result.suggestions] == expected, query


def test_prefix_bounds_cross_surrogates_and_carry_from_the_maximal_scalar(backend: Backend) -> None:
    _, store, _, _ = backend
    index = opened(store)
    _ = served(
        index,
        [
            entry('last', '\U0010ffff'),
            entry('extension', '\U0010ffff\U0010ffffz'),
            entry('carry', 'a\U0010ffff\U0010ffffz'),
            entry('after-carry', 'b'),
            entry('before-surrogates', 'p\ud7ffz'),
            entry('after-surrogates', 'p\ue000z'),
        ],
        releases=RELEASES,
        profile=PROFILE,
    )
    for query, expected in (
        ('\U0010ffff', ['last', 'extension']),
        ('a\U0010ffff', ['carry']),
        ('p\ud7ff', ['before-surrogates']),
    ):
        assert [hit.key for hit in index.complete(query).suggestions] == expected


def test_equal_heads_are_ordered_and_compared_in_full_before_limiting(backend: Backend) -> None:
    _, store, _, _ = backend
    index = opened(store)
    _ = served(
        index,
        [entry('z', HEAD + 'xb'), entry('a', HEAD + 'xz'), entry('middle', HEAD + 'y'), entry('short', HEAD + 'x')],
        releases=RELEASES,
        profile=PROFILE,
    )
    for query, expected in (
        (HEAD, ['short', 'z', 'a', 'middle']),
        (HEAD + 'x', ['short', 'z', 'a']),
        (HEAD + 'xb', ['z']),
        (HEAD + 'xc', []),
    ):
        assert [hit.key for hit in index.complete(query).suggestions] == expected
    assert [hit.key for hit in index.complete(HEAD + 'x', limit=2).suggestions] == ['short', 'z']


def test_sparse_filter_and_deduplication_precede_the_limit(backend: Backend) -> None:
    _, store, _, _ = backend
    index = opened(store)
    _ = served(
        index,
        [entry(f'common-{number}', f'a {number:03}') for number in range(130)]
        + [
            entry('b', 'A Zebra', status='rare'),
            entry('a', 'a zebra', source='two', status='rare'),
            entry('\ue000', 'A Zebra', status='rare'),
            entry('𐀀', 'A Zebra', status='rare'),
            SourceRecord(
                'a',
                (('name', 'A Zebra'), ('alias', 'a zebra'), ('alias', 'A Zulu'), ('alias', 'a zulu')),
                source='one',
                attributes={'status': ('rare',)},
            ),
        ],
        releases=RELEASES,
        profile=PROFILE,
    )
    rare = Filter(any_of={'status': ('rare',)})
    assert len(index.complete('a').suggestions) == 10
    suggestions = index.complete('a', limit=6, condition=rare).suggestions
    assert [(hit.key, hit.source, hit.kind, hit.text) for hit in suggestions] == [
        ('a', 'one', 'name', 'A Zebra'),
        ('a', 'two', 'name', 'a zebra'),
        ('b', 'one', 'name', 'A Zebra'),
        ('\ue000', 'one', 'name', 'A Zebra'),
        ('𐀀', 'one', 'name', 'A Zebra'),
        ('a', 'one', 'alias', 'A Zulu'),
    ]
    assert len(index.complete('a', limit=100).suggestions) == 100


def test_invalid_completion_arguments_are_query_errors(tmp_path: Path) -> None:
    index = opened(SqliteStore(tmp_path / 'empty.sqlite3'))
    for prefix, limit in (
        ('a', False),
        ('a', 0),
        ('a', 101),
        ('a', 1.5),
        ('\0', 10),
        ('\ud800', 10),
        ('a' * 10_001, 10),
        (None, 10),
    ):
        with pytest.raises(IndexQueryError) as error:
            _ = index.complete(cast('str', prefix), limit=cast('int', limit))
        assert error.value.code == 'invalid_query'
    with pytest.raises(IndexQueryError):
        _ = index.complete('a', condition=cast('Any', {}))


def test_an_unknown_completion_attribute_is_an_invalid_query(tmp_path: Path) -> None:
    index = opened(SqliteStore(tmp_path / 'names.sqlite3'))
    _ = served(index)
    with pytest.raises(IndexQueryError, match='no attribute') as error:
        _ = index.complete('a', condition=Filter(none_of={'unknown': ('x',)}))
    assert error.value.code == 'invalid_query'


def test_the_first_completion_detects_lost_names_without_a_prior_search(backend: Backend) -> None:
    kind, store, location, service = backend
    build = served(opened(store), [entry('a', 'alpha'), entry('b', 'alpine')], releases=RELEASES, profile=PROFILE)
    if kind == 'sqlite':
        with closing(sqlite3.connect(location)) as database, database:
            assert database.execute('DELETE FROM fields WHERE name = ?', ('alpha',)).rowcount == 1
    elif kind == 'postgres':
        _ = service.execute(f'DELETE FROM {location}.fields_{build.build_id} WHERE name = %s', ('alpha',))  # noqa: S608
    else:
        service.lose_record(f'{location}-{build.build_id}', RecordId('a', 'one'))
    with pytest.raises(IndexStorageError):
        _ = SemanticIndex(store).complete('a')


def test_name_kind_wins_even_if_its_alias_is_stored_first(tmp_path: Path) -> None:
    class AliasFirst(SqliteStore):
        @override
        def write(self, build_id: str, rows: Sequence[RecordRow]) -> None:
            super().write(build_id, [replace(row, fields=tuple(reversed(row.fields))) for row in rows])

    index = opened(AliasFirst(tmp_path / 'names.sqlite3'))
    one = SourceRecord('a', (('alias', 'ALPHA'), ('name', 'Alpha')), source='one')
    _ = served(index, [one], releases=RELEASES, profile=PROFILE)
    assert [(hit.kind, hit.text) for hit in index.complete('al').suggestions] == [('name', 'Alpha')]


def test_completion_uses_the_serving_pin_across_a_rollback(tmp_path: Path) -> None:
    index = opened(SqliteStore(tmp_path / 'names.sqlite3'))
    first = served(index, [entry('first', 'alpha')], releases=RELEASES, profile=PROFILE)
    second = served(index, [entry('second', 'alpine')], releases=RELEASES, profile=PROFILE)
    assert index.complete('al').manifest.build_id == second.build_id
    _ = index.rollback(second.build_id)
    restored = index.complete('al')
    assert restored.manifest.build_id == first.build_id
    assert [hit.key for hit in restored.suggestions] == ['first']
    kept = index.complete('al', pin=Pin(build_id=second.build_id, releases={'one': 'r1'}))
    assert kept.manifest.build_id == second.build_id
    assert [hit.key for hit in kept.suggestions] == ['second']


def test_a_removed_pin_is_replaced_and_removal_during_completion_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / 'names.sqlite3'
    writer = opened(SqliteStore(path))
    first = served(writer).build_id
    _ = served(writer)  # The first build is still kept until the next activation.
    next_build = built(writer).build_id
    store = SqliteStore(path)
    reader = SemanticIndex(store)

    def remove_after_read(build_id: str, prefix: str, condition: Filter, limit: int) -> tuple[NameMatch, ...]:
        rows = SqliteStore.complete_names(store, build_id, prefix, condition, limit)
        assert rows
        _ = writer.activate(next_build)
        return rows

    monkeypatch.setattr(store, 'complete_names', remove_after_read, raising=False)
    with pytest.raises(IndexStateError, match='was removed while it was read'):
        _ = reader.complete('a', pin=Pin(build_id=first))
    with pytest.raises(IndexCursorError) as error:
        _ = reader.complete('a', pin=Pin(build_id=first))
    assert error.value.code == 'build_replaced'


def test_completion_checks_admission_with_the_handles_own_ranking(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'names.sqlite3')
    index = opened(store)
    made = built(index, [entry('a', 'alpha')], RELEASES, PROFILE, kind='production')
    current = store.read_catalog()
    assert current is not None
    outcome = {'build_id': made.build_id, 'passed': True}
    admitted = catalog.record_report(
        catalog.decode(current.document), made.build_id, index.ranking.identity(store.ranking), outcome
    )
    _ = store.replace_catalog(catalog.encode(admitted), current.version)
    _ = index.activate(made.build_id)
    another = SemanticIndex(store, ranking=Ranking(lexical_weight=0.1, vector_weight=0.9))
    with pytest.raises(IndexEvaluationError) as error:
        _ = another.complete('', pin=Pin(build_id=made.build_id))
    assert error.value.code == 'evaluation_required'
    assert index.complete('a').suggestions


def test_existing_public_protocols_do_not_require_completion() -> None:
    assert not hasattr(IndexReader, 'complete')
    assert not hasattr(Store, 'complete')


def test_name_match_exposes_only_the_record_kind_and_text(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'names.sqlite3')
    active = served(opened(store), [entry('one', 'Alpha')], releases=RELEASES, profile=PROFILE)

    [match] = store.complete_names(active.build_id, 'al', Filter(), 10)

    assert type(match) is NameMatch
    assert match._fields == ('record', 'kind', 'text')
    assert (match.record, match.kind, match.text) == (RecordId('one', 'one'), 0, 'Alpha')


def test_a_completion_only_reader_fits_its_own_protocol(tmp_path: Path) -> None:
    index = SemanticIndex(SqliteStore(tmp_path / 'unused.db'))
    unfiltered, active = Filter(), Pin()

    class CompletionOnly:
        def complete(
            self, prefix: str, *, limit: int = 10, condition: Filter = unfiltered, pin: Pin = active
        ) -> Completions:
            return index.complete(prefix, limit=limit, condition=condition, pin=pin)

    assert isinstance(CompletionOnly(), engine_module.CompletionReader)


def test_custom_store_reports_missing_capability_without_rebuild_advice() -> None:
    index = opened(MemoryStore(Database('completion')))
    _ = served(index)
    with pytest.raises(IndexCapabilityError) as error:
        _ = index.complete('a')
    assert error.value.code == 'missing_capability'
    assert 'build again' not in str(error.value).lower()


def test_completion_does_not_change_default_search_or_counts(backend: Backend) -> None:
    _, store, _, _ = backend
    index = opened(store)
    active = served(index)
    before = [index.search_page('alpha', mode=mode) for mode in MODES]
    counts = store.counts(active.build_id)
    assert index.complete('al').suggestions
    assert [index.search_page('alpha', mode=mode) for mode in MODES] == before
    assert store.counts(active.build_id) == counts


def postgres_name_indexes(database: postgres_subject.Server, schema: str, build: str) -> list[str]:
    return [
        name
        for name, expression in database.execute(
            'SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = %s AND tablename = %s',
            (schema, f'fields_{build}'),
        )
        if re.search(r'\bUSING btree\b.*\bleft\b.*\bname\b.*\b256\b', expression, re.IGNORECASE)
    ]


def assert_completion_object(kind: str, location: str, service: Any, build: str) -> None:
    if kind == 'sqlite':
        with closing(sqlite3.connect(location)) as database:
            assert database.execute("SELECT 1 FROM sqlite_schema WHERE name = 'fields_name'").fetchone() == (1,)
    elif kind == 'postgres':
        assert len(postgres_name_indexes(service, location, build)) == 1
    else:
        name = f'{location}-{build}'
        properties = service.ask('GET', f'/{name}/_mapping')[name]['mappings']['properties']
        assert properties['name_prefix']['type'] == 'keyword'
        query = {'query': {'term': {'name_prefix': 'alpha'}}}
        assert service.ask('POST', f'/{name}/_count', query)['count'] > 0


def test_lost_postgres_completion_index_is_storage_damage() -> None:
    with closing(postgres_subject.Server(postgres_subject.server())) as database:
        schema = database.schema()
        store = PostgresStore(database.connect, schema, role=OWNER)
        index = opened(store)
        build = served(index)
        [name] = postgres_name_indexes(database, schema, build.build_id)
        assert re.fullmatch(r'[a-z0-9_]+', name)
        _ = database.execute(f'DROP INDEX "{schema}"."{name}"')
        reader = opened(store)
        assert reader.search_page('alpha', mode='lexical').hits
        with pytest.raises(IndexStorageError):
            _ = reader.complete('a')


def test_postgres_word_starts_works_on_a_build_without_the_completion_index() -> None:
    with closing(postgres_subject.Server(postgres_subject.server())) as database:
        schema = database.schema()
        store = PostgresStore(database.connect, schema, role=OWNER)
        build = served(
            opened(store),
            [entry('kidney', 'Renal Carcinoma'), entry('other', 'Carcinoma of Renal Origin')],
            releases=RELEASES,
            profile=PROFILE,
        )
        [name] = postgres_name_indexes(database, schema, build.build_id)
        assert re.fullmatch(r'[a-z0-9_]+', name)
        _ = database.execute(f'DROP INDEX "{schema}"."{name}"')
        _ = database.execute(f'COMMENT ON TABLE "{schema}"."fields_{build.build_id}" IS NULL')
        assert postgres_name_indexes(database, schema, build.build_id) == []

        result = SemanticIndex(store).complete('ren', match='word_starts', limit=1)

        assert result.manifest == build
        assert [(hit.key, hit.text) for hit in result.suggestions] == [('kidney', 'Renal Carcinoma')]
        assert result.more is True


@pytest.mark.parametrize('indexed', [True, False], ids=['index', 'no-index'])
def test_a_comment_of_somebody_else_on_the_table_is_no_damage(indexed: bool) -> None:
    with closing(postgres_subject.Server(postgres_subject.server())) as database:
        schema = database.schema()
        store = PostgresStore(database.connect, schema, role=OWNER)
        build = served(opened(store), [entry('kidney', 'Renal Carcinoma')], releases=RELEASES, profile=PROFILE)
        if not indexed:  # as in a build of 1.0.0
            [name] = postgres_name_indexes(database, schema, build.build_id)
            assert re.fullmatch(r'[a-z0-9_]+', name)
            _ = database.execute(f'DROP INDEX "{schema}"."{name}"')
        _ = database.execute(f'COMMENT ON TABLE "{schema}"."fields_{build.build_id}" IS \'Owned by the data office\'')
        reader = SemanticIndex(store)

        assert [hit.key for hit in reader.complete('carc', match='word_starts').suggestions] == ['kidney']
        if indexed:
            assert [hit.key for hit in reader.complete('ren').suggestions] == ['kidney']
        else:
            with pytest.raises(IndexCapabilityError):
                _ = reader.complete('ren')


def test_postgres_word_starts_orders_text_by_code_point_in_a_non_c_database() -> None:
    with closing(postgres_subject.Server(postgres_subject.server())) as database:
        name = f'tsi_test_{uuid.uuid4().hex}'
        _ = database.execute(f"CREATE DATABASE {name} TEMPLATE template0 LOCALE_PROVIDER icu ICU_LOCALE 'en-US'")
        try:
            connect_to_database = partial(connect, database.address, name)
            with closing(connect_to_database()) as connection:
                cursor = connection.cursor()
                cursor.execute('CREATE EXTENSION vector')
                cursor.execute('SELECT %s::text < %s::text', ('Ren É', 'Ren Z'))
                assert cursor.fetchone()[0] is True
                connection.commit()
            store = PostgresStore(connect_to_database, 'terms', role=OWNER)
            reader = opened(store)
            _ = served(reader, [entry('accent', 'Ren É'), entry('zed', 'Ren Z')], releases=RELEASES, profile=PROFILE)

            for limit in (1, 2):
                result = reader.complete('ren', match='word_starts', limit=limit)
                assert [hit.text for hit in result.suggestions] == ['Ren Z', 'Ren É'][:limit]
                assert result.more is (limit == 1)
        finally:
            _ = database.execute(f'DROP DATABASE {name} WITH (FORCE)')


def test_postgres_completion_survives_reindex() -> None:
    with closing(postgres_subject.Server(postgres_subject.server())) as database:
        schema = database.schema()
        store = PostgresStore(database.connect, schema, role=OWNER)
        index = opened(store)
        build = served(index)
        [name] = postgres_name_indexes(database, schema, build.build_id)
        assert re.fullmatch(r'[a-z0-9_]+', name)
        expected = index.complete('al').suggestions
        assert expected
        _ = database.execute(f'REINDEX INDEX "{schema}"."{name}"')
        assert SemanticIndex(store).complete('al').suggestions == expected


def assert_removed(kind: str, location: str, service: Any, build: str) -> None:
    if kind == 'postgres':
        assert postgres_name_indexes(service, location, build) == []
    elif kind == 'opensearch':
        assert f'{location}-{build}' not in service.indexes(location)
    else:
        with closing(sqlite3.connect(location)) as database:
            assert database.execute('SELECT 1 FROM builds WHERE name = ?', (build,)).fetchone() is None


def test_previous_wheel_serves_builds_with_the_completion_object_and_leaves_no_orphan(backend: Backend) -> None:
    python = os.environ.get('TSI_TEST_PREVIOUS_WHEEL_PYTHON')
    if python is None:
        pytest.skip('TSI_TEST_PREVIOUS_WHEEL_PYTHON names no installed 1.0.0 interpreter')
    kind, store, location, service = backend
    index = opened(store)
    first = served(index).build_id
    second = index.rebuild(first).build_id
    removal = index.rebuild(first).build_id
    for build in (first, second, removal):
        assert_completion_object(kind, location, service, build)
    expected = [
        (page.total, [hit.to_dict() for hit in page.hits])
        for mode in MODES
        for page in [index.search_page('alpha', mode=mode)]
    ]
    arguments: dict[str, object] = {
        'kind': kind,
        'location': location,
        'first': first,
        'second': second,
        'removal': removal,
        'counts': asdict(store.counts(first)),
        'expected': expected,
        'driver_path': str(Path(pg8000.dbapi.__file__).resolve().parents[1]),
        'address': None if service is None else service.address,
        'role': OWNER,
    }
    if kind == 'sqlite':
        plural_reader = SemanticIndex(store, ranking=Ranking(plurals='english_v1'))
        page = plural_reader.search_build(first, 'alpha', mode='lexical', word_match='all', include_matched_text=True)
        match = page.hits[0]
        assert page.words_searched == ('alpha',) and match.matched_text is not None
        arguments['new_json'] = {
            'page': page.to_dict(),
            'readiness': index.verify_active().to_dict(),
            'snapshot': index.get_record_snapshot(match.record.key, source=match.record.source).to_dict(),
        }
    runner = Path(__file__).with_name('completion_previous_wheel.py')
    outcome = subprocess.run(  # noqa: S603 - explicit isolated interpreter for the installed-wheel proof
        [str(Path(python).absolute()), '-IB', str(runner)],
        input=json.dumps(arguments),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert outcome.returncode == 0, outcome.stderr
    assert_completion_object(kind, location, service, first)
    assert_completion_object(kind, location, service, second)
    assert_removed(kind, location, service, removal)
    active = index.get_active_manifest()
    assert active is not None and active.build_id == first
    assert index.complete('al').suggestions
    old_build = json.loads(outcome.stdout)['old_build']
    _ = index.activate(old_build)
    assert index.search_page('alpha', mode='lexical').hits
    if kind == 'sqlite':
        assert index.complete('a').suggestions
    else:
        with pytest.raises(IndexCapabilityError, match=r'[Bb]uild again') as error:
            _ = index.complete('a')
        assert error.value.code == 'missing_capability'
        new_build = index.rebuild(old_build).build_id
        assert_completion_object(kind, location, service, new_build)
        _ = index.activate(new_build)
        assert index.complete('a').suggestions
