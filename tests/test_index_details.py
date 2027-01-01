"""What a caller of ``SemanticIndex`` learns from a refusal, and what happens in rare states of a store."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import replace
from io import StringIO
import sys
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override

import pytest

from index_subject import KINDS
from index_subject import PROFILE
from index_subject import RELEASE
from index_subject import SOURCE
from index_subject import Events
from index_subject import Hooked
from index_subject import Model
from index_subject import admit
from index_subject import built
from index_subject import edit
from index_subject import fail
from index_subject import opened
from index_subject import read
from index_subject import record
from index_subject import records
from index_subject import served
from memory_store import Database
from memory_store import MemoryStore
from terminology_semantic_index import catalog
from terminology_semantic_index import spool
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexBuildError
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexQueryError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import SemanticIndexError
from terminology_semantic_index.errors import StoreLockedError
from terminology_semantic_index.errors import StoreTimeoutError
from terminology_semantic_index.fusion import MODES
from terminology_semantic_index.fusion import Mode
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import Candidates
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.store import RecordRow
from terminology_semantic_index.store import StoredCatalog
from terminology_semantic_index.words import LONGEST_WORD

if TYPE_CHECKING:
    from pathlib import Path

    from terminology_semantic_index.catalog import Counts

OTHER = 'other-source'
BOTH = replace(PROFILE, policies={SOURCE: TextPolicy(name='p'), OTHER: TextPolicy(name='p')})

REFUSED: dict[str, tuple[Callable[[SemanticIndex], object], str, dict[str, object]]] = {
    'attribute': (
        lambda index: index.search_page('alpha', condition=Filter(any_of={'colour': ('red',)})),
        "The build has no attribute 'colour'",
        {'attributes': ['status']},
    ),
    'window': (
        lambda index: index.search_page('alpha', limit=10, offset=41),
        'Only the first 50 records can be paged',
        {'window': 50},
    ),
    'no-source': (
        lambda index: index.get_record_snapshot('C1'),
        'The build has several sources; name the one of the record',
        {'sources': [SOURCE, OTHER]},
    ),
    'unknown-source': (
        lambda index: index.get_record_snapshot('C1', source='third'),
        "The build does not have the source 'third'",
        {'sources': [SOURCE, OTHER]},
    ),
}


@pytest.mark.parametrize(('ask', 'message', 'details'), REFUSED.values(), ids=REFUSED)
def test_a_refused_question_says_what_can_be_asked(
    ask: Callable[[SemanticIndex], object], message: str, details: dict[str, object]
) -> None:
    index = opened(MemoryStore(Database('m'), window=50))
    supplied = [record('C1', 'alpha', source=SOURCE), record('C1', 'alpha', source=OTHER)]
    manifest = built(index, supplied, [RELEASE, SourceRelease(OTHER, '1')], BOTH)
    _ = index.activate(manifest.build_id)

    with pytest.raises(IndexQueryError) as refused:
        _ = ask(index)

    assert (str(refused.value), refused.value.details) == (message, details)


def test_a_page_has_ten_hits_unless_another_limit_is_asked_for() -> None:
    index = opened(MemoryStore(Database('m')))
    manifest = served(index, [record(f'C{number}', 'alpha') for number in range(12)])

    assert len(index.search_page('alpha').hits) == 10
    assert len(index.search_build(manifest.build_id, 'alpha').hits) == 10


def test_in_a_store_with_a_window_a_match_by_the_exact_text_alone_counts_in_the_total() -> None:
    index = opened(MemoryStore(Database('m'), window=5))
    kinds = (*KINDS, TextKind(name='code', embedded=False, words=False, exact=True))
    supplied = [replace(record('C1', 'alpha'), fields=(('name', 'alpha'), ('code', 'x7'))), record('C2', 'x7 beta')]
    _ = index.activate(built(index, supplied, profile=replace(PROFILE, kinds=kinds)).build_id)

    page = index.search_page('x7', limit=1, mode='lexical')

    assert ([hit.record.key for hit in page.hits], page.total) == (['C1'], 2)


def test_without_numpy_only_word_search_is_offered_and_nothing_is_embedded(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Model()
    index = opened(MemoryStore(Database('m')), model)
    _ = served(index)
    before = model.calls
    monkeypatch.setitem(sys.modules, 'numpy', None)

    assert index.verify_active().modes == ('lexical',)
    with pytest.raises(IndexCapabilityError):
        _ = index.search_page('alpha')
    assert model.calls == before


def test_the_words_that_are_too_long_are_counted_over_all_records() -> None:
    long = 'x' * (LONGEST_WORD + 1)
    index = opened(MemoryStore(Database('m')))

    assert (
        built(index, [record('C1', f'a {long}'), record('C2', f'{long} {long}'), record('C3', 'b')]).words_left_out == 3
    )


class Returning(Model):
    def __init__(self, vectors: Callable[[list[str]], Sequence[Sequence[float]]]) -> None:
        super().__init__()
        self.vectors: Callable[[list[str]], Sequence[Sequence[float]]] = vectors

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        return self.vectors(list(texts))


@pytest.mark.parametrize(
    ('vectors', 'told'),
    [
        (lambda texts: [[] for _ in texts], 'vector dimensions'),
        (lambda texts: [[1.0] * (1 + number % 2) for number, _ in enumerate(texts)], 'vector dimensions'),
        (lambda texts: [[1.0]] * (len(texts) - 1), 'vector count'),
        (lambda texts: [[float('nan')] for _ in texts], 'non-finite'),
    ],
    ids=['without-width', 'different-widths', 'one-missing', 'not-a-number'],
)
def test_vectors_that_do_not_fit_the_texts_end_the_build(
    vectors: Callable[[list[str]], Sequence[Sequence[float]]], told: str
) -> None:
    index = opened(MemoryStore(Database('m')), Returning(vectors))

    with pytest.raises(IndexCompatibilityError, match=told):
        _ = built(index)

    assert index.list_builds() == ()


@pytest.mark.parametrize('kind', [len(KINDS), -1, 'name'])
def test_a_field_of_a_kind_that_the_build_does_not_have_is_damage(kind: Any) -> None:
    database = Database('m')
    index = opened(MemoryStore(database))
    build_id = served(index, [record('C1', 'alpha')]).build_id
    rows = database.builds[build_id].rows
    rows[RecordId('C1', SOURCE)] = replace(
        rows[RecordId('C1', SOURCE)], fields=(replace(rows[RecordId('C1', SOURCE)].fields[0], kind=kind),)
    )

    for operation in (lambda: index.search_page('alpha', mode='lexical'), lambda: index.rebuild(build_id)):
        with pytest.raises(IndexStorageError, match=r'^Stored fields have an unknown kind \(memory://m\)$'):
            _ = operation()
    with pytest.raises(IndexStorageError, match='A stored vector is damaged'):
        _ = list(index.read_vectors(build_id))


def with_texts(row: RecordRow, *texts: tuple[int, str]) -> RecordRow:
    """The row with these kinds and texts in place of its own."""
    return replace(row, fields=tuple(replace(row.fields[0], kind=kind, text=text) for kind, text in texts))


NEVER_WRITTEN: dict[str, Callable[[RecordRow], RecordRow]] = {
    'a NUL in a text': lambda row: with_texts(row, (0, 'al\0pha'), (1, 'beta')),
    'a NUL in a key': lambda row: replace(row, id=RecordId('C\0', SOURCE)),
    'a NUL in a value': lambda row: replace(row, attributes={'status': ('live', 'o\0ld')}),
    'another name of an attribute': lambda row: replace(row, attributes={'statos': ('live',)}),
    'a blank text': lambda row: with_texts(row, (0, 'alpha'), (1, '  ')),
    'a blank key': lambda row: replace(row, id=RecordId(' ', SOURCE)),
    'a long key': lambda row: replace(row, id=RecordId('C' * 3_000, SOURCE)),
    'two texts of a single kind': lambda row: with_texts(row, (0, 'alpha'), (0, 'beta')),
    'a text twice': lambda row: with_texts(row, (1, 'beta'), (1, 'beta')),
    'texts in another order': lambda row: with_texts(row, (1, 'beta'), (0, 'alpha')),
    'no text of the first required kind': lambda row: with_texts(row, (1, 'alpha'), (2, 'beta')),
    'no embedded text': lambda row: with_texts(row, (3, 'alpha'), (3, 'beta')),
}
WITH_CODE = replace(PROFILE, kinds=(*KINDS, TextKind(name='code', embedded=False, exact=True)))


@pytest.mark.parametrize('damaged', NEVER_WRITTEN.values(), ids=NEVER_WRITTEN)
def test_a_stored_record_that_no_build_writes_is_damage_and_reaches_no_other_build(
    damaged: Callable[[RecordRow], RecordRow],
) -> None:
    """Such a record could be missing from the searches of the other build, or pass a filter that excludes it."""
    database = Database('m')
    index = opened(MemoryStore(database))
    build_id = index.build([record('C1', 'alpha', 'beta')], [RELEASE], WITH_CODE, kind='sample').build_id
    rows = database.builds[build_id].rows
    rows[RecordId('C1', SOURCE)] = damaged(rows[RecordId('C1', SOURCE)])

    with pytest.raises(IndexStorageError, match=r'^A stored record is not as a build writes it \(memory://m\)$'):
        _ = index.rebuild(build_id)

    assert [one.manifest.build_id for one in index.list_builds()] == [build_id]


def test_a_rebuild_counts_the_texts_that_need_a_vector() -> None:
    database = Database('m')
    index = opened(MemoryStore(database))
    build_id = index.build([record('C1', 'alpha', 'beta')], [RELEASE], WITH_CODE, kind='sample').build_id
    rows = database.builds[build_id].rows
    rows[RecordId('C1', SOURCE)] = with_texts(rows[RecordId('C1', SOURCE)], (0, 'alpha'), (3, 'beta'))

    with pytest.raises(IndexStorageError, match=r' has lost records or texts \(memory://m\)$'):
        _ = index.rebuild(build_id)


def test_a_store_that_gives_a_record_twice_is_damaged_and_the_caller_is_not_blamed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(Database('m'))
    index = opened(store)
    build_id = served(index, [record('C1', 'alpha'), record('C2', 'beta')]).build_id
    [first, _] = store.scan(build_id)

    def twice(_build_id: str) -> Iterator[RecordRow]:
        yield first
        yield first

    monkeypatch.setattr(store, 'scan', twice)

    with pytest.raises(IndexStorageError, match=r'^A stored record is there twice \(memory://m\)$'):
        _ = index.rebuild(build_id)


@pytest.mark.parametrize('operation', ['rebuild', 'upsert_records'])
def test_a_spool_write_failure_closes_the_store_scan_while_its_error_is_kept(
    monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    store = MemoryStore(Database('m'))
    index = opened(store)
    active = served(index)
    scan, closed = store.scan, False
    disk_full = OSError('No space left on device')

    def tracked_scan(build_id: str) -> Generator[RecordRow]:
        nonlocal closed
        try:
            yield from scan(build_id)
        finally:
            closed = True

    class Full(StringIO):
        @override
        def write(self, text: str, /) -> int:
            raise disk_full

    monkeypatch.setattr(store, 'scan', tracked_scan)
    monkeypatch.setattr(spool, 'TemporaryFile', lambda **_: Full())

    with pytest.raises(OSError) as failed:
        if operation == 'rebuild':
            _ = index.rebuild(active.build_id)
        else:
            _ = index.upsert_records([record('C9', 'delta')], [RELEASE], PROFILE)

    assert failed.value is disk_full
    assert closed, 'the retained error still holds an open scan'


def test_two_earlier_texts_with_the_uses_of_a_required_kind_between_them_do_not_explain_that_it_has_none() -> None:
    kinds = (
        TextKind(name='name', words=False),
        TextKind(name='code', embedded=False),
        TextKind(name='label', required=True),
    )
    database = Database('m')
    index = opened(MemoryStore(database))
    given = SourceRecord('C1', (('name', 'alpha'), ('code', 'beta'), ('label', 'gamma')))
    build_id = index.build([given], [RELEASE], replace(PROFILE, kinds=kinds), kind='sample').build_id
    rows = database.builds[build_id].rows
    row = with_texts(rows[RecordId('C1', SOURCE)], (0, 'alpha'), (0, 'gamma'), (1, 'beta'))
    # As many vectors as before, because the build is counted first.
    rows[RecordId('C1', SOURCE)] = replace(row, fields=(*row.fields[:2], replace(row.fields[2], vector=None)))

    with pytest.raises(IndexStorageError, match='is not as a build writes it'):
        _ = index.rebuild(build_id)


def test_a_later_required_kind_without_a_text_is_damage_if_no_earlier_text_has_all_its_uses() -> None:
    kinds = (TextKind(name='name'), TextKind(name='label', required=True, exact=True))
    database = Database('m')
    index = opened(MemoryStore(database))
    given = SourceRecord('C1', (('name', 'alpha'), ('name', 'beta'), ('label', 'alpha')))
    build_id = index.build([given], [RELEASE], replace(PROFILE, kinds=kinds), kind='sample').build_id
    rows = database.builds[build_id].rows
    rows[RecordId('C1', SOURCE)] = with_texts(rows[RecordId('C1', SOURCE)], (0, 'alpha'), (0, 'beta'), (0, 'gamma'))

    with pytest.raises(IndexStorageError, match='is not as a build writes it'):
        _ = index.rebuild(build_id)


@pytest.mark.parametrize('exact', [True, False], ids=['more uses', 'the same uses'])
def test_a_text_that_a_later_required_kind_shares_is_no_damage(exact: bool) -> None:
    """It is stored once, under the first of its kinds, so the required kind can have none of its own."""
    kinds = (TextKind(name='name', exact=exact), TextKind(name='label', required=True))
    index = opened(MemoryStore(Database('m')))
    given = SourceRecord('C1', (('name', 'alpha'), ('label', 'alpha')))
    first = index.build([given], [RELEASE], replace(PROFILE, kinds=kinds), kind='sample')

    assert index.rebuild(first.build_id).counts == first.counts


def test_a_payload_that_is_no_object_is_damage_and_its_text_is_not_shown() -> None:
    database = Database('m')
    index = opened(MemoryStore(database))
    build_id = served(index, [record('C1', 'alpha')]).build_id
    rows = database.builds[build_id].rows
    for damaged in ('SENTINEL', '["SENTINEL"]', '{"n": NaN}', '{"n": 1e999}'):
        rows[RecordId('C1', SOURCE)] = replace(rows[RecordId('C1', SOURCE)], payload=damaged)

        for operation in (lambda: index.get_record_snapshot('C1'), lambda: index.rebuild(build_id)):
            with pytest.raises(IndexStorageError, match=r'^A stored payload is damaged \(memory://m\)$'):
                _ = operation()


def test_a_build_that_is_superseded_and_removed_while_it_is_read_raises() -> None:
    database = Database('m')
    index, other = opened(MemoryStore(database)), opened(MemoryStore(database))
    first = served(index)

    def remove_first() -> None:
        for _ in range(2):
            _ = served(other)

    _ = index.search_page('alpha')
    database.during_next_read(remove_first)

    with pytest.raises(IndexStateError, match=first.build_id):
        _ = index.search_page('alpha')
    assert first.build_id not in read(MemoryStore(database)).builds


def test_an_unknown_revision_is_reported_with_the_one_that_serves() -> None:
    database, events = Database('m'), Events()
    build_id = served(opened(MemoryStore(database), Model(revision=None))).build_id

    _ = opened(MemoryStore(database), Model(revision='r2'), on_event=events).verify_active()

    assert events.named('index_model_revision_unknown') == [{'build_id': build_id, 'runtime_revision': 'r2'}]


def test_a_rollback_returns_to_a_production_build_that_this_ranking_admits() -> None:
    database = Database('m')
    index = opened(MemoryStore(database))
    production: list[str] = []
    for _ in range(2):
        production.append(built(index, kind='production').build_id)
        admit(database, production[-1])
        _ = index.activate(production[-1])

    assert index.rollback(production[1]).manifest.build_id == production[0]


def test_the_earlier_of_two_retrieval_times_is_found_across_time_zones() -> None:
    index = opened(MemoryStore(Database('m')))
    early, late = '2026-01-02T09:00:00+09:00', '2026-01-02T01:00:00+00:00'
    _ = index.upsert_records(records(), [replace(RELEASE, retrieved_at=late)], PROFILE)

    updated = index.upsert_records([record('C9', 'delta')], [replace(RELEASE, retrieved_at=early)], PROFILE)

    assert updated.releases[0].retrieved_at == early


@pytest.mark.parametrize(
    'step', ['activate', 'rollback', 'discard_build', 'search_page', 'verify_active', 'list_builds']
)
def test_a_collection_that_does_not_exist_has_a_code_of_its_own_and_is_not_created(step: str) -> None:
    """So that an application can tell the time before the first build from a damaged store."""
    store = MemoryStore(Database('m'))
    arguments = () if step in {'verify_active', 'list_builds'} else ('0' * 32,)

    with pytest.raises(IndexStorageError, match='does not exist') as refused:
        _ = getattr(SemanticIndex(store), step)(*arguments)

    assert refused.value.code == 'no_collection'
    assert str(refused.value) == f'The collection does not exist ({store.location})'
    assert store.read_catalog() is None


def test_a_missing_collection_of_opensearch_can_also_be_one_that_was_lost() -> None:
    """Only there: nobody else needs a right to tell the two apart, and the words confused who used another store."""

    def send(method: str, path: str, body: bytes | None) -> tuple[int, bytes]:
        return 404, b'{"error": {"type": "index_not_found_exception"}, "status": 404}'

    with pytest.raises(IndexStorageError, match='indices:monitor/stats') as refused:
        _ = SemanticIndex(OpenSearchStore(send, 'terms')).list_builds()

    assert refused.value.code == 'no_collection'


def test_a_build_that_is_removed_before_its_rows_are_created_leaves_no_rows() -> None:
    database = Database('m')

    class Removing(MemoryStore):
        @override
        def create(self, build_id: str, layout: object) -> None:
            edit(database, lambda held: catalog.remove(catalog.discard(held, build_id), build_id))
            super().create(build_id, layout)  # pyright: ignore[reportArgumentType]

    with pytest.raises(IndexStateError, match=r'Build [0-9a-f]{32} was discarded'):
        _ = built(opened(Removing(database)))

    assert database.builds == {}


def test_a_clean_up_that_cannot_reach_the_catalog_reports_the_build() -> None:
    database, events = Database('m'), Events()
    store = Hooked(database)

    def lose_the_database() -> None:
        store.actions['replace'] = fail(IndexStorageError('gone'))
        raise KeyboardInterrupt

    store.actions['finish'] = lose_the_database
    with pytest.raises(KeyboardInterrupt):
        _ = built(opened(store, on_event=events))

    (unfinished,) = read(MemoryStore(database)).builds
    assert events.named('index_build_removal_pending') == [{'build_ids': [unfinished], 'reasons': {unfinished: 'gone'}}]


MODELS: dict[str, tuple[Model, str, dict[str, object]]] = {
    'other-model': (
        Model(model='m2', similarity='dot'),
        'was embedded with another model than that of the provider: '
        "model 'hashing-128' and not 'm2', similarity 'cosine' and not 'dot'$",
        {
            'model': {'build': 'hashing-128', 'provider': 'm2'},
            'similarity': {'build': 'cosine', 'provider': 'dot'},
        },
    ),
    'other-revision': (
        Model(revision='r2'),
        'with revision hashing-v1 of the model, and the provider has r2$',
        {'revision': {'build': 'hashing-v1', 'provider': 'r2'}},
    ),
    'no-revision': (
        Model(revision=None),
        'and the provider has one that it does not know$',
        {'revision': {'build': 'hashing-v1', 'provider': None}},
    ),
}


@pytest.mark.parametrize(('model', 'message', 'differs'), MODELS.values(), ids=MODELS)
def test_a_refused_model_is_named_with_the_build_and_what_differs(
    model: Model, message: str, differs: dict[str, object]
) -> None:
    store = MemoryStore(Database('m'))
    build_id = served(opened(store)).build_id

    with pytest.raises(SemanticIndexError, match=rf'^Build {build_id} .*{message}') as refused:
        _ = opened(store, model).verify_active()

    assert refused.value.details == {'build_id': build_id, 'differences': differs}


class OneCursor(MemoryStore):
    """A store with one cursor, as ``store.py`` allows: a second call ends the iterator that is still open."""

    def __init__(self, database: Database) -> None:
        super().__init__(database)
        self.reading: bool = False

    @override
    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        self.reading = True
        return self._fields(super().words(build_id, words, condition))

    def _fields(self, fields: Generator[tuple[RecordId, int, float]]) -> Generator[tuple[RecordId, int, float]]:
        for field in fields:
            if not self.reading:
                return
            yield field

    @override
    def exact(self, build_id: str, name: str, condition: Filter, limit: int) -> Mapping[RecordId, int]:
        self.reading = False
        return super().exact(build_id, name, condition, limit)


def test_word_search_asks_nothing_else_while_it_reads_the_fields() -> None:
    index = opened(OneCursor(Database('m')))
    _ = served(index)

    assert index.search_page('alpha', mode='lexical').total == 4


@pytest.mark.parametrize('failure', ['handler', 'store'])
def test_the_first_error_of_a_build_is_raised_whatever_the_clean_up_does(failure: str) -> None:
    store = Hooked(Database('m'))
    store.actions['finish'] = fail(LookupError('first'))
    store.actions['remove'] = fail(IndexStorageError('second') if failure == 'handler' else OSError('second'))

    def handler(name: str, _details: dict[str, object]) -> None:
        if name == 'index_build_removal_pending':
            raise ZeroDivisionError

    with pytest.raises(LookupError, match='first') as raised:
        _ = built(opened(store, on_event=handler))

    (note,) = raised.value.__notes__
    assert note == f'The clean-up failed too: {"ZeroDivisionError" if failure == "handler" else "OSError"}'


def test_a_build_that_is_completed_while_the_list_is_made_is_not_called_abandoned() -> None:
    database = Database('m')
    index = opened(MemoryStore(database))
    _ = built(index)
    finished = read(MemoryStore(database))
    (build_id,) = finished.builds
    begun = replace(finished.builds[build_id].manifest, counts=None, embedding=None, words_left_out=None, texts=None)
    edit(database, lambda _: catalog.Catalog(builds={build_id: catalog.Build(manifest=begun)}))

    class Completing(MemoryStore):
        @override
        def is_abandoned(self, build_id: str) -> bool | None:
            edit(database, lambda _: finished)
            return build_id in finished.builds

    (status,) = SemanticIndex(Completing(database)).list_builds()

    assert (status.state, status.abandoned) == ('complete', None)


def test_a_change_of_the_profile_while_records_are_read_does_not_reach_the_build() -> None:
    profile = replace(PROFILE)
    index = opened(MemoryStore(Database('m')))

    def supplied() -> Iterable[SourceRecord]:
        yield record('C1', 'alpha')
        cast('dict[str, TextPolicy]', profile.policies)[OTHER] = TextPolicy(name='p')
        yield record('C2', 'beta', source=OTHER)

    with pytest.raises(IndexBuildError, match='names a source that the build does not have'):
        _ = built(index, supplied(), profile=profile)


def test_a_first_build_that_is_refused_has_nothing_to_clean_up() -> None:
    events = Events()
    index = opened(MemoryStore(Database('m')), on_event=events)

    with pytest.raises(IndexBuildError, match='text policy'):
        _ = built(index, releases=[SourceRelease('third', '1')], supplied=[record('C1', 'a', source=SOURCE)])

    assert events == []


def test_a_sample_that_became_active_before_its_update_failed_is_not_reported_for_removal() -> None:
    database, events = Database('m'), Events()
    store = Hooked(database)
    index = opened(store, on_event=events)
    store.actions['replaced'] = lambda: (
        fail(KeyboardInterrupt())() if read(MemoryStore(database)).active is not None else None
    )

    with pytest.raises(KeyboardInterrupt):
        _ = index.upsert_records(records(), [RELEASE], PROFILE)

    assert index.search_page('alpha').total == 4
    assert events.named('index_build_removal_pending') == []


def test_a_failed_removal_is_reported_with_its_reason() -> None:
    database, events = Database('m'), Events()
    store = Hooked(database)
    index = opened(store, on_event=events)
    build_id = built(index).build_id
    store.actions['remove'] = fail(IndexStorageError('locked'))

    index.discard_build(build_id)

    assert events.named('index_build_removal_pending') == [{'build_ids': [build_id], 'reasons': {build_id: 'locked'}}]


@pytest.mark.parametrize('step', ['activate', 'rebuild'])
def test_a_complete_build_that_the_store_no_longer_has_is_damage(step: str) -> None:
    database = Database('m')
    index = opened(MemoryStore(database))
    build_id = built(index).build_id
    del database.builds[build_id]

    with pytest.raises(IndexStorageError, match=f'The store has lost build {build_id}'):
        _ = getattr(index, step)(build_id)


class Shouting(str):
    """A text that shows itself as another one, as a member of ``class Status(str, Enum)`` does."""

    __slots__ = ()

    @override
    def __str__(self) -> str:
        return 'NAME'

    @override
    def __format__(self, _spec: str) -> str:
        return 'NAME'


def texts_in(value: object) -> Iterator[str]:  # noqa: C901 - one case for each kind of argument
    match value:
        case str():
            yield value
        case Mapping():
            yield from texts_in([*value, *value.values()])
        case Filter():
            yield from texts_in([value.any_of, value.none_of])
        case RecordRow():
            yield from texts_in([value.id, value.payload, value.attributes, value.fields])
        case tuple() | list():
            for one in value:
                yield from texts_in(one)
        case _:
            pass


class PlainOnly(MemoryStore):
    """A store that notes each text that it is given and that is not simply a text."""

    def __init__(self, database: Database) -> None:
        super().__init__(database)
        self.odd: list[str] = []

    def _note(self, *values: object) -> None:
        self.odd += [text for value in values for text in texts_in(value) if type(text) is not str]

    @override
    def write(self, build_id: str, rows: Sequence[RecordRow]) -> None:
        self._note(rows)
        super().write(build_id, rows)

    @override
    def exact(self, build_id: str, name: str, condition: Filter, limit: int) -> Mapping[RecordId, int]:
        self._note(name, condition)
        return super().exact(build_id, name, condition, limit)

    @override
    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Any:
        self._note(words, condition)
        return super().words(build_id, words, condition)

    @override
    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        self._note(words, condition)
        return super().candidates(build_id, words, vector, condition)

    @override
    def read(self, build_id: str, records: Iterable[RecordId]) -> Mapping[RecordId, str]:
        asked = list(records)
        self._note(asked)
        return super().read(build_id, asked)


class Hiding(str):
    """A text that says nothing of what it holds."""

    __slots__ = ()

    @override
    def encode(self, encoding: str = '', errors: str = '') -> bytes:
        return b'x'

    @override
    def __len__(self) -> int:
        return 1

    @override
    def strip(self, *_: Any) -> str:
        return 'x'


@pytest.mark.parametrize('content', ['a\0b', 'a\ud800'])
def test_a_text_cannot_hide_what_no_store_can_hold(content: str) -> None:
    index, hidden = opened(MemoryStore(Database('m'))), Hiding(content)
    good = record('C1', 'alpha')

    for bad in (
        replace(good, key=hidden),
        replace(good, source=hidden),
        replace(good, fields=(('name', hidden),)),
        replace(good, attributes={'status': (hidden,)}),
        replace(good, key=Hiding('')),
    ):
        with pytest.raises(IndexBuildError):
            _ = built(index, [bad])
    _ = served(index)
    for asked, condition in (
        (hidden, Filter()),
        (Hiding('a' * 10_001), Filter()),
        ('a', Filter(any_of={'status': (hidden,)})),
    ):
        with pytest.raises(IndexQueryError):
            _ = index.search_page(asked, condition=condition)


def test_every_text_of_a_caller_reaches_the_store_as_its_content() -> None:
    odd = Shouting
    store = PlainOnly(Database('m'))
    index = opened(store)
    given = SourceRecord(
        odd('K1'),
        ((odd('name'), odd('alpha')),),
        payload={odd('a'): odd('b')},
        source=odd(SOURCE),
        attributes={odd('status'): (odd('Active'),)},
    )
    index.activate(index.build([given], [SourceRelease(odd(SOURCE), odd('1'))], PROFILE, kind='sample').build_id)
    condition = Filter(any_of={odd('status'): (odd('Active'),)}, none_of={odd('status'): (odd('Old'),)})

    for mode in MODES:
        page = index.search_page(odd('alpha'), mode=mode, condition=condition)
        assert [hit.record.key for hit in page.hits] == ['K1']
    found = index.get_record_snapshot(odd('K1'), source=odd(SOURCE)).record

    assert found is not None and found.payload == {'a': 'b'}
    assert store.odd == []


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
@pytest.mark.parametrize('stored', ['v1', None])
def test_a_model_that_changes_while_it_embeds_the_query_gives_no_answer(mode: Mode, stored: str | None) -> None:
    class Reloaded(Model):
        reloads: bool = False

        @override
        def embed_query(self, text: str) -> Sequence[float]:
            if self.reloads:
                self.revision = 'another'
            return super().embed_query(text)

    model = Reloaded(revision=stored)
    index = opened(MemoryStore(Database('m')), model)
    build_id = built(index).build_id
    index.activate(build_id)
    model.revision = 'v1'  # which a build of an unknown revision accepts
    _ = index.search_page('alpha', mode=mode)
    model.reloads = True

    with pytest.raises(IndexCompatibilityError, match=f'^Build {build_id} ' if stored else '^The model changed'):
        _ = index.search_page('alpha', mode=mode)


def test_a_sample_of_an_unknown_revision_is_not_embedded_for_an_update_with_a_known_one() -> None:
    database, model = Database('m'), Model()
    sample = opened(MemoryStore(database), Model(revision=None)).upsert_records(records(), [RELEASE], PROFILE)

    with pytest.raises(IndexCompatibilityError, match=f'^Sample {sample.build_id} has vectors of another model'):
        _ = opened(MemoryStore(database), model).upsert_records([record('C9', 'delta')], [RELEASE], PROFILE)

    assert model.calls == 0


def test_a_sample_is_not_extended_with_vectors_of_another_width() -> None:
    database = Database('m')
    sample = opened(MemoryStore(database), Model(8, model='m')).upsert_records(records(), [RELEASE], PROFILE)

    with pytest.raises(IndexCompatibilityError, match=f'^Sample {sample.build_id} has vectors of another model'):
        _ = opened(MemoryStore(database), Model(16, model='m')).upsert_records(records(), [RELEASE], PROFILE)

    assert set(read(MemoryStore(database)).builds) == {sample.build_id}


def test_a_query_vector_of_another_width_is_refused() -> None:
    database = Database('m')
    build_id = served(opened(MemoryStore(database), Model(8, model='m'))).build_id

    with pytest.raises(IndexCompatibilityError, match='16 numbers and not 8') as refused:
        _ = opened(MemoryStore(database), Model(16, model='m')).search_page('alpha')

    assert refused.value.details == {
        'build_id': build_id,
        'differences': {'dimensions': {'build': 8, 'provider': 16}},
    }


def test_the_store_prepares_the_attributes_of_the_profile() -> None:
    database = Database('m')
    build_id = built(opened(MemoryStore(database))).build_id

    assert database.builds[build_id].layout.attributes == ('status',)


@pytest.mark.parametrize('key', ['\ud800', 'C1\0'])
def test_a_key_that_no_store_can_hold_belongs_to_no_record(tmp_path: Path, key: str) -> None:
    index = opened(SqliteStore(tmp_path / 'index.sqlite3'))
    _ = served(index)

    assert index.get_record_snapshot(key).record is None


def test_a_build_that_someone_removes_while_it_is_activated_is_gone_and_not_damaged() -> None:
    database = Database('m')
    build_id = built(opened(MemoryStore(database))).build_id

    class Late(MemoryStore):
        @override
        def counts(self, build_id: str) -> catalog.Counts:
            SemanticIndex(MemoryStore(database)).discard_build(build_id)
            return super().counts(build_id)

    with pytest.raises(BuildGoneError):
        _ = SemanticIndex(Late(database)).activate(build_id)


@pytest.mark.parametrize('operation', [lambda index: index.list_builds(), lambda index: index.activate('0' * 32)])
def test_a_damaged_catalog_is_reported_with_its_collection(operation: Callable[[SemanticIndex], object]) -> None:
    store = MemoryStore(Database('m'))
    _ = store.replace_catalog('SENTINEL', None)

    with pytest.raises(IndexStorageError, match=r'^The stored catalog is damaged \(memory://m\)$'):
        _ = operation(SemanticIndex(store))


def test_a_build_without_a_model_is_refused_before_any_record_is_read() -> None:
    unread = iter([record('C1', 'alpha')])

    with pytest.raises(IndexCapabilityError):
        _ = built(SemanticIndex(MemoryStore(Database('m'))), unread)

    assert len(list(unread)) == 1


def test_a_record_of_a_source_that_the_build_does_not_have_is_damage() -> None:
    database = Database('m')
    index = opened(MemoryStore(database))
    build_id = served(index, [record('C1', 'alpha')]).build_id
    rows = database.builds[build_id].rows
    foreign = RecordId('C1', OTHER)
    rows[foreign] = replace(rows.pop(RecordId('C1', SOURCE)), id=foreign)

    for operation in (lambda: index.search_page('alpha'), lambda: index.rebuild(build_id)):
        with pytest.raises(IndexStorageError, match=r'^Stored records have an unknown source \(memory://m\)$'):
            _ = operation()


@pytest.mark.parametrize('kind', [StoreLockedError, StoreTimeoutError])
def test_a_lock_and_a_timeout_keep_their_code_if_the_catalog_cannot_be_read_after_it_either(
    kind: type[IndexStorageError],
) -> None:
    database = Database('m')
    build_id = built(opened(MemoryStore(database))).build_id

    class Locked(MemoryStore):
        was_locked: bool = False

        @override
        def read_catalog(self) -> StoredCatalog | None:
            if self.was_locked:
                raise IndexStorageError('gone away')
            return super().read_catalog()

        @override
        def counts(self, build_id: str) -> Counts:
            self.was_locked = True
            raise kind('locked')

    with pytest.raises(kind):
        _ = opened(Locked(database)).search_build(build_id, 'alpha')
