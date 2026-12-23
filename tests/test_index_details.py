"""What a caller of ``SemanticIndex`` learns from a refusal, and what happens in rare states of a store."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import replace
import sys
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
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexQueryError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import SemanticIndexError
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.words import LONGEST_WORD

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
    'vectors',
    [
        lambda texts: [[] for _ in texts],
        lambda texts: [[1.0] * (1 + number % 2) for number, _ in enumerate(texts)],
        lambda texts: [[1.0]] * (len(texts) - 1),
        lambda texts: [[float('nan')] for _ in texts],
    ],
    ids=['without-width', 'different-widths', 'one-missing', 'not-a-number'],
)
def test_vectors_that_do_not_fit_the_texts_end_the_build(
    vectors: Callable[[list[str]], Sequence[Sequence[float]]],
) -> None:
    index = opened(MemoryStore(Database('m')), Returning(vectors))

    with pytest.raises(IndexCompatibilityError):
        _ = built(index)

    assert index.list_builds() == ()


def test_a_field_of_a_kind_that_the_build_does_not_have_is_damage() -> None:
    database = Database('m')
    index = opened(MemoryStore(database))
    build_id = served(index, [record('C1', 'alpha')]).build_id
    rows = database.builds[build_id].rows
    rows[RecordId('C1', SOURCE)] = replace(
        rows[RecordId('C1', SOURCE)], fields=(replace(rows[RecordId('C1', SOURCE)].fields[0], kind=len(KINDS)),)
    )

    for operation in (lambda: index.search_page('alpha', mode='lexical'), lambda: index.rebuild(build_id)):
        with pytest.raises(IndexStorageError, match=r'^Stored fields have an unknown kind \(memory://m\)$'):
            _ = operation()


def test_a_payload_that_is_no_object_is_damage_and_its_text_is_not_shown() -> None:
    database = Database('m')
    index = opened(MemoryStore(database))
    build_id = served(index, [record('C1', 'alpha')]).build_id
    rows = database.builds[build_id].rows
    for damaged in ('SENTINEL', '["SENTINEL"]'):
        rows[RecordId('C1', SOURCE)] = replace(rows[RecordId('C1', SOURCE)], payload=damaged)

        with pytest.raises(IndexStorageError, match=r'^A stored payload is damaged \(memory://m\)$'):
            _ = index.get_record_snapshot('C1')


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


@pytest.mark.parametrize('step', ['activate', 'rollback', 'discard_build'])
def test_a_step_on_a_collection_that_does_not_exist_is_a_storage_error_and_creates_nothing(step: str) -> None:
    store = MemoryStore(Database('m'))

    with pytest.raises(IndexStorageError, match='does not exist'):
        _ = getattr(SemanticIndex(store), step)('0' * 32)

    assert store.read_catalog() is None


def test_a_build_that_is_removed_before_its_rows_are_created_leaves_no_rows() -> None:
    database = Database('m')

    class Removing(MemoryStore):
        @override
        def create(self, build_id: str, layout: object) -> None:
            edit(database, lambda held: catalog.remove(catalog.discard(held, build_id), build_id))
            super().create(build_id, layout)  # pyright: ignore[reportArgumentType]

    with pytest.raises(IndexStateError):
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
    assert events.named('index_build_removal_pending') == [{'build_ids': [unfinished]}]


MODELS: dict[str, tuple[Model, str]] = {
    'other-model': (Model(model='m2'), 'was embedded with another model than that of the provider$'),
    'other-revision': (Model(revision='r2'), 'with revision hashing-v1 of the model, and the provider has r2$'),
    'no-revision': (Model(revision=None), 'and the provider has one that it does not know$'),
}


@pytest.mark.parametrize(('model', 'message'), MODELS.values(), ids=MODELS)
def test_a_refused_model_is_named_with_the_build(model: Model, message: str) -> None:
    store = MemoryStore(Database('m'))
    build_id = served(opened(store)).build_id

    with pytest.raises(SemanticIndexError, match=rf'^Build {build_id} .*{message}'):
        _ = opened(store, model).verify_active()
