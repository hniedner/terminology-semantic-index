"""Making builds with ``SemanticIndex``: ``build``, ``rebuild``, ``upsert_records`` and what an interruption leaves."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterator
from contextlib import closing
from dataclasses import replace
from datetime import UTC
from datetime import datetime
import json
import sqlite3
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override

import pytest

from index_subject import KINDS
from index_subject import PROFILE
from index_subject import RELEASE
from index_subject import SOURCE
from index_subject import VERSION
from index_subject import Compactable
from index_subject import Events
from index_subject import Hooked
from index_subject import Model
from index_subject import admit
from index_subject import built
from index_subject import edit
from index_subject import fail
from index_subject import made_by
from index_subject import opened
from index_subject import read
from index_subject import record
from index_subject import records
from index_subject import served
from memory_store import Database
from memory_store import MemoryStore
from terminology_semantic_index import catalog
from terminology_semantic_index.catalog import Counts
from terminology_semantic_index.catalog import Embedding
from terminology_semantic_index.catalog import Manifest
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexBuildError
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import SemanticIndexError
from terminology_semantic_index.fusion import MODES
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import Layout
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.store import RecordRow
from terminology_semantic_index.words import ANALYSER

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from terminology_semantic_index.catalog import BuildState
    from terminology_semantic_index.evaluation_sets import EvaluationSet
    from terminology_semantic_index.store import RecordRow

LEFT = 'ab' * 16
STARTED = Manifest(
    build_id=LEFT, kind='sample', releases=(RELEASE,), started_at='2026-01-01T00:00:00Z', profile=PROFILE
)
EARLY, LATE = '2026-01-03T00:00:00Z', '2026-01-04T00:00:00+00:00'


def listed(index: SemanticIndex) -> dict[str, str]:
    return {status.manifest.build_id: status.state for status in index.list_builds()}


def leave_a_build(database: Database) -> None:
    """A build that is still building, as a builder that was killed leaves it."""
    edit(database, lambda held: catalog.start(held, STARTED))
    MemoryStore(database).create(LEFT, Layout(attributes=('status',), dimensions=128, similarity='cosine'))


def test_a_build_is_for_production_unless_it_is_called_a_sample() -> None:
    index = opened(MemoryStore(Database('m')))

    assert index.build(records(), [RELEASE], PROFILE).kind == 'production'


CODE = TextKind(name='code', embedded=False, words=False, exact=True)


def test_repeated_text_keeps_one_field_that_searches_both_as_a_name_and_by_words(tmp_path: Path) -> None:
    kinds = (CODE, TextKind(name='label', words=True), TextKind(name='alias', words=True, exact=True))
    profile = replace(PROFILE, kinds=kinds)
    entry = replace(record('C1', 'red cell'), fields=tuple((kind.name, 'red cell') for kind in kinds))
    index = opened(SqliteStore(tmp_path / 'index.sqlite3'))
    _ = served(index, [entry], profile=profile)

    assert index.search_page('red', mode='lexical').total == 1
    [hit] = index.search_page('red', mode='lexical', names_only=True).hits
    assert (hit.record.key, hit.matched_on) == ('C1', 'alias')
    [suggestion] = index.complete('re', match='word_starts').suggestions
    assert (suggestion.key, suggestion.text) == ('C1', 'red cell')


@pytest.mark.parametrize('step', ['build', 'rebuild', 'upsert_records'])
def test_a_build_counts_the_texts_of_each_kind_and_names_the_kinds_of_which_no_record_has_one(step: str) -> None:
    database, events = Database('m'), Events()
    coded = replace(PROFILE, kinds=(*KINDS, CODE))
    first = replace(record('C1', 'alpha'), fields=(('name', 'alpha'), ('synonym', 'a'), ('synonym', 'aa')))
    index = opened(MemoryStore(database), on_event=events)

    made = served(index, [first, record('C2', 'beta')], profile=coded)
    if step == 'rebuild':
        made = index.rebuild(made.build_id)
    elif step == 'upsert_records':
        made = index.upsert_records([record('C2', 'gamma')], [RELEASE], coded)

    assert made.texts == {'name': 2, 'synonym': 2, 'definition': 0, 'code': 0}
    (stored,) = [one.manifest for one in index.list_builds() if one.manifest.build_id == made.build_id]
    assert stored == made
    assert events.named('index_kinds_without_texts')[-1] == {
        'build_id': made.build_id,
        'kinds': ['definition', 'code'],
    }


def test_a_build_with_a_text_of_every_kind_reports_no_kind_without_texts() -> None:
    events = Events()

    manifest = built(opened(MemoryStore(Database('m')), on_event=events))

    assert manifest.texts == {'name': 4, 'synonym': 4, 'definition': 4}
    assert events.named('index_kinds_without_texts') == []


def test_a_build_is_complete_searchable_by_its_id_and_not_active() -> None:
    index = opened(MemoryStore(Database('first')))

    manifest = built(index)

    assert (manifest.kind, manifest.releases, manifest.profile) == ('sample', (RELEASE,), PROFILE)
    assert manifest.counts == Counts(records=4, fields=12, vectors=12)
    assert manifest.embedding == Embedding(
        provider='hashing', model='hashing-128', revision='hashing-v1', dimensions=128, similarity='cosine'
    )
    assert listed(index) == {manifest.build_id: 'complete'}
    assert index.get_active_manifest() is None
    assert index.search_build(manifest.build_id, 'alpha').manifest == manifest


@pytest.mark.parametrize('retrieved', [EARLY, '2026-01-03T02:00:00+02:00', None])
def test_a_build_keeps_the_retrieval_time_of_a_release_also_after_a_rebuild(retrieved: str | None) -> None:
    index = opened(MemoryStore(Database('first')))
    release = replace(RELEASE, retrieved_at=retrieved)

    manifest = built(index, releases=(release,))

    assert manifest.releases == index.rebuild(manifest.build_id).releases == (release,)


def test_a_release_subclass_can_be_built_and_served_with_its_release_metadata() -> None:
    class SuppliedRelease(SourceRelease):
        __slots__ = ()

    index = opened(MemoryStore(Database('first')))
    date, retrieved_at = '2026-01-02', '2026-01-03T02:00:00+02:00'
    release = SuppliedRelease(SOURCE, VERSION, date, retrieved_at)

    manifest = built(index, [record('C1', 'alpha', source=SOURCE)], releases=(release,))
    _ = index.activate(manifest.build_id)
    snapshot = index.get_record_snapshot('C1', source=SOURCE)

    assert snapshot.manifest.build_id == manifest.build_id
    (stored,) = snapshot.manifest.releases
    assert (stored.source, stored.version, stored.date, stored.retrieved_at) == (SOURCE, VERSION, date, retrieved_at)
    assert snapshot.record is not None
    assert (snapshot.record.key, snapshot.record.source, snapshot.record.release) == ('C1', SOURCE, VERSION)


def test_a_long_key_that_is_there_twice_is_shown_in_part() -> None:
    twice = [record('K' * 1_500, 'alpha'), record('K' * 1_500, 'beta')]

    with pytest.raises(IndexBuildError, match='supplied twice') as refused:
        _ = built(opened(MemoryStore(Database('m'))), twice)

    assert len(str(refused.value)) < 400


@pytest.mark.parametrize(
    ('supplied', 'release', 'told'),
    [
        (records(), SourceRelease('', VERSION), 'source and a version'),
        (records(), SourceRelease(SOURCE, ' '), 'source and a version'),
        (records(), replace(RELEASE, retrieved_at='yesterday'), 'ISO 8601'),
        (records(), replace(RELEASE, retrieved_at=cast('Any', 7)), 'texts'),
        (records(), replace(RELEASE, date=cast('Any', 7)), 'texts'),
        (records(), replace(RELEASE, version=cast('Any', 7)), 'texts'),
        (records(), replace(RELEASE, retrieved_at='2026-01-03T00:00:00'), 'time zone'),
        ([], RELEASE, 'records'),
        ([record('C1', 'alpha'), record('C1', 'beta', source=SOURCE)], RELEASE, f"'C1' of '{SOURCE}'"),
    ],
    ids=[
        'no source',
        'no version',
        'not a time',
        'time no text',
        'date no text',
        'version no text',
        'no time zone',
        'no records',
        'one key twice',
    ],
)
def test_refused_input_leaves_no_build(supplied: list[SourceRecord], release: SourceRelease, told: str) -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    before = built(index).build_id

    with pytest.raises(IndexBuildError, match=told):
        _ = built(index, supplied, (release,))

    assert listed(index) == {before: 'complete'}
    assert list(database.builds) == [before]


@pytest.mark.parametrize(
    'error',
    [IndexStorageError('disk full'), RuntimeError('model'), KeyboardInterrupt()],
    ids=lambda e: type(e).__name__,
)
def test_an_interrupted_build_leaves_nothing_and_raises_what_interrupted_it(error: BaseException) -> None:
    database = Database('first')
    store = Hooked(database)
    store.actions['finish'] = fail(error)
    index = opened(store)

    with pytest.raises(type(error)) as raised:
        _ = built(index)

    assert raised.value is error
    assert listed(index) == {} and database.builds == {}


def test_a_failed_clean_up_keeps_the_first_error_reports_the_build_and_the_next_build_removes_it() -> None:
    database = Database('first')
    store = Hooked(database)
    error = RuntimeError('model')
    store.actions = {'finish': fail(error), 'remove': fail(IndexStorageError('still down'))}
    events = Events()
    index = opened(store, on_event=events)

    with pytest.raises(RuntimeError) as raised:
        _ = built(index)

    assert raised.value is error
    (left,) = database.builds
    assert [details['build_ids'] for details in events.named('index_build_removal_pending')] == [[left]]
    store.actions = {}
    after = built(index).build_id
    assert listed(index) == {after: 'complete'} and list(database.builds) == [after]


@pytest.mark.parametrize('operation', ['build', 'rebuild', 'upsert_records'])
def test_without_a_model_nothing_is_built_or_written(operation: str) -> None:
    database = Database('first')
    build = served(opened(MemoryStore(database))).build_id
    before = database.catalog
    index = SemanticIndex(MemoryStore(database))
    calls: dict[str, Callable[[], object]] = {
        'build': lambda: built(index),
        'rebuild': lambda: index.rebuild(build),
        'upsert_records': lambda: index.upsert_records(records(), (RELEASE,), PROFILE),
    }

    with pytest.raises(IndexCapabilityError, match='embedding provider'):
        _ = calls[operation]()

    assert database.catalog == before and list(database.builds) == [build]


@pytest.mark.parametrize('operation', ['evaluate', 'rebuild', 'upsert_records'])
def test_without_a_model_that_is_said_before_what_else_is_wrong_with_the_call(operation: str) -> None:
    builder = opened(MemoryStore(Database('first')))
    _ = served(builder)
    index = SemanticIndex(builder.store)
    unknown = '0' * 32
    calls: dict[str, Callable[[], object]] = {
        'evaluate': lambda: index.evaluate(unknown, cast('EvaluationSet', object())),
        'rebuild': lambda: index.rebuild(unknown),
        'upsert_records': lambda: index.upsert_records([], (RELEASE,), PROFILE),
    }

    with pytest.raises(IndexCapabilityError):
        _ = calls[operation]()


def test_a_rebuild_of_a_build_that_lost_a_text_is_refused_and_leaves_no_build() -> None:
    class Shortened(MemoryStore):
        loses: bool = False

        @override
        def scan(self, build_id: str) -> Generator[RecordRow]:
            rows = super().scan(build_id)
            return (replace(row, fields=row.fields[:1]) for row in rows) if self.loses else rows

    store = Shortened(Database('m'))
    index = opened(store)
    old = served(index, [record('C1', 'alpha', 'beta'), record('C2', 'gamma')]).build_id
    store.loses = True

    with pytest.raises(IndexStorageError, match=f'^Build {old} has lost records or texts') as refused:
        _ = index.rebuild(old)

    assert refused.value.location == store.location

    assert [status.manifest.build_id for status in index.list_builds()] == [old]


@pytest.mark.parametrize('wrong', ['2026-01', None])
def test_what_is_no_release_is_refused(wrong: Any) -> None:
    with pytest.raises(IndexBuildError, match='must be a SourceRelease'):
        _ = opened(MemoryStore(Database('m'))).build([record('C1', 'alpha')], [wrong], PROFILE, kind='sample')


@pytest.mark.parametrize('operation', ['build', 'upsert_records'])
@pytest.mark.parametrize(
    ('records', 'profile', 'told'),
    [
        (None, PROFILE, 'The records of a build must be a list, or another collection, of SourceRecord'),
        (5, PROFILE, 'The records of a build must be a list, or another collection, of SourceRecord'),
        ([], None, 'The profile of a build must be a Profile'),
        ([], {'kinds': []}, 'The profile of a build must be a Profile'),
    ],
)
def test_records_and_a_profile_of_another_type_are_refused_by_name(
    operation: str, records: Any, profile: Any, told: str
) -> None:
    index = opened(MemoryStore(Database('m')))

    with pytest.raises(IndexBuildError, match=told):
        _ = getattr(index, operation)(records, [RELEASE], profile)


class ByPosition:
    """What Python can go through although it only has positions."""

    def __init__(self, *held: object) -> None:
        self.held: tuple[object, ...] = held

    def __getitem__(self, position: int) -> object:
        return self.held[position]


@pytest.mark.parametrize('operation', ['build', 'upsert_records'])
def test_records_releases_and_kinds_can_be_collections_that_only_have_positions(operation: str) -> None:
    index = opened(MemoryStore(Database('m')))
    profile = replace(PROFILE, kinds=cast('Any', ByPosition(*PROFILE.kinds)))

    made = getattr(index, operation)(ByPosition(record('C1', 'alpha')), ByPosition(RELEASE), profile)

    assert (made.counts.records, made.releases, made.profile) == (1, (RELEASE,), PROFILE)


@pytest.mark.parametrize('operation', ['build', 'upsert_records'])
def test_records_that_are_handed_out_only_at_the_first_request_are_all_built(operation: str) -> None:
    class HandedOut:
        """As the rows of a database can be."""

        def __init__(self) -> None:
            self.held: list[SourceRecord] = [record('C1', 'alpha'), record('C2', 'beta')]

        def __iter__(self) -> Iterator[SourceRecord]:
            held, self.held = self.held, []
            return iter(held)

    made = getattr(opened(MemoryStore(Database('m'))), operation)(HandedOut(), [RELEASE], PROFILE)

    assert made.counts.records == 2


@pytest.mark.parametrize('ranking', ['x', None, 0.5])
def test_a_ranking_of_another_type_is_refused_before_anything_is_asked(ranking: Any) -> None:
    with pytest.raises(ValueError, match='The ranking of an index must be a Ranking'):
        _ = SemanticIndex(MemoryStore(Database('m')), ranking=ranking)


class ReadOnce(list[Any]):
    """It has a length, and gives what it holds only once."""

    def __next__(self) -> Any:
        if not self:
            raise StopIteration
        return self.pop()

    @override
    def __iter__(self) -> Any:
        return self


class OnlyALength:
    def __len__(self) -> int:
        return 1


@pytest.mark.parametrize(
    'releases',
    [lambda: iter([RELEASE]), lambda: ReadOnce([RELEASE]), OnlyALength, lambda: RELEASE, lambda: None],
    ids=['read once', 'read once with a length', 'only a length', 'a single one', 'none'],
)
def test_releases_that_are_no_list_are_refused_and_the_error_says_so(releases: Callable[[], Any]) -> None:
    with pytest.raises(IndexBuildError, match='The releases of a build must be a list of SourceRelease'):
        _ = opened(MemoryStore(Database('m'))).build([record('C1', 'alpha')], releases(), PROFILE, kind='sample')


def test_a_rebuild_with_another_model_holds_the_same_records_under_a_new_id(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    supplied = [record(f'K{number:03}', f'name {number}', f'other {number}') for number in range(200)]
    first = served(opened(store), supplied)
    model = Model(64)
    index = opened(store, model)

    second = index.rebuild(first.build_id)

    assert second.build_id != first.build_id
    assert second.counts == first.counts == Counts(records=200, fields=400, vectors=400)
    assert second.embedding is not None and (second.embedding.model, second.embedding.dimensions) == ('hashing-64', 64)
    page = index.search_build(second.build_id, 'name 7', condition=Filter(any_of={'status': ('Active',)}))
    assert (page.hits[0].record.key, page.hits[0].score, page.hits[0].record.payload['label']) == (
        'K007',
        1.0,
        'name 7',
    )
    assert opened(store).get_active_manifest() == first


def test_a_long_build_reports_its_progress_every_16_batches() -> None:
    events = Events()
    index = opened(MemoryStore(Database('first')), on_event=events)

    build = built(index, (record(f'K{number}', f'name {number}') for number in range(2049))).build_id

    assert events.named('index_embedding_progress') == [
        {'build_id': build, 'records': 1024},
        {'build_id': build, 'records': 2048},
    ]


@pytest.mark.parametrize('state', ['discarded', 'superseded'])
def test_the_start_of_a_build_removes_builds_whose_removal_was_interrupted(state: BuildState) -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    old = built(index).build_id
    edit(database, lambda held: replace(held, builds={old: replace(held.builds[old], state=state)}))

    new = built(index).build_id

    assert listed(index) == {new: 'complete'} and list(database.builds) == [new]


def test_the_start_of_a_build_removes_what_a_dead_builder_left() -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    old = built(index).build_id
    leave_a_build(database)

    new = built(index).build_id

    assert set(listed(index)) == set(database.builds) == {old, new}


def test_the_start_of_a_build_leaves_one_whose_builder_runs() -> None:
    database = Database('first')
    events = Events()
    index = opened(MemoryStore(database), on_event=events)
    _ = built(index)
    leave_a_build(database)

    with MemoryStore(database).lease(LEFT):
        _ = built(index)

    assert listed(index)[LEFT] == 'building' and LEFT in database.builds
    assert events.named('index_build_unfinished') == []


def test_a_build_of_which_the_store_cannot_tell_is_reported_with_its_age_and_kept() -> None:
    database = Database('first')
    events = Events()
    index = opened(MemoryStore(database, tells=False), on_event=events)
    _ = built(index)
    leave_a_build(database)

    _ = built(index)

    (details,) = events.named('index_build_unfinished')
    assert (details['build_id'], details['started_at']) == (LEFT, STARTED.started_at)
    age = details['age_seconds']
    assert isinstance(age, int | float) and age > 0
    assert listed(index)[LEFT] == 'building' and LEFT in database.builds


def test_a_build_that_is_completed_at_the_moment_it_looks_dead_is_not_touched() -> None:
    database = Database('first')

    class Completing(MemoryStore):
        def is_abandoned(self, build_id: str) -> bool | None:
            if build_id == LEFT:
                done = replace(
                    STARTED,
                    counts=Counts(records=0, fields=0, vectors=0),
                    embedding=Embedding(
                        provider='hashing', model='hashing-128', revision=None, dimensions=128, similarity='cosine'
                    ),
                    words_left_out=0,
                    texts=dict.fromkeys(('name', 'synonym', 'definition'), 0),
                )
                edit(database, lambda held: catalog.complete(held, done))
            return True

    index = opened(Completing(database))
    _ = built(index)
    leave_a_build(database)

    _ = built(index)

    assert listed(index)[LEFT] == 'complete' and LEFT in database.builds


def test_a_build_that_is_discarded_while_it_runs_raises_and_leaves_nothing() -> None:
    database = Database('first')
    store = Hooked(database)

    def discard() -> None:
        (build,) = read(MemoryStore(database)).builds
        edit(database, lambda held: catalog.discard(held, build))

    store.actions['finish'] = discard
    index = opened(store)

    with pytest.raises(IndexStateError):
        _ = built(index)

    assert listed(index) == {} and database.builds == {}


def test_a_build_whose_rows_the_store_lost_is_not_completed() -> None:
    database = Database('first')
    store = Hooked(database)

    def lose() -> None:
        (build,) = database.builds
        database.lose_record(build, RecordId('C4', SOURCE))

    store.actions['finish'] = lose
    index = opened(store)

    with pytest.raises(IndexStorageError):
        _ = built(index)

    assert listed(index) == {} and database.builds == {}


def labels(index: SemanticIndex, *keys: str) -> list[object]:
    found = [index.get_record_snapshot(key).record for key in keys]
    return [None if one is None else one.payload['label'] for one in found]


def upsert(index: SemanticIndex, supplied: list[SourceRecord], release: SourceRelease = RELEASE) -> Manifest:
    return index.upsert_records(supplied, (release,), PROFILE)


def test_a_first_sample_update_activates_a_new_sample() -> None:
    index = opened(MemoryStore(Database('first')))
    _ = built(index)

    manifest = upsert(index, [record('C9', 'nine')])

    assert manifest.kind == 'sample' and index.get_active_manifest() == manifest
    assert index.search_page('nine').total == 1


def test_a_sample_update_adds_and_replaces_records_and_the_last_of_one_key_counts() -> None:
    index = opened(MemoryStore(Database('first')))
    base = served(index)

    manifest = upsert(index, [record('C1', 'draft'), record('C9', 'nine'), record('C1', 'final')])

    assert manifest.build_id != base.build_id and index.get_active_manifest() == manifest
    assert manifest.counts is not None and manifest.counts.records == 5
    assert labels(index, 'C1', 'C3', 'C9') == ['final', 'beta', 'nine']
    assert index.rollback(manifest.build_id).manifest == base


def test_a_sample_update_of_another_version_starts_a_new_sample() -> None:
    index = opened(MemoryStore(Database('first')))
    _ = served(index)

    manifest = upsert(index, [record('C9', 'nine')], SourceRelease(SOURCE, 'release/b'))

    assert manifest.counts is not None and manifest.counts.records == 1
    assert labels(index, 'C1', 'C9') == [None, 'nine']


@pytest.mark.parametrize(
    ('held', 'given', 'kept'),
    [(EARLY, LATE, EARLY), (LATE, EARLY, EARLY), (None, EARLY, None), (EARLY, None, None)],
    ids=['held earlier', 'given earlier', 'held missing', 'given missing'],
)
def test_a_sample_update_keeps_the_earlier_retrieval_time_or_none(
    held: str | None, given: str | None, kept: str | None
) -> None:
    index = opened(MemoryStore(Database('first')))
    _ = served(index, releases=(replace(RELEASE, retrieved_at=held),))

    manifest = upsert(index, [record('C9', 'nine')], replace(RELEASE, retrieved_at=given))

    assert [release.retrieved_at for release in manifest.releases] == [kept]


@pytest.mark.parametrize('date', ['2026-01-02', ''])
def test_a_sample_update_uses_an_explicit_new_date_for_the_same_release(date: str) -> None:
    index = opened(MemoryStore(Database('first')))
    _ = served(index, releases=(replace(RELEASE, date='2026-01-01'),))

    manifest = upsert(index, [record('C9', 'nine')], replace(RELEASE, date=date))

    assert [release.date for release in manifest.releases] == [date]


@pytest.mark.parametrize(
    ('model', 'profile'),
    [
        (Model(), Profile(kinds=KINDS, policies={SOURCE: TextPolicy(name='reference-2')}, attributes=('status',))),
        (Model(model='other'), PROFILE),
        (Model(64, model='hashing-128'), PROFILE),
    ],
    ids=['another profile', 'another model', 'another width'],
)
def test_a_sample_update_that_does_not_fit_the_active_sample_is_refused(model: Model, profile: Profile) -> None:
    database = Database('first')
    base = served(opened(MemoryStore(database)))
    index = opened(MemoryStore(database), model)

    with pytest.raises(SemanticIndexError, match=base.build_id):
        _ = index.upsert_records([record('C9', 'nine')], (RELEASE,), profile)

    assert listed(index) == {base.build_id: 'complete'} and list(database.builds) == [base.build_id]


def test_a_sample_update_never_replaces_a_production_build() -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    production = built(index, kind='production').build_id
    admit(database, production)
    _ = index.activate(production)
    supplied: list[str] = []

    def incoming() -> Iterator[SourceRecord]:
        supplied.append('C9')
        yield record('C9', 'nine')

    with pytest.raises(IndexEvaluationError, match=production):
        _ = index.upsert_records(incoming(), (RELEASE,), PROFILE)

    assert supplied == []
    assert listed(index) == {production: 'complete'} and list(database.builds) == [production]


def test_a_sample_update_that_meets_another_activation_raises_and_disappears() -> None:
    database = Database('first')
    other = opened(MemoryStore(database))
    base = served(other)
    competing = built(other).build_id
    store = Hooked(database)

    def activate_the_other() -> None:
        _ = other.activate(competing)

    store.actions['finish'] = activate_the_other

    with pytest.raises(IndexStateError):
        _ = upsert(opened(store), [record('C9', 'nine')])

    assert set(listed(other)) == set(database.builds) == {base.build_id, competing}
    assert read(store).active == competing


def test_a_build_says_when_it_started_in_utc_and_a_rebuild_has_its_own_start() -> None:
    index = opened(MemoryStore(Database('first')))
    before = datetime.now(UTC).replace(microsecond=0)

    first = built(index)
    second = index.rebuild(first.build_id)

    moments = [datetime.fromisoformat(one.started_at) for one in (first, second)]
    assert [moment.utcoffset() for moment in moments] == [UTC.utcoffset(None)] * 2
    assert before <= moments[0] <= moments[1] <= datetime.now(UTC)


def test_a_rebuild_of_a_production_build_is_a_production_build_that_needs_its_own_evaluation() -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    original = built(index, kind='production').build_id
    admit(database, original)

    rebuilt = index.rebuild(original)

    assert rebuilt.kind == 'production'
    with pytest.raises(IndexEvaluationError):
        _ = index.activate(rebuilt.build_id)
    assert index.get_active_manifest() is None


@pytest.mark.parametrize(
    'release',
    [SourceRelease(f'{SOURCE}\0', VERSION), SourceRelease(SOURCE, 'a\0b'), SourceRelease(SOURCE, '\ud800')],
    ids=['NUL in the source', 'NUL in the version', 'surrogate in the version'],
)
@pytest.mark.parametrize('operation', ['build', 'upsert_records'])
def test_a_release_that_no_store_can_hold_is_refused_before_anything_is_embedded(
    operation: str, release: SourceRelease
) -> None:
    database = Database('first')
    model = Model()
    index = opened(MemoryStore(database), model)

    with pytest.raises(IndexBuildError, match='NUL character or a lone surrogate'):
        _ = getattr(index, operation)([record('C1', 'alpha')], (release,), PROFILE)

    assert (model.calls, database.catalog, database.builds) == (0, None, {})


@pytest.mark.parametrize(
    ('wrong', 'message'),
    [
        ({'payload': {'n': float('nan')}}, "Record 'C2' has a payload that is not JSON"),
        ({'key': 'C' * 3_000}, "Record 'CCC.*' has a key that has more than 2,048 bytes together with its source"),
    ],
    ids=['payload', 'long-key'],
)
@pytest.mark.parametrize('operation', ['build', 'upsert_records'])
def test_a_record_that_cannot_be_indexed_is_refused_before_the_model_is_asked_for_its_batch(
    operation: str, wrong: dict[str, Any], message: str
) -> None:
    database = Database('first')
    model = Model()
    index = opened(MemoryStore(database), model)
    supplied = [record('C1', 'alpha'), replace(record('C2', 'beta'), **wrong)]

    with pytest.raises(IndexBuildError, match=message):
        _ = getattr(index, operation)(supplied, (RELEASE,), PROFILE)

    assert (model.calls, database.builds) == (0, {})


def test_a_sample_update_without_records_is_refused_and_keeps_the_sample() -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    base = served(index)
    before = database.catalog

    with pytest.raises(IndexBuildError, match='No records were provided'):
        _ = upsert(index, [])

    assert database.catalog == before and list(database.builds) == [base.build_id]


@pytest.mark.parametrize('operation', ['build', 'upsert_records'])
def test_what_a_dead_builder_of_another_source_left_does_not_block_a_build(operation: str) -> None:
    database = Database('first')
    store = MemoryStore(database)
    _ = store.replace_catalog(catalog.encode(catalog.start(catalog.Catalog(), STARTED)), None)
    store.create(LEFT, Layout(attributes=('status',), dimensions=128, similarity='cosine'))
    index = opened(store)
    profile = replace(PROFILE, policies={'other-source': TextPolicy(name='p')})

    manifest = getattr(index, operation)([record('C1', 'alpha')], (SourceRelease('other-source', '1'),), profile)

    assert list(listed(index)) == list(database.builds) == [manifest.build_id]


DETAILED = Profile(
    kinds=(*KINDS, TextKind(name='code', embedded=False, words=False, exact=True)),
    policies={'one': TextPolicy(name='p'), 'two': TextPolicy(name='p')},
    attributes=('status', 'semantic_type'),
)
RELEASES = (SourceRelease('one', '1'), SourceRelease('two', '2'))


def detailed(key: str, source: str, name: str) -> SourceRecord:
    return SourceRecord(
        key,
        (('code', f'{key} code'), ('synonym', f'{name} twin'), ('name', name), ('synonym', 'Other')),
        payload={'z': 'é\u2028\n', 'a': [None, 1.5, {'b': True}], 'from': source},
        source=source,
        attributes={'semantic_type': ('y', 'x'), 'status': ('live',)},
    )


@pytest.mark.parametrize('width', [1, 128])
def test_an_emptied_vector_is_damage_when_the_vectors_are_read(tmp_path: Path, width: int) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    index = opened(store, Model(width))
    build_id = served(index, [record('C1', 'alpha')]).build_id
    with closing(sqlite3.connect(store.path)) as connection, connection:
        assert connection.execute("UPDATE vectors SET vector = x''").rowcount

    with pytest.raises(IndexStorageError, match='A stored vector is damaged'):
        _ = list(index.read_vectors(build_id))


@pytest.mark.parametrize(
    'statement',
    [
        "UPDATE fields SET text = 'al' || char(0) || 'pha'",
        "UPDATE attributes SET value = 'li' || char(0) || 've'",
    ],
    ids=['text', 'attribute'],
)
def test_a_rebuild_takes_no_damaged_text_from_a_file(tmp_path: Path, statement: str) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    index = opened(store)
    build_id = served(index, [replace(record('C1', 'alpha'), attributes={'status': ['live']})]).build_id
    with closing(sqlite3.connect(store.path)) as connection, connection:
        assert connection.execute(statement).rowcount

    with pytest.raises(IndexStorageError) as damaged:
        _ = index.rebuild(build_id)

    assert damaged.value.location == store.location
    assert [one.manifest.build_id for one in index.list_builds()] == [build_id]


def held_rows(store: SqliteStore, build: str) -> list[RecordRow]:
    return list(store.scan(build))


def test_a_rebuild_keeps_the_payload_bytes_texts_and_attributes_of_every_record(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    index = opened(store)
    supplied = [detailed('C1', 'one', 'alpha'), detailed('C1', 'two', 'beta'), detailed('C2', 'one', 'gamma')]
    first = built(index, supplied, RELEASES, DETAILED).build_id

    second = index.rebuild(first).build_id

    assert held_rows(store, second) == held_rows(store, first)
    assert len(held_rows(store, second)) == 3
    for query in ('alpha', 'C1 code'):
        assert index.search_build(second, query).hits == index.search_build(first, query).hits


def test_a_sample_update_replaces_by_source_and_key_and_keeps_every_other_record(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    index = opened(store)
    supplied = [detailed('C1', 'one', 'alpha'), detailed('C1', 'two', 'beta'), detailed('C2', 'one', 'gamma')]
    first = index.upsert_records(supplied, RELEASES, DETAILED).build_id
    before = held_rows(store, first)

    second = index.upsert_records([detailed('C1', 'one', 'delta')], RELEASES, DETAILED).build_id

    after = held_rows(store, second)
    assert [(row.id.key, row.id.source) for row in after] == [('C1', 'one'), ('C1', 'two'), ('C2', 'one')]
    assert after[1:] == before[1:]
    assert [field.text for field in after[0].fields] == ['delta', 'delta twin', 'Other', 'C1 code']


@pytest.mark.parametrize('operation', ['rebuild', 'upsert_records'])
def test_the_records_of_a_build_that_has_lost_one_are_not_copied(operation: str) -> None:
    database = Database('first')
    base = served(opened(MemoryStore(database))).build_id
    database.lose_record(base, RecordId('C4', SOURCE))
    model = Model()
    index = opened(MemoryStore(database), model)
    before = database.catalog

    with pytest.raises(IndexStorageError, match=f'Build {base} has lost rows'):
        _ = index.rebuild(base) if operation == 'rebuild' else upsert(index, [record('C9', 'nine')])

    assert (model.calls, database.catalog, list(database.builds)) == (0, before, [base])


def test_a_handle_that_has_read_one_build_still_notices_that_another_has_lost_a_record() -> None:
    database = Database('first')
    builder = opened(MemoryStore(database))
    _ = served(builder)
    second = built(builder).build_id
    database.lose_record(second, RecordId('C4', SOURCE))
    index = opened(MemoryStore(database))
    _ = index.search_page('alpha')

    with pytest.raises(IndexStorageError, match=f'Build {second} has lost rows'):
        _ = index.search_build(second, 'alpha')


class RemovedAfterScan(MemoryStore):
    """A scan that reads the whole snapshot, as a database does, while someone removes the build."""

    def __init__(self, database: Database, removal: Callable[[], None]) -> None:
        super().__init__(database)
        self.removal: Callable[[], None] = removal

    @override
    def scan(self, build_id: str) -> Generator[RecordRow]:
        rows = list(super().scan(build_id))
        self.removal()
        yield from rows


@pytest.mark.parametrize('operation', ['rebuild', 'upsert_records'])
def test_a_copy_of_a_build_that_is_removed_while_it_is_read_is_refused(operation: str) -> None:
    database = Database('first')
    other = opened(MemoryStore(database))
    base = served(other).build_id
    model = Model()

    def supersede() -> None:
        for _ in range(2):
            _ = served(other)

    index = opened(RemovedAfterScan(database, supersede), model)

    with pytest.raises(IndexStateError, match=f'Build {base} was removed while it was read'):
        _ = index.rebuild(base) if operation == 'rebuild' else upsert(index, [record('C9', 'nine')])

    assert model.calls == 0
    assert base not in listed(other) and len(listed(other)) == 2


@pytest.mark.parametrize('operation', ['build', 'upsert_records'])
def test_a_collection_that_disappeared_is_not_silently_begun_anew(tmp_path: Path, operation: str) -> None:
    path = tmp_path / 'index.sqlite3'
    index = opened(SqliteStore(path))
    _ = served(index)
    path.unlink()

    with pytest.raises(IndexStorageError, match='has disappeared'):
        _ = getattr(index, operation)(records(), [RELEASE], PROFILE)

    assert not path.exists()


@pytest.mark.parametrize('read', ['search_page', 'verify_active', 'list_builds', 'get_active_manifest'])
def test_a_collection_that_disappeared_is_damage_for_who_has_read_it_and_not_a_missing_one(read: str) -> None:
    """Otherwise a service would say "not built yet" when its index was deleted."""
    database = Database('m')
    index = opened(MemoryStore(database))
    _ = served(index)
    database.catalog = None

    with pytest.raises(IndexStorageError, match='has disappeared') as refused:
        _ = getattr(index, read)(*(['alpha'] if read == 'search_page' else []))

    assert refused.value.code == 'storage'
    assert index.store.location in str(refused.value)


def test_a_collection_that_disappears_at_the_start_of_a_build_is_not_begun_anew() -> None:
    database = Database('m')
    store = Hooked(database)
    index = opened(store)
    _ = served(index)
    leave_a_build(database)
    edit(database, lambda held: catalog.discard(held, LEFT))

    def lose() -> None:
        database.catalog = None

    store.actions['remove'] = lose  # after the look at the other builds, before this one is listed
    with pytest.raises(IndexStorageError, match='has disappeared'):
        _ = built(index)

    assert database.catalog is None


def test_a_collection_that_an_activation_has_seen_is_not_begun_anew_either() -> None:
    database = Database('m')
    build_id = served(opened(MemoryStore(database))).build_id
    index = opened(MemoryStore(database))
    _ = index.activate(build_id)
    database.catalog = None

    with pytest.raises(IndexStorageError, match='has disappeared'):
        _ = built(index)


# Giving back the space of a finished build.

NOT_COMPACTED = 'index_build_not_compacted'
MAKING = ['build', 'rebuild', 'upsert_records']


def make(index: SemanticIndex, operation: str, sample: str) -> Manifest:
    """One of the three ways to make a build, on a collection whose active sample is ``sample``."""
    calls: dict[str, Callable[[], Manifest]] = {
        'build': lambda: built(index),
        'rebuild': lambda: index.rebuild(sample),
        'upsert_records': lambda: upsert(index, [record('C9', 'nine')]),
    }
    return calls[operation]()


def two_samples(index: SemanticIndex) -> tuple[str, str]:
    """A sample that is kept for a rollback, which the next sample update supersedes, and the active one."""
    return served(index).build_id, upsert(index, [record('C8', 'eight')]).build_id


@pytest.mark.parametrize('operation', MAKING)
def test_a_new_build_is_compacted_once_when_it_is_complete_and_what_it_superseded_is_gone(operation: str) -> None:
    store = Compactable(Database('first'))
    index = opened(store)
    old, active = two_samples(index)
    store.compacted.clear()

    new = make(index, operation, active).build_id

    remaining = {active, new} if operation == 'upsert_records' else {old, active, new}
    assert store.compacted == [(new, 'complete', remaining)]


@pytest.mark.parametrize('operation', MAKING)
def test_a_store_that_cannot_give_back_space_makes_builds_as_before_and_says_nothing(operation: str) -> None:
    events = Events()
    index = opened(MemoryStore(Database('first')), on_event=events)
    _, active = two_samples(index)

    new = make(index, operation, active).build_id

    assert listed(index)[new] == 'complete'
    assert events.named(NOT_COMPACTED) == []


@pytest.mark.parametrize('operation', MAKING)
def test_a_build_whose_space_cannot_be_given_back_is_returned_complete_and_the_reason_is_told_once(
    operation: str,
) -> None:
    store, events = Compactable(Database('first')), Events()
    index = opened(store, on_event=events)
    _, active = two_samples(index)
    store.actions['compact'] = fail(IndexStorageError('the merge did not end'))
    events.clear()

    manifest = make(index, operation, active)

    assert listed(index)[manifest.build_id] == 'complete'
    assert index.search_build(manifest.build_id, 'alpha').total > 0
    assert events.named(NOT_COMPACTED) == [{'build_id': manifest.build_id, 'reason': 'the merge did not end'}]


@pytest.mark.parametrize('operation', MAKING)
def test_a_build_that_another_process_removed_before_its_space_was_given_back_is_no_event_and_no_error(
    operation: str,
) -> None:
    store, events = Compactable(Database('first')), Events()
    index = opened(store, on_event=events)
    _, active = two_samples(index)
    store.actions['compact'] = fail(BuildGoneError('removed meanwhile'))
    store.compacted.clear()
    events.clear()

    manifest = make(index, operation, active)

    assert [build for build, _, _ in store.compacted] == [manifest.build_id]
    assert events.named(NOT_COMPACTED) == []


@pytest.mark.parametrize('operation', MAKING)
def test_an_interrupt_while_space_is_given_back_is_raised_and_the_build_stays_complete_with_its_rows(
    operation: str,
) -> None:
    database = Database('first')
    store = Compactable(database)
    index = opened(store)
    _, active = two_samples(index)
    interrupt = KeyboardInterrupt()
    store.actions['compact'] = fail(interrupt)
    store.compacted.clear()

    with pytest.raises(KeyboardInterrupt) as raised:
        _ = make(index, operation, active)

    assert raised.value is interrupt
    [(new, _, _)] = store.compacted
    assert listed(index)[new] == 'complete' and database.builds[new].rows
    assert index.search_build(new, 'alpha').total > 0


@pytest.mark.parametrize('kind', ['prod', 'Sample', '', None])
def test_a_wrong_kind_of_build_is_refused_before_anything_is_stored_or_embedded(kind: Any) -> None:
    database, model = Database('m'), Model()
    index = opened(MemoryStore(database), model)

    with pytest.raises(ValueError) as refused:
        _ = built(index, kind=kind)

    assert 'production' in str(refused.value) and 'sample' in str(refused.value)
    assert (model.calls, MemoryStore(database).read_catalog()) == (0, None)


@pytest.mark.parametrize('lost', ['words', 'vectors', 'attributes'])
def test_a_probe_notices_that_a_table_of_an_sqlite_file_is_gone(tmp_path: Path, lost: str) -> None:
    """Also of a build whose rows this index has counted before."""
    path = tmp_path / 'index.sqlite3'
    index = opened(SqliteStore(path))
    build_id = served(index).build_id
    assert index.verify_active().modes == MODES
    table = f'fts_{build_id}' if lost == 'words' else lost

    with closing(sqlite3.connect(path)) as conn, conn:
        _ = conn.execute(f'DROP TABLE {table}')

    with pytest.raises(IndexStorageError):
        _ = index.verify_active()


@pytest.mark.parametrize(
    ('version', 'affected'),
    [
        ((3, 37, 2), True),
        ((3, 44, 5), True),
        ((3, 44, 6), False),
        ((3, 45, 0), True),
        ((3, 46, 1), True),
        ((3, 50, 6), True),
        ((3, 50, 7), False),
        ((3, 51, 0), True),
        ((3, 51, 2), True),
        ((3, 51, 3), False),
        ((3, 53, 0), False),
    ],
)
def test_a_build_tells_the_operator_of_a_sqlite_that_can_damage_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: tuple[int, int, int], affected: bool
) -> None:
    monkeypatch.setattr(sqlite3, 'sqlite_version_info', version)
    monkeypatch.setattr(sqlite3, 'sqlite_version', '.'.join(map(str, version)))
    events = Events()
    index = opened(SqliteStore(tmp_path / 'index.sqlite3'), on_event=events)

    build = built(index)

    told = events.named('index_store_at_risk')
    assert len(told) == affected
    if affected:
        assert events[0] == ('index_store_at_risk', told[0]), 'before the work'
        assert told[0]['build_id'] == build.build_id
        assert '.'.join(map(str, version)) in str(told[0]['reason']) and 'WAL' in str(told[0]['reason'])


def rules_in(database: Database) -> dict[str, object]:
    """The rule for words of each build, as the stored catalog has it."""
    assert database.catalog is not None
    builds = json.loads(database.catalog.document)['builds']
    return {build_id: build['manifest'].get('words') for build_id, build in builds.items()}


@pytest.mark.parametrize('step', ['build', 'rebuild', 'upsert_records'])
def test_every_new_build_has_the_rule_for_words_from_its_first_entry_on(step: str) -> None:
    database = Database('m')
    store = Hooked(database)
    index = opened(store)
    first = served(index).build_id
    seen: list[dict[str, object]] = []
    store.actions['replaced'] = lambda: seen.append(rules_in(database))

    if step == 'build':
        made = built(index)
    elif step == 'rebuild':
        made = index.rebuild(first)
    else:
        made = index.upsert_records([record('C5', 'delta')], [RELEASE], PROFILE)

    entries = [rules[made.build_id] for rules in seen if made.build_id in rules]
    assert len(entries) >= 2 and set(entries) == {ANALYSER}  # begun, and completed
    assert made.to_dict().get('words') == ANALYSER


def with_old_words(database: Database, build_id: str) -> None:
    """Store for the first record what the first rule gave for a name with a soft hyphen: two words, and the sign."""
    rows = database.builds[build_id].rows
    identity = RecordId('C1', SOURCE)
    name, *others = rows[identity].fields
    old = replace(name, words=('co', 'operate'), name='co\u00adoperate')
    rows[identity] = replace(rows[identity], fields=(old, *others))


@pytest.mark.parametrize('rule', [None, 'words-1', 'words-3'])
@pytest.mark.parametrize('step', ['rebuild', 'upsert_records'])
def test_a_build_of_another_rule_for_words_is_made_again_with_that_of_today(step: str, rule: str | None) -> None:
    database = Database('m')
    index = opened(MemoryStore(database))
    old = served(index, [record('C1', 'co\u00adoperate'), record('C2', 'beta')]).build_id
    with_old_words(database, old)
    made_by(database, old, rule)

    if step == 'rebuild':
        made = index.activate(index.rebuild(old).build_id).manifest
    else:
        made = index.upsert_records([record('C3', 'gamma')], [RELEASE], PROFILE)

    assert made.build_id != old and rules_in(database)[made.build_id] == ANALYSER
    page = index.search_page('cooperate', mode='lexical')
    assert ([hit.record.key for hit in page.hits], page.manifest.build_id) == (['C1'], made.build_id)
