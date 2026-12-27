"""Which build of ``SemanticIndex`` serves: ``activate``, ``rollback``, ``discard_build`` and ``list_builds``."""

from __future__ import annotations

from typing import Any
from typing import override

import pytest

from index_subject import SOURCE
from index_subject import VERSION
from index_subject import Events
from index_subject import Hooked
from index_subject import admit
from index_subject import built
from index_subject import edit
from index_subject import fail
from index_subject import opened
from index_subject import read
from index_subject import served
from memory_store import Database
from memory_store import MemoryStore
from terminology_semantic_index import catalog
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.store import CatalogConflictError
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.store import StoredCatalog


def held(index: SemanticIndex) -> set[str]:
    return {status.manifest.build_id for status in index.list_builds()}


def active_id(index: SemanticIndex) -> str | None:
    manifest = index.get_active_manifest()
    return None if manifest is None else manifest.build_id


def three(index: SemanticIndex) -> tuple[str, str, str]:
    """Two builds that were activated one after the other, and one that waits."""
    first, second = served(index).build_id, served(index).build_id
    return first, second, built(index).build_id


def test_an_activation_counts_at_once_for_every_handle_and_is_announced_only_as_a_change() -> None:
    database = Database('first')
    events = Events()
    index = opened(MemoryStore(database), on_event=events)
    other = opened(MemoryStore(database))
    first = served(index)
    second = built(index)
    assert other.search_page('alpha').manifest == first
    events.clear()

    activation = index.activate(second.build_id)
    again = index.activate(second.build_id)

    assert activation == again and (activation.manifest, activation.pending) == (second, ())
    assert other.search_page('alpha').manifest == other.get_active_manifest() == second
    assert events.named('index_activated') == [{'build_id': second.build_id, 'releases': {SOURCE: VERSION}}]


def test_without_a_model_builds_are_listed_activated_rolled_back_and_discarded() -> None:
    database = Database('first')
    builder = opened(MemoryStore(database))
    first = served(builder).build_id
    second = built(builder).build_id
    index = SemanticIndex(MemoryStore(database))

    assert index.activate(second).manifest.build_id == second
    assert index.rollback(second).manifest.build_id == first
    third = built(builder).build_id
    index.discard_build(third)

    assert held(index) == {first, second}


@pytest.mark.parametrize('keep', [1, 2])
def test_an_activation_keeps_the_builds_asked_for_and_deletes_every_other_one(keep: int) -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    never = built(index).build_id
    first, second, third = three(index)

    _ = index.activate(third, keep=keep)

    kept = {second, third} if keep == 1 else {first, second, third}
    assert held(index) == set(database.builds) == kept and never not in kept


@pytest.mark.parametrize('keep', ['1', None, 1.5, float('nan'), True, 0], ids=str)
def test_a_number_of_builds_to_keep_that_is_no_whole_one_is_refused(keep: Any) -> None:
    index = opened(MemoryStore(Database('first')))
    first, second, _ = three(index)
    index.activate(second)

    for build in (first, second):  # also for the one that is active already
        with pytest.raises(ValueError, match='keeps at least one earlier build'):
            _ = index.activate(build, keep=keep)


def test_a_failed_removal_does_not_undo_an_activation_and_is_tried_again() -> None:
    database = Database('first')
    store = Hooked(database)
    events = Events()
    index = opened(store, on_event=events)
    first, second, third = three(index)
    store.actions['remove'] = fail(IndexStorageError('down'))

    activation = index.activate(third)

    assert activation.pending == (first,) and active_id(index) == third
    assert [details['build_ids'] for details in events.named('index_build_removal_pending')] == [[first]]
    store.actions = {}
    assert index.activate(third).pending == ()
    assert set(database.builds) == {second, third}


def test_only_an_evaluated_production_build_is_activated() -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    build = built(index, kind='production').build_id

    with pytest.raises(IndexEvaluationError):
        _ = index.activate(build)
    assert index.get_active_manifest() is None and not index.list_builds()[0].admitted

    admit(database, build)
    assert index.list_builds()[0].admitted
    assert index.activate(build).manifest.build_id == active_id(index) == build


@pytest.mark.parametrize('operation', ['activate', 'rollback'])
def test_a_build_that_has_lost_a_record_is_not_made_active(operation: str) -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    first, second, third = three(index)
    _ = index.verify_active()
    target = third if operation == 'activate' else first
    _ = index.search_build(target, 'alpha')  # counted by this handle already
    database.lose_record(target, RecordId('C4', SOURCE))

    with pytest.raises(IndexStorageError):
        _ = index.activate(third) if operation == 'activate' else index.rollback(second)

    assert active_id(index) == second


def test_a_rollback_serves_the_build_before_and_a_repeated_one_changes_nothing() -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    first, second, _ = three(index)

    left = index.rollback(second)
    again = index.rollback(second)

    assert left == again and (left.manifest.build_id, left.pending) == (first, ())
    assert active_id(index) == first
    status = {one.manifest.build_id: one for one in index.list_builds()}
    assert (status[second].withdrawn, status[second].active, status[first].active) == (True, False, True)


def test_the_list_says_of_every_build_what_it_is() -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    first, second, third = three(index)
    started = catalog.Manifest(
        build_id='cd' * 16,
        kind='sample',
        releases=index.list_builds()[0].manifest.releases,
        started_at='2026-01-01T00:00:00Z',
        profile=index.list_builds()[0].manifest.profile,
    )
    edit(database, lambda held_: catalog.start(held_, started))

    status = {one.manifest.build_id: one for one in index.list_builds()}

    assert {key: (one.state, one.active, one.activation, one.abandoned) for key, one in status.items()} == {
        first: ('complete', False, 1, None),
        second: ('complete', True, 2, None),
        third: ('complete', False, None, None),
        started.build_id: ('building', False, None, True),
    }
    assert [status[key].admitted for key in (first, second, third)] == [True, True, True]


def test_discarding_removes_a_build_that_nothing_keeps() -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    first, second, third = three(index)

    index.discard_build(third)

    assert held(index) == set(database.builds) == {first, second}


@pytest.mark.parametrize('which', [0, 1], ids=['kept for rollback', 'active'])
def test_the_active_build_and_a_kept_one_cannot_be_discarded(which: int) -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    builds = three(index)

    with pytest.raises(IndexStateError):
        index.discard_build(builds[which])

    assert held(index) == set(database.builds) == set(builds)


def test_a_change_that_loses_the_race_is_repeated_until_it_wins() -> None:
    database = Database('first')
    store = Hooked(database)
    index = opened(store)
    build = built(index).build_id
    lost = iter(range(9))

    def lose() -> None:
        if next(lost, None) is not None:
            raise CatalogConflictError('lost')

    store.actions['replace'] = lose

    assert index.activate(build).manifest.build_id == active_id(index) == build


def test_a_change_that_keeps_losing_the_race_gives_up_after_ten_repetitions() -> None:
    store = Hooked(Database('first'))
    index = opened(store)
    build = built(index).build_id
    store.actions['replace'] = fail(CatalogConflictError('lost'))
    before = store.replacements

    with pytest.raises(CatalogConflictError, match=' 10 times'):
        _ = index.activate(build)

    assert 10 <= store.replacements - before <= 11 and active_id(index) is None


def test_a_repeated_change_checks_again_what_the_winner_left() -> None:
    database = Database('first')
    store = Hooked(database)
    index = opened(store)
    build = built(index).build_id

    def discarded_meanwhile() -> None:
        store.actions = {}
        edit(database, lambda held_: catalog.discard(held_, build))

    store.actions['replace'] = discarded_meanwhile

    with pytest.raises(IndexStateError):
        _ = index.activate(build)

    assert read(store).active is None


def test_a_step_whose_answer_was_lost_counts_as_done() -> None:
    database = Database('first')
    store = Hooked(database)
    index = opened(store)
    seen: set[str] = set()

    def lose_each_answer_once() -> None:
        assert database.catalog is not None
        document = database.catalog.document
        if document not in seen:
            seen.add(document)
            raise CatalogConflictError('the answer was lost')

    store.actions['replaced'] = lose_each_answer_once

    build = built(index).build_id
    _ = index.activate(build)

    assert held(index) == {build} and active_id(index) == build


def test_an_error_of_the_event_handler_ends_the_call_and_undoes_nothing() -> None:
    database = Database('first')
    build = built(opened(MemoryStore(database))).build_id

    def handler(name: str, details: dict[str, object]) -> None:
        raise LookupError(name)

    with pytest.raises(LookupError):
        _ = opened(MemoryStore(database), on_event=handler).activate(build)

    assert read(MemoryStore(database)).active == build


def test_a_handle_with_another_ranking_cannot_roll_back_to_a_build_it_does_not_admit() -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    other_ranking = Ranking(lexical_weight=0.5, vector_weight=0.5)
    builds: list[str] = []
    for _ in range(2):
        builds.append(built(index, kind='production').build_id)
        admit(database, builds[-1])
        _ = index.activate(builds[-1])
    second = builds[1]

    with pytest.raises(IndexEvaluationError):
        _ = opened(MemoryStore(database), ranking=other_ranking).rollback(second)

    assert active_id(index) == second


class Unsteady(MemoryStore):
    """As a server that shows a change before it is on the disk: ``trouble`` lets every write fail that is seen anyway.

    ``recover`` brings back what was there when the trouble began.
    """

    def __init__(self, database: Database) -> None:
        super().__init__(database)
        self.trouble: bool = False
        self._kept: StoredCatalog | None = None

    def begin(self) -> None:
        self.trouble, self._kept = True, self._db.catalog

    def recover(self) -> None:
        self.trouble, self._db.catalog = False, self._kept

    @override
    def replace_catalog(self, document: str, expected: str | None) -> str:
        version = super().replace_catalog(document, expected)
        if self.trouble:
            raise IndexStorageError('The disk is full')
        return version


def test_changes_that_were_seen_and_lost_do_not_delete_the_build_that_serves() -> None:
    store = Unsteady(Database('m'))
    events = Events()
    index = opened(store, on_event=events)
    first, second, third = three(index)
    store.begin()
    for change in (lambda: index.rollback(second), lambda: index.activate(third)):
        with pytest.raises(IndexStorageError, match='full'):
            _ = change()

    again = index.activate(third)  # finds itself done, and must delete nothing on that word

    assert (again.manifest.build_id, again.pending) == (third, (second,))
    assert [told['build_ids'] for told in events.named('index_build_removal_pending')] == [[second]]
    store.recover()
    assert opened(store).search_page('alpha').manifest.build_id == second
    assert index.rollback(second).manifest.build_id == first


def test_an_activation_that_was_seen_and_lost_leaves_the_builds_that_it_superseded() -> None:
    store = Unsteady(Database('m'))
    index = opened(store)
    first, second, third = three(index)
    store.begin()
    with pytest.raises(IndexStorageError, match='full'):
        _ = index.activate(third)
    with pytest.raises(IndexStorageError, match='full'):
        _ = built(opened(store))  # which removes leftovers before it begins

    store.recover()

    assert index.rollback(second).manifest.build_id == first
    assert index.search_build(third, 'alpha').total == 4


def test_a_removal_takes_the_builds_of_the_catalog_that_it_confirmed() -> None:
    """A change that is lost between the step and the removal has superseded nothing."""
    store = Unsteady(Database('m'))
    index = opened(store)
    first, second, third = three(index)
    store.begin()
    with pytest.raises(IndexStorageError, match='full'):
        _ = index.activate(third)
    seen = read(store)
    store.recover()

    assert index._collection.remove_leftovers(seen) == ()  # pyright: ignore[reportPrivateUsage]

    assert held(index) == {first, second, third}
    assert index.rollback(second).manifest.build_id == first


def test_a_removal_is_confirmed_again_if_another_writer_was_faster() -> None:
    database = Database('m')
    store = Hooked(database)
    index = opened(store)
    first, second, third = three(index)
    store.actions['replaced'] = lambda: store.actions.update(replace=once)

    def once() -> None:
        store.actions.clear()
        edit(database, lambda held: held)

    activation = index.activate(third)

    assert (activation.pending, held(index)) == ((), {second, third})
    assert first not in database.builds
