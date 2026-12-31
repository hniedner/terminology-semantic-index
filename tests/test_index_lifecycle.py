"""Which build of ``SemanticIndex`` serves: ``activate``, ``rollback``, ``discard_build`` and ``list_builds``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override

import pytest

from index_subject import ORIGINAL
from index_subject import PROFILE
from index_subject import RELEASE
from index_subject import SOURCE
from index_subject import VERSION
from index_subject import Events
from index_subject import Hooked
from index_subject import admit
from index_subject import built
from index_subject import edit
from index_subject import fail
from index_subject import made_by
from index_subject import opened
from index_subject import read
from index_subject import record
from index_subject import served
from memory_store import Database
from memory_store import MemoryStore
from terminology_semantic_index import catalog
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import StoreTimeoutError
from terminology_semantic_index.evaluation_sets import read_questions
from terminology_semantic_index.evaluation_sets import read_set
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.store import CatalogConflictError
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.store import StoredCatalog
from terminology_semantic_index.words import ANALYSER

if TYPE_CHECKING:
    from pathlib import Path

    from terminology_semantic_index.catalog import BuildKind
    from terminology_semantic_index.evaluation_sets import EvaluationSet
    from terminology_semantic_index.evaluation_sets import Questions
    from terminology_semantic_index.fusion import Mode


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
    assert events.named('index_activated') == [
        {'build_id': second.build_id, 'releases': {SOURCE: VERSION}, 'superseded_build_ids': []}
    ]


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


def test_an_activation_announces_only_newly_superseded_builds_in_catalog_order_before_deletion() -> None:
    database = Database('first')
    store = Hooked(database)
    writer = opened(store)
    earlier_removal, kept, active = three(writer)
    store.actions['remove'] = fail(IndexStorageError('temporarily unable to remove'))
    assert writer.activate(active).pending == (earlier_removal,)
    discarded = built(writer).build_id
    writer.discard_build(discarded)
    waiting = built(writer).build_id
    target = built(writer).build_id

    # This catalog is valid but was not serialized in ID order. Keep the expected order distinct from a sorted list.
    newly_superseded = sorted((kept, waiting), reverse=True)
    stored = store.read_catalog()
    assert stored is not None
    document = json.loads(stored.document)
    ordered = [earlier_removal, discarded, *newly_superseded, active, target]
    document['builds'] = {key: document['builds'][key] for key in ordered}
    _ = store.replace_catalog(json.dumps(document), stored.version)
    store.actions.clear()

    reported: list[tuple[dict[str, object], str | None, set[str], set[str]]] = []

    def observe(name: str, details: dict[str, object]) -> None:
        if name == 'index_activated':
            superseded = {one.manifest.build_id for one in writer.list_builds() if one.state == 'superseded'}
            reported.append((dict(details), active_id(writer), superseded, set(database.builds)))

    reader = opened(store, on_event=observe)

    assert reader.activate(target).pending == ()

    [(details, advertised_active, superseded, rows_present)] = reported
    assert advertised_active == target
    assert superseded == {earlier_removal, *newly_superseded}
    assert rows_present == set(ordered)
    assert set(database.builds) == {active, target}
    assert details == {'build_id': target, 'releases': {SOURCE: VERSION}, 'superseded_build_ids': newly_superseded}


def test_the_first_sample_upsert_announces_an_empty_superseded_list() -> None:
    events = Events()
    index = opened(MemoryStore(Database('first')), on_event=events)

    sample = index.upsert_records([record('S1', 'apricot')], (RELEASE,), PROFILE)

    assert events.named('index_activated') == [
        {'build_id': sample.build_id, 'releases': {SOURCE: VERSION}, 'superseded_build_ids': []},
    ]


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
    events = Events()
    index = opened(MemoryStore(database), on_event=events)
    first, second, _ = three(index)
    events.clear()

    left = index.rollback(second)
    again = index.rollback(second)

    assert left == again and (left.manifest.build_id, left.pending) == (first, ())
    assert active_id(index) == first
    status = {one.manifest.build_id: one for one in index.list_builds()}
    assert (status[second].withdrawn, status[second].active, status[first].active) == (True, False, True)
    assert events.named('index_activated') == [
        {'build_id': first, 'releases': {SOURCE: VERSION}, 'superseded_build_ids': []},
    ]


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
        self.after_write: Callable[[], None] = lambda: None
        self.reads_until_it_ends: int | None = None
        self._kept: StoredCatalog | None = None

    def begin(self) -> None:
        self.trouble, self._kept = True, self._db.catalog

    def recover(self) -> None:
        self.trouble, self._db.catalog, self.reads_until_it_ends = False, self._kept, None

    @override
    def read_catalog(self) -> StoredCatalog | None:
        if self.reads_until_it_ends == 0:
            self.recover()
        elif self.reads_until_it_ends is not None:
            self.reads_until_it_ends -= 1
        return super().read_catalog()

    @override
    def replace_catalog(self, document: str, expected: str | None) -> str:
        version = super().replace_catalog(document, expected)
        if self.trouble:
            raise IndexStorageError('The disk is full')
        self.after_write()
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


@pytest.mark.parametrize('ends', ['after-the-clean-up', 'during-the-clean-up'])
def test_the_clean_up_after_a_lost_answer_leaves_the_sample_that_serves_after_the_trouble(ends: str) -> None:
    """The activation was kept, and only its answer was lost. What another index undid meanwhile is seen and then lost.

    The trouble can end between the first look at the catalog, which still shows that change, and the next one.
    """
    store = Unsteady(Database('m'))
    events = Events()
    index, other = opened(store, on_event=events), opened(store)
    first = index.upsert_records([record('C1', 'alpha')], [RELEASE], PROFILE).build_id
    activated = list[str]()

    def lose_the_answer() -> None:
        second = active_id(other)
        if second is None or second == first or activated:
            return
        activated.append(second)
        store.begin()
        for change in (other.rollback, other.discard_build):
            with pytest.raises(IndexStorageError, match='full'):
                _ = change(second)
        store.reads_until_it_ends = 1 if ends == 'during-the-clean-up' else None
        raise StoreTimeoutError('no answer')

    store.after_write = lose_the_answer
    with pytest.raises(StoreTimeoutError, match='no answer'):
        _ = index.upsert_records([record('C2', 'alpha')], [RELEASE], PROFILE)
    assert store.trouble == (ends == 'after-the-clean-up')
    if store.trouble:
        store.recover()

    assert opened(store).search_page('alpha').manifest.build_id == activated[0] == active_id(index)
    assert opened(store).search_page('alpha').total == 2
    pending = [told['build_ids'] for told in events.named('index_build_removal_pending')]
    assert pending == ([activated] if ends == 'after-the-clean-up' else [])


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


def test_a_removal_that_other_writers_never_let_through_says_so_for_each_build() -> None:
    database = Database('m')
    store = Hooked(database)
    events = Events()
    index = opened(store, on_event=events)
    first, second, third = three(index)
    store.actions['replaced'] = lambda: store.actions.update(replace=lambda: edit(database, lambda held: held))

    activation = index.activate(third)

    assert (activation.pending, set(database.builds)) == ((first,), {first, second, third})
    [told] = events.named('index_build_removal_pending')
    reasons = cast('dict[str, str]', told['reasons'])
    assert reasons.keys() == {first}
    assert 'Other writers changed the catalog' in reasons[first]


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


# A build that another rule for words made. No rule at all stands for a candidate of 1.0.0.

OTHER_RULES = [None, 'words-1', 'words-3']
ASKED = {
    'alpha': 'C1',
    'alpha twin': 'C2',
    'beta': 'C3',
    'gamma': 'C4',
    'alpha delta': 'C1',
    'beta epsilon': 'C3',
    'gamma twin': 'C4',
    'alpha epsilon': 'C4',
}


@dataclass(frozen=True)
class Asked:
    """What an operation names, made while the build was still one of this version."""

    build_id: str
    active: str | None
    judged: EvaluationSet
    questions: Questions


def queries() -> list[dict[str, object]]:
    return [{'query': query, 'category': 'any', 'expected': [key]} for query, key in ASKED.items()]


def evaluation_set(index: SemanticIndex, build_id: str, rule: str = ANALYSER) -> EvaluationSet:
    """A set that fits the build, with this rule for words in the ranking that it names."""
    bound: Any = index.evaluation_binding(build_id)
    bound['ranking']['words'] = rule
    floors = {'hit_at_5': 1e-9, 'mrr_at_10': 1e-9}
    document = {
        'format': 1,
        'version': 'set-1',
        'test_only': False,
        'releases': {SOURCE: [VERSION]},
        **bound,
        'floors': {'vector': floors, 'hybrid': floors},
        'queries': queries(),
    }
    return read_set(json.dumps(document).encode())


def searching(mode: Mode) -> Callable[[SemanticIndex, Asked], object]:
    return lambda index, _: index.search_page('alpha', mode=mode)


def searching_build(mode: Mode) -> Callable[[SemanticIndex, Asked], object]:
    return lambda index, asked: index.search_build(asked.build_id, 'alpha', mode=mode)


# These read the build that is active.
SERVING: dict[str, Callable[[SemanticIndex, Asked], object]] = {
    'search_page-lexical': searching('lexical'),
    'search_page-vector': searching('vector'),
    'search_page-hybrid': searching('hybrid'),
    'search_page-without-a-model': lambda index, _: SemanticIndex(index.store, ranking=index.ranking).search_page(
        'alpha', mode='lexical'
    ),
    'get_record_snapshot': lambda index, _: index.get_record_snapshot('C1'),
    'verify_active': lambda index, _: index.verify_active(),
}
OPERATIONS: dict[str, Callable[[SemanticIndex, Asked], object]] = SERVING | {
    'search_build-lexical': searching_build('lexical'),
    'search_build-vector': searching_build('vector'),
    'search_build-hybrid': searching_build('hybrid'),
    'evaluate': lambda index, asked: index.evaluate(asked.build_id, asked.judged),
    'evaluation_binding': lambda index, asked: index.evaluation_binding(asked.build_id),
    'compare': lambda index, asked: index.compare(asked.build_id, asked.questions),
    'activate': lambda index, asked: index.activate(asked.build_id),
    'rollback': lambda index, asked: index.rollback(str(asked.active)),
}


def prepared(database: Database, operation: str, standing: str) -> tuple[SemanticIndex, Asked]:
    """A handle and a build for the operation, which is active or kept for a rollback if the operation needs that.

    A sample needs no evaluation. An ``admitted`` production build has passed one with the ranking of the handle, and
    an ``unevaluated`` one has not: it was never evaluated, or, if it has been active, only with another ranking.
    """
    builder = opened(MemoryStore(database))
    kind = 'sample' if standing == 'sample' else 'production'
    was_active = operation in SERVING or operation == 'rollback'

    def make(*, passing: bool) -> str:
        build_id = built(builder, kind=kind).build_id
        if passing:
            admit(database, build_id)
        return build_id

    build_id = make(passing=standing == 'admitted' or (was_active and kind == 'production'))
    active = None
    if was_active:
        _ = builder.activate(build_id)
    if operation == 'rollback':
        active = make(passing=kind == 'production')
        _ = builder.activate(active)
    other_ranking = was_active and standing == 'unevaluated'
    index = opened(MemoryStore(database), ranking=ORIGINAL if other_ranking else Ranking())
    questions = read_questions(
        json.dumps({'format': 1, 'version': 'questions-1', 'sources': [SOURCE], 'queries': queries()}).encode()
    )
    return index, Asked(build_id, active, evaluation_set(index, build_id), questions)


def assert_to_be_built_again(refused: IndexCompatibilityError, build_id: str, rule: str | None) -> None:
    assert refused.code == 'rebuild_required'
    assert refused.details == {
        'build_id': build_id,
        'differences': {'words': {'build': rule, 'package': ANALYSER}},
    }
    for told in (build_id, rule or 'a candidate of 1.0.0', ANALYSER, 'made it', 'source', 'rebuild()'):
        assert told in str(refused)
    # What always works comes first. The older version can use the build only as long as the collection is unchanged.
    message = str(refused)
    assert message.index('rebuild()') < message.index('made it')
    assert 'only if' in message and 'not changed the collection' in message


@pytest.mark.parametrize('standing', ['sample', 'admitted'])
@pytest.mark.parametrize('operation', OPERATIONS)
def test_every_operation_on_a_build_of_today_succeeds(operation: str, standing: str) -> None:
    """The control of the tests below: it is the rule for words alone that they are refused for."""
    index, asked = prepared(Database('first'), operation, standing)

    assert OPERATIONS[operation](index, asked) is not None


@pytest.mark.parametrize('rule', OTHER_RULES)
@pytest.mark.parametrize('operation', OPERATIONS)
def test_a_build_of_another_rule_for_words_is_refused_and_nothing_changes(operation: str, rule: str | None) -> None:
    database = Database('first')
    index, asked = prepared(database, operation, 'admitted')
    made_by(database, asked.build_id, rule)
    before = database.catalog, set(database.builds)

    with pytest.raises(IndexCompatibilityError) as refused:
        _ = OPERATIONS[operation](index, asked)

    assert_to_be_built_again(refused.value, asked.build_id, rule)
    assert (database.catalog, set(database.builds)) == before


@pytest.mark.parametrize('standing', ['sample', 'unevaluated'])
@pytest.mark.parametrize('operation', OPERATIONS)
def test_the_rule_for_words_is_told_whatever_the_kind_and_the_evaluation(operation: str, standing: str) -> None:
    database = Database('first')
    index, asked = prepared(database, operation, standing)
    made_by(database, asked.build_id, None)
    before = database.catalog

    with pytest.raises(IndexCompatibilityError) as refused:
        _ = OPERATIONS[operation](index, asked)

    assert_to_be_built_again(refused.value, asked.build_id, None)
    assert database.catalog == before


@pytest.mark.parametrize('operation', OPERATIONS)
def test_the_rule_for_words_is_told_before_the_rows_are_counted(operation: str) -> None:
    database = Database('first')
    index, asked = prepared(database, operation, 'admitted')
    made_by(database, asked.build_id, None)
    database.lose_record(asked.build_id, RecordId('C4', SOURCE))

    with pytest.raises(IndexCompatibilityError) as refused:
        _ = OPERATIONS[operation](index, asked)

    assert_to_be_built_again(refused.value, asked.build_id, None)


@pytest.mark.parametrize('standing', ['admitted', 'unevaluated'])
def test_a_set_that_names_the_rule_of_an_old_build_does_not_get_it_evaluated(standing: str) -> None:
    database = Database('first')
    index, asked = prepared(database, 'evaluate', standing)
    old = evaluation_set(index, asked.build_id, 'words-1')
    made_by(database, asked.build_id, 'words-1')

    with pytest.raises(IndexCompatibilityError) as refused:
        _ = index.evaluate(asked.build_id, old)

    assert_to_be_built_again(refused.value, asked.build_id, 'words-1')


@pytest.mark.parametrize('rule', OTHER_RULES)
@pytest.mark.parametrize('kind', ['sample', 'production'])
def test_the_list_admits_no_build_of_another_rule_for_words(kind: BuildKind, rule: str | None) -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    old, current = built(index, kind=kind).build_id, built(index, kind=kind).build_id
    for build_id in (old, current):
        admit(database, build_id)

    made_by(database, old, rule)

    assert {one.manifest.build_id: one.admitted for one in index.list_builds()} == {old: False, current: True}


@pytest.mark.parametrize('rule', OTHER_RULES)
def test_a_build_of_another_rule_for_words_can_still_be_listed_exported_and_discarded(
    rule: str | None, tmp_path: Path
) -> None:
    database = Database('first')
    index = opened(MemoryStore(database))
    active, waiting = served(index).build_id, built(index).build_id
    for build_id in (active, waiting):
        made_by(database, build_id, rule)

    manifest = index.get_active_manifest()
    assert manifest is not None and manifest.build_id == active
    assert manifest.to_dict().get('words') == rule
    assert held(index) == {active, waiting}
    assert len(list(index.read_vectors(active))) == 12
    assert index.export_vectors(active, tmp_path / 'out') == manifest
    index.discard_build(waiting)
    assert held(index) == set(database.builds) == {active}
