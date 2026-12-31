"""The catalog of a collection: the lifecycle of builds as pure steps, the choice of a build, and its document."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
from contextlib import contextmanager
import copy
from dataclasses import replace
import json
import traceback
from typing import Literal
from typing import cast

import pytest

from terminology_semantic_index import catalog as catalogs
from terminology_semantic_index.catalog import Build
from terminology_semantic_index.catalog import BuildState
from terminology_semantic_index.catalog import Catalog
from terminology_semantic_index.catalog import Counts
from terminology_semantic_index.catalog import Embedding
from terminology_semantic_index.catalog import Manifest
from terminology_semantic_index.catalog import Pin
from terminology_semantic_index.catalog import activate
from terminology_semantic_index.catalog import choose
from terminology_semantic_index.catalog import complete
from terminology_semantic_index.catalog import complete_and_activate
from terminology_semantic_index.catalog import decode
from terminology_semantic_index.catalog import discard
from terminology_semantic_index.catalog import encode
from terminology_semantic_index.catalog import is_admitted
from terminology_semantic_index.catalog import record_report
from terminology_semantic_index.catalog import removable
from terminology_semantic_index.catalog import remove
from terminology_semantic_index.catalog import rollback
from terminology_semantic_index.catalog import start
from terminology_semantic_index.errors import IndexBuildError
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexCursorError
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.errors import IndexReleaseError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import NoActiveIndexError
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.words import ANALYSER

type Kind = Literal['sample', 'production']

R1 = 'ranking-one'
R2 = 'ranking-two'


def bid(number: int) -> str:
    return f'{number:032x}'


A, B, C, D, E = (bid(number) for number in range(0xA, 0xF))
UNKNOWN = bid(0xFFFF)


def profile(*sources: str) -> Profile:
    return Profile(
        kinds=(TextKind(name='name', required=True, single=True, exact=True), TextKind(name='synonym')),
        policies={source: TextPolicy(name='fields-1', digest='ab') for source in sources or ('ncit',)},
        attributes=('status',),
    )


def manifest(
    build_id: str,
    kind: Kind = 'sample',
    releases: Mapping[str, str] | None = None,
    started_at: str = '2026-01-01T00:00:00Z',
) -> Manifest:
    named = {'ncit': '1'} if releases is None else releases
    return Manifest(
        build_id=build_id,
        kind=kind,
        releases=tuple(SourceRelease(source, version) for source, version in named.items()),
        started_at=started_at,
        profile=profile(*named),
        words=ANALYSER,
    )


def finished(started: Manifest) -> Manifest:
    return replace(
        started,
        counts=Counts(records=2, fields=5, vectors=4),
        embedding=Embedding(
            provider='hashing', model='hashing-128', revision=None, dimensions=128, similarity='cosine'
        ),
        words_left_out=0,
        texts={kind.name: number for number, kind in enumerate(started.profile.kinds)},
    )


def report(build_id: str, passed: object = True, **extra: object) -> dict[str, object]:
    return {'build_id': build_id, 'passed': passed, **extra}


def started(
    catalog: Catalog, build_id: str, kind: Kind = 'sample', releases: Mapping[str, str] | None = None
) -> Catalog:
    return start(catalog, manifest(build_id, kind, releases))


def completed(
    catalog: Catalog, build_id: str, kind: Kind = 'sample', releases: Mapping[str, str] | None = None
) -> Catalog:
    begun = manifest(build_id, kind, releases)
    return complete(start(catalog, begun), finished(begun))


def activated(catalog: Catalog, *build_ids: str, keep: int = 1) -> Catalog:
    """Complete each build if it is not complete yet, and activate them in this order.

    An activation supersedes every complete build that was never active, so builds that are to be listed in another
    order than they are activated in are started first and completed one by one here.
    """
    for build_id in build_ids:
        if build_id not in catalog.builds:
            catalog = completed(catalog, build_id)
        elif catalog.builds[build_id].state == 'building':
            catalog = complete(catalog, finished(catalog.builds[build_id].manifest))
        catalog = activate(catalog, build_id, R1, keep=keep)
    return catalog


def states(catalog: Catalog) -> dict[str, BuildState]:
    return {build_id: build.state for build_id, build in catalog.builds.items()}


def plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    return value


def snapshot(catalog: Catalog) -> object:
    """A deep copy of everything a catalog holds, to show that a step left its input alone."""
    builds = {
        build_id: (
            copy.deepcopy(build.manifest),
            build.state,
            build.activation,
            build.withdrawn,
            plain(build.latest),
            plain(build.passing),
        )
        for build_id, build in catalog.builds.items()
    }
    return catalog.active, builds


@contextmanager
def refused(error: type[Exception]) -> Iterator[None]:
    """Exactly this class: the state and evaluation errors are subclasses of the build error."""
    with pytest.raises(error) as caught:
        yield
    assert type(caught.value) is error


# Situations that several rules share: each has the build A in the named position.
def building() -> Catalog:
    return started(Catalog(), A)


def never_activated() -> Catalog:
    return completed(Catalog(), A)


def active() -> Catalog:
    return activated(Catalog(), A)


def kept() -> Catalog:
    return activated(Catalog(), A, B)


def withdrawn() -> Catalog:
    return rollback(activated(Catalog(), B, A), A, R1)


def discarded() -> Catalog:
    return discard(started(Catalog(), A), A)


def superseded() -> Catalog:
    return activated(Catalog(), A, B, C)


def unlisted() -> Catalog:
    return activated(Catalog(), B)


# --- start -----------------------------------------------------------------------------------------------------------


def test_start_lists_the_build_as_building_without_touching_the_active_build() -> None:
    before = active()
    begun = manifest(B)

    after = start(before, begun)

    assert after.builds[B] == Build(manifest=begun)
    assert (after.builds[B].state, after.builds[B].activation, after.builds[B].withdrawn) == ('building', None, False)
    assert (after.active, after.builds[A]) == (A, before.builds[A])


def test_start_repeated_with_the_same_manifest_changes_nothing() -> None:
    once = building()

    assert start(once, manifest(A)) == once


RESULTS: dict[str, Callable[[Manifest], Manifest]] = {
    'counts': lambda begun: replace(begun, counts=finished(begun).counts),
    'embedding': lambda begun: replace(begun, embedding=finished(begun).embedding),
    'words-left-out': lambda begun: replace(begun, words_left_out=0),
    'texts': lambda begun: replace(begun, texts=finished(begun).texts),
    'shortened': lambda begun: replace(
        begun, shortened=catalogs.Shortened(limit=None, kinds={'name': 0, 'synonym': 0})
    ),
}


@pytest.mark.parametrize('result', RESULTS.values(), ids=RESULTS)
def test_start_refuses_a_manifest_that_already_holds_a_result(result: Callable[[Manifest], Manifest]) -> None:
    with refused(IndexBuildError):
        _ = start(Catalog(), result(manifest(A)))


@pytest.mark.parametrize('named', [('ncit',), ('ncit', 'mondo', 'cl'), ('ncit', 'cl')], ids=['fewer', 'more', 'other'])
def test_start_refuses_a_profile_whose_policies_do_not_name_the_sources_of_the_releases(
    named: tuple[str, ...],
) -> None:
    both = manifest(A, releases={'ncit': '1', 'mondo': '1'})

    with refused(IndexBuildError):
        _ = start(Catalog(), replace(both, profile=profile(*named)))


def test_the_builds_of_one_catalog_may_have_different_profiles() -> None:
    other = replace(manifest(B), profile=replace(profile('ncit'), attributes=()))

    catalog = start(completed(Catalog(), A), other)

    assert [catalog.builds[key].manifest.profile for key in (A, B)] == [profile('ncit'), other.profile]


def test_start_refuses_a_listed_build_id_with_another_manifest() -> None:
    with refused(IndexStateError):
        _ = start(building(), manifest(A, started_at='2026-02-02T00:00:00Z'))


@pytest.mark.parametrize(
    'releases', [(), (('ncit', '1'), ('ncit', '1')), (('ncit', '1'), ('ncit', '2'))], ids=['none', 'twice', 'two']
)
def test_start_refuses_a_manifest_without_releases_or_with_one_source_twice(
    releases: tuple[tuple[str, str], ...],
) -> None:
    bad = replace(manifest(A), releases=tuple(SourceRelease(source, version) for source, version in releases))

    with refused(IndexBuildError):
        _ = start(Catalog(), bad)


@pytest.mark.parametrize('listed', [building, never_activated, active, kept, withdrawn])
@pytest.mark.parametrize(
    'releases', [{'mondo': '1'}, {'ncit': '1', 'mondo': '1'}], ids=['another-source', 'one-more-source']
)
def test_start_refuses_other_sources_than_a_listed_build_holds(
    listed: Callable[[], Catalog], releases: dict[str, str]
) -> None:
    with refused(IndexStateError):
        _ = start(listed(), manifest(E, releases=releases))


def test_start_refuses_fewer_sources_than_a_listed_build_holds() -> None:
    both = started(Catalog(), A, releases={'ncit': '1', 'mondo': '1'})

    with refused(IndexStateError):
        _ = start(both, manifest(B, releases={'ncit': '1'}))


def test_start_takes_the_same_sources_in_another_order_and_version() -> None:
    both = started(Catalog(), A, releases={'ncit': '1', 'mondo': '1'})

    after = start(both, manifest(B, releases={'mondo': '2', 'ncit': '3'}))

    assert after.builds[B].state == 'building'


def test_start_ignores_the_sources_of_a_discarded_build() -> None:
    after = start(discarded(), manifest(B, releases={'mondo': '1'}))

    assert after.builds[B].state == 'building'


# --- complete --------------------------------------------------------------------------------------------------------


def test_complete_stores_the_finished_manifest_without_activating() -> None:
    done = finished(manifest(A))

    after = complete(building(), done)

    assert (after.builds[A].state, after.builds[A].manifest, after.active) == ('complete', done, None)


def test_complete_repeated_with_the_same_manifest_changes_nothing() -> None:
    once = never_activated()

    assert complete(once, finished(manifest(A))) == once


@pytest.mark.parametrize('missing', ['counts', 'embedding', 'words_left_out', 'texts'])
def test_complete_refuses_a_manifest_that_lacks_what_the_build_holds(missing: str) -> None:
    done = finished(manifest(A))
    partial = {
        'counts': replace(done, counts=None),
        'embedding': replace(done, embedding=None),
        'words_left_out': replace(done, words_left_out=None),
        'texts': replace(done, texts=None),
    }[missing]

    with refused(IndexBuildError):
        _ = complete(building(), partial)


@pytest.mark.parametrize('situation', [unlisted, discarded, superseded])
def test_complete_refuses_a_build_that_is_not_listed_or_no_longer_building(situation: Callable[[], Catalog]) -> None:
    with refused(IndexStateError):
        _ = complete(situation(), finished(manifest(A)))


def test_complete_refuses_other_counts_for_a_completed_build() -> None:
    other = replace(finished(manifest(A)), counts=Counts(records=3, fields=5, vectors=4))

    with refused(IndexStateError):
        _ = complete(never_activated(), other)


@pytest.mark.parametrize(
    'other',
    [
        manifest(A, 'production', releases={'mondo': '1'}),
        manifest(A, 'production', releases={'ncit': '2'}),
        manifest(A, 'sample'),
        manifest(A, 'production', started_at='2026-01-02T00:00:00Z'),
    ],
    ids=['source', 'version', 'kind', 'start'],
)
def test_completion_cannot_change_what_was_started(other: Manifest) -> None:
    with refused(IndexStateError):
        _ = complete(started(Catalog(), A, 'production'), finished(other))


# --- reports and admission -------------------------------------------------------------------------------------------


def judged(*verdicts: tuple[str, object]) -> Catalog:
    """A complete, never activated production build A with these reports, in order."""
    catalog = completed(Catalog(), A, 'production')
    for ranking, passed in verdicts:
        catalog = record_report(catalog, A, ranking, report(A, passed))
    return catalog


@pytest.mark.parametrize(
    ('verdicts', 'admitted'),
    [
        ((), False),
        (((R1, True),), True),
        (((R1, False),), False),
        (((R1, 1),), False),
        (((R1, 'False'),), False),
        (((R2, True),), False),
        (((R1, True), (R1, False)), False),
        (((R1, False), (R1, True)), True),
    ],
    ids=['unevaluated', 'passed', 'failed', 'one', 'text', 'other-ranking', 'then-failed', 'then-passed'],
)
def test_before_the_first_activation_the_latest_report_for_the_ranking_decides(
    verdicts: tuple[tuple[str, object], ...], admitted: bool
) -> None:
    assert is_admitted(judged(*verdicts).builds[A], R1) is admitted


def test_a_report_without_a_verdict_does_not_admit() -> None:
    catalog = record_report(completed(Catalog(), A, 'production'), A, R1, {'build_id': A})

    assert is_admitted(catalog.builds[A], R1) is False


def test_an_activated_build_is_not_admitted_by_its_latest_report_alone() -> None:
    # Built by hand: the steps keep a passing report for every activated build whose latest report passed.
    build = Build(manifest=finished(manifest(A, 'production')), state='complete', activation=1, latest={R1: report(A)})

    assert is_admitted(build, R1) is False


def test_a_sample_build_needs_no_report() -> None:
    assert is_admitted(never_activated().builds[A], R1) is True


@pytest.mark.parametrize('passed', [False, 'yes'])
def test_a_later_report_that_did_not_pass_is_stored_and_does_not_withdraw_the_admission(passed: object) -> None:
    served = activate(judged((R1, True)), A, R1)

    after = record_report(served, A, R1, report(A, passed, note='regressed'))

    assert after.builds[A].latest[R1] == report(A, passed, note='regressed')
    assert after.builds[A].passing[R1] == report(A, True)
    assert is_admitted(after.builds[A], R1) is True


def test_activation_keeps_the_passing_report_of_every_ranking() -> None:
    served = activate(judged((R1, True), (R2, True), ('ranking-three', False)), A, R1)

    after = record_report(served, A, R2, report(A, False))

    assert set(after.builds[A].passing) == {R1, R2}
    assert is_admitted(after.builds[A], R2) is True
    assert is_admitted(after.builds[A], 'ranking-three') is False


def test_a_passing_report_after_the_activation_admits_under_its_ranking_for_good() -> None:
    served = activate(judged((R1, True)), A, R1)

    passed = record_report(served, A, R2, report(A, True))
    failed_later = record_report(passed, A, R2, report(A, False))

    assert is_admitted(failed_later.builds[A], R2) is True


def test_activating_an_older_build_again_keeps_the_reports_that_passed_meanwhile() -> None:
    catalog = activate(judged((R1, True)), A, R1)
    catalog = activate(judged_production(catalog, B), B, R1)

    catalog = record_report(catalog, A, R2, report(A, True))
    catalog = record_report(catalog, A, R2, report(A, False))

    assert is_admitted(catalog.builds[A], R2) is True


@pytest.mark.parametrize('situation', [unlisted, building, discarded, superseded])
def test_a_report_is_refused_for_a_build_that_is_not_complete(situation: Callable[[], Catalog]) -> None:
    with refused(IndexStateError):
        _ = record_report(situation(), A, R1, report(A))


def test_a_change_by_the_caller_does_not_reach_a_recorded_report() -> None:
    mine: dict[str, object] = {'build_id': A, 'passed': False, 'modes': ['bm25']}
    catalog = record_report(judged(), A, R1, mine)

    mine['passed'] = True
    cast('list[str]', mine['modes']).append('vector')

    assert catalog.builds[A].latest[R1] == {'build_id': A, 'passed': False, 'modes': ['bm25']}
    assert not is_admitted(catalog.builds[A], R1)


def test_a_report_that_names_another_build_is_refused() -> None:
    with refused(IndexBuildError):
        _ = record_report(never_activated(), A, R1, report(B))


# --- activate --------------------------------------------------------------------------------------------------------


def test_activation_names_the_build_and_numbers_it_above_every_other() -> None:
    before = withdrawn()

    after = activate(completed(before, C), C, R1)

    assert after.active == C
    number = after.builds[C].activation
    assert number is not None
    assert all(number > old.activation for old in before.builds.values() if old.activation is not None)


@pytest.mark.parametrize(
    ('keep', 'survivors'), [(1, {C}), (2, {B, C}), (3, {A, B, C}), (9, {A, B, C})], ids=['1', '2', '3', 'more']
)
def test_activation_keeps_the_builds_that_were_activated_last(keep: int, survivors: set[str]) -> None:
    # Listed in the order C, B, A, D and activated in the order A, B, C; D is completed and never activated.
    catalog = started(started(started(started(Catalog(), C), B), A), D)
    catalog = activated(catalog, A, B, C, keep=9)
    catalog = complete(catalog, finished(manifest(D)))

    catalog = activate(completed(catalog, E), E, R1, keep=keep)

    assert {build_id for build_id, state in states(catalog).items() if state == 'complete'} == survivors | {E}
    assert states(catalog)[D] == 'superseded'


def test_activation_without_keep_leaves_one_earlier_build() -> None:
    catalog = completed(activated(Catalog(), A, B, keep=2), C)

    after = activate(catalog, C, R1)

    assert states(after) == {A: 'superseded', B: 'complete', C: 'complete'}


def test_a_build_that_is_activated_again_does_not_count_as_an_earlier_one() -> None:
    catalog = activated(Catalog(), A, B, C, keep=2)

    assert states(activate(catalog, B, R1, keep=2)) == dict.fromkeys((A, B, C), 'complete')


def test_activation_counts_an_earlier_build_by_its_last_activation() -> None:
    catalog = activated(Catalog(), A, B, C, keep=9)
    catalog = activated(catalog, A, keep=9)

    after = activated(catalog, D, keep=1)

    assert states(after) == {A: 'complete', B: 'superseded', C: 'superseded', D: 'complete'}


def test_activation_supersedes_complete_builds_that_were_never_activated_and_leaves_running_ones() -> None:
    catalog = completed(completed(started(active(), B), C), D)

    after = activate(catalog, D, R1, keep=5)

    assert states(after) == {A: 'complete', B: 'building', C: 'superseded', D: 'complete'}


def test_activating_a_sample_leaves_waiting_production_but_supersedes_waiting_and_withdrawn_samples() -> None:
    catalog = rollback(activated(Catalog(), A, B), B, R1)
    catalog = completed(catalog, C, 'production')
    catalog = record_report(catalog, C, R1, report(C))
    catalog = completed(completed(catalog, D), E)

    after = activate(catalog, E, R1)

    assert after.active == E
    assert after.builds[C] == catalog.builds[C]
    assert set(removable(after)) == {B, D}


def test_activating_production_still_supersedes_other_never_active_production() -> None:
    catalog = completed(completed(Catalog(), A, 'production'), B, 'production')
    catalog = record_report(catalog, B, R1, report(B))

    after = activate(catalog, B, R1)

    assert after.active == B
    assert states(after) == {A: 'superseded', B: 'complete'}
    assert removable(after) == [A]


def test_a_withdrawn_build_does_not_count_for_keep_and_is_superseded() -> None:
    catalog = rollback(activated(Catalog(), A, B, C, keep=2), C, R1)

    after = activate(completed(catalog, D), D, R1, keep=2)

    assert states(after) == {A: 'complete', B: 'complete', C: 'superseded', D: 'complete'}


def test_activating_a_withdrawn_build_removes_the_mark() -> None:
    after = activate(withdrawn(), A, R1)

    assert (after.active, after.builds[A].withdrawn, after.builds[A].state) == (A, False, 'complete')


def test_activating_the_active_build_changes_nothing() -> None:
    catalog = completed(started(activated(Catalog(), A, B, C, keep=2), D), E)

    assert activate(catalog, C, R1, keep=1) == catalog


@pytest.mark.parametrize('kind', ['sample', 'production'])
def test_activation_refuses_a_running_build(kind: Kind) -> None:
    with refused(IndexStateError):
        _ = activate(started(Catalog(), A, kind), A, R1)


@pytest.mark.parametrize('situation', [unlisted, discarded, superseded])
def test_activation_refuses_an_unknown_or_dropped_build(situation: Callable[[], Catalog]) -> None:
    with refused(IndexStateError):
        _ = activate(situation(), A, R1)


@pytest.mark.parametrize(
    'verdicts', [(), ((R1, False),), ((R2, True),)], ids=['unevaluated', 'failed', 'other-ranking']
)
def test_activation_refuses_a_build_that_is_not_admitted(verdicts: tuple[tuple[str, object], ...]) -> None:
    with refused(IndexEvaluationError):
        _ = activate(judged(*verdicts), A, R1)


@pytest.mark.parametrize('keep', [0, -1])
def test_activation_refuses_to_keep_no_earlier_build(keep: int) -> None:
    with refused(ValueError):
        _ = activate(completed(active(), B), B, R1, keep=keep)


# --- complete_and_activate -------------------------------------------------------------------------------------------


def test_a_sample_update_completes_and_activates_in_one_step() -> None:
    catalog = completed(started(activated(Catalog(), A, B, keep=2), C), D)
    catalog = started(catalog, E)

    after = complete_and_activate(catalog, finished(manifest(E)), expected=B)

    assert (after.active, after.builds[E].manifest) == (E, finished(manifest(E)))
    assert states(after) == {A: 'superseded', B: 'complete', C: 'building', D: 'superseded', E: 'complete'}


@pytest.mark.parametrize('when', ['during-first-sample', 'during-sample-update', 'before-first-sample'])
def test_completing_and_activating_a_sample_keeps_finished_production(when: str) -> None:
    catalog = active() if when == 'during-sample-update' else Catalog()
    if when == 'before-first-sample':
        catalog = started(completed(catalog, C, 'production'), D)
    else:
        catalog = completed(started(catalog, D), C, 'production')

    after = complete_and_activate(catalog, finished(manifest(D)), expected=catalog.active)

    assert after.active == D
    assert after.builds[C] == catalog.builds[C]
    assert removable(after) == []


def test_the_first_sample_update_expects_no_active_build() -> None:
    after = complete_and_activate(building(), finished(manifest(A)), expected=None)

    assert after.active == A


def test_a_repeated_sample_update_changes_nothing() -> None:
    once = complete_and_activate(started(active(), B), finished(manifest(B)), expected=A)

    assert complete_and_activate(once, finished(manifest(B)), expected=A) == once


@pytest.mark.parametrize(
    ('before', 'expected'),
    [(active, None), (active, C), (Catalog, C)],
    ids=['none-expected', 'another-is-active', 'nothing-is-active'],
)
def test_a_sample_update_is_refused_if_another_build_is_active(
    before: Callable[[], Catalog], expected: str | None
) -> None:
    with refused(IndexStateError):
        _ = complete_and_activate(started(before(), B), finished(manifest(B)), expected=expected)


def test_a_production_build_is_not_activated_by_a_sample_update() -> None:
    catalog = started(Catalog(), A, 'production')

    with refused(IndexBuildError):
        _ = complete_and_activate(catalog, finished(manifest(A, 'production')), expected=None)


def test_a_sample_update_repeated_after_a_rollback_does_not_bring_the_sample_back() -> None:
    updated = complete_and_activate(started(active(), B), finished(manifest(B)), expected=A)
    left = rollback(updated, B, R1)

    with refused(IndexStateError):
        _ = complete_and_activate(left, finished(manifest(B)), expected=A)


# --- rollback --------------------------------------------------------------------------------------------------------


def test_rollback_withdraws_the_active_build_and_serves_the_one_activated_last_before_it() -> None:
    # Listed as A, B, C, D and activated as B, C, A, D: the target is A, neither the newest nor the oldest listed.
    catalog = started(started(started(started(Catalog(), A), B), C), D)
    catalog = activated(catalog, B, C, A, D, keep=9)
    catalog = completed(started(catalog, E), bid(0x20))

    after = rollback(catalog, D, R1)

    assert (after.active, after.builds[D].withdrawn, after.builds[D].state) == (A, True, 'complete')
    number = after.builds[A].activation
    assert number is not None
    assert all(number > other.activation for other in catalog.builds.values() if other.activation is not None)
    assert states(after) == states(catalog)


def test_repeated_rollbacks_go_further_back_and_never_to_a_withdrawn_build() -> None:
    catalog = activated(Catalog(), A, B, C, keep=2)

    once = rollback(catalog, C, R1)
    twice = rollback(once, B, R1)

    assert (once.active, twice.active) == (B, A)
    assert [twice.builds[build_id].withdrawn for build_id in (A, B, C)] == [False, True, True]


def test_a_repeated_rollback_changes_nothing() -> None:
    once = rollback(activated(Catalog(), A, B, C, keep=2), C, R1)

    assert rollback(once, C, R1) == once


@pytest.mark.parametrize(
    'before',
    [
        lambda: activated(Catalog(), B),
        lambda: activated(Catalog(), A, B),
        lambda: started(activated(Catalog(), B), A),
        lambda: completed(activated(Catalog(), B, C), A),
        lambda: discard(started(activated(Catalog(), B, C), A), A),
    ],
    ids=['unknown', 'kept', 'building', 'never-activated', 'discarded'],
)
def test_rollback_refuses_to_leave_a_build_that_is_neither_active_nor_withdrawn(
    before: Callable[[], Catalog],
) -> None:
    with refused(IndexStateError):
        _ = rollback(before(), A, R1)


@pytest.mark.parametrize(
    'before',
    [
        active,
        lambda: activate(completed(active(), B), A, R1),
        lambda: completed(active(), B),
        lambda: started(active(), B),
        lambda: rollback(activated(Catalog(), B, A), A, R1),
        lambda: completed(activate(judged_production(Catalog(), A), A, R1), B, 'production'),
        lambda: completed(activate(judged_production(Catalog(), A), A, R1), B),
    ],
    ids=[
        'only-build',
        'already-active',
        'never-activated',
        'building',
        'only-a-withdrawn-one',
        'production-never-activated',
        'sample-never-activated',
    ],
)
def test_rollback_is_refused_without_an_earlier_activated_build(before: Callable[[], Catalog]) -> None:
    catalog = before()
    assert catalog.active is not None

    with refused(IndexStateError):
        _ = rollback(catalog, catalog.active, R1)


def test_rollback_does_not_skip_a_target_that_is_not_admitted() -> None:
    catalog = Catalog()
    for build_id, rankings in ((A, (R1, R2)), (B, (R1,)), (C, (R1, R2))):
        catalog = completed(catalog, build_id, 'production')
        for ranking in rankings:
            catalog = record_report(catalog, build_id, ranking, report(build_id))
        catalog = activate(catalog, build_id, R1, keep=2)

    with refused(IndexEvaluationError):
        _ = rollback(catalog, C, R2)
    assert rollback(catalog, C, R1).active == B


def test_rollback_returns_to_a_target_whose_later_evaluation_failed() -> None:
    catalog = activate(judged((R1, True)), A, R1)
    catalog = activate(judged_production(catalog, B), B, R1)
    catalog = record_report(catalog, A, R1, report(A, False))

    assert rollback(catalog, B, R1).active == A


# --- a sample never replaces a production build -------------------------------------------------------------------------


def judged_production(catalog: Catalog, build_id: str, releases: Mapping[str, str] | None = None) -> Catalog:
    return record_report(completed(catalog, build_id, 'production', releases), build_id, R1, report(build_id))


def over_a_sample(keep: int = 1) -> Catalog:
    """The sample ``A`` was active, and the first production build ``B`` is."""
    return activate(judged_production(activated(Catalog(), A), B), B, R1, keep=keep)


@pytest.mark.parametrize(
    'step',
    [
        lambda: activate(completed(over_a_sample(), C), C, R1),
        lambda: activate(over_a_sample(), A, R1),
        lambda: rollback(over_a_sample(), B, R1),
        lambda: rollback(over_a_sample(keep=5), B, R1),
    ],
    ids=['another-sample', 'the-earlier-sample', 'rollback', 'rollback-after-keeping-more'],
)
def test_a_sample_does_not_replace_a_production_build(step: Callable[[], Catalog]) -> None:
    with pytest.raises(IndexEvaluationError, match='sample') as refusal:
        _ = step()

    assert refusal.value.code == 'evaluation_required'


def test_the_sample_behind_the_first_production_build_stays_until_it_is_discarded() -> None:
    catalog = over_a_sample()

    assert (catalog.active, states(catalog)) == (B, {A: 'complete', B: 'complete'})
    assert decode(encode(catalog)) == catalog
    discarded_sample = discard(catalog, A)
    assert states(discarded_sample) == {A: 'discarded', B: 'complete'}
    assert decode(encode(discarded_sample)) == discarded_sample


def test_the_next_activation_removes_the_sample_and_production_builds_roll_back_as_before() -> None:
    after = activate(judged_production(over_a_sample(keep=5), C), C, R1, keep=5)

    assert states(after) == {A: 'superseded', B: 'complete', C: 'complete'}
    assert rollback(after, C, R1).active == B


# --- discard and remove ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize('situation', [building, never_activated, withdrawn])
def test_discard_drops_a_running_withdrawn_or_never_activated_build(situation: Callable[[], Catalog]) -> None:
    before = situation()

    after = discard(before, A)

    assert states(after) == {**states(before), A: 'discarded'}
    assert after.active == before.active


@pytest.mark.parametrize('situation', [discarded, superseded])
def test_discarding_a_dropped_build_changes_nothing(situation: Callable[[], Catalog]) -> None:
    before = situation()

    assert discard(before, A) == before


@pytest.mark.parametrize('situation', [unlisted, active, kept])
def test_discard_refuses_the_active_a_kept_or_an_unknown_build(situation: Callable[[], Catalog]) -> None:
    with refused(IndexStateError):
        _ = discard(situation(), A)


@pytest.mark.parametrize('situation', [discarded, superseded])
def test_remove_drops_a_dropped_build_from_the_list_and_nothing_else(situation: Callable[[], Catalog]) -> None:
    before = situation()

    after = remove(before, A)

    assert after.builds == {build_id: build for build_id, build in before.builds.items() if build_id != A}
    assert after.active == before.active
    assert remove(after, A) == after


def test_the_builds_to_remove_are_the_superseded_and_discarded_ones() -> None:
    catalog = started(discard(started(activated(Catalog(), A, B, C), D), D), E)

    assert set(removable(catalog)) == {A, D}


def test_remove_leaves_the_other_dropped_builds_listed() -> None:
    catalog = discard(discard(started(started(Catalog(), A), B), A), B)

    assert states(remove(catalog, A)) == {B: 'discarded'}


@pytest.mark.parametrize('situation', [building, never_activated, active, kept, withdrawn])
def test_remove_refuses_a_build_that_was_not_dropped(situation: Callable[[], Catalog]) -> None:
    with refused(IndexStateError):
        _ = remove(situation(), A)


# --- choose ----------------------------------------------------------------------------------------------------------


def test_without_a_pin_the_active_build_serves() -> None:
    catalog = completed(kept(), C)

    assert choose(catalog, Pin()) == catalog.builds[B]


@pytest.mark.parametrize('before', [Catalog, building, never_activated])
def test_without_a_pin_and_without_an_active_build_nothing_serves(before: Callable[[], Catalog]) -> None:
    with refused(NoActiveIndexError):
        _ = choose(before(), Pin())


@pytest.mark.parametrize('situation', [active, kept, withdrawn])
def test_a_build_id_pin_serves_a_complete_build_that_was_activated(situation: Callable[[], Catalog]) -> None:
    catalog = situation()

    assert choose(catalog, Pin(build_id=A)) == catalog.builds[A]


@pytest.mark.parametrize(
    'before',
    [
        lambda: activated(Catalog(), B),
        lambda: started(activated(Catalog(), B), A),
        lambda: completed(activated(Catalog(), B), A),
        lambda: discard(started(activated(Catalog(), B), A), A),
        superseded,
    ],
    ids=['unknown', 'building', 'never-activated', 'discarded', 'superseded'],
)
def test_a_build_id_pin_on_an_unavailable_build_raises_a_cursor_error(before: Callable[[], Catalog]) -> None:
    with pytest.raises(IndexCursorError) as error:
        _ = choose(before(), Pin(build_id=A))

    assert {'requested', 'served'} <= set(error.value.details)
    assert '1' in str(error.value.details['served'])
    assert 'start again without the pin' in str(error.value)


def test_the_cursor_error_names_the_requested_release_and_the_one_the_active_build_serves() -> None:
    catalog = activate(completed(Catalog(), B, releases={'ncit': 'served-2031'}), B, R1)

    with pytest.raises(IndexCursorError) as error:
        _ = choose(catalog, Pin(build_id=A, releases={'ncit': 'asked-1999'}))

    assert error.value.details == {
        'requested': {'ncit': 'asked-1999'},
        'served': {'ncit': 'served-2031'},
        'build_id': A,
    }


def releases_catalog() -> Catalog:
    """A (ncit 1, mondo 1), B (ncit 2, mondo 1), C (ncit 2, mondo 2) activated in this order, all kept.

    Listed in the opposite order.
    """
    catalog = started(Catalog(), C, releases={'ncit': '2', 'mondo': '2'})
    catalog = started(catalog, B, releases={'ncit': '2', 'mondo': '1'})
    catalog = started(catalog, A, releases={'ncit': '1', 'mondo': '1'})
    return activated(catalog, A, B, C, keep=2)


@pytest.mark.parametrize(
    ('releases', 'chosen'),
    [
        ({'ncit': '1'}, A),
        ({'ncit': '2'}, C),
        ({'mondo': '1'}, B),
        ({'ncit': '2', 'mondo': '1'}, B),
        ({'ncit': '1', 'mondo': '1'}, A),
    ],
    ids=['older', 'latest-of-two', 'one-of-two-sources', 'both-sources', 'both-older'],
)
def test_a_release_pin_serves_the_latest_activated_build_with_every_named_release(
    releases: dict[str, str], chosen: str
) -> None:
    catalog = releases_catalog()

    assert choose(catalog, Pin(releases=releases)) == catalog.builds[chosen]


def test_a_release_pin_prefers_the_latest_activation_over_the_order_of_listing() -> None:
    catalog = activated(releases_catalog(), B, keep=2)

    assert choose(catalog, Pin(releases={'ncit': '2'})) == catalog.builds[B]


def test_a_release_pin_passes_over_a_withdrawn_build() -> None:
    catalog = rollback(releases_catalog(), C, R1)
    assert catalog.active == B

    assert choose(catalog, Pin(releases={'ncit': '2'})) == catalog.builds[B]
    with pytest.raises(IndexReleaseError):
        _ = choose(catalog, Pin(releases={'mondo': '2'}))


@pytest.mark.parametrize(
    ('before', 'releases'),
    [
        (releases_catalog, {'ncit': '1', 'mondo': '2'}),
        (releases_catalog, {'ncit': '9'}),
        (releases_catalog, {'chebi': '1'}),
        (lambda: activated(completed(Catalog(), A, releases={'ncit': '9'}), B), {'ncit': '9'}),
        (lambda: completed(activated(Catalog(), B), A, releases={'ncit': '9'}), {'ncit': '9'}),
        (lambda: activated(activated(completed(Catalog(), A, releases={'ncit': '9'}), A), B, C), {'ncit': '9'}),
        (lambda: completed(Catalog(), A, releases={'ncit': '9'}), {'ncit': '9'}),
    ],
    ids=[
        'no-build-holds-both',
        'no-such-version',
        'no-such-source',
        'never-activated-and-superseded',
        'never-activated',
        'superseded',
        'nothing-activated',
    ],
)
def test_a_release_pin_that_no_kept_build_holds_raises_a_release_error(
    before: Callable[[], Catalog], releases: dict[str, str]
) -> None:
    with pytest.raises(IndexReleaseError, match='Rebuild it') as error:
        _ = choose(before(), Pin(releases=releases))

    assert {'requested', 'served'} <= set(error.value.details)


def test_the_release_error_names_the_requested_and_the_served_release() -> None:
    catalog = activate(completed(Catalog(), A, releases={'ncit': 'served-2031'}), A, R1)

    with pytest.raises(IndexReleaseError) as error:
        _ = choose(catalog, Pin(releases={'ncit': 'asked-1999'}))

    assert error.value.details['requested'] == {'ncit': 'asked-1999'}
    assert error.value.details['served'] == {'ncit': 'served-2031'}


def test_the_release_error_names_every_source() -> None:
    with pytest.raises(IndexReleaseError) as error:
        _ = choose(releases_catalog(), Pin(releases={'ncit': '1', 'mondo': '2'}))

    assert error.value.details['requested'] == {'ncit': '1', 'mondo': '2'}
    assert error.value.details['served'] == {'ncit': '2', 'mondo': '2'}


def test_a_pin_of_build_and_releases_serves_that_build_and_not_a_later_match() -> None:
    catalog = releases_catalog()

    assert choose(catalog, Pin(build_id=B, releases={'ncit': '2'})) == catalog.builds[B]


@pytest.mark.parametrize(
    ('build_id', 'error'),
    [(A, IndexReleaseError), (UNKNOWN, IndexCursorError)],
    ids=['releases-do-not-hold', 'build-does-not-hold'],
)
def test_a_pin_of_build_and_releases_is_refused_if_either_does_not_hold(
    build_id: str, error: type[IndexReleaseError | IndexCursorError]
) -> None:
    with pytest.raises(error) as refusal:
        _ = choose(releases_catalog(), Pin(build_id=build_id, releases={'ncit': '3'}))

    assert refusal.value.details['requested'] == {'ncit': '3'}
    assert refusal.value.details['served'] == {'ncit': '2', 'mondo': '2'}


# --- the document ----------------------------------------------------------------------------------------------------

PLANTED = 'SENTINEL-7f3a'


def rich_catalog() -> Catalog:
    """Every state, a withdrawn mark, both kinds, several sources, optional values and nested non-ASCII reports."""
    releases = {'ncit': '26.09d', 'médical-ñ': 'Ω-1'}
    first = manifest(A, 'production', releases)
    first = replace(first, releases=(SourceRelease('ncit', '26.09d', '2026-09-28'), first.releases[1]))
    done = finished(first)
    assert done.embedding is not None
    done = replace(done, embedding=replace(done.embedding, revision='rév-1'))
    catalog = complete(start(Catalog(), first), done)
    nested: dict[str, object] = {'per': [{'Krebs ß 癌': 0.5}, [1, None, False]], 'note': PLANTED, 'empty': {}}
    catalog = record_report(catalog, A, R1, report(A, True, details=nested))
    catalog = activate(catalog, A, R1)
    catalog = record_report(catalog, A, R1, report(A, False, score=0.25))
    for build_id in (B, C):
        catalog = activate(judged_production(catalog, build_id, releases), build_id, R1, keep=2)
    catalog = rollback(catalog, C, R1)
    catalog = completed(catalog, D, releases=releases)
    return discard(started(started(catalog, E, releases=releases), bid(0x20), releases=releases), E)


def superseding(catalog: Catalog) -> Catalog:
    return activate(judged_production(catalog, bid(0x30), {'ncit': '3', 'médical-ñ': '3'}), bid(0x30), R1)


@pytest.mark.parametrize(
    'build_catalog',
    [Catalog, rich_catalog, lambda: superseding(rich_catalog())],
    ids=['empty', 'every-state', 'superseded'],
)
def test_the_document_is_json_and_gives_back_an_equal_catalog(build_catalog: Callable[[], Catalog]) -> None:
    catalog = build_catalog()

    document = encode(catalog)

    assert json.loads(document)['format'] == 2
    assert decode(document) == catalog


def test_equal_catalogs_give_the_same_text() -> None:
    one = started(started(Catalog(), A, releases={'ncit': '1', 'mondo': '1'}), B, releases={'ncit': '1', 'mondo': '1'})
    other = started(
        started(Catalog(), B, releases={'ncit': '1', 'mondo': '1'}), A, releases={'ncit': '1', 'mondo': '1'}
    )
    one = complete(one, finished(manifest(A, releases={'ncit': '1', 'mondo': '1'})))
    other = complete(other, finished(manifest(A, releases={'ncit': '1', 'mondo': '1'})))
    one = record_report(record_report(one, A, R1, {'build_id': A, 'passed': True}), A, R2, report(A))
    other = record_report(record_report(other, A, R2, report(A)), A, R1, {'passed': True, 'build_id': A})
    assert one == other

    assert encode(one) == encode(other)


def test_the_document_keeps_the_profile_the_similarity_and_the_words_left_out() -> None:
    stored = Profile(
        kinds=(
            TextKind(name='cöde', embedded=False, words=False, exact=True),
            TextKind(name='name', required=True, single=True),
        ),
        policies={'ncit': TextPolicy(name='own-code')},
        attributes=('b', 'a'),
    )
    begun = replace(manifest(A), profile=stored)
    done = finished(begun)
    assert done.embedding is not None
    done = replace(done, embedding=replace(done.embedding, similarity='dot'), words_left_out=3)

    read = decode(encode(complete(start(Catalog(), begun), done))).builds[A].manifest

    assert read == done
    assert (read.profile.digest, read.words_left_out) == (stored.digest, 3)
    assert read.embedding is not None and read.embedding.similarity == 'dot'


@pytest.mark.parametrize('version', [1, 2])
def test_a_manifest_without_a_rule_for_words_is_read_as_one_that_names_none(version: int) -> None:
    document = json.loads(encode(rich_catalog()))
    document['format'] = version
    for build in document['builds'].values():
        _ = build['manifest'].pop('words', None)

    read = decode(json.dumps(document))

    assert [build.manifest.to_dict().get('words', 'no key') for build in read.builds.values()] == [None] * 6


def test_the_document_keeps_a_rule_for_words_that_this_version_does_not_have() -> None:
    document = changed(('builds', A, 'manifest', 'words'), put('words-7'))

    read = decode(encode(decode(document)))

    assert read.builds[A].manifest.to_dict()['words'] == 'words-7'


def assert_refused_without_quoting(document: str, *stored: str) -> None:
    with pytest.raises(IndexStorageError) as error:
        _ = decode(document)
    shown = ''.join(traceback.format_exception(error.value)) + repr(error.value)
    assert not [text for text in (PLANTED, A, *stored) if text in shown]


@pytest.mark.parametrize(
    'document',
    ['', f'not json {PLANTED}', f'{{"format": 1, "note": "{PLANTED}"', 'null', '1', f'"{PLANTED}"', '[]', '{}'],
    ids=['empty', 'text', 'cut-off', 'null', 'number', 'string', 'array', 'no-keys'],
)
def test_a_document_that_is_no_catalog_is_refused(document: str) -> None:
    assert_refused_without_quoting(document)


type Place = tuple[str | int, ...]


def places(node: object, path: Place = ()) -> Iterator[tuple[Place, object, bool]]:
    """Every value of the document with its path and whether its parent is a record with fixed keys.

    A mapping keyed by build ids or rankings is no record; the inside of a report is the caller's and is not visited.
    """
    if isinstance(node, dict):
        if 'passed' in node:
            return
        record = bool(node) and not {A, B, C, D, E, bid(0x20), R1, R2} & set(node)
        children: list[tuple[str | int, object]] = list(node.items())
    elif isinstance(node, list):
        record = False
        children = list(enumerate(node))
    else:
        return
    for key, value in children:
        yield (*path, key), value, record
        yield from places(value, (*path, key))


def changed(path: Place, change: Callable[[dict[str, object] | list[object], str | int], None]) -> str:
    document = json.loads(encode(rich_catalog()))
    parent = document
    for key in path[:-1]:
        parent = parent[key]
    change(parent, path[-1])
    return json.dumps(document)


def put(value: object) -> Callable[[dict[str, object] | list[object], str | int], None]:
    def change(parent: dict[str, object] | list[object], key: str | int) -> None:
        parent[key] = value  # pyright: ignore[reportArgumentType, reportCallIssue]

    return change


def drop(parent: dict[str, object] | list[object], key: str | int) -> None:
    del parent[key]  # pyright: ignore[reportArgumentType, reportCallIssue]


def wrong_type(value: object) -> object:
    if isinstance(value, str):
        return 5
    if isinstance(value, bool | int | float):
        return PLANTED
    return [5] if value is None else 5


def all_places() -> list[tuple[Place, object, bool]]:
    return list(places(json.loads(encode(rich_catalog()))))


def test_a_document_with_any_value_of_a_wrong_type_is_refused() -> None:
    found = all_places()
    assert len(found) > 50

    for path, value, _ in found:
        assert_refused_without_quoting(changed(path, put(wrong_type(value))))


def test_a_document_with_a_boolean_for_a_number_is_refused() -> None:
    numbers = [path for path, value, _ in all_places() if type(value) is int]
    assert numbers

    for path in numbers:
        assert_refused_without_quoting(changed(path, put(True)))


def test_a_document_that_misses_a_key_is_refused() -> None:
    # A key whose value is null or empty says nothing, so an encoder or decoder may treat it as optional. A manifest
    # without a rule for words is that of a candidate.
    said = [path for path, value, record in all_places() if record and value not in (None, [], {})]
    needed = [path for path in said if path[-2:] != ('manifest', 'words')]
    assert needed

    for path in needed:
        assert_refused_without_quoting(changed(path, drop))


def test_a_document_with_an_unknown_key_is_refused() -> None:
    records = {path[:-1] for path, _, record in all_places() if record}
    assert records

    for path in records:
        assert_refused_without_quoting(changed((*path, 'SENTINEL-key'), put('SENTINEL-value')), 'SENTINEL-value')


def test_a_document_with_an_unknown_state_is_refused() -> None:
    found = [path for path, value, _ in all_places() if value in ('building', 'complete', 'superseded', 'discarded')]
    assert found

    for path in found:
        assert_refused_without_quoting(changed(path, put('SENTINEL-state')), 'SENTINEL-state')


@pytest.mark.parametrize('name', [UNKNOWN, E, bid(0x20)], ids=['unlisted', 'discarded', 'building'])
def test_a_document_whose_active_build_is_not_a_listed_complete_one_is_refused(name: str) -> None:
    assert_refused_without_quoting(changed(('active',), put(name)), name)


@pytest.mark.parametrize(
    ('path', 'value'),
    [
        (('builds', A, 'manifest', 'kind'), 'SENTINEL-kind'),
        (('builds', A, 'manifest', 'build_id'), UNKNOWN),
        (('builds', A, 'latest', R1, 'build_id'), UNKNOWN),
        (('builds', A, 'passing', R1, 'build_id'), UNKNOWN),
        (('builds', B, 'activation'), None),  # B is active after the rollback from C
        (('builds', B, 'withdrawn'), True),
        (('builds', B, 'activation'), 0),
        (('active',), A),  # B was activated later
        (('active',), None),
        (('builds', A, 'activation'), 4),  # the number of B after the rollback
        (('builds', A, 'activation'), 3),  # the number of C, which is not the last one
        (('builds', A, 'passing', R1, 'passed'), False),
        (('builds', B, 'manifest', 'counts'), None),
        (('builds', B, 'manifest', 'embedding'), None),
        (('builds', bid(0x20), 'state'), 'complete'),  # it was still building
        (('builds', D, 'state'), 'building'),  # it was complete
        (('builds', bid(0x20), 'activation'), 9),  # it is still building
        (('builds', E, 'activation'), 9),  # discarded while building
        (('builds', A, 'manifest', 'releases'), []),
        (
            ('builds', D, 'manifest', 'releases'),
            [{'source': 'ncit', 'version': '1', 'date': None, 'retrieved_at': None}],
        ),
        (('builds', D, 'passing'), {R1: {'build_id': D, 'passed': True}}),  # D was never activated
        (('builds', D, 'withdrawn'), True),
        (('builds', A, 'passing'), {}),  # a production build
        (('builds', E, 'manifest', 'counts'), {'records': 1, 'fields': 1, 'vectors': 1}),  # discarded while building
    ],
    ids=[
        'kind',
        'listed-under-another-id',
        'latest-report',
        'passing-report',
        'active-unnumbered',
        'active-withdrawn',
        'number-zero',
        'active-is-not-the-last',
        'nothing-active',
        'last-number-twice',
        'earlier-number-twice',
        'passing-report-that-failed',
        'complete-without-counts',
        'complete-without-embedding',
        'complete-without-both',
        'building-with-counts',
        'building-with-a-number',
        'discarded-unfinished-with-a-number',
        'no-releases',
        'other-sources',
        'passing-report-before-activation',
        'withdrawn-before-activation',
        'production-activated-without-report',
        'discarded-with-counts-only',
    ],
)
def test_a_document_that_contradicts_itself_is_refused(path: Place, value: object) -> None:
    assert (rich_catalog().active, rich_catalog().builds[B].activation) == (B, 4)
    assert_refused_without_quoting(changed(path, put(value)), UNKNOWN, 'SENTINEL-kind')


def test_a_document_that_holds_builds_of_different_sources_is_refused() -> None:
    document = json.loads(encode(completed(Catalog(), A, releases={'ncit': '1'})))
    other = json.loads(encode(completed(Catalog(), B, releases={'other': '1'})))
    document['builds'] |= other['builds']

    assert_refused_without_quoting(json.dumps(document))


NEW_DAMAGE: dict[str, tuple[Place, object]] = {
    'no-kind': (('profile', 'kinds'), []),
    'blank-kind': (('profile', 'kinds', 0, 'name'), ' '),
    'kind-twice': (('profile', 'kinds', 1, 'name'), 'name'),
    'bad-attribute': (('profile', 'attributes'), ['SENTINEL attribute']),
    'no-policy': (('profile', 'policies'), {}),
    'policy-of-another-source': (('profile', 'policies'), {'SENTINEL-source': {'name': 'p', 'digest': None}}),
    'unknown-similarity': (('embedding', 'similarity'), 'SENTINEL-similarity'),
    'complete-without-words-left-out': (('words_left_out',), None),
    'negative-words-left-out': (('words_left_out',), -1),
    'complete-without-texts': (('texts',), None),
    'negative-texts': (('texts', 'name'), -1),
    'texts-of-an-unknown-kind': (('texts', 'SENTINEL attribute'), 1),
    'texts-without-a-kind': (('texts',), {'name': 1}),
    'words-that-are-a-number': (('words',), 2),
    'words-that-are-a-list': (('words',), ['SENTINEL-words']),
}


@pytest.mark.parametrize(('path', 'value'), NEW_DAMAGE.values(), ids=NEW_DAMAGE)
def test_a_document_with_a_damaged_profile_or_result_is_refused(path: Place, value: object) -> None:
    document = changed(('builds', A, 'manifest', *path), put(value))

    assert_refused_without_quoting(
        document, 'SENTINEL attribute', 'SENTINEL-source', 'SENTINEL-similarity', 'SENTINEL-words'
    )


def test_a_document_of_a_building_build_with_words_left_out_is_refused() -> None:
    assert_refused_without_quoting(changed(('builds', bid(0x20), 'manifest', 'words_left_out'), put(0)))


SHORTENED: dict[str, object] = {'limit': '512 tokens', 'kinds': {'name': 0, 'synonym': 2}}


def with_shortened() -> str:
    """A complete build with its count of shortened texts, of a profile with a kind that is not embedded."""
    plain = profile('ncit')
    begun = replace(manifest(A), profile=replace(plain, kinds=(*plain.kinds, TextKind(name='code', embedded=False))))
    document = json.loads(encode(complete(start(Catalog(), begun), finished(begun))))
    document['builds'][A]['manifest']['shortened'] = SHORTENED
    return json.dumps(document)


BAD_SHORTENED: dict[str, object] = {
    'no-object': 5,
    'list': [],
    'no-limit': {'kinds': {'name': 0, 'synonym': 2}},
    'no-kinds': {'limit': '512 tokens'},
    'unknown-key': SHORTENED | {'SENTINEL-key': 1},
    'limit-that-is-a-number': SHORTENED | {'limit': 512},
    'kinds-that-are-a-list': SHORTENED | {'kinds': [0, 2]},
    'negative-number': SHORTENED | {'kinds': {'name': -1, 'synonym': 2}},
    'text-for-a-number': SHORTENED | {'kinds': {'name': 'SENTINEL-count', 'synonym': 2}},
    'fraction-for-a-number': SHORTENED | {'kinds': {'name': 0.5, 'synonym': 2}},
    'boolean-for-a-number': SHORTENED | {'kinds': {'name': True, 'synonym': 2}},
    'null-for-a-number': SHORTENED | {'kinds': {'name': None, 'synonym': 2}},
    'embedded-kind-missing': SHORTENED | {'kinds': {'synonym': 2}},
    'kind-not-embedded': SHORTENED | {'kinds': {'name': 0, 'synonym': 2, 'code': 0}},
    'kind-not-in-the-profile': SHORTENED | {'kinds': {'name': 0, 'synonym': 2, 'SENTINEL-kind': 0}},
}


@pytest.mark.parametrize('value', BAD_SHORTENED.values(), ids=BAD_SHORTENED)
def test_a_document_with_a_damaged_count_of_shortened_texts_is_refused(value: object) -> None:
    sound = with_shortened()
    kept = decode(sound).builds[A].manifest.shortened
    assert kept is not None and (kept.limit, dict(kept.kinds)) == ('512 tokens', {'name': 0, 'synonym': 2})
    document = json.loads(sound)
    document['builds'][A]['manifest']['shortened'] = value

    assert_refused_without_quoting(json.dumps(document), 'SENTINEL-key', 'SENTINEL-count', 'SENTINEL-kind')


@pytest.mark.parametrize('build_id', [bid(0x20), E], ids=['building', 'discarded-while-building'])
def test_a_document_of_a_build_that_was_not_complete_with_a_count_of_shortened_texts_is_refused(
    build_id: str,
) -> None:
    zeros: dict[str, object] = {'limit': None, 'kinds': {'name': 0, 'synonym': 0}}
    # The same count is sound in a complete build.
    complete_one = decode(changed(('builds', A, 'manifest', 'shortened'), put(zeros))).builds[A].manifest
    assert complete_one.shortened is not None

    assert_refused_without_quoting(changed(('builds', build_id, 'manifest', 'shortened'), put(zeros)))


@pytest.mark.parametrize('version', [0, 3])
def test_a_document_of_another_format_names_both_formats(version: int) -> None:
    with pytest.raises(IndexCompatibilityError) as refusal:
        _ = decode(json.dumps({'format': version, 'something': 'new'}))

    assert str(refusal.value).startswith(f'The catalog has format {version}; this version of the package reads ')
    assert refusal.value.code == 'unsupported_format'


@pytest.mark.parametrize('version', [-1, '1', True, None])
def test_a_document_without_a_valid_format_is_refused(version: object) -> None:
    assert_refused_without_quoting(changed(('format',), put(version)))


def test_a_document_with_a_build_id_that_the_engine_never_gives_is_refused() -> None:
    """A store would refuse the id with a plain ValueError, as if the caller had named it."""
    document = encode(active())
    assert A in document

    with refused(IndexStorageError):
        _ = decode(document.replace(A, 'G' * 32))


def test_the_error_for_a_damaged_document_says_so() -> None:
    with pytest.raises(IndexStorageError, match=r'^The stored catalog is damaged$'):
        _ = decode('')


def test_the_document_keeps_the_retrieval_time_and_a_count_of_zero() -> None:
    begun = replace(manifest(A), releases=(SourceRelease('ncit', '1', None, '2026-12-01T00:00:00Z'),))
    done = replace(finished(begun), counts=Counts(records=0, fields=0, vectors=0))
    catalog = complete(start(Catalog(), begun), done)

    assert decode(encode(catalog)) == catalog


def test_a_catalog_that_could_not_be_read_again_is_not_encoded() -> None:
    begun = manifest(A)
    counted_wrong = replace(finished(begun), counts=Counts(records=-1, fields=0, vectors=0))
    catalog = complete(start(Catalog(), begun), counted_wrong)

    with refused(IndexBuildError):
        _ = encode(catalog)


def test_a_number_too_large_for_a_float_is_refused_in_a_document() -> None:
    document = changed(('builds', A, 'latest', R1, 'score'), put(12345.5))

    assert decode(document)
    assert_refused_without_quoting(document.replace('12345.5', '1e9999'))


@pytest.mark.parametrize('number', [float('nan'), float('inf')])
def test_a_number_that_json_does_not_know_is_refused_in_a_report_and_in_a_document(number: float) -> None:
    with refused(IndexBuildError):
        _ = record_report(never_activated(), A, R1, report(A, score=number))
    assert_refused_without_quoting(changed(('builds', A, 'latest', R1, 'score'), put(number)))


# --- messages --------------------------------------------------------------------------------------------------------

MESSAGES: dict[str, tuple[Callable[[], object], str]] = {
    'no-release': (
        lambda: start(Catalog(), manifest(A, releases={})),
        'A build needs at least one release, and only one of each source',
    ),
    'other-policies': (
        lambda: start(Catalog(), replace(manifest(A), profile=profile('mondo'))),
        'The profile of a build needs a text policy for each source, and for no other',
    ),
    'listed': (lambda: started(building(), A, 'production'), f'Build {A} is listed already'),
    'started-finished': (
        lambda: start(Catalog(), finished(manifest(A))),
        'A build that starts has no counts and no identity of its embedding yet',
    ),
    'other-sources': (
        lambda: started(building(), B, releases={'mondo': '1', 'cl': '1'}),
        'The collection holds ncit, and a build of cl, mondo needs another',
    ),
    'unreadable': (
        lambda: encode(replace(active(), active=None)),
        'The changed catalog contradicts itself and is not stored',
    ),
    'report-not-json': (
        lambda: record_report(never_activated(), A, R1, report(A, score={1, 2})),
        'The evaluation report cannot be stored as JSON',
    ),
    'sample-over-production': (
        lambda: complete_and_activate(
            started(activate(judged((R1, True)), A, R1), B), finished(manifest(B)), expected=A
        ),
        f'A sample cannot replace production build {A}',
    ),
    'unfinished': (
        lambda: complete(building(), manifest(A)),
        'A complete build needs its counts and the identity of its embedding',
    ),
    'completed-late': (
        lambda: complete(discarded(), finished(manifest(A))),
        f'Build {A} is discarded and cannot be completed',
    ),
    'changed': (
        lambda: complete(building(), finished(manifest(A, 'production'))),
        f'Build {A} was started with another manifest',
    ),
    'other-report': (
        lambda: record_report(never_activated(), A, R1, report(B)),
        'The evaluation report belongs to another build',
    ),
    'keep': (lambda: activate(never_activated(), A, R1, keep=0), 'An activation keeps at least one earlier build'),
    'not-admitted': (
        lambda: activate(judged(), A, R1),
        f'Build {A} has not passed an evaluation with this ranking',
    ),
    'not-a-sample': (
        lambda: complete_and_activate(
            started(Catalog(), A, 'production'), finished(manifest(A, 'production')), expected=None
        ),
        'Only a sample is activated together with its completion',
    ),
    'sample-lost-race': (
        lambda: complete_and_activate(started(active(), B), finished(manifest(B)), expected=None),
        'The active build changed meanwhile; retry the update of the sample',
    ),
    'rollback-from-another': (
        lambda: rollback(never_activated(), A, R1),
        f'Build {A} is not active, so a rollback cannot leave it',
    ),
    'nothing-to-return-to': (lambda: rollback(active(), A, R1), 'No earlier build is kept to return to'),
    'discard-active': (lambda: discard(active(), A), f'Build {A} is active or kept for a rollback'),
    'remove-active': (lambda: remove(active(), A), f'Build {A} is complete and cannot be removed'),
    'no-active': (lambda: choose(Catalog(), Pin()), 'No active index is available'),
    'unknown': (lambda: discard(Catalog(), A), f'Unknown build {A}; list the available builds'),
    'not-complete': (lambda: activate(building(), A, R1), f'Build {A} is building, not complete'),
}


@pytest.mark.parametrize(('step', 'message'), MESSAGES.values(), ids=MESSAGES)
def test_a_refusal_says_what_is_wrong(step: Callable[[], object], message: str) -> None:
    with pytest.raises((RuntimeError, ValueError)) as refusal:
        _ = step()

    assert str(refusal.value) == message
