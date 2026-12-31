"""Rules of the catalog that hold after any order of steps and for any stored document."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
import json
from typing import Any

from hypothesis import example
from hypothesis import given
from hypothesis import strategies as st
import pytest

from json_documents import JSON
from json_documents import edited
from terminology_semantic_index.catalog import Build
from terminology_semantic_index.catalog import BuildKind
from terminology_semantic_index.catalog import BuildState
from terminology_semantic_index.catalog import Catalog
from terminology_semantic_index.catalog import Manifest
from terminology_semantic_index.catalog import Pin
from terminology_semantic_index.catalog import activate
from terminology_semantic_index.catalog import choose
from terminology_semantic_index.catalog import complete
from terminology_semantic_index.catalog import complete_and_activate
from terminology_semantic_index.catalog import decode
from terminology_semantic_index.catalog import discard
from terminology_semantic_index.catalog import encode
from terminology_semantic_index.catalog import record_report
from terminology_semantic_index.catalog import removable
from terminology_semantic_index.catalog import remove
from terminology_semantic_index.catalog import rollback
from terminology_semantic_index.catalog import start
from terminology_semantic_index.errors import IndexBuildError
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexCursorError
from terminology_semantic_index.errors import IndexReleaseError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import NoActiveIndexError
from terminology_semantic_index.ingest import SourceRelease
from test_catalog import A
from test_catalog import B
from test_catalog import completed
from test_catalog import finished
from test_catalog import manifest
from test_catalog import profile
from test_catalog import report
from test_catalog import snapshot

type Step = Callable[[Catalog], Catalog]
type Plan = Callable[[Catalog], Step]


# Most random steps would be refused. So a plan takes the arguments of its step from the catalog that it meets.
def _aimed(
    plan: Callable[[Catalog, str], Step], states: tuple[BuildState, ...], build_id: str, catalog: Catalog
) -> Step:
    """Plan the step for the next build in one of these states, or for exactly this one if there is none."""
    fitting = [key for key, build in catalog.builds.items() if build.state in states and key >= build_id]
    return plan(catalog, min(fitting, default=build_id))


def _done(catalog: Catalog, build_id: str) -> Manifest:
    known = catalog.builds.get(build_id)
    return finished(known.manifest if known else manifest(build_id))


def _start(kind: BuildKind, releases: tuple[SourceRelease, ...], _catalog: Catalog, build_id: str) -> Step:
    named = profile(*(release.source for release in releases))
    return partial(start, manifest=replace(manifest(build_id, kind), releases=releases, profile=named))


def _complete(catalog: Catalog, build_id: str) -> Step:
    return partial(complete, manifest=_done(catalog, build_id))


def _update(expected: str | None, catalog: Catalog, build_id: str) -> Step:
    """Finish and activate a sample. Without ``expected``, the active build was read just before."""
    return partial(complete_and_activate, manifest=_done(catalog, build_id), expected=expected or catalog.active)


def _report(ranking: str, named: str | None, verdict: dict[str, object], _catalog: Catalog, build_id: str) -> Step:
    return partial(record_report, build_id=build_id, ranking=ranking, report={'build_id': named or build_id, **verdict})


def _activate(ranking: str, keep: int, _catalog: Catalog, build_id: str) -> Step:
    return partial(activate, build_id=build_id, ranking=ranking, keep=keep)


def _roll_back(ranking: str, from_active: bool, catalog: Catalog, build_id: str) -> Step:
    return partial(rollback, leaving=catalog.active or build_id if from_active else build_id, ranking=ranking)


def _publish(build_id: str, kind: BuildKind, version: str, _catalog: Catalog) -> Step:
    """Start, complete, evaluate and activate a build at once, so that a walk soon has several activated builds."""

    def publish(catalog: Catalog) -> Catalog:
        catalog = completed(catalog, build_id, kind, {'s': version})
        return activate(record_report(catalog, build_id, 'r', report(build_id)), build_id, 'r')

    return publish


def _with_aim(
    plan: Callable[..., Step], *arguments: st.SearchStrategy[Any], states: tuple[BuildState, ...] = ()
) -> st.SearchStrategy[Plan]:
    bound = st.builds(partial, st.just(plan), *arguments)
    return st.builds(partial, st.just(_aimed), bound, st.sampled_from([states, states, states, ()]), _IDS)


# Few names, so that the steps meet.
_IDS = st.sampled_from([letter * 32 for letter in 'abcde'])
_RANKINGS = st.sampled_from(['r', 'r', 'r', 'é'])
_KINDS: st.SearchStrategy[BuildKind] = st.sampled_from(['sample', 'production'])
_VERSIONS = st.sampled_from(['1', '2'])
_TIMES = st.none() | st.text(max_size=5)
_RELEASES = st.tuples(st.builds(SourceRelease, st.just('s'), _VERSIONS, _TIMES, _TIMES)) | st.just(
    (SourceRelease('s', '1'), SourceRelease('ü', '1'))
)
_VERDICTS = st.fixed_dictionaries({'passed': st.sampled_from([True, True, False])}, optional={'details': JSON})
_MOSTLY_NONE = st.none() | st.none() | st.none() | _IDS
_SINGLE: st.SearchStrategy[Plan] = st.one_of(
    _with_aim(_start, _KINDS, _RELEASES),
    _with_aim(_complete, states=('building',)),
    _with_aim(_update, _MOSTLY_NONE, states=('building',)),
    _with_aim(_report, _RANKINGS, _MOSTLY_NONE, _VERDICTS, states=('complete',)),
    _with_aim(_activate, _RANKINGS, st.integers(1, 3), states=('complete',)),
    _with_aim(_roll_back, _RANKINGS, st.sampled_from([True, True, False])),
    _with_aim(lambda _catalog, build_id: partial(discard, build_id=build_id)),
    _with_aim(lambda _catalog, build_id: partial(remove, build_id=build_id), states=('superseded', 'discarded')),
)
_PUBLISH: st.SearchStrategy[Plan] = st.builds(partial, st.just(_publish), _IDS, _KINDS, _VERSIONS)
_NEXT = st.sampled_from([_PUBLISH, _SINGLE, _SINGLE, _SINGLE]).flatmap(lambda plans: plans)
# A list without a stated length would hold about five steps.
WALKS = st.integers(1, 40).flatmap(lambda length: st.lists(_NEXT, min_size=length, max_size=length))


def taken(step: Step, catalog: Catalog) -> Catalog | None:
    """The next catalog, or None if the step was refused. Any other error fails the test."""
    try:
        return step(catalog)
    except IndexBuildError:
        return None


def walked(walk: list[Plan]) -> Catalog:
    catalog = Catalog()
    for plan in walk:
        catalog = taken(plan(catalog), catalog) or catalog
    return catalog


CATALOGS = WALKS.map(walked)


def assert_consistent(catalog: Catalog) -> None:
    """One build is active: the one that was activated last among the complete ones that no rollback withdrew."""
    numbers = {key: build.activation for key, build in catalog.builds.items() if build.activation is not None}
    assert len(set(numbers.values())) == len(numbers)
    serving = [key for key in numbers if catalog.builds[key].state == 'complete' and not catalog.builds[key].withdrawn]
    assert catalog.active == max(serving, key=numbers.__getitem__, default=None)
    for key, build in catalog.builds.items():
        if key not in numbers:
            assert not build.withdrawn and not build.passing, 'only an activation leaves these'
        else:
            assert build.manifest.kind == 'sample' or build.passing, 'a production build passed an evaluation'
    held = [build.manifest for key, build in catalog.builds.items() if key not in removable(catalog)]
    assert len({frozenset(release.source for release in begun.releases) for begun in held}) <= 1


def assert_last_activation_serves(catalog: Catalog) -> None:
    """A rollback is an activation too. A pin finds also the builds that are not active any more, or withdrawn."""
    if catalog.active is not None:
        last = max(build.activation or 0 for build in catalog.builds.values())
        assert catalog.builds[catalog.active].activation == last
    for key, build in catalog.builds.items():
        if build.state == 'complete' and build.activation is not None:
            assert choose(catalog, Pin(build_id=key)) == build


def assert_history(before: Build, after: Build) -> None:
    """An admission is never lost, and a build that was dropped does not come back."""
    assert before.passing.keys() <= after.passing.keys()
    assert before.state == after.state or before.state not in ('superseded', 'discarded')


@given(WALKS)
def test_no_order_of_steps_breaks_the_catalog(walk: list[Plan]) -> None:
    catalog = Catalog()
    for plan in walk:
        before = snapshot(catalog)
        after = taken(plan(catalog), catalog)
        assert snapshot(catalog) == before, 'a step does not change its input'
        if after is None:
            continue
        assert_consistent(after)
        if catalog.active is not None:
            assert after.active is not None, 'a step never leaves the readers without a build'
            assert after.builds[catalog.active].state == 'complete', 'a search that has begun can end'
        assert_last_activation_serves(after)
        for key in catalog.builds.keys() & after.builds.keys():
            assert_history(catalog.builds[key], after.builds[key])
        catalog = after


@given(WALKS)
@example(
    walk=[
        partial(_start, 'production', (SourceRelease('s', '1'),), build_id=A),
        partial(_complete, build_id=A),
        partial(_publish, B, 'sample', '1'),
    ]
)
def test_activating_a_sample_in_any_walk_leaves_waiting_production_unchanged(walk: list[Plan]) -> None:
    catalog = Catalog()
    for plan in walk:
        after = taken(plan(catalog), catalog)
        if after is None:
            continue
        active = after.active
        if active is not None and active != catalog.active and after.builds[active].manifest.kind == 'sample':
            waiting = {
                key: build
                for key, build in catalog.builds.items()
                if build.state == 'complete' and build.manifest.kind == 'production' and build.activation is None
            }
            assert {key: after.builds.get(key) for key in waiting} == waiting
        catalog = after


@given(CATALOGS, _SINGLE)
def test_a_step_whose_answer_was_lost_can_be_repeated(catalog: Catalog, plan: Plan) -> None:
    step = plan(catalog)
    after = taken(step, catalog)

    assert after is None or step(after) == after


@given(CATALOGS)
def test_a_catalog_comes_back_from_its_one_document(catalog: Catalog) -> None:
    document = encode(catalog)

    assert decode(document) == catalog
    listed_backwards = replace(catalog, builds=dict(reversed(list(catalog.builds.items()))))
    assert encode(listed_backwards) == document, 'equal catalogs give equal text'


@given(edited(CATALOGS.map(encode).map(json.loads)).map(json.dumps) | JSON.map(json.dumps) | st.text())
def test_a_document_gives_a_consistent_catalog_or_is_refused(document: str) -> None:
    try:
        catalog = decode(document)
    except (IndexStorageError, IndexCompatibilityError):
        return
    assert_consistent(catalog)
    assert decode(encode(catalog)) == catalog


_PINS = st.builds(
    Pin,
    build_id=st.none() | _IDS,
    releases=st.dictionaries(st.sampled_from(['s', 'ü']), st.sampled_from(['1', '2']), max_size=2),
)


@given(CATALOGS, _PINS)
def test_a_pin_is_served_by_a_build_that_holds_it_or_is_refused(catalog: Catalog, pin: Pin) -> None:
    try:
        build = choose(catalog, pin)
    except (IndexCursorError, IndexReleaseError, NoActiveIndexError):
        return
    assert (build.state, build.activation is None) == ('complete', False)
    assert pin.build_id in (None, build.manifest.build_id)
    assert pin.releases.items() <= {release.source: release.version for release in build.manifest.releases}.items()


def test_a_report_that_is_nested_too_deep_is_refused() -> None:
    nested: Any = None
    for _ in range(2000):
        nested = [nested]

    # Catching the wrong error here keeps its thousand frames out of the report, which pytest needs 20 seconds to write.
    with pytest.raises((IndexBuildError, RecursionError)) as refusal:
        _ = encode(record_report(completed(Catalog(), A), A, 'r', report(A, nested=nested)))
    assert refusal.type is IndexBuildError
    assert 'nested too deeply' in str(refusal.value)
