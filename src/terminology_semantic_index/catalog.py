"""The catalog of a collection: every build with its state, and the steps that change it.

A step takes a catalog and returns the next one, or raises. It reads and writes nothing, so a store only has to replace
one document on a condition, and a caller that lost the race repeats the step on the catalog that won.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
import json
import math
from typing import Literal
from typing import cast

from .errors import IndexBuildError
from .errors import IndexCompatibilityError
from .errors import IndexCursorError
from .errors import IndexEvaluationError
from .errors import IndexReleaseError
from .errors import IndexStateError
from .errors import IndexStorageError
from .errors import NoActiveIndexError
from .ingest import SourceRelease

FORMAT = 1

type BuildState = Literal['building', 'complete', 'superseded', 'discarded']
type BuildKind = Literal['sample', 'production']
type Report = Mapping[str, object]

_STATES: tuple[BuildState, ...] = ('building', 'complete', 'superseded', 'discarded')
_KINDS: tuple[BuildKind, ...] = ('sample', 'production')
# Whether a build in this state has its results; one that is discarded can have been building or complete.
_FINISHED: dict[BuildState, tuple[bool, ...]] = {
    'building': (False,),
    'complete': (True,),
    'superseded': (True,),
    'discarded': (True, False),
}
# Builds whose rows are to be deleted.
_REMOVABLE = ('superseded', 'discarded')


@dataclass(frozen=True, slots=True, kw_only=True)
class Counts:
    """What a build holds. A field of a kind that is not embedded has no vector."""

    records: int
    fields: int
    vectors: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Embedding:
    """The identity of the model that made the vectors of a build."""

    provider: str
    model: str
    revision: str | None
    dimensions: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Manifest:
    """What a build was made from. ``counts`` and ``embedding`` are None until the build is complete."""

    build_id: str
    kind: BuildKind
    releases: tuple[SourceRelease, ...]
    started_at: str
    embedding: Embedding | None = None
    counts: Counts | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Build:
    """A build in the catalog.

    ``activation`` is the number of its last activation, None if it was never active. ``latest`` and ``passing`` hold
    evaluation reports by ranking identity.
    """

    manifest: Manifest
    state: BuildState = 'building'
    activation: int | None = None
    withdrawn: bool = False
    latest: Mapping[str, Report] = field(default_factory=dict[str, Report])
    passing: Mapping[str, Report] = field(default_factory=dict[str, Report])


@dataclass(frozen=True, slots=True, kw_only=True)
class Pin:
    """The build that a caller expects: one build id, or the release of each named source."""

    build_id: str | None = None
    releases: Mapping[str, str] = field(default_factory=dict[str, str])


@dataclass(frozen=True, slots=True, kw_only=True)
class Catalog:
    builds: Mapping[str, Build] = field(default_factory=dict[str, Build])
    active: str | None = None


def is_admitted(build: Build, ranking: str) -> bool:
    """Whether the build may be served with this ranking. Once activated, only a report that passed counts."""
    if build.manifest.kind == 'sample' or ranking in build.passing:
        return True
    return build.activation is None and _passed(build.latest.get(ranking))


def _passed(report: Report | None) -> bool:
    return report is not None and report.get('passed') is True


def removable(catalog: Catalog) -> list[str]:
    """The builds whose rows are to be deleted."""
    return [key for key, build in catalog.builds.items() if build.state in _REMOVABLE]


def start(catalog: Catalog, manifest: Manifest) -> Catalog:
    """List a new build as building."""
    _require_unfinished(manifest)
    if not _names_sources(manifest):
        raise IndexBuildError('A build needs at least one release, and only one of each source')
    known = catalog.builds.get(manifest.build_id)
    if known is not None:
        if known == Build(manifest=manifest):
            return catalog
        raise IndexStateError(f'Build {manifest.build_id} is listed already')
    _require_sources(catalog, _sources(manifest))
    return _with(catalog, Build(manifest=manifest))


def _held(catalog: Catalog) -> list[Build]:
    return [build for build in catalog.builds.values() if build.state not in _REMOVABLE]


def _require_sources(catalog: Catalog, sources: set[str]) -> None:
    for held in (_sources(build.manifest) for build in _held(catalog)):
        if held != sources:
            raise IndexStateError(
                f'The collection holds {_named(held)}, and a build of {_named(sources)} needs another'
            )


def _require_unfinished(manifest: Manifest) -> None:
    if manifest.counts is not None or manifest.embedding is not None:
        raise IndexBuildError('A build that starts has no counts and no identity of its embedding yet')


def _names_sources(manifest: Manifest) -> bool:
    return 0 < len(_sources(manifest)) == len(manifest.releases)


def _named(sources: set[str]) -> str:
    return ', '.join(sorted(sources))


def _sources(manifest: Manifest) -> set[str]:
    return {release.source for release in manifest.releases}


def complete(catalog: Catalog, manifest: Manifest) -> Catalog:
    """Make a build visible, with the final manifest."""
    if manifest.counts is None or manifest.embedding is None:
        raise IndexBuildError('A complete build needs its counts and the identity of its embedding')
    build = _listed(catalog, manifest.build_id)
    if (build.state, build.manifest) == ('complete', manifest):
        return catalog
    _require_started(build, manifest)
    return _with(catalog, replace(build, manifest=manifest, state='complete'))


def _require_started(build: Build, manifest: Manifest) -> None:
    if build.state != 'building':
        raise IndexStateError(f'Build {manifest.build_id} is {build.state} and cannot be completed')
    if replace(manifest, counts=None, embedding=None) != build.manifest:
        raise IndexStateError(f'Build {manifest.build_id} was started with another manifest')


def record_report(catalog: Catalog, build_id: str, ranking: str, report: Report) -> Catalog:
    """Keep the latest report for a ranking, and one that passed once the build has been active."""
    build = find_complete(catalog, build_id)
    if report.get('build_id') != build_id:
        raise IndexBuildError('The evaluation report belongs to another build')
    recorded = replace(build, latest={**build.latest, ranking: _own(report)})
    return _with(catalog, recorded if build.activation is None else _frozen(recorded))


def _own(report: Report) -> Report:
    """A copy as the document holds it, so that no change by the caller reaches the catalog."""
    try:
        return cast('Report', json.loads(json.dumps(report, allow_nan=False)))
    except (TypeError, ValueError, RecursionError) as error:
        raise IndexBuildError('The evaluation report cannot be stored as JSON') from error


def _frozen(build: Build) -> Build:
    """Keep the reports that passed, so that a later one that fails does not withdraw the admission."""
    passed = {ranking: report for ranking, report in build.latest.items() if _passed(report)}
    return replace(build, passing={**build.passing, **passed})


def activate(catalog: Catalog, build_id: str, ranking: str, *, keep: int = 1) -> Catalog:
    """Name the active build, keep the builds that were active last, and supersede the other complete ones."""
    if keep < 1:
        raise ValueError('An activation keeps at least one earlier build')
    return _activated(catalog, _admitted(catalog, build_id, ranking), keep)


def _activated(catalog: Catalog, build: Build, keep: int) -> Catalog:
    build_id = build.manifest.build_id
    if build_id == catalog.active:
        return catalog
    kept = {build_id, *_earlier(catalog, build_id)[:keep]}
    return _switched(_superseding(catalog, kept), build)


def _superseding(catalog: Catalog, kept: set[str]) -> Catalog:
    superseded = {
        key: replace(build, state='superseded')
        for key, build in catalog.builds.items()
        if build.state == 'complete' and key not in kept
    }
    return replace(catalog, builds={**catalog.builds, **superseded})


def _earlier(catalog: Catalog, build_id: str) -> list[str]:
    """The builds other than this one that a rollback could return to, the one activated last first."""
    return [key for key in _kept(catalog) if key != build_id]


def _kept(catalog: Catalog) -> list[str]:
    numbers = {key: _served(build) for key, build in catalog.builds.items()}
    return sorted(filter(numbers.get, numbers), key=numbers.__getitem__, reverse=True)


def _served(build: Build) -> int:
    """The number of its last activation, or 0 if it is not active and not kept for a rollback."""
    return 0 if build.state != 'complete' or build.withdrawn else build.activation or 0


def _switched(catalog: Catalog, build: Build) -> Catalog:
    number = 1 + max(other.activation or 0 for other in catalog.builds.values())
    active = replace(_frozen(build), activation=number, withdrawn=False)
    return replace(_with(catalog, active), active=build.manifest.build_id)


def _admitted(catalog: Catalog, build_id: str, ranking: str) -> Build:
    build = find_complete(catalog, build_id)
    if not is_admitted(build, ranking):
        raise IndexEvaluationError(f'Build {build_id} has not passed an evaluation with this ranking')
    return build


def complete_and_activate(catalog: Catalog, manifest: Manifest, *, expected: str | None) -> Catalog:
    """Publish a sample in one step, unless another build became active since ``expected`` was read.

    An update of a sample never replaces a production build; only ``activate`` can do that.
    """
    if manifest.kind != 'sample':
        raise IndexBuildError('Only a sample is activated together with its completion')
    completed = complete(catalog, manifest)
    build = completed.builds[manifest.build_id]
    if catalog.active == manifest.build_id:
        return completed
    # A number means that this step succeeded before, and that a rollback or another activation followed.
    if catalog.active != expected or build.activation is not None:
        raise IndexStateError('The active build changed meanwhile; retry the update of the sample')
    _require_no_production(catalog)
    return _activated(completed, build, keep=1)


def _require_no_production(catalog: Catalog) -> None:
    if catalog.active is not None and catalog.builds[catalog.active].manifest.kind == 'production':
        raise IndexEvaluationError(f'A sample cannot replace production build {catalog.active}')


def rollback(catalog: Catalog, leaving: str, ranking: str) -> Catalog:
    """Withdraw the active build and return to the one that was active before it."""
    build = _listed(catalog, leaving)
    if build.withdrawn:
        return catalog
    if leaving != catalog.active:
        raise IndexStateError(f'Build {leaving} is not active, so a rollback cannot leave it')
    earlier = _earlier(catalog, leaving)
    if not earlier:
        raise IndexStateError('No earlier build is kept to return to')
    target = _admitted(catalog, earlier[0], ranking)
    return _switched(_with(catalog, replace(build, withdrawn=True)), target)


def discard(catalog: Catalog, build_id: str) -> Catalog:
    """Give up a build that is neither active nor kept for a rollback."""
    build = _listed(catalog, build_id)
    if build.state in _REMOVABLE:
        return catalog
    if _served(build):
        raise IndexStateError(f'Build {build_id} is active or kept for a rollback')
    return _with(catalog, replace(build, state='discarded'))


def remove(catalog: Catalog, build_id: str) -> Catalog:
    """Drop a build whose rows are gone."""
    if build_id not in catalog.builds:
        return catalog
    if (state := catalog.builds[build_id].state) not in _REMOVABLE:
        raise IndexStateError(f'Build {build_id} is {state} and cannot be removed')
    return replace(catalog, builds={key: build for key, build in catalog.builds.items() if key != build_id})


def choose(catalog: Catalog, pin: Pin) -> Build:
    """The build that serves a read. Whether it is admitted under a ranking is a separate question."""
    if pin.build_id is not None:
        return _pinned(catalog, pin.build_id, pin.releases)
    if pin.releases:
        return _holding(catalog, pin.releases)
    if catalog.active is None:
        raise NoActiveIndexError('No active index is available')
    return catalog.builds[catalog.active]


def _pinned(catalog: Catalog, build_id: str, releases: Mapping[str, str]) -> Build:
    # A build that a rollback withdrew still serves the pages that a caller has begun to read.
    build = catalog.builds.get(build_id)
    if build is None or build.state != 'complete' or build.activation is None:
        raise IndexCursorError(dict(releases), _versions(catalog), build_id=build_id)
    if not _holds(build, releases):
        raise IndexReleaseError(dict(releases), _versions(catalog))
    return build


def _holding(catalog: Catalog, releases: Mapping[str, str]) -> Build:
    for key in _kept(catalog):
        if _holds(catalog.builds[key], releases):
            return catalog.builds[key]
    raise IndexReleaseError(dict(releases), _versions(catalog))


def _holds(build: Build, releases: Mapping[str, str]) -> bool:
    return releases.items() <= {release.source: release.version for release in build.manifest.releases}.items()


def _versions(catalog: Catalog) -> dict[str, str]:
    active = catalog.builds.get(catalog.active or '')
    return {} if active is None else {release.source: release.version for release in active.manifest.releases}


def _listed(catalog: Catalog, build_id: str) -> Build:
    build = catalog.builds.get(build_id)
    if build is None:
        raise IndexStateError(f'Unknown build {build_id}; list the available builds')
    return build


def find_complete(catalog: Catalog, build_id: str) -> Build:
    """A build with all its rows, also one that was never activated."""
    build = _listed(catalog, build_id)
    if build.state != 'complete':
        raise IndexStateError(f'Build {build_id} is {build.state}, not complete')
    return build


def _with(catalog: Catalog, build: Build) -> Catalog:
    return replace(catalog, builds={**catalog.builds, build.manifest.build_id: build})


def encode(catalog: Catalog) -> str:
    """The catalog as JSON. Equal catalogs give equal text, and no text is given that ``decode`` would refuse."""
    try:
        document = json.dumps({'format': FORMAT, **asdict(catalog)}, sort_keys=True)
        _ = decode(document)
    except RecursionError as error:
        raise IndexBuildError('A report is nested too deeply to be stored') from error
    except IndexStorageError as error:
        raise IndexBuildError('The changed catalog contradicts itself and is not stored') from error
    return document


def decode(document: str) -> Catalog:
    """Read a stored catalog. The error for a damaged one does not repeat its text."""
    try:
        return _catalog(cast('object', json.loads(document, parse_constant=_finite, parse_float=_finite)))
    except (TypeError, ValueError, RecursionError):
        damaged = IndexStorageError('The stored catalog is damaged')
    raise damaged  # outside the handler, whose error quotes the text


def _finite(text: str) -> float:
    """Python also reads NaN and Infinity, and a number that is too large as infinity."""
    number = float(text)
    if not math.isfinite(number):
        raise ValueError
    return number


def _catalog(value: object) -> Catalog:
    version = _number(_object(value).get('format'))
    if version != FORMAT:
        raise IndexCompatibilityError(f'The catalog has format {version}; this version of the package reads {FORMAT}')
    _, builds, active = _values(value, 'format', 'builds', 'active')
    catalog = Catalog(
        builds={key: _build(key, build) for key, build in _object(builds).items()}, active=_optional(_text, active)
    )
    _require_order(catalog)
    if len({frozenset(_sources(build.manifest)) for build in _held(catalog)}) > 1:
        raise ValueError
    return catalog


def _require_order(catalog: Catalog) -> None:
    numbers = [build.activation for build in catalog.builds.values() if build.activation is not None]
    last = next(iter(_kept(catalog)), None)
    if len(set(numbers)) != len(numbers) or catalog.active != last:
        raise ValueError


def _build(key: str, value: object) -> Build:
    manifest, state, activation, withdrawn, latest, passing = _values(
        value, 'manifest', 'state', 'activation', 'withdrawn', 'latest', 'passing'
    )
    build = Build(
        manifest=_manifest(manifest),
        state=_choice(state, _STATES),
        activation=_optional(_positive, activation),
        withdrawn=_flag(withdrawn),
        latest=_reports(key, latest),
        passing=_reports(key, passing),
    )
    if build.manifest.build_id != key or not _names_sources(build.manifest):
        raise ValueError
    if not all(map(_passed, build.passing.values())):
        raise ValueError
    _require_finished(build)
    _require_history(build)
    return build


def _require_history(build: Build) -> None:
    """Only an activation keeps a passing report, and a production build is not activated without one."""
    if build.activation is None:
        contradiction = build.withdrawn or bool(build.passing)
    else:
        contradiction = build.manifest.kind == 'production' and not build.passing
    if contradiction:
        raise ValueError


def _require_finished(build: Build) -> None:
    """A build has counts and an embedding once it was complete, and a number only after that."""
    finished = build.manifest.counts is not None
    if finished != (build.manifest.embedding is not None) or finished not in _FINISHED[build.state]:
        raise ValueError
    if build.activation is not None and not finished:
        raise ValueError


def _reports(build_id: str, value: object) -> dict[str, Report]:
    reports = {ranking: _object(report) for ranking, report in _object(value).items()}
    if any(report.get('build_id') != build_id for report in reports.values()):
        raise ValueError
    return dict(reports)


def _manifest(value: object) -> Manifest:
    build_id, kind, releases, started_at, embedding, counts = _values(
        value, 'build_id', 'kind', 'releases', 'started_at', 'embedding', 'counts'
    )
    return Manifest(
        build_id=_text(build_id),
        kind=_choice(kind, _KINDS),
        releases=tuple(_release(release) for release in _list(releases)),
        started_at=_text(started_at),
        embedding=_optional(_embedding, embedding),
        counts=_optional(_counts, counts),
    )


def _release(value: object) -> SourceRelease:
    source, version, date, retrieved_at = _values(value, 'source', 'version', 'date', 'retrieved_at')
    return SourceRelease(_text(source), _text(version), _optional(_text, date), _optional(_text, retrieved_at))


def _embedding(value: object) -> Embedding:
    provider, model, revision, dimensions = _values(value, 'provider', 'model', 'revision', 'dimensions')
    return Embedding(
        provider=_text(provider),
        model=_text(model),
        revision=_optional(_text, revision),
        dimensions=_number(dimensions),
    )


def _counts(value: object) -> Counts:
    records, fields, vectors = (_number(count) for count in _values(value, 'records', 'fields', 'vectors'))
    return Counts(records=records, fields=fields, vectors=vectors)


def _values(value: object, *keys: str) -> list[object]:
    """The values of an object that has exactly these keys."""
    stored = _object(value)
    if stored.keys() != set(keys):
        raise ValueError
    return [stored[key] for key in keys]


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError
    return cast('dict[str, object]', value)


def _list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise TypeError
    return cast('list[object]', value)


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError
    return value


def _number(value: object) -> int:
    if type(value) is not int or value < 0:
        raise TypeError
    return value


def _positive(value: object) -> int:
    if (number := _number(value)) == 0:
        raise ValueError
    return number


def _flag(value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError
    return value


def _choice[Name: str](value: object, names: tuple[Name, ...]) -> Name:
    for name in names:
        if name == value:
            return name
    raise ValueError


def _optional[Value](read: Callable[[object], Value], value: object) -> Value | None:
    return None if value is None else read(value)
