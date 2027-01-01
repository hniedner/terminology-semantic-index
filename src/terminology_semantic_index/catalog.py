"""The catalog of a collection: every build with its state, and the steps that change it.

A step takes a catalog and returns the next one, or raises. It reads and writes nothing, so a store only has to replace
one document on a condition, and a caller that lost the race repeats the step on the catalog that won.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from functools import partial
import json
from operator import index
from typing import Literal
from typing import SupportsIndex
from typing import cast

from .decoding import EACH
from .decoding import Answer
from .decoding import read_answer
from .decoding import read_build_id
from .decoding import read_choice
from .decoding import read_flag
from .decoding import read_json
from .decoding import read_list
from .decoding import read_number
from .decoding import read_object
from .decoding import read_optional
from .decoding import read_positive
from .decoding import read_text
from .decoding import read_values
from .embeddings import SIMILARITIES
from .embeddings import Similarity
from .errors import IndexBuildError
from .errors import IndexCompatibilityError
from .errors import IndexCursorError
from .errors import IndexEvaluationError
from .errors import IndexReleaseError
from .errors import IndexStateError
from .errors import IndexStorageError
from .errors import NoActiveIndexError
from .ingest import SourceRelease
from .profile import Profile
from .profile import read_profile
from .words import ANALYSER

# The first format has no rule for words in a manifest. Only the candidates of 1.0.0 wrote it.
_FIRST_FORMAT, FORMAT = 1, 2

type BuildState = Literal['building', 'complete', 'superseded', 'discarded']
type BuildKind = Literal['sample', 'production']
type Report = Mapping[str, object]

_STATES: tuple[BuildState, ...] = ('building', 'complete', 'superseded', 'discarded')
BUILD_KINDS: tuple[BuildKind, ...] = ('sample', 'production')
# The keys of a manifest and of the objects in it.
KNOWN_OF_MANIFEST: Mapping[str, object] = {
    'build_id': None,
    'kind': None,
    'releases': dict.fromkeys(('source', 'version', 'date', 'retrieved_at')),
    'started_at': None,
    'profile': {
        'kinds': dict.fromkeys(('name', 'required', 'single', 'embedded', 'words', 'exact')),
        'policies': {EACH: dict.fromkeys(('name', 'digest'))},
        'attributes': None,
    },
    'embedding': dict.fromkeys(('provider', 'model', 'revision', 'dimensions', 'similarity')),
    'counts': dict.fromkeys(('records', 'fields', 'vectors')),
    'words_left_out': None,
    'texts': None,
    'shortened': dict.fromkeys(('limit', 'kinds')),
    'words': None,
}
# Whether a build in this state has its results; one that is discarded can have been building or complete.
_FINISHED: dict[BuildState, tuple[bool, ...]] = {
    'building': (False,),
    'complete': (True,),
    'superseded': (True,),
    'discarded': (True, False),
}
# Builds whose rows are to be deleted.
REMOVABLE = ('superseded', 'discarded')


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
    similarity: Similarity


@dataclass(frozen=True, slots=True, kw_only=True)
class Shortened:
    """How many texts of each embedded kind the model took only in part, and its limit in the words of the provider."""

    limit: str | None
    kinds: Mapping[str, int]


@dataclass(frozen=True, slots=True, kw_only=True)
class Manifest(Answer):
    """What a build was made from.

    ``words_left_out`` is the number of words that were too long for the word index, and ``texts`` the number of texts
    that the build holds of each kind. They, ``counts`` and ``embedding`` are None until the build is complete.
    ``shortened`` stays None if the provider cannot say it. ``words`` names the rule by which the texts were split into
    words and the names compared; it is None in a build of a candidate of 1.0.0.
    """

    build_id: str
    kind: BuildKind
    releases: tuple[SourceRelease, ...]
    started_at: str
    profile: Profile
    embedding: Embedding | None = None
    counts: Counts | None = None
    words_left_out: int | None = None
    texts: Mapping[str, int] | None = None
    shortened: Shortened | None = None
    words: str | None = None

    @classmethod
    def from_dict(cls, value: object) -> Manifest:
        """From the data of ``to_dict``, also of a later version that added fields. ``IndexCompatibilityError``."""
        return read_answer(cls.__name__, read_manifest, KNOWN_OF_MANIFEST, value)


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
    if build.manifest.words != ANALYSER:
        return False
    if build.manifest.kind == 'sample' or ranking in build.passing:
        return True
    return build.activation is None and _passed(build.latest.get(ranking))


def require_own_words(manifest: Manifest) -> None:
    """Refuse a build of another rule for words, in which a search would miss records without a sign."""
    if manifest.words != ANALYSER:
        made = 'of a candidate of 1.0.0' if manifest.words is None else manifest.words
        raise IndexCompatibilityError(
            f'Build {manifest.build_id} holds its words by the rule {made}, and this version searches by {ANALYSER}. '
            'Build it again, from the source or with rebuild(). The version that made it can use it only if this '
            'version has not changed the collection yet',
            code='rebuild_required',
            build_id=manifest.build_id,
            differences={'words': {'build': manifest.words, 'package': ANALYSER}},
        )


def _passed(report: Report | None) -> bool:
    return report is not None and report.get('passed') is True


def removable(catalog: Catalog) -> list[str]:
    """The builds whose rows are to be deleted."""
    return [key for key, build in catalog.builds.items() if build.state in REMOVABLE]


def start(catalog: Catalog, manifest: Manifest) -> Catalog:
    """List a new build as building."""
    _require_unfinished(manifest)
    if not _names_sources(manifest):
        raise IndexBuildError('A build needs at least one release, and only one of each source')
    if not _has_policies(manifest):
        raise IndexBuildError('The profile of a build needs a text policy for each source, and for no other')
    known = catalog.builds.get(manifest.build_id)
    if known is not None:
        if known == Build(manifest=manifest):
            return catalog
        raise IndexStateError(f'Build {manifest.build_id} is listed already')
    _require_sources(catalog, _sources(manifest))
    return _with(catalog, Build(manifest=manifest))


def _held(catalog: Catalog) -> list[Build]:
    return [build for build in catalog.builds.values() if build.state not in REMOVABLE]


def _require_sources(catalog: Catalog, sources: set[str]) -> None:
    for held in (_sources(build.manifest) for build in _held(catalog)):
        if held != sources:
            raise IndexStateError(
                f'The collection holds {_named(held)}, and a build of {_named(sources)} needs another'
            )


def _require_unfinished(manifest: Manifest) -> None:
    if any(result is not None for result in (*_results(manifest), manifest.shortened)):
        raise IndexBuildError('A build that starts has no counts and no identity of its embedding yet')


def _results(manifest: Manifest) -> tuple[object, ...]:
    """What is known only when a build is complete."""
    return manifest.counts, manifest.embedding, manifest.words_left_out, manifest.texts


def _names_sources(manifest: Manifest) -> bool:
    return 0 < len(_sources(manifest)) == len(manifest.releases)


def _has_policies(manifest: Manifest) -> bool:
    return set(manifest.profile.policies) == _sources(manifest)


def _named(sources: set[str]) -> str:
    return ', '.join(sorted(sources))


def _sources(manifest: Manifest) -> set[str]:
    return {release.source for release in manifest.releases}


def complete(catalog: Catalog, manifest: Manifest) -> Catalog:
    """Make a build visible, with the final manifest."""
    if any(result is None for result in _results(manifest)):
        raise IndexBuildError('A complete build needs its counts and the identity of its embedding')
    build = _listed(catalog, manifest.build_id)
    if (build.state, build.manifest) == ('complete', manifest):
        return catalog
    _require_started(build, manifest)
    return _with(catalog, replace(build, manifest=manifest, state='complete'))


def _require_started(build: Build, manifest: Manifest) -> None:
    if build.state != 'building':
        raise IndexStateError(f'Build {manifest.build_id} is {build.state} and cannot be completed')
    begun = replace(manifest, counts=None, embedding=None, words_left_out=None, texts=None, shortened=None)
    if begun != build.manifest:
        raise IndexStateError(f'Build {manifest.build_id} was started with another manifest')


def record_report(catalog: Catalog, build_id: str, ranking: str, report: Report) -> Catalog:
    """Keep the latest report for a ranking, and one that passed once the build has been active."""
    build = find_complete(catalog, build_id)
    if report.get('build_id') != build_id:
        raise IndexBuildError('The evaluation report belongs to another build')
    recorded = replace(build, latest={**build.latest, ranking: _own(report)})
    return _with(catalog, recorded if build.activation is None else _merge_passes(recorded))


def _own(report: Report) -> Report:
    """A copy as the document holds it, so that no change by the caller reaches the catalog."""
    try:
        return cast('Report', json.loads(json.dumps(report, allow_nan=False)))
    except (TypeError, ValueError, RecursionError) as error:
        raise IndexBuildError('The evaluation report cannot be stored as JSON') from error


def _merge_passes(build: Build) -> Build:
    """Keep the reports that passed, so that a later one that fails does not withdraw the admission.

    A sample needs no admission.
    """
    if build.manifest.kind == 'sample':
        return build
    passed = {ranking: report for ranking, report in build.latest.items() if _passed(report)}
    return replace(build, passing={**build.passing, **passed})


def activate(catalog: Catalog, build_id: str, ranking: str, *, keep: int = 1) -> Catalog:
    """Name the active build, keep the builds that were active last, and supersede the other complete ones.

    A sample keeps complete production builds that have never been active. It cannot replace an active production
    build.
    """
    require_keep(keep)
    return _activated(catalog, _admitted(catalog, build_id, ranking), keep)


def require_keep(keep: int) -> None:
    if isinstance(keep, bool) or not isinstance(cast('object', keep), SupportsIndex) or index(keep) < 1:
        raise ValueError('An activation keeps at least one earlier build')


def _activated(catalog: Catalog, build: Build, keep: int) -> Catalog:
    build_id = build.manifest.build_id
    if build_id == catalog.active:
        return catalog
    kept = {build_id, *_earlier(catalog, build_id)[:keep]}
    sample = build.manifest.kind == 'sample'
    remaining = _superseding(catalog, kept, keep_waiting_production=sample)
    if sample:
        _require_no_production(catalog)
        return _switched(remaining, build)
    return _switched(_leaving_samples(remaining), build)


def _leaving_samples(catalog: Catalog) -> Catalog:
    """From the first production build on, no rollback goes to a sample. Pages begun on one can be finished."""
    left = {
        key: replace(build, withdrawn=True)
        for key, build in catalog.builds.items()
        if _kept_activation(build) and build.manifest.kind == 'sample'
    }
    return replace(catalog, builds={**catalog.builds, **left})


def _superseding(catalog: Catalog, kept: set[str], *, keep_waiting_production: bool) -> Catalog:
    superseded = {
        key: replace(build, state='superseded')
        for key, build in catalog.builds.items()
        if key not in kept and _can_be_superseded(build, keep_waiting_production=keep_waiting_production)
    }
    return replace(catalog, builds={**catalog.builds, **superseded})


def _can_be_superseded(build: Build, *, keep_waiting_production: bool) -> bool:
    """A complete build, and if wanted not a production build that still waits for its first activation."""
    return build.state == 'complete' and not (
        keep_waiting_production and build.manifest.kind == 'production' and build.activation is None
    )


def _earlier(catalog: Catalog, build_id: str) -> list[str]:
    """The builds other than this one that a rollback could return to, the one activated last first."""
    return [key for key in _kept(catalog) if key != build_id]


def _kept(catalog: Catalog) -> list[str]:
    numbers = {key: _kept_activation(build) for key, build in catalog.builds.items()}
    return sorted(filter(numbers.get, numbers), key=numbers.__getitem__, reverse=True)


def _kept_activation(build: Build) -> int:
    """The number of its last activation, or 0 if it is not active and not kept for a rollback."""
    return 0 if build.state != 'complete' or build.withdrawn else build.activation or 0


def is_kept(catalog: Catalog, build_id: str) -> bool:
    """Whether the build is active or kept for a rollback."""
    build = catalog.builds.get(build_id)
    return build is not None and _kept_activation(build) > 0


def _switched(catalog: Catalog, build: Build) -> Catalog:
    number = 1 + max(other.activation or 0 for other in catalog.builds.values())
    active = replace(_merge_passes(build), activation=number, withdrawn=False)
    return replace(_with(catalog, active), active=build.manifest.build_id)


def _admitted(catalog: Catalog, build_id: str, ranking: str) -> Build:
    build = find_complete(catalog, build_id)
    require_own_words(build.manifest)
    if not is_admitted(build, ranking):
        raise IndexEvaluationError(f'Build {build_id} has not passed an evaluation with this ranking')
    return build


def complete_and_activate(catalog: Catalog, manifest: Manifest, *, expected: str | None, keep: int = 1) -> Catalog:
    """Publish a sample in one step, unless another build than ``expected`` is active.

    Like every sample, it never replaces a production build.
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
    return _activated(completed, build, keep=keep)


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
        raise _nowhere_to_return(catalog, leaving)
    target = _admitted(catalog, earlier[0], ranking)
    return _switched(_with(catalog, replace(build, withdrawn=True)), target)


def _nowhere_to_return(catalog: Catalog, leaving: str) -> IndexStateError | IndexEvaluationError:
    is_production = catalog.builds[leaving].manifest.kind == 'production'
    if is_production and any(map(_was_active_sample, catalog.builds.values())):
        return IndexEvaluationError('Only a sample was active before, and a sample never replaces a production build')
    return IndexStateError('No earlier build is kept to return to')


def _was_active_sample(build: Build) -> bool:
    return (build.manifest.kind, build.state) == ('sample', 'complete') and build.activation is not None


def discard(catalog: Catalog, build_id: str) -> Catalog:
    """Give up a build that is neither active nor kept for a rollback."""
    build = _listed(catalog, build_id)
    if build.state in REMOVABLE:
        return catalog
    if _kept_activation(build):
        raise IndexStateError(f'Build {build_id} is active or kept for a rollback')
    return _with(catalog, replace(build, state='discarded'))


def remove(catalog: Catalog, build_id: str) -> Catalog:
    """Drop a build whose rows are gone."""
    if build_id not in catalog.builds:
        return catalog
    if (state := catalog.builds[build_id].state) not in REMOVABLE:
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
        raise IndexReleaseError(dict(releases), _versions(catalog), build_id=build_id, pinned=_release_versions(build))
    return build


def _holding(catalog: Catalog, releases: Mapping[str, str]) -> Build:
    for key in _kept(catalog):
        if _holds(catalog.builds[key], releases):
            return catalog.builds[key]
    raise IndexReleaseError(dict(releases), _versions(catalog))


def _holds(build: Build, releases: Mapping[str, str]) -> bool:
    return releases.items() <= _release_versions(build).items()


def _release_versions(build: Build) -> dict[str, str]:
    return {release.source: release.version for release in build.manifest.releases}


def _versions(catalog: Catalog) -> dict[str, str]:
    active = catalog.builds.get(catalog.active or '')
    return {} if active is None else _release_versions(active)


def _listed(catalog: Catalog, build_id: str) -> Build:
    build = catalog.builds.get(build_id) if isinstance(cast('object', build_id), str) else None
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
        return _catalog(read_json(document))
    except (TypeError, ValueError, RecursionError):
        damaged = IndexStorageError('The stored catalog is damaged')
    raise damaged  # outside the handler, whose error quotes the text


def _catalog(value: object) -> Catalog:
    version = read_number(read_object(value).get('format'))
    if version not in {_FIRST_FORMAT, FORMAT}:
        raise IndexCompatibilityError(
            f'The catalog has format {version}; this version of the package reads {_FIRST_FORMAT} and {FORMAT}',
            code='unsupported_format',
        )
    _, builds, active = read_values(value, 'format', 'builds', 'active')
    catalog = Catalog(
        builds={read_build_id(key): _build(key, build) for key, build in read_object(builds).items()},
        active=read_optional(read_text, active),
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
    manifest, state, activation, withdrawn, latest, passing = read_values(
        value, 'manifest', 'state', 'activation', 'withdrawn', 'latest', 'passing'
    )
    build = Build(
        manifest=read_manifest(manifest),
        state=read_choice(state, _STATES),
        activation=read_optional(read_positive, activation),
        withdrawn=read_flag(withdrawn),
        latest=_reports(key, latest),
        passing=_reports(key, passing),
    )
    if build.manifest.build_id != key or not all(map(_passed, build.passing.values())):
        raise ValueError
    if not (_names_sources(build.manifest) and _has_policies(build.manifest)):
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


def _is_partly_finished(manifest: Manifest) -> bool:
    is_early = manifest.counts is None and manifest.shortened is not None
    return is_early or len({result is None for result in _results(manifest)}) > 1


def _require_finished(build: Build) -> None:
    """A build has counts and an embedding once it was complete, and a number only after that."""
    finished = build.manifest.counts is not None
    if finished not in _FINISHED[build.state] or _is_partly_finished(build.manifest):
        raise ValueError
    if build.activation is not None and not finished:
        raise ValueError


def _reports(build_id: str, value: object) -> dict[str, Report]:
    reports = {ranking: read_object(report) for ranking, report in read_object(value).items()}
    if any(report.get('build_id') != build_id for report in reports.values()):
        raise ValueError
    return dict(reports)


def read_manifest(value: object) -> Manifest:
    build_id, kind, releases, started_at, profile, embedding, counts, left_out, texts, shortened, words = read_values(
        {'words': None, **read_object(value)},  # a candidate of 1.0.0 wrote none
        'build_id',
        'kind',
        'releases',
        'started_at',
        'profile',
        'embedding',
        'counts',
        'words_left_out',
        'texts',
        'shortened',
        'words',
    )
    read = read_profile(profile)
    return Manifest(
        build_id=read_text(build_id),
        kind=read_choice(kind, BUILD_KINDS),
        releases=tuple(_release(release) for release in read_list(releases)),
        started_at=read_text(started_at),
        profile=read,
        embedding=read_optional(_embedding, embedding),
        counts=read_optional(_counts, counts),
        words_left_out=read_optional(read_number, left_out),
        texts=read_optional(partial(_numbers, {kind.name for kind in read.kinds}), texts),
        shortened=read_optional(partial(_shortened, read), shortened),
        words=read_optional(read_text, words),
    )


def _shortened(profile: Profile, value: object) -> Shortened:
    limit, kinds = read_values(value, 'limit', 'kinds')
    embedded = {kind.name for kind in profile.kinds if kind.embedded}
    return Shortened(limit=read_optional(read_text, limit), kinds=_numbers(embedded, kinds))


def _numbers(kinds: set[str], value: object) -> dict[str, int]:
    """One number for each of these kinds."""
    counted = {name: read_number(count) for name, count in read_object(value).items()}
    if counted.keys() != kinds:
        raise ValueError
    return counted


def _release(value: object) -> SourceRelease:
    source, version, date, retrieved_at = read_values(value, 'source', 'version', 'date', 'retrieved_at')
    return SourceRelease(
        read_text(source), read_text(version), read_optional(read_text, date), read_optional(read_text, retrieved_at)
    )


def _embedding(value: object) -> Embedding:
    provider, model, revision, dimensions, similarity = read_values(
        value, 'provider', 'model', 'revision', 'dimensions', 'similarity'
    )
    return Embedding(
        provider=read_text(provider),
        model=read_text(model),
        revision=read_optional(read_text, revision),
        dimensions=read_number(dimensions),
        similarity=read_choice(similarity, SIMILARITIES),
    )


def _counts(value: object) -> Counts:
    records, fields, vectors = (read_number(count) for count in read_values(value, 'records', 'fields', 'vectors'))
    return Counts(records=records, fields=fields, vectors=vectors)
