"""The index over one collection of any store: builds, their evaluation and activation, and the search."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from contextlib import closing
from contextlib import contextmanager
from contextlib import nullcontext
from contextlib import suppress
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from functools import partial
from itertools import chain
from typing import TYPE_CHECKING
from typing import Protocol
from typing import cast
from typing import runtime_checkable
from uuid import uuid4

from .addresses import without_address
from .arrays import load_numpy
from .building import embedding_of
from .building import require_known_similarity
from .building import require_same_model
from .building import without_repeated_keys
from .building import write_build
from .catalog import BUILD_KINDS
from .catalog import Catalog
from .catalog import Manifest
from .catalog import Pin
from .catalog import activate
from .catalog import choose
from .catalog import complete
from .catalog import complete_and_activate
from .catalog import discard
from .catalog import find_complete
from .catalog import is_admitted
from .catalog import record_report
from .catalog import require_keep
from .catalog import require_own_words
from .catalog import rollback
from .catalog import start
from .collection import Collection
from .comparison import Measured
from .comparison import compare_rankings
from .completion import NameCompletion
from .entries import prepare
from .errors import IndexBuildError
from .errors import IndexCapabilityError
from .errors import IndexCompatibilityError
from .errors import IndexEvaluationError
from .errors import IndexQueryError
from .errors import IndexStateError
from .errors import IndexStorageError
from .errors import SemanticIndexError
from .errors import StoreLockedError
from .errors import StoreRoleError
from .errors import StoreTimeoutError
from .evaluation import DEPTH
from .evaluation import binding
from .evaluation import expected_records
from .evaluation import report_of
from .evaluation import require_same_binding
from .exporting import embedded_texts_of
from .exporting import write_vectors
from .fusion import MODES
from .fusion import Ranking
from .ingest import SourceRelease
from .ingest import utc_now
from .profile import Profile
from .profile import iterator_of
from .results import Activation
from .results import BuildStatus
from .results import Completion
from .results import Completions
from .results import Page
from .results import Readiness
from .results import RecordSnapshot
from .searching import MAX_QUERY_WORDS
from .searching import Query
from .searching import find_page
from .searching import find_record
from .searching import require_filter
from .searching import words_not_searched
from .spool import spooled
from .spool import stored_entries
from .store import BuildGoneError
from .store import Checking
from .store import Compacting
from .store import Endangered
from .store import Filter
from .store import Marking
from .store import RecordId
from .store import VectorSearch
from .store import Waiting
from .store import WordStartCompletion
from .store import _without_waiting  # pyright: ignore[reportPrivateUsage] - internal store retry scope
from .words import ANALYSER
from .words import find_words
from .words import is_storable
from .words import name_key
from .words import plain

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Container
    from collections.abc import Generator
    from collections.abc import Sequence
    from contextlib import AbstractContextManager
    from pathlib import Path

    from .catalog import Build
    from .catalog import BuildKind
    from .catalog import Report
    from .embeddings import EmbeddingProvider
    from .entries import Entry
    from .evaluation_sets import EvaluationSet
    from .evaluation_sets import Questions
    from .exporting import EmbeddedText
    from .fusion import Mode
    from .ingest import SourceRecord
    from .profile import TextKind
    from .results import WordMatch
    from .store import Store

__all__ = ['CompletionReader', 'IndexReader', 'SemanticIndex']

_RANKING = Ranking()
_ANY = Filter()
# One word, so that a store looks it up like any other. A text that holds it only makes the check of readiness longer.
_NOWHERE = 'tsi0looks0whether0the0build0can0be0searched'
_ACTIVE = Pin()
_MOST_COMPLETIONS = 100
_SHORTEST_WORD_START = 2


class IndexReader(Protocol):
    """What a search application needs. A local index, a client of a remote one and a stub can take each other's place.

    All arguments are plain values. An application that runs without an index has a stub of its own, whose operations
    raise ``IndexCapabilityError`` with the code ``switched_off``.
    """

    def get_active_manifest(self) -> Manifest | None:
        """The active build, or None if there is none. It says nothing about whether this index can serve it."""
        ...

    def verify_active(self, *, pin: Pin = ...) -> Readiness:
        """Check the build that serves, without embedding anything, or raise the reason why it cannot be served."""
        ...

    def get_record_snapshot(self, key: str, *, source: str | None = None, pin: Pin = ...) -> RecordSnapshot:
        """One record of the build that serves. The source can be left out if the build has only one.

        No model is involved, so that of the index is not compared with that of the build.
        """
        ...

    def search_page(  # noqa: PLR0913 - plain values
        self,
        query: str,
        *,
        limit: int = 10,
        mode: Mode = 'hybrid',
        offset: int = 0,
        condition: Filter = ...,
        pin: Pin = ...,
        word_match: WordMatch = 'any',
        names_only: bool = False,
        include_matched_text: bool = False,
    ) -> Page:
        """A page of the build that serves. The build id in its manifest, as a pin, keeps the next page on it."""
        ...


@runtime_checkable
class CompletionReader(Protocol):
    """The read operation for completing names, independent of the other reader operations."""

    def complete(self, prefix: str, *, limit: int = 10, condition: Filter = ..., pin: Pin = ...) -> Completions:
        """Complete the starts of exact-enabled names in an admitted build."""
        ...


class SemanticIndex:
    """An index over the collection that ``store`` opens.

    ``provider`` is the model. Without one, listing, checking, activating, rolling back, discarding and the search by
    words work. ``on_event`` gets the name of an event and its details as plain data. An error in it ends the operation,
    but undoes nothing that is done. An event is sent at most once: if the answer of the database is lost, a repeated
    activation finds its work done and says nothing. ``list_builds`` gives each listed build's latest activation only.
    """

    def __init__(
        self,
        store: Store,
        provider: EmbeddingProvider | None = None,
        *,
        ranking: Ranking = _RANKING,
        on_event: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        if provider is not None:
            require_known_similarity(provider)
        if not isinstance(cast('object', ranking), Ranking):
            raise ValueError('The ranking of an index must be a Ranking')
        self.store: Store = store
        self.provider: EmbeddingProvider | None = provider
        self._ranking: Ranking = ranking
        self._on_event: Callable[[str, dict[str, object]], None] | None = on_event
        self._collection: Collection = Collection(store, self._notify)
        # Builds that have passed the whole check of this handle, with the mark that the store gave just before it. A
        # finding puts another dictionary in its place, so that a slower check that began earlier cannot add its build.
        self._passed: dict[str, object] = {}
        # Events that it has reported once for a build.
        self._noted: set[str] = set()

    @property
    def ranking(self) -> Ranking:
        """Fixed, because an admission and an evaluation are for one ranking. For another one open a second index."""
        return self._ranking

    def _notify(self, event: str, details: dict[str, object]) -> None:
        if self._on_event is not None:
            self._on_event(event, details)

    # Reading

    def get_active_manifest(self) -> Manifest | None:
        catalog = self._collection.read()
        return None if catalog.active is None else deepcopy(catalog.builds[catalog.active].manifest)

    def verify_active(self, *, pin: Pin = _ACTIVE) -> Readiness:
        build = self._serving(pin)
        self._require_model_of(build.manifest)
        try:
            with self._reading(build):
                # Each time, because a rule can begin to hide rows while a service runs.
                self._require_whole(build, allow_cached_count=True)
                self._require_words(build.manifest)
                modes = self._modes(build.manifest.build_id)
        except IndexStorageError as error:
            # A late failure can come after the successful completeness check was cached.
            self._forget_after(error)
            raise
        return Readiness(manifest=deepcopy(build.manifest), modes=modes)

    def _require_whole(self, build: Build, *, allow_cached_count: bool = False) -> None:
        """Before a build serves: it has all its rows, and is kept in the way in which the store made it.

        With ``allow_cached_count``, a matching non-null mark skips only the count, not the storage check.
        """
        build_id, passed_cache = build.manifest.build_id, self._passed
        try:
            mark = self._mark(build_id)
            if not allow_cached_count or mark is None or passed_cache.get(build_id) != mark:
                self._require_rows(build)
            self._require_as_made(build_id)
        except (IndexCapabilityError, IndexStorageError) as error:
            self._forget_after(error)
            raise
        passed_cache[build_id] = mark

    def _forget_after(self, error: SemanticIndexError) -> None:
        if not _is_passing(error):
            # A check that holds the old cache must not repopulate the new one.
            self._passed = {}

    def _mark(self, build_id: str) -> object:
        """None if the store has no such look, or if the build is gone, which the count says better."""
        if isinstance(self.store, Marking):
            with suppress(BuildGoneError):
                return self.store.mark(build_id)
        return None

    def _require_rows(self, build: Build) -> None:
        """If some seem to be lost, a change of how the store keeps the build can be the reason."""
        try:
            self._collection.require_rows(build.manifest)
        except IndexStorageError as error:
            if _is_passing(error):
                raise  # and the next question could take as long
            with suppress(IndexStorageError, BuildGoneError):  # the loss is what counts then
                self._require_as_made(build.manifest.build_id)
            raise

    def _require_as_made(self, build_id: str) -> None:
        if isinstance(self.store, Checking):
            self.store.require_as_made(build_id)

    def _require_words(self, manifest: Manifest) -> None:
        """Search for a word that no text should hold, so that the two ways of a search by words are tried."""
        build_id = manifest.build_id
        filtered = Filter(any_of=dict.fromkeys(manifest.profile.attributes[:1], (_NOWHERE,)))
        _ = self.store.exact(build_id, _NOWHERE, _ANY, 1)
        with closing(self.store.words(build_id, (_NOWHERE,), filtered)) as fields:
            _ = next(fields, None)

    def _modes(self, build_id: str) -> tuple[Mode, ...]:
        if self.provider is None:
            return ('lexical',)
        try:
            _ = load_numpy()
            if isinstance(self.store, VectorSearch):
                self.store.require_vectors(build_id)
        except IndexCapabilityError:
            return ('lexical',)
        return MODES

    def get_record_snapshot(self, key: str, *, source: str | None = None, pin: Pin = _ACTIVE) -> RecordSnapshot:
        build = self._serving(pin)
        record = self._read(build, lambda: find_record(self.store, build.manifest, key, source))
        return RecordSnapshot(manifest=deepcopy(build.manifest), record=record)

    def search_page(  # noqa: PLR0913 - plain values
        self,
        query: str,
        *,
        limit: int = 10,
        mode: Mode = 'hybrid',
        offset: int = 0,
        condition: Filter = _ANY,
        pin: Pin = _ACTIVE,
        word_match: WordMatch = 'any',
        names_only: bool = False,
        include_matched_text: bool = False,
    ) -> Page:
        asked = Query(
            text=query,
            limit=limit,
            mode=mode,
            offset=offset,
            condition=condition,
            word_match=word_match,
            names_only=names_only,
            include_matched_text=include_matched_text,
        )
        with _without_waiting():
            return self._page(self._serving(pin), asked)

    def complete(
        self, prefix: str, *, limit: int = 10, condition: Filter = _ANY, pin: Pin = _ACTIVE, match: str = 'name_start'
    ) -> Completions:
        """Complete whole names or the beginning of each typed word, without a model."""
        asked = Query(text=prefix, limit=limit, mode='lexical', offset=0, condition=condition)
        if asked.limit > _MOST_COMPLETIONS:
            raise IndexQueryError(f'Completion can give at most {_MOST_COMPLETIONS} suggestions')
        rule = _completion_rule(match)
        build = self._serving(pin)
        manifest = build.manifest
        require_filter(manifest, asked.condition)
        if rule == 'word_starts':
            return self._complete_word_starts(build, asked)
        store = self.store
        if not isinstance(store, NameCompletion):
            raise IndexCapabilityError('This store does not support name completion')
        prefix_key = name_key(asked.text)
        rows = self._read(
            build, lambda: store.complete_names(manifest.build_id, prefix_key, asked.condition, asked.limit)
        )
        return Completions(manifest=deepcopy(manifest), suggestions=self._completed(manifest, rows))

    def _complete_word_starts(self, build: Build, asked: Query) -> Completions:
        manifest, store = build.manifest, self.store
        if not isinstance(store, WordStartCompletion):
            raise IndexCapabilityError('This store does not support completion by word starts')
        words, left_out = find_words(asked.text)
        if len(words) + left_out > MAX_QUERY_WORDS:
            raise IndexQueryError(f'Completion can search at most {MAX_QUERY_WORDS} words')
        too_short = not left_out and not any(len(word) >= _SHORTEST_WORD_START for word in words)
        prefix, starts = name_key(asked.text), tuple(dict.fromkeys(words))

        def find() -> tuple[tuple[RecordId, int, str], ...]:
            if too_short or left_out:  # an overlong word cannot be a prefix of any indexed word
                return ()
            return store.complete_word_starts(manifest.build_id, prefix, starts, asked.condition, asked.limit)

        rows = self._read(build, find)
        return Completions(
            manifest=deepcopy(manifest),
            suggestions=self._completed(manifest, rows[: asked.limit], words=True),
            order='word_starts_v1',
            more=len(rows) > asked.limit,
            too_short=too_short,
        )

    def _completed(
        self, manifest: Manifest, rows: Sequence[tuple[RecordId, int, str]], *, words: bool = False
    ) -> tuple[Completion, ...]:
        kinds = manifest.profile.kinds
        suggestions: list[Completion] = []
        for record, kind, text in rows:
            name = self._suggested_kind(kinds, kind, words=words)
            suggestions.append(Completion(key=record.key, source=record.source, kind=name, text=text))
        return tuple(suggestions)

    def _suggested_kind(self, kinds: Sequence[TextKind], number: int, *, words: bool) -> str:
        """The name of the kind of a suggestion, which the store has to take from those that can be completed."""
        if not 0 <= number < len(kinds) or not kinds[number].exact:
            raise self._collection.damage('A suggestion has an invalid exact-enabled text kind')
        if words and not kinds[number].words:
            raise self._collection.damage('A word-start suggestion has a text kind that does not search by words')
        return kinds[number].name

    def search_build(  # noqa: PLR0913 - plain values
        self,
        build_id: str,
        query: str,
        *,
        limit: int = 10,
        mode: Mode = 'hybrid',
        condition: Filter = _ANY,
        word_match: WordMatch = 'any',
        names_only: bool = False,
        include_matched_text: bool = False,
    ) -> Page:
        """Search one complete build, also one that is not active or not admitted, such as one to be evaluated."""
        asked = Query(
            text=query,
            limit=limit,
            mode=mode,
            offset=0,
            condition=condition,
            word_match=word_match,
            names_only=names_only,
            include_matched_text=include_matched_text,
        )
        with _without_waiting():
            return self._page(self._searchable(build_id), asked)

    def _page(self, build: Build, query: Query) -> Page:
        self._require_model_of(build.manifest)
        hits, total, searched = self._read(
            build, lambda: find_page(self.store, build.manifest, query, self.ranking, self.provider)
        )
        return Page(
            hits=hits,
            total=total,
            window=self.store.window,
            words_not_searched=words_not_searched(query),
            manifest=deepcopy(build.manifest),
            words_searched=searched,
            word_match=query.word_match,
        )

    def _serving(self, pin: Pin) -> Build:
        _require_pin(pin)
        build = choose(self._collection.read(), pin)
        require_own_words(build.manifest)
        if not is_admitted(build, self._identity):
            raise IndexEvaluationError(
                f'Build {build.manifest.build_id} has not passed an evaluation with the ranking of this index'
            )
        return build

    def _searchable(self, build_id: str) -> Build:
        """A complete build, also one that is not admitted."""
        build = find_complete(self._collection.read(), build_id)
        require_own_words(build.manifest)
        return build

    @property
    def _identity(self) -> str:
        return self.ranking.identity(self.store.ranking)

    def _read[Result](self, build: Build, answer: Callable[[], Result]) -> Result:
        build_id = build.manifest.build_id
        with self._reading(build):
            if build_id not in self._passed:
                self._require_whole(build)
            return answer()

    @contextmanager
    def _reading(self, build: Build) -> Generator[None]:
        """Read rows of a build that is complete before and after. Otherwise a removal may have left only a part."""
        build_id = build.manifest.build_id
        try:
            yield
        except (BuildGoneError, IndexStorageError) as error:
            if _is_passing(error):
                raise  # nothing is lost, and the check below would meet the same
            self._require_kept(build_id)
            if isinstance(error, BuildGoneError):
                raise self._collection.damage(f'The store has lost build {build_id}') from error
            raise
        self._require_kept(build_id)

    def _require_kept(self, build_id: str) -> None:
        build = self._collection.read().builds.get(build_id)
        if build is None or build.state != 'complete':
            raise IndexStateError(f'Build {build_id} was removed while it was read; repeat the search')

    # The model

    def _require_provider(self) -> EmbeddingProvider:
        if self.provider is None:
            raise IndexCapabilityError('This index has no embedding provider')
        return self.provider

    def _require_model_of(self, manifest: Manifest) -> None:
        """Refuse a provider with another model than that of the build, in every mode."""
        if self.provider is not None and manifest.embedding is not None:
            revision = require_same_model(self.provider, manifest.build_id, manifest.embedding)
            if manifest.embedding.revision is None:
                self._note('index_model_revision_unknown', manifest.build_id, revision)

    def _note(self, event: str, build_id: str, revision: str | None) -> None:
        if build_id not in self._noted:
            self._noted.add(build_id)
            self._notify(event, {'build_id': build_id, 'runtime_revision': revision})

    # Builds

    def list_builds(self) -> tuple[BuildStatus, ...]:
        """Every build in the catalog, in no particular order."""
        catalog, ranking = self._collection.read(), self._identity
        abandoned = {
            build_id: self.store.is_abandoned(build_id)
            for build_id, build in catalog.builds.items()
            if build.state == 'building'
        }
        if True in abandoned.values():
            # Its builder may just have completed it.
            catalog = self._collection.read()
        return tuple(self._status(catalog, build, ranking, abandoned) for build in catalog.builds.values())

    @staticmethod
    def _status(catalog: Catalog, build: Build, ranking: str, abandoned: Mapping[str, bool | None]) -> BuildStatus:
        build_id = build.manifest.build_id
        return BuildStatus(
            manifest=deepcopy(build.manifest),
            state=build.state,
            active=build_id == catalog.active,
            activation=build.activation,
            withdrawn=build.withdrawn,
            admitted=is_admitted(build, ranking),
            reports=deepcopy(dict(build.latest)),
            evidence=deepcopy(dict(build.passing)),
            abandoned=abandoned.get(build_id) if build.state == 'building' else None,
        )

    def build(
        self,
        records: Iterable[SourceRecord],
        releases: Sequence[SourceRelease],
        profile: Profile,
        *,
        kind: BuildKind = 'production',
    ) -> Manifest:
        """Embed and store the records as a new complete build, which is not active yet.

        A build for production needs an evaluation before it can be activated; ``kind='sample'`` needs none.
        Before completion, a failure or interrupt triggers an attempt to discard the build. An interrupt during
        compaction can leave it complete. Check ``list_builds`` before rebuilding and discard it if unwanted.
        """
        _ = self._require_provider()
        manifest = _new_manifest(releases, profile, kind)
        entries = _require_first(_prepare_entries(records, manifest.profile))
        with self._waiting():
            _, after = self._build(manifest, entries, complete)
            self._compact(manifest.build_id)
            return deepcopy(after.builds[manifest.build_id].manifest)

    def _waiting(self) -> AbstractContextManager[None]:
        """For a whole build, because one refused request at its end would cost all that was embedded."""
        return self.store.waiting() if isinstance(self.store, Waiting) else nullcontext()

    def _compact(self, build_id: str) -> None:
        """Only after the build is complete, so that nothing that happens here can cost it."""
        if isinstance(self.store, Compacting):
            try:
                self.store.compact(build_id)
            except BuildGoneError:  # another process has activated a later build meanwhile
                return
            except IndexStorageError as error:
                self._notify('index_build_not_compacted', {'build_id': build_id, 'reason': str(error)})

    def _tell_danger(self, build_id: str) -> None:
        danger = self.store.danger() if isinstance(self.store, Endangered) else None
        if danger is not None:
            self._notify('index_store_at_risk', {'build_id': build_id, 'reason': danger})

    def _build(
        self, manifest: Manifest, entries: Iterable[Entry], publish: Callable[[Catalog, Manifest], Catalog]
    ) -> tuple[Catalog, Catalog]:
        """Write the entries, and give the catalog before and after ``publish``, the last step."""
        provider, collection = self._require_provider(), self._collection
        self._tell_danger(manifest.build_id)
        with self.store.lease(manifest.build_id):
            collection.tidy()
            with collection.giving_up(manifest.build_id):
                _ = collection.step(partial(start, manifest=manifest), creates=True)
                finished = write_build(collection, provider, manifest, without_repeated_keys(entries))
                return collection.step(lambda catalog: publish(catalog, finished))

    def rebuild(self, build_id: str) -> Manifest:
        """Embed the stored records of a complete build again, such as with another model, as a new build."""
        _ = self._require_provider()
        with self._waiting():
            old = find_complete(self._collection.read(), build_id)
            with spooled(self._stored(old)) as entries:
                manifest = _new_manifest(old.manifest.releases, old.manifest.profile, old.manifest.kind)
                _, after = self._build(manifest, entries, complete)
            self._compact(manifest.build_id)
            return deepcopy(after.builds[manifest.build_id].manifest)

    def _stored(self, build: Build) -> Generator[Entry]:
        with self._reading(build):
            self._require_rows(build)
            yield from stored_entries(self.store, build.manifest)

    def upsert_records(
        self, records: Iterable[SourceRecord], releases: Sequence[SourceRelease], profile: Profile, *, keep: int = 1
    ) -> Manifest:
        """Add records to the active sample, or replace them there, and activate the result.

        Of several records with one key the last one counts. If no sample of these releases is active, the records are a
        new sample. Keep ``keep`` earlier active builds for rollback. The active build and its compatibility are
        checked before consuming records and again before writing. Publication fails if the active build changed
        while writing.
        """
        require_keep(keep)
        _ = self._require_provider()
        manifest = _new_manifest(releases, profile, 'sample')
        _ = self._sample_to_extend(self._sample_before_input(), manifest.releases, manifest.profile)
        entries = _require_first(_prepare_entries(records, manifest.profile))
        supplied_by_id = {entry.id: entry for entry in entries}
        with self._waiting():
            active = self._active_sample()
            old = self._sample_to_extend(active, manifest.releases, manifest.profile)
            if old is not None:
                manifest = replace(manifest, releases=_merged(old.manifest.releases, manifest.releases))
            with spooled(self._kept(old, supplied_by_id)) as kept:
                before, after = self._build(
                    manifest,
                    chain(kept, supplied_by_id.values()),
                    partial(_publish_sample, active=active, extended=old is not None, keep=keep),
                )
            activated = self._announce_and_clean(before, after).manifest
            self._compact(manifest.build_id)
            return activated

    def _kept(self, old: Build | None, supplied: Container[RecordId]) -> Generator[Entry]:
        """The records of the sample that nothing replaces."""
        if old is not None:
            with closing(self._stored(old)) as stored:
                yield from (entry for entry in stored if entry.id not in supplied)

    def _sample_before_input(self) -> Build | None:
        """Read the catalog with build retries, without carrying those retries into the input reader."""
        with self._waiting():
            return self._active_sample()

    def _active_sample(self) -> Build | None:
        catalog = self._collection.read() if self._collection.exists() else Catalog()
        if catalog.active is None:
            return None
        active = catalog.builds[catalog.active]
        if active.manifest.kind != 'sample':
            raise IndexEvaluationError(f'A sample cannot replace production build {catalog.active}')
        return active

    def _sample_to_extend(
        self, active: Build | None, releases: Sequence[SourceRelease], profile: Profile
    ) -> Build | None:
        """Check the profile and model only when keeping records from the active sample."""
        if active is None or _versions(active.manifest) != {release.source: release.version for release in releases}:
            return None
        if active.manifest.profile != profile:
            raise IndexCompatibilityError(f'Sample {active.manifest.build_id} has another profile; build a new sample')
        self._require_sample_model(active.manifest)
        return active

    def _require_sample_model(self, base: Manifest) -> None:
        self._require_model_of(base)
        if base.embedding is not None and base.embedding.revision != self._require_provider().revision:
            raise _other_vectors(base.build_id)

    def read_vectors(self, build_id: str) -> Generator[EmbeddedText]:
        """Every embedded text of a complete build with its vector, in the order of key and source, and then as written.

        In a build for the cosine each vector has the length 1, or 0 if the model gave zeros; one for the dot product
        is as the model gave it. Needs NumPy, but no model. The generator raises at its end if the build was removed or
        has lost a vector meanwhile, so wait for the end before you rely on what it gave.
        """
        _ = load_numpy()
        build = find_complete(self._collection.read(), build_id)
        with self._reading(build):
            self._collection.require_rows(build.manifest)
            yield from embedded_texts_of(self.store, build.manifest)

    def export_vectors(self, build_id: str, folder: Path) -> Manifest:
        """Write what ``read_vectors`` gives into a new folder, whose files appear all at once."""
        manifest = deepcopy(find_complete(self._collection.read(), build_id).manifest)
        with without_address(folder), closing(self.read_vectors(build_id)) as texts:
            write_vectors(folder, manifest, texts)
        return manifest

    def evaluation_binding(self, build_id: str) -> dict[str, object]:
        """What a set has to name to be valid for this build with the ranking of this index.

        The keys ``model``, ``profile`` and ``ranking``, as plain data in the form of the file of a set.
        """
        return binding(self._searchable(build_id).manifest, self._identity)

    def evaluate(self, build_id: str, judged: EvaluationSet) -> Report:
        """Ask a complete build every question of the set in every mode, and store the report. It activates nothing.

        The build passes if every expected record is in it and vector and hybrid search reach their floors, as does
        lexical search when the plural rule is on.
        A failed report is stored too. It never takes away an admission that the build got by an activation, but it is
        announced as ``index_evaluation_regressed``.

        ``IndexEvaluationError`` if the set names other releases, another model, profile or ranking, with the code
        ``calibration_mismatch`` and every difference in the details; nothing is stored then. A set that is
        ``test_only`` measures a production build, but the report does not pass and is only returned, not stored.
        """
        _ = self._require_provider()
        _ = load_numpy()
        build, ranking = self._searchable(build_id), self._identity
        self._require_model_of(build.manifest)
        require_same_binding(judged, build.manifest, ranking)
        held = self._read(build, lambda: self.store.read(build.manifest.build_id, expected_records(judged)))
        report = report_of(judged, build.manifest, ranking, held, partial(self._answered, build_id))
        self._require_same_ranking(ranking)
        if judged.test_only and build.manifest.kind == 'production':
            return report
        return self._recorded(build_id, ranking, report, judged.version)

    def _require_same_ranking(self, ranking: str) -> None:
        if self._identity != ranking:
            raise IndexStateError('The ranking changed during the evaluation; repeat it')

    def compare(self, build_id: str, questions: Questions, *, final: bool = False) -> dict[str, object]:
        """Measure other weights, each score alone and reciprocal rank fusion on a complete build. Stores nothing.

        Half of the questions choose the best ranking. The other half is not ranked unless ``final`` is true, and then
        says whether the chosen one is better than that of this index, with an interval. Look at it once: after that no
        questions are left that are new. ``comparison.difference`` compares the reports of two builds.

        ``IndexEvaluationError`` with the code ``too_few_questions`` if a half that is needed has none.
        """
        provider = self._require_provider()
        _ = load_numpy()
        build, ranking = self._searchable(build_id), self._identity
        self._require_model_of(build.manifest)
        measured = Measured(self.store, build.manifest, self.ranking, provider, embedding_of(provider, 0))
        report = self._read(build, lambda: compare_rankings(measured, questions, final=final))
        self._require_same_ranking(ranking)
        return report

    def _answered(self, build_id: str, mode: Mode, query: str) -> list[RecordId]:
        page = self.search_build(build_id, query, limit=DEPTH, mode=mode)
        return [RecordId(hit.record.key, hit.record.source) for hit in page.hits]

    def _recorded(self, build_id: str, ranking: str, report: Report, version: str) -> Report:
        _, after = self._collection.step(partial(record_report, build_id=build_id, ranking=ranking, report=report))
        build = after.builds[build_id]
        if ranking in build.passing and not report['passed']:
            self._notify('index_evaluation_regressed', {'build_id': build_id, 'version': version})
        return deepcopy(build.latest[ranking])

    def activate(self, build_id: str, *, keep: int = 1) -> Activation:
        """Serve a build from now on, and keep the ``keep`` builds that were active last for a rollback.

        A production build needs a passing evaluation with the ranking of this index. A sample is refused while a
        production build is active. Other complete builds are superseded and their rows deleted, except that a sample
        keeps production builds that have never been active.
        """

        def change(catalog: Catalog) -> Catalog:
            changed = activate(catalog, build_id, self._identity, keep=keep)
            self._require_whole(changed.builds[build_id])
            return changed

        return self._announce_and_clean(*self._collection.step(change))

    def rollback(self, build_id: str) -> Activation:
        """Withdraw this build, which is active, and serve the one that was active before it.

        A repeated call does not switch builds again, but can retry removal of superseded builds.
        """

        def change(catalog: Catalog) -> Catalog:
            changed = rollback(catalog, build_id, self._identity)
            if changed.active is not None:
                self._require_whole(changed.builds[changed.active])
            return changed

        return self._announce_and_clean(*self._collection.step(change))

    def _announce_and_clean(self, before: Catalog, after: Catalog) -> Activation:
        """Report the switch, which is done, and delete what it superseded. A failure of that does not undo it."""
        if after.active is None:
            raise IndexStateError('No build is active')
        manifest = deepcopy(after.builds[after.active].manifest)
        if before.active != after.active:
            superseded = _newly_superseded(before, after)
            self._notify(
                'index_activated',
                {'build_id': manifest.build_id, 'releases': _versions(manifest), 'superseded_build_ids': superseded},
            )
        return Activation(manifest=manifest, pending=self._collection.remove_leftovers(after))

    def discard_build(self, build_id: str) -> None:
        """Mark a build that is neither active nor kept as discarded and attempt to delete its rows."""
        _, after = self._collection.step(partial(discard, build_id=build_id))
        _ = self._collection.remove_leftovers(after)


def _completion_rule(match: str) -> str:
    if not isinstance(cast('object', match), str) or (rule := plain(match)) not in ('name_start', 'word_starts'):
        raise IndexQueryError("Completion match must be 'name_start' or 'word_starts'")
    return rule


def _superseded(catalog: Catalog) -> list[str]:
    return [key for key, build in catalog.builds.items() if build.state == 'superseded']


def _newly_superseded(before: Catalog, after: Catalog) -> list[str]:
    """The builds that are superseded now and were not before."""
    already = set(_superseded(before))
    return [key for key in _superseded(after) if key not in already]


def _require_first(entries: Iterable[Entry]) -> Iterable[Entry]:
    remaining = iter(entries)
    first = next(remaining, None)
    if first is None:
        raise IndexBuildError('No records were provided for indexing')
    return chain((first,), remaining)


def _prepare_entries(records: Iterable[SourceRecord], profile: Profile) -> Iterable[Entry]:
    found = iterator_of(records)
    if found is None:
        raise IndexBuildError('The records of a build must be a list, or another collection, of SourceRecord')
    return (prepare(record, profile) for record in cast('Iterator[SourceRecord]', found))


def _new_manifest(releases: Sequence[SourceRelease], profile: Profile, kind: BuildKind) -> Manifest:
    if kind not in BUILD_KINDS:
        raise ValueError(f'The kind of a build is one of: {", ".join(BUILD_KINDS)}')
    if not isinstance(cast('object', profile), Profile):
        raise IndexBuildError('The profile of a build must be a Profile')
    return Manifest(
        build_id=uuid4().hex,
        kind=kind,
        releases=_own_releases(releases),
        started_at=utc_now(),
        profile=deepcopy(profile),
        words=ANALYSER,
    )


def _own_releases(given: object) -> tuple[SourceRelease, ...]:
    found = None if isinstance(given, Iterator) else iterator_of(given)
    if found is None:
        raise IndexBuildError('The releases of a build must be a list of SourceRelease')
    releases = tuple(cast('Iterator[SourceRelease]', found))
    for release in releases:
        require_release(release)
    # The catalog reads releases back as SourceRelease, even if a caller supplied a subclass.
    return tuple(SourceRelease(one.source, one.version, one.date, one.retrieved_at) for one in releases)


def _is_passing(error: SemanticIndexError) -> bool:
    """Whether the store could not answer now, which says nothing about the build."""
    is_limit = isinstance(error, (StoreTimeoutError, StoreLockedError, StoreRoleError))
    return is_limit or error.code == 'store_overloaded'


def _require_pin(pin: object) -> None:
    if not isinstance(pin, Pin) or not isinstance(cast('object', pin.releases), Mapping):
        raise IndexQueryError('A pin must be a Pin, and its releases a mapping of sources to versions')
    if not all(isinstance(one, str) for one in _named_by(pin)):
        raise IndexQueryError('The build id, the sources and the versions of a pin must be texts')


def _named_by(pin: Pin) -> Iterable[object]:
    return chain(() if pin.build_id is None else (pin.build_id,), *pin.releases.items())


def _require_a_release(release: object) -> None:
    if not isinstance(release, SourceRelease):
        raise IndexBuildError('A release must be a SourceRelease')


def require_release(release: SourceRelease) -> None:
    """Refuse a release that no build can have."""
    _require_a_release(release)
    _require_texts(release)
    if not release.source.strip() or not release.version.strip():
        raise IndexBuildError('A release needs a source and a version')
    if not is_storable(release.source + release.version):
        raise IndexBuildError('A release cannot contain a NUL character or a lone surrogate')
    if release.retrieved_at is not None:
        _ = _moment(release.retrieved_at)


def _require_texts(release: SourceRelease) -> None:
    needed: list[object] = [release.source, release.version]
    optional: list[object] = [release.date, release.retrieved_at]
    if not all(isinstance(text, str) for text in [*needed, *(text for text in optional if text is not None)]):
        raise IndexBuildError('What a release says must be texts')


def _moment(text: str) -> datetime:
    try:
        moment = datetime.fromisoformat(text)
    except ValueError as error:
        raise IndexBuildError('The time of a retrieval must be in the form of ISO 8601') from error
    if moment.tzinfo is None:
        raise IndexBuildError('The time of a retrieval needs a time zone')
    return moment


def _versions(manifest: Manifest) -> dict[str, str]:
    return {release.source: release.version for release in manifest.releases}


def _merged(old: Iterable[SourceRelease], new: Iterable[SourceRelease]) -> tuple[SourceRelease, ...]:
    """Same source and version: keep a known date and use the earlier retrieval time if both are known."""
    previous = {release.source: release for release in old}
    return tuple(
        replace(
            release,
            date=previous[release.source].date if release.date is None else release.date,
            retrieved_at=_earlier(previous[release.source].retrieved_at, release.retrieved_at),
        )
        for release in new
    )


def _earlier(first: str | None, second: str | None) -> str | None:
    return None if first is None or second is None else min(first, second, key=_moment)


def _other_vectors(build_id: str) -> IndexCompatibilityError:
    return IndexCompatibilityError(
        f'Sample {build_id} has vectors of another model, revision or width; rebuild it and activate the result'
    )


def _publish_sample(
    catalog: Catalog, manifest: Manifest, active: Build | None, *, extended: bool, keep: int
) -> Catalog:
    if active is not None and extended and manifest.embedding != active.manifest.embedding:
        raise _other_vectors(active.manifest.build_id)
    expected = None if active is None else active.manifest.build_id
    return complete_and_activate(catalog, manifest, expected=expected, keep=keep)
