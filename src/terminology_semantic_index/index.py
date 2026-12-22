"""SQLite-backed concept cache and local retrieval index.

Builds are immutable snapshots. Activation retains the previous snapshot for rollback.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import replace
from itertools import batched
from itertools import chain
from itertools import groupby
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryFile
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING
from typing import Literal
from typing import NamedTuple
from typing import cast
from uuid import uuid4
from weakref import WeakValueDictionary

from .errors import IndexBuildError
from .errors import IndexCapabilityError
from .errors import IndexCompatibilityError
from .errors import IndexCursorError
from .errors import IndexEvaluationError
from .errors import IndexIdentityError
from .errors import IndexModelRevisionError
from .errors import IndexReleaseError
from .errors import IndexStateError
from .errors import IndexStorageError
from .errors import NoActiveIndexError
from .ingest import SourceRelease
from .records import Concept
from .records import IndexManifest
from .records import SearchHit
from .records import utc_now_iso
from .scoring import PageQuery
from .scoring import rank_page
from .storage import FIELD_KINDS
from .storage import SCHEMA_VERSION
from .storage import build_lease
from .storage import clean_stale_builds
from .storage import concept_fields
from .storage import create_fts
from .storage import delete_build
from .storage import fts_table
from .storage import holds_index
from .storage import migrate
from .storage import name_key
from .storage import vector_bytes

if TYPE_CHECKING:
    from typing import TextIO

    from .embeddings import EmbeddingProvider

__all__ = [
    'LocalIndex',
    'PageQuery',
    'SearchPin',
    'evaluation_identity',
    'evaluation_next_step',
    'require_index_release',
]


@dataclass(frozen=True, slots=True)
class SearchPin:
    """The active snapshot identity expected by the caller, independent of page size."""

    source: str | None = None
    release: str | None = None
    build_id: str | None = None


_CURRENT_SNAPSHOT = SearchPin()


@dataclass(frozen=True, slots=True)
class _BuildPolicy:
    kind: Literal['legacy', 'sample', 'production'] = 'sample'
    compatible: IndexManifest | None = None
    unclassified_source_build: str | None = None


def require_index_release(manifest: IndexManifest, requested: str | None) -> None:
    if requested is not None and manifest.release_version != requested:
        raise IndexReleaseError(requested, manifest.release_version)


# SQL built with f-strings below interpolates only table names and predicates
# written in this module, or lists of "?" placeholders; every value is bound.

_SQL_CHUNK = 500


def _sample_inputs(concepts: Iterable[Concept], release_date: str | None) -> tuple[SourceRelease, list[Concept]]:
    """Validate every input before keeping the last record for each code."""

    by_code: dict[str, Concept] = {}
    release: SourceRelease | None = None
    for item in concepts:
        if release is None:
            release = _build_release(item, release_date)
        _require_build_identity(item, release.source, release.version)
        by_code[item.code] = item
    if release is None:
        raise IndexBuildError('No concepts were provided for indexing')
    return release, list(by_code.values())


def _build_release(first: Concept, date: str | None) -> SourceRelease:
    """A build has one source and release; `_prepare_fields` checks the rest."""
    if not (first.release_version or '').strip():
        raise IndexBuildError('Indexed concepts must include a release version')
    if not (first.terminology or '').strip():
        raise IndexBuildError('Indexed concepts must include a source')
    return SourceRelease(first.terminology, first.release_version, date)


def _embed(embedding_provider: EmbeddingProvider, texts: list[str]) -> Sequence[Sequence[float]]:
    vectors = embedding_provider.embed(texts)
    if len(vectors) != len(texts):
        raise IndexCompatibilityError('Embedding provider returned an unexpected vector count')
    dimensions = len(vectors[0])
    if dimensions < 1 or any(len(vector) != dimensions for vector in vectors):
        raise IndexCompatibilityError('Embedding provider returned inconsistent vector dimensions')
    return vectors


def _query_vector(embedding_provider: EmbeddingProvider, manifest: IndexManifest, query: str) -> Sequence[float]:
    query_vectors = embedding_provider.embed([query])
    if len(query_vectors) != 1:
        raise IndexCompatibilityError('Embedding provider returned an unexpected query vector count')
    query_vector = query_vectors[0]
    if not manifest.embedding_matches(embedding_provider.name, embedding_provider.model, len(query_vector)):
        raise IndexCompatibilityError('Query embedding dimensions do not match the active index')
    return query_vector


def _store_fields(
    conn: sqlite3.Connection,
    build_id: str,
    fields: list[tuple[str, str, str]],
    vectors: Sequence[Sequence[float]],
) -> None:
    paired = zip(fields, vectors, strict=True)
    for code, items in groupby(paired, lambda item: item[0][0]):
        kinds: list[int] = []
        blobs: list[bytes] = []
        for position, ((_, kind, text), vector) in enumerate(items):
            cursor = conn.execute(
                'INSERT INTO fields(build_id, code, kind, text, position) VALUES (?, ?, ?, ?, ?)',
                (build_id, code, kind, text, position),
            )
            _ = conn.execute(
                f'INSERT INTO {fts_table(build_id)}(rowid, code, kind, text) VALUES (?, ?, ?, ?)',  # noqa: S608
                (cursor.lastrowid, code, kind, text),
            )
            kinds.append(FIELD_KINDS.index(kind))
            blobs.append(vector_bytes(vector))
        _ = conn.execute(
            'INSERT INTO concept_vectors VALUES (?, ?, ?, ?)',
            (build_id, code, bytes(kinds), b''.join(blobs)),
        )


def _require_build_identity(concept: Concept, source: str, version: str) -> None:
    if concept.terminology != source:
        raise IndexBuildError('Cannot mix concept sources in one index build')
    if concept.release_version != version:
        raise IndexBuildError('Cannot mix concept release versions in one index build')
    if source == 'ncit' and _raw_identity_conflicts(concept, source, version):
        raise IndexBuildError('The supplied NCIt concept has conflicting raw identity')


def _raw_identity_conflicts(concept: Concept, source: str, version: str) -> bool:
    return any(
        key in concept.raw and concept.raw[key] != expected
        for key, expected in (('terminology', source), ('version', version))
    )


def _prepare_fields(
    concepts: tuple[Concept, ...],
    manifest: IndexManifest,
    seen: set[str],
) -> list[tuple[str, str, str]]:
    fields: list[tuple[str, str, str]] = []
    for concept in concepts:
        _require_build_identity(concept, manifest.terminology, manifest.release_version)
        _claim_code(concept.code, seen)
        text_fields = concept_fields(concept)
        if not text_fields:
            raise IndexBuildError(f'Concept {concept.code} has no indexable text')
        fields.extend((concept.code, kind, text) for kind, text in text_fields)
    return fields


def _claim_code(code: str, seen: set[str]) -> None:
    if not code or code in seen:
        raise IndexBuildError('Index build contains a missing or duplicate concept code')
    seen.add(code)


def _require_store_source(conn: sqlite3.Connection, source: str, *, include_building: bool = True) -> None:
    # Activation and its pruning operate across the whole store, not just the active build.
    if conn.execute(
        "SELECT 1 FROM manifests WHERE json_extract(payload, '$.terminology') IS NOT ? "
        "AND (? OR state != 'building') LIMIT 1",
        (source, include_building),
    ).fetchone():
        raise IndexStateError('The index store contains builds from a different source')


_CONFLICT_MESSAGE = 'contains stored records that do not match its source and release, or their own code'
# Older writers could stamp one source on a manifest with mixed payloads.
# For raw EVS fields, json_type distinguishes a JSON null from an omitted key. For the code it refuses a JSON number,
# which SQLite would convert to text to compare it with the column. The key count refuses a repeated identity key, of
# which SQLite reads the first and Python the last.
_IDENTITY_CONFLICT = (
    'CASE WHEN json_valid(payload) THEN '
    "(SELECT count(*) FROM json_each(payload) WHERE key IN ('code', 'terminology', 'release_version')) != 3 OR "
    "json_type(payload, '$.code') IS NOT 'text' OR json_extract(payload, '$.code') IS NOT code OR "
    "json_extract(payload, '$.terminology') IS NOT :source OR "
    "json_extract(payload, '$.release_version') IS NOT :release OR "
    "(:source = 'ncit' AND ("
    "(json_type(payload, '$.raw.terminology') IS NOT NULL AND "
    "json_extract(payload, '$.raw.terminology') IS NOT :source) OR "
    "(json_type(payload, '$.raw.version') IS NOT NULL AND "
    "json_extract(payload, '$.raw.version') IS NOT :release))) ELSE 1 END"
)


def _require_stored_identity(
    conn: sqlite3.Connection, manifest: IndexManifest, *, requested_source: str | None = None
) -> None:
    if requested_source is not None and manifest.terminology != requested_source:
        raise IndexIdentityError('The selected build does not contain the requested source')
    if conn.execute(
        f'SELECT 1 FROM concepts WHERE build_id = :build_id AND {_IDENTITY_CONFLICT} LIMIT 1',  # noqa: S608
        _identity_bindings(manifest),
    ).fetchone():
        message = f'The build {_CONFLICT_MESSAGE}'
        if requested_source is not None:
            raise IndexIdentityError(message)
        raise IndexStateError(message)


def _identity_bindings(manifest: IndexManifest) -> dict[str, str]:
    return {
        'build_id': manifest.build_id,
        'source': manifest.terminology,
        'release': manifest.release_version,
    }


class _ServingIdentity:
    """Verdicts for immutable builds, shared while the store has open handles."""

    def __init__(self) -> None:
        self.lock: Lock = Lock()
        self.conflicts: dict[str, bool] = {}

    def require(self, conn: sqlite3.Connection, manifest: IndexManifest) -> None:
        if manifest.build_id not in self.conflicts:
            self._check(conn, manifest)
        if self.conflicts[manifest.build_id]:
            raise IndexIdentityError(
                f'{"The active build" if manifest.active else f"Build {manifest.build_id}"} {_CONFLICT_MESSAGE}'
            )

    def _check(self, conn: sqlite3.Connection, manifest: IndexManifest) -> None:
        conflicts, retained_ids = cast(
            'tuple[int, str]',
            conn.execute(
                f'SELECT COALESCE(MAX({_IDENTITY_CONFLICT}), 0), '  # noqa: S608
                "(SELECT json_group_array(build_id) FROM manifests WHERE state = 'complete') "
                'FROM concepts WHERE build_id = :build_id',
                _identity_bindings(manifest),
            ).fetchone(),
        )
        # A retained predecessor can be activated again; a superseded build cannot serve.
        self.conflicts = {
            build_id: self.conflicts[build_id]
            for build_id in cast('list[str]', json.loads(retained_ids))
            if build_id in self.conflicts
        }
        self.conflicts[manifest.build_id] = bool(conflicts)


_SERVING_IDENTITIES: WeakValueDictionary[Path, _ServingIdentity] = WeakValueDictionary()
_SERVING_IDENTITIES_LOCK = Lock()


def _serving_identity(path: Path) -> _ServingIdentity:
    key = path.resolve()
    with _SERVING_IDENTITIES_LOCK:
        cached = _SERVING_IDENTITIES.get(key)
        if cached is None:
            cached = _ServingIdentity()
            _SERVING_IDENTITIES[key] = cached
        return cached


def _write_batch(
    conn: sqlite3.Connection,
    build_id: str,
    concepts: tuple[Concept, ...],
    fields: list[tuple[str, str, str]],
    vectors: Sequence[Sequence[float]],
) -> None:
    _ = conn.executemany(
        'INSERT INTO concepts VALUES (?, ?, ?, ?, ?)',
        [
            (
                build_id,
                item.code,
                json.dumps(item.to_stored()),
                name_key(item.preferred_name),
                item.raw.get('conceptStatus'),
            )
            for item in concepts
        ],
    )
    _store_fields(conn, build_id, fields, vectors)


def _check_dimensions(previous: int, width: int, compatible: IndexManifest | None) -> None:
    if previous and width != previous:
        raise IndexCompatibilityError('Embedding dimensions changed during the build')
    if compatible and compatible.embedding_dimensions not in (None, width):
        raise IndexCompatibilityError(f'Embedding mismatch; rebuild {compatible.index_path} with index-rebuild')


class _Activation(NamedTuple):
    manifest: IndexManifest
    switched: bool  # False when the build was already active
    superseded: list[str]  # builds hidden by this or an earlier activation, not yet removed


def _superseded(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute("SELECT build_id FROM manifests WHERE state = 'superseded'")
    return sorted(cast('str', row[0]) for row in cast('Iterable[sqlite3.Row]', rows))


def _active_build_id(conn: sqlite3.Connection) -> str | None:
    row = cast('sqlite3.Row | None', conn.execute('SELECT build_id FROM manifests WHERE active = 1').fetchone())
    return cast('str', row[0]) if row else None


def _complete_build(conn: sqlite3.Connection, manifest: IndexManifest) -> None:
    completed = conn.execute(
        "UPDATE manifests SET state = 'complete', payload = ? WHERE build_id = ? AND state = 'building'",
        (json.dumps(manifest.to_dict()), manifest.build_id),
    )
    if completed.rowcount != 1:
        raise IndexStateError('The staged index build is unavailable; retry the build')


# SQLite result codes of the database file itself; other codes (SQL usage, constraints) are bugs.
_STORAGE_ERROR_CODES = frozenset(
    {
        sqlite3.SQLITE_BUSY,
        sqlite3.SQLITE_LOCKED,
        sqlite3.SQLITE_IOERR,
        sqlite3.SQLITE_CANTOPEN,
        sqlite3.SQLITE_NOTADB,
        sqlite3.SQLITE_CORRUPT,
        sqlite3.SQLITE_FULL,
        sqlite3.SQLITE_READONLY,
    }
)


class LocalIndex:
    def __init__(self, data_dir: Path, *, on_event: Callable[[str, dict[str, object]], None] | None = None) -> None:
        self.on_event: Callable[[str, dict[str, object]], None] | None = on_event
        # (event, build) pairs already recorded by this process, so a probe loop stays quiet.
        self._noted: set[tuple[str, str]] = set()
        self.data_dir: Path = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path: Path = self.data_dir / 'nci_si.sqlite3'
        self._serving_identity: _ServingIdentity = _serving_identity(self.db_path)
        self._init_db()

    def _event(self, name: str, **details: object) -> None:
        if self.on_event is not None:
            self.on_event(name, details)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        """Commit or roll back and close; database failures retain their file context."""
        try:
            conn = sqlite3.connect(str(self.db_path))
            try:
                conn.row_factory = sqlite3.Row
                with conn:
                    yield conn
            finally:
                conn.close()
        except sqlite3.Error as exc:
            # The primary result code is the low byte; the rest names the sub-case.
            if (exc.sqlite_errorcode or 0) & 0xFF in _STORAGE_ERROR_CODES:
                raise IndexStorageError(str(exc), index_file=self.db_path) from exc
            raise

    def _init_db(self) -> None:
        migration: tuple[int, float] | None = None
        with self._connect() as conn:
            if self._schema_version(conn) == SCHEMA_VERSION:
                return
            if conn.execute('PRAGMA page_count').fetchone()[0] == 0:
                # Larger pages avoid overflow-page reads for per-concept vector BLOBs.
                _ = conn.execute('PRAGMA page_size = 65536')
            # Changing journal mode returns a row; finish that statement before taking the write lock.
            conn.execute('PRAGMA journal_mode = WAL').close()
            _ = conn.execute('BEGIN IMMEDIATE')
            # Another opener may have migrated while this one waited for the lock, so the
            # version this migration starts from is the one read under it.
            version = self._schema_version(conn)
            if version != SCHEMA_VERSION:
                migration = self._announce_migration(conn, version)
                migrate(conn)
                _ = conn.execute(f'PRAGMA user_version = {SCHEMA_VERSION}')
        # Past the commit: a start record without this one leaves the outcome unknown.
        if migration is not None:
            self._event(
                'index_migration_finished',
                from_version=migration[0],
                to_version=SCHEMA_VERSION,
                elapsed_seconds=monotonic() - migration[1],
            )

    def _announce_migration(self, conn: sqlite3.Connection, version: int) -> tuple[int, float] | None:
        """Record the start of a migration of an existing file; a new empty file is only created."""
        if not holds_index(conn):
            return None
        self._event('index_migration_started', from_version=version, to_version=SCHEMA_VERSION)
        return version, monotonic()

    def _schema_version(self, conn: sqlite3.Connection) -> int:
        (value,) = cast('tuple[int]', conn.execute('PRAGMA user_version').fetchone())
        version = int(value)
        if version > SCHEMA_VERSION:
            raise IndexCompatibilityError(
                f'Index schema {version} at {self.db_path} is newer than supported {SCHEMA_VERSION}'
            )
        return version

    @staticmethod
    def _active_manifest(conn: sqlite3.Connection) -> IndexManifest | None:
        row = cast(
            'sqlite3.Row | None',
            conn.execute("SELECT payload, active FROM manifests WHERE active = 1 AND state = 'complete'").fetchone(),
        )
        return _manifest(row) if row else None

    def get_active_manifest(self) -> IndexManifest | None:
        with self._connect() as conn:
            _ = conn.execute('BEGIN')
            return self._serving_manifest(conn)

    def verify_active(self, provider: EmbeddingProvider) -> IndexManifest:
        """Open and validate the active search build without embedding or upstream I/O."""
        with self._connect() as conn:
            _ = conn.execute('BEGIN')
            return self._searchable_manifest(conn, provider, None, None)

    def _serving_manifest(self, conn: sqlite3.Connection, requested_source: str | None = None) -> IndexManifest | None:
        # Pin the SQLite snapshot under this lock so delayed readers cannot evict
        # cache entries for builds activated after their manifest read.
        with self._serving_identity.lock:
            manifest = self._active_manifest(conn)
            if manifest is not None:
                if requested_source is not None and manifest.terminology != requested_source:
                    raise IndexIdentityError('The active index does not contain the requested source')
                self._serving_identity.require(conn, manifest)
            return manifest

    def _candidate_manifest(self, conn: sqlite3.Connection, build_id: str) -> IndexManifest:
        # As in _serving_manifest: the lock pins the snapshot, and the verdict is kept for the build.
        with self._serving_identity.lock:
            manifest = _completed_manifest(conn, build_id)
            self._serving_identity.require(conn, manifest)
            return manifest

    def list_builds(self) -> list[IndexManifest]:
        """Completed snapshots, including the rollback target and pending activation."""
        with self._connect() as conn:
            rows = conn.execute("SELECT payload, active FROM manifests WHERE state = 'complete'")
            return [_manifest(row) for row in cast('Iterable[sqlite3.Row]', rows)]

    def evaluation_inputs(
        self, build_id: str | None, expected_codes: set[str], *, requested_source: str | None = None
    ) -> tuple[IndexManifest, list[str]]:
        """Read the candidate identity and missing judgments from one database snapshot."""
        with self._connect() as conn:
            _ = conn.execute('BEGIN')
            manifest = self._active_manifest(conn) if build_id is None else _completed_manifest(conn, build_id)
            if manifest is None:
                raise NoActiveIndexError('No active NCIt index is available')
            if requested_source is not None:
                _require_stored_identity(conn, manifest, requested_source=requested_source)
            present = _concept_payloads(conn, manifest.build_id, sorted(expected_codes))
            return manifest, sorted(expected_codes - present.keys())

    def record_evaluation(self, build_id: str, report: dict[str, object]) -> IndexManifest:
        """Persist an evaluation only while the same immutable candidate still exists.

        The report replaces the latest one, also when it failed. The report an activated build was admitted on stays in
        ``admission_report``, so a failed evaluation does not block a rollback; it is announced as
        ``index_evaluation_regressed``.
        """
        with self._connect() as conn:
            _ = conn.execute('BEGIN IMMEDIATE')
            manifest = _completed_manifest(conn, build_id)
            _require_report_identity(manifest, report)
            updated = replace(
                # A build activated before admission reports existed has its evidence only in the report replaced here.
                _with_admission(manifest) if manifest.active else manifest,
                evaluation_version=cast('str', report['evaluation_version']),
                evaluation_score=cast('float', report['evaluation_score']),
                evaluation_report=report,
            )
            _ = conn.execute(
                'UPDATE manifests SET payload = ? WHERE build_id = ?',
                (json.dumps(updated.to_dict()), build_id),
            )
        self._announce_regression(updated)
        return updated

    def _announce_regression(self, manifest: IndexManifest) -> None:
        if _is_admitted(manifest) and not _has_passing_evaluation(manifest):
            self._event(
                'index_evaluation_regressed',
                build_id=manifest.build_id,
                evaluation_version=manifest.evaluation_version,
            )

    def build(
        self,
        raw_concepts: Iterable[Concept],
        release_date: str | None,
        embedding_provider: EmbeddingProvider,
        expected_release_version: str | None = None,
        *,
        build_kind: Literal['sample', 'production'] = 'sample',
    ) -> IndexManifest:
        """Embed outside transactions; interrupted builds stay hidden until cleaned."""
        concepts = iter(raw_concepts)
        first = next(concepts, None)
        if first is None:
            raise IndexBuildError('No concepts were provided for indexing')
        release = _build_release(first, release_date)
        if expected_release_version is not None and release.version != expected_release_version:
            raise IndexCompatibilityError('Concept payload release did not match the selected release')
        return self._build_stream(
            chain([first], concepts),
            release,
            embedding_provider,
            _BuildPolicy(kind=build_kind),
        )

    def _build_stream(
        self,
        concepts: Iterable[Concept],
        release: SourceRelease,
        provider: EmbeddingProvider,
        policy: _BuildPolicy,
    ) -> IndexManifest:
        with self._stage_build(concepts, release, provider, policy) as manifest, self._connect() as conn:
            _complete_build(conn, manifest)
        return manifest

    @contextmanager
    def _stage_build(
        self,
        concepts: Iterable[Concept],
        release: SourceRelease,
        provider: EmbeddingProvider,
        policy: _BuildPolicy,
    ) -> Generator[IndexManifest]:
        build_id = uuid4().hex
        manifest = IndexManifest(
            terminology=release.source,
            release_version=release.version,
            release_date=release.date,
            embedding_provider=provider.name,
            embedding_model=provider.model,
            concept_count=0,
            built_at=utc_now_iso(),
            index_path=str(self.db_path),
            build_id=build_id,
            build_kind=policy.kind,
            unclassified_source_build=policy.unclassified_source_build,
            embedding_revision=provider.revision,
        )
        with build_lease(self.data_dir, build_id):
            self._start_build(manifest)
            count, dimensions = self._write_batches(manifest, concepts, provider, policy.compatible)
            yield replace(manifest, concept_count=count, embedding_dimensions=dimensions)

    def _start_build(self, manifest: IndexManifest) -> None:
        with self._connect() as conn:
            _ = conn.execute('BEGIN IMMEDIATE')
            clean_stale_builds(conn, self.data_dir)
            _require_store_source(conn, manifest.terminology)
            create_fts(conn, manifest.build_id)
            _ = conn.execute(
                "INSERT INTO manifests VALUES (?, ?, 0, 'building')",
                (manifest.build_id, json.dumps(manifest.to_dict())),
            )

    def _write_batches(
        self,
        manifest: IndexManifest,
        concepts: Iterable[Concept],
        provider: EmbeddingProvider,
        compatible: IndexManifest | None,
    ) -> tuple[int, int]:
        seen: set[str] = set()
        dimensions = 0
        for number, batch in enumerate(batched(concepts, 64, strict=False), 1):
            fields = _prepare_fields(batch, manifest, seen)
            vectors = _embed(provider, [text for _, _, text in fields])
            width = len(vectors[0])
            _check_dimensions(dimensions, width, compatible)
            with self._connect() as conn:
                _write_batch(conn, manifest.build_id, batch, fields, vectors)
            dimensions = width
            if number % 16 == 0:
                self._event(
                    'index_embedding_progress',
                    build_id=manifest.build_id,
                    concepts=len(seen),
                    batches=number,
                )
        return len(seen), dimensions

    def activate(self, build_id: str) -> IndexManifest:
        """Activate a completed snapshot and return its active manifest.

        Keep the previous active snapshot for rollback. A production snapshot needs a passing
        evaluation tied to that build. Use `activate_and_report` to see which superseded builds
        still need removal after activation.
        """
        return self.activate_and_report(build_id)[0]

    def activate_and_report(
        self, build_id: str, *, requested_source: str | None = None
    ) -> tuple[IndexManifest, list[str]]:
        """Activate, then remove what the activation superseded; return the builds left over.

        The other completed builds are hidden in the same transaction and removed after it
        commits, so a failed removal can never undo the activation. The list of builds to
        remove is read inside that transaction, so no read after the commit can fail the call.
        A storage failure while deleting is handled: the builds still present are returned and
        logged as `index_build_removal_pending`. Any other failure of a removal propagates, after
        the activation has committed.
        """
        with self._connect() as conn:
            _ = conn.execute('BEGIN IMMEDIATE')
            activation = self._activate(conn, build_id, requested_source=requested_source)
        self._announce_activation(activation.manifest, activation.switched)
        return activation.manifest, self._remove_superseded(activation.superseded)

    def _remove_superseded(self, superseded: list[str]) -> list[str]:
        """Delete superseded builds one transaction each; stop at the first storage failure.

        Runs after every activation, including one that changed nothing, so a removal that
        was interrupted is retried by the next activation of any build. Returns the builds
        still present.
        """
        for position, build_id in enumerate(superseded):
            try:
                with self._connect() as conn:
                    _ = conn.execute('BEGIN IMMEDIATE')
                    delete_build(conn, build_id, state='superseded')
            except IndexStorageError:
                remaining = superseded[position:]
                self._event('index_build_removal_pending', build_ids=remaining)
                return remaining
        return []

    def _activate(self, conn: sqlite3.Connection, build_id: str, *, requested_source: str | None = None) -> _Activation:
        row = cast(
            'sqlite3.Row | None',
            conn.execute(
                "SELECT payload, active FROM manifests WHERE build_id = ? AND state = 'complete'", (build_id,)
            ).fetchone(),
        )
        if not row:
            raise IndexStateError('Unknown completed build; list available builds with index-builds')
        manifest = _manifest(row)
        _require_stored_identity(conn, manifest, requested_source=requested_source)
        _require_store_source(conn, manifest.terminology)
        _require_evaluated(manifest)
        manifest = _keep_admission(conn, manifest)
        if manifest.active:
            return _Activation(manifest, False, _superseded(conn))
        previous = self._active_manifest(conn)
        predecessor = build_id
        if previous is not None:
            # From before admission reports existed: once it is inactive, a failed evaluation could erase its evidence.
            predecessor = _keep_admission(conn, previous).build_id
        _ = conn.execute('UPDATE manifests SET active = 0 WHERE active = 1')
        _ = conn.execute('UPDATE manifests SET active = 1 WHERE build_id = ?', (build_id,))
        _ = conn.execute(
            "UPDATE manifests SET state = 'superseded' WHERE state = 'complete' AND build_id NOT IN (?, ?)",
            (build_id, predecessor),
        )
        return _Activation(replace(manifest, active=True), True, _superseded(conn))

    def _announce_activation(self, manifest: IndexManifest, switched: bool) -> None:
        """Called after the commit: a record of an activation that was rolled back would lie."""
        if switched:
            self._event('index_activated', build_id=manifest.build_id, release=manifest.release_version)

    def rebuild(
        self, build_id: str, provider: EmbeddingProvider, *, requested_source: str | None = None
    ) -> IndexManifest:
        """Offline rebuild from stored payloads; explicit activation is a separate step."""
        with TemporaryFile(mode='w+t', encoding='utf-8') as spool:
            old = self._rebuild_inputs(build_id, spool, requested_source)
            _ = spool.seek(0)
            concepts = (Concept.from_json(line) for line in spool)
            return self._build_stream(
                concepts,
                SourceRelease(old.terminology, old.release_version, old.release_date),
                provider,
                _BuildPolicy(
                    kind='sample' if old.build_kind == 'sample' else 'production',
                    unclassified_source_build=(
                        old.build_id if old.build_kind not in {'sample', 'production'} else None
                    ),
                ),
            )

    def _rebuild_inputs(self, build_id: str, spool: TextIO, requested_source: str | None) -> IndexManifest:
        with self._connect() as conn:
            _ = conn.execute('BEGIN')
            row = cast(
                'sqlite3.Row | None',
                conn.execute(
                    "SELECT payload, active FROM manifests WHERE build_id = ? AND state = 'complete'", (build_id,)
                ).fetchone(),
            )
            if not row:
                raise IndexStateError('Unknown build; list available builds with index-builds')
            old = _manifest(row)
            _require_stored_identity(conn, old, requested_source=requested_source)
            # Legacy payloads may span lines; keep each spool record on one line without rewriting SQLite.
            rows = conn.execute('SELECT json(payload) FROM concepts WHERE build_id = ? ORDER BY code', (build_id,))
            for item in cast('Iterable[sqlite3.Row]', rows):
                _ = spool.write(cast('str', item[0]) + '\n')
            return old

    def upsert_concepts(
        self,
        raw_concepts: Iterable[Concept],
        release_date: str | None,
        embedding_provider: EmbeddingProvider,
        expected_release_version: str | None = None,
    ) -> IndexManifest:
        """Developer sample update: build the combined same-release sample, then activate."""
        release, concepts = _sample_inputs(raw_concepts, release_date)
        if expected_release_version is not None and release.version != expected_release_version:
            raise IndexCompatibilityError('Concept payload release did not match the selected release')
        with self._connect() as conn:
            _ = conn.execute('BEGIN')
            # The write transaction reaps abandoned builds, then checks any live builders.
            _require_store_source(conn, release.source, include_building=False)
            active = self._sample_base(conn)
            combined = self._sample_concepts(conn, active, concepts, embedding_provider, release.version)
        compatible = active if active and active.release_version == release.version else None
        with self._stage_build(combined, release, embedding_provider, _BuildPolicy(compatible=compatible)) as built:
            return self._activate_sample(built, active)

    def _sample_base(self, conn: sqlite3.Connection) -> IndexManifest | None:
        active = _stored_dimensions(conn, self._active_manifest(conn))
        if active and active.build_kind != 'sample':
            raise IndexEvaluationError(
                f'Sample updates cannot modify {active.build_kind} build {active.build_id}; '
                'recreate the sample with index-sample in a separate data directory'
            )
        return active

    def _activate_sample(self, staged: IndexManifest, base: IndexManifest | None) -> IndexManifest:
        with self._connect() as conn:
            _ = conn.execute('BEGIN IMMEDIATE')
            base_id = base.build_id if base is not None else None
            # Do not publish a completed sample before deciding whether to activate or discard it.
            if _active_build_id(conn) == base_id:
                _complete_build(conn, staged)
                activation = self._activate(conn, staged.build_id)
            else:
                delete_build(conn, staged.build_id, state='building')
                activation = None
        if activation is None:
            raise IndexStateError('The active index changed during sample indexing; retry the sample')
        self._announce_activation(activation.manifest, activation.switched)
        _ = self._remove_superseded(activation.superseded)
        return activation.manifest

    @staticmethod
    def _sample_concepts(
        conn: sqlite3.Connection,
        active: IndexManifest | None,
        concepts: list[Concept],
        provider: EmbeddingProvider,
        release: str,
    ) -> list[Concept]:
        if active is None or active.release_version != release:
            return concepts
        _require_sample_compatibility(conn, active, provider)
        rows = conn.execute('SELECT code, payload FROM concepts WHERE build_id = ?', (active.build_id,))
        previous = {
            cast('str', row['code']): Concept.from_json(cast('str', row['payload']))
            for row in cast('Iterable[sqlite3.Row]', rows)
        }
        previous.update((concept.code, concept) for concept in concepts)
        return list(previous.values())

    def get_concept_snapshot(self, code: str) -> tuple[IndexManifest | None, Concept | None]:
        """Read the cache and the release used to validate it in one snapshot."""
        with self._connect() as conn:
            _ = conn.execute('BEGIN')
            manifest = self._serving_manifest(conn)
            row = cast(
                'sqlite3.Row | None',
                conn.execute(
                    'SELECT concepts.payload FROM concepts JOIN manifests USING (build_id) '
                    'WHERE manifests.active = 1 AND concepts.code = ?',
                    (code,),
                ).fetchone(),
            )
        return manifest, Concept.from_json(cast('str', row[0])) if row else None

    def search(
        self,
        query: str,
        embedding_provider: EmbeddingProvider,
        limit: int = 10,
        mode: str = 'hybrid',
    ) -> list[SearchHit]:
        return self.search_page(PageQuery(query, limit, mode), embedding_provider)[0]

    def search_page(
        self,
        page: PageQuery,
        embedding_provider: EmbeddingProvider,
        *,
        pin: SearchPin = _CURRENT_SNAPSHOT,
    ) -> tuple[list[SearchHit], int, IndexManifest]:
        """Read the active identity, complete ranking and page in one snapshot."""
        with self._connect() as conn:
            _ = conn.execute('PRAGMA temp_store = FILE')
            _ = conn.execute('BEGIN')
            manifest = self._searchable_manifest(conn, embedding_provider, pin.build_id, pin.release, pin.source)
            require_index_release(manifest, pin.release)
            hits, total = _ranked_page(conn, manifest, embedding_provider, page)
            return hits, total, manifest

    def search_build(
        self,
        build_id: str,
        query: str,
        provider: EmbeddingProvider,
        limit: int = 10,
        mode: str = 'hybrid',
    ) -> tuple[list[SearchHit], IndexManifest]:
        """Evaluate a completed candidate without changing activation or rollback state."""
        page = PageQuery(query, limit, mode)
        with self._connect() as conn:
            _ = conn.execute('PRAGMA temp_store = FILE')
            _ = conn.execute('BEGIN')
            manifest = self._candidate_manifest(conn, build_id)
            _require_searchable(manifest, provider)
            self._require_revision(manifest, provider)
            hits, _ = _ranked_page(conn, manifest, provider, page)
            return hits, manifest

    def _searchable_manifest(
        self,
        conn: sqlite3.Connection,
        provider: EmbeddingProvider,
        build_id: str | None,
        requested_release: str | None,
        requested_source: str | None = None,
    ) -> IndexManifest:
        manifest = self._serving_manifest(conn, requested_source)
        if manifest is None:
            raise NoActiveIndexError('No active NCIt index is available')
        if build_id is not None and build_id != manifest.build_id:
            raise IndexCursorError(requested_release or manifest.release_version, manifest.release_version)
        _require_searchable(manifest, provider)
        self._require_revision(manifest, provider)
        return manifest

    def _require_revision(self, manifest: IndexManifest, provider: EmbeddingProvider) -> None:
        """Refuse a model revision other than the stored one; note a build that stores none."""
        stored, runtime = manifest.embedding_revision, provider.revision
        if stored is None:
            self._note('index_model_revision_unknown', manifest, runtime_revision=runtime)
        elif stored != runtime:
            self._note(
                'index_model_revision_mismatch',
                manifest,
                stored_revision=stored,
                runtime_revision=runtime,
            )
            if runtime is None:
                raise IndexModelRevisionError(
                    f'Index model revision {stored} cannot be compared: the serving model revision cannot be determined'
                )
            raise IndexModelRevisionError(
                f'Index model revision {stored} does not match the serving model revision {runtime}'
            )

    def _note(self, event: str, manifest: IndexManifest, **details: str | None) -> None:
        if (event, manifest.build_id) not in self._noted:
            self._noted.add((event, manifest.build_id))
            self._event(event, build_id=manifest.build_id, **details)


def _require_searchable(manifest: IndexManifest, provider: EmbeddingProvider) -> None:
    if manifest.needs_rebuild:
        raise IndexCapabilityError(
            'Run index-rebuild with this build id, then index-activate, to enable field search.',
        )
    if not manifest.embedding_matches(provider.name, provider.model):
        raise IndexCompatibilityError('Index embedding provider/model does not match runtime configuration')


def _require_sample_compatibility(conn: sqlite3.Connection, active: IndexManifest, provider: EmbeddingProvider) -> None:
    if active.needs_rebuild:
        raise IndexCapabilityError('Run index-rebuild before updating a legacy sample.')
    if not active.embedding_matches(provider.name, provider.model):
        raise IndexCompatibilityError(f'Embedding mismatch; rebuild {active.index_path} with index-rebuild')
    _require_stored_identity(conn, active)


def evaluation_identity(manifest: IndexManifest) -> dict[str, object]:
    return {
        'build_id': manifest.build_id,
        'release': manifest.release_version,
        'embedding_provider': manifest.embedding_provider,
        'embedding_model': manifest.embedding_model,
        'embedding_dimensions': manifest.embedding_dimensions,
        'concept_count': manifest.concept_count,
    }


def _require_report_identity(manifest: IndexManifest, report: dict[str, object]) -> None:
    # Reports written before the revision was recorded lack its key; one that states a revision must state the build's.
    stated = {'embedding_revision': manifest.embedding_revision} | report
    expected = evaluation_identity(manifest) | {'embedding_revision': manifest.embedding_revision}
    if any(stated.get(key) != value for key, value in expected.items()):
        raise IndexBuildError('Evaluation identity does not match the candidate build')


def _manifest(row: sqlite3.Row) -> IndexManifest:
    payload = cast('dict[str, object]', json.loads(cast('str', row['payload'])))
    return replace(IndexManifest.from_payload(payload), active=bool(cast('int', row['active'])))


def _completed_manifest(conn: sqlite3.Connection, build_id: str) -> IndexManifest:
    row = cast(
        'sqlite3.Row | None',
        conn.execute(
            "SELECT payload, active FROM manifests WHERE build_id = ? AND state = 'complete'",
            (build_id,),
        ).fetchone(),
    )
    if row is None:
        raise IndexEvaluationError('Evaluation build is unavailable; list completed builds')
    return _manifest(row)


def _require_evaluated(manifest: IndexManifest) -> None:
    if manifest.build_kind in {'sample', 'legacy'}:
        return
    if manifest.build_kind != 'production':
        raise IndexEvaluationError(f'Build {manifest.build_id} has an unknown classification; rebuild and evaluate it')
    if not (_is_admitted(manifest) or _has_passing_evaluation(manifest)):
        raise IndexEvaluationError(
            'Production activation requires a passing evaluation. ' + evaluation_next_step(manifest)
        )


def _has_passing_evaluation(manifest: IndexManifest) -> bool:
    return _passes(manifest, manifest.evaluation_report or {}, manifest.evaluation_version)


def _is_admitted(manifest: IndexManifest) -> bool:
    # The manifest's evaluation_version follows the latest report, so the admission report answers for its own.
    report = manifest.admission_report or {}
    return _passes(manifest, report, report.get('evaluation_version'))


def _passes(manifest: IndexManifest, report: dict[str, object], version: object) -> bool:
    expected = evaluation_identity(manifest) | {'evaluation_version': version}
    identity_matches = all(report.get(key) == value for key, value in expected.items())
    return report.get('passed') is True and bool(version) and identity_matches


def _with_admission(manifest: IndexManifest) -> IndexManifest:
    """Keep the passing report of a production build that is or becomes active, unless it already holds one."""
    if manifest.build_kind != 'production' or _is_admitted(manifest) or not _has_passing_evaluation(manifest):
        return manifest
    return replace(manifest, admission_report=manifest.evaluation_report)


def _keep_admission(conn: sqlite3.Connection, manifest: IndexManifest) -> IndexManifest:
    kept = _with_admission(manifest)
    if kept is not manifest:
        _ = conn.execute(
            'UPDATE manifests SET payload = ? WHERE build_id = ?', (json.dumps(kept.to_dict()), kept.build_id)
        )
    return kept


def evaluation_next_step(manifest: IndexManifest) -> str:
    if manifest.unclassified_source_build:
        return (
            f'Snapshot {manifest.unclassified_source_build} is unclassified. '
            f'Evaluate rebuild {manifest.build_id}, or recreate it with index-sample '
            'in a separate data directory.'
        )
    return f'Evaluate build {manifest.build_id} with a matching calibration before activation.'


def _ranked_page(
    conn: sqlite3.Connection,
    manifest: IndexManifest,
    embedding_provider: EmbeddingProvider,
    page: PageQuery,
) -> tuple[list[SearchHit], int]:
    vector = _query_vector(embedding_provider, manifest, page.query) if page.mode != 'bm25' else None
    ranked, total = rank_page(conn, manifest, page, vector)
    payloads = _concept_payloads(conn, manifest.build_id, [code for code, _ in ranked])
    hits = [
        SearchHit(
            concept=payloads[code],
            score=field.score,
            rank=page.offset + number,
            score_components={'bm25': field.bm25, 'vector': field.vector},
            matched_on=field.kind,
        )
        for number, (code, field) in enumerate(ranked, 1)
    ]
    return hits, total


def _stored_dimensions(conn: sqlite3.Connection, manifest: IndexManifest | None) -> IndexManifest | None:
    if manifest is None or manifest.embedding_dimensions is not None:
        return manifest
    row = cast(
        'sqlite3.Row | None',
        conn.execute(
            'SELECT vector, kinds FROM concept_vectors WHERE build_id = ? LIMIT 1', (manifest.build_id,)
        ).fetchone(),
    )
    if row:
        return replace(manifest, embedding_dimensions=len(cast('bytes', row[0])) // (4 * len(cast('bytes', row[1]))))
    return manifest


def _concept_payloads(conn: sqlite3.Connection, build: str, codes: list[str]) -> dict[str, Concept]:
    result: dict[str, Concept] = {}
    for chunk in batched(codes, _SQL_CHUNK, strict=False):
        rows = conn.execute(
            'SELECT code, payload FROM concepts WHERE build_id = ? '  # noqa: S608
            f'AND code IN ({",".join("?" for _ in chunk)})',
            [build, *chunk],
        )
        for row in cast('Iterable[sqlite3.Row]', rows):
            result[cast('str', row['code'])] = Concept.from_json(cast('str', row['payload']))
    return result
