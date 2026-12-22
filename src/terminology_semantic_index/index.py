"""SQLite-backed record store and local retrieval index.

Builds are immutable snapshots. Activation retains the previous snapshot for rollback.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from contextlib import closing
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
from time import monotonic
from typing import TYPE_CHECKING
from typing import Literal
from typing import NamedTuple
from typing import cast
from uuid import uuid4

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
from .identity import IdentityRule
from .identity import ServingIdentity
from .identity import require_complete
from .identity import serving_identity
from .ingest import SourceRecord
from .ingest import SourceRelease
from .records import IndexManifest
from .records import SearchHit
from .records import StoredRecord
from .records import is_manifest
from .records import utc_now_iso
from .scoring import PageQuery
from .scoring import rank_page
from .storage import FIELD_KINDS
from .storage import SCHEMA_VERSION
from .storage import build_lease
from .storage import caller_code
from .storage import clean_stale_builds
from .storage import create_fts
from .storage import delete_build
from .storage import field_name
from .storage import fts_table
from .storage import holds_index
from .storage import indexed_fields
from .storage import is_from_caller
from .storage import migrate
from .storage import name_key
from .storage import projected
from .storage import require_migratable
from .storage import require_own_file
from .storage import vector_bytes

if TYPE_CHECKING:
    from typing import TextIO

    from .embeddings import EmbeddingProvider
    from .sources import Projection
    from .sources import SourceProfile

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


def _require_release(release: SourceRelease) -> None:
    if not release.version.strip():
        raise IndexBuildError('Indexed records must include a release version')
    if not release.source.strip():
        raise IndexBuildError('Indexed records must include a source')
    _require_no_nul(release.source + release.version)


def _require_no_nul(name: str) -> None:
    # SQLite versions differ in how they compare such text in a payload, so one can refuse what another built.
    if '\0' in name:
        raise IndexBuildError('A record key, source or version cannot contain a NUL character')


def _embed(embedding_provider: EmbeddingProvider, texts: list[str]) -> Sequence[Sequence[float]]:
    with caller_code():
        vectors = embedding_provider.embed(texts)
    if len(vectors) != len(texts):
        raise IndexCompatibilityError('Embedding provider returned an unexpected vector count')
    dimensions = len(vectors[0])
    if dimensions < 1 or any(len(vector) != dimensions for vector in vectors):
        raise IndexCompatibilityError('Embedding provider returned inconsistent vector dimensions')
    return vectors


def _query_vector(embedding_provider: EmbeddingProvider, manifest: IndexManifest, query: str) -> Sequence[float]:
    with caller_code():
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


class _Entry(NamedTuple):
    """One record as a build writes it: the payload text and what is indexed of it."""

    code: str
    payload: str
    fields: list[tuple[str, str]]
    status: str | None


def _supplied_entry(record: SourceRecord, release: SourceRelease, identity: IdentityRule) -> _Entry:
    _require_no_nul(record.key)
    reserved = {'code': record.key, 'terminology': release.source, 'release_version': release.version}
    payload = record.payload | {key: value for key, value in reserved.items() if key not in record.payload}
    identity.require_supplied(payload, reserved)
    return _Entry(record.key, json.dumps(payload, allow_nan=False), _require_text(record), record.status)


def _projected_entry(code: str, payload: str, project: Projection) -> _Entry:
    record = projected(project, cast('dict[str, object]', json.loads(payload)), code)
    return _Entry(code, payload, _require_text(record), record.status)


def _require_text(record: SourceRecord) -> list[tuple[str, str]]:
    fields = indexed_fields(record.fields)
    if not fields:
        raise IndexBuildError(f'Record {record.key} has no indexable text')
    return fields


def _vector_kinds(conn: sqlite3.Connection, build_id: str, code: str) -> bytes | None:
    """The field kinds a record's vectors were stored for, in position order, or none without vectors."""
    row = cast(
        'tuple[bytes] | None',
        conn.execute(
            'SELECT CAST(kinds AS BLOB) FROM concept_vectors WHERE build_id = ? AND code = ?', (build_id, code)
        ).fetchone(),
    )
    return None if row is None else row[0]


def _claimed(entries: Iterable[_Entry]) -> Generator[_Entry]:
    seen: set[str] = set()
    for entry in entries:
        _claim_code(entry.code, seen)
        yield entry


def _spool(entries: Iterable[_Entry], spool: TextIO) -> None:
    for entry in entries:
        _ = spool.write(json.dumps(entry) + '\n')
    _ = spool.seek(0)


type _SpooledEntry = tuple[str, str, list[list[str]], str | None]


def _spooled(spool: TextIO) -> Generator[_Entry]:
    # Only _spool writes this private file; JSON restores tuples as arrays.
    for line in spool:
        code, payload, fields, status = cast('_SpooledEntry', json.loads(line))
        yield _Entry(code, payload, [(kind, text) for kind, text in fields], status)


def _claim_code(code: str, seen: set[str]) -> None:
    if not code or code in seen:
        raise IndexBuildError('Index build contains a missing or duplicate record key')
    seen.add(code)


def _require_store_source(conn: sqlite3.Connection, source: str, *, include_building: bool = True) -> None:
    # Activation and its pruning operate across the whole store, not just the active build.
    rows = conn.execute(
        "SELECT build_id, payload, active FROM manifests WHERE ? OR state != 'building'", (include_building,)
    ).fetchall()
    if any(_manifest(row).terminology != source for row in cast('list[sqlite3.Row]', rows)):
        raise IndexStateError('The index store contains builds from a different source')


def _write_batch(
    conn: sqlite3.Connection, build_id: str, entries: list[_Entry], vectors: Sequence[Sequence[float]]
) -> None:
    _ = conn.executemany(
        'INSERT INTO concepts VALUES (?, ?, ?, ?, ?)',
        [
            (
                build_id,
                entry.code,
                entry.payload,
                name_key(field_name(entry.fields)),
                entry.status,
            )
            for entry in entries
        ],
    )
    fields = [(entry.code, kind, text) for entry in entries for kind, text in entry.fields]
    _store_fields(conn, build_id, fields, vectors)


def _check_dimensions(previous: int, width: int, compatible: IndexManifest | None) -> None:
    if previous and width != previous:
        raise IndexCompatibilityError('Embedding dimensions changed during the build')
    if compatible and compatible.embedding_dimensions not in (None, width):
        raise IndexCompatibilityError(
            f'Embedding mismatch; rebuild {compatible.build_id} with this provider '
            'and activate the result before updating the sample'
        )


class _Activation(NamedTuple):
    manifest: IndexManifest
    switched: bool  # False when the build was already active
    superseded: list[str]  # builds hidden by this or an earlier activation, not yet removed


def _superseded(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute("SELECT build_id FROM manifests WHERE state = 'superseded'")
    return sorted(cast('str', row[0]) for row in cast('Iterable[sqlite3.Row]', rows))


def _active_build_id(conn: sqlite3.Connection) -> str | None:
    row = cast(
        'sqlite3.Row | None', conn.execute('SELECT build_id FROM manifests NOT INDEXED WHERE active = 1').fetchone()
    )
    return cast('str', row[0]) if row else None


def _complete_build(conn: sqlite3.Connection, manifest: IndexManifest) -> None:
    completed = conn.execute(
        "UPDATE manifests SET state = 'complete', payload = ? WHERE build_id = ? AND state = 'building'",
        (json.dumps(manifest.to_dict()), manifest.build_id),
    )
    if completed.rowcount != 1:
        raise IndexStateError('The staged index build is unavailable; retry the build')


# SQLite result codes of the database file itself. Other codes (SQL usage, constraints) are bugs, except a missing
# table: the engine creates every table it reads, so only damage removes one.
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


# The oldest version the whole test suite passed on.
_MINIMUM_SQLITE = (3, 37, 2)


def _require_sqlite() -> None:
    if sqlite3.sqlite_version_info < _MINIMUM_SQLITE:
        needed = '.'.join(map(str, _MINIMUM_SQLITE))
        raise IndexCapabilityError(
            f'The index needs SQLite {needed} or later; this Python uses {sqlite3.sqlite_version}'
        )


_UNDECODABLE = 'The store holds text that is not valid UTF-8'


def _storage_failure(error: sqlite3.Error) -> str | None:
    """What a database error says about the store, or nothing if it is a bug or not about this store."""
    if is_from_caller(error):
        return None
    return _failure_message(error, str(error))


def _failure_message(error: sqlite3.Error, message: str) -> str | None:
    # The primary result code is the low byte; the rest names the sub-case.
    # An error of the module itself has none, such as a value it cannot bind or a text it cannot decode.
    if (getattr(error, 'sqlite_errorcode', None) or 0) & 0xFF in _STORAGE_ERROR_CODES:
        return message
    if message.startswith('Could not decode to UTF-8'):
        return _UNDECODABLE
    return message if message.startswith('no such table: ') else None


def _cause(error: sqlite3.Error, message: str) -> sqlite3.Error | None:
    """The original error, unless it quotes stored text, which would then be in every traceback."""
    return None if message is _UNDECODABLE else error


@contextmanager
def _storage_errors(path: Path) -> Generator[None]:
    """Raise a failure of the store as IndexStorageError, with the file that is open."""
    try:
        yield
    except IndexStorageError as error:
        error.index_file = error.index_file or path
        raise
    except sqlite3.Error as error:
        message = _storage_failure(error)
        if message is None:
            raise
        raise IndexStorageError(message, index_file=path) from _cause(error, message)


class LocalIndex:
    def __init__(
        self,
        data_dir: Path,
        *,
        profile: SourceProfile,
        on_event: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        self.profile: SourceProfile = profile
        self.on_event: Callable[[str, dict[str, object]], None] | None = on_event
        # (event, build) pairs already recorded by this process, so a probe loop stays quiet.
        self._noted: set[tuple[str, str]] = set()
        self.data_dir: Path = Path(data_dir)
        self.db_path: Path = self.data_dir / profile.file_name
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise IndexStorageError('The data directory is not usable', index_file=self.db_path) from error
        self._identity: IdentityRule = IdentityRule(profile.identity_paths)
        self._serving_identity: ServingIdentity = serving_identity(self.db_path, profile.identity_paths, self._identity)
        self._init_db()

    def _event(self, name: str, **details: object) -> None:
        if self.on_event is not None:
            with caller_code():
                self.on_event(name, details)

    @contextmanager
    def _connect(self, *, create: bool = False) -> Generator[sqlite3.Connection]:
        """Commit or roll back and close; database failures retain their file context."""
        # Only the first opening may create the file: a store that disappeared is an error, not a new empty one.
        uri = f'{self.db_path.absolute().as_uri()}?mode={"rwc" if create else "rw"}'
        with _storage_errors(self.db_path), closing(sqlite3.connect(uri, uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn

    def _init_db(self) -> None:
        migration: tuple[int, float] | None = None
        _require_sqlite()
        with self._connect(create=True) as conn:
            require_own_file(conn)
            if self._schema_version(conn) == SCHEMA_VERSION:
                return
            require_migratable(conn, self.profile.project)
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
                migrate(conn, self.profile.project)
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
        # Read the few rows themselves: a damaged index would say that no build is active.
        row = cast(
            'sqlite3.Row | None',
            conn.execute(
                "SELECT build_id, payload, active FROM manifests NOT INDEXED WHERE active = 1 AND state = 'complete'"
            ).fetchone(),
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
            rows = conn.execute("SELECT build_id, payload, active FROM manifests WHERE state = 'complete'")
            return [_manifest(row) for row in cast('Iterable[sqlite3.Row]', rows)]

    def evaluation_inputs(
        self, build_id: str | None, expected_codes: set[str], *, requested_source: str | None = None
    ) -> tuple[IndexManifest, list[str]]:
        """Read the candidate identity and missing judgments from one database snapshot."""
        with self._connect() as conn:
            _ = conn.execute('BEGIN')
            manifest = self._active_manifest(conn) if build_id is None else _completed_manifest(conn, build_id)
            if manifest is None:
                raise NoActiveIndexError('No active index is available')
            if requested_source is not None:
                self._identity.require_stored(conn, manifest, requested_source=requested_source)
            present = _stored_records(conn, manifest, sorted(expected_codes))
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
        records: Iterable[SourceRecord],
        release: SourceRelease,
        embedding_provider: EmbeddingProvider,
        *,
        build_kind: Literal['sample', 'production'] = 'sample',
    ) -> IndexManifest:
        """Embed outside transactions; interrupted builds stay hidden until cleaned."""
        _require_release(release)
        supplied = iter(records)
        first = next(supplied, None)
        if first is None:
            raise IndexBuildError('No records were provided for indexing')
        entries = (_supplied_entry(record, release, self._identity) for record in chain([first], supplied))
        return self._build_stream(entries, release, embedding_provider, _BuildPolicy(kind=build_kind))

    def _build_stream(
        self,
        entries: Iterable[_Entry],
        release: SourceRelease,
        provider: EmbeddingProvider,
        policy: _BuildPolicy,
    ) -> IndexManifest:
        with self._stage_build(entries, release, provider, policy) as manifest, self._connect() as conn:
            _complete_build(conn, manifest)
        return manifest

    @contextmanager
    def _stage_build(
        self,
        entries: Iterable[_Entry],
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
            count, dimensions = self._write_batches(manifest, _claimed(entries), provider, policy.compatible)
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
        entries: Iterable[_Entry],
        provider: EmbeddingProvider,
        compatible: IndexManifest | None,
    ) -> tuple[int, int]:
        count = dimensions = 0
        for number, chunk in enumerate(batched(entries, 64, strict=False), 1):
            batch = list(chunk)
            vectors = _embed(provider, [text for entry in batch for _, text in entry.fields])
            width = len(vectors[0])
            _check_dimensions(dimensions, width, compatible)
            with self._connect() as conn:
                _write_batch(conn, manifest.build_id, batch, vectors)
            dimensions = width
            count += len(batch)
            if number % 16 == 0:
                self._event(
                    'index_embedding_progress',
                    build_id=manifest.build_id,
                    records=count,
                    batches=number,
                )
        return count, dimensions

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
                "SELECT build_id, payload, active FROM manifests WHERE build_id = ? AND state = 'complete'", (build_id,)
            ).fetchone(),
        )
        if not row:
            raise IndexStateError('Unknown completed build; list the available builds')
        manifest = _manifest(row)
        self._identity.require_stored(conn, manifest, requested_source=requested_source)
        require_complete(conn, manifest)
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
        _ = conn.execute('UPDATE manifests NOT INDEXED SET active = 0 WHERE active = 1')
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
        """Offline rebuild from the stored records; explicit activation is a separate step."""
        with TemporaryFile(mode='w+t', encoding='utf-8') as spool:
            old = self._rebuild_inputs(build_id, spool, requested_source)
            return self._build_stream(
                _spooled(spool),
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
                    "SELECT build_id, payload, active FROM manifests WHERE build_id = ? AND state = 'complete'",
                    (build_id,),
                ).fetchone(),
            )
            if not row:
                raise IndexStateError('Unknown build; list the available builds')
            old = _manifest(row)
            self._identity.require_stored(conn, old, requested_source=requested_source)
            _spool(self._stored_entries(conn, old), spool)
            require_complete(conn, old)
            return old

    def _stored_entries(self, conn: sqlite3.Connection, manifest: IndexManifest) -> Iterator[_Entry]:
        """The records of a build. One from before field rows existed gets its fields and status from the projection."""
        rows = cast(
            'Iterable[tuple[str, str, str | None]]',
            conn.execute(
                'SELECT code, payload, status FROM concepts WHERE build_id = ? ORDER BY code', (manifest.build_id,)
            ),
        )
        if not manifest.needs_rebuild:
            return (
                _Entry(code, payload, self._stored_fields(conn, manifest.build_id, code), status)
                for code, payload, status in rows
            )
        project = self.profile.project
        if project is None:
            raise IndexCapabilityError(
                'This build has no field rows, and the source profile has no projection for them'
            )
        return (_projected_entry(code, payload, project) for code, payload, _ in rows)

    def _stored_fields(self, conn: sqlite3.Connection, build_id: str, code: str) -> list[tuple[str, str]]:
        """The indexable fields of a stored record, refused unless they are the ones its vectors were made from."""
        # Text stored as another type gets no kind, so it is refused like a kind the schema does not define.
        cursor = conn.execute(
            "SELECT CASE typeof(text) WHEN 'text' THEN kind END, text FROM fields "
            'WHERE build_id = ? AND code = ? ORDER BY position',
            (build_id, code),
        )
        rows = [cast('tuple[str, str]', tuple(row)) for row in cast('Iterable[sqlite3.Row]', cursor)]
        damaged = IndexStorageError(f'The field rows of record {code} do not match its stored vectors')
        try:
            fields = indexed_fields(rows)
        except IndexBuildError as error:
            raise damaged from error
        kinds = bytes(FIELD_KINDS.index(kind) for kind, _ in rows)
        if (len(fields), kinds) != (len(rows), _vector_kinds(conn, build_id, code)):
            raise damaged
        return fields

    def upsert_records(
        self, records: Iterable[SourceRecord], release: SourceRelease, embedding_provider: EmbeddingProvider
    ) -> IndexManifest:
        """Developer sample update: build the combined same-release sample, then activate."""
        # Validate every input before keeping the last record for each code.
        _require_release(release)
        supplied = {record.key: _supplied_entry(record, release, self._identity) for record in records}
        if not supplied:
            raise IndexBuildError('No records were provided for indexing')
        with self._connect() as conn:
            _ = conn.execute('BEGIN')
            # The write transaction reaps abandoned builds, then checks any live builders.
            _require_store_source(conn, release.source, include_building=False)
            active = self._sample_base(conn)
            compatible = active if active and active.release_version == release.version else None
            combined = self._sample_entries(conn, compatible, embedding_provider) | supplied
        with self._stage_build(
            combined.values(), release, embedding_provider, _BuildPolicy(compatible=compatible)
        ) as built:
            return self._activate_sample(built, active)

    def _sample_base(self, conn: sqlite3.Connection) -> IndexManifest | None:
        active = _stored_dimensions(conn, self._active_manifest(conn))
        if active and active.build_kind != 'sample':
            raise IndexEvaluationError(
                f'Sample updates cannot modify {active.build_kind} build {active.build_id}; '
                'create the sample in a separate data directory'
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

    def _sample_entries(
        self, conn: sqlite3.Connection, active: IndexManifest | None, provider: EmbeddingProvider
    ) -> dict[str, _Entry]:
        if active is None:
            return {}
        _require_sample_compatibility(active, provider)
        self._identity.require_stored(conn, active)
        entries = {entry.code: entry for entry in self._stored_entries(conn, active)}
        require_complete(conn, active)
        return entries

    def get_record_snapshot(self, key: str) -> tuple[IndexManifest | None, StoredRecord | None]:
        """Read a record and the release used to validate it in one snapshot."""
        with self._connect() as conn:
            _ = conn.execute('BEGIN')
            manifest = self._serving_manifest(conn)
            records = _stored_records(conn, manifest, [key]) if manifest else {}
        return manifest, records.get(key)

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
            raise NoActiveIndexError('No active index is available')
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
            'Rebuild this build and activate the result to enable field search',
        )
    if not manifest.embedding_matches(provider.name, provider.model):
        raise IndexCompatibilityError('Index embedding provider/model does not match runtime configuration')


def _require_sample_compatibility(active: IndexManifest, provider: EmbeddingProvider) -> None:
    if active.needs_rebuild:
        raise IndexCapabilityError('Rebuild the active build and activate the result before updating the sample')
    if not active.embedding_matches(provider.name, provider.model):
        raise IndexCompatibilityError(
            f'Embedding mismatch; rebuild {active.build_id} with this provider '
            'and activate the result before updating the sample'
        )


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
    try:
        payload = cast('object', json.loads(cast('str', row['payload'])))
    except TypeError, ValueError, RecursionError:
        payload = None  # refused below, without the stored text that the error quotes
    if not is_manifest(payload) or payload['build_id'] != row['build_id']:
        raise IndexStorageError(f'A stored build manifest is damaged: {row["build_id"]}')
    return replace(IndexManifest.from_payload(payload), active=bool(cast('int', row['active'])))


def _completed_manifest(conn: sqlite3.Connection, build_id: str) -> IndexManifest:
    row = cast(
        'sqlite3.Row | None',
        conn.execute(
            "SELECT build_id, payload, active FROM manifests WHERE build_id = ? AND state = 'complete'",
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
            f'Evaluate rebuild {manifest.build_id}, or create it as a sample '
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
    records = _stored_records(conn, manifest, [code for code, _ in ranked])
    hits = [
        SearchHit(
            record=records[code],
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


def _stored_records(conn: sqlite3.Connection, manifest: IndexManifest, codes: list[str]) -> dict[str, StoredRecord]:
    result: dict[str, StoredRecord] = {}
    for chunk in batched(codes, _SQL_CHUNK, strict=False):
        rows = conn.execute(
            'SELECT code, payload FROM concepts WHERE build_id = ? '  # noqa: S608
            f'AND code IN ({",".join("?" for _ in chunk)})',
            [manifest.build_id, *chunk],
        )
        for code, payload in cast('Iterable[tuple[str, str]]', rows):
            result[code] = StoredRecord(
                code, manifest.terminology, manifest.release_version, cast('dict[str, object]', json.loads(payload))
            )
    return result
