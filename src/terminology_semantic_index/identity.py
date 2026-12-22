"""Whether the records of a build carry its source and release, before and after they are stored."""

from __future__ import annotations

from collections.abc import Mapping
import json
import sqlite3
from threading import Lock
from typing import TYPE_CHECKING
from typing import cast
from weakref import WeakValueDictionary

from .errors import IndexBuildError
from .errors import IndexIdentityError
from .errors import IndexStateError
from .errors import IndexStorageError
from .storage import fts_table

if TYPE_CHECKING:
    from pathlib import Path

    from .records import IndexManifest
    from .sources import IdentityPath

__all__ = ['IdentityRule', 'ServingIdentity', 'serving_identity']

_CONFLICT_MESSAGE = 'contains stored records that do not match its source and release, or their own code'
# Older writers could stamp one source on a manifest with mixed payloads.
# At an identity path, json_type distinguishes a JSON null from an omitted key. For the code it refuses a JSON number,
# which SQLite would convert to text to compare it with the column. The key counts refuse a repeated key on the way to
# an identity value, of which SQLite reads the first and Python the last.
_RECORD_CONFLICT = (
    "(SELECT count(*) FROM json_each(payload) WHERE key IN ('code', 'terminology', 'release_version')) != 3 OR "
    "json_type(payload, '$.code') IS NOT 'text' OR json_extract(payload, '$.code') IS NOT code OR "
    "json_extract(payload, '$.terminology') IS NOT :source OR "
    "json_extract(payload, '$.release_version') IS NOT :version"
)

_SUPPLIED_CONFLICTS = {
    'code': 'The payload of a supplied record holds another key',
    'terminology': 'Cannot mix sources in one index build',
    'release_version': 'Cannot mix release versions in one index build',
}


class IdentityRule:
    """The identity check of one source profile. SQL text holds only names from this module; paths are bound."""

    def __init__(self, paths: tuple[IdentityPath, ...]) -> None:
        self._paths: tuple[IdentityPath, ...] = paths
        self._bound: dict[str, str] = {}
        values = [
            f'(json_type(payload, {path}) IS NOT NULL AND json_extract(payload, {path}) IS NOT :{identity})'
            for path, identity in ((self._bind(_sql_path(keys)), identity) for keys, identity in paths)
        ]
        repeats = [
            f'(SELECT count(*) != count(DISTINCT key) FROM json_each(payload, {self._bind(_sql_path(parent))})'  # noqa: S608
            f' WHERE key IN ({", ".join(self._bind(key) for key in keys)}))'
            for parent, keys in _keys_by_parent(paths).items()
        ]
        self.conflict: str = (
            f'CASE WHEN json_valid(payload) THEN {" OR ".join([_RECORD_CONFLICT, *values, *repeats])} ELSE 1 END'
        )

    def _bind(self, value: str) -> str:
        name = f'bound{len(self._bound)}'
        self._bound[name] = value
        return f':{name}'

    def bindings(self, manifest: IndexManifest) -> dict[str, str]:
        return self._bound | {
            'build_id': manifest.build_id,
            'source': manifest.terminology,
            'version': manifest.release_version,
        }

    def require_supplied(self, payload: Mapping[str, object], reserved: Mapping[str, str]) -> None:
        """Compare a payload with its record's key, source and version, under the names they have in a payload."""
        for name, problem in _SUPPLIED_CONFLICTS.items():
            if payload[name] != reserved[name]:
                raise IndexBuildError(problem)
        expected = {'source': reserved['terminology'], 'version': reserved['release_version']}
        if any(_differs(payload, keys, expected[identity]) for keys, identity in self._paths):
            raise IndexBuildError('A supplied record holds another source or version at an identity path')

    def require_stored(
        self, conn: sqlite3.Connection, manifest: IndexManifest, *, requested_source: str | None = None
    ) -> None:
        if requested_source is not None and manifest.terminology != requested_source:
            raise IndexIdentityError('The selected build does not contain the requested source')
        if conn.execute(
            f'SELECT 1 FROM concepts WHERE build_id = :build_id AND {self.conflict} LIMIT 1',  # noqa: S608
            self.bindings(manifest),
        ).fetchone():
            message = f'The build {_CONFLICT_MESSAGE}'
            if requested_source is not None:
                raise IndexIdentityError(message)
            raise IndexStateError(message)


def _sql_path(keys: tuple[str, ...]) -> str:
    return '$' + ''.join(f'."{key}"' for key in keys)


def _keys_by_parent(paths: tuple[IdentityPath, ...]) -> dict[tuple[str, ...], list[str]]:
    """Every key on the way to an identity value, grouped by the object that holds it."""
    parents: dict[tuple[str, ...], list[str]] = {}
    for keys, _ in paths:
        for depth, key in enumerate(keys):
            siblings = parents.setdefault(keys[:depth], [])
            if key not in siblings:
                siblings.append(key)
    return parents


def _differs(payload: object, keys: tuple[str, ...], expected: str) -> bool:
    """Whether the payload holds another value at the path; a path that is not there does not differ."""
    for key in keys:
        if not isinstance(payload, Mapping) or key not in payload:
            return False
        payload = cast('Mapping[str, object]', payload)[key]
    return payload != expected


# SQLite counts rows in any index that holds them, and that index can be whole while the rows are gone. So concepts are
# counted through the index that searches and rebuilds use, and fields by a column that only the table holds.
_ROW_COUNTS = (
    'SELECT (SELECT count(*) FROM concepts WHERE build_id = :build) AS concepts, '
    '(SELECT count(*) FROM concept_vectors v CROSS JOIN concepts c INDEXED BY sqlite_autoindex_concepts_1 '
    'ON c.build_id = v.build_id AND c.code = v.code WHERE v.build_id = :build) AS paired_concepts, '
    '(SELECT count(*) FROM fields WHERE build_id = :build) AS fields, '
    '(SELECT count(f.position) FROM concept_vectors v CROSS JOIN fields f '
    'ON f.build_id = v.build_id AND f.code = v.code WHERE v.build_id = :build) AS paired_fields, '
    'count(*) AS vectors, coalesce(sum(length(kinds)), 0) AS kinds '
    'FROM concept_vectors WHERE build_id = :build'
)


def require_complete(conn: sqlite3.Connection, manifest: IndexManifest) -> None:
    """Refuse a build that lost or gained rows since it was written, or whose rows belong to other records."""
    if manifest.needs_rebuild:  # from before field rows existed
        return
    concepts, paired_concepts, fields, paired_fields, vectors, kinds = cast(
        'tuple[int, int, int, int, int, int]', conn.execute(_ROW_COUNTS, {'build': manifest.build_id}).fetchone()
    )
    records = {concepts, paired_concepts, vectors, manifest.concept_count}
    if len(records) > 1 or len({fields, paired_fields, kinds, _search_texts(conn, manifest)}) > 1:
        raise IndexStorageError(
            f'Build {manifest.build_id} is incomplete: its records, vectors, fields and search texts do not match '
            f'each other or the {manifest.concept_count} records it was written with. '
            'Restore the store from a copy, or build again from the source'
        )


def _search_texts(conn: sqlite3.Connection, manifest: IndexManifest) -> int:
    try:
        (count,) = cast(
            'tuple[int]',
            conn.execute(f'SELECT count(*) FROM {fts_table(manifest.build_id)}').fetchone(),  # noqa: S608
        )
    except sqlite3.OperationalError as error:
        # FTS5 reports damage to its own tables with the general code, like an error in the statement.
        raise IndexStorageError(f'The search text of build {manifest.build_id} cannot be read') from error
    return count


class ServingIdentity:
    """Verdicts for immutable builds, shared while the store has open handles."""

    def __init__(self, rule: IdentityRule) -> None:
        self.lock: Lock = Lock()
        self._rule: IdentityRule = rule
        self._conflicts: dict[str, bool] = {}

    def require(self, conn: sqlite3.Connection, manifest: IndexManifest) -> None:
        if manifest.build_id not in self._conflicts:
            self._check(conn, manifest)
        if self._conflicts[manifest.build_id]:
            raise IndexIdentityError(
                f'{"The active build" if manifest.active else f"Build {manifest.build_id}"} {_CONFLICT_MESSAGE}'
            )

    def _check(self, conn: sqlite3.Connection, manifest: IndexManifest) -> None:
        conflicts, retained_ids = cast(
            'tuple[int, str]',
            conn.execute(
                f'SELECT COALESCE(MAX({self._rule.conflict}), 0), '  # noqa: S608
                "(SELECT json_group_array(build_id) FROM manifests WHERE state = 'complete') "
                'FROM concepts WHERE build_id = :build_id',
                self._rule.bindings(manifest),
            ).fetchone(),
        )
        # A retained predecessor can be activated again; a superseded build cannot serve.
        self._conflicts = {
            build_id: self._conflicts[build_id]
            for build_id in cast('list[str]', json.loads(retained_ids))
            if build_id in self._conflicts
        }
        if not conflicts:
            require_complete(conn, manifest)
        self._conflicts[manifest.build_id] = bool(conflicts)


# A verdict holds for the paths it was reached with, so handles under another profile do not share it.
_SERVING: WeakValueDictionary[tuple[Path, tuple[IdentityPath, ...]], ServingIdentity] = WeakValueDictionary()
_SERVING_LOCK = Lock()


def serving_identity(path: Path, paths: tuple[IdentityPath, ...], rule: IdentityRule) -> ServingIdentity:
    key = (path.resolve(), paths)
    with _SERVING_LOCK:
        cached = _SERVING.get(key)
        if cached is None:
            cached = ServingIdentity(rule)
            _SERVING[key] = cached
        return cached
