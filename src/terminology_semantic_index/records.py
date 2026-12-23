"""Stored snapshot records, independent of transport serialization and correlation."""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from dataclasses import fields
from datetime import UTC
from datetime import datetime
import re
from typing import Literal
from typing import NotRequired
from typing import Self
from typing import TypedDict
from typing import TypeGuard
from typing import cast

__all__ = ['IndexManifest', 'SearchHit', 'StoredRecord', 'utc_now_iso']


class _StoredManifest(TypedDict):
    terminology: str
    release_version: str
    release_date: str | None
    embedding_provider: str
    embedding_model: str
    concept_count: int
    built_at: str
    index_path: str
    embedding_dimensions: NotRequired[int | None]
    active: NotRequired[bool]
    build_id: NotRequired[str]
    needs_rebuild: NotRequired[bool]
    evaluation_version: NotRequired[str | None]
    evaluation_score: NotRequired[float | None]
    build_kind: NotRequired[Literal['legacy', 'sample', 'production']]
    evaluation_report: NotRequired[dict[str, object] | None]
    unclassified_source_build: NotRequired[str | None]
    embedding_revision: NotRequired[str | None]
    admission_report: NotRequired[dict[str, object] | None]


def is_build_id(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{32}', value) is not None


_TEXT: tuple[type, ...] = (str,)
_OPTIONAL_TEXT = (str, type(None))
_REPORT = (dict, type(None))
_REQUIRED: dict[str, tuple[type, ...]] = {
    'terminology': _TEXT,
    'release_version': _TEXT,
    'release_date': _OPTIONAL_TEXT,
    'embedding_provider': _TEXT,
    'embedding_model': _TEXT,
    'concept_count': (int,),
    'built_at': _TEXT,
    'index_path': _TEXT,
    'build_id': _TEXT,
}
_KEYS = _REQUIRED | {
    'embedding_dimensions': (int, type(None)),
    'needs_rebuild': (bool,),
    'evaluation_version': _OPTIONAL_TEXT,
    'evaluation_score': (int, float, type(None)),
    'build_kind': _TEXT,
    'evaluation_report': _REPORT,
    'unclassified_source_build': _OPTIONAL_TEXT,
    'embedding_revision': _OPTIONAL_TEXT,
    'admission_report': _REPORT,
}


def is_manifest(payload: object) -> TypeGuard[dict[str, object]]:
    """Whether a stored value has the keys of a build manifest, each with a type the engine can use."""
    return (
        isinstance(payload, dict)
        and payload.keys() >= _REQUIRED.keys()
        and _is_typed(cast('dict[str, object]', payload))
        and is_build_id(cast('object', payload['build_id']))
    )


def _is_typed(payload: dict[str, object]) -> bool:
    return all(type(value) in _KEYS[key] for key, value in payload.items() if key in _KEYS)


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace('+00:00', 'Z')


@dataclass(frozen=True, slots=True)
class StoredRecord:
    """A record of a build, with the parsed payload its source stored."""

    key: str
    source: str
    release: str
    payload: dict[str, object]


@dataclass(frozen=True, slots=True)
class IndexManifest:
    terminology: str
    release_version: str
    release_date: str | None
    embedding_provider: str
    embedding_model: str
    concept_count: int
    built_at: str
    index_path: str
    embedding_dimensions: int | None = None
    active: bool = False
    build_id: str = ''
    needs_rebuild: bool = False
    evaluation_version: str | None = None
    evaluation_score: float | None = None
    build_kind: Literal['legacy', 'sample', 'production'] = 'legacy'
    evaluation_report: dict[str, object] | None = None
    unclassified_source_build: str | None = None
    # Commit, content hash or algorithm name the build was embedded with; None when unknown.
    embedding_revision: str | None = None
    # The passing report that admits this build again; evaluation_report is always the latest one.
    admission_report: dict[str, object] | None = None

    @classmethod
    def from_payload(cls, payload: dict[str, object]) -> Self:
        """Ignore unknown stored fields, preserving legacy defaults."""
        known = {item.name for item in fields(cls)}
        stored: object = {key: value for key, value in payload.items() if key in known}
        # The stored manifest shape is the writer's contract, not a transport type.
        return cls(**cast('_StoredManifest', cast('object', stored)))

    def embedding_matches(self, provider: str, model: str, dimensions: int | None = None) -> bool:
        return (
            self.embedding_provider == provider
            and self.embedding_model == model
            and (dimensions is None or self.embedding_dimensions is None or self.embedding_dimensions == dimensions)
        )

    def to_dict(self) -> dict[str, object]:
        return cast('dict[str, object]', asdict(self))


@dataclass(frozen=True, slots=True)
class SearchHit:
    record: StoredRecord
    score: float
    rank: int
    matched_on: str
    score_components: dict[str, float] = field(default_factory=dict)
