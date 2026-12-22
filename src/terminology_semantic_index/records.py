"""Stored snapshot records, independent of transport serialization and correlation."""

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from dataclasses import fields
from datetime import UTC
from datetime import datetime
import json
from typing import Literal
from typing import NotRequired
from typing import Self
from typing import TypedDict
from typing import cast

__all__ = ['Concept', 'IndexManifest', 'SearchHit', 'utc_now_iso']


class _StoredConcept(TypedDict):
    code: str
    preferred_name: str
    source_vocabulary: str
    terminology: str
    release_version: str
    release_date: str | None
    retrieved_at: str
    source: str
    evidence: NotRequired[dict[str, object]]
    raw: NotRequired[dict[str, object]]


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


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace('+00:00', 'Z')


@dataclass(frozen=True, slots=True)
class Concept:
    code: str
    preferred_name: str
    source_vocabulary: str
    terminology: str
    release_version: str
    release_date: str | None
    retrieved_at: str
    source: str
    evidence: dict[str, object] = field(default_factory=dict)
    raw: dict[str, object] = field(default_factory=dict)

    def to_stored(self) -> dict[str, object]:
        return cast('dict[str, object]', asdict(self))

    @classmethod
    def from_json(cls, text: str) -> Self:
        """Restore the stored record shape emitted by the index writer."""
        return cls(**cast('_StoredConcept', json.loads(text)))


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
        # The stored manifest shape is the writer's contract, not an MCP DTO.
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
    concept: Concept
    score: float
    rank: int
    matched_on: str
    score_components: dict[str, float] = field(default_factory=dict)
