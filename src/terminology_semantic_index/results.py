"""What the index gives back, as objects with named fields, so that a field can be added later."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .catalog import BuildState
    from .catalog import Manifest
    from .catalog import Report
    from .fusion import Mode

__all__ = ['Activation', 'BuildStatus', 'Hit', 'Page', 'Readiness', 'Record', 'RecordSnapshot']


@dataclass(frozen=True, slots=True, kw_only=True)
class Record:
    """A record of a build, with the payload that its source supplied."""

    key: str
    source: str
    release: str
    payload: dict[str, object]


@dataclass(frozen=True, slots=True, kw_only=True)
class Hit:
    """A record on a page. ``matched_on`` is the kind of its best text, and the two scores are those of this text."""

    record: Record
    rank: int
    score: float
    lexical: float
    vector: float
    matched_on: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Page:
    """``total`` counts all records that match. ``window`` is how many of them can be paged, or None for all."""

    hits: tuple[Hit, ...]
    total: int
    window: int | None
    manifest: Manifest


@dataclass(frozen=True, slots=True, kw_only=True)
class RecordSnapshot:
    """A record, or None if the build does not hold it, and the build that was read."""

    manifest: Manifest
    record: Record | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Readiness:
    """The build that serves, and the modes in which this index can search it."""

    manifest: Manifest
    modes: tuple[Mode, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Activation:
    """The active build, and superseded builds whose rows could not be deleted yet; the next activation tries again."""

    manifest: Manifest
    pending: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class BuildStatus:
    """A build in the list.

    ``activation`` is the number of its last activation. ``reports`` are its latest evaluations by ranking, and
    ``evidence`` the ones that it passed and that admit it since its activation. ``admitted``
    says whether this index may serve it with its ranking. ``abandoned`` is known only for a build that is building, and
    only in some stores: whether its builder is dead.
    """

    manifest: Manifest
    state: BuildState
    active: bool
    activation: int | None
    withdrawn: bool
    admitted: bool
    reports: Mapping[str, Report]
    evidence: Mapping[str, Report]
    abandoned: bool | None
