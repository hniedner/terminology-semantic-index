"""Failures of local storage, build selection and retrieval."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import override

if TYPE_CHECKING:
    from pathlib import Path

__all__ = [
    'IndexBuildError',
    'IndexCapabilityError',
    'IndexCompatibilityError',
    'IndexCursorError',
    'IndexEvaluationError',
    'IndexIdentityError',
    'IndexModelRevisionError',
    'IndexReleaseError',
    'IndexStateError',
    'IndexStorageError',
    'NoActiveIndexError',
]


class IndexCompatibilityError(RuntimeError):
    """A schema, release or embedding space is incompatible."""


class IndexIdentityError(IndexCompatibilityError):
    """A serving snapshot or its records have an incompatible identity."""


class IndexModelRevisionError(IndexCompatibilityError):
    """The serving model is not the revision the build was embedded with."""


class IndexBuildError(RuntimeError):
    """Invalid build input: a caller bug, not a recoverable storage failure."""


class IndexEvaluationError(IndexBuildError):
    """An operator build violates evaluation or sample-isolation policy."""


class IndexStateError(IndexBuildError):
    """An unavailable build or a concurrent activation."""


class NoActiveIndexError(RuntimeError):
    """No active search build exists."""


class IndexStorageError(RuntimeError):
    """The database file cannot be opened, read or written."""

    public_message: str = 'Index storage is unavailable.'

    def __init__(self, message: str, *, index_file: Path | None = None) -> None:
        super().__init__(message)
        # The connection that raises it names the opened file, where the code that found the damage does not know it.
        self.index_file: Path | None = index_file

    @override
    def __str__(self) -> str:
        message = super().__str__()
        return message if self.index_file is None else f'{message} ({self.index_file})'


class IndexCapabilityError(RuntimeError):
    """The installed index cannot serve the requested operation."""

    def __init__(self, message: str, **details: object) -> None:
        super().__init__(message)
        self.details: dict[str, object] = details


class IndexReleaseError(RuntimeError):
    """The index does not hold the requested release. Several sources are named by a mapping to their versions."""

    def __init__(self, requested: str | dict[str, str], served: str | dict[str, str]) -> None:
        super().__init__('The index holds another release. Rebuild it for the requested release.')
        self.details: dict[str, object] = {
            'requested': requested,
            'served': [served] if isinstance(served, str) else served,
            'source': 'index',
        }


class IndexCursorError(RuntimeError):
    """The build that a page belongs to is no longer served. Several sources are named as in IndexReleaseError."""

    def __init__(
        self, requested: str | dict[str, str], served: str | dict[str, str], *, build_id: str | None = None
    ) -> None:
        super().__init__('The active index build changed. Restart the search against the active build.')
        self.details: dict[str, object] = {'requested': requested, 'served': served}
        if build_id is not None:
            self.details['build_id'] = build_id
