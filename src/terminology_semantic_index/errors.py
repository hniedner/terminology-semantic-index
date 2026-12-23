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
    'IndexQueryError',
    'IndexReleaseError',
    'IndexStateError',
    'IndexStorageError',
    'NoActiveIndexError',
    'SemanticIndexError',
]


class SemanticIndexError(RuntimeError):
    """Any failure of the index. ``code`` never changes for a cause, and ``details`` are plain data for JSON.

    A more precise ``code`` can be given for one error, such as ``switched_off`` by an application that has no index.
    """

    code: str = 'index_failure'

    def __init__(self, message: str, *, code: str | None = None, **details: object) -> None:
        super().__init__(message)
        self.code = self.code if code is None else code
        self.details: dict[str, object] = details

    @override
    def __reduce__(self) -> tuple[object, ...]:
        """For another process. The arguments of a class are not those of its message, so nothing is built again."""
        return _received, (type(self), self.args, self.__dict__)


def _received[Error: SemanticIndexError](
    kind: type[Error], arguments: tuple[object, ...], state: dict[str, object]
) -> Error:
    error = kind.__new__(kind, *arguments)
    error.__dict__.update(state)
    return error


class IndexQueryError(SemanticIndexError, ValueError):  # pyright: ignore[reportUnsafeMultipleInheritance]
    """A search that cannot be answered as it is asked, such as one with an undeclared attribute."""

    code: str = 'invalid_query'


class IndexCompatibilityError(SemanticIndexError):
    """A schema, release or embedding space is incompatible."""

    code: str = 'incompatible'


class IndexIdentityError(IndexCompatibilityError):
    """A serving snapshot or its records have an incompatible identity."""

    code: str = 'identity_mismatch'


class IndexModelRevisionError(IndexCompatibilityError):
    """The serving model is not the revision the build was embedded with."""

    code: str = 'model_revision_mismatch'


class IndexBuildError(SemanticIndexError):
    """Invalid build input: a caller bug, not a recoverable storage failure."""

    code: str = 'invalid_build'


class IndexEvaluationError(IndexBuildError):
    """An operator build violates evaluation or sample-isolation policy."""

    code: str = 'evaluation_required'


class IndexStateError(IndexBuildError):
    """An unavailable build or a concurrent activation."""

    code: str = 'build_state'


class NoActiveIndexError(SemanticIndexError):
    """No active search build exists."""

    code: str = 'no_active_build'


class IndexStorageError(SemanticIndexError):
    """The database file cannot be opened, read or written."""

    code: str = 'storage'

    public_message: str = 'Index storage is unavailable.'

    def __init__(self, message: str, *, index_file: Path | None = None) -> None:
        super().__init__(message)
        # The connection that raises it names the opened file, where the code that found the damage does not know it.
        self.index_file: Path | None = index_file

    @override
    def __str__(self) -> str:
        message = super().__str__()
        return message if self.index_file is None else f'{message} ({self.index_file})'


class IndexCapabilityError(SemanticIndexError):
    """The installed index cannot serve the requested operation."""

    code: str = 'missing_capability'


class IndexReleaseError(SemanticIndexError):
    """The index does not hold the requested release. Several sources are named by a mapping to their versions."""

    code: str = 'other_release'

    def __init__(self, requested: str | dict[str, str], served: str | dict[str, str]) -> None:
        super().__init__('The index holds another release. Rebuild it for the requested release.')
        self.details: dict[str, object] = {
            'requested': requested,
            'served': [served] if isinstance(served, str) else served,
            'source': 'index',
        }


class IndexCursorError(SemanticIndexError):
    """The build that a page belongs to is no longer served. Several sources are named as in IndexReleaseError."""

    code: str = 'build_replaced'

    def __init__(
        self, requested: str | dict[str, str], served: str | dict[str, str], *, build_id: str | None = None
    ) -> None:
        super().__init__('The active index build changed. Restart the search against the active build.')
        self.details: dict[str, object] = {'requested': requested, 'served': served}
        if build_id is not None:
            self.details['build_id'] = build_id
