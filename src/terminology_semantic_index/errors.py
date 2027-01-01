"""Failures of local storage, build selection and retrieval."""

from __future__ import annotations

from contextlib import contextmanager
from reprlib import Repr
from typing import TYPE_CHECKING
from typing import override

if TYPE_CHECKING:
    from collections.abc import Generator

__all__ = [
    'ConfigurationError',
    'EvaluationSetError',
    'IndexBuildError',
    'IndexCapabilityError',
    'IndexCompatibilityError',
    'IndexCursorError',
    'IndexEvaluationError',
    'IndexModelRevisionError',
    'IndexQueryError',
    'IndexReleaseError',
    'IndexStateError',
    'IndexStorageError',
    'NoActiveIndexError',
    'SemanticIndexError',
    'StoreLockedError',
    'StoreRoleError',
    'StoreTimeoutError',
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


class EvaluationSetError(SemanticIndexError, ValueError):  # pyright: ignore[reportUnsafeMultipleInheritance]
    """The file of an evaluation set is not complete and correct."""

    code: str = 'invalid_evaluation_set'


class ConfigurationError(SemanticIndexError, ValueError):  # pyright: ignore[reportUnsafeMultipleInheritance]
    """A TOML file of the operator is not complete and correct, or lacks what a step needs."""

    code: str = 'invalid_configuration'


class IndexCompatibilityError(SemanticIndexError):
    """A schema, release or embedding space is incompatible."""

    code: str = 'incompatible'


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
    """The store cannot be opened, read or written, or it is damaged."""

    code: str = 'storage'

    public_message: str = 'Index storage is unavailable.'

    def __init__(self, message: str, *, location: str | None = None, code: str | None = None) -> None:
        super().__init__(message, code=code)
        # The connection that raises it names the opened file, where the code that found the damage does not know it.
        self.location: str | None = location

    @override
    def __str__(self) -> str:
        message = super().__str__()
        return message if self.location is None else f'{message} ({self.location})'


_SHORT = Repr(maxstring=200)


def shown(name: object) -> str:
    """A key or a name for a message, with at most 200 characters of its begin and its end.

    A wrong one can be a whole document, and keys often begin alike.
    """
    if isinstance(name, str):
        return _SHORT.repr(str.__str__(name))
    return str(name) if isinstance(name, int) else f'of the type {type(name).__name__}'


@contextmanager
def located(location: str) -> Generator[None]:
    """Names the store in every storage error from inside that names none yet."""
    try:
        yield
    except IndexStorageError as error:
        error.location = error.location or location
        raise


class StoreLockedError(IndexStorageError):
    """Another connection locks the store. The same call can succeed when the lock is gone."""

    code: str = 'store_locked'


class StoreTimeoutError(IndexStorageError):
    """The store was stopped before its end, by a time limit or by a person.

    A search changed nothing, so it can be asked once more after a pause, and not in a loop: the server can still be at
    work on it. After a step that writes nobody knows whether it was done, so look at the builds first.
    """

    code: str = 'store_timeout'


class StoreRoleError(IndexStorageError):
    """The database does not work with the rights of the role that the store was given, so nothing was asked of it."""

    code: str = 'store_role'


class IndexCapabilityError(SemanticIndexError):
    """The installed index cannot serve the requested operation."""

    code: str = 'missing_capability'


class IndexReleaseError(SemanticIndexError):
    """The index does not hold the requested release. Both are given as the versions of the sources."""

    code: str = 'other_release'

    def __init__(
        self,
        requested: dict[str, str],
        served: dict[str, str],
        *,
        build_id: str | None = None,
        pinned: dict[str, str] | None = None,
    ) -> None:
        if build_id is not None:
            super().__init__(
                'The pinned build holds another release. To page, start again without the pinned build ID.',
                requested=requested,
                served=served,
                build_id=build_id,
                pinned=pinned,
            )
            return
        super().__init__(
            'The index holds another release. Rebuild it for the requested release.', requested=requested, served=served
        )


class IndexCursorError(SemanticIndexError):
    """The pinned build is not served. Sources are named as in IndexReleaseError."""

    code: str = 'build_replaced'

    def __init__(self, requested: dict[str, str], served: dict[str, str], *, build_id: str) -> None:
        super().__init__(
            'The pinned build is not served: it was removed, was never activated, or never existed. To page, start '
            'again without the pin. To repeat an earlier result, this build is needed.',
            requested=requested,
            served=served,
            build_id=build_id,
        )
