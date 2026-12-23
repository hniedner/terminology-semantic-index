"""What only a source knows about its records: the store's file name, identity keys and indexed fields."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Literal
from typing import TypeGuard

if TYPE_CHECKING:
    from .ingest import SourceRecord

__all__ = ['IdentityPath', 'Projection', 'SourceProfile']

type _Identity = Literal['source', 'version']
type IdentityPath = tuple[tuple[str, ...], _Identity]
type Projection = Callable[[Mapping[str, object]], SourceRecord]


_IDENTITIES = ('source', 'version')
_PAIR = 2


@dataclass(frozen=True, slots=True)
class SourceProfile:
    """The policy of one source, passed to every ``LocalIndex`` that opens its store.

    ``identity_paths`` name payload keys, from the top level down, that must equal the build's source or version
    wherever a record holds them; a record may omit them. ``project`` turns a stored payload into the fields and status
    to index. Only a store from before schema 6 needs it: to be migrated, and to rebuild its builds marked
    ``needs_rebuild``.
    """

    file_name: str
    identity_paths: tuple[IdentityPath, ...] = ()
    project: Projection | None = None

    def __post_init__(self) -> None:
        if not _is_plain_name(self.file_name):
            raise ValueError('A source profile needs a plain file name, without a directory')
        if not _are_identity_paths(self.identity_paths):
            raise ValueError(
                'Identity paths must be pairs of a tuple of keys and "source" or "version"; '
                'a key is nonempty printable ASCII text without quotation marks or backslashes'
            )


def _is_plain_name(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value not in {'.', '..'} and not set(value) & set('/\\\0')


def _are_identity_paths(value: object) -> bool:
    return _is_tuple(value) and all(_is_identity_path(entry) for entry in value)


def _is_identity_path(value: object) -> bool:
    if not _is_tuple(value) or len(value) != _PAIR:
        return False
    keys, identity = value
    return identity in _IDENTITIES and _is_path(keys)


def _is_path(value: object) -> bool:
    return _is_tuple(value) and bool(value) and all(_is_key(key) for key in value)


def _is_tuple(value: object) -> TypeGuard[tuple[object, ...]]:
    return isinstance(value, tuple)


def _is_key(value: object) -> bool:
    # Stored JSON escapes every other character, and older SQLite releases compare a path with the escaped key as it is
    # written. They would miss the key and skip its check.
    return (
        isinstance(value, str)
        and bool(value)
        and value.isascii()
        and value.isprintable()
        and not set(value) & set('"\\')
    )
