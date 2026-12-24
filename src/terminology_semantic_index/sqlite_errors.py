"""Which failures of SQLite are failures of the store, and what they say."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
import sqlite3
from typing import TYPE_CHECKING

from .errors import IndexCapabilityError
from .errors import IndexStorageError
from .errors import StoreLockedError

if TYPE_CHECKING:
    from pathlib import Path

# SQLite result codes of the database file itself. Other codes (SQL usage, constraints) are bugs, except a missing
# table: the engine creates every table it reads, so only damage removes one.
# PROTOCOL means that a lock in the shared memory of the log was not to be had for seconds.
_LOCKED = frozenset({sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_PROTOCOL})
_STORAGE_ERROR_CODES = _LOCKED | frozenset(
    {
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


def require_sqlite() -> None:
    if sqlite3.sqlite_version_info < _MINIMUM_SQLITE:
        needed = '.'.join(map(str, _MINIMUM_SQLITE))
        raise IndexCapabilityError(
            f'The index needs SQLite {needed} or later; this Python uses {sqlite3.sqlite_version}'
        )


# What SQLite says without a code of its own when a table or an index that the store created is gone, or part of a
# full-text table, or when the header names a format that no version of SQLite writes.
_DAMAGED = (
    'no such table: ',
    'no such index: ',
    'vtable constructor failed: ',
    'invalid fts5 file format',
    'unsupported file format',
)
UNDECODABLE = 'The store holds text that is not valid UTF-8'


def _result_code(error: sqlite3.Error) -> int:
    """The primary result code, which is the low byte; the rest names the sub-case.

    An error of the module itself has none, such as a value it cannot bind or a text it cannot decode.
    """
    return (getattr(error, 'sqlite_errorcode', None) or 0) & 0xFF


def _kind(error: sqlite3.Error) -> type[IndexStorageError]:
    return StoreLockedError if _result_code(error) in _LOCKED else IndexStorageError


def _storage_failure(error: sqlite3.Error) -> str | None:
    """What a database error says about the store, or nothing if it is a bug."""
    message = str(error)
    if _result_code(error) in _STORAGE_ERROR_CODES:
        return message
    if message.startswith('Could not decode to UTF-8'):
        return UNDECODABLE
    return message if message.startswith(_DAMAGED) else None


def _cause(error: sqlite3.Error, message: str) -> sqlite3.Error | None:
    """The original error, unless it quotes stored text, which would then be in every traceback."""
    return None if message is UNDECODABLE else error


@contextmanager
def storage_errors(path: Path) -> Generator[None]:
    """Raise a failure of the store as IndexStorageError, with the file that is open."""
    try:
        yield
    except IndexStorageError as error:
        error.location = error.location or str(path)
        raise
    except sqlite3.Error as error:
        message = _storage_failure(error)
        if message is None:
            raise
        raise _kind(error)(message, location=str(path)) from _cause(error, message)
