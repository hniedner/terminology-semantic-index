"""Which failures of SQLite are failures of the store, and what they say."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
import sqlite3
from typing import TYPE_CHECKING

from .errors import IndexCapabilityError
from .errors import IndexStorageError
from .storage import is_from_caller

if TYPE_CHECKING:
    from pathlib import Path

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


def require_sqlite() -> None:
    if sqlite3.sqlite_version_info < _MINIMUM_SQLITE:
        needed = '.'.join(map(str, _MINIMUM_SQLITE))
        raise IndexCapabilityError(
            f'The index needs SQLite {needed} or later; this Python uses {sqlite3.sqlite_version}'
        )


# What SQLite says when a table or an index that the store created is gone, or part of a full-text table.
_LOST = ('no such table: ', 'no such index: ', 'vtable constructor failed: ', 'invalid fts5 file format')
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
    return message if message.startswith(_LOST) else None


def _cause(error: sqlite3.Error, message: str) -> sqlite3.Error | None:
    """The original error, unless it quotes stored text, which would then be in every traceback."""
    return None if message is _UNDECODABLE else error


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
        raise IndexStorageError(message, location=str(path)) from _cause(error, message)
