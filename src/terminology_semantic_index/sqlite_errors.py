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


# What SQLite says without a code of its own when its header or its schema is damaged: a table, an index, a column or a
# part of a full-text table that the store created is gone or has another name. Other failures of a statement are bugs.
# A wrong name in the SQL of this package would look like damage here too; the message and the cause show it. Not in the
# list is `no such function`: a SQLite can be built without the functions for JSON, and the store is whole.
_DAMAGED = (
    'invalid fts5 file format',
    'no such column: ',
    'no such index: ',
    'no such module: ',
    'no such table: ',
    'no such tokenizer: ',
    'parse error in ',
    'table ',
    'unknown tokenizer: ',
    'unrecognized column option: ',
    'unrecognized option: ',
    'unsupported file format',
    'vtable constructor failed: ',
)
_NO_FULL_TEXT = 'no such module: fts5'  # this SQLite was built without it, and the store is whole
_UNDECODABLE = 'The store holds text that is not valid UTF-8'


def _result_code(error: sqlite3.Error | UnicodeDecodeError) -> int:
    """The primary result code, which is the low byte; the rest names the sub-case.

    An error of the module itself has none, such as a value it cannot bind or a text it cannot decode.
    """
    return (getattr(error, 'sqlite_errorcode', None) or 0) & 0xFF


def _kind(error: sqlite3.Error | UnicodeDecodeError) -> type[IndexStorageError]:
    return StoreLockedError if _result_code(error) in _LOCKED else IndexStorageError


def _storage_failure(error: sqlite3.Error | UnicodeDecodeError) -> str | None:
    """What an error says about the store, or nothing if it is a bug."""
    message = str(error)
    if _result_code(error) in _STORAGE_ERROR_CODES:
        return message
    # The second one is of Python, which cannot decode a message of SQLite that quotes a damaged name.
    if message.startswith(('Could not decode to UTF-8', "'utf-8' codec can't decode")):
        return _UNDECODABLE
    return message if message.startswith(_DAMAGED) and message != _NO_FULL_TEXT else None


def _cause(error: sqlite3.Error | UnicodeDecodeError, message: str) -> Exception | None:
    """The original error, unless it quotes stored text, which would then be in every traceback."""
    return None if message is _UNDECODABLE else error


@contextmanager
def storage_errors(path: Path) -> Generator[None]:
    """Raise a failure of the store as IndexStorageError, with the file that is open.

    No code of an application may run inside: its UnicodeDecodeError would be taken for damage.
    """
    try:
        yield
    except IndexStorageError as error:
        error.location = error.location or str(path)
        raise
    except (sqlite3.Error, UnicodeDecodeError) as error:
        message = _storage_failure(error)
        if message is None:
            raise
        raise _kind(error)(message, location=str(path)) from _cause(error, message)
