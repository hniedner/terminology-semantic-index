"""Which failures of SQLite are failures of the store, and what they say."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Generator
from contextlib import contextmanager
import sqlite3
import time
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

# In seconds, before an action is repeated.
_PAUSES = (0.01, 0.02, 0.05, 0.1)

# The oldest version the whole test suite passed on.
_MINIMUM_SQLITE = (3, 37, 2)


def require_sqlite() -> None:
    if sqlite3.sqlite_version_info < _MINIMUM_SQLITE:
        needed = '.'.join(map(str, _MINIMUM_SQLITE))
        raise IndexCapabilityError(
            f'The index needs SQLite {needed} or later; this Python uses {sqlite3.sqlite_version}'
        )


def wal_reset_bug() -> str | None:
    """The versions stand at https://sqlite.org/wal.html#the_wal_reset_bug. All that this package takes have WAL."""
    found = sqlite3.sqlite_version_info
    is_repaired = found >= (3, 51, 3) or (3, 50, 7) <= found < (3, 51) or (3, 44, 6) <= found < (3, 45)
    if is_repaired:
        return None
    return (
        f'SQLite {sqlite3.sqlite_version} has the WAL-reset bug: two connections that write at the same instant can '
        'damage the file. Use SQLite 3.51.3 or later, or build in one process and one thread and serve a published copy'
    )


# What SQLite says without a code of its own when its header or its schema is damaged: a table, an index, a column or a
# part of a full-text table that the store created is gone or has another name. Other failures of a statement are bugs.
# A wrong name in the SQL of this package would look like damage here too; the message and the cause show it. Not in the
# list is `no such function`: a SQLite can be built without the functions for JSON, and the store is whole.
_DAMAGED = (
    'integer overflow',  # of a sum of stored numbers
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
_NO_ROOM = ': no room for the -shm file, so the disk is probably full'
_UNDECODABLE = 'The store holds text that is not valid UTF-8'


def _result_code(error: sqlite3.Error | UnicodeDecodeError) -> int:
    """The primary result code, which is the low byte; the rest names the sub-case.

    An error of the module itself has none, such as a value it cannot bind or a text it cannot decode.
    """
    return (getattr(error, 'sqlite_errorcode', None) or 0) & 0xFF


def _kind(error: sqlite3.Error | UnicodeDecodeError) -> type[IndexStorageError]:
    return StoreLockedError if _result_code(error) in _LOCKED else IndexStorageError


def _more(error: sqlite3.Error | UnicodeDecodeError) -> str:
    """What only the whole result code tells."""
    return _NO_ROOM if getattr(error, 'sqlite_errorcode', None) == sqlite3.SQLITE_IOERR_SHMSIZE else ''


def _storage_failure(error: sqlite3.Error | UnicodeDecodeError) -> str | None:
    """What an error says about the store, or nothing if it is a bug."""
    message = str(error)
    if _result_code(error) in _STORAGE_ERROR_CODES:
        return message + _more(error)
    # The second one is of Python, which cannot decode a message of SQLite that quotes a damaged name.
    if message.startswith(('Could not decode to UTF-8', "'utf-8' codec can't decode")):
        return _UNDECODABLE
    return message if message.startswith(_DAMAGED) else None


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
        _raise_store_failure(error, path)
        raise


def _raise_store_failure(error: sqlite3.Error | UnicodeDecodeError, path: Path) -> None:
    """Raise what the error says about the store. Return if it says nothing, which is a bug."""
    if isinstance(error, sqlite3.Error) and str(error) == _NO_FULL_TEXT:
        raise IndexCapabilityError('SQLite needs the FTS5 full-text search module', location=str(path)) from error
    message = _storage_failure(error)
    if message is not None:
        raise _kind(error)(message, location=str(path)) from _cause(error, message)


def repeated[Result](action: Callable[[], Result]) -> Result:
    """The result of an action that can be done again, also if SQLite finds its log cut off for some milliseconds.

    That happens while several processes open and close the file without a pause.
    """
    for pause in _PAUSES:
        try:
            return action()
        except (sqlite3.OperationalError, IndexStorageError) as error:
            if not _is_cut_off(error):
                raise
        time.sleep(pause)
    return action()


def _is_cut_off(error: Exception) -> bool:
    failure = error.__cause__ if isinstance(error, IndexStorageError) else error
    return isinstance(failure, sqlite3.Error) and failure.sqlite_errorcode == sqlite3.SQLITE_IOERR_SHORT_READ
