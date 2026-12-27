"""Transactions on a connection that the caller supplies, and which failures of its driver are failures of the store."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Mapping
from contextlib import AbstractContextManager
from contextlib import contextmanager
from contextlib import suppress
from inspect import iscoroutinefunction
import sys
from typing import TYPE_CHECKING
from typing import Protocol
from typing import cast
from typing import override

from .errors import IndexCapabilityError
from .errors import IndexStorageError
from .errors import StoreLockedError
from .errors import StoreTimeoutError
from .errors import located

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import TracebackType
    from typing import LiteralString

__all__ = ['READ', 'WRITE', 'Connect', 'Connection', 'Cursor', 'Statements', 'settle', 'transaction']

# Both are stated, because a database or a role can have other defaults. A writer that waited for another one must see
# what that one did, which a stricter isolation refuses with an error of its own.
READ = 'SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY'
WRITE = 'SET TRANSACTION ISOLATION LEVEL READ COMMITTED READ WRITE'

# A statement from which a policy could hide a row then fails, instead of an answer that lacks the row without a sign.
_EVERY_ROW = 'SET LOCAL row_security = off'

# Every setting on which the meaning of a statement or the answer to it depends, until the end of the transaction. A
# database, a role or the client can bring along another value of each. In this order: NULL in an array is no text, and
# `= NULL` is never true; a backslash in a text is one; an index gives all rows and not a sample; one plan is not kept
# for all values, because it would not know how many records pass a filter; numbers have all digits; and binary data
# has the form that every driver reads. The last column says where names are looked up.
_SETTLED = (
    "SELECT pg_catalog.set_config('array_nulls', 'on', true) AS nulls, "
    "pg_catalog.set_config('transform_null_equals', 'off', true) AS equals, "
    "pg_catalog.set_config('standard_conforming_strings', 'on', true) AS strings, "
    "pg_catalog.set_config('gin_fuzzy_search_limit', '0', true) AS rows, "
    "pg_catalog.set_config('plan_cache_mode', 'force_custom_plan', true) AS plans, "
    "pg_catalog.set_config('extra_float_digits', '1', true) AS digits, "
    "pg_catalog.set_config('bytea_output', 'hex', true) AS bytes, "
    "pg_catalog.array_to_string(pg_catalog.current_schemas(true), ' ') AS path"
)

# The second one is an old name, which the server repeats as it was set.
_UTF8 = (('UTF8',), ('UNICODE',))

# A tuple or a list, depending on the driver.
type Row = Sequence[object]


class Cursor(Protocol):
    """What the store uses of a DB-API cursor. Parameters are written ``%s``."""

    @property
    def rowcount(self) -> int: ...
    # A client can ask for a literal statement, so that nobody puts data into one. `Statements` keeps that promise.
    def execute(self, query: LiteralString, _values: Sequence[object], /) -> object: ...
    def fetchone(self) -> Row | None: ...
    def fetchall(self) -> Sequence[Row]: ...


class Connection(Protocol):
    """What the store uses of a DB-API connection."""

    def cursor(self) -> Cursor: ...
    def commit(self) -> object: ...
    def rollback(self) -> object: ...
    def close(self) -> object: ...


type Connect = Callable[[], Connection]


def _parameter(value: object) -> object:
    """An array as PostgreSQL writes it. Not left to the driver: pg8000 does not quote ``null``, which is then NULL."""
    if not isinstance(value, list):
        return value
    return f'{{{",".join(map(_element, cast("list[object]", value)))}}}'


def _element(value: object) -> str:
    if value is None:
        return 'NULL'
    quoted = str(value).replace('\\', '\\\\').replace('"', '\\"')
    return f'"{quoted}"'


# No such type, and no such function. A schema without the right to use it counts as not there.
_UNKNOWN = frozenset({'42704', '42883'})
# A lock that was not given in time, and a deadlock.
_LOCKED = frozenset({'55P03', '40P01'})
# A statement that a time limit or a person ended, and the limits of a transaction, of a pause in it and of a session.
_STOPPED = frozenset({'57014', '25P04', '25P03', '57P05'})
# The errors without such a state: of Python and SQLAlchemy, of psycopg, and of psycopg_pool.
_LATE = frozenset({'TimeoutError', 'ConnectionTimeout', 'PoolTimeout'})
_ADVICE = (
    '. The index needs every row, so no policy may apply to its role: remove the policy from the tables of the index, '
    'or give the role BYPASSRLS. Who may see what belongs in a filter of your service'
)
# How psycopg and psycopg2 number an open and a failed transaction.
_UNFINISHED = (2, 3)


class Statements:
    """Runs statements in one transaction. In a statement, ``{name}`` stands for one of the names given here."""

    def __init__(self, cursor: Cursor, names: dict[str, str]) -> None:
        self._cursor: Cursor = cursor
        self._names: dict[str, str] = names

    def run(self, statement: str, *values: object) -> Cursor:
        # The names are the only text put into a statement, and the store makes them from validated parts.
        query = cast('LiteralString', statement.format_map(self._names))
        _ = self._cursor.execute(query, list(map(_parameter, values)))
        return self._cursor

    def row(self, statement: str, *values: object) -> tuple[object, ...] | None:
        found = self.run(statement, *values).fetchone()
        _require_sequence(found)
        return None if found is None else tuple(found)

    def rows(self, statement: str, *values: object) -> Sequence[Row]:
        found = self.run(statement, *values).fetchall()
        _require_sequence(next(iter(found), None))
        return found


def _require_sequence(row: object) -> None:
    """Refuse the rows of a driver that is set to mappings, or to the first value of each row alone."""
    if row is not None and (isinstance(row, Mapping | str | bytes) or not hasattr(row, '__getitem__')):
        raise IndexStorageError('The connection must give rows as sequences, and not as mappings or single values')


def is_unknown_name(error: IndexStorageError) -> bool:
    """Whether the database did not know a type or a function of a statement."""
    return error.__context__ is not None and _state(error.__context__) in _UNKNOWN


def is_from_driver(error: BaseException) -> bool:
    """Whether a DB-API driver reports a failure. Its classes have these names in every driver."""
    return any(base.__name__ in {'DatabaseError', 'InterfaceError'} or _is_base(base) for base in type(error).__mro__)


def _is_failure(error: BaseException) -> bool:
    """Whether the driver reports a failure, or the network does. pg8000 gives that error as it is while it connects.

    An error about a file is one of the function that connects, such as one that reads a password.
    """
    names_file = isinstance(error, FileNotFoundError) or getattr(error, 'filename', None) is not None
    return is_from_driver(error) or ((isinstance(error, OSError) or _is_late(error)) and not names_file)


def _is_base(kind: type) -> bool:
    """Whether this is the class ``Error`` of a driver, from which psycopg2 derives the error of its pool directly.

    Other modules have an ``Error`` as well, such as ``binascii``, but no ``DatabaseError`` beside it.
    """
    return kind.__name__ == 'Error' and hasattr(sys.modules.get(kind.__module__), 'DatabaseError')


def _state(error: BaseException) -> object:
    """The SQLSTATE, which psycopg, psycopg2 and pg8000 keep in three places."""
    match cast('tuple[object, ...]', error.args):
        case ({'C': str(state)}, *_):
            return state
        case _:
            return cast('object', getattr(error, 'sqlstate', None) or getattr(error, 'pgcode', None))


def _is_late(error: BaseException | None) -> bool:
    return any(base.__name__ in _LATE for base in type(error).__mro__)


def _is_stopped(error: BaseException) -> bool:
    """Whether a time limit or a person ended it. The limits of pg8000 show only in the cause of its error."""
    return (
        isinstance(error, StoreTimeoutError)
        or _state(error) in _STOPPED
        or _is_late(error)
        or _is_late(error.__cause__)
    )


def _meaning(error: BaseException) -> type[IndexStorageError]:
    if isinstance(error, StoreLockedError) or _state(error) in _LOCKED:
        return StoreLockedError
    if _is_stopped(error):
        return StoreTimeoutError
    return IndexStorageError


def storage_error_of(error: BaseException) -> type[IndexStorageError] | None:
    """What an error means for a store that asked for a connection, or None if it is no error of a store."""
    if not (isinstance(error, IndexStorageError) or _is_failure(error)):
        return None
    return _meaning(error)


def _reason(error: BaseException) -> str:
    """The first line of what the database says. The others can quote the statement and the stored text.

    What the network says is not told: a tunnel or a pool can put an address with a password into it.
    """
    if not is_from_driver(error):
        return ''
    match cast('tuple[object, ...]', error.args):
        case ({'M': str(message)}, *_):  # pg8000 gives each part by its letter
            said = message
        case _:
            said = str(error)
    first, _, _ = said.partition('\n')
    return f' - {first}{_ADVICE if "row-level security" in first else ""}'


class _StorageErrors(AbstractContextManager[None]):
    """Raises an error of the driver as ``IndexStorageError`` and lets every other one pass."""

    def __init__(self, what: str, *, quoted: bool) -> None:
        self._what: str = what
        self._quoted: bool = quoted

    @override
    def __exit__(
        self, _kind: type[BaseException] | None, error: BaseException | None, _trace: TracebackType | None
    ) -> None:
        if error is None or not _is_failure(error):
            return
        reason = _reason(error) if self._quoted else ''
        what = 'The database stopped the work before its end' if _state(error) in _STOPPED else self._what
        # Not the cause, which would show the same in every traceback. The context keeps it, for ``is_unknown_name``.
        raise _meaning(error)(f'{what}: {type(error).__name__}{reason}') from None


def settle(run: Statements) -> None:
    """Before the first statement on the data. For a read after its locks, because this query takes the snapshot."""
    *_, path = cast('Sequence[str]', run.row(_SETTLED))
    first = next(name for name in path.split(' ') if not name.startswith('pg_temp'))
    if first != 'pg_catalog':
        raise IndexCapabilityError(
            f'The search path of the connection has the schema {first} before pg_catalog, so a function or an operator '
            'there could replace one of the server. Leave pg_catalog out of the path, and PostgreSQL searches it first'
        )


def _require_utf8(run: Statements) -> None:
    """Refuse a connection whose text cannot hold every character, which would fail only at the first query with one.

    With ``SHOW``, because the first query of a transaction takes its snapshot, and a read locks its tables before that.
    A database of another encoding is refused as what it is when the collection is created. psycopg gives every text as
    bytes if the connection has the encoding ``SQL_ASCII``.
    """
    if run.row('SHOW client_encoding') not in _UTF8 and run.row('SHOW server_encoding') in {('UTF8',), (b'UTF8',)}:
        raise IndexStorageError('The connection must send text as UTF8, so set its client_encoding to that')


def _require_usable(connection: Connection) -> None:
    if all(_is_plain(getattr(connection, name, None)) for name in ('cursor', 'commit', 'rollback', 'close')):
        return
    if _is_plain(getattr(connection, 'close', None)):  # such as that of SQLAlchemy, which a pool waits for
        with suppress(Exception):  # which would hide what is wrong
            _ = connection.close()
    kind = type(connection)
    raise IndexStorageError(
        '`connect` must return a connection of the Python DB-API, such as of psycopg, psycopg2 or pg8000, and it '
        f'returned one of the type {kind.__module__}.{kind.__qualname__}. asyncpg and other asynchronous ones do not '
        'fit, and with SQLAlchemy it is `engine.raw_connection()`'
    )


def _is_plain(method: object) -> bool:
    """Whether a call does something, and not only promises to."""
    return callable(method) and not iscoroutinefunction(method)


def _of_driver(connection: Connection) -> object:
    """The one that SQLAlchemy lends hides the ``info`` of psycopg behind its own."""
    return cast('object', getattr(connection, 'driver_connection', None) or connection)


def _is_unfinished(connection: Connection) -> bool:
    """Whether the connection says that a transaction is open or failed. False if it does not show its state."""
    driven = _of_driver(connection)
    status = cast('object', getattr(getattr(driven, 'info', None), 'transaction_status', None))
    return status in _UNFINISHED or getattr(driven, '_in_transaction', None) is True  # the latter in pg8000


def _unfinished(connection: Connection) -> IndexStorageError:
    driven = _of_driver(connection)
    is_pooled = driven is not connection and hasattr(driven, '_in_transaction')
    return IndexStorageError(
        'The connection is in the middle of a transaction. The store would undo it, with every setting that was made '
        'there. So let `connect` commit it if it set something, or else roll back, before it returns the connection'
        + ('. With SQLAlchemy and pg8000, `pool_pre_ping=True` leaves a transaction open' if is_pooled else '')
    )


def _discard(connection: Connection) -> None:
    """Tell the pool of SQLAlchemy to forget the connection.

    It would undo an open transaction and lend it again: the settings are gone then, and it looks as if none was ever
    made. A lost connection of pg8000 it would lend again for ever, because a rollback there does not notice the loss.
    """
    forget = cast('Callable[[], object] | None', getattr(connection, 'invalidate', None))
    if forget is not None:
        _ = forget()


@contextmanager
def _given_back(connection: Connection) -> Generator[None]:
    """Close the connection at the end. That of psycopg does nothing if the connection is lost, so tell its pool."""
    try:
        yield
    finally:
        pool = cast('object', getattr(connection, '_pool', None))
        if getattr(connection, 'closed', False) and getattr(pool, 'close_returns', False):
            _ = cast('Callable[[object], object]', getattr(pool, 'putconn', None))(connection)
        else:
            _ = connection.close()


def _begin(connection: Connection, mode: str, names: dict[str, str]) -> Statements:
    try:
        # One that does not show its state can still be in the middle of a transaction, which has an old snapshot.
        _ = connection.rollback()
        statements = Statements(connection.cursor(), names)
        _ = statements.run(mode)  # with which some connections of a pool connect
        _ = statements.run(_EVERY_ROW)
        _require_utf8(statements)
    except Exception:
        _discard(connection)
        raise
    return statements


@contextmanager
def transaction(connect: Connect, mode: str, names: dict[str, str], location: str) -> Generator[Statements]:
    """One transaction on a connection of its own, which is closed at the end. Closing without a commit undoes it."""
    # A driver can quote the whole address in its message, with the password.
    connecting = _StorageErrors('No connection', quoted=False)
    with located(location), connecting:
        connection = connect()
        _require_usable(connection)
    beginning = _StorageErrors('The connection cannot begin a transaction', quoted=False)
    failed = _StorageErrors('The database failed', quoted=True)
    # Once more inside, so that an error of closing does not show that of a statement as it was.
    with located(location), failed, _given_back(connection), failed:
        with beginning:
            if getattr(connection, 'autocommit', False):
                raise IndexStorageError('The connection is in autocommit mode, and the store needs transactions')
            if _is_unfinished(connection):
                error = _unfinished(connection)  # before it is forgotten, which hides the driver
                _discard(connection)
                raise error
            statements = _begin(connection, mode, names)
        if mode == WRITE:
            settle(statements)
        yield statements
        _ = connection.commit()
