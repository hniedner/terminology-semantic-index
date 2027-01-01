"""Transactions on a connection that the caller supplies, and which failures of its driver are failures of the store."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Mapping
from contextlib import AbstractContextManager
from contextlib import contextmanager
from contextlib import suppress
from functools import partial
from inspect import iscoroutinefunction
from itertools import count
import sys
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import Protocol
from typing import cast
from typing import override
from weakref import ref

from .addresses import require_no_address
from .errors import IndexCapabilityError
from .errors import IndexStorageError
from .errors import SemanticIndexError
from .errors import StoreLockedError
from .errors import StoreRoleError
from .errors import StoreTimeoutError
from .errors import located
from .errors import shown
from .words import plain

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import TracebackType
    from typing import LiteralString

__all__ = [
    'READ',
    'WRITE',
    'Access',
    'Connect',
    'Connection',
    'Cursor',
    'Statements',
    'milliseconds',
    'role_name',
    'settle',
    'tell_the_first',
    'transaction',
    'without_space',
]

# Both are stated, because a database or a role can have other defaults. A writer that waited for another one must see
# what that one did, which a stricter isolation refuses with an error of its own.
READ = 'SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY'
WRITE = 'SET TRANSACTION ISOLATION LEVEL READ COMMITTED READ WRITE'
# Set first, so that one of the two changes something. The server refuses that inside of a savepoint, so a transaction
# of the store does not begin inside of another one that it cannot see, such as behind a wrapper that hides it.
_NEW = {
    READ: 'SET TRANSACTION ISOLATION LEVEL READ COMMITTED',
    WRITE: 'SET TRANSACTION ISOLATION LEVEL REPEATABLE READ',
}

# How each transaction begins, in one message, before any statement on the data. A statement from which a policy could
# hide a row then fails, instead of an answer that lacks the row without a sign. Outside of a transaction `SET LOCAL`
# has no effect and reports success, and SAVEPOINT fails: so it proves that the role was set, and that is looked at too.
# None of these takes the snapshot, as `SELECT current_user` would: a read locks its tables before that.
_SAVED = 'SAVEPOINT {begun}'
_BEGUN = ('SET LOCAL row_security = off', _SAVED, 'SET LOCAL ROLE {role}')
# How it ends. The savepoint has a name that no other call has now, so it is there only if this is still the same one.
_ENDED = 'RELEASE SAVEPOINT {begun}'
# The role is unknown, may not be taken on, or was dropped; and there is no transaction, or it belongs to another one.
_NOT_BEGUN = frozenset({'22023', '42501', '42704'})
_NO_TRANSACTION = frozenset({'25P01', '3B001', '25001'})
# Several statements in one message, from a driver that prepares every one. They are not sent one by one then: one of
# them alone could get into the transaction of another call on the same connection.
_PREPARED = '42601'
# The server cuts a longer name off, without an error.
_LONGEST_NAME = 63
# In seconds. The server counts in milliseconds.
_SHORTEST_LIMIT = 0.001
_LONGEST_LIMIT = 2_147_483.647

# Every setting on which the meaning of a statement or the answer to it depends, until the end of the transaction. A
# database, a role or the client can bring along another value of each. In this order: NULL in an array is no text, and
# `= NULL` is never true; a backslash in a text is one; an index gives all rows and not a sample; one plan is not kept
# for all values, because it would not know how many records pass a filter; numbers have all digits; and binary data
# has the form that every driver reads. The last columns are the role, the time limit in
# milliseconds, and where names are looked up.
# The first column makes the session know the type of the words of a text before it has parallel workers. After them,
# it would need 1 MB more of shared memory for that, also without workers, and a container can have none left. Now the
# first workers take this 1 MB, and what needs them is done once more without them.
_SETTLED = (
    "SELECT (SELECT pg_catalog.count(*) FROM pg_catalog.unnest(''::pg_catalog.tsvector)) AS known, "
    "pg_catalog.set_config('array_nulls', 'on', true) AS nulls, "
    "pg_catalog.set_config('transform_null_equals', 'off', true) AS equals, "
    "pg_catalog.set_config('standard_conforming_strings', 'on', true) AS strings, "
    "pg_catalog.set_config('gin_fuzzy_search_limit', '0', true) AS rows, "
    "pg_catalog.set_config('plan_cache_mode', 'force_custom_plan', true) AS plans, "
    "pg_catalog.set_config('extra_float_digits', '1', true) AS digits, "
    "pg_catalog.set_config('bytea_output', 'hex', true) AS bytes, "
    "pg_catalog.current_setting('role') AS role, "
    "(extract(epoch FROM pg_catalog.current_setting('statement_timeout')::interval) * 1000)::bigint::text AS limited, "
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


class Access(NamedTuple):
    """How a store comes to the database, and with which rights. ``limit`` is in milliseconds, for each statement."""

    connect: Connect
    role: str
    limit: int | None


def role_name(role: object) -> str:
    """The role as it was given, if the server would take it for this one."""
    if not isinstance(role, str) or role in {'', 'none'}:
        raise ValueError(
            '`role` must name the role of PostgreSQL with whose rights the store works. With one login it is this '
            'login. "none" is no name'
        )
    name = plain(role)
    require_no_address(name, '`role`')
    if not {'%', '\0'}.isdisjoint(name) or len(name.encode()) > _LONGEST_NAME:
        raise ValueError(f'`role` must have at most {_LONGEST_NAME} bytes, without a percent sign and a NUL character')
    return name


def milliseconds(statement_timeout: object) -> int | None:
    """A time limit in seconds as the server counts it. There, 0 would mean no limit."""
    if statement_timeout is None:
        return None
    if isinstance(statement_timeout, bool) or not isinstance(statement_timeout, int | float):
        raise ValueError('`statement_timeout` must be a number of seconds')
    if not _SHORTEST_LIMIT <= statement_timeout <= _LONGEST_LIMIT:
        raise ValueError(f'`statement_timeout` must be from {_SHORTEST_LIMIT} to {_LONGEST_LIMIT} seconds')
    return round(statement_timeout * 1000)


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
# No space left, on the disk or in the shared memory.
_NO_SPACE = '53100'
# A lock that was not given in time, and a deadlock.
_LOCKED = frozenset({'55P03', '40P01'})
# A statement that a time limit or a person ended, and the limits of a transaction, of a pause in it and of a session.
_STOPPED = frozenset({'57014', '25P04', '25P03', '57P05'})
# The errors without such a state: of Python and of several pools, of psycopg, and of psycopg_pool.
_LATE = frozenset({'TimeoutError', 'ConnectionTimeout', 'PoolTimeout'})
_ADVICE = (
    '. The index needs every row, so no policy may apply to its role: remove the policy from the tables of the index, '
    'or give the role BYPASSRLS. Who may see what belongs in a filter of your service'
)
# How psycopg and psycopg2 number an open and a failed transaction.
_UNFINISHED = (2, 3)


# The transactions of this process that are alive, by the number in the name of their savepoint. No two of them have the
# same, because they could share a connection that hides it. The lowest free one, and not a new one each time: that
# would fill the statistics of statements of PostgreSQL 15 and 16. Weak, as the connections in use below.
_NUMBERED: dict[int, ref[object]] = {}


def _reserve_savepoint_number(transaction: object) -> int:
    return next(number for number in count() if _try_reserve_number(number, transaction))


def _try_reserve_number(number: int, transaction: object) -> bool:
    # The reference comes to `pop` as what it gives if nothing is there. No interrupt can stop it halfway.
    used = ref(transaction, partial(_NUMBERED.pop, number))
    return _NUMBERED.setdefault(number, used) is used  # in one step, also without the global lock of Python


class Statements:
    """Runs statements in one transaction. In a statement, ``{name}`` stands for one of the names given here."""

    def __init__(self, cursor: Cursor, names: dict[str, str], access: Access) -> None:
        quoted = access.role.replace('"', '""')
        self._cursor: Cursor = cursor
        savepoint = f'tsi_{_reserve_savepoint_number(self)}'
        self._names: dict[str, str] = {**names, 'role': f'"{quoted}"', 'begun': savepoint}
        self._access: Access = access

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

    def begin(self, mode: str) -> None:
        """Set the role and the time limit, before any statement on the data."""
        limit = self._access.limit
        limited = [] if limit is None else [f'SET LOCAL statement_timeout = {limit}']
        self._require_role_after(_NEW[mode], mode, *limited, *_BEGUN)

    def require_same(self) -> None:
        """Raise unless this is still the transaction that has begun here, with its role.

        Before rows are given that a caller can take without coming to the end of the transaction.
        """
        self._require_role_after(_ENDED, _SAVED)

    def end(self) -> None:
        self._require_role_after(_ENDED)

    def _require_role_after(self, *before: str) -> None:
        """The name of the role alone does not tell whose transaction it is, so there is always something before it."""
        with _of_role(self._access.role):
            found = self._last(*before, 'SHOW role')
        self._require_this_role('none' if found is None else found[0])

    def require_rights(self, role: object, limit: str) -> None:
        self._require_this_role(role)
        if self._access.limit is not None and limit != str(self._access.limit):
            raise IndexStorageError('The time limit of the store does not hold on this connection')

    def _require_this_role(self, found: object) -> None:
        if _text(found) != self._access.role:
            wanted = shown(self._access.role)
            raise StoreRoleError(
                f'The database works with the role {shown(_text(found))}, and the store needs {wanted}'
            )

    def _last(self, *statements: str) -> tuple[object, ...] | None:
        """The row of the last of several statements, which go to the server in one message."""
        try:
            cursor = self.run('; '.join(statements))
        except Exception as error:
            if _state(error) != _PREPARED:
                raise
            raise IndexStorageError(
                'The connection prepares every statement, and the store has to send several in one message. With '
                'psycopg, leave out `prepare_threshold=0`, or give None'
            ) from None
        _skip_what_has_no_rows(cursor)
        found = _row_of(cursor)
        _require_sequence(found)
        return None if found is None else tuple(found)


def _row_of(cursor: Cursor) -> Row | None:
    try:
        return cursor.fetchone()
    except Exception as error:
        if hasattr(cursor, 'nextset') or not is_from_driver(error):
            raise
        raise IndexStorageError(
            'The cursor of the connection does not come to the last of several answers. A wrapper around it must pass '
            'on `nextset` and `description`'
        ) from None


def _text(value: object) -> str:
    """psycopg gives bytes in a database without an encoding, which is refused later, as what it is."""
    return value.decode(errors='replace') if isinstance(value, bytes) else str(value)


def _skip_what_has_no_rows(cursor: Cursor) -> None:
    """psycopg gives the answer of each statement by itself, the first one first. Other drivers give only the last."""
    further = cast('Callable[[], object] | None', getattr(cursor, 'nextset', None))
    while further is not None and getattr(cursor, 'description', None) is None and further():
        pass


def _require_sequence(row: object) -> None:
    """Refuse the rows of a driver that is set to mappings, or to the first value of each row alone."""
    if row is not None and (isinstance(row, Mapping | str | bytes) or not hasattr(row, '__getitem__')):
        raise IndexStorageError('The connection must give rows as sequences, and not as mappings or single values')


def is_unknown_name(error: IndexStorageError) -> bool:
    """Whether the database did not know a type or a function of a statement."""
    return error.__context__ is not None and _state(error.__context__) in _UNKNOWN


def without_space(error: IndexStorageError) -> str | None:
    """What the server said if it had no space left on its disk or in its shared memory, or None.

    Both have this SQLSTATE, and only the words, which the server translates, tell them apart.
    """
    inner = error.__context__
    return None if inner is None or _state(inner) != _NO_SPACE else f'{type(inner).__name__}{_reason(inner)}'


def tell_the_first(error: IndexStorageError, first: str) -> None:
    """Add to the error of a second try what the server said at the first one."""
    said = str(cast('object', error.args[0]))
    if first not in said:
        said += f'. The first try failed with: {first}'
    if without_space(error) is not None:
        said += (
            '. Look whether the disk of the server is full, or its shared memory, as in a container with little of it'
        )
    error.args = (said,)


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
    if isinstance(error, StoreRoleError):  # from a store of the application that `connect` itself uses
        return StoreRoleError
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
    *_, role, limited, path = map(_text, run.row(_SETTLED) or ())
    run.require_rights(role, limited)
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
    """Refuse what is no connection of a driver, before anything is done with it."""
    pool = _refused_pool(connection)
    if pool is None and all(
        _is_plain(getattr(connection, name, None)) for name in ('cursor', 'commit', 'rollback', 'close')
    ):
        return
    _close_refused(connection)
    if pool is not None:
        raise IndexStorageError(
            f'The store does not work with a connection that {pool} lends. Let `connect` open one with the driver '
            'itself, such as `psycopg.connect(address)`, or lend one from `ConnectionPool` of psycopg_pool with '
            '`close_returns=True`. The rest of the application stays as it is'
        )
    kind = type(connection)
    raise IndexStorageError(
        '`connect` must return a connection of the Python DB-API, such as of psycopg, psycopg2 or pg8000, and it '
        f'returned one of the type {kind.__module__}.{kind.__qualname__}. asyncpg and other asynchronous ones do '
        'not fit'
    )


def _close_refused(connection: Connection) -> None:
    """A pool can wait for it."""
    if _is_plain(getattr(connection, 'close', None)):
        with suppress(Exception):  # which would hide what is wrong
            _ = connection.close()


def _refused_pool(connection: Connection) -> str | None:
    """The pool that lends this connection, if it is one that can lend it again before its transaction ended, or None.

    A proxy, such as one of wrapt, tells the class of what it holds only by ``__class__``. Around SQLAlchemy, one that
    passes on the attributes is recognised too.
    """
    for name in ('DBUtils', 'SQLAlchemy'):
        # Not an application's own file with the same name, whose classes are not in a module of a package.
        if any(kind.__module__.lower().startswith(f'{name.lower()}.') for kind in connection.__class__.__mro__):
            return name
    return 'SQLAlchemy' if getattr(connection, 'driver_connection', None) is not None else None


def _is_plain(method: object) -> bool:
    """Whether a call does something, and not only promises to."""
    return callable(method) and not iscoroutinefunction(method)


def _is_unfinished(connection: Connection) -> bool:
    """Whether the connection says that a transaction is open or failed. False if it does not show its state."""
    status = cast('object', getattr(getattr(connection, 'info', None), 'transaction_status', None))
    return status in _UNFINISHED or getattr(connection, '_in_transaction', None) is True  # the latter in pg8000


class _InUseError(IndexStorageError):
    """Tells a connection that belongs to another transaction from one that has to be closed."""


class _Use:
    """Lives as long as a transaction on a connection does."""


# The connections that a transaction of this process uses now. A connection has one role at a time, so two
# stores on one connection could work with the rights of each other. Weak, so that a transaction that an interrupt
# ended in the middle of its clean-up does not keep its connection for ever. Without a lock, which it could keep too.
_IN_USE: dict[int, ref[_Use]] = {}


def _forget(key: int, used: ref[_Use]) -> None:
    if _IN_USE.get(key) is used:
        _ = _IN_USE.pop(key, None)


@contextmanager
def _alone(connection: Connection) -> Generator[None]:
    """Refuse a connection that another transaction uses."""
    key, mine = id(connection), _Use()
    used = ref(mine, partial(_forget, key))
    holder = _IN_USE.setdefault(key, used)()  # in one step, also without the global lock of Python
    if holder is None:  # its transaction is gone, and an interrupt has stopped even the clean-up of this entry
        _IN_USE[key], holder = used, mine
    if holder is not mine:
        raise _InUseError(
            '`connect` returned a connection that another call is using. Each call needs one of its own until it ends, '
            'so let `connect` open a new one, or lend one from a pool. An unfinished `read_vectors` uses one too'
        )
    try:
        yield
    finally:
        _forget(key, used)


@contextmanager
def _given_back(connection: Connection) -> Generator[None]:
    """Close the connection at the end, but not one that another transaction uses: that would end the other one."""
    try:
        yield
    except _InUseError:
        raise
    except BaseException as error:
        try:
            _close(connection)
        except Exception as second:  # what went wrong first counts, such as a role that was refused
            error.add_note(f'The connection could not be closed either: {type(second).__name__}')
        raise
    _close(connection)


def _close(connection: Connection) -> None:
    """That of psycopg does nothing if the connection is lost, so tell its pool."""
    pool = cast('object', getattr(connection, '_pool', None))
    if getattr(connection, 'closed', False) and getattr(pool, 'close_returns', False):
        _ = cast('Callable[[object], object]', getattr(pool, 'putconn', None))(connection)
    else:
        _ = connection.close()


@contextmanager
def _of_role(role: str) -> Generator[None]:
    """Says what it means if the server refuses the role, or if the transaction is not the one of the store."""
    try:
        yield
    except Exception as error:
        state = _state(error)
        if state in _NO_TRANSACTION:
            raise StoreRoleError(
                f'The role {shown(role)} holds only inside of a transaction, and the connection is in none, or in '
                'another one than the store began. Something else has ended it, or a wrapper hides that the connection '
                'is in autocommit mode'
            ) from None
        if state in _NOT_BEGUN:
            raise StoreRoleError(
                f'The database refuses the role {shown(role)}{_reason(error)}. `role` must name the login of the '
                'connection, or a role that was granted to this login'
            ) from None
        raise


def _rollback_then_begin(connection: Connection, mode: str, names: dict[str, str], access: Access) -> Statements:
    # One that does not show its state can still be in the middle of a transaction, which has an old snapshot.
    _ = connection.rollback()
    run = Statements(connection.cursor(), names, access)
    _require_utf8(run)
    run.begin(mode)
    return run


@contextmanager
def transaction(access: Access, mode: str, names: dict[str, str], location: str) -> Generator[Statements]:
    """One transaction on a connection of its own, which is closed at the end. Closing without a commit undoes it.

    All of it runs with the role of the store, or it is refused: that is looked at before its first statement on the
    data, and again before it ends.
    """
    # A driver can quote the whole address in its message, with the password.
    connecting = _StorageErrors('No connection', quoted=False)
    with located(location), connecting:
        connection = access.connect()
        _require_usable(connection)
    beginning = _StorageErrors('The connection cannot begin a transaction', quoted=False)
    failed = _StorageErrors('The database failed', quoted=True)
    # Once more inside, so that an error of closing does not show that of a statement as it was.
    # It is free again before it is closed, because a pool can lend it to the next one in the same moment.
    with located(location), failed, _given_back(connection), _alone(connection), failed:
        with beginning:
            if getattr(connection, 'autocommit', False):
                raise IndexStorageError('The connection is in autocommit mode, and the store needs transactions')
            if _is_unfinished(connection):
                raise IndexStorageError(
                    'The connection is in the middle of a transaction. The store would undo it, with every setting '
                    'that was made there. So let `connect` commit it if it set something, or else roll back, before '
                    'it returns the connection'
                )
            statements = _rollback_then_begin(connection, mode, names, access)
        if mode == WRITE:
            settle(statements)
        try:
            yield statements
        except SemanticIndexError:  # of the store, which can have taken an answer with other rights for damage
            _require_role_if_it_tells(statements)
            raise
        statements.end()
        _ = connection.commit()


def _require_role_if_it_tells(statements: Statements) -> None:
    try:
        statements.end()
    except StoreRoleError:
        raise
    except Exception as error:
        # Such as in a transaction that has failed, which answers nothing more. Not what a handler of signals raises.
        if not isinstance(error, SemanticIndexError) and not _is_failure(error):
            raise
