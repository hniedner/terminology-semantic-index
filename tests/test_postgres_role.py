"""The role and the time limit of the PostgreSQL store: each transaction has them, or nothing is asked of the data.

Needs a server, see ``postgres_subject``. The roles of a test are made in that server and dropped at its end. Which role
and which limit a statement had is asked of the server inside the same transaction, see ``Seen``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from contextlib import contextmanager
from contextlib import suppress
from dataclasses import dataclass
from dataclasses import field
import gc
import math
import sys
import threading
import time
from typing import Any
from urllib.parse import urlsplit
import uuid

import psycopg
import pytest

from index_subject import built as index_built
from index_subject import opened
from index_subject import served
from postgres_client import OWNER
from postgres_client import connect
from postgres_subject import Server
from postgres_subject import WatchedConnection
from postgres_subject import WatchedCursor
from postgres_subject import server
from store_contract import ALL
from store_contract import BUILD
from store_contract import NOT_BUILT
from store_contract import OTHER_BUILD
from store_contract import SAMPLE
from store_contract import built
from store_contract import error_text
from store_contract import layout
from store_contract import leaked
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import StoreRoleError
from terminology_semantic_index.errors import StoreTimeoutError
from terminology_semantic_index.fusion import MODES
from terminology_semantic_index.postgres_store import PostgresStore
from test_postgres_pools import driver
from test_postgres_store import BUILD_READS
from test_postgres_store import OPERATIONS
from test_postgres_store import Lent
from test_postgres_store import Operation

# Bounds every wait for another thread, which otherwise ends at once.
WAIT = 20


def quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def new_name() -> str:
    """Of a role. Two test processes at the same time never take the same one."""
    return f'tsi_test_{uuid.uuid4().hex}'


@dataclass(frozen=True)
class Login:
    """A user that is no superuser, so it takes only a role that was granted to it."""

    name: str
    password: str
    address: str

    def connect(self) -> Any:
        return connect(self.address)


@dataclass
class Roles:
    made: Server
    names: list[str] = field(default_factory=list[str])

    def role(self, name: str = '', options: str = '') -> str:
        name = name or new_name()
        _ = self.made.execute(f'CREATE ROLE {quoted(name)} {options}')
        self.names.append(name)
        return name

    def login(self, *member_of: str) -> Login:
        password = uuid.uuid4().hex
        name = self.role(options=f"LOGIN PASSWORD '{password}'")
        for role in member_of:
            self.grant(role, name)
        parts = urlsplit(self.made.address)
        address = f'{parts.scheme}://{name}:{password}@{parts.hostname}:{parts.port or 5432}{parts.path}'
        return Login(name, password, address)

    def grant(self, role: str, login: str, options: str = '') -> None:
        _ = self.made.execute(f'GRANT {quoted(role)} TO {quoted(login)} {options}')

    @property
    def can_grant_without_set(self) -> bool:
        """PostgreSQL 16 is the first one with WITH SET FALSE."""
        [(version,)] = self.made.execute("SELECT current_setting('server_version_num')::integer")
        return version >= 160_000

    def outsider(self, role: str) -> Login:
        """A user that cannot take the role. Where the server can grant that, it has all rights of the role anyway,
        so that a store that does not take the role meets no other refusal."""
        login = self.login()
        if self.can_grant_without_set:
            self.grant(role, login.name, 'WITH SET FALSE, INHERIT TRUE')
        return login

    def stranger(self, role: str) -> str:
        """Another role, with all rights of this one, so that a statement that runs with it succeeds."""
        other = self.role()
        self.grant(role, other)
        return other

    def may_read(self, schema: str, name: str) -> None:
        _ = self.made.execute(f'GRANT USAGE ON SCHEMA {schema} TO {quoted(name)}')
        _ = self.made.execute(f'GRANT SELECT ON ALL TABLES IN SCHEMA {schema} TO {quoted(name)}')

    def builder(self, schema: str, name: str = '') -> str:
        """A role that owns the schema, which needs no right on the database then."""
        role = self.role(name)
        _ = self.made.execute(f'CREATE SCHEMA {schema} AUTHORIZATION {quoted(role)}')
        return role

    def reader(self, schema: str) -> str:
        """A role that may only read what the schema holds now."""
        role = self.role()
        self.may_read(schema, role)
        return role

    def drop(self, name: str) -> None:
        _ = self.made.execute(f'DROP OWNED BY {quoted(name)} CASCADE')
        _ = self.made.execute(f'DROP ROLE {quoted(name)}')
        self.names.remove(name)

    def close(self) -> None:
        for name in reversed(list(self.names)):
            self.drop(name)


@pytest.fixture
def made() -> Iterator[Server]:
    some = Server(server())
    try:
        yield some
    finally:
        some.close()


@pytest.fixture
def roles(made: Server) -> Iterator[Roles]:
    some = Roles(made)
    try:
        yield some
    finally:
        some.close()


@dataclass(frozen=True)
class Collection:
    schema: str
    builder: str


@pytest.fixture
def filled(made: Server, roles: Roles) -> Collection:
    """A collection with a finished build, whose schema belongs to the role that builds."""
    schema = made.schema()
    builder = roles.builder(schema)
    # The session has the role too, so that the tables belong to it whatever the store does with its own.
    built(PostgresStore(as_role(made, builder), schema, role=builder), SAMPLE)
    return Collection(schema, builder)


def as_role(made: Server, role: str) -> Callable[[], Any]:
    return lambda: connect(made.address, role=role)


def session(connection: Any) -> tuple[str, str]:
    """The role and the time limit that a statement has now on this connection."""
    cursor = connection.cursor()
    cursor.execute("SELECT current_user, current_setting('statement_timeout')")
    role, limit = cursor.fetchone()
    return role, limit


class Watched(WatchedConnection):
    """Asks before each commit, too, so that a transaction without a statement on the data is seen."""

    def __init__(self, connection: Any, seen: Seen) -> None:
        super().__init__(connection, lambda query: seen.statement(connection, query))
        self._seen = seen

    def commit(self) -> None:
        self._seen.ask(self._connection)
        self._connection.commit()


@dataclass
class Seen:
    """What the server says inside the transactions of a store on one schema.

    It is asked before each statement that names the schema, and before each commit.
    """

    schema: str
    had: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    on_data: list[str] = field(default_factory=list[str])

    def statement(self, connection: Any, query: str) -> None:
        if f'"{self.schema}"' in query:
            self.on_data.append(query)
            self.ask(connection)

    def ask(self, connection: Any) -> None:
        self.had.append(session(connection))

    def watch(self, lend: Callable[[], Any]) -> Callable[[], Any]:
        return lambda: Watched(lend(), self)

    @property
    def roles(self) -> set[str]:
        return {role for role, _ in self.had}

    @property
    def limits(self) -> set[str]:
        return {limit for _, limit in self.had}


def run(operation: Operation, store: PostgresStore) -> None:
    """To its end. A refusal because of the state of the collection is as good as an answer here."""
    with suppress(IndexStateError):
        _ = operation(store)


def kept(connection: Any) -> Callable[[], Any]:
    """The same connection every time, given back as a pool does it."""
    lent = Lent(connection, connection.rollback)
    return lambda: lent


def set_and_commit(connection: Any, *statements: str) -> None:
    cursor = connection.cursor()
    for statement in statements:
        cursor.execute(statement)
    connection.commit()


# The arguments.


def unused() -> Any:
    pytest.fail('the store asked for a connection')


def test_a_store_needs_a_role() -> None:
    with pytest.raises(TypeError, match='role'):
        _ = PostgresStore(unused, 'terms')  # pyright: ignore[reportCallIssue]


NO_ROLES = {
    'none-of-python': None,
    'number': 1,
    'bytes': b'owner',
    'empty': '',
    'none': 'none',
    '64-bytes': 'x' * 64,
    '64-bytes-in-32-letters': 'é' * 32,
    'percent': 'a%b',
    'only-percent': '%',
    'nul': 'a\0b',
}


@pytest.mark.parametrize('role', NO_ROLES.values(), ids=NO_ROLES)
def test_what_cannot_be_the_name_of_a_role_is_refused_before_any_connection(role: Any) -> None:
    with pytest.raises(ValueError, match='role'):
        _ = PostgresStore(unused, 'terms', role=role)


@pytest.mark.parametrize(
    'role',
    ['NONE', 'a"b', "a'b", 'a b', 'a@b', 'a-b', 'a{b', 'a{schema}b', 'x' * 63, 'é' * 31 + 'x'],
)
def test_every_other_name_of_a_role_is_taken(role: str) -> None:
    _ = PostgresStore(unused, 'terms', role=role)


NO_LIMITS = [True, False, 0, -1, -0.5, math.nan, math.inf, -math.inf, 0.0009, 2_147_483.648]


@pytest.mark.parametrize('limit', NO_LIMITS)
def test_what_cannot_be_a_time_limit_is_refused_before_any_connection(limit: float) -> None:
    with pytest.raises(ValueError, match='statement_timeout'):
        _ = PostgresStore(unused, 'terms', role='owner', statement_timeout=limit)


@pytest.mark.parametrize('limit', [None, 0.001, 1, 1.5, 2_147_483.647])
def test_every_other_time_limit_is_taken(limit: float | None) -> None:
    _ = PostgresStore(unused, 'terms', role='owner', statement_timeout=limit)


# Names that reach the server.


def prepared(address: str) -> Callable[[], Any]:
    """psycopg that prepares every statement that it sends a second time, as by default after some more."""
    return lambda: psycopg.connect(address, prepare_threshold=1)


DRIVERS: dict[str, Callable[[str], Callable[[], Any]]] = {
    'psycopg': lambda address: driver('psycopg', address, 'tsi', {}),
    'psycopg-prepared': prepared,
    'psycopg2': lambda address: driver('psycopg2', address, 'tsi', {}),
    'pg8000': lambda address: driver('pg8000', address, 'tsi', {}),
}
ENDINGS = {
    'plain': '',
    'quotes': ' "a" \'b\'',
    'at-and-dash': '@host-name',
    'brace': ' a{b',
    'braces-of-a-name': ' a{schema}b',
    'backslash': ' a\\b',
}


def of_63_bytes() -> str:
    start = f'{new_name()} é'
    return start + 'x' * (63 - len(start.encode()))


@pytest.mark.parametrize('kind', DRIVERS)
@pytest.mark.parametrize('ending', [*ENDINGS, '63-bytes'])
def test_a_role_name_reaches_the_server_as_it_is(made: Server, roles: Roles, kind: str, ending: str) -> None:
    schema = made.schema()
    name = of_63_bytes() if ending == '63-bytes' else new_name()[:30] + ENDINGS[ending]
    role = roles.builder(schema, name)
    seen = Seen(schema)
    store = PostgresStore(seen.watch(DRIVERS[kind](made.address)), schema, role=role)

    built(store, SAMPLE)
    assert store.total(BUILD, None, None, ALL) == 2

    assert seen.roles == {role}


def test_a_role_named_none_in_capitals_is_asked_for_and_not_read_as_no_role(made: Server) -> None:
    store = PostgresStore(made.connect, made.schema(), role='NONE')

    with pytest.raises(StoreRoleError, match='role "NONE" does not exist'):
        _ = store.read_catalog()


# Every transaction has the role and the limit.


def target(operation: str, made: Server, roles: Roles, filled: Collection) -> Collection:
    """The first catalog needs a collection that is not there, or nothing names its schema."""
    if operation != 'create_catalog':
        return filled
    schema = made.schema()
    return Collection(schema, roles.builder(schema))


@pytest.mark.parametrize('operation', OPERATIONS)
def test_every_operation_runs_with_the_role_of_the_store(
    made: Server, roles: Roles, filled: Collection, operation: str
) -> None:
    filled = target(operation, made, roles, filled)
    seen = Seen(filled.schema)
    store = PostgresStore(seen.watch(made.connect), filled.schema, role=filled.builder)

    run(OPERATIONS[operation], store)

    assert seen.roles == {filled.builder}


def pooler(made: Server, connection: Any, role: str, limit: str) -> Callable[[], Any]:
    """As PgBouncer in transaction mode: a transaction can get a session on which others have set something else."""
    lent = Lent(connection, connection.rollback)

    def lend() -> Any:
        set_and_commit(connection, f'SET ROLE {quoted(role)}', f"SET statement_timeout = '{limit}'")
        return lent

    return lend


@pytest.mark.parametrize('left', ['0', '1h'])
@pytest.mark.parametrize('operation', OPERATIONS)
def test_another_role_and_limit_before_each_transaction_change_nothing(
    made: Server, roles: Roles, filled: Collection, operation: str, left: str
) -> None:
    filled = target(operation, made, roles, filled)
    with closing(connect(made.address)) as connection:
        seen = Seen(filled.schema)
        lend = seen.watch(pooler(made, connection, roles.stranger(filled.builder), left))
        store = PostgresStore(lend, filled.schema, role=filled.builder, statement_timeout=90)

        run(OPERATIONS[operation], store)

    assert seen.had and set(seen.had) == {(filled.builder, '90s')}


def test_a_whole_build_behind_a_pooler_has_the_role_and_the_limit(
    made: Server, roles: Roles, filled: Collection
) -> None:
    with closing(connect(made.address)) as connection:
        seen = Seen(filled.schema)
        lend = seen.watch(pooler(made, connection, roles.stranger(filled.builder), '1h'))
        store = PostgresStore(lend, filled.schema, role=filled.builder, statement_timeout=90)

        built(store, SAMPLE, OTHER_BUILD)
        store.remove(OTHER_BUILD)

    assert set(seen.had) == {(filled.builder, '90s')}


@pytest.mark.parametrize(('limit', 'shown'), [(90, '90s'), (1.5, '1500ms'), (2_147_483.647, '2147483647ms')])
def test_the_time_limit_is_the_number_of_seconds_that_was_given(
    made: Server, filled: Collection, limit: float, shown: str
) -> None:
    seen = Seen(filled.schema)
    store = PostgresStore(seen.watch(made.connect), filled.schema, role=filled.builder, statement_timeout=limit)

    _ = store.read_catalog()

    assert seen.limits == {shown}


def test_without_a_time_limit_the_one_of_the_connection_stays(made: Server, filled: Collection) -> None:
    seen = Seen(filled.schema)
    lend = seen.watch(lambda: connect(made.address, statement_timeout='7s'))

    built(PostgresStore(lend, filled.schema, role=filled.builder), SAMPLE, OTHER_BUILD)

    assert seen.limits == {'7s'}


@pytest.mark.parametrize('operation', ['read_catalog', 'replace_catalog', 'counts', 'write', 'remove'])
def test_a_statement_that_takes_too_long_is_ended_by_the_limit_of_the_store(
    made: Server, filled: Collection, operation: str
) -> None:
    """The limit of the connection for a lock ends the wait if the store has none, as another error."""
    version = PostgresStore(made.connect, filled.schema, role=filled.builder).catalog_version()
    operations: dict[str, Operation] = OPERATIONS | {
        'replace_catalog': lambda store: store.replace_catalog('new', version)
    }
    store = PostgresStore(
        lambda: connect(made.address, lock_timeout='5s', statement_timeout='0'),
        filled.schema,
        role=filled.builder,
        statement_timeout=0.3,
    )
    with closing(connect(made.address)) as blocking:
        tables = [f'{filled.schema}.{name}' for name in ('catalog', 'builds', f'records_{BUILD}')]
        blocking.cursor().execute(f'LOCK TABLE {", ".join(tables)}')

        with pytest.raises(StoreTimeoutError):
            _ = operations[operation](store)


# What connect can lose.


def local_and_committed(made: Server, role: str) -> Iterator[Callable[[], Any]]:
    def lend() -> Any:
        connection = connect(made.address)
        set_and_commit(connection, f'SET LOCAL ROLE {quoted(role)}')
        return connection

    yield lend


def reset_between_the_calls(statement: str) -> Callable[[Server, str], Iterator[Callable[[], Any]]]:
    def lender(made: Server, role: str) -> Iterator[Callable[[], Any]]:
        """The application set the role once, and something resets it after the first call."""
        with closing(connect(made.address)) as connection:
            set_and_commit(connection, f'SET ROLE {quoted(role)}')

            def give_back() -> None:
                connection.rollback()
                connection.autocommit = True
                connection.cursor().execute(statement)
                connection.autocommit = False

            yield lambda: Lent(connection, give_back)

    return lender


def fresh_after_the_first(made: Server, role: str) -> Iterator[Callable[[], Any]]:
    """A pool that configured one connection and then lends a new one."""
    lent: list[None] = []

    def lend() -> Any:
        connection = connect(made.address)
        if not lent:
            set_and_commit(connection, f'SET ROLE {quoted(role)}')
        lent.append(None)
        return connection

    yield lend


LOSSES: dict[str, Callable[[Server, str], Iterator[Callable[[], Any]]]] = {
    'set-local-and-commit': local_and_committed,
    'reset-role': reset_between_the_calls('RESET ROLE'),
    'discard-all': reset_between_the_calls('DISCARD ALL'),
    'fresh-connection': fresh_after_the_first,
}


@pytest.mark.parametrize('loss', LOSSES)
def test_a_role_that_connect_set_and_lost_is_set_again(made: Server, filled: Collection, loss: str) -> None:
    seen = Seen(filled.schema)
    with contextmanager(LOSSES[loss])(made, filled.builder) as lend:
        store = PostgresStore(seen.watch(lend), filled.schema, role=filled.builder)

        assert [store.total(BUILD, None, None, ALL) for _ in range(2)] == [2, 2]

    assert seen.roles == {filled.builder}


class Hidden:
    """A wrapper with the four methods that the store needs, which shows neither autocommit nor state."""

    def __init__(self, connection: Any) -> None:
        self._connection = connection

    def cursor(self) -> Any:
        return self._connection.cursor()

    def commit(self) -> None:
        self._connection.commit()

    def rollback(self) -> None:
        self._connection.rollback()

    def close(self) -> None:
        self._connection.close()


@pytest.mark.parametrize('operation', ['read_catalog', 'create_catalog'])
@pytest.mark.parametrize(('session_role', 'error'), [('wrong', StoreRoleError), ('right', IndexStorageError)])
def test_a_hidden_autocommit_connection_is_refused_before_the_data(
    made: Server, roles: Roles, session_role: str, error: type[IndexStorageError], operation: str
) -> None:
    """A role that is set for a transaction lasts for no statement there."""
    schema = made.schema()
    role = roles.builder(schema)
    left = role if session_role == 'right' else roles.stranger(role)
    seen = Seen(schema)

    def lend() -> Any:
        connection = connect(made.address)
        set_and_commit(connection, f'SET ROLE {quoted(left)}')
        connection.autocommit = True
        return Watched(Hidden(connection), seen)

    with pytest.raises(error):
        _ = OPERATIONS[operation](PostgresStore(lend, schema, role=role))

    assert seen.on_data == []


# A role that the login cannot take.


@pytest.mark.parametrize('operation', OPERATIONS)
def test_an_unknown_role_is_refused_before_the_data_by_every_operation(
    made: Server, filled: Collection, operation: str
) -> None:
    seen = Seen(filled.schema)
    store = PostgresStore(seen.watch(made.connect), filled.schema, role=new_name())

    with pytest.raises(StoreRoleError), suppress(IndexStateError):
        _ = OPERATIONS[operation](store)

    assert seen.on_data == []


@pytest.mark.parametrize(
    ('how', 'said'),
    [('unknown', 'does not exist'), ('not-granted', 'permission denied'), ('set-false', 'permission denied')],
)
def test_a_refused_role_is_named_with_what_the_server_says(
    made: Server, roles: Roles, filled: Collection, how: str, said: str
) -> None:
    role = new_name() if how == 'unknown' else filled.builder
    if how == 'set-false' and not roles.can_grant_without_set:
        pytest.skip('PostgreSQL 16 is the first one with WITH SET FALSE')
    login = roles.outsider(filled.builder) if how == 'set-false' else roles.login()
    roles.may_read(filled.schema, login.name)
    seen = Seen(filled.schema)
    store = PostgresStore(seen.watch(login.connect), filled.schema, role=role)

    with pytest.raises(StoreRoleError) as refused:
        _ = store.read_catalog()

    text = error_text(store.read_catalog)
    assert refused.value.code == 'store_role'
    assert role in str(refused.value) and said in str(refused.value)
    assert not leaked([login.password], text), text
    assert seen.on_data == []


def revoke_the_role(roles: Roles, role: str, login: str) -> None:
    _ = roles.made.execute(f'REVOKE {quoted(role)} FROM {quoted(login)}')


def drop_the_role(roles: Roles, role: str, _login: str) -> None:
    roles.drop(role)


AFTERWARDS: dict[str, Operation] = {
    'read_catalog': OPERATIONS['read_catalog'],
    'counts': OPERATIONS['counts'],
    'remove': OPERATIONS['remove'],
}


@pytest.mark.parametrize('operation', AFTERWARDS)
@pytest.mark.parametrize('loss', [revoke_the_role, drop_the_role])
def test_a_role_that_is_taken_away_while_a_store_is_open_is_refused(
    made: Server, roles: Roles, filled: Collection, loss: Callable[[Roles, str, str], None], operation: str
) -> None:
    role = roles.reader(filled.schema)
    login = roles.outsider(filled.builder)
    roles.grant(role, login.name)
    with closing(login.connect()) as connection:
        store = PostgresStore(kept(connection), filled.schema, role=role)
        assert store.total(BUILD, None, None, ALL) == 2
        loss(roles, role, login.name)

        with pytest.raises(StoreRoleError):
            _ = AFTERWARDS[operation](store)

    assert PostgresStore(made.connect, filled.schema, role=filled.builder).total(BUILD, None, None, ALL) == 2


@pytest.mark.parametrize('operation', AFTERWARDS)
def test_rights_that_are_revoked_from_the_role_while_a_store_is_open_are_gone(
    made: Server, roles: Roles, filled: Collection, operation: str
) -> None:
    role = roles.reader(filled.schema)
    store = PostgresStore(made.connect, filled.schema, role=role)
    assert store.total(BUILD, None, None, ALL) == 2
    _ = made.execute(f'REVOKE ALL ON ALL TABLES IN SCHEMA {filled.schema} FROM {quoted(role)}')

    with pytest.raises(IndexStorageError, match='permission denied'):
        _ = AFTERWARDS[operation](store)


# A refusal stays one.


def refusing_once(made: Server, login: Login, at: int) -> Callable[[], Any]:
    """The connection with this number, from 0 on, is of a user who cannot take the role. All others can."""
    lent: list[None] = []

    def lend() -> Any:
        lent.append(None)
        return login.connect() if len(lent) - 1 == at else connect(made.address)

    return lend


@pytest.mark.parametrize(
    'call',
    [
        lambda store: store.remove(BUILD),
        lambda store: store.remove(NOT_BUILT),
        lambda store: store.counts(NOT_BUILT),
        lambda store: list(store.scan(NOT_BUILT)),
        lambda store: store.write(NOT_BUILT, SAMPLE),
        lambda store: store.finish(NOT_BUILT),
    ],
    ids=['remove', 'remove-not-built', 'counts-not-built', 'scan-not-built', 'write-not-built', 'finish-not-built'],
)
def test_a_refusal_that_comes_only_once_is_not_taken_for_a_build_that_is_gone(
    made: Server, roles: Roles, filled: Collection, call: Operation
) -> None:
    store = PostgresStore(refusing_once(made, roles.outsider(filled.builder), 0), filled.schema, role=filled.builder)

    with pytest.raises(StoreRoleError):
        _ = call(store)


def outcomes(made: Server, login: Login, filled: Collection, call: Callable[[PostgresStore], object]) -> list[str]:
    """For each connection that the call takes, what it gives if just that one is refused."""
    counted: list[None] = []

    def count() -> Any:
        counted.append(None)
        return connect(made.address)

    _ = call(PostgresStore(count, filled.schema, role=filled.builder))
    found: list[str] = []
    for at in range(len(counted)):
        try:
            _ = call(PostgresStore(refusing_once(made, login, at), filled.schema, role=filled.builder))
        except Exception as error:  # whatever it is, its kind is the answer
            found.append(type(error).__name__)
        else:
            found.append('an answer')
    return found


def test_verify_active_does_not_answer_lexical_only_for_a_refusal(made: Server, roles: Roles) -> None:
    schema = made.schema()
    filled = Collection(schema, roles.builder(schema))
    _ = served(opened(PostgresStore(made.connect, schema, role=filled.builder)))

    found = outcomes(made, roles.outsider(filled.builder), filled, lambda store: opened(store).verify_active())

    assert found and set(found) == {'StoreRoleError'}, found


def test_discarding_a_build_with_a_refused_role_is_no_success(made: Server, roles: Roles) -> None:
    schema = made.schema()
    builder = roles.builder(schema)
    index = opened(PostgresStore(made.connect, schema, role=builder))
    _ = served(index)
    spare = index_built(index)  # neither active nor kept for a rollback, so it can be discarded
    refused = opened(PostgresStore(made.connect, schema, role=new_name()))

    with pytest.raises(StoreRoleError):
        refused.discard_build(spare.build_id)

    assert spare.build_id in {status.manifest.build_id for status in index.list_builds()}


# Readers, builders and row-level security.


def test_the_tables_of_a_build_belong_to_the_role_of_the_store(made: Server, roles: Roles) -> None:
    schema = made.schema()
    builder = roles.builder(schema)

    built(PostgresStore(made.connect, schema, role=builder), SAMPLE)

    owners = made.execute('SELECT DISTINCT tableowner FROM pg_tables WHERE schemaname = %s', (schema,))
    assert owners == [(builder,)]


@pytest.mark.parametrize('operation', ['replace_catalog', 'create', 'write', 'finish', 'remove'])
def test_a_role_that_may_only_read_changes_nothing(
    made: Server, roles: Roles, filled: Collection, operation: str
) -> None:
    builder = PostgresStore(made.connect, filled.schema, role=filled.builder)
    builder.create(OTHER_BUILD, layout())  # open, so that no state of a build is what refuses
    before = builder.read_catalog()
    assert before is not None
    store = PostgresStore(made.connect, filled.schema, role=roles.reader(filled.schema))
    calls: dict[str, Operation] = OPERATIONS | {
        'replace_catalog': lambda store: store.replace_catalog('new', before.version),
        'create': lambda store: store.create(NOT_BUILT, layout()),
        'write': lambda store: store.write(OTHER_BUILD, SAMPLE),
        'finish': lambda store: store.finish(OTHER_BUILD),
    }

    with pytest.raises(IndexStorageError, match='permission denied'):
        _ = calls[operation](store)

    assert builder.read_catalog() == before
    assert builder.total(BUILD, None, None, ALL) == 2


def hidden_rows(made: Server, roles: Roles, filled: Collection) -> tuple[str, str]:
    """Two readers of a catalog with row-level security: one sees every row, and no policy lets the other see one."""
    every, no = roles.reader(filled.schema), roles.reader(filled.schema)
    _ = made.execute(f'ALTER ROLE {quoted(every)} BYPASSRLS')
    _ = made.execute(f'ALTER TABLE {filled.schema}.catalog ENABLE ROW LEVEL SECURITY')
    return every, no


def test_row_level_security_judges_the_role_of_the_store_that_may_see(
    made: Server, roles: Roles, filled: Collection
) -> None:
    every, no = hidden_rows(made, roles, filled)
    with closing(connect(made.address)) as connection:
        store = PostgresStore(pooler(made, connection, no, '0'), filled.schema, role=every)

        assert store.read_catalog() is not None


def test_row_level_security_judges_the_role_of_the_store_that_may_not_see(
    made: Server, roles: Roles, filled: Collection
) -> None:
    every, no = hidden_rows(made, roles, filled)
    with closing(connect(made.address)) as connection:
        store = PostgresStore(pooler(made, connection, every, '0'), filled.schema, role=no)

        with pytest.raises(IndexStorageError, match='row-level security'):
            _ = store.read_catalog()


def in_one_minute(monkeypatch: pytest.MonkeyPatch) -> None:
    """All that follows, however long it takes."""
    monkeypatch.setattr(time, 'monotonic', lambda: 6_000.0)


SEEN_BY_KEY = {
    'records': "key <> '1'",
    'fields': "record::text <> '1'",
    'vectors': "record::text <> '1'",
    'words': "word <> '1'",
    'parts': "record::text <> '1'",
}


@pytest.mark.parametrize('hidden', SEEN_BY_KEY)
def test_row_level_security_that_begins_later_is_noticed_by_a_check_and_refuses_every_search_until_it_ends(
    made: Server, roles: Roles, monkeypatch: pytest.MonkeyPatch, hidden: str
) -> None:
    """A search by words reads no vector, so it would not notice by itself that those are hidden."""
    in_one_minute(monkeypatch)
    schema = made.schema()
    build = served(opened(PostgresStore(made.connect, schema, role=roles.builder(schema)))).build_id
    index = opened(PostgresStore(made.connect, schema, role=roles.reader(schema)))
    right = [index.search_page('alpha', mode=mode) for mode in MODES]
    assert [index.verify_active().modes for _ in range(2)] == [MODES] * 2
    table = f'{schema}.{hidden}_{build}'
    _ = made.execute(f'CREATE POLICY sees_some ON {table} USING ({SEEN_BY_KEY[hidden]})')
    _ = made.execute(f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY')

    with pytest.raises(IndexStorageError, match='row-level security') as refused:
        _ = index.verify_active()
    assert refused.value.code == 'storage'
    for mode in MODES:
        with pytest.raises(IndexStorageError, match='row-level security'):
            _ = index.search_page('alpha', mode=mode)
    with pytest.raises(IndexStorageError, match='row-level security'):
        _ = index.get_record_snapshot('C1')  # which reads only the records, so it relies on the check

    _ = made.execute(f'ALTER TABLE {table} DISABLE ROW LEVEL SECURITY')
    assert [index.search_page('alpha', mode=mode) for mode in MODES] == right, 'without another check'


def test_a_right_on_the_vectors_alone_that_is_lost_later_is_noticed_by_a_check_without_a_model(
    made: Server, roles: Roles, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Such an index does not ask for its modes, so only the look at the build reads the column."""
    in_one_minute(monkeypatch)
    schema = made.schema()
    build = served(opened(PostgresStore(made.connect, schema, role=roles.builder(schema)))).build_id
    role = roles.reader(schema)
    index = SemanticIndex(PostgresStore(made.connect, schema, role=role))
    right = index.search_page('alpha', mode='lexical')
    assert [index.verify_active().modes for _ in range(2)] == [('lexical',)] * 2
    table, name = f'{schema}.vectors_{build}', quoted(role)
    _ = made.execute(f'REVOKE SELECT ON {table} FROM {name}')  # noqa: S608
    _ = made.execute(f'GRANT SELECT (record, position, kind) ON {table} TO {name}')

    with pytest.raises(IndexStorageError, match='permission denied'):
        _ = index.verify_active()
    with pytest.raises(IndexStorageError, match='permission denied'):
        _ = index.search_page('alpha', mode='lexical')

    _ = made.execute(f'GRANT SELECT ON {table} TO {name}')
    assert index.search_page('alpha', mode='lexical') == right


# One connection, one transaction at a time.


@dataclass
class Gate:
    """Holds the first thread that reaches its statement until ``go``, and notes what every other thread sends."""

    stop_at: str
    inside: threading.Event = field(default_factory=threading.Event)
    go: threading.Event = field(default_factory=threading.Event)
    holder: int = 0
    others: list[str] = field(default_factory=list[str])

    def __call__(self, query: str) -> None:
        me = threading.get_ident()
        if not self.holder and self.stop_at in query:
            self.holder = me
            self.inside.set()
            assert self.go.wait(WAIT), 'the other one did not return'
        elif self.holder and me != self.holder and not self.go.is_set():
            self.others.append(query)


def same_object(kind: str, wrap: Callable[[Any], Any] = lambda connection: connection) -> Any:
    @contextmanager
    def lender(address: str, watch: Callable[[Any], Any]) -> Iterator[Callable[[], Any]]:
        with closing(driver(kind, address, 'tsi', {})()) as connection:
            lent = watch(wrap(Lent(connection, connection.rollback)))
            yield lambda: lent

    return lender


SHARED = {
    'psycopg': same_object('psycopg'),
    'psycopg2': same_object('psycopg2'),
    'pg8000': same_object('pg8000'),
    'state-hidden': same_object('pg8000', Hidden),
}


class Gated(Watched):
    """Stops at the gate, and only then asks and runs the statement."""

    def __init__(self, connection: Any, seen: Seen, gate: Gate) -> None:
        super().__init__(connection, seen)

        def before(query: str) -> None:
            gate(query)
            seen.statement(connection, query)

        self._before = before


@dataclass(frozen=True)
class Two:
    """Two stores with roles of their own on one connection."""

    first: PostgresStore
    second: PostgresStore
    seen: Seen
    gate: Gate
    role: str


@contextmanager
def two_stores(made: Server, roles: Roles, filled: Collection, shared: str, stop_at: str) -> Iterator[Two]:
    role, other = roles.reader(filled.schema), roles.reader(filled.schema)
    seen, gate = Seen(filled.schema), Gate(stop_at.format(schema=f'"{filled.schema}"'))

    def watch(connection: Any) -> Any:
        return Gated(connection, seen, gate)

    with SHARED[shared](made.address, watch) as lend:
        first = PostgresStore(lend, filled.schema, role=role)
        second = PostgresStore(lend, filled.schema, role=other)
        yield Two(first, second, seen, gate, role)


# Every statement holds the empty text, so that gate closes before the first one of the transaction.
MOMENTS = {'before-its-first-statement': '', 'between-its-statements': '{schema}'}


@pytest.mark.parametrize('moment', MOMENTS)
@pytest.mark.parametrize('shared', SHARED)
def test_a_second_thread_on_the_connection_is_refused_and_the_first_goes_on(
    made: Server, roles: Roles, filled: Collection, shared: str, moment: str
) -> None:
    with (
        two_stores(made, roles, filled, shared, MOMENTS[moment]) as two,
        ThreadPoolExecutor(1) as pool,
    ):
        first = pool.submit(two.first.total, BUILD, None, None, ALL)
        assert two.gate.inside.wait(WAIT)
        try:
            with pytest.raises(IndexStorageError):
                _ = two.second.total(BUILD, None, None, ALL)
        finally:
            two.gate.go.set()

        assert first.result(WAIT) == 2
        assert two.gate.others == []
        assert two.seen.roles == {two.role}
        assert two.second.total(BUILD, None, None, ALL) == 2  # the connection is free again


@pytest.mark.parametrize('shared', SHARED)
def test_a_second_task_of_asyncio_on_the_connection_is_refused_and_the_first_goes_on(
    made: Server, roles: Roles, filled: Collection, shared: str
) -> None:
    async def both(two: Two) -> tuple[int, BaseException | None]:
        first = asyncio.create_task(asyncio.to_thread(two.first.total, BUILD, None, None, ALL))
        assert await asyncio.to_thread(two.gate.inside.wait, WAIT)
        try:
            (error,) = await asyncio.gather(
                asyncio.to_thread(two.second.total, BUILD, None, None, ALL), return_exceptions=True
            )
        finally:
            two.gate.go.set()
        return await first, error if isinstance(error, BaseException) else None

    with two_stores(made, roles, filled, shared, '') as two:
        total, error = asyncio.run(both(two))

        assert isinstance(error, IndexStorageError), error
        assert total == 2
        assert two.gate.others == []
        assert two.seen.roles == {two.role}


@pytest.mark.parametrize('read', ['scan', 'embedded'])
@pytest.mark.parametrize('shared', SHARED)
def test_an_unfinished_iterator_keeps_its_connection(
    made: Server, roles: Roles, filled: Collection, shared: str, read: str
) -> None:
    with two_stores(made, roles, filled, shared, 'no statement holds this') as two:
        rows = getattr(two.first, read)(BUILD)
        with closing(rows):
            found = [next(rows)]
            sent = len(two.seen.on_data)

            with pytest.raises(IndexStorageError):
                _ = two.second.total(BUILD, None, None, ALL)

            assert len(two.seen.on_data) == sent
            found += list(rows)

        assert len(found) == len(list(getattr(two.second, read)(BUILD)))
        assert two.seen.roles >= {two.role}


def role_of_the_first_iterator_at_its_end(two: Two, rows: Iterator[object]) -> str:
    _ = list(rows)
    return two.seen.had[-1][0]


@pytest.mark.parametrize('shared', SHARED)
def test_an_unfinished_iterator_ends_with_its_own_role(
    made: Server, roles: Roles, filled: Collection, shared: str
) -> None:
    """The commit at the end of the iteration tells what the transaction still has."""
    with two_stores(made, roles, filled, shared, 'no statement holds this') as two:
        rows = two.first.embedded(BUILD)
        with closing(rows):
            _ = next(rows)
            with suppress(IndexStorageError):
                _ = two.second.total(BUILD, None, None, ALL)

            assert role_of_the_first_iterator_at_its_end(two, rows) == two.role


# The next borrower of the connection.


def succeeds(store: PostgresStore, _seen: Seen, _made: Server) -> None:
    assert store.total(BUILD, None, None, ALL) == 2


def closes_an_iterator_early(store: PostgresStore, _seen: Seen, _made: Server) -> None:
    with closing(store.scan(BUILD)) as rows:
        _ = next(rows)


def fails_at_the_server(store: PostgresStore, seen: Seen, made: Server) -> None:
    _ = made.execute(f'ALTER TABLE {seen.schema}.fields_{BUILD} RENAME TO gone')
    try:
        with pytest.raises(IndexStorageError):
            _ = list(store.scan(BUILD))
    finally:
        _ = made.execute(f'ALTER TABLE {seen.schema}.gone RENAME TO fields_{BUILD}')


def is_interrupted(store: PostgresStore, seen: Seen, _made: Server) -> None:
    ask = seen.ask

    def interrupt(connection: Any) -> None:
        seen.ask = ask
        raise KeyboardInterrupt

    seen.ask = interrupt
    with pytest.raises(KeyboardInterrupt):
        _ = store.total(BUILD, None, None, ALL)


ENDS = [succeeds, closes_an_iterator_early, fails_at_the_server, is_interrupted]


@pytest.mark.parametrize('end', ENDS)
def test_the_next_borrower_has_neither_the_role_nor_the_limit_of_the_store(
    made: Server, filled: Collection, end: Callable[[PostgresStore, Seen, Server], None]
) -> None:
    with closing(connect(made.address, statement_timeout='7s')) as connection:
        seen = Seen(filled.schema)
        lend = seen.watch(kept(connection))
        store = PostgresStore(lend, filled.schema, role=filled.builder, statement_timeout=90)

        end(store, seen, made)

        assert session(connection) == (OWNER, '7s')
        connection.rollback()
        succeeds(store, seen, made)


def test_a_connection_can_be_used_after_a_refused_role(made: Server, filled: Collection) -> None:
    with closing(connect(made.address)) as connection:
        with suppress(StoreRoleError):
            _ = PostgresStore(kept(connection), filled.schema, role=new_name()).read_catalog()

        assert session(connection)[0] == OWNER
        connection.rollback()
        succeeds(PostgresStore(kept(connection), filled.schema, role=filled.builder), Seen(filled.schema), made)


# The locks of a read.


@pytest.mark.parametrize('read', ['total', 'scan'])
def test_a_row_that_another_session_commits_before_the_lock_of_a_read_is_seen(
    made: Server, filled: Collection, read: str
) -> None:
    """A role that is checked with a query would take the snapshot before the lock."""
    records, fields = f'{filled.schema}.records_{BUILD}', f'{filled.schema}.fields_{BUILD}'

    def add() -> None:
        with closing(connect(made.address)) as other:
            set_and_commit(
                other,
                f"INSERT INTO {records} SELECT 99, 'K9', source, payload, attributes, fields FROM {records} LIMIT 1",  # noqa: S608
                f'INSERT INTO {fields} SELECT 99, position, kind, text, name, words, length FROM {fields} LIMIT 1',  # noqa: S608
            )

    made.during_next_read(add)
    store = PostgresStore(made.connect, filled.schema, role=filled.builder, statement_timeout=90)
    reads: dict[str, Callable[[], int]] = {
        'total': lambda: store.total(BUILD, None, None, ALL),
        'scan': lambda: len(list(store.scan(BUILD))),
    }

    assert reads[read]() == 3
    assert made.before is None, 'the other session did not come'


# The reads of a build, as a whole.


def test_a_reader_needs_no_additional_rights_for_completion(made: Server, roles: Roles, filled: Collection) -> None:
    writing = PostgresStore(made.connect, filled.schema, role=filled.builder)
    expected = writing.complete_names(BUILD, 'a', ALL, 10)
    assert expected
    reader = PostgresStore(made.connect, filled.schema, role=roles.reader(filled.schema))
    assert reader.complete_names(BUILD, 'a', ALL, 10) == expected


@pytest.mark.parametrize('name', BUILD_READS)
def test_a_reader_reads_with_its_own_role_through_a_builder_s_session(
    made: Server, roles: Roles, filled: Collection, name: str
) -> None:
    reader = roles.reader(filled.schema)
    with closing(connect(made.address)) as connection:
        seen = Seen(filled.schema)
        lend = seen.watch(pooler(made, connection, filled.builder, '0'))

        _ = BUILD_READS[name](PostgresStore(lend, filled.schema, role=reader))

    assert seen.roles == {reader}


# What happens inside of a transaction.


def interrupted(made: Server, at: str, *statements: str, address: str = '') -> Callable[[], Any]:
    """A connection on which something else works, once, just before the statement of the store that begins with ``at``."""
    waiting = [statements]

    def lend() -> Any:
        connection = connect(address or made.address)

        def before(query: str) -> None:
            if query.startswith(at) and waiting:
                cursor = connection.cursor()
                for statement in waiting.pop():
                    cursor.execute(statement)

        return WatchedConnection(connection, before)

    return lend


@pytest.mark.parametrize('statement', ['COMMIT', 'ROLLBACK', 'RESET ROLE', 'SET LOCAL ROLE {other}'])
def test_a_transaction_that_something_else_ends_is_not_answered(
    made: Server, roles: Roles, filled: Collection, statement: str
) -> None:
    """Such as a second user of the connection. What the store asked after that ran with other rights."""
    other = roles.stranger(filled.builder)
    lend = interrupted(made, 'SELECT format', statement.replace('{other}', other))
    store = PostgresStore(lend, filled.schema, role=filled.builder)

    with pytest.raises(StoreRoleError):
        _ = store.read_catalog()

    assert store.read_catalog() is not None


@pytest.mark.parametrize('statement', ['COMMIT', 'RESET ROLE'])
def test_a_write_with_other_rights_is_not_kept(made: Server, filled: Collection, statement: str) -> None:
    store = PostgresStore(interrupted(made, 'UPDATE', statement), filled.schema, role=filled.builder)
    before = store.read_catalog()
    assert before is not None

    with pytest.raises(StoreRoleError):
        _ = store.replace_catalog('another', before.version)

    assert store.read_catalog() == before


def test_a_read_whose_time_limit_is_gone_is_refused(made: Server, filled: Collection) -> None:
    lend = interrupted(made, 'LOCK', 'SET LOCAL statement_timeout = 0')
    store = PostgresStore(lend, filled.schema, role=filled.builder, statement_timeout=9)

    with pytest.raises(IndexStorageError, match='time limit'):
        _ = store.counts(BUILD)

    assert store.counts(BUILD).records == len(SAMPLE)


PIECES: dict[str, tuple[str, Callable[[PostgresStore], Generator[object]]]] = {
    'scan': ('FETCH', lambda store: store.scan(BUILD)),
    'words': ('FETCH', lambda store: store.words(BUILD, ['alpha'], ALL)),
    'embedded': ('SELECT r.key', lambda store: store.embedded(BUILD)),
}


@pytest.mark.parametrize('reading', PIECES)
def test_an_iterator_gives_no_row_that_was_read_with_another_role(
    made: Server, filled: Collection, reading: str
) -> None:
    """Whoever stops early never comes to the end of the transaction, so a look there would be too late."""
    at, read = PIECES[reading]
    store = PostgresStore(interrupted(made, at, 'RESET ROLE'), filled.schema, role=filled.builder)

    with closing(read(store)) as rows, pytest.raises(StoreRoleError):
        _ = next(rows)

    with closing(read(store)) as rows:
        assert next(rows)


def test_what_is_read_with_another_role_is_not_taken_for_damage_or_a_lost_race(
    made: Server, roles: Roles, filled: Collection
) -> None:
    """A policy hides all rows from the login, so the store finds a catalog without its row."""
    login = roles.login()
    _ = made.execute(f'ALTER ROLE {quoted(login.name)} NOINHERIT')  # or else it counts as the owner
    roles.grant(filled.builder, login.name)
    roles.may_read(filled.schema, login.name)
    _ = made.execute(f'GRANT UPDATE ON ALL TABLES IN SCHEMA {filled.schema} TO {quoted(login.name)}')
    for table in ('catalog', 'builds'):
        _ = made.execute(f'ALTER TABLE {filled.schema}.{table} ENABLE ROW LEVEL SECURITY')
    before = PostgresStore(made.connect, filled.schema, role=filled.builder).read_catalog()
    assert before is not None

    def lend(at: str) -> Callable[[], Any]:
        return interrupted(made, at, 'COMMIT', address=login.address)

    for at, call in {
        'UPDATE': lambda store: store.replace_catalog('another', before.version),
        'SELECT totals': lambda store: store.counts(BUILD),
    }.items():
        with pytest.raises(StoreRoleError):
            _ = call(PostgresStore(lend(at), filled.schema, role=filled.builder))


class Sharing:
    """A connection that several calls share, behind a wrapper that does not show which one it is."""

    def __init__(self, connection: Any, before: Callable[[str], None] = lambda _: None) -> None:
        self._connection = connection
        self._before = before
        self.commit = connection.commit
        self.rollback = connection.rollback

    def cursor(self) -> Any:
        return WatchedCursor(self._connection.cursor(), self._before)

    def close(self) -> None:
        pass


@pytest.mark.parametrize('kind', ['psycopg', 'pg8000'])
def test_a_transaction_does_not_end_inside_of_another_one_on_its_connection(
    made: Server, roles: Roles, filled: Collection, kind: str
) -> None:
    """The first call reads after a second one has begun with another role. A third one, with the role of the first,
    must not make this look right."""
    shared = driver(kind, made.address, 'tsi', {})()
    later = [
        PostgresStore(lambda: Sharing(shared), filled.schema, role=role).words(BUILD, ['alpha'], ALL)
        for role in (roles.stranger(filled.builder), filled.builder)
    ]
    waiting = list(later)

    def before(query: str) -> None:
        while query.startswith('SELECT format') and waiting:
            _ = next(waiting.pop(0))

    store = PostgresStore(lambda: Sharing(shared, before), filled.schema, role=filled.builder)

    with closing(shared), closing(later[0]), closing(later[1]), pytest.raises(StoreRoleError):
        _ = store.read_catalog()


@pytest.mark.parametrize('call', ['read', 'write'])
@pytest.mark.parametrize('kind', ['psycopg', 'psycopg2', 'pg8000'])
def test_a_transaction_does_not_begin_inside_of_another_one(
    made: Server, roles: Roles, filled: Collection, kind: str, call: str
) -> None:
    """The later calls did their rollback before the first one began. One with another role begins before the first
    one works on the data, and one with its role after that, so that the end of the first one looks right."""
    shared = driver(kind, made.address, 'tsi', {})()

    def joining() -> Any:
        lent = Sharing(shared)
        lent.rollback = lambda: None
        return lent

    begins = {('SELECT format', 'UPDATE'): roles.stranger(filled.builder), ('RELEASE',): filled.builder}
    later: list[Generator[object]] = []

    def before(query: str) -> None:
        for at in [at for at in begins if query.startswith(at)]:
            rows = PostgresStore(joining, filled.schema, role=begins.pop(at)).embedded(BUILD)
            later.append(rows)
            with suppress(IndexStorageError):
                _ = next(rows)

    right = PostgresStore(made.connect, filled.schema, role=filled.builder)
    kept_before = right.read_catalog()
    assert kept_before is not None
    store = PostgresStore(lambda: Sharing(shared, before), filled.schema, role=filled.builder)
    calls: dict[str, Callable[[], object]] = {
        'read': store.read_catalog,
        'write': lambda: store.replace_catalog('another', kept_before.version),
    }

    with closing(shared), pytest.raises(IndexStorageError):
        _ = calls[call]()

    assert later
    assert right.read_catalog() == kept_before


@pytest.mark.parametrize('reading', ['embedded', 'words'])
@pytest.mark.parametrize('kind', ['psycopg', 'psycopg2', 'pg8000'])
def test_a_piece_is_not_given_out_of_the_transaction_of_another_call(
    made: Server, roles: Roles, filled: Collection, kind: str, reading: str
) -> None:
    """A second call begins with another role before the first one reads its piece, and ends. A third one begins with
    the role of the first before that one looks."""
    shared = driver(kind, made.address, 'tsi', {})()
    piece, read = {'embedded': PIECES['embedded'], 'words': ('DECLARE', PIECES['words'][1])}[reading]
    others = [roles.stranger(filled.builder), filled.builder]
    later: list[Generator[object]] = []

    def before(query: str) -> None:
        if (
            not query.startswith((piece, 'SHOW role', 'RELEASE', 'SAVEPOINT')[: 1 if len(others) > 1 else 4])
            or not others
        ):
            return
        for rows in later:
            rows.close()
        later.append(PostgresStore(lambda: Sharing(shared), filled.schema, role=others.pop(0)).embedded(BUILD))
        _ = next(later[-1])

    rows = read(PostgresStore(lambda: Sharing(shared, before), filled.schema, role=filled.builder))

    with closing(shared), closing(rows), pytest.raises(StoreRoleError):
        _ = next(rows)

    assert not others


class Late(Sharing):
    """A call that has already sent the beginning of its start, before another call began on the same connection.

    The driver has refused its first message, without a state of the server. What it sends now comes late.
    """

    def __init__(self, connection: Any) -> None:
        super().__init__(connection)
        self.rollback = lambda: None

    def cursor(self) -> Any:
        return LateCursor(self._connection.cursor(), lambda _: None)


class LateCursor(WatchedCursor):
    def execute(self, query: str, values: Any = ()) -> None:
        if ';' in query:
            raise psycopg.ProgrammingError('no results to fetch')
        if query.startswith('SET LOCAL ROLE'):
            super().execute(query, values)

    def fetchone(self) -> Any:
        return ['UTF8']


def test_no_part_of_a_start_comes_alone_into_the_transaction_of_another_call(
    made: Server, roles: Roles, filled: Collection
) -> None:
    shared = driver('pg8000', made.address, 'tsi', {})()
    late = {'SELECT format': roles.stranger(filled.builder), 'RELEASE': filled.builder}
    ran_as: list[str] = []

    def before(query: str) -> None:
        for at in [at for at in late if query.startswith(at)]:
            with suppress(IndexStorageError):
                _ = PostgresStore(lambda: Late(shared), filled.schema, role=late.pop(at)).read_catalog()
            if at == 'SELECT format':
                ran_as.append(session(shared)[0])

    with closing(shared):
        _ = PostgresStore(lambda: Sharing(shared, before), filled.schema, role=filled.builder).read_catalog()

    assert not late
    assert ran_as == [filled.builder]


def test_a_connection_that_commits_after_each_statement_changes_nothing(made: Server, filled: Collection) -> None:
    right = PostgresStore(made.connect, filled.schema, role=filled.builder)
    before = right.read_catalog()
    assert before is not None
    connection = connect(made.address)
    # Before each statement is after the one before it.
    store = PostgresStore(
        lambda: Sharing(connection, lambda _: connection.commit()), filled.schema, role=filled.builder
    )

    with closing(connection), pytest.raises(StoreRoleError):
        _ = store.replace_catalog('another', before.version)

    assert right.read_catalog() == before


class Interrupting:
    """Ctrl-C at one line of the module that takes the connection. ``passed`` counts these lines."""

    def __init__(self, at: int) -> None:
        self._at = at
        self.passed = 0

    def __call__(self, frame: Any, event: str, _argument: object) -> Any:
        if not frame.f_code.co_filename.endswith('postgres_connection.py'):
            return None
        self.passed += event == 'line'
        if event == 'line' and self.passed == self._at:
            raise KeyboardInterrupt
        return self


@contextmanager
def traced(interrupting: Interrupting) -> Iterator[None]:
    before = sys.gettrace()
    sys.settrace(interrupting)
    try:
        with suppress(KeyboardInterrupt):
            yield
    finally:
        sys.settrace(before)


# One of the interrupts comes in a function that Python calls itself, and then says only that it ignores it.
@pytest.mark.filterwarnings('ignore::pytest.PytestUnraisableExceptionWarning')
def test_an_interrupt_anywhere_in_a_call_leaves_its_connection_usable(made: Server, filled: Collection) -> None:
    lent = kept(connect(made.address))
    store = PostgresStore(lent, filled.schema, role=filled.builder)
    counting = Interrupting(0)
    with traced(counting):
        _ = store.read_catalog()
    assert counting.passed > 100

    for line in range(1, counting.passed + 1):
        with traced(Interrupting(line)):
            _ = store.read_catalog()
        _ = gc.collect()  # what the interrupt has left
        lent().rollback()

        assert store.read_catalog() is not None, line
