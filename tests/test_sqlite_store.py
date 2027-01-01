"""What only the SQLite store promises: its file, its directory, damage, processes and the served copy.

The conformance suite holds the promises of every store. Damage is made with SQL, as an outside writer would.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from contextlib import ExitStack
from contextlib import closing
from dataclasses import replace
from functools import partial
import gc
import gzip
import math
import multiprocessing
import os
from pathlib import Path
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import traceback
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override

import numpy as np
import pytest

from index_subject import PROFILE
from index_subject import RELEASE
from index_subject import Model
from index_subject import built as indexed
from index_subject import counted_by
from index_subject import opened
from index_subject import record as source_record
from index_subject import records
from index_subject import served
from store_contract import ALL
from store_contract import BUILD
from store_contract import EVERY
from store_contract import OTHER_BUILD
from store_contract import READS
from store_contract import SAMPLE
from store_contract import built
from store_contract import cell
from store_contract import hits
from store_contract import layout
from store_contract import pack
from store_contract import record
from store_contract import table
from terminology_semantic_index.catalog import Counts
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.fusion import MODES
from terminology_semantic_index.searching import MOST_ATTRIBUTES
from terminology_semantic_index.sqlite_errors import storage_errors
from terminology_semantic_index.sqlite_scan import require_right_products
from terminology_semantic_index.sqlite_store import SCHEMA_VERSION
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import CatalogConflictError
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import Layout
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.store import RecordRow

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Sequence
    from multiprocessing.connection import Connection
    from multiprocessing.synchronize import Barrier

    from terminology_semantic_index.embeddings import Similarity

OPERATIONS_DOC = Path(__file__).resolve().parents[1] / 'docs' / 'operations.md'
needs_permissions = pytest.mark.skipif(
    not hasattr(os, 'geteuid') or os.geteuid() == 0, reason='needs file permissions that bind this account'
)

type Operation = Callable[[SqliteStore], object]


def held(store: SqliteStore) -> None:
    with store.lease(BUILD):
        pass


def on_build(name: str) -> Operation:
    read = READS[name][0]
    return lambda store: read(store, BUILD)


CATALOG_READS: dict[str, Operation] = {
    'catalog_version': lambda store: store.catalog_version(),
    'read_catalog': lambda store: store.read_catalog(),
}
BUILD_OPERATIONS: dict[str, Operation] = {
    'create': lambda store: store.create(BUILD, layout()),
    'write': lambda store: store.write(BUILD, SAMPLE),
    'finish': lambda store: store.finish(BUILD),
    'remove': lambda store: store.remove(BUILD),
    **{name: on_build(name) for name in READS},
}
DATABASE_OPERATIONS: dict[str, Operation] = {
    **CATALOG_READS,
    'create_catalog': lambda store: store.replace_catalog('new', None),
    'replace_catalog': lambda store: store.replace_catalog('new', '1'),
    **BUILD_OPERATIONS,
}


def execute(path: Path, *statements: str) -> None:
    with closing(sqlite3.connect(path)) as conn, conn:
        for statement in statements:
            _ = conn.execute(statement).fetchall()  # a pragma takes effect only when its statement is finished


def stored_store(directory: Path) -> SqliteStore:
    """A collection with one finished build of ``SAMPLE``."""
    store = SqliteStore(directory / 'data' / 'index.sqlite3')
    built(store, SAMPLE)
    return store


# Something else at the path.


def not_a_database(path: Path) -> None:
    _ = path.write_bytes(b'this is no database\n' * 100)


def another_program(path: Path) -> None:
    execute(path, 'CREATE TABLE notes (body TEXT)', "INSERT INTO notes VALUES ('keep')")


def another_program_with_a_version(path: Path) -> None:
    another_program(path)
    execute(path, 'PRAGMA user_version = 3')


SOMETHING_ELSE = {
    'no-database': not_a_database,
    'other-program': another_program,
    'other-program-with-a-version': another_program_with_a_version,
}


@pytest.mark.parametrize('operation', DATABASE_OPERATIONS)
@pytest.mark.parametrize('content', SOMETHING_ELSE)
def test_a_file_of_something_else_is_refused_and_not_changed(tmp_path: Path, content: str, operation: str) -> None:
    path = tmp_path / 'index.sqlite3'
    SOMETHING_ELSE[content](path)
    before = path.read_bytes()

    with pytest.raises(IndexStorageError):
        _ = DATABASE_OPERATIONS[operation](SqliteStore(path))

    assert path.read_bytes() == before


def empty_file(path: Path) -> None:
    path.touch()


def database_without_tables(path: Path) -> None:
    execute(path, 'PRAGMA journal_mode = WAL', 'PRAGMA user_version = 5')


@pytest.mark.parametrize('content', [empty_file, database_without_tables])
def test_a_file_without_tables_is_a_missing_collection_that_the_first_catalog_creates(
    tmp_path: Path, content: Callable[[Path], None]
) -> None:
    path = tmp_path / 'index.sqlite3'
    content(path)
    store = SqliteStore(path)
    assert (store.catalog_version(), store.read_catalog()) == (None, None)

    version = store.replace_catalog('first', None)

    assert SqliteStore(path).read_catalog() == (version, 'first')


# Other schemas.


def older_store(directory: Path) -> Path:
    """The file that the original code wrote, of schema 6."""
    path = directory / 'old.sqlite3'
    recorded = Path(__file__).parent / 'fixtures' / 'engine' / 'schema6.sqlite3.gz'
    _ = path.write_bytes(gzip.decompress(recorded.read_bytes()))
    return path


def store_of_schema(number: int, directory: Path) -> Path:
    path = stored_store(directory).path
    execute(path, f'PRAGMA user_version = {number}')
    return path


# The numbers and not the constant: a released schema never changes its number, and 1009 is the last one before 1.0.0.
OTHER_SCHEMAS = {
    'older': (older_store, r'schema 6\b.* reads 7\. Build the index again from the source$'),
    'newer': (partial(store_of_schema, 8), r'schema 8\b.* reads 7\. Install a newer version$'),
    'development': (
        partial(store_of_schema, 1009),
        r'schema 1009\b.* reads 7\. Build the index again from the source$',
    ),
}


@pytest.mark.parametrize('operation', DATABASE_OPERATIONS)
@pytest.mark.parametrize(('make', 'message'), OTHER_SCHEMAS.values(), ids=OTHER_SCHEMAS)
def test_a_store_of_another_schema_is_refused_by_number_and_not_changed(
    tmp_path: Path, make: Callable[[Path], Path], message: str, operation: str
) -> None:
    path = make(tmp_path)
    before = path.read_bytes()

    with pytest.raises(IndexCompatibilityError, match=message):
        _ = DATABASE_OPERATIONS[operation](SqliteStore(path))

    assert path.read_bytes() == before


def left_by_a_killed_writer(source: Path, directory: Path) -> Path:
    """A copy of a database whose last change is only in its write-ahead log, as a killed writer leaves it."""
    left = directory / 'left.sqlite3'
    with closing(sqlite3.connect(source)) as writer:
        _ = writer.execute('PRAGMA journal_mode = WAL').fetchall()
        with writer:
            _ = writer.execute('CREATE TABLE late (value)')
        _ = shutil.copyfile(source, left)
        _ = shutil.copyfile(f'{source}-wal', f'{left}-wal')
    return left


def another_program_file(directory: Path) -> Path:
    path = directory / 'other.sqlite3'
    another_program(path)
    return path


LEFT_OVER = {
    'other-program': (another_program_file, IndexStorageError),
    'older-schema': (older_store, IndexCompatibilityError),
}


@pytest.mark.parametrize(('make', 'refusal'), LEFT_OVER.values(), ids=LEFT_OVER)
def test_a_refused_file_with_a_leftover_log_is_not_changed(
    tmp_path: Path, make: Callable[[Path], Path], refusal: type[Exception]
) -> None:
    path = left_by_a_killed_writer(make(tmp_path), tmp_path)
    before = path.read_bytes()

    with pytest.raises(refusal):
        _ = SqliteStore(path).read_catalog()

    assert path.read_bytes() == before


# A file that disappeared.


def answers(value: object) -> Callable[[SqliteStore, Operation], None]:
    def check(store: SqliteStore, operation: Operation) -> None:
        assert operation(store) == value

    return check


def raises(error: type[Exception]) -> Callable[[SqliteStore, Operation], None]:
    def check(store: SqliteStore, operation: Operation) -> None:
        with pytest.raises(error):
            _ = operation(store)

    return check


AFTER_LOSS: dict[str, tuple[Operation, Callable[[SqliteStore, Operation], None]]] = {
    **{name: (operation, answers(None)) for name, operation in CATALOG_READS.items()},
    'replace_catalog': (DATABASE_OPERATIONS['replace_catalog'], raises(CatalogConflictError)),
    'lease': (held, answers(None)),
    'is_abandoned': (lambda store: store.is_abandoned(BUILD), answers(True)),
    **{name: (operation, raises(IndexStorageError)) for name, operation in BUILD_OPERATIONS.items()},
}


def remove_file(path: Path) -> None:
    path.unlink()


def remove_directory(path: Path) -> None:
    shutil.rmtree(path.parent)


@pytest.mark.parametrize('lose', [remove_file, remove_directory])
@pytest.mark.parametrize('name', AFTER_LOSS)
def test_a_file_that_disappeared_is_not_made_again(tmp_path: Path, name: str, lose: Callable[[Path], None]) -> None:
    store = stored_store(tmp_path)
    lose(store.path)
    operation, check = AFTER_LOSS[name]

    check(store, operation)

    assert not store.path.exists()


# A directory that cannot be made or used.


def file_in_place(directory: Path) -> Path:
    _ = (directory / 'data').write_text('a file')
    return directory / 'data' / 'index.sqlite3'


def parent_without_write(directory: Path) -> Path:
    directory.chmod(0o555)
    return directory / 'data' / 'index.sqlite3'


def without_write(directory: Path) -> Path:
    path = stored_store(directory).path
    path.parent.chmod(0o555)
    return path


def without_any_permission(directory: Path) -> Path:
    path = stored_store(directory).path
    path.parent.chmod(0)
    return path


LOCKS: dict[str, Operation] = {'lease': held, 'is_abandoned': lambda store: store.is_abandoned(BUILD)}
FIRST: dict[str, Operation] = {'create_catalog': DATABASE_OPERATIONS['create_catalog'], 'lease': held}
UNUSABLE: list[tuple[Callable[[Path], Path], dict[str, Operation]]] = [
    (file_in_place, {**CATALOG_READS, **FIRST}),
    (parent_without_write, FIRST),
    (without_write, {'replace_catalog': DATABASE_OPERATIONS['replace_catalog'], 'lease': held}),
    (without_any_permission, {**DATABASE_OPERATIONS, **LOCKS}),
]


@pytest.fixture
def restored(tmp_path: Path) -> Iterator[Path]:
    """A directory whose permissions come back, so that pytest can remove it."""
    directory = tmp_path / 'restored'
    directory.mkdir()
    yield directory
    for one in (directory, directory / 'data'):
        if one.is_dir():
            one.chmod(0o700)


@needs_permissions
@pytest.mark.parametrize(
    ('make', 'operation'),
    [
        pytest.param(make, operation, id=f'{make.__name__}-{name}')
        for make, operations in UNUSABLE
        for name, operation in operations.items()
    ],
)
def test_an_unusable_data_directory_is_a_storage_error_that_names_the_index_file(
    restored: Path, make: Callable[[Path], Path], operation: Operation
) -> None:
    path = make(restored)

    with pytest.raises(IndexStorageError) as refused:
        _ = operation(SqliteStore(path))

    assert refused.value.location == str(path)
    assert str(path) in str(refused.value)


# Scanning records.


def test_scan_reads_each_record_payload_from_sqlite_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    written = (
        record(
            'K1',
            cell(' Zèbre\r\n ', kind=2, searched=False, vector=None),
            cell('alpha', name='alpha', searched=False, vector=None),
            cell('second of kind 2', kind=2, searched=False, vector=None),
            source='a',
            payload='{"record":  "first", "text": "café"}\n',
            attributes={'status': ('live', 'draft')},
        ),
        record(
            'K1',
            cell('gamma', kind=1, searched=False, vector=None),
            cell('beta', name='beta', searched=False, vector=None),
            source='z',
            payload='{"record": "second"}\n',
            attributes={'status': ('archived',)},
        ),
    )
    built(store, written)
    payload_reads = [0, 0]
    connect = sqlite3.connect

    def count_payloads(_cursor: sqlite3.Cursor, row: tuple[object, ...]) -> tuple[object, ...]:
        for index, expected in enumerate(written):
            payload_reads[index] += row.count(expected.payload)
        return row

    def watched(*args: Any, **options: Any) -> sqlite3.Connection:
        connection = connect(*args, **options)
        connection.row_factory = count_payloads
        return connection

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, 'connect', watched)
        scanned = tuple(store.scan(BUILD))

    assert scanned == written
    assert payload_reads == [1, 1]


# Damage.

DAMAGE_SAMPLE = (
    record(
        'K1',
        cell('alpha', name='alpha'),
        cell('beta', kind=1),
        cell('gamma', kind=2, vector=None),
        attributes={'status': ('live',)},
    ),
    record('K2', cell('delta', name='delta'), cell('epsilon', kind=1, searched=False, vector=None)),
)
WORDS = ['alpha', 'gamma']
LIVE = Filter(any_of={'status': ('live',)})
SEARCHES: dict[str, Operation] = {
    'counts': lambda store: store.counts(BUILD),
    'read': lambda store: store.read(BUILD, [RecordId('K1', 's')]),
    'scan': lambda store: list(store.scan(BUILD)),
    'exact': lambda store: store.exact(BUILD, 'alpha', ALL, EVERY),
    'words': lambda store: hits(store, *WORDS),
    'total': lambda store: store.total(BUILD, WORDS, None, ALL),
    'candidates': lambda store: table(store, WORDS),
    'vector-only': lambda store: table(store),  # noqa: PLW0108 - table takes more than the store
    'filtered': lambda store: hits(store, *WORDS, condition=LIVE),
    'read_catalog': lambda store: store.read_catalog(),
    'embedded': lambda store: list(store.embedded(BUILD)),
}
JOINED = ('counts', 'scan', 'exact', 'words', 'total', 'candidates')
SCORED = ('candidates', 'vector-only')

type Damage = Callable[[Path], None]


def sql(*statements: str) -> Damage:
    def damage(path: Path) -> None:
        execute(path, *(statement.replace('{build}', BUILD) for statement in statements))

    return damage


def unsearched(path: Path, *statements: tuple[str, tuple[object, ...]]) -> None:
    with closing(sqlite3.connect(path)) as conn, conn:
        _ = conn.execute('PRAGMA writable_schema = ON')
        for statement, values in statements:
            _ = conn.execute(statement, values)


def behind_an_index(path: Path, index: str, change: Damage) -> None:
    """Change a table while SQLite does not see the index, which then no longer agrees with the table."""
    with closing(sqlite3.connect(path)) as conn:
        entry = conn.execute('SELECT * FROM sqlite_schema WHERE name = ?', (index,)).fetchone()
    unsearched(path, ('DELETE FROM sqlite_schema WHERE name = ?', (index,)))
    change(path)
    unsearched(path, ('INSERT INTO sqlite_schema VALUES (?, ?, ?, ?, ?)', entry))


def entry_without_row(index: str, delete: str) -> Damage:
    return lambda path: behind_an_index(path, index, sql(delete))


def row_without_entry(index: str, name: str, where: str) -> Damage:
    """Take the row out with its index entry, and put it back while the index is hidden."""

    def damage(path: Path) -> None:
        with closing(sqlite3.connect(path)) as conn, conn:
            row = conn.execute(f'SELECT * FROM {name} WHERE {where}').fetchone()  # noqa: S608
            _ = conn.execute(f'DELETE FROM {name} WHERE {where}')  # noqa: S608
        marks = ', '.join('?' * len(row))

        def put_back(file: Path) -> None:
            unsearched(file, (f'INSERT INTO {name} VALUES ({marks})', row))  # noqa: S608

        behind_an_index(path, index, put_back)

    return damage


def vector_of_k1(value: str) -> Damage:
    return sql(f"UPDATE vectors SET vector = {value} WHERE record = (SELECT id FROM records WHERE key = 'K1')")  # noqa: S608


def non_finite(value: float) -> Damage:
    packed = pack((value, 0.0, 0.0, 1.0, 0.0, 0.0)).hex()
    return vector_of_k1(f"x'{packed}'")


def slot_of_alpha(slot: int) -> Damage:
    return sql(f"UPDATE fields SET slot = {slot} WHERE text = 'alpha'")  # noqa: S608


K1 = "key = 'K1'"
ALPHA = "text = 'alpha'"
GAMMA = "text = 'gamma'"
VECTORS_OF_K1 = "record = (SELECT id FROM records WHERE key = 'K1')"
DAMAGE: dict[str, tuple[Damage, tuple[str, ...]]] = {
    'lost-record': (sql(f'DELETE FROM records WHERE {K1}'), ('counts',)),  # noqa: S608
    'lost-searched-field': (sql(f'DELETE FROM fields WHERE {ALPHA}'), ('counts',)),  # noqa: S608
    'lost-vectors': (sql(f'DELETE FROM vectors WHERE {VECTORS_OF_K1}'), ('counts', *SCORED)),  # noqa: S608
    'lost-fields': (sql(f'DELETE FROM fields WHERE {VECTORS_OF_K1}'), ('counts', 'scan')),  # noqa: S608
    'lost-word-index': (sql('DELETE FROM fts_{build}_idx'), ('counts',)),
    'empty-word-settings': (sql('DELETE FROM fts_{build}_config'), ('counts', 'words', 'total', 'candidates')),
    'attribute-index-kept-entry': (entry_without_row('attributes_value', 'DELETE FROM attributes'), ('counts',)),
    'lost-word-settings': (sql('DROP TABLE fts_{build}_config'), ('counts', 'words', 'total', 'candidates')),
    'lost-word-entry': (
        sql(f'DELETE FROM fts_{{build}} WHERE rowid = (SELECT id FROM fields WHERE {ALPHA})'),  # noqa: S608
        ('counts',),
    ),
    'no-records-table': (sql('DROP TABLE records'), ('read', *JOINED, 'vector-only')),
    'no-fields-table': (sql('DROP TABLE fields'), (*JOINED, 'vector-only')),
    'no-vectors-table': (sql('DROP TABLE vectors'), ('counts', *SCORED)),
    'no-word-table': (sql('DROP TABLE fts_{build}'), ('counts', 'words', 'total', 'candidates')),
    'no-attributes-table': (sql('DROP TABLE attributes'), ('scan', 'filtered')),
    'no-builds-table': (sql('DROP TABLE builds'), ('read', *JOINED)),
    'no-catalog-row': (sql('DELETE FROM catalog'), ('read_catalog',)),
    'no-record-index': (sql('DROP INDEX records_identity'), ('counts',)),
    'no-plain-index': (sql('DROP INDEX fields_plain'), ('candidates',)),
    'no-catalog-table': (sql('DROP TABLE catalog'), ('read_catalog',)),
    'short-vector': (vector_of_k1("x'0000'"), SCORED),
    'long-vector': (vector_of_k1('zeroblob(28)'), SCORED),
    'empty-vector': (vector_of_k1("x''"), SCORED),
    'nan': (non_finite(math.nan), SCORED),
    'infinity': (non_finite(math.inf), SCORED),
    'slot-past-the-end': (slot_of_alpha(2), ('candidates',)),
    'slot-far-away': (slot_of_alpha(99), ('candidates',)),
    'slot-negative': (slot_of_alpha(-2), ('candidates',)),
    'kind-too-large': (sql('UPDATE fields SET kind = 300 WHERE slot IS NULL'), SCORED),
    'words-too-many-to-add': (sql(f'UPDATE fields SET searched = {2**63 - 1} WHERE {ALPHA}'), ('counts',)),  # noqa: S608
    'unknown-similarity': (sql("UPDATE builds SET similarity = 'x'"), SCORED),
    'width-zero': (sql('UPDATE builds SET dimensions = 0'), ('embedded',)),
    'width-too-large': (sql('UPDATE builds SET dimensions = 1 << 62'), ('embedded',)),
    'record-index-lost-entry': (row_without_entry('records_identity', 'records', K1), ('counts', *SCORED)),
    'record-index-kept-entry': (
        entry_without_row('records_identity', f'DELETE FROM records WHERE {K1}'),  # noqa: S608
        ('counts',),
    ),
    'field-index-lost-entry': (row_without_entry('fields_record', 'fields', ALPHA), ('counts',)),
    'field-index-kept-entry': (entry_without_row('fields_record', f'DELETE FROM fields WHERE {ALPHA}'), ('counts',)),  # noqa: S608
    'plain-index-lost-entry': (row_without_entry('fields_plain', 'fields', GAMMA), ('candidates',)),
    'plain-index-kept-entry': (
        entry_without_row('fields_plain', f'DELETE FROM fields WHERE {GAMMA}'),  # noqa: S608
        ('candidates', 'vector-only'),
    ),
    'vector-index-lost-entry': (row_without_entry('vectors_build', 'vectors', VECTORS_OF_K1), ('counts',)),
    'vector-index-kept-entry': (
        entry_without_row('vectors_build', f'DELETE FROM vectors WHERE {VECTORS_OF_K1}'),  # noqa: S608
        ('counts',),
    ),
}


def test_a_damaged_index_on_the_names_of_the_builds_hides_no_build(tmp_path: Path) -> None:
    """One wrong byte in it led to build 0, which has no rows: a search by words found nothing, without an error."""
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, DAMAGE_SAMPLE)
    right = {name: search(store) for name, search in SEARCHES.items()}
    content = store.path.read_bytes()
    entry = b'\x03\x4d%c' + BUILD.encode()  # its header has 3 bytes: a text of 32 characters, and the number 1 or 0
    assert content.count(entry % 9) == 1

    _ = store.path.write_bytes(content.replace(entry % 9, entry % 8))

    assert {name: search(store) for name, search in SEARCHES.items()} == right


def test_a_damaged_index_on_the_names_of_the_builds_never_removes_another_build(tmp_path: Path) -> None:
    """An activation removes old builds by itself, and one wrong byte would lead it to the one that serves."""
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, DAMAGE_SAMPLE)
    right = {name: search(store) for name, search in SEARCHES.items()}
    store.create(OTHER_BUILD, layout())
    store.write(OTHER_BUILD, DAMAGE_SAMPLE)
    store.finish(OTHER_BUILD)
    content = store.path.read_bytes()
    entry = b'\x03\x4d\x01' + OTHER_BUILD.encode()  # and then the number of the build
    assert content.count(entry + b'\x02') == 1
    _ = store.path.write_bytes(content.replace(entry + b'\x02', entry + b'\x01'))

    store.remove(OTHER_BUILD)

    assert {name: search(store) for name, search in SEARCHES.items()} == right
    with pytest.raises(BuildGoneError):
        _ = store.counts(OTHER_BUILD)


@pytest.mark.parametrize(
    ('damage', 'operation'),
    [
        pytest.param(damage, operation, id=f'{name}-{operation}')
        for name, (damage, operations) in DAMAGE.items()
        for operation in operations
    ],
)
def test_damage_in_a_finished_build_is_a_storage_error(tmp_path: Path, damage: Damage, operation: str) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, DAMAGE_SAMPLE)
    _ = SEARCHES[operation](store)  # the healthy build answers
    damage(store.path)

    with pytest.raises(IndexStorageError) as refused:
        _ = SEARCHES[operation](store)

    assert refused.value.location == str(store.path)


@pytest.mark.parametrize(
    ('damage', 'operation', 'said'),
    [
        ('kind-too-large', 'candidates', 'unknown kind'),
        ('width-too-large', 'embedded', 'width of the vectors'),
        ('unknown-similarity', 'candidates', 'similarity of the vectors'),
    ],
)
def test_the_error_for_an_impossible_number_says_what_it_is(
    tmp_path: Path, damage: str, operation: str, said: str
) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, DAMAGE_SAMPLE)
    DAMAGE[damage][0](store.path)

    with pytest.raises(IndexStorageError, match=said):
        _ = SEARCHES[operation](store)


def test_a_file_of_a_format_that_sqlite_does_not_know_is_a_storage_error(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, DAMAGE_SAMPLE)
    content = store.path.read_bytes()
    store.path.write_bytes(content[:44] + (5).to_bytes(4, 'big') + content[48:])  # the format of the schema

    with pytest.raises(IndexStorageError, match=r'^unsupported file format') as refused:
        _ = store.read_catalog()

    assert refused.value.location == str(store.path)


# One changed byte or two in the statements that SQLite keeps in the file. A statement of the store then meets a name
# that is not there, or the table of the words cannot be opened.
@pytest.mark.parametrize(
    ('stored', 'damaged', 'said'),
    [
        (b'tablefieldsfields', b'table\xfb\xc0eldsfields', 'not valid UTF-8'),
        (b'payload TEXT', b'paylobd TEXT', 'no such column'),
        (b'fts5(words', b'fts6(words', 'no such module'),
        (b"= 'ascii'", b"= 'arcii'", 'no such tokenizer'),
        (b"tokenize = 'ascii'", b"tokenjze = 'ascii'", 'unrecognized option'),
        (b"tokenize = 'ascii'", b"token\xf9ze = 'ascii'", 'not valid UTF-8'),
        (b"tokenize = 'ascii'", b"tokenize < 'ascii'", 'parse error in'),
        (b'fts5(words', b'fts4(words', 'unknown tokenizer'),
        (b'fts5(words', b'fts5(wo ds', 'unrecognized column option'),
    ],
)
def test_a_damaged_statement_of_the_schema_is_a_storage_error(
    tmp_path: Path, stored: bytes, damaged: bytes, said: str
) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, DAMAGE_SAMPLE)
    content = store.path.read_bytes()
    assert content.count(stored) == 1
    store.path.write_bytes(content.replace(stored, damaged))

    with pytest.raises(IndexStorageError, match=said) as refused:
        _ = [SEARCHES[operation](store) for operation in ('scan', 'words')]

    assert refused.value.location == str(store.path)
    assert (refused.value.__cause__ is None) == (said == 'not valid UTF-8')  # the cause would quote the name


def test_a_table_that_lost_a_column_takes_no_record(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, DAMAGE_SAMPLE)
    execute(store.path, 'ALTER TABLE builds RENAME COLUMN dimensions TO dimensiont')

    with pytest.raises(IndexStorageError, match='has no column named dimensions'):
        store.create('ab' * 16, layout())


def test_an_error_of_the_text_that_a_caller_decodes_is_no_damage(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, DAMAGE_SAMPLE)

    with pytest.raises(UnicodeDecodeError):
        _ = store.read(BUILD, (RecordId(key.decode(), 's') for key in (b'K1', b'\xff')))


def test_a_sqlite_without_fts5_reports_the_missing_capability(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class WithoutFts(sqlite3.Connection):
        @override
        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            if sql.startswith('CREATE VIRTUAL TABLE') and 'USING fts5' in sql:
                raise sqlite3.OperationalError('no such module: fts5')
            return super().execute(sql, parameters)

    store = SqliteStore(tmp_path / 'index.sqlite3')
    with monkeypatch.context() as without:
        without.setattr(sqlite3, 'connect', partial(sqlite3.connect, factory=WithoutFts))
        with pytest.raises(IndexCapabilityError, match='FTS5') as refused:
            built(store, SAMPLE)
    assert refused.value.code == 'missing_capability'

    built(store, SAMPLE)
    assert store.counts(BUILD).records == len(SAMPLE)


def test_a_sqlite_without_a_json_function_is_no_damage(tmp_path: Path) -> None:
    """Somebody who is told that the store is damaged would replace a good one."""
    missing = 'no such function: json_object'
    with pytest.raises(sqlite3.OperationalError, match=missing), storage_errors(tmp_path):
        raise sqlite3.OperationalError(missing)


@pytest.mark.parametrize('operation', SCORED)
@pytest.mark.parametrize('value', [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize('similarity', ['cosine', 'dot'])
def test_a_vector_that_is_not_finite_is_a_storage_error_that_says_so(
    tmp_path: Path, similarity: Similarity, value: float, operation: str
) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, DAMAGE_SAMPLE, similarity=similarity)
    non_finite(value)(store.path)

    with pytest.raises(IndexStorageError, match=r'^Stored vectors contain non-finite values \('):
        _ = SEARCHES[operation](store)


@pytest.mark.parametrize(
    'lost',
    [
        "DELETE FROM fields WHERE text = 'epsilon'",
        "UPDATE fields SET name = NULL WHERE text = 'alpha'",
        "DELETE FROM attributes WHERE name = 'status'",
    ],
    ids=['field', 'name', 'attribute'],
)
def test_counts_notices_rows_that_were_lost_without_a_trace(tmp_path: Path, lost: str) -> None:
    """Nothing in the file contradicts the loss, except the numbers from the end of the build."""
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, DAMAGE_SAMPLE)

    execute(store.path, lost)

    with pytest.raises(IndexStorageError):
        _ = store.counts(BUILD)


# Text of the store that is in no line of this file, so that a traceback cannot print it from the source.
STORED = bytes.fromhex('7a713773746f726564').decode()
UNDECODABLE = "X'7a713773746f726564ff'"
BAD_TEXT = {
    'records.payload': ('read', 'scan'),
    'records.key': ('scan', 'exact', 'words', 'candidates'),
    'records.source': ('scan', 'exact', 'words', 'candidates'),
    'fields.text': ('scan',),
    'fields.name': ('scan',),
    'attributes.value': ('scan',),
    'catalog.document': ('read_catalog',),
}


@pytest.mark.parametrize(
    ('column', 'operation'),
    [(column, operation) for column, operations in BAD_TEXT.items() for operation in operations],
)
def test_text_that_is_not_utf_8_is_a_storage_error_that_does_not_repeat_it(
    tmp_path: Path, column: str, operation: str
) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, DAMAGE_SAMPLE)
    name, field = column.split('.')
    execute(store.path, f'UPDATE {name} SET {field} = CAST({UNDECODABLE} || {field} AS TEXT)')  # noqa: S608

    with pytest.raises(IndexStorageError, match='not valid UTF-8') as refused:
        _ = SEARCHES[operation](store)

    assert STORED not in ''.join(traceback.format_exception(refused.value))


# Processes.

PROCESSES = 4


def create_at_once(path: Path, document: str, barrier: Barrier, answer: Connection) -> None:
    store = SqliteStore(path)
    _ = barrier.wait(timeout=60)
    try:
        _ = store.replace_catalog(document, None)
    except CatalogConflictError:
        answer.send('conflict')
    except Exception as error:  # reported to the test, which fails on it
        answer.send(repr(error))
    else:
        answer.send('won')


def test_of_first_catalogs_from_several_processes_exactly_one_wins(tmp_path: Path) -> None:
    path = tmp_path / 'data' / 'index.sqlite3'
    context = multiprocessing.get_context('spawn')
    barrier = context.Barrier(PROCESSES)
    pipes = [context.Pipe(duplex=False) for _ in range(PROCESSES)]
    workers = [
        context.Process(target=create_at_once, args=(path, f'from {one}', barrier, pipes[one][1]))
        for one in range(PROCESSES)
    ]
    for worker in workers:
        worker.start()

    outcomes = [receive.recv() if receive.poll(60) else 'no answer' for receive, _ in pipes]
    for worker in workers:
        worker.join(timeout=60)

    assert sorted(outcomes) == ['conflict'] * (PROCESSES - 1) + ['won']
    store = SqliteStore(path)
    stored = store.read_catalog()
    assert stored is not None
    assert stored.document == f'from {outcomes.index("won")}'
    built(store, SAMPLE)
    assert store.counts(BUILD) == Counts(records=2, fields=3, vectors=2)


def build_until_killed(path: Path, ready: Connection, never: Connection) -> None:
    with SqliteStore(path).lease(BUILD):
        ready.send('held')
        _ = never.recv()


def test_a_build_is_abandoned_when_its_builder_is_killed_and_not_before(tmp_path: Path) -> None:
    store = stored_store(tmp_path)
    context = multiprocessing.get_context('spawn')
    ready, sends_ready = context.Pipe(duplex=False)
    never, _keeps_open = context.Pipe(duplex=False)
    builder = context.Process(target=build_until_killed, args=(store.path, sends_ready, never))
    builder.start()
    try:
        assert ready.poll(60) and ready.recv() == 'held'
        assert store.is_abandoned(BUILD) is False
    finally:
        builder.kill()  # SIGKILL: no cleanup of the builder runs
        builder.join(timeout=60)

    assert store.is_abandoned(BUILD) is True


# The permissions of the files.


@pytest.mark.parametrize(('umask', 'mode'), [('077', 0o600), ('022', 0o644)])
def test_every_file_of_a_build_has_the_permissions_of_the_umask(tmp_path: Path, umask: str, mode: int) -> None:
    """In a process of its own, because the umask belongs to all threads. The log is there as long as it is open."""
    path = tmp_path / 'index.sqlite3'
    program = f"""
import os, pathlib, sys
os.umask(0o{umask})
sys.path.insert(0, {str(Path(__file__).parent)!r})
from store_contract import BUILD, SAMPLE, built
from terminology_semantic_index.sqlite_store import SqliteStore

store = SqliteStore(pathlib.Path({str(path)!r}))
with store.lease(BUILD):
    built(store, SAMPLE)
    rows = store.scan(BUILD)
    next(rows)
    for one in sorted(pathlib.Path({str(tmp_path)!r}).iterdir()):
        print(one.name.replace(BUILD, 'BUILD'), oct(one.stat().st_mode & 0o777))
"""
    ran = subprocess.run([sys.executable, '-c', program], capture_output=True, text=True, check=True, timeout=60)  # noqa: S603

    shown = dict(line.split(' ') for line in ran.stdout.splitlines())
    assert {'index.sqlite3', 'index.sqlite3-wal', 'index.sqlite3-shm', 'index.sqlite3.BUILD.lease'} <= set(shown)
    assert set(shown.values()) == {oct(mode)}


# The served copy.


def documented_copy(source: Path, target: Path) -> None:
    """Run the copy command of the documentation, with the paths of this test."""
    documented = OPERATIONS_DOC.read_text('utf-8')
    (command,) = re.findall(r'^ *python (-m sqlite3 .*VACUUM INTO.*)$', documented, re.MULTILINE)
    arguments = shlex.split(command)
    paths = {'/build/index.sqlite3': str(source), '/release/new/index.sqlite3': str(target)}
    for old, new in paths.items():
        assert any(old in argument for argument in arguments), old
        arguments = [argument.replace(old, new) for argument in arguments]
    _ = subprocess.run([sys.executable, *arguments], check=True, timeout=60)  # noqa: S603 - the project's own docs


def every_read(store: SqliteStore) -> dict[str, object]:
    reads: dict[str, object] = {name: read(store, BUILD) for name, (read, _) in READS.items()}
    reads.update({name: read(store) for name, read in CATALOG_READS.items()})
    return reads


@needs_permissions
def test_the_documented_copy_serves_every_read_without_write_permission(tmp_path: Path, restored: Path) -> None:
    store = stored_store(tmp_path)
    copy = restored / 'data' / 'index.sqlite3'
    copy.parent.mkdir()
    documented_copy(store.path, copy)
    before = copy.read_bytes()
    copy.chmod(0o444)
    copy.parent.chmod(0o555)

    assert every_read(SqliteStore(copy)) == every_read(store)
    assert list(copy.parent.iterdir()) == [copy]
    assert copy.read_bytes() == before


# Builds in one file.

OTHER_ROWS = tuple(
    record(
        f'N{one}',
        cell('alpha alpha beta', name='alpha'),
        cell('gamma', kind=2, vector=None),
        attributes={'status': ('live',)},
    )
    for one in range(20)
)


def test_another_build_does_not_change_the_word_scores(tmp_path: Path) -> None:
    store = stored_store(tmp_path)
    before = hits(store, 'alpha', 'gamma')
    assert before

    store.create(OTHER_BUILD, layout())
    store.write(OTHER_BUILD, OTHER_ROWS)
    written = hits(store, 'alpha', 'gamma')
    store.finish(OTHER_BUILD)
    finished = hits(store, 'alpha', 'gamma')
    store.remove(OTHER_BUILD)

    assert (written, finished, hits(store, 'alpha', 'gamma')) == (before, before, before)


def dump(path: Path) -> list[str]:
    """Every table of the file with every row, except the counter that keeps numbers of builds from coming back."""
    with closing(sqlite3.connect(path)) as conn:
        return [line for line in conn.iterdump() if not line.startswith('INSERT INTO "sqlite_sequence"')]


@pytest.mark.parametrize('finished', [True, False], ids=['finished', 'open'])
def test_remove_leaves_no_row_and_no_table_of_the_build(tmp_path: Path, finished: bool) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, DAMAGE_SAMPLE)  # with attributes and fields without a vector, which have to stay
    before = dump(store.path)
    store.create(OTHER_BUILD, layout())
    store.write(OTHER_BUILD, OTHER_ROWS)
    if finished:
        store.finish(OTHER_BUILD)

    store.remove(OTHER_BUILD)

    assert dump(store.path) == before


# Refused arguments.


@pytest.mark.parametrize('length', [0, 8, 11, 16])
@pytest.mark.parametrize('rows', [SAMPLE, ()], ids=['records', 'no-records'])
def test_a_query_vector_of_another_length_is_incompatible(
    tmp_path: Path, rows: tuple[object, ...], length: int
) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, SAMPLE if rows else ())

    with pytest.raises(IndexCompatibilityError):
        _ = store.candidates(BUILD, ['alpha'], bytes(length), ALL)


BAD_IDS = {
    'sql': "0'; DROP TABLE records; --",
    'upper-case': 'A' * 32,
    'line-end': BUILD + '\n',
}


def lease_of(store: SqliteStore, build: str) -> None:
    with store.lease(build):
        pass


BY_ID: dict[str, Callable[[SqliteStore, str], object]] = {
    'lease': lease_of,
    'is_abandoned': lambda store, build: store.is_abandoned(build),
    'create': lambda store, build: store.create(build, layout()),
    'write': lambda store, build: store.write(build, SAMPLE),
    'finish': lambda store, build: store.finish(build),
    'remove': lambda store, build: store.remove(build),
    **{name: read for name, (read, _) in READS.items()},
}


@pytest.mark.parametrize('build', BAD_IDS.values(), ids=BAD_IDS)
@pytest.mark.parametrize('operation', BY_ID)
def test_a_build_id_of_another_form_is_a_value_error_and_changes_nothing(
    tmp_path: Path, operation: str, build: str
) -> None:
    store = stored_store(tmp_path)
    before = (dump(store.path), sorted(tmp_path.rglob('*')))

    with pytest.raises(ValueError, match='32 lowercase hexadecimal'):
        _ = BY_ID[operation](store, build)

    assert (dump(store.path), sorted(tmp_path.rglob('*'))) == before


# What an operator reads, and errors that are not about the store.


def lose(*statements: str) -> Callable[[SqliteStore], None]:
    return lambda store: sql(*statements)(store.path)


def replaced_by(make: Callable[[Path], None]) -> Callable[[SqliteStore], None]:
    def replace_file(store: SqliteStore) -> None:
        store.path.unlink()
        make(store.path)

    return replace_file


def nothing(_: SqliteStore) -> None: ...


MESSAGES: dict[str, tuple[Callable[[SqliteStore], None], Operation, str]] = {
    'other-program': (
        replaced_by(another_program),
        CATALOG_READS['read_catalog'],
        'The file is a database of something else, not an index store',
    ),
    'no-catalog': (lose('DELETE FROM catalog'), CATALOG_READS['read_catalog'], 'The store has lost its catalog'),
    'second-creation': (
        nothing,
        lambda store: store.replace_catalog('new', None),
        'The collection exists already',
    ),
    'stale-version': (
        nothing,
        lambda store: store.replace_catalog('new', '9'),
        'The catalog changed since it was read',
    ),
    'no-collection': (
        lambda store: store.path.unlink(),
        lambda store: store.replace_catalog('new', '1'),
        'The collection does not exist',
    ),
    'second-build': (nothing, BUILD_OPERATIONS['create'], f'Build {BUILD} exists already'),
    'late-write': (nothing, BUILD_OPERATIONS['write'], f'Build {BUILD} is finished and takes no more records'),
    'unknown-build': (
        nothing,
        lambda store: store.counts(OTHER_BUILD),
        f'The store holds no build {OTHER_BUILD}',
    ),
    'write-to-unknown-build': (
        nothing,
        lambda store: store.write(OTHER_BUILD, SAMPLE),
        f'The store holds no build {OTHER_BUILD}',
    ),
    'lost-rows': (
        lose("DELETE FROM records WHERE key = 'K1'"),
        BUILD_OPERATIONS['counts'],
        f'The rows of build {BUILD} do not match each other',
    ),
    'lost-everywhere': (
        lose("UPDATE fields SET name = NULL WHERE text = 'alpha'"),
        BUILD_OPERATIONS['counts'],
        f'Build {BUILD} has lost rows since it was finished',
    ),
    'record-without-vectors': (
        lose("DELETE FROM vectors WHERE record = (SELECT id FROM records WHERE key = 'K1')"),
        lambda store: table(store),  # noqa: PLW0108 - table takes more than the store
        'A record has lost its vectors',
    ),
    'record-without-fields': (
        lose('DELETE FROM fields'),
        BUILD_OPERATIONS['scan'],
        'A record has lost its fields',
    ),
    'short-vector': (
        lose("UPDATE vectors SET vector = x'0000'"),
        BUILD_OPERATIONS['candidates'],
        'Stored vector length does not match the build',
    ),
    'wrong-slot': (
        lose("UPDATE fields SET slot = 9 WHERE text = 'alpha'"),
        BUILD_OPERATIONS['candidates'],
        'A stored field position does not match the vectors of its record',
    ),
    'query-length': (
        nothing,
        lambda store: store.candidates(BUILD, [], b'', ALL),
        'Query embedding dimensions do not match the build',
    ),
    'query-not-finite': (
        nothing,
        lambda store: store.candidates(BUILD, [], pack((math.nan, 0.0, 0.0)), ALL),
        'The query embedding contains non-finite values',
    ),
    'build-id': (
        nothing,
        lambda store: store.remove('x'),
        'A build id has 32 lowercase hexadecimal characters',
    ),
}


@pytest.mark.parametrize(('change', 'operation', 'message'), MESSAGES.values(), ids=MESSAGES)
def test_an_error_says_what_is_wrong(
    tmp_path: Path, change: Callable[[SqliteStore], None], operation: Operation, message: str
) -> None:
    store = stored_store(tmp_path)
    change(store)

    with pytest.raises((IndexStorageError, IndexStateError, IndexCompatibilityError, ValueError)) as raised:
        _ = operation(store)

    assert str(raised.value.args[0]) == message


def test_a_field_that_its_index_lost_is_named_as_a_mismatch(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, DAMAGE_SAMPLE)
    row_without_entry('fields_plain', 'fields', GAMMA)(store.path)

    with pytest.raises(IndexStorageError, match=r'^The search structures of the build do not match its rows'):
        _ = SEARCHES['candidates'](store)


def test_the_first_catalog_makes_every_missing_directory(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'a' / 'b' / 'c' / 'index.sqlite3')

    assert store.replace_catalog('{}', None) == store.catalog_version()


def test_a_build_with_a_failed_write_cannot_be_finished_even_after_a_good_write(tmp_path: Path) -> None:
    """The failure is one that leaves no damage, and an error of the caller stays the error that it is."""
    store = SqliteStore(tmp_path / 'index.sqlite3')
    _ = store.replace_catalog('{}', None)
    store.create(BUILD, layout())
    bad = replace(record('K1'), payload=cast('Any', None))

    with pytest.raises(sqlite3.IntegrityError):
        store.write(BUILD, [record('K2'), bad])

    for handle in (store, SqliteStore(store.path)):
        with pytest.raises(IndexStateError, match='is spoiled and takes no more records'):
            handle.write(BUILD, SAMPLE)
        with pytest.raises(IndexStateError, match='is spoiled'):
            handle.finish(BUILD)


def test_no_words_match_no_field(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, [record('K1', cell('xx'))])

    assert store.total(BUILD, [], None, ALL) == 0
    assert hits(store) == []


def test_the_pages_of_the_file_are_large_enough_for_the_vectors_of_a_record(tmp_path: Path) -> None:
    store = stored_store(tmp_path)

    with closing(sqlite3.connect(store.path)) as conn:
        assert conn.execute('PRAGMA page_size').fetchone() == (65536,)


def test_a_storage_error_keeps_the_error_of_the_database_as_its_cause(tmp_path: Path) -> None:
    store = stored_store(tmp_path)
    execute(store.path, 'DROP TABLE records')

    with pytest.raises(IndexStorageError) as raised:
        _ = list(store.scan(BUILD))

    assert isinstance(raised.value.__cause__, sqlite3.OperationalError)


def test_an_older_sqlite_is_refused_by_number(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sqlite3, 'sqlite_version_info', (3, 37, 2))
    _ = SqliteStore(tmp_path)
    monkeypatch.setattr(sqlite3, 'sqlite_version_info', (3, 37, 1))
    monkeypatch.setattr(sqlite3, 'sqlite_version', '3.37.1')

    with pytest.raises(IndexCapabilityError, match=r'needs SQLite 3\.37\.2 or later; this Python uses 3\.37\.1$'):
        _ = SqliteStore(tmp_path)


@pytest.mark.parametrize('operation', [CATALOG_READS['read_catalog'], held], ids=['read', 'lease'])
def test_a_file_in_place_of_the_directory_is_named_as_an_unusable_directory(
    tmp_path: Path, operation: Operation
) -> None:
    path = file_in_place(tmp_path)

    with pytest.raises(IndexStorageError, match=r'^The data directory is not usable \('):
        _ = operation(SqliteStore(path))


def refusing_the_log_mode(code: int) -> Callable[..., sqlite3.Connection]:
    """How SQLite answers when another process opens the new file at the same moment."""

    class Refusing(sqlite3.Connection):
        @override
        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            if 'journal_mode' in sql:
                error = sqlite3.OperationalError('refused')
                error.sqlite_errorcode = code
                raise error
            return super().execute(sql, parameters)

    return partial(sqlite3.connect, factory=Refusing)


def test_a_creation_that_another_process_disturbs_is_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    calm = sqlite3.connect
    disturbed = [refusing_the_log_mode(sqlite3.SQLITE_BUSY)] * 2

    def connect(*args: Any, **options: Any) -> sqlite3.Connection:
        return (disturbed.pop() if disturbed else calm)(*args, **options)

    monkeypatch.setattr(sqlite3, 'connect', connect)

    assert store.replace_catalog('{}', None) == store.catalog_version()


@pytest.mark.parametrize('code', [sqlite3.SQLITE_BUSY, sqlite3.SQLITE_BUSY_RECOVERY])
def test_a_collection_is_not_created_without_its_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """Without the log, readers would block the builder for as long as the file exists."""
    store = SqliteStore(tmp_path / 'index.sqlite3')
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, 'connect', refusing_the_log_mode(code))
        with pytest.raises(IndexStorageError, match=r'^Another program uses the new file; try again \(') as raised:
            _ = store.replace_catalog('{}', None)

    assert (raised.value.location, raised.value.code) == (str(store.path), 'store_locked')
    assert store.read_catalog() is None
    assert store.replace_catalog('{}', None) == store.catalog_version()


def test_the_store_waits_a_minute_for_a_lock_and_names_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[int] = []
    connect = sqlite3.connect

    def asked(*args: Any, **options: Any) -> sqlite3.Connection:
        connection = connect(*args, **options)
        waits.extend(connection.execute('PRAGMA busy_timeout').fetchone())
        return connection

    monkeypatch.setattr(sqlite3, 'connect', asked)
    store = SqliteStore(tmp_path / 'index.sqlite3')
    _ = store.replace_catalog('{}', None)
    _ = store.read_catalog()

    assert set(waits) == {60_000}
    assert store.location == str(tmp_path / 'index.sqlite3')


def short_reads(statement: str, times: int) -> tuple[Callable[..., sqlite3.Connection], list[str]]:
    """Connections on which SQLite finds the log cut off for a moment, as it does while other processes come and go."""
    begun: list[str] = []

    class Short(sqlite3.Connection):
        @override
        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            if statement in sql and len(begun) < times:
                begun.append(sql)
                error = sqlite3.OperationalError('disk I/O error')
                error.sqlite_errorcode = sqlite3.SQLITE_IOERR_SHORT_READ
                raise error
            return super().execute(sql, parameters)

    return partial(sqlite3.connect, factory=Short), begun


OPENING: dict[str, Callable[[SqliteStore], object]] = {
    'read_catalog': lambda store: store.read_catalog(),
    'counts': lambda store: store.counts(BUILD),
    'replace_catalog': lambda store: store.replace_catalog('{}', store.catalog_version()),
}


@pytest.mark.parametrize('statement', ['sqlite_master', ' catalog'], ids=['at-the-begin', 'later'])
@pytest.mark.parametrize('operation', OPENING)
def test_a_log_that_is_cut_off_for_a_moment_does_not_fail_the_operation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str, statement: str
) -> None:
    if (operation, statement) == ('counts', ' catalog'):
        pytest.skip('this operation does not read the catalog')
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, SAMPLE)
    connect, met = short_reads(statement, 3)
    monkeypatch.setattr(sqlite3, 'connect', connect)

    assert OPENING[operation](store)
    assert len(met) == 3


def test_a_log_that_stays_cut_off_is_a_storage_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, SAMPLE)
    connect, met = short_reads('sqlite_master', 1000)
    monkeypatch.setattr(sqlite3, 'connect', connect)

    with pytest.raises(IndexStorageError, match='disk I/O error') as raised:
        _ = store.read_catalog()

    assert (raised.value.code, raised.value.location) == ('storage', str(store.path))
    assert len(met) < 30


def test_a_catalog_is_read_from_one_state_of_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, SAMPLE)
    asked: list[tuple[str, bool]] = []

    class Watched(sqlite3.Connection):
        @override
        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            asked.append((sql, self.in_transaction))
            return super().execute(sql, parameters)

    monkeypatch.setattr(sqlite3, 'connect', partial(sqlite3.connect, factory=Watched))
    _ = store.read_catalog()

    assert all(inside for sql, inside in asked if sql.startswith('SELECT'))
    assert any('FROM catalog' in sql for sql, _ in asked)


def test_a_place_where_sqlite_keeps_no_log_is_told_as_that_and_not_as_a_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Without(sqlite3.Connection):
        @override
        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            return super().execute("SELECT 'delete'" if 'journal_mode' in sql else sql, parameters)

    monkeypatch.setattr(sqlite3, 'connect', partial(sqlite3.connect, factory=Without))
    store = SqliteStore(tmp_path / 'index.sqlite3')

    with pytest.raises(IndexStorageError, match='write-ahead log') as raised:
        _ = store.replace_catalog('{}', None)

    assert (raised.value.code, raised.value.location) == ('storage', str(store.path))


@pytest.mark.parametrize(
    ('result', 'code'), [(sqlite3.SQLITE_IOERR, 'storage'), (sqlite3.SQLITE_PROTOCOL, 'store_locked')]
)
def test_another_failure_of_a_new_file_is_a_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, result: int, code: str
) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    monkeypatch.setattr(sqlite3, 'connect', refusing_the_log_mode(result))

    with pytest.raises(IndexStorageError, match='refused') as raised:
        _ = store.replace_catalog('{}', None)

    assert raised.value.code == code


@pytest.mark.parametrize(('result', 'full'), [(sqlite3.SQLITE_IOERR_SHMSIZE, True), (sqlite3.SQLITE_IOERR_READ, False)])
def test_a_full_disk_is_named_also_if_sqlite_speaks_of_an_input_output_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, result: int, full: bool
) -> None:
    """So it does if there is no room for the ``-shm`` file, and that sounds like broken hardware."""
    store = stored_store(tmp_path)
    failure = sqlite3.OperationalError('disk I/O error')
    failure.sqlite_errorcode = result

    def refuse(*_: object, **_options: object) -> sqlite3.Connection:
        raise failure

    monkeypatch.setattr(sqlite3, 'connect', refuse)

    with pytest.raises(IndexStorageError, match=r'^disk I/O error') as raised:
        _ = store.read_catalog()

    assert raised.value.code == 'storage'
    assert ('the disk is probably full' in str(raised.value)) == full


def test_a_first_catalog_that_fails_at_its_last_step_leaves_no_half_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Full(sqlite3.Connection):
        @override
        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            if sql.startswith('PRAGMA user_version ='):
                error = sqlite3.OperationalError('database or disk is full')
                error.sqlite_errorcode = sqlite3.SQLITE_FULL
                raise error
            return super().execute(sql, parameters)

    store = SqliteStore(tmp_path / 'index.sqlite3')
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, 'connect', partial(sqlite3.connect, factory=Full))
        with pytest.raises(IndexStorageError, match='full'):
            _ = store.replace_catalog('{}', None)

    assert store.read_catalog() is None
    assert store.replace_catalog('{}', None) == store.catalog_version()


# Several users of one file. No test waits: a connection that finds the file locked gives up at once.


@pytest.fixture
def impatient(monkeypatch: pytest.MonkeyPatch) -> None:
    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, 'connect', lambda *args, **options: connect(*args, **{**options, 'timeout': 0}))


class Rows(tuple[RecordRow, ...]):
    """Rows that run an action when the store takes the first one, so in the middle of its transaction."""

    action: Callable[[], None]

    @override
    def __iter__(self) -> Iterator[RecordRow]:
        self.action()
        return super().__iter__()


@pytest.mark.usefixtures('impatient')
def test_others_read_and_only_wait_to_write_while_a_build_is_written(tmp_path: Path) -> None:
    store = stored_store(tmp_path)
    other = SqliteStore(store.path)
    version = other.catalog_version()
    seen: list[object] = []

    def use_the_store() -> None:
        seen.append(other.counts(BUILD))
        with pytest.raises(IndexStorageError, match='locked') as refused:
            _ = other.replace_catalog('new', version)
        assert refused.value.code == 'store_locked'

    rows = Rows(SAMPLE)
    rows.action = use_the_store
    store.create(OTHER_BUILD, layout())
    store.write(OTHER_BUILD, rows)
    store.finish(OTHER_BUILD)

    assert seen == [store.counts(OTHER_BUILD)]


@pytest.mark.usefixtures('impatient')
def test_an_open_read_does_not_stop_a_writer_and_does_not_see_its_changes(tmp_path: Path) -> None:
    store = stored_store(tmp_path)
    expected = list(store.scan(BUILD))
    rows = store.scan(BUILD)
    first = next(rows)

    SqliteStore(store.path).remove(BUILD)

    assert [first, *rows] == expected


def during(monkeypatch: pytest.MonkeyPatch, start: str, action: Callable[[], None]) -> None:
    """Run the action when a statement that starts like this has been executed."""

    class Watched(sqlite3.Connection):
        @override
        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            found = super().execute(sql, parameters)
            if sql.startswith(start):
                action()
            return found

    monkeypatch.setattr(sqlite3, 'connect', partial(sqlite3.connect, factory=Watched))


@pytest.mark.usefixtures('impatient')
def test_another_writer_does_not_wait_while_finish_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = stored_store(tmp_path)
    store.create(OTHER_BUILD, layout())
    store.write(OTHER_BUILD, SAMPLE)
    versions = [store.catalog_version()]

    def replace_the_catalog() -> None:
        versions.append(store.replace_catalog('new', versions[-1]))

    during(monkeypatch, '\nWITH held', replace_the_catalog)
    store.finish(OTHER_BUILD)

    assert len(set(versions)) == 2


@pytest.mark.usefixtures('impatient')
def test_a_failure_that_the_file_could_not_keep_is_not_forgotten(tmp_path: Path) -> None:
    store = stored_store(tmp_path)
    store.create(OTHER_BUILD, layout())
    with closing(sqlite3.connect(store.path)) as other:
        _ = other.execute('BEGIN IMMEDIATE')
        with pytest.raises(IndexStorageError, match='locked') as refused:
            store.write(OTHER_BUILD, SAMPLE)
        assert refused.value.code == 'store_locked'

    with pytest.raises(IndexStateError, match='exists already'):
        store.create(OTHER_BUILD, layout())
    with pytest.raises(IndexStateError, match='is spoiled'):
        store.finish(OTHER_BUILD)


def test_the_versions_of_a_deleted_file_do_not_come_back(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    old = store.replace_catalog('old', None)
    store.path.unlink()

    new = store.replace_catalog('new', None)

    assert new != old
    with pytest.raises(CatalogConflictError):
        _ = store.replace_catalog('newer', old)


def test_a_writer_from_before_an_old_copy_was_put_back_loses_the_race(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    first = store.replace_catalog('first', None)
    old_copy = store.path.read_bytes()
    held = store.replace_catalog('second', first)  # a writer read this version
    _ = store.path.write_bytes(old_copy)
    after = store.replace_catalog('after the restore', first)

    with pytest.raises(CatalogConflictError):
        _ = store.replace_catalog('from before the restore', held)

    assert store.read_catalog() == (after, 'after the restore')
    latest = store.replace_catalog('next', after)  # the writer that is up to date still wins
    assert store.read_catalog() == (latest, 'next')


def test_a_version_for_a_file_without_tables_is_a_conflict(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    store.path.touch()

    with pytest.raises(CatalogConflictError, match=r'^The collection does not exist$'):
        _ = store.replace_catalog('new', '1')


def test_a_new_build_never_takes_over_rows_that_a_lost_build_left(tmp_path: Path) -> None:
    store = stored_store(tmp_path)
    execute(store.path, 'DELETE FROM builds')

    built(store, [record('N1')], OTHER_BUILD)

    assert [row.id.key for row in store.scan(OTHER_BUILD)] == ['N1']


def test_a_damaged_build_does_not_stop_the_next_one(tmp_path: Path) -> None:
    store = stored_store(tmp_path)
    execute(store.path, 'DELETE FROM records')

    built(store, SAMPLE, OTHER_BUILD)

    assert store.counts(OTHER_BUILD) == Counts(records=2, fields=3, vectors=2)


def test_removing_a_damaged_build_leaves_nothing_in_the_way_of_the_next(tmp_path: Path) -> None:
    store = stored_store(tmp_path)
    execute(store.path, 'DELETE FROM records')

    store.remove(BUILD)
    built(store, SAMPLE, OTHER_BUILD)

    assert store.counts(OTHER_BUILD) == Counts(records=2, fields=3, vectors=2)


# The lease.


def test_a_lease_is_the_same_through_a_link_to_the_file(tmp_path: Path) -> None:
    store = stored_store(tmp_path)
    link = tmp_path / 'link.sqlite3'
    link.symlink_to(store.path)

    with SqliteStore(link).lease(BUILD):
        assert not store.is_abandoned(BUILD)
        with (
            pytest.raises(IndexStateError, match=f'^Another process holds the lease of build {BUILD}$'),
            store.lease(BUILD),
        ):
            pass


def test_a_lease_that_ends_during_the_question_is_abandoned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = stored_store(tmp_path)
    lease = store.lease(BUILD)
    connect = sqlite3.connect

    def end_the_lease_first(*args: Any, **options: Any) -> sqlite3.Connection:
        monkeypatch.undo()
        _ = lease.__exit__(None, None, None)
        return connect(*args, **options)

    lease.__enter__()
    monkeypatch.setattr(sqlite3, 'connect', end_the_lease_first)

    assert store.is_abandoned(BUILD)


def test_an_interrupted_lease_acquisition_does_not_leave_the_build_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    observer = SqliteStore(store.path)
    with store.lease(BUILD):
        assert not observer.is_abandoned(BUILD)

    interrupt = KeyboardInterrupt()
    with ExitStack() as cleanup:

        class Interrupted(sqlite3.Connection):
            @override
            def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
                _ = cleanup.callback(self.close)
                _ = super().execute(sql, parameters)
                raise interrupt

        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, 'connect', partial(sqlite3.connect, factory=Interrupted))
            with pytest.raises(KeyboardInterrupt) as caught, store.lease(BUILD):
                pytest.fail('build work started')

        assert caught.value is interrupt
        assert observer.is_abandoned(BUILD)


def test_a_lease_file_that_cannot_be_opened_is_a_storage_error(tmp_path: Path) -> None:
    store = stored_store(tmp_path)
    store.path.with_name(f'{store.path.name}.{BUILD}.lease').mkdir()

    with pytest.raises(IndexStorageError):
        _ = store.is_abandoned(BUILD)


def test_a_lease_leaves_no_file_and_never_touches_the_index(tmp_path: Path) -> None:
    """Also not an index whose name looks like that of a lease."""
    store = SqliteStore(tmp_path / f'build-{BUILD}.sqlite3')
    built(store, SAMPLE)

    with store.lease(BUILD):
        assert len(list(tmp_path.glob('*.lease'))) == 1

    assert list(tmp_path.iterdir()) == [store.path]
    assert store.counts(BUILD) == Counts(records=2, fields=3, vectors=2)


def test_an_error_inside_a_lease_keeps_the_file_that_it_names(tmp_path: Path) -> None:
    other = tmp_path / 'other.sqlite3'

    with pytest.raises(IndexStorageError) as raised, SqliteStore(tmp_path / 'index.sqlite3').lease(BUILD):
        raise IndexStorageError('damaged', location=str(other))

    assert raised.value.location == str(other)


def test_removing_an_abandoned_build_removes_its_lease_file(tmp_path: Path) -> None:
    store = stored_store(tmp_path)
    left = store.path.with_name(f'{store.path.name}.{BUILD}.lease')
    left.touch()

    assert store.is_abandoned(BUILD)
    store.remove(BUILD)

    assert not left.exists()


# The index on a file.


@needs_permissions
def test_the_index_searches_a_read_only_copy_and_every_change_there_is_a_storage_error(
    tmp_path: Path, restored: Path
) -> None:
    built_index = opened(SqliteStore(tmp_path / 'index.sqlite3'))
    first, second = served(built_index).build_id, served(built_index).build_id
    waiting = indexed(built_index).build_id
    copy = restored / 'data' / 'index.sqlite3'
    copy.parent.mkdir()
    documented_copy(tmp_path / 'index.sqlite3', copy)
    copy.chmod(0o444)
    copy.parent.chmod(0o555)
    before = copy.read_bytes()
    model = Model()
    index = opened(SqliteStore(copy), model)

    for mode in ('lexical', 'vector', 'hybrid'):
        assert index.search_page('alpha', mode=mode) == built_index.search_page('alpha', mode=mode)
    assert index.verify_active() == built_index.verify_active()
    assert index.get_record_snapshot('C1') == built_index.get_record_snapshot('C1')
    assert len(index.list_builds()) == 3
    assert index.activate(second).manifest.build_id == second  # which changes nothing
    asked = model.calls
    changes: list[Callable[[], object]] = [
        lambda: indexed(index),
        lambda: index.rebuild(first),
        lambda: index.upsert_records(records(), [RELEASE], PROFILE),
        lambda: index.activate(waiting),
        lambda: index.rollback(second),
        lambda: index.discard_build(waiting),
    ]
    for change in changes:
        with pytest.raises(IndexStorageError) as refused:
            _ = change()
        assert refused.value.location == str(copy)

    assert model.calls == asked
    assert list(copy.parent.iterdir()) == [copy]
    assert copy.read_bytes() == before


def test_only_the_first_check_of_an_unchanged_file_counts_its_rows(tmp_path: Path) -> None:
    build = served(opened(SqliteStore(tmp_path / 'index.sqlite3'))).build_id
    store = SqliteStore(tmp_path / 'index.sqlite3')
    counted, index = counted_by(store), opened(store)

    for _ in range(3):
        assert index.verify_active().modes == MODES

    assert counted == [build]


def test_another_file_at_the_same_path_is_counted_by_the_next_check(tmp_path: Path) -> None:
    """Such as a restored copy, which holds the same numbers of rows."""
    store = SqliteStore(tmp_path / 'index.sqlite3')
    index = opened(store)
    build = served(index).build_id
    counted = counted_by(store)
    copy = tmp_path / 'copy.sqlite3'
    _ = shutil.copyfile(store.path, copy)
    _ = index.verify_active()
    assert counted == [], 'it was counted when it was activated'

    _ = copy.replace(store.path)

    _ = index.verify_active()
    assert counted == [build]
    _ = index.verify_active()
    assert counted == [build]


def test_a_file_that_is_taken_away_during_a_later_check_is_a_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As soon as the build is looked up in the file, which is open then."""
    path, connect = tmp_path / 'index.sqlite3', sqlite3.connect
    index = opened(SqliteStore(path))
    _ = served(index)
    _ = index.verify_active()

    def watched(*arguments: Any, **options: Any) -> sqlite3.Connection:
        connection = connect(*arguments, **options)
        connection.set_trace_callback(lambda asked: path.unlink(missing_ok=True) if 'FROM builds' in asked else None)
        return connection

    monkeypatch.setattr(sqlite3, 'connect', watched)
    with pytest.raises(IndexStorageError) as refused:
        _ = index.verify_active()

    assert (refused.value.code, refused.value.location) == ('storage', str(path))


LOST_LATER = {
    'records': "DELETE FROM records WHERE key = 'C4'",
    'fields': 'DELETE FROM fields WHERE id = (SELECT max(id) FROM fields)',
    'names': 'UPDATE fields SET name = NULL WHERE id = (SELECT min(id) FROM fields WHERE name IS NOT NULL)',
    'vectors': 'DELETE FROM vectors WHERE record = (SELECT max(record) FROM vectors)',
    'attributes': "DELETE FROM attributes WHERE value = 'Retired'",
    'words': 'DELETE FROM fts_{build} WHERE rowid = (SELECT max(id) FROM fields)',
    'words-data': 'DELETE FROM fts_{build}_data WHERE id = (SELECT max(id) FROM fts_{build}_data)',
    'words-idx': 'DELETE FROM fts_{build}_idx',
    'words-docsize': 'DELETE FROM fts_{build}_docsize WHERE id = (SELECT max(id) FROM fields)',
}


@pytest.mark.parametrize('lost', LOST_LATER)
def test_a_row_that_is_lost_after_a_later_check_is_noticed_by_the_next_one(tmp_path: Path, lost: str) -> None:
    index = opened(SqliteStore(tmp_path / 'index.sqlite3'))
    build = served(index).build_id
    for _ in range(2):
        assert index.verify_active().modes == MODES

    execute(tmp_path / 'index.sqlite3', LOST_LATER[lost].replace('{build}', build))

    with pytest.raises(IndexStorageError) as refused:
        _ = index.verify_active()
    assert refused.value.code == 'storage'
    for mode in MODES:
        with pytest.raises(IndexStorageError):
            _ = index.search_page('alpha', mode=mode)


class Asked(SqliteStore):
    """Notes the words that it is asked for."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.asked: list[str] = []

    @override
    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        self.asked += words
        return super().words(build_id, words, condition)


def statements_of(monkeypatch: pytest.MonkeyPatch, action: Callable[[], object]) -> list[str]:
    """What SQLite is asked on every new connection, with the values in place. It leaves out what the word index asks
    by itself, which SQLite marks as a comment and which reads only the tables of that index."""
    asked, connect = list[str](), sqlite3.connect

    def watched(*arguments: Any, **options: Any) -> sqlite3.Connection:
        connection = connect(*arguments, **options)
        connection.set_trace_callback(asked.append)
        return connection

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, 'connect', watched)
        _ = action()
    return [statement for statement in asked if not statement.startswith('--')]


def reads_of_rows(path: Path, statement: str) -> list[tuple[str, str]]:
    """The steps of the query plan that open one of the large tables itself and not only an index of it."""
    names = {
        name: table
        for table in ('vectors', 'records', 'fields')
        for name in (table, *re.findall(rf'\b{table}\b"?\s+(?:AS\s+)?"?(\w+)', statement, re.IGNORECASE))
    }
    with closing(sqlite3.connect(path)) as conn:
        steps = [str(row[3]) for row in conn.execute(f'EXPLAIN QUERY PLAN {statement}')]
    found = [(re.match(r'(?:SCAN|SEARCH) (?:main\.)?(\w+)', step), step) for step in steps]
    return [
        (names[read[1]], step)
        for read, step in found
        if read is not None and read[1] in names and ' USING COVERING INDEX ' not in step
    ]


def test_a_later_check_of_an_unchanged_file_reads_no_vector_and_no_row_of_a_large_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Else it takes longer than a probe waits: 4.4 s with 214,000 records. By the plans, because a time says nothing.

    To search for a word that no text holds, it may look up records and fields by an index, but not go through them. And
    it may ask whether there is a vector at all, which ends at the first one.
    """
    path = tmp_path / 'index.sqlite3'
    _ = served(opened(SqliteStore(path)))
    store = Asked(path)
    index = opened(store)
    first = statements_of(monkeypatch, index.verify_active)
    assert {table for one in first for table, _ in reads_of_rows(path, one)} == {'vectors', 'records', 'fields'}

    store.asked.clear()
    later = statements_of(monkeypatch, index.verify_active)

    (nowhere,) = set(store.asked)
    assert any(nowhere in statement for statement in later)
    assert [
        (table, step, statement)
        for statement in later
        if not statement.startswith('SELECT EXISTS (SELECT vector FROM vectors WHERE build = ')
        for table, step in reads_of_rows(path, statement)
        if table == 'vectors' or nowhere not in statement or step.startswith('SCAN')
    ] == []


@needs_permissions
def test_a_plain_copy_of_the_file_is_refused_without_write_permission(tmp_path: Path, restored: Path) -> None:
    # The file is in WAL mode, so SQLite needs its two extra files also for reading.
    _ = served(opened(SqliteStore(tmp_path / 'index.sqlite3')))
    copy = restored / 'data' / 'index.sqlite3'
    copy.parent.mkdir()
    _ = copy.write_bytes((tmp_path / 'index.sqlite3').read_bytes())
    copy.chmod(0o444)
    copy.parent.chmod(0o555)

    with pytest.raises(IndexStorageError) as refused:
        _ = opened(SqliteStore(copy)).verify_active()

    assert refused.value.location == str(copy)


@pytest.mark.parametrize('name', ['what? a #1 %41', 'relative'])
def test_an_index_is_created_and_served_under_any_directory_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    directory = Path(name) if name == 'relative' else tmp_path / name
    index = opened(SqliteStore(directory / 'index.sqlite3'))
    monkeypatch.chdir(tmp_path.parent)  # the store holds the place where it was made

    _ = served(index)

    assert index.search_page('alpha').total == 4
    assert [path.name for path in tmp_path.iterdir()] == [name]
    assert (tmp_path / name / 'index.sqlite3').is_file()


def test_vector_search_keeps_its_answers_when_numpy_raises_on_underflow(tmp_path: Path) -> None:
    class MixedMagnitudes(Model):
        @override
        def embed(self, texts: Iterable[str]) -> list[tuple[float, float, float]]:
            # The vectors have ordinary lengths, but the small component's square underflows in float32.
            return [(0.0, 1e-30, 1.0) if text == 'beta' else (1.0, 1e-30, 0.0) for text in texts]

    index = opened(SqliteStore(tmp_path / 'index.sqlite3'), MixedMagnitudes(3))
    _ = served(index, [source_record('C1', 'beta'), source_record('C2', 'alpha')])
    with np.errstate(under='ignore'):
        usual = index.search_page('nearest', mode='vector')
    assert [hit.record.key for hit in usual.hits] == ['C2', 'C1']

    with np.errstate(under='raise'):
        settings = np.geterr()
        assert index.search_page('nearest', mode='vector') == usual
        assert np.geterr() == settings


@pytest.mark.parametrize('dimensions', [3, 64, 768, 3072])
@pytest.mark.parametrize('count', [1, 7, 600])
def test_a_similarity_differs_from_that_of_the_original_code_by_rounding_only(
    tmp_path: Path, dimensions: int, count: int
) -> None:
    # PRD-P4: the original code multiplied the matrix of all vectors with the query.
    draw = np.random.default_rng(4)
    matrix = draw.normal(size=(count, dimensions)).astype('<f4')
    query = draw.normal(size=dimensions).astype('<f4')
    store = SqliteStore(tmp_path / 'index.sqlite3')
    rows = [record(f'K{number:03}', cell(vector=vector.tolist())) for number, vector in enumerate(matrix)]
    built(store, rows, dimensions=dimensions)

    found = [similarity for _, _, _, similarity in table(store, query=query.tolist())]

    original = matrix @ (query / np.linalg.norm(query)) / np.linalg.norm(matrix, axis=1)
    assert found == pytest.approx(original.tolist(), rel=0, abs=1e-6)


def test_a_filter_can_have_as_many_attributes_as_the_index_allows(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    names = [f'a{number}' for number in range(MOST_ATTRIBUTES)]
    _ = store.replace_catalog('{}', None)
    store.create(BUILD, Layout(attributes=tuple(names), dimensions=3, similarity='cosine'))
    store.write(BUILD, SAMPLE)
    store.finish(BUILD)
    condition = Filter(none_of=dict.fromkeys(names, ('x',)))

    assert store.total(BUILD, ['alpha'], 'alpha', condition) == 2
    assert len(store.exact(BUILD, 'alpha', condition, EVERY)) == 2
    assert len(hits(store, 'alpha', condition=condition)) == 2
    assert len(table(store, ['alpha'], condition=condition)) == 3


def test_the_lease_of_a_killed_process_goes_with_all_its_files(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    _ = store.replace_catalog('{}', None)
    lease = store.path.with_name(f'{store.path.name}.{BUILD}.lease')
    for file in (lease, lease.with_name(f'{lease.name}-journal')):
        _ = file.write_bytes(b'')

    store.remove(BUILD)

    assert list(tmp_path.glob('*.lease*')) == []


def test_the_vectors_of_a_model_with_one_number_are_read_back(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'index.sqlite3')
    built(store, [record('K1', cell('alpha', vector=(0.5,)))], similarity='dot', dimensions=1)

    assert [(text, vector) for _, _, text, vector in store.embedded(BUILD)] == [('alpha', pack((0.5,)))]


@pytest.mark.parametrize('encoding', ['UTF-16le', 'UTF-16be'])
@pytest.mark.parametrize(
    'tables', ['DROP TABLE builds', f'PRAGMA user_version = {SCHEMA_VERSION}'], ids=['none', 'own']
)
@pytest.mark.parametrize('operation', ['create', 'read'])
def test_a_file_that_orders_texts_in_another_way_is_refused(
    tmp_path: Path, encoding: str, tables: str, operation: str
) -> None:
    """SQLite compares the bytes of a text, and the ranking its characters. Only in UTF-8 is that the same."""
    path = tmp_path / 'made-before.sqlite3'
    with closing(sqlite3.connect(path)) as conn:
        _ = conn.executescript(f"PRAGMA encoding = '{encoding}'; CREATE TABLE builds (name TEXT); {tables};")
    before = path.read_bytes()
    store = SqliteStore(path)

    with pytest.raises(IndexStorageError, match=f'{encoding}.*UTF-8') as refused:
        _ = store.replace_catalog('{}', None) if operation == 'create' else store.read_catalog()

    assert str(path) in str(refused.value)
    assert path.read_bytes() == before


def test_a_file_with_a_second_name_is_not_written_and_not_read_while_it_has_a_log(tmp_path: Path) -> None:
    """SQLite names the log after the path, so each name would have one of its own."""
    path, second = tmp_path / 'index.sqlite3', tmp_path / 'second.sqlite3'
    store = SqliteStore(path)
    version = store.replace_catalog('{}', None)
    second.hardlink_to(path)

    for one in (store, SqliteStore(second)):
        with pytest.raises(IndexStorageError, match='hard link'):
            _ = one.read_catalog()
        with pytest.raises(IndexStorageError, match='hard link'):
            _ = one.replace_catalog('{"a": 1}', version)
    assert sorted(each.name for each in tmp_path.iterdir()) == ['index.sqlite3', 'second.sqlite3']

    second.unlink()
    assert store.catalog_version() == version


def test_a_published_copy_with_a_second_name_is_read_and_not_written(tmp_path: Path) -> None:
    path, second = tmp_path / 'index.sqlite3', tmp_path / 'second.sqlite3'
    version = SqliteStore(path).replace_catalog('{}', None)
    execute(path, 'PRAGMA journal_mode = DELETE')
    second.hardlink_to(path)

    assert SqliteStore(second).catalog_version() == version
    with pytest.raises(IndexStorageError, match='hard link'):
        _ = SqliteStore(second).replace_catalog('{"a": 1}', version)


def test_an_empty_file_with_a_second_name_does_not_become_an_index(tmp_path: Path) -> None:
    path, second = tmp_path / 'index.sqlite3', tmp_path / 'second.sqlite3'
    path.touch()
    second.hardlink_to(path)

    with pytest.raises(IndexStorageError, match='hard link'):
        _ = SqliteStore(path).replace_catalog('{}', None)
    assert path.read_bytes() == b''


@pytest.mark.parametrize('kind', [str, int, float, bytes, bool, type(None)])
def test_an_adapter_of_the_application_for_a_plain_type_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: type
) -> None:
    """It holds for the whole process, and would change keys and vectors on their way into the file."""
    store = SqliteStore(tmp_path / 'index.sqlite3')
    version = store.replace_catalog('{}', None)
    monkeypatch.setitem(sqlite3.adapters, (kind, sqlite3.PrepareProtocol), lambda value: value)

    with pytest.raises(IndexCapabilityError, match=f'register_adapter.*{kind.__name__}'):
        _ = store.read_catalog()

    monkeypatch.undo()
    assert store.catalog_version() == version


def test_a_database_of_another_program_with_a_table_of_our_name_is_told_as_such(tmp_path: Path) -> None:
    path = tmp_path / 'other.sqlite3'
    execute(path, 'CREATE TABLE builds (number INTEGER)')

    with pytest.raises(IndexStorageError, match='database of something else'):
        _ = SqliteStore(path).read_catalog()


def held_blocks() -> int:
    """The memory blocks the process holds, without what the interpreter keeps in caches of its own.

    Its cache of looked-up names holds texts, so it would grow for some thousand searches and then stop.
    """
    # Python 3.12 has only the second.
    clear = getattr(sys, '_clear_internal_caches', None) or getattr(sys, '_clear_type_cache')  # noqa: B009
    clear()
    _ = gc.collect()
    return sys.getallocatedblocks()


def test_a_search_keeps_no_memory(tmp_path: Path) -> None:
    """A process that serves searches runs for weeks: what each one keeps, if only one small block, adds up."""
    path = tmp_path / 'index.sqlite3'
    model = Model(8)
    assert model.similarity == 'cosine'  # only this one scales the question to unit length in the store
    index = opened(SqliteStore(path), model)
    _ = served(index)
    searches = {mode: partial(index.search_page, 'alpha', mode=mode) for mode in MODES}
    times = 334  # more than 1,000 searches in all
    kept = dict[str, int]()

    # Another reader keeps the file open, or each search would make and remove its log, four times as slow.
    with closing(sqlite3.connect(path)) as reader:
        _ = reader.execute('SELECT name FROM builds').fetchall()
        assert held_blocks() > 0, 'this Python does not count its blocks, as with PYTHONMALLOC=malloc'
        for search in searches.values():
            for _ in range(100):  # what the first searches set up stays
                assert search().hits
        for mode, search in searches.items():
            before = held_blocks()
            for _ in range(times):
                assert search().hits  # no name may hold a page over the second count
            kept[mode] = held_blocks() - before

    # A block for each search would be 334.
    assert all(blocks < times / 10 for blocks in kept.values()), f'blocks kept by {times} searches of each mode: {kept}'


# How the products of two rows or more differ from the right ones in a broken library.
BROKEN: dict[str, Callable[[Any], Any]] = {
    'only-the-first-row-is-right': lambda right: right + (np.arange(len(right)) > 0),
    'only-the-last-row-is-right': lambda right: right + (np.arange(len(right)) < len(right) - 1),
    'the-rows-are-exchanged': lambda right: right[::-1],
}


@pytest.fixture
def unproved() -> Iterator[None]:
    """No search has looked at the products of NumPy yet, and none keeps what this test makes of them."""
    require_right_products.cache_clear()
    yield
    require_right_products.cache_clear()


@pytest.mark.usefixtures('unproved')
@pytest.mark.parametrize('fault', BROKEN)
def test_a_numpy_with_wrong_products_is_refused_and_only_word_search_is_offered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """As with OpenBLAS 0.3.33 on Linux with an ARM processor, where two rows were wrong and one was right, without an error."""
    index, vecdot = opened(SqliteStore(tmp_path / 'index.sqlite3')), np.vecdot
    _ = served(index)
    right = {mode: index.search_page('alpha', mode=mode) for mode in MODES}
    require_right_products.cache_clear()

    with monkeypatch.context() as broken:
        broken.setattr(np, 'vecdot', lambda matrix, vector: BROKEN[fault](vecdot(matrix, vector)))
        for mode in ('vector', 'hybrid', 'vector'):
            with pytest.raises(IndexCapabilityError, match=r'OpenBLAS.* Install numpy>=2\.5\.2 from PyPI') as refused:
                _ = index.search_page('alpha', mode=mode)
            assert refused.value.code == 'missing_capability'
            assert refused.value.details == {'capability': 'semantic/hybrid index scoring'}
        assert index.verify_active().modes == ('lexical',)
        assert index.search_page('alpha', mode='lexical') == right['lexical']

    assert index.verify_active().modes == MODES
    assert {mode: index.search_page('alpha', mode=mode) for mode in MODES} == right


@pytest.mark.usefixtures('unproved')
def test_the_products_of_numpy_are_looked_at_once_in_a_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """With numbers of 32 bits, as in a search: with those of 64 bits the faulty library was right."""
    vecdot, asked = np.vecdot, list[tuple[object, ...]]()

    def watched(matrix: Any, vector: Any) -> Any:
        asked.append((matrix.shape, matrix.dtype, vector.dtype))
        return vecdot(matrix, vector)

    monkeypatch.setattr(np, 'vecdot', watched)

    require_right_products()
    require_right_products()

    assert asked == [((2, 1024), np.dtype('<f4'), np.dtype('<f4'))]
