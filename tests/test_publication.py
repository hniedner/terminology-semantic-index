"""Publishing and reading a self-contained SQLite collection through the public API."""

from __future__ import annotations

import builtins
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from contextlib import contextmanager
from dataclasses import dataclass
import errno
from functools import partial
import hashlib
from importlib import import_module
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import stat
import subprocess
import sys
from threading import Barrier
from threading import Event
from traceback import format_exception
from typing import TYPE_CHECKING
from typing import Any
from typing import overload
from typing import override
from urllib.parse import parse_qs
from urllib.parse import urlsplit
from urllib.request import url2pathname

import pytest

from index_subject import SOURCE
from index_subject import VERSION
from index_subject import built
from index_subject import opened
from index_subject import record
from index_subject import served
from store_contract import layout
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import SemanticIndexError
from terminology_semantic_index.errors import StoreLockedError
from terminology_semantic_index.evaluation_sets import read_set
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import Filter

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from terminology_semantic_index.catalog import Manifest
    from terminology_semantic_index.publication import PublishedSqlite


_DEFAULT_RANKING = Ranking()
_TWO_THREADS = 2
_WAIT = 10


def publish(source: Path | str, folder: Path | str, *, ranking: Ranking = _DEFAULT_RANKING) -> PublishedSqlite:
    module = 'terminology_semantic_index.publication'
    assert find_spec(module) is not None, 'the public SQLite publication module is missing'
    return import_module(module).publish(source, folder, ranking=ranking)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sqlite_uri(path: Path, mode: str) -> str:
    return f'{path.as_uri()}?mode={mode}'


@pytest.fixture
def source_file(tmp_path: Path) -> tuple[Path, Manifest]:
    path = tmp_path / 'source' / 'source.sqlite3'
    return path, served(opened(SqliteStore(path)))


@dataclass(frozen=True)
class Snapshot:
    path: Path
    manifest: Manifest
    sha256: str


@pytest.fixture
def snapshot(tmp_path: Path, source_file: tuple[Path, Manifest]) -> Snapshot:
    """Produce a genuine standalone file independently of the unimplemented writer API."""
    source, manifest = source_file
    destination = tmp_path / 'standalone' / 'index.sqlite3'
    destination.parent.mkdir()
    with closing(sqlite3.connect(sqlite_uri(source, 'ro'), uri=True)) as connection:
        _ = connection.execute('VACUUM INTO ?', (str(destination),))
    assert set(destination.parent.iterdir()) == {destination}
    return Snapshot(destination, manifest, digest(destination))


def watch_sqlite_opens(monkeypatch: pytest.MonkeyPatch, path: Path) -> list[tuple[str, dict[str, Any]]]:
    """Observe how real SQLite connections to this file are opened; let every call through."""
    original = sqlite3.connect
    calls: list[tuple[str, dict[str, Any]]] = []

    def connect(database: str, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        address = os.fspath(database)
        parts = urlsplit(address)
        filename = url2pathname(parts.path) if parts.scheme == 'file' else address
        if Path(filename) == path:
            calls.append((address, kwargs))
        return original(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, 'connect', connect)
    return calls


def assert_read_only_connections(calls: list[tuple[str, dict[str, Any]]]) -> None:
    assert calls, 'no connection to the observed database was recorded'
    for address, kwargs in calls:
        parameters = parse_qs(urlsplit(address).query)
        assert kwargs.get('uri') is True
        assert parameters.get('mode') == ['ro'] and 'immutable' not in parameters


@contextmanager
def permissions(path: Path, mode: int) -> Iterator[None]:
    original = stat.S_IMODE(path.stat().st_mode)
    path.chmod(mode)
    try:
        yield
    finally:
        path.chmod(original)


def test_publish_reads_committed_wal_from_a_read_only_source(
    tmp_path: Path, source_file: tuple[Path, Manifest], monkeypatch: pytest.MonkeyPatch
) -> None:
    source, first = source_file
    destination = tmp_path / 'publication'
    index = opened(SqliteStore(source))
    with closing(sqlite3.connect(source)) as keeper:
        _ = keeper.execute('PRAGMA wal_autocheckpoint = 0')
        _ = keeper.execute('SELECT count(*) FROM catalog').fetchone()
        latest = served(index, [record('latest', 'latest committed in WAL')])
        assert first.build_id != latest.build_id
        wal = source.with_name('source.sqlite3-wal')
        assert wal.stat().st_size > 0
        with closing(sqlite3.connect(sqlite_uri(source, 'ro') + '&immutable=1', uri=True)) as main_only:
            (document,) = main_only.execute('SELECT document FROM catalog').fetchone()
        assert json.loads(document)['active'] == first.build_id
        original = (digest(source), digest(wal))
        with monkeypatch.context() as patch, permissions(source, 0o444):
            opens = watch_sqlite_opens(patch, source)

            receipt = publish(source, destination)

            assert_read_only_connections(opens)
            assert (digest(source), digest(wal)) == original

    copy = destination / 'index.sqlite3'
    assert set(destination.iterdir()) == {copy}
    assert (receipt.build_id, receipt.sha256) == (latest.build_id, digest(copy))
    assert SemanticIndex(SqliteStore(copy)).verify_active().manifest == latest
    assert SemanticIndex(SqliteStore(copy)).search_page('latest', mode='lexical').hits[0].record.key == 'latest'


@pytest.mark.skipif(os.name == 'nt', reason='requires POSIX WAL and hard-link behavior')
def test_publish_refuses_a_second_name_that_could_hide_the_sources_wal(
    tmp_path: Path, source_file: tuple[Path, Manifest]
) -> None:
    source, first = source_file
    second_name = tmp_path / 'second-name' / 'source.sqlite3'
    second_name.parent.mkdir()
    destination = tmp_path / 'publication'
    index = opened(SqliteStore(source))
    with closing(sqlite3.connect(source)) as keeper:
        _ = keeper.execute('PRAGMA wal_autocheckpoint = 0')
        _ = keeper.execute('SELECT count(*) FROM catalog').fetchone()
        newest = served(index, [record('latest', 'committed after the main file')])
        assert newest.build_id != first.build_id
        assert source.with_name('source.sqlite3-wal').stat().st_size > 0
        os.link(source, second_name)

        # A second process can open the alias without seeing the writer's WAL under the original name.
        script = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.publication import publish
try:
    receipt = publish(Path(sys.argv[2]), Path(sys.argv[3]))
except IndexStorageError as error:
    print(json.dumps({'code': error.code, 'message': str(error)}))
else:
    print(json.dumps({'published': receipt.build_id}))
"""
        result = subprocess.run(  # noqa: S603 - this project's interpreter, module and synthetic files only
            [
                sys.executable,
                '-I',
                '-B',
                '-c',
                script,
                str(Path(__file__).resolve().parents[1] / 'src'),
                str(second_name),
                str(destination),
            ],
            check=True,
            text=True,
            capture_output=True,
            timeout=10,
        )

    outcome = json.loads(result.stdout)
    assert outcome.get('code') == 'storage', (first.build_id, newest.build_id, outcome)
    assert 'hard link' in outcome['message']
    assert not destination.exists()


def test_publish_takes_a_rollback_journal_source_with_two_names(tmp_path: Path, snapshot: Snapshot) -> None:
    alias = snapshot.path.with_name('second-name.sqlite3')
    os.link(snapshot.path, alias)
    destination = tmp_path / 'publication'

    receipt = publish(alias, destination)

    copy = destination / 'index.sqlite3'
    assert receipt.build_id == snapshot.manifest.build_id
    assert SemanticIndex(SqliteStore(copy, published=receipt.sha256)).verify_active().manifest == snapshot.manifest


def test_missing_source_is_a_storage_error_without_creating_either_path(tmp_path: Path) -> None:
    source = tmp_path / 'missing.sqlite3'
    destination = tmp_path / 'publication'
    before = set(tmp_path.iterdir())

    with pytest.raises(IndexStorageError) as error:
        _ = publish(source, destination)

    assert error.value.code == 'storage'
    assert set(tmp_path.iterdir()) == before


def test_publish_receipt_serves_the_read_only_copy_without_sidecars(
    tmp_path: Path, source_file: tuple[Path, Manifest]
) -> None:
    source, active = source_file
    destination = tmp_path / 'publication'
    receipt = publish(source, destination)
    copy = destination / 'index.sqlite3'

    with permissions(copy, 0o444), permissions(destination, 0o555):
        reader = SemanticIndex(SqliteStore(copy, published=receipt.sha256))
        assert reader.verify_active().manifest == active
        page = reader.search_page('alpha', mode='lexical')
        assert page.manifest.build_id == receipt.build_id == active.build_id
        assert page.hits[0].record.key == 'C1'
        assert set(destination.iterdir()) == {copy}


@pytest.mark.skipif(os.name == 'nt', reason='requires POSIX modes and umask')
def test_publication_respects_the_service_file_and_folder_modes(
    tmp_path: Path, source_file: tuple[Path, Manifest]
) -> None:
    source, _ = source_file
    destination = tmp_path / 'publication'
    previous = os.umask(0o022)
    try:
        _ = publish(source, destination)
    finally:
        _ = os.umask(previous)

    assert stat.S_IMODE(destination.stat().st_mode) == 0o755
    assert stat.S_IMODE((destination / 'index.sqlite3').stat().st_mode) == 0o644


@pytest.mark.parametrize('which', ['source', 'folder'])
def test_publish_rejects_a_server_address_without_disclosing_the_dummy_secret_or_creating_files(
    tmp_path: Path, source_file: tuple[Path, Manifest], monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    source, _ = source_file
    destination = tmp_path / 'publication'
    address = 'postgresql://user:SECRET@host/db'
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.iterdir())

    with pytest.raises(ValueError) as error:
        _ = publish(address if which == 'source' else source, address if which == 'folder' else destination)

    assert 'SECRET' not in str(error.value) and 'SECRET' not in repr(error.value)
    assert 'SECRET' not in ''.join(format_exception(error.value))
    assert set(tmp_path.iterdir()) == before


def test_publication_requires_an_existing_destination_parent(
    tmp_path: Path, source_file: tuple[Path, Manifest]
) -> None:
    source, _ = source_file
    destination = tmp_path / 'missing-parent' / 'publication'
    before = set(tmp_path.iterdir())

    with pytest.raises(FileNotFoundError):
        _ = publish(source, destination)

    assert set(tmp_path.iterdir()) == before


def test_failed_copy_in_the_source_folder_leaves_only_native_wal_sidecars(tmp_path: Path) -> None:
    source, destination = tmp_path / 'source.sqlite3', tmp_path / 'publication'
    _ = built(opened(SqliteStore(source)))  # complete, but not active
    before = set(tmp_path.iterdir())
    sidecars = {source.with_name(source.name + suffix) for suffix in ('-wal', '-shm')}
    assert before == {source}

    with pytest.raises(SemanticIndexError) as error:
        _ = publish(source, destination)

    assert error.value.code == 'no_active_build'
    after = set(tmp_path.iterdir())
    assert before <= after <= (before | sidecars)


@pytest.mark.skipif(
    os.name == 'nt' or getattr(os, 'geteuid', lambda: 0)() == 0,
    reason='requires POSIX directory modes without root bypass',
)
def test_a_wal_source_directory_must_allow_sqlite_to_create_its_sidecars(
    tmp_path: Path, source_file: tuple[Path, Manifest]
) -> None:
    source, _ = source_file
    destination = tmp_path / 'publication'
    before = set(tmp_path.iterdir())
    assert set(source.parent.iterdir()) == {source}

    with permissions(source.parent, 0o555), pytest.raises(IndexStorageError) as error:
        _ = publish(source, destination)

    assert error.value.code == 'storage'
    assert set(tmp_path.iterdir()) == before
    assert set(source.parent.iterdir()) == {source}


def test_publish_requires_the_ranking_that_admitted_the_build_including_plurals(tmp_path: Path) -> None:
    # SQLite can create WAL coordination files beside a source opened read-only. Check the publication's parent.
    source, destination = tmp_path / 'source' / 'production.sqlite3', tmp_path / 'publication'
    ranking = Ranking(lexical_weight=0.25, vector_weight=0.75, plurals='english_v1')
    index = opened(SqliteStore(source), ranking=ranking)
    full = built(index, [record('C1', 'metastasis')], kind='production')
    floors = {'hit_at_5': 1.0, 'mrr_at_10': 1.0}
    judged = read_set(
        json.dumps(
            {
                'format': 1,
                'version': 'names-1',
                'test_only': False,
                'releases': {SOURCE: [VERSION]},
                **index.evaluation_binding(full.build_id),
                'floors': dict.fromkeys(('lexical', 'vector', 'hybrid'), floors),
                'queries': [{'category': 'names', 'query': 'metastasis', 'expected': ['C1']}],
            }
        ).encode()
    )
    assert index.evaluate(full.build_id, judged)['passed'] is True
    _ = index.activate(full.build_id)
    with pytest.raises(IndexEvaluationError) as baseline:
        _ = SemanticIndex(SqliteStore(source)).verify_active()
    before = set(tmp_path.iterdir())

    with pytest.raises(IndexEvaluationError) as wrong:
        _ = publish(source, destination)

    assert wrong.value.code == baseline.value.code == 'evaluation_required'
    assert set(tmp_path.iterdir()) == before
    receipt = publish(source, destination, ranking=ranking)
    copy = SemanticIndex(SqliteStore(destination / 'index.sqlite3'), ranking=ranking)
    assert receipt.build_id == copy.verify_active().manifest.build_id == full.build_id
    assert [hit.record.key for hit in copy.search_page('metastases', mode='lexical').hits] == ['C1']


@pytest.mark.parametrize('code', ['no_active_build', 'rebuild_required'])
def test_publication_preserves_verify_active_errors(tmp_path: Path, code: str) -> None:
    source, destination = tmp_path / 'source' / 'unready.sqlite3', tmp_path / 'publication'
    store = SqliteStore(source)
    index = opened(store)
    if code == 'no_active_build':
        _ = built(index)
    else:
        active = served(index)
        stored = store.read_catalog()
        assert stored is not None
        document = json.loads(stored.document)
        document['builds'][active.build_id]['manifest']['words'] = 'future-analyzer'
        _ = store.replace_catalog(json.dumps(document), stored.version)
    with pytest.raises(SemanticIndexError) as original:
        _ = index.verify_active()
    before = set(tmp_path.iterdir())

    with pytest.raises(type(original.value)) as from_copy:
        _ = publish(source, destination)

    assert from_copy.value.code == original.value.code == code
    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize('filled', [False, True], ids=['empty', 'nonempty'])
def test_publication_refuses_an_existing_destination(
    tmp_path: Path, source_file: tuple[Path, Manifest], filled: bool
) -> None:
    source, _ = source_file
    destination = tmp_path / 'publication'
    destination.mkdir()
    sentinel = destination / 'operator-file'
    if filled:
        _ = sentinel.write_bytes(b'untouched')
    before = set(tmp_path.iterdir())

    with pytest.raises(FileExistsError):
        _ = publish(source, destination)

    assert set(destination.iterdir()) == ({sentinel} if filled else set())
    assert set(tmp_path.iterdir()) == before
    if filled:
        assert sentinel.read_bytes() == b'untouched'


def fail_a_flush(monkeypatch: pytest.MonkeyPatch, destination: Path, stage: str, number: int) -> list[tuple[str, bool]]:
    original = os.fsync
    parent = destination.parent.stat()
    seen: list[tuple[str, bool]] = []

    def flush(fd: int) -> None:
        info = os.fstat(fd)
        installed = (destination / 'index.sqlite3').is_file()
        same_parent = (info.st_dev, info.st_ino) == (parent.st_dev, parent.st_ino)
        at = 'parent' if same_parent else 'inner' if stat.S_ISDIR(info.st_mode) else 'file'
        seen.append((at, installed))
        if at == stage and (at != 'parent' or installed):
            raise OSError(number, os.strerror(number))
        original(fd)

    monkeypatch.setattr(os, 'fsync', flush)
    return seen


@pytest.mark.parametrize(
    'stage',
    [
        'file',
        pytest.param('inner', marks=pytest.mark.skipif(os.name == 'nt', reason='Windows does not flush a directory')),
    ],
)
def test_io_error_flushing_the_copy_before_installation_leaves_no_target(
    tmp_path: Path, source_file: tuple[Path, Manifest], monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    source, _ = source_file
    destination = tmp_path / 'publication'
    before = set(tmp_path.iterdir())
    flushes = fail_a_flush(monkeypatch, destination, stage, errno.EIO)

    with pytest.raises((OSError, IndexStorageError)):
        _ = publish(source, destination)

    assert (stage, False) in flushes
    assert set(tmp_path.iterdir()) == before


def test_rename_failure_releases_the_destination(
    tmp_path: Path, source_file: tuple[Path, Manifest], monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _ = source_file
    destination = tmp_path / 'publication'
    before = set(tmp_path.iterdir())
    attempted: list[Path] = []

    def intercepted(operation: Callable[..., None]) -> Callable[..., None]:
        def rename(old: str | Path, new: str | Path, *args: Any, **kwargs: Any) -> None:
            if Path(new) == destination:
                staged = Path(old)
                assert (staged / 'index.sqlite3').is_file()
                attempted.append(staged)
                raise OSError(errno.EIO, 'injected rename failure')
            operation(old, new, *args, **kwargs)

        return rename

    monkeypatch.setattr(os, 'rename', intercepted(os.rename))
    monkeypatch.setattr(os, 'replace', intercepted(os.replace))

    with pytest.raises((OSError, IndexStorageError)):
        _ = publish(source, destination)

    assert attempted
    assert set(tmp_path.iterdir()) == before


def refuse_vacuum_copy(attempted: list[str], sql: str) -> None:
    if re.match(r'^\s*VACUUM\b(?s:.*?)\bINTO\b', sql, flags=re.IGNORECASE):
        attempted.append(sql)
        error = sqlite3.OperationalError('database or disk is full')
        error.sqlite_errorcode = sqlite3.SQLITE_FULL
        error.sqlite_errorname = 'SQLITE_FULL'
        raise error


def fail_a_vacuum(monkeypatch: pytest.MonkeyPatch) -> list[str]:  # noqa: C901 - both DB-API execute routes
    attempted: list[str] = []

    class FullCursor(sqlite3.Cursor):
        @override
        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            refuse_vacuum_copy(attempted, sql)
            return super().execute(sql, parameters)

    class FullConnection(sqlite3.Connection):
        @override
        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            refuse_vacuum_copy(attempted, sql)
            return super().execute(sql, parameters)

        @overload
        def cursor(self, factory: None = None) -> FullCursor: ...

        @overload
        def cursor[Cursor: sqlite3.Cursor](self, factory: Callable[[sqlite3.Connection], Cursor]) -> Cursor: ...

        @override
        def cursor(self, factory: Callable[[sqlite3.Connection], sqlite3.Cursor] | None = None) -> sqlite3.Cursor:
            return super().cursor(factory or FullCursor)

    monkeypatch.setattr(sqlite3, 'connect', partial(sqlite3.connect, factory=FullConnection))
    return attempted


def test_disk_full_during_vacuum_leaves_the_entire_destination_parent_unchanged(
    tmp_path: Path, source_file: tuple[Path, Manifest], monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _ = source_file
    destination = tmp_path / 'publication'
    before = set(tmp_path.iterdir())
    attempted = fail_a_vacuum(monkeypatch)

    with pytest.raises(IndexStorageError) as error:
        _ = publish(source, destination)

    assert error.value.code == 'storage' and attempted
    assert set(tmp_path.iterdir()) == before


@pytest.mark.skipif(os.name == 'nt', reason='Windows does not flush a directory')
def test_parent_flush_io_error_reports_uncertain_durability_and_leaves_the_complete_copy(
    tmp_path: Path, source_file: tuple[Path, Manifest], monkeypatch: pytest.MonkeyPatch
) -> None:
    source, active = source_file
    destination = tmp_path / 'publication'
    flushes = fail_a_flush(monkeypatch, destination, 'parent', errno.EIO)
    receipt = None

    with pytest.raises(IndexStorageError) as error:
        receipt = publish(source, destination)

    assert receipt is None
    assert error.value.code == 'storage'
    message = str(error.value).lower()
    assert all(phrase in message for phrase in ('complete', 'power failure', 'delete', 'publish again'))
    assert ('file', False) in flushes and ('inner', False) in flushes and ('parent', True) in flushes
    copy = destination / 'index.sqlite3'
    assert SemanticIndex(SqliteStore(copy)).verify_active().manifest == active
    with pytest.raises(FileExistsError):
        _ = publish(source, destination)


@pytest.mark.skipif(os.name == 'nt', reason='Windows does not flush a directory')
@pytest.mark.parametrize('stage', ['inner', 'parent'])
@pytest.mark.parametrize('number', [errno.EINVAL, errno.ENOTSUP], ids=['EINVAL', 'ENOTSUP'])
def test_an_unsupported_directory_flush_is_not_a_publication_error(
    tmp_path: Path, source_file: tuple[Path, Manifest], monkeypatch: pytest.MonkeyPatch, stage: str, number: int
) -> None:
    source, active = source_file
    destination = tmp_path / 'publication'
    flushes = fail_a_flush(monkeypatch, destination, stage, number)

    receipt = publish(source, destination)

    assert (stage, stage == 'parent') in flushes
    assert (receipt.build_id, receipt.sha256) == (active.build_id, digest(destination / 'index.sqlite3'))


def test_two_publishers_get_one_complete_copy_and_one_file_exists_error(
    tmp_path: Path, source_file: tuple[Path, Manifest]
) -> None:
    first, _ = source_file
    second = tmp_path / 'second.sqlite3'
    _ = served(opened(SqliteStore(second)), [record('second', 'another source copy')])
    destination = tmp_path / 'publication'
    ready = Barrier(_TWO_THREADS)

    def try_to_publish(source: Path) -> PublishedSqlite:
        _ = ready.wait(_WAIT)
        return publish(source, destination)

    with ThreadPoolExecutor(max_workers=_TWO_THREADS) as threads:
        calls = [threads.submit(try_to_publish, path) for path in (first, second)]
        receipts = []
        conflicts = 0
        for call in calls:
            try:
                receipts.append(call.result(_WAIT))
            except FileExistsError:
                conflicts += 1

    assert conflicts == 1
    [receipt] = receipts
    copy = destination / 'index.sqlite3'
    assert set(destination.iterdir()) == {copy}
    active = SemanticIndex(SqliteStore(copy)).verify_active().manifest
    assert (receipt.build_id, receipt.sha256) == (active.build_id, digest(copy))


def watch_python_file_opens(monkeypatch: pytest.MonkeyPatch, target: Path, action: Callable[[], None]) -> None:
    """Observe an open of the payload by Python, independent of the digest helper. SQLite C opens are separate."""

    def intercepted(opener: Callable[..., Any]) -> Callable[..., Any]:
        def open_file(file: str | bytes | int | Path, *args: Any, **kwargs: Any) -> Any:
            resource = opener(file, *args, **kwargs)
            if isinstance(file, (str, Path)) and Path(file) == target:
                action()
            return resource

        return open_file

    monkeypatch.setattr(builtins, 'open', intercepted(builtins.open))
    monkeypatch.setattr(io, 'open', intercepted(io.open))
    monkeypatch.setattr(os, 'open', intercepted(os.open))


def test_published_digest_is_checked_on_first_use_and_not_at_construction(
    snapshot: Snapshot, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_opens = watch_sqlite_opens(monkeypatch, snapshot.path)
    payload_opens: list[Path] = []
    watch_python_file_opens(monkeypatch, snapshot.path, lambda: payload_opens.append(snapshot.path))

    reader = SqliteStore(snapshot.path, published='0' * 64)

    assert not database_opens and not payload_opens
    with pytest.raises(IndexStorageError) as error:
        _ = reader.read_catalog()
    assert error.value.code == 'published_changed'
    assert payload_opens


@pytest.mark.parametrize(
    'value', ['', 'a' * 63, 'a' * 65, 'A' * 64, 'g' * 64], ids=['empty', 'short', 'long', 'uppercase', 'not-hex']
)
def test_a_malformed_published_digest_is_rejected_at_construction(tmp_path: Path, value: str) -> None:
    missing = tmp_path / 'never-created.sqlite3'

    with pytest.raises(ValueError):
        _ = SqliteStore(missing, published=value)

    assert not missing.exists()


def test_published_reader_uses_read_only_sqlite_and_creates_no_sidecars(
    snapshot: Snapshot, monkeypatch: pytest.MonkeyPatch
) -> None:
    opens = watch_sqlite_opens(monkeypatch, snapshot.path)
    with permissions(snapshot.path, 0o444), permissions(snapshot.path.parent, 0o555):
        store = SqliteStore(snapshot.path, published=snapshot.sha256)
        reader = SemanticIndex(store)
        assert store.ranking == SqliteStore(snapshot.path).ranking
        assert reader.verify_active().manifest == snapshot.manifest
        assert reader.search_page('alpha', mode='lexical').hits
        assert set(snapshot.path.parent.iterdir()) == {snapshot.path}
    assert_read_only_connections(opens)
    assert digest(snapshot.path) == snapshot.sha256


def test_two_first_readers_share_one_payload_verification(snapshot: Snapshot, monkeypatch: pytest.MonkeyPatch) -> None:
    store = SqliteStore(snapshot.path, published=snapshot.sha256)
    opens: list[Path] = []
    first_verification, second_request = Event(), Event()

    def reading_payload() -> None:
        opens.append(snapshot.path)
        if len(opens) == 1:
            first_verification.set()
            assert second_request.wait(_WAIT), 'the second reader never requested the file'

    def next_reader() -> object:
        second_request.set()
        return store.read_catalog()

    watch_python_file_opens(monkeypatch, snapshot.path, reading_payload)
    with ThreadPoolExecutor(max_workers=_TWO_THREADS) as readers:
        first = readers.submit(store.read_catalog)
        assert first_verification.wait(_WAIT), 'the first reader did not open the payload for verification'
        second = readers.submit(next_reader)
        assert first.result(_WAIT) == second.result(_WAIT) is not None
    assert opens == [snapshot.path]


def test_two_threads_in_turn_take_the_rows_of_one_published_read(snapshot: Snapshot) -> None:
    rows = opened(SqliteStore(snapshot.path, published=snapshot.sha256)).read_vectors(snapshot.manifest.build_id)
    first = next(rows)

    with ThreadPoolExecutor(max_workers=1) as other:
        rest = other.submit(list, rows).result(_WAIT)

    plain = opened(SqliteStore(snapshot.path)).read_vectors(snapshot.manifest.build_id)
    assert [one.key for one in [first, *rest]] == [one.key for one in plain]


@pytest.mark.filterwarnings('ignore:.*multi-threaded, use of fork:DeprecationWarning')
@pytest.mark.skipif(not hasattr(os, 'fork'), reason='the system has no fork')
def test_a_forked_process_reads_while_a_lost_thread_was_verifying(
    snapshot: Snapshot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child has the lock of that thread, but not the thread that would release it."""
    store = SqliteStore(snapshot.path, published=snapshot.sha256)
    verifying, forked = Event(), Event()
    parent = os.getpid()

    def hold() -> None:
        if os.getpid() == parent:
            verifying.set()
            assert forked.wait(_WAIT)

    watch_python_file_opens(monkeypatch, snapshot.path, hold)
    with ThreadPoolExecutor(max_workers=1) as readers:
        reading = readers.submit(store.read_catalog)
        assert verifying.wait(_WAIT)
        child = os.fork()
        if child == 0:
            _ = signal.alarm(_WAIT)  # ends a child that waits for ever
            found = None
            try:
                found = store.read_catalog()
            finally:
                os._exit(0 if found is not None else 1)
        forked.set()
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
        assert reading.result(_WAIT) is not None


def change_publication(path: Path, change: str) -> None:
    if change == 'missing':
        path.unlink()
    elif change in {'wal', 'journal'}:
        _ = path.with_name(f'{path.name}-{change}').write_bytes(b'')
    elif change == 'cut':
        half = path.stat().st_size // 2
        with path.open('r+b') as file:
            _ = file.truncate(half)
    elif change == 'touched':
        info = path.stat()
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 2_000_000_000))
    else:
        assert change in {'replaced', 'same-content'}
        replace_publication(path, with_same_bytes=change == 'same-content')


def replace_publication(path: Path, *, with_same_bytes: bool) -> None:
    other = path.with_name('replacement.sqlite3')
    _ = other.write_bytes(path.read_bytes())
    if not with_same_bytes:
        with closing(sqlite3.connect(other)) as connection, connection:
            _ = connection.execute('CREATE TABLE other_content (one TEXT)')
    _ = other.replace(path)


@pytest.mark.parametrize('change', ['missing', 'replaced', 'cut', 'wal', 'journal'])
def test_a_changed_publication_is_refused_on_the_first_read(snapshot: Snapshot, change: str) -> None:
    change_publication(snapshot.path, change)
    reader = SqliteStore(snapshot.path, published=snapshot.sha256)

    with pytest.raises(IndexStorageError) as error:
        _ = reader.read_catalog()

    assert error.value.code == 'published_changed'


@pytest.mark.parametrize('change', ['missing', 'replaced', 'same-content', 'touched', 'cut', 'wal', 'journal'])
def test_a_changed_publication_is_refused_between_reads(snapshot: Snapshot, change: str) -> None:
    reader = SqliteStore(snapshot.path, published=snapshot.sha256)
    assert reader.read_catalog() is not None
    change_publication(snapshot.path, change)

    with pytest.raises(IndexStorageError) as error:
        _ = reader.read_catalog()

    assert error.value.code == 'published_changed'


def replace_with_another_build(path: Path) -> Manifest:
    source = path.parent.parent / 'different.sqlite3'
    other = served(opened(SqliteStore(source)), [record('different', 'different active build')])
    replacement = source.with_name('different-copy.sqlite3')
    with closing(sqlite3.connect(sqlite_uri(source, 'ro'), uri=True)) as connection:
        _ = connection.execute('VACUUM INTO ?', (str(replacement),))
    _ = replacement.replace(path)
    return other


@pytest.mark.parametrize('method', ['search_page', 'verify_active', 'list_builds'])
@pytest.mark.parametrize('change', ['replaced', 'missing', 'fresh-missing'])
def test_index_reads_keep_the_published_changed_error(snapshot: Snapshot, change: str, method: str) -> None:
    if change == 'fresh-missing':
        snapshot.path.unlink()
    reader = SemanticIndex(SqliteStore(snapshot.path, published=snapshot.sha256))
    if change != 'fresh-missing':
        assert reader.search_page('alpha', mode='lexical').manifest == snapshot.manifest
        if change == 'replaced':
            other = replace_with_another_build(snapshot.path)
            assert other.build_id != snapshot.manifest.build_id
        else:
            snapshot.path.unlink()
    operations: dict[str, Callable[[], object]] = {
        'search_page': lambda: reader.search_page('alpha', mode='lexical'),
        'verify_active': reader.verify_active,
        'list_builds': reader.list_builds,
    }

    with pytest.raises(IndexStorageError) as error:
        _ = operations[method]()

    assert error.value.code == 'published_changed'


def test_identical_bytes_replaced_before_first_use_can_still_be_verified(snapshot: Snapshot) -> None:
    reader = SqliteStore(snapshot.path, published=snapshot.sha256)
    replace_publication(snapshot.path, with_same_bytes=True)

    assert SemanticIndex(reader).verify_active().manifest == snapshot.manifest


@pytest.mark.parametrize(
    'change',
    [
        'touched',
        pytest.param(
            'same-content',
            marks=pytest.mark.skipif(os.name == 'nt', reason='the test replaces a file with an open Python descriptor'),
        ),
    ],
)
def test_first_verification_refuses_a_metadata_change_while_hashing(
    snapshot: Snapshot, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    reader = SqliteStore(snapshot.path, published=snapshot.sha256)
    changed = False

    def at_payload_open() -> None:
        nonlocal changed
        if not changed:
            changed = True
            change_publication(snapshot.path, change)

    with monkeypatch.context() as patch:
        watch_python_file_opens(patch, snapshot.path, at_payload_open)
        with pytest.raises(IndexStorageError) as error:
            _ = reader.read_catalog()

    assert changed and digest(snapshot.path) == snapshot.sha256
    assert error.value.code == 'published_changed'


@pytest.mark.skipif(os.name == 'nt', reason='the test mutates an SQLite file with an open read descriptor')
@pytest.mark.parametrize('change', ['missing', 'replaced', 'same-content', 'touched', 'cut', 'wal'])
def test_a_scan_can_yield_a_row_then_report_a_changed_publication_at_its_end(snapshot: Snapshot, change: str) -> None:
    store = SqliteStore(snapshot.path, published=snapshot.sha256)
    with closing(store.scan(snapshot.manifest.build_id)) as rows:
        assert next(rows).id.key
        change_publication(snapshot.path, change)

        with pytest.raises(IndexStorageError) as error:
            _ = list(rows)

    assert error.value.code == 'published_changed'


@pytest.mark.parametrize('method', ['words', 'embedded'])
def test_other_streaming_reads_notice_a_sidecar_after_yielding(snapshot: Snapshot, method: str) -> None:
    store = SqliteStore(snapshot.path, published=snapshot.sha256)
    build = snapshot.manifest.build_id
    reader = store.words(build, ('alpha',), Filter()) if method == 'words' else store.embedded(build)
    with closing(reader) as rows:
        assert next(rows)[0].key
        change_publication(snapshot.path, 'wal')

        with pytest.raises(IndexStorageError) as error:
            _ = list(rows)

    assert error.value.code == 'published_changed'


@pytest.mark.skipif(os.name == 'nt', reason='requires POSIX change-time semantics for chmod')
def test_published_reader_notices_chmod_with_unchanged_mtime_and_contents(snapshot: Snapshot) -> None:
    store = SqliteStore(snapshot.path, published=snapshot.sha256)
    assert store.read_catalog() is not None
    before = snapshot.path.stat()
    changed_mode = stat.S_IMODE(before.st_mode) ^ stat.S_IWUSR
    with permissions(snapshot.path, changed_mode):
        assert snapshot.path.stat().st_mtime_ns == before.st_mtime_ns
        assert snapshot.path.stat().st_ctime_ns != before.st_ctime_ns
        assert digest(snapshot.path) == snapshot.sha256

        with pytest.raises(IndexStorageError) as error:
            _ = store.read_catalog()

    assert error.value.code == 'published_changed'


def try_leasing(store: SqliteStore, build: str) -> None:
    with store.lease(build):
        pytest.fail('a published reader took a lease')


@pytest.mark.parametrize('operation', ['catalog', 'create', 'write', 'finish', 'remove', 'lease'])
def test_published_writes_and_leases_are_missing_capabilities(snapshot: Snapshot, operation: str) -> None:
    store = SqliteStore(snapshot.path, published=snapshot.sha256)
    build = snapshot.manifest.build_id
    operations: dict[str, Callable[[], object]] = {
        'catalog': lambda: store.replace_catalog('{}', expected='irrelevant'),
        'create': lambda: store.create('f' * 32, layout()),
        'write': lambda: store.write(build, []),
        'finish': lambda: store.finish(build),
        'remove': lambda: store.remove(build),
        'lease': lambda: try_leasing(store, build),
    }

    with pytest.raises(IndexCapabilityError) as error:
        _ = operations[operation]()

    assert error.value.code == 'missing_capability'
    assert set(snapshot.path.parent.iterdir()) == {snapshot.path}
    assert digest(snapshot.path) == snapshot.sha256


def test_published_first_read_refuses_a_foreign_exclusive_lock_in_under_ten_seconds(snapshot: Snapshot) -> None:
    reader = SqliteStore(snapshot.path, published=snapshot.sha256)
    # Release the real SQLite lock even if a buggy reader is still waiting at the asserted deadline.
    with ThreadPoolExecutor(max_workers=1) as threads, closing(sqlite3.connect(snapshot.path)) as writer:
        assert writer.execute('PRAGMA journal_mode').fetchone() == ('delete',)
        _ = writer.execute('BEGIN EXCLUSIVE')
        with pytest.raises(StoreLockedError) as error:
            _ = threads.submit(reader.read_catalog).result(9.5)

    assert error.value.code == 'store_locked'
