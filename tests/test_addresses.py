"""The address of a server where a path or a name belongs. It can hold a password, so it is refused and never shown."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import traceback
from typing import Any
from typing import cast

import pytest

from index_subject import RELEASE
from index_subject import built
from index_subject import opened
from index_subject import served
from postgres_client import OWNER
from postgres_subject import Server
from postgres_subject import server
from terminology_semantic_index.deployment import load_deployment
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.sqlite_store import SqliteStore

PASSWORD = 'hunter2'  # noqa: S105 - of nobody
ADDRESSES = {
    'postgresql': f'postgresql://someone:{PASSWORD}@db.example/terms',
    'https': f'https://someone:{PASSWORD}@db.example:9200',
    'in-capitals': f'POSTGRESQL://someone:{PASSWORD}@db.example/terms',
    'of-a-driver': f'postgresql+psycopg://someone:{PASSWORD}@db.example/terms',
    'without-a-scheme': f'someone:{PASSWORD}@db.example/terms',
    'settings': f'host=db.example user=someone password={PASSWORD}',
}


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty one, in which a relative path would be."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def refusal(call: Callable[[], object]) -> str:
    """The message of a ``ValueError`` that shows the password nowhere: not in its chain, its details or its traceback."""
    with pytest.raises(ValueError, match='address of a server') as refused:
        _ = call()
    error = refused.value
    shown = [*traceback.format_exception(error), repr(error), repr(error.args), repr(getattr(error, 'details', None))]
    assert PASSWORD not in ' '.join(shown)
    assert (error.__cause__, error.__context__) == (None, None) or error.__suppress_context__
    return str(error)


@pytest.mark.parametrize('of', [str, Path], ids=['text', 'path'])
@pytest.mark.parametrize('address', ADDRESSES.values(), ids=ADDRESSES)
def test_no_store_in_a_file_can_have_the_address_of_a_server(
    folder: Path, caplog: pytest.LogCaptureFixture, address: str, of: type[str | Path]
) -> None:
    _ = refusal(lambda: SqliteStore(cast('Any', of)(address)))

    assert list(folder.iterdir()) == []
    assert caplog.text == ''


def test_an_address_that_only_its_slashes_show_is_refused(folder: Path) -> None:
    _ = refusal(lambda: SqliteStore(cast('Any', f'jdbc:postgresql://db.example/terms?user=someone&key={PASSWORD}')))

    assert list(folder.iterdir()) == []


@pytest.mark.parametrize('address', ADDRESSES.values(), ids=ADDRESSES)
def test_no_role_can_be_the_address_of_a_server(address: str) -> None:
    """The server would write it into its log."""

    def connect() -> Any:
        pytest.fail('a connection was made')

    assert '`role`' in refusal(lambda: PostgresStore(connect, 'terms', role=address))


@pytest.mark.parametrize('address', ADDRESSES.values(), ids=ADDRESSES)
def test_a_server_never_gets_a_role_that_is_an_address(address: str) -> None:
    """With a real one: what it is asked, it can write into its log."""
    asked: list[str] = []
    made = Server(server(), before=lambda _, query: asked.append(query))

    def use() -> None:
        _ = built(opened(PostgresStore(made.connect, made.schema(), role=address)))

    _ = refusal(use)
    assert asked == []


STORES = {
    'store.path': 'kind = "sqlite"\npath = "{}"',
    'store.role': 'kind = "postgresql"\nschema = "terms"\nconnect = "os:getcwd"\nrole = "{}"',
    'store.schema': 'kind = "postgresql"\nschema = "{}"\nconnect = "os:getcwd"\nrole = "reader"',
    'store.prefix': 'kind = "opensearch"\nprefix = "{}"\nsend = "os:getcwd"',
}


def deployment_file(folder: Path, store: str, name: str) -> Path:
    file = folder / 'deployment.toml'
    _ = file.write_text(f'format = 1\nprovider = "json:loads"\nsources = []\n[store]\n{store.format(name)}\n')
    return file


@pytest.mark.parametrize('address', ADDRESSES.values(), ids=ADDRESSES)
@pytest.mark.parametrize('key', STORES)
def test_no_deployment_file_can_name_an_address(folder: Path, key: str, address: str) -> None:
    file = deployment_file(folder, STORES[key], address)

    with pytest.raises(ValueError, match=key) as refused:
        _ = load_deployment(file)

    assert PASSWORD not in ' '.join(traceback.format_exception(refused.value))
    assert list(folder.iterdir()) == [file]


@pytest.mark.parametrize('key', STORES)
def test_a_deployment_file_with_a_name_is_taken(folder: Path, key: str) -> None:
    _ = load_deployment(deployment_file(folder, STORES[key], 'terms'))


@pytest.mark.parametrize('address', ADDRESSES.values(), ids=ADDRESSES)
def test_no_schema_and_no_prefix_can_be_an_address(address: str) -> None:
    def unused(*_: object) -> Any:
        pytest.fail('a server was asked')

    for make in (lambda: PostgresStore(unused, address, role='reader'), lambda: OpenSearchStore(unused, address)):
        with pytest.raises(ValueError, match=r'\S') as refused:
            _ = make()
        assert PASSWORD not in ' '.join(traceback.format_exception(refused.value))


@pytest.mark.parametrize('role', ['reader', 'Reader Two', 'someone@example.org', 'DOMAIN\\someone', 'svc:team', OWNER])
def test_other_names_of_roles_are_taken(role: str) -> None:
    _ = PostgresStore(lambda: pytest.fail('a connection was made'), 'terms', role=role)


@pytest.mark.parametrize(
    'name',
    [
        'index.sqlite3',
        'data/index.sqlite3',
        'ncit@24.01.sqlite3',
        '2026-12-30T08:00.sqlite3',
        ':memory:',
        'file:ncit.sqlite3',
        'my password.sqlite3',
    ],
)
def test_other_names_of_files_are_taken(folder: Path, name: str) -> None:
    """Each is the name of a file, also those that mean something else to SQLite itself."""
    index = opened(SqliteStore(Path(name)))
    _ = served(index)

    assert index.search_page('alpha', mode='lexical').total > 0
    assert (folder / name).is_file()


def test_a_path_of_windows_is_taken() -> None:
    _ = SqliteStore(Path('C:\\data\\a@b.sqlite3'))
    _ = SqliteStore(Path('C:/data/a@b.sqlite3'))


@pytest.mark.parametrize('name', ['v1:2@home.sqlite3', 'my password = x.sqlite3', f'someone:{PASSWORD}@db.example'])
def test_a_file_that_is_there_is_taken_whatever_its_name_is(folder: Path, name: str) -> None:
    _ = served(opened(SqliteStore(folder / 'index.sqlite3')))
    os.rename(folder / 'index.sqlite3', folder / name)

    for path in (Path(name), folder / name):
        assert opened(SqliteStore(path)).search_page('alpha', mode='lexical').total > 0


def test_a_new_file_in_a_folder_that_is_there_is_taken_whatever_the_name_of_the_folder_is(folder: Path) -> None:
    odd = folder / '2026-12-30T08:00@home'
    odd.mkdir()

    for path in (odd / 'one.sqlite3', Path(odd.name, 'data', 'two.sqlite3'), odd / 'ncit@24.sqlite3'):
        assert built(opened(SqliteStore(path))).releases == (RELEASE,)
    deployed = load_deployment(deployment_file(odd, STORES['store.path'], 'three.sqlite3'))
    _ = deployed.open(lambda *_: None, with_provider=False)


@pytest.mark.parametrize('address', ADDRESSES.values(), ids=ADDRESSES)
def test_an_address_that_was_joined_to_a_folder_is_refused_too(folder: Path, address: str) -> None:
    _ = refusal(lambda: SqliteStore(folder / address))
    _ = refusal(lambda: SqliteStore(folder / 'data' / address))

    assert list(folder.iterdir()) == []


def test_a_path_on_a_disk_that_is_not_there_is_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    """On Windows not even the first part of a path has to be there."""
    monkeypatch.setattr(os.path, 'lexists', lambda _: False)

    _ = refusal(lambda: SqliteStore(Path(f'/data/someone:{PASSWORD}@db.example')))
    _ = SqliteStore(Path('/2026-12-30T08:00@home/index.sqlite3'))


class Named:
    """What is a path for Python and no ``Path``. Its text is not its path."""

    def __init__(self, path: str) -> None:
        self._path = path

    def __fspath__(self) -> str:
        return self._path


@pytest.mark.parametrize('address', ADDRESSES.values(), ids=ADDRESSES)
def test_an_address_in_another_kind_of_path_is_refused_too(folder: Path, address: str) -> None:
    _ = refusal(lambda: SqliteStore(cast('Any', Named(address))))

    assert list(folder.iterdir()) == []


def test_an_entry_of_a_folder_is_a_file_that_is_there(folder: Path) -> None:
    _ = served(opened(SqliteStore(folder / 'index.sqlite3')))
    os.rename(folder / 'index.sqlite3', folder / 'v1:2@home.sqlite3')
    [entry] = [one for one in os.scandir() if one.name == 'v1:2@home.sqlite3']

    assert opened(SqliteStore(cast('Any', entry))).search_page('alpha', mode='lexical').total > 0
