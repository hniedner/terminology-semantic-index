"""The address of a server where a path or a name belongs. It can hold a password, so it is refused and never shown."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
import errno
import json
import os
from pathlib import Path
import traceback
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import pytest

from index_subject import RELEASE
from index_subject import built
from index_subject import opened
from index_subject import served
from operator_site import Operator
from operator_site import installed
from postgres_client import OWNER
from postgres_subject import Server
from postgres_subject import server
from terminology_semantic_index.deployment import load_deployment
from terminology_semantic_index.errors import ConfigurationError
from terminology_semantic_index.evaluation_sets import load_questions
from terminology_semantic_index.evaluation_sets import load_set
from terminology_semantic_index.exporting import write_vectors
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.sources import load_source
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    from operator_site import Tsi

PASSWORD = 'hunter2'  # noqa: S105 - of nobody
ADDRESSES = {
    'postgresql': f'postgresql://someone:{PASSWORD}@db.example/terms',
    'https': f'https://someone:{PASSWORD}@db.example:9200',
    'in-capitals': f'POSTGRESQL://someone:{PASSWORD}@db.example/terms',
    'of-a-driver': f'postgresql+psycopg://someone:{PASSWORD}@db.example/terms',
    'without-a-scheme': f'someone:{PASSWORD}@db.example/terms',
    'settings': f'host=db.example user=someone password={PASSWORD}',
}


# With signs that Python and JSON write in another way.
ODD = {
    'quoted': """postgresql://someone:hun'ter"2\\x@db.example/terms""",
    'no-utf-8': f'someone:{PASSWORD}\udcff@db.example',
    'token': f'https://{PASSWORD}@db.example/terms',
    'after-a-slash': f'someone:/{PASSWORD}@db.example',
    'after-a-slash-in-an-address': f'postgresql:/someone:/{PASSWORD}@db.example/terms',
    'in-two-lines': f'postgresql:\n//someone:{PASSWORD}@db.example/terms',
    'with-a-line-break-before-the-host': f'someone:{PASSWORD}\n@db.example',
}


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty one, in which a relative path would be."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def refusal(call: Callable[[], object]) -> str:
    """The message of a ``ValueError`` that shows the password nowhere."""
    with pytest.raises(ValueError, match='address of a server') as refused:
        _ = call()
    assert_hidden(refused.value)
    return str(refused.value)


def assert_hidden(error: BaseException) -> None:
    """The password is not in the chain of the error, its details or its traceback."""
    shown = [*traceback.format_exception(error), repr(error), repr(error.args), repr(getattr(error, 'details', None))]
    assert PASSWORD not in ' '.join(shown)
    assert (error.__cause__, error.__context__) == (None, None) or error.__suppress_context__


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


SOURCE = """format = 1
source = "colours"
key = "id"
text_policy = "colours-1"

[[text]]
kind = "name"
path = "label"
"""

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


READS: dict[str, Callable[[Any], object]] = {
    'load_deployment': lambda path: load_deployment(Path(path)),
    'load_set': load_set,
    'load_questions': load_questions,
    'load_source': load_source,
}


@pytest.mark.parametrize('of', [str, Path, Named], ids=['text', 'path', 'other'])
@pytest.mark.parametrize('address', [*ADDRESSES.values(), *ODD.values()], ids=[*ADDRESSES, *ODD])
@pytest.mark.parametrize('read', READS.values(), ids=READS)
def test_a_file_to_read_that_is_an_address_is_not_shown(
    read: Callable[[Any], object], address: str, of: type[str | Path | Named]
) -> None:
    with pytest.raises((FileNotFoundError, ConfigurationError)) as failed:
        _ = read(of(address))

    assert_hidden(failed.value)
    assert 'the address of a server' in str(failed.value)


@pytest.mark.parametrize('of', [str, Path], ids=['text', 'path'])
@pytest.mark.parametrize('address', ADDRESSES.values(), ids=ADDRESSES)
def test_a_folder_to_export_to_that_is_an_address_is_not_shown(
    folder: Path, address: str, of: type[str | Path]
) -> None:
    """Keep the old missing-path exception without including the address."""
    index = opened(SqliteStore(folder / 'index.sqlite3'))
    build_id = served(index).build_id

    with pytest.raises(FileNotFoundError) as failed:
        _ = index.export_vectors(build_id, cast('Any', of)(f'{address}/not-there/new'))

    assert_hidden(failed.value)
    assert failed.value.errno == errno.ENOENT
    assert 'address of a server' in str(failed.value)


EXPORT_TARGETS = (
    pytest.param(f'postgresql://someone:{PASSWORD}@example/terms', id='uri'),
    pytest.param(f'someone:{PASSWORD}@example', id='userinfo'),
    pytest.param(
        f'//someone:{PASSWORD}@example/export',
        marks=pytest.mark.skipif(os.name == 'nt', reason='do not probe a Windows UNC path'),
        id='network-style',
    ),
    pytest.param(f'host=example user=someone password={PASSWORD}', id='settings'),
    pytest.param(f'--password={PASSWORD}', id='option-with-equals'),
    pytest.param(f'passwd={PASSWORD}', id='passwd'),
)
ORDINARY_EXPORTS = ('R&D vectors', "Anna's vectors", 'vectors#2', 'vectors [test]', 'vectors@2026-12-30', 'a=b')


@pytest.mark.parametrize('target', EXPORT_TARGETS)
@pytest.mark.parametrize('entry', ['index', 'writer'])
def test_python_export_refuses_an_address_before_making_a_folder(folder: Path, target: str, entry: str) -> None:
    path = Path(target)
    index = opened(SqliteStore(folder / 'index.sqlite3'))
    manifest = served(index)
    before = set(folder.rglob('*'))

    with pytest.raises(FileNotFoundError) as failed:
        if entry == 'index':
            _ = index.export_vectors(manifest.build_id, path)
        else:
            with closing(index.read_vectors(manifest.build_id)) as texts:
                write_vectors(path, manifest, texts)

    assert failed.value.errno == errno.ENOENT
    assert 'address of a server' in str(failed.value)
    assert_hidden(failed.value)
    assert set(folder.rglob('*')) == before


@pytest.mark.parametrize('target', EXPORT_TARGETS)
def test_tsi_refuses_an_address_as_export_destination_without_quoting_it(
    folder: Path, monkeypatch: pytest.MonkeyPatch, tsi: Tsi, target: str
) -> None:
    site = next(installed(Operator(folder), monkeypatch))
    file = site.deployment(store='kind = "sqlite"\npath = "../work/index.sqlite3"')
    build = served(opened(SqliteStore(site.work / 'index.sqlite3')))
    before = set(site.work.rglob('*'))

    run = tsi('export', file, build.build_id, f'--to={target}', '--show-errors')

    assert 'address of a server' in run.failed(2, 'invalid_call')
    assert PASSWORD not in run.err and PASSWORD not in run.out
    assert set(site.work.rglob('*')) == before


@pytest.mark.parametrize('name', ORDINARY_EXPORTS)
def test_export_accepts_ordinary_names_with_punctuation(
    folder: Path, monkeypatch: pytest.MonkeyPatch, tsi: Tsi, name: str
) -> None:
    site = next(installed(Operator(folder), monkeypatch))
    file = site.deployment(store='kind = "sqlite"\npath = "../work/index.sqlite3"')
    index = opened(SqliteStore(site.work / 'index.sqlite3'))
    build = served(index)
    python = site.work / f'{name}-python'

    assert index.export_vectors(build.build_id, python) == build
    result = tsi('export', file, build.build_id, '--to', name).succeeded()

    assert result['folder'] == name
    assert {one.name for one in python.iterdir()} == {'manifest.json', 'texts.jsonl', 'vectors.npy'}
    assert {one.name for one in (site.work / name).iterdir()} == {'manifest.json', 'texts.jsonl', 'vectors.npy'}


def test_an_existing_export_destination_with_an_address_like_name_is_not_replaced_in_either_entry_point(
    folder: Path, monkeypatch: pytest.MonkeyPatch, tsi: Tsi
) -> None:
    site = next(installed(Operator(folder), monkeypatch))
    file = site.deployment(store='kind = "sqlite"\npath = "../work/index.sqlite3"')
    index = opened(SqliteStore(site.work / 'index.sqlite3'))
    build = served(index)
    existing = site.work / f'password={PASSWORD}'
    existing.mkdir()
    (existing / 'keep').touch()

    with pytest.raises(FileExistsError):
        _ = index.export_vectors(build.build_id, existing)
    run = tsi('export', file, build.build_id, f'--to={existing.name}')

    assert 'exists' in run.failed(2, 'invalid_call').lower()
    assert list(existing.iterdir()) == [existing / 'keep']


def test_an_error_about_a_file_keeps_its_kind_and_its_number() -> None:
    """A program that asks for them goes on working, and an ordinary name is still shown."""
    for read in (load_set, load_questions, load_source):
        for name in ('not-there.toml', ADDRESSES['postgresql']):
            with pytest.raises(FileNotFoundError) as failed:
                _ = read(Path(name))
            assert (failed.value.errno, failed.value.strerror) == (errno.ENOENT, os.strerror(errno.ENOENT))
            assert ('not-there.toml' in str(failed.value)) == (name == 'not-there.toml')


def test_a_file_to_read_that_is_there_is_read_whatever_its_name_is(folder: Path) -> None:
    file = deployment_file(folder, STORES['store.path'], 'index.sqlite3').rename(folder / 'v1:2@home.toml')

    _ = load_deployment(file)


# Arguments of `tsi`


@pytest.mark.parametrize('address', [*ADDRESSES.values(), *ODD.values()], ids=[*ADDRESSES, *ODD])
@pytest.mark.parametrize(
    'arguments',
    [
        ['{}', 'deployment.toml'],
        ['list', '{}'],
        ['list', 'deployment.toml', '{}'],
        ['check', 'deployment.toml', '--mode', '{}'],
        ['activate', 'deployment.toml', '{}'],
        ['activate', 'deployment.toml', 'a-build', '--keep', '{}'],
        ['export', 'deployment.toml', '{build}', '--to', '{}/not-there/new'],
        ['export', 'deployment.toml', '{build}', '--to={}/not-there/new'],
        ['compare', 'deployment.toml', '{build}', '--questions', '{}'],
        ['build', 'deployment.toml', '--sample', '--release', '1', '--records', '{}'],
        ['build', 'deployment.toml', '--sample', '--release', '1', '--records', 'colours={}'],
        ['build', 'deployment.toml', '--sample', '--release', 'other={}', '--records', 'colours.jsonl'],
    ],
    ids=' '.join,
)
def test_no_argument_that_is_an_address_is_shown(
    folder: Path, monkeypatch: pytest.MonkeyPatch, tsi: Tsi, arguments: list[str], address: str
) -> None:
    site = next(installed(Operator(folder), monkeypatch))
    file = site.deployment(store='kind = "sqlite"\npath = "../work/index.sqlite3"')
    _ = (site.etc / 'colours.toml').write_text(SOURCE)
    build_id = served(opened(SqliteStore(site.work / 'index.sqlite3'))).build_id
    given = [one.replace('deployment.toml', file).replace('{build}', build_id) for one in arguments]

    run = tsi(*(one.replace('{}', address) for one in given))

    _ = run.failed(run.code, run.events[-1]['code'])
    assert run.code in {2, 5}
    for secret in (PASSWORD, "hun'ter", 'hun\\', 'ter\\"2'):
        assert secret not in run.err


@pytest.mark.parametrize('address', [ADDRESSES['postgresql'], 'not-there.toml'], ids=['address', 'name'])
def test_an_unexpected_error_shows_its_traceback_only_without_a_password(
    monkeypatch: pytest.MonkeyPatch, tsi: Tsi, address: str
) -> None:
    def fail(path: Path) -> Any:
        raise RuntimeError(f'nobody expected {path}', address)

    monkeypatch.setattr('terminology_semantic_index.command.load_deployment', fail)

    run = tsi('list', address)

    assert (run.code, json.loads(run.err.splitlines()[-1])['code']) == (1, 'unexpected')
    assert PASSWORD not in run.err
    assert ('Traceback' in run.err) == (address == 'not-there.toml')
    message = json.loads(run.err.splitlines()[-1])['message']
    assert message.startswith('RuntimeError: ')
    assert ('nobody expected not-there.toml' in message) == (address == 'not-there.toml')
    shown = tsi('list', address, '--show-errors').err
    assert 'Traceback' in shown and address in shown
