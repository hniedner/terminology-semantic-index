"""Every block of code in the documents is run, or read by what reads such a file.

``HELD`` names the test for each block. A block that is new or moved is missing there, and the first test says so.
"""

from __future__ import annotations

from ast import literal_eval
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
from http.server import HTTPServer
from importlib.metadata import version
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import textwrap
from threading import Thread
import tomllib
from typing import TYPE_CHECKING
from typing import Any
from typing import override
from unittest.mock import Mock

import psycopg
import psycopg_pool
import pytest

from operator_site import installed
from terminology_semantic_index import __version__
from terminology_semantic_index.deployment import load_deployment
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.evaluation_sets import load_set
from terminology_semantic_index.evaluation_sets import read_questions
from terminology_semantic_index.sources import read_source
from terminology_semantic_index.sqlite_store import SqliteStore
from test_command import COLOURS
from test_command import Site
from test_command import pages

if TYPE_CHECKING:
    from collections.abc import Iterator

    from operator_site import Tsi

ROOT = Path(__file__).resolve().parents[1]
PAGES = ('README.md', 'CONTRIBUTING.md', 'SECURITY.md', 'docs/*.md', 'examples/**/*.md')
BLOCK = re.compile(r'^( *)```(\w*)\n(.*?)^\1```$', re.MULTILINE | re.DOTALL)


def blocks(page: str) -> list[tuple[str, str]]:
    """The language and the text of each block of a page."""
    found = BLOCK.findall((ROOT / page).read_text(encoding='utf-8'))
    return [(language, textwrap.dedent(code)) for _, language, code in found]


def block(page: str, begin: str) -> str:
    """The one block that begins like this."""
    [found] = [code for _, code in blocks(page) if code.startswith(begin)]
    return found


# The page and the begin of each block, with the test that holds it.
HELD: dict[tuple[str, str], str] = {
    ('README.md', 'pip install'): 'test_the_installation_names_this_package_and_an_extra_that_it_has',
    ('README.md', 'uv sync'): 'test_readme_development_commands_use_the_locked_environment_and_project_scripts',
    (
        'CONTRIBUTING.md',
        'podman run --detach --rm --name tsi-test-pg',
    ): 'test_the_servers_for_the_tests_are_those_of_ci',
    (
        'CONTRIBUTING.md',
        'podman run --detach --rm --name tsi-test-os',
    ): 'test_the_servers_for_the_tests_are_those_of_ci',
    ('docs/adopting.md', 'import psycopg\nfrom psycopg_pool'): (
        'test_the_connect_for_psycopg_pool_lends_the_first_connection_that_lives'
    ),
    ('docs/adopting.md', 'import psycopg\n\n'): (
        'test_the_connect_of_the_page_for_adopters_has_its_settings_in_every_transaction'
    ),
    ('docs/adopting.md', '# With psycopg 3 and a pool'): (
        'test_an_application_with_an_engine_gives_the_store_connections_of_its_own'
    ),
    ('docs/adopting.md', '# Or with a new connection each time'): (
        'test_an_application_with_an_engine_gives_the_store_connections_of_its_own'
    ),
    ('docs/adopting.md', 'import pytest'): 'test_the_checks_for_a_store_run_as_the_page_for_adopters_says',
    ('docs/command.md', 'tsi build'): 'test_the_steps_of_the_command_run_with_the_deployment_file_of_the_page',
    ('docs/command.md', 'format = 1'): 'test_the_steps_of_the_command_run_with_the_deployment_file_of_the_page',
    ('docs/design.md', 'format = 1\nsource = "ncit"'): 'test_the_files_of_the_design_can_be_read',
    ('docs/design.md', 'format = 1\nsources = ["ncit.toml"]'): 'test_the_files_of_the_design_can_be_read',
    ('docs/index.md', 'pip install'): 'test_the_installation_names_this_package_and_an_extra_that_it_has',
    ('docs/index.md', 'from pathlib import Path'): 'test_the_example_of_the_overview_prints_what_it_says',
    ('docs/index.md', 'format = 1'): 'test_the_source_file_of_the_overview_reads_records_as_it_says',
    ('docs/index.md', 'from terminology_semantic_index.sources'): (
        'test_the_source_file_of_the_overview_reads_records_as_it_says'
    ),
    ('docs/index.md', '{\n  "format": 1,\n  "version": "colours-1"'): (
        'test_the_evaluation_set_of_the_overview_fits_the_example_except_for_the_shortened_digest'
    ),
    ('docs/index.md', '{\n  "format": 1,\n  "version": "colours-questions-1"'): (
        'test_the_questions_of_the_overview_can_be_read'
    ),
    ('docs/index.md', 'from terminology_semantic_index.catalog'): (
        'test_the_search_example_of_the_overview_pages_through_the_first_example'
    ),
    (
        'docs/index.md',
        'choices = index.complete(',
    ): 'test_the_completion_example_of_the_overview_prints_the_original_name',
    ('docs/index.md', 'from sentence_transformers'): (
        'test_the_provider_of_the_overview_embeds_and_tells_which_texts_it_shortens'
    ),
    ('docs/index.md', 'class TellingEncoder'): (
        'test_the_provider_of_the_overview_embeds_and_tells_which_texts_it_shortens'
    ),
    (
        'docs/index.md',
        'import http.client\n\n',
    ): 'test_each_send_of_the_overview_gives_every_answer_and_tells_a_broken_one',
    ('docs/index.md', 'import http.client\nimport threading'): (
        'test_each_send_of_the_overview_gives_every_answer_and_tells_a_broken_one'
    ),
    ('docs/operations.md', 'umask 077'): 'test_a_store_is_copied_checked_and_moved_with_the_commands_of_the_page',
    ('docs/operations.md', 'from pathlib import Path'): (
        'test_a_store_is_copied_checked_and_moved_with_the_commands_of_the_page'
    ),
    ('docs/operations.md', 'cd /build2'): 'test_a_store_is_copied_checked_and_moved_with_the_commands_of_the_page',
    ('docs/operations.md', 'python -c'): 'test_a_store_is_copied_checked_and_moved_with_the_commands_of_the_page',
    ('docs/table.md', 'python -m pip install'): 'test_the_table_walkthrough_builds_and_shows_the_rows',
    ('docs/table.md', "python - <<'PY'"): 'test_the_table_walkthrough_builds_and_shows_the_rows',
    ('docs/table.md', 'MAX_KEYS ='): 'test_the_page_shows_the_function_of_the_example',
    ('examples/ncit/README.md', 'report = index.evaluate'): 'test_the_steps_after_the_build_of_ncit_activate_it',
}


def test_every_block_of_code_in_the_documents_belongs_to_a_test_that_exists() -> None:
    there = sorted(str(path.relative_to(ROOT)) for pattern in PAGES for path in ROOT.glob(pattern))
    tests = '\n'.join(path.read_text(encoding='utf-8') for path in (ROOT / 'tests').glob('test_*.py'))
    held = {
        (page, code): [begin for of, begin in HELD if of == page and code.startswith(begin)]
        for page in there
        for _, code in blocks(page)
    }

    assert {place: begins for place, begins in held.items() if len(begins) != 1} == {}
    assert len(held) == len(HELD), 'a block of the list is not in its page'
    assert [name for name in HELD.values() if f'\ndef {name}(' not in tests] == []


def shell(code: str, folder: Path, **replaced: str) -> str:
    """What the commands print. ``python`` is the one of the tests, and folders of the page are those of the test."""
    for old, new in {**replaced, 'python ': f'{shlex.quote(sys.executable)} '}.items():
        code = code.replace(old, new)
    done = subprocess.run(  # noqa: S603 - our own pages
        ['/bin/bash', '-euc', code], cwd=folder, capture_output=True, text=True, check=False, timeout=60
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_the_installation_names_this_package_and_an_extra_that_it_has() -> None:
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']

    for page in ('README.md', 'docs/index.md'):
        [command] = [shlex.split(code) for _, code in blocks(page) if code.startswith('pip install')]
        name, extra, version = re.fullmatch(r'([\w-]+)\[(\w+)\](?:==(.+))?', command[2]).groups()  # type: ignore[union-attr]
        assert (len(command), name, version or __version__) == (3, project['name'], __version__)
        assert extra in project['optional-dependencies']


def test_the_table_walkthrough_builds_and_shows_the_rows(tmp_path: Path) -> None:
    folder = shutil.copytree(ROOT / 'examples' / 'table', tmp_path / 'table')
    install, sample = block('docs/table.md', 'python -m pip install').splitlines()
    assert shlex.split(install) == [
        'python',
        '-m',
        'pip',
        'install',
        f'terminology-semantic-index[index]=={__version__}',
        f'datatables-backend[sqlalchemy]=={version("datatables-backend")}',
    ]

    commands = sample + '\n' + block('docs/table.md', "python - <<'PY'")
    rows, found = shell(commands, folder, **{'tsi ': 'python -m terminology_semantic_index '}).splitlines()[-2:]
    assert literal_eval(rows) == [
        {'id': 'G', 'name': 'paint G', 'stock': 0},
        {'id': 'T', 'name': 'paint T', 'stock': 3},
    ]
    assert found == '5'


def test_the_servers_for_the_tests_are_those_of_ci() -> None:
    ci = (ROOT / '.github/workflows/ci.yml').read_text(encoding='utf-8')

    for store in ('pg', 'os'):
        code = block('CONTRIBUTING.md', f'podman run --detach --rm --name tsi-test-{store}')
        [image] = re.findall(r'docker\.io/\S+', code)
        variables = re.findall(r'^export (\w+)=', code, re.MULTILINE)
        assert f'image: {image}@' in ci
        assert len(variables) == 2 and all(f'{one}: ' in ci for one in variables)
        assert all((ROOT / name).is_file() for name in re.findall(r'tests/\w+\.py', code))
        assert code.endswith(f'podman stop tsi-test-{store}\n')


class Lent:
    """A connection of a pool. Notes a change of its mode, which the pool does not undo."""

    def __init__(self, fails: type[BaseException] | None = None) -> None:
        self._fails = fails
        self.done = list[str]()

    @property
    def autocommit(self) -> bool:
        return False

    @autocommit.setter
    def autocommit(self, value: bool) -> None:
        self.done.append(f'autocommit {value}')

    def execute(self, _query: str) -> None:
        self.done.append('look')
        if self._fails is not None:
            raise self._fails

    def rollback(self) -> None:
        self.done.append('rollback')


def test_the_connect_for_psycopg_pool_lends_the_first_connection_that_lives(monkeypatch: pytest.MonkeyPatch) -> None:
    """An interrupt between two changes of the mode would leave the pool a connection that keeps every statement."""
    lost, good, interrupted = Lent(psycopg.OperationalError), Lent(), Lent(KeyboardInterrupt)
    pool = Mock(spec=['getconn', 'putconn'])
    pool.getconn.side_effect = [lost, good, interrupted]
    pools = Mock(return_value=pool, check_connection=psycopg_pool.ConnectionPool.check_connection)
    monkeypatch.setattr(psycopg_pool, 'ConnectionPool', pools)
    page: dict[str, Any] = {}
    exec(block('docs/adopting.md', 'import psycopg\nfrom psycopg_pool'), page)  # noqa: S102 - our own page

    assert page['connect']() is good
    assert [call.args for call in pool.putconn.call_args_list] == [(lost,)]
    with pytest.raises(KeyboardInterrupt):
        page['connect']()
    assert [call.args for call in pool.putconn.call_args_list] == [(lost,), (interrupted,)]
    assert [one.done for one in (lost, good, interrupted)] == [['look'], ['look', 'rollback'], ['look']]


def test_the_checks_for_a_store_run_as_the_page_for_adopters_says(tmp_path: Path) -> None:
    _ = shutil.copy(ROOT / 'tests' / 'store_contract.py', tmp_path)
    _ = (tmp_path / 'test_my_store.py').write_text(block('docs/adopting.md', 'import pytest'))
    _ = (tmp_path / 'my_package.py').write_text(
        'from terminology_semantic_index.sqlite_store import SqliteStore\n\n\n'
        "def MyStore(folder):\n    return SqliteStore(folder / 'index.sqlite3')\n"
    )

    # Some of the checks, because ``test_store_contract`` runs all of them.
    said = shell('python -m pytest -q -p no:cacheprovider -k "counts or catalog" test_my_store.py', tmp_path)

    assert re.search(r'\b\d\d passed', said) and 'failed' not in said


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Site]:
    yield from installed(Site(tmp_path), monkeypatch)


def test_the_steps_of_the_command_run_with_the_deployment_file_of_the_page(site: Site, tsi: Tsi) -> None:
    written = block('docs/command.md', 'format = 1')
    functions = {
        'colour_index.model:provider': site.provider(),
        'colour_index.http:fetch': site.function('http', pages(COLOURS)),
    }
    for name, own in functions.items():
        assert written.count(name) == 1
        written = written.replace(name, own)
    _ = (site.etc / 'deployment.toml').write_text(written)
    steps = [
        shlex.split(line, comments=True) for line in block('docs/command.md', 'tsi build').splitlines() if line.strip()
    ]
    assert [step[1] for step in steps] == ['build', 'evaluate', 'activate', 'check', 'rollback']

    built: list[str] = []
    for _ in range(2):  # because one build has nothing to go back to
        for _, *arguments in steps[:4]:
            given = {'deployment.toml': '../etc/deployment.toml', '4f0c...': built[-1] if built else ''}
            made = tsi(*[given.get(one, one) for one in arguments]).succeeded()
            if arguments[0] == 'build':
                built.append(made['build_id'])
                _ = site.judged(built[-1], name='colours-set.json')
    _, *arguments = steps[4]
    back = tsi(
        *[{'deployment.toml': '../etc/deployment.toml', '4f0c...': built[-1]}.get(one, one) for one in arguments]
    )

    assert back.succeeded()['manifest']['build_id'] == built[0]


def test_the_files_of_the_design_can_be_read(tmp_path: Path) -> None:
    source = read_source(block('docs/design.md', 'format = 1\nsource = "ncit"').encode())
    _ = (tmp_path / 'deployment.toml').write_text(block('docs/design.md', 'format = 1\nsources = ["ncit.toml"]'))

    deployment = load_deployment(tmp_path / 'deployment.toml')

    assert source.name == 'ncit'
    assert deployment.keep == 1


def test_the_questions_of_the_overview_can_be_read() -> None:
    written = block('docs/index.md', '{\n  "format": 1,\n  "version": "colours-questions-1"')

    questions = read_questions(written.encode())

    assert [one.query for one in questions.judgments] == [one['query'] for one in json.loads(written)['queries']]


@pytest.mark.parametrize(
    ('begin', 'connections'),
    [('import http.client\n\n', 4), ('import http.client\nimport threading', 1)],
    ids=['a-new-one-each-time', 'one-that-is-kept'],
)
def test_each_send_of_the_overview_gives_every_answer_and_tells_a_broken_one(
    monkeypatch: pytest.MonkeyPatch, begin: str, connections: int
) -> None:
    asked: list[tuple[str, str, bytes, str | None]] = []

    class Answering(BaseHTTPRequestHandler):
        protocol_version: str = 'HTTP/1.1'  # which keeps a connection

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers['Content-Length']))
            self.close_connection: bool = self.close_connection or self.path == '/broken'
            asked.append((self.command, self.path, body, self.headers['Authorization']))
            self.send_response(404 if self.path == '/missing' else 200)
            self.send_header('Content-Length', '99' if self.path == '/broken' else '2')
            self.end_headers()
            _ = self.wfile.write(b'{}')

        @override
        def log_message(self, format: str, *args: Any) -> None:
            """Nothing beside the report of the tests."""

    names: dict[str, Any] = {'authorization': lambda: 'Basic of-the-test'}
    exec(compile(block('docs/index.md', begin), 'docs/index.md', 'exec'), names)  # noqa: S102 - our own page
    made: list[HTTPConnection] = []

    def connection(_host: str, timeout: int) -> HTTPConnection:
        made.append(HTTPConnection('127.0.0.1', server.server_port, timeout=timeout))
        return made[-1]

    with HTTPServer(('127.0.0.1', 0), Answering) as server:
        thread = Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01})
        thread.start()
        monkeypatch.setattr('http.client.HTTPSConnection', connection)
        try:
            assert names['send']('POST', '/terms/_search', b'{"size": 1}') == (200, b'{}')
            assert names['send']('POST', '/missing', b'') == (404, b'{}')
            with pytest.raises(ConnectionError, match='IncompleteRead'):
                _ = names['send']('POST', '/broken', b'')
            assert names['send']('POST', '/terms/_search', b'after') == (200, b'{}')
        finally:
            for each in made:
                each.close()
            server.shutdown()
            thread.join(timeout=10)

    assert asked[0] == ('POST', '/terms/_search', b'{"size": 1}', 'Basic of-the-test')
    assert [body for _, _, body, _ in asked][-1] == b'after'
    assert len(made) == connections


def test_a_store_is_copied_checked_and_moved_with_the_commands_of_the_page(
    site: Site, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    build_id = site.built(activate=True)
    (tmp_path / 'release').mkdir()
    check = block('docs/operations.md', 'from pathlib import Path')

    def checked(folder: Path) -> str:
        code = check.replace('/release/new', str(folder))
        exec(compile(code, 'docs/operations.md', 'exec'), {'provider': HashingEmbeddingProvider()})  # noqa: S102 - our own page
        return capsys.readouterr().out.strip()

    copy = {'/release': str(tmp_path / 'release'), '/build/': f'{site.etc}/'}
    _ = shell(block('docs/operations.md', 'umask 077'), tmp_path, **copy)
    copied = tmp_path / 'release' / 'new'
    assert (copied / 'index.sqlite3').stat().st_mode & 0o077 == 0
    assert checked(copied) == build_id

    moved = tmp_path / 'build2'
    _ = shutil.copytree(copied, moved)
    said = shell(block('docs/operations.md', 'cd /build2'), tmp_path, **{'/build2': str(moved)})
    assert said.split() == ["('wal',)", "('wal',)"]
    assert sorted(path.name for path in moved.iterdir()) == ['index.sqlite3']
    assert checked(moved) == build_id

    version = shell(block('docs/operations.md', 'python -c'), tmp_path)
    assert re.fullmatch(r'3\.\d+\.\d+\n', version)


def test_the_steps_after_the_build_of_ncit_activate_it(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    build_id = site.built(kind='production')
    _ = site.judged(build_id, name='ncit-26.11e.json')
    monkeypatch.chdir(site.etc)
    index = SemanticIndex(SqliteStore(site.store), HashingEmbeddingProvider())
    names = {'index': index, 'build_id': build_id, 'load_set': load_set, 'Path': Path}

    exec(compile(block('examples/ncit/README.md', 'report ='), 'examples/ncit/README.md', 'exec'), names)  # noqa: S102 - our own page

    assert index.verify_active().manifest.build_id == build_id
