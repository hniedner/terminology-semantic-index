from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib
from types import ModuleType
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from index_subject import SOURCE
from index_subject import opened
from index_subject import record
from index_subject import served
from memory_store import Database
from memory_store import MemoryStore
from store_contract import CHECKS
from terminology_semantic_index import __version__
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.evaluation_sets import read_set
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.sources import load_source
from terminology_semantic_index.sources import profile_of
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_the_readme_links_to_the_files_of_its_own_version() -> None:
    """It is the page on PyPI too, where a relative link leads nowhere and one to `main` changes with each commit."""
    links = re.findall(r'\]\(([^)]+)\)', (ROOT / 'README.md').read_text(encoding='utf-8'))
    files = [link for link in links if '/blob/' in link or '://' not in link]
    start = f'https://github.com/hniedner/terminology-semantic-index/blob/v{__version__}/'
    assert files and [link for link in files if not link.startswith(start)] == []
    assert [link for link in files if not (ROOT / link.removeprefix(start).partition('#')[0]).is_file()] == []


def test_readme_development_commands_use_the_locked_environment_and_project_scripts() -> None:
    # PRD-P2: the development commands use the project's locked tooling.
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    development = readme.split('## Develop\n', 1)[1].split('\n## ', 1)[0]
    (commands,) = re.findall(r'^```bash\n(.*?)\n```$', development, re.MULTILINE | re.DOTALL)
    assert commands.splitlines() == [
        'uv sync --locked',
        'uv run --frozen pre-commit install',
        'uv run --frozen ruff check .',
        'uv run --frozen basedpyright',
        'uv run --frozen pytest',
        'uv run --frozen --only-group docs python scripts/docs_site.py site-preview',
    ]
    config = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    assert config['tool']['uv']['default-groups'] == ['dev', 'release']


def test_pages_build_uses_the_same_address_as_the_distribution_and_a_real_overview() -> None:
    config = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    site = tomllib.loads((ROOT / 'zensical.toml').read_text(encoding='utf-8'))['project']

    assert site['site_url'] == config['project']['urls']['Documentation']
    assert site['site_dir'] == 'site'
    pages = {
        'Overview': 'index.md',
        'Command': 'command.md',
        'Operations': 'operations.md',
        'Adoption': 'adopting.md',
        'Tables': 'table.md',
    }
    assert site['nav'] == [{name: page} for name, page in pages.items()]
    assert (ROOT / site['docs_dir'] / 'index.md').is_file()


def example_of(language: str, section: str) -> str:
    overview = (ROOT / 'docs' / 'index.md').read_text(encoding='utf-8').split(f'\n## {section}\n')[1].split('\n## ')[0]
    (example,) = re.findall(rf'^```{language}\n(.*?)^```\n', overview, re.MULTILINE | re.DOTALL)
    return example


def test_the_example_of_the_overview_prints_what_it_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)

    exec(compile(example_of('python', 'Example'), 'docs/index.md', 'exec'), {})  # noqa: S102 - our own page

    assert f'It prints `{capsys.readouterr().out.strip()}`' in (ROOT / 'docs' / 'index.md').read_text(encoding='utf-8')


def test_the_search_example_of_the_overview_pages_through_the_first_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    example: dict[str, Any] = {}
    exec(compile(example_of('python', 'Example'), 'docs/index.md', 'exec'), example)  # noqa: S102 - our own page

    exec(compile(example_of('python', 'Search'), 'docs/index.md', 'exec'), example)  # noqa: S102 - our own page

    assert ([hit.record.key for hit in example['first'].hits], example['second'].total) == (['G', 'R'], 2)


def test_the_completion_example_of_the_overview_prints_the_original_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index = opened(SqliteStore(tmp_path / 'names.sqlite3'))
    _ = served(index, [record('L', 'Lungs'), record('O', 'Other')])

    exec(compile(example_of('python', 'Complete a name'), 'docs/index.md', 'exec'), {'index': index})  # noqa: S102

    assert capsys.readouterr().out == f'Lungs L {SOURCE} name\n'


def test_the_evaluation_set_of_the_overview_fits_the_example_except_for_the_shortened_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    example: dict[str, Any] = {}
    exec(compile(example_of('python', 'Example'), 'docs/index.md', 'exec'), example)  # noqa: S102 - our own page
    index, build_id = example['index'], example['build'].build_id
    written = json.loads(example_of('json', 'Evaluation')) | {'profile': index.evaluation_binding(build_id)['profile']}

    report = index.evaluate(build_id, read_set(json.dumps(written).encode()))

    assert report['missing'] == {'count': 0, 'records': []}


def test_the_provider_of_the_overview_embeds_and_tells_which_texts_it_shortens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SentenceTransformer:
        """What the example uses of the library: a word is a token, with two more for the start and the end."""

        def __init__(self, model: str, *, revision: str) -> None:
            self.known: tuple[str, str] = (model, revision)
            self.max_seq_length: int = 0
            self.tokenizer: Any = SimpleNamespace(encode=lambda text: ['<s>', *text.split(), '</s>'])

        def encode(self, texts: list[str]) -> np.ndarray[Any, Any]:
            return np.array([[len(text), 1] for text in texts], dtype=np.float32)

    library = ModuleType('sentence_transformers')
    monkeypatch.setattr(library, 'SentenceTransformer', SentenceTransformer, raising=False)
    monkeypatch.setitem(sys.modules, 'sentence_transformers', library)
    overview = (ROOT / 'docs' / 'index.md').read_text(encoding='utf-8').split('\n## Embedding provider\n')[1]
    provider, ability = re.findall(r'^```python\n(.*?)\n```$', overview, re.MULTILINE | re.DOTALL)[:2]
    example: dict[str, Any] = {}
    exec(compile(provider, 'docs/index.md', 'exec'), example)  # noqa: S102 - our own page
    exec(compile(ability, 'docs/index.md', 'exec'), example)  # noqa: S102 - our own page
    texts = [
        SourceRecord('A', (('name', 'red'), ('definition', 'word ' * 510))),
        SourceRecord('B', (('name', 'w ' * 511),)),
    ]
    profile = Profile(
        kinds=(TextKind(name='name'), TextKind(name='definition')), policies={'colours': TextPolicy(name='plain')}
    )

    index = SemanticIndex(MemoryStore(Database('docs')), example['TellingEncoder']())
    manifest = index.build(texts, [SourceRelease('colours', '1')], profile)

    assert manifest.shortened is not None and manifest.embedding is not None
    assert (manifest.shortened.limit, manifest.shortened.kinds) == ('512 tokens', {'name': 1, 'definition': 0})
    assert (manifest.embedding.dimensions, manifest.embedding.revision) == (2, '4f2c81d with mean pooling, 512 tokens')


def test_the_source_file_of_the_overview_reads_records_as_it_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _ = Path('colours.toml').write_text(example_of('toml', 'Source files'), encoding='utf-8')
    names = [{'type': 'synonym', 'text': 'crimson'}, {'type': 'code', 'text': 'x9'}]
    raw = {'id': 'R', 'label': 'red', 'names': names, 'state': 'active'}
    _ = Path('colours.jsonl').write_text(json.dumps(raw) + '\n', encoding='utf-8')
    index = SemanticIndex(SqliteStore(Path('colours.sqlite3')), HashingEmbeddingProvider())
    known = {
        'index': index,
        'load_source': load_source,
        'profile_of': profile_of,
        'Path': Path,
        'SourceRelease': SourceRelease,
    }

    exec(compile(example_of('python', 'Source files'), 'docs/index.md', 'exec'), known)  # noqa: S102 - our own page

    [build] = index.list_builds()
    crimson, code = (index.search_build(build.manifest.build_id, text, mode='lexical') for text in ('crimson', 'x9'))
    assert ([hit.record.payload for hit in crimson.hits], code.total) == ([raw], 0)


def errors_of(source: Path) -> set[tuple[str, str]]:
    """Every code in the package with the class that has it, or that is raised with it."""
    nodes = [node for path in source.glob('*.py') for node in ast.walk(ast.parse(path.read_text(encoding='utf-8')))]
    fields = [(one, node.name) for node in nodes if isinstance(node, ast.ClassDef) for one in node.body]
    calls = [(one, ast.unparse(node.func)) for node in nodes if isinstance(node, ast.Call) for one in node.keywords]
    stated = [
        (one.value, name)
        for one, name in fields
        if isinstance(one, ast.AnnAssign) and ast.unparse(one.target) == 'code'
    ]
    stated += [(one.value, name) for one, name in calls if one.arg == 'code']
    # The command gives the codes of its own as the second argument.
    ends = [node for node in nodes if isinstance(node, ast.Call) and ast.unparse(node.func) == '_fail']
    stated += [(node.args[1], '_fail') for node in ends]
    return {(one.value, name) for one, name in stated if isinstance(one, ast.Constant) and isinstance(one.value, str)}


def test_the_adoption_page_lists_every_code_with_its_class() -> None:
    page = (ROOT / 'docs' / 'adopting.md').read_text(encoding='utf-8')
    source = ROOT / 'src' / 'terminology_semantic_index'
    codes = page.split('\n### Codes of errors\n')[1].split('\n## ')[0]
    rows = re.findall(r'^\| (`.*?) \| (?:`(\w+)`)? ?\|', codes, re.MULTILINE)
    listed = [(code, name) for given, name in rows for code in re.findall('`(.*?)`', given)]
    # The table names no class for what only the command shows.
    assert sorted(listed) == sorted((code, '' if name.startswith('_') else name) for code, name in errors_of(source))


def test_the_adoption_page_names_only_modules_and_names_that_exist_and_says_what_is_public_in_each() -> None:
    page = (ROOT / 'docs' / 'adopting.md').read_text(encoding='utf-8')
    table = page.split('**Modules that you can import,**')[1].split('Everything else is internal')[0]
    rows = [
        [re.findall(r'`(\w+)`', cell) for cell in row]
        for row in re.findall(r'^\| (`.*?) \| (.*?) \|$', table, re.MULTILINE)
    ]
    modules = {
        name: importlib.import_module(f'terminology_semantic_index.{name}') for names, _ in rows for name in names
    }
    assert len(rows) == len(re.findall(r'^\| `', table, re.MULTILINE)), 'a row has another form, and nothing checks it'
    elsewhere = modules.keys() | {'tsi', 'OperatorFunctionError', 'IngestError', 'DuplicateKeyError'}
    named = {name for _, names in rows for name in names} - elsewhere
    for names, listed in rows:
        for name in set(listed) - elsewhere:
            assert any(hasattr(modules[module], name) for module in names), (names, name)

    listed_alone = re.findall(r'^\| (`.*?) \| Only ', table, re.MULTILINE)
    alone = {name for names in listed_alone for name in re.findall(r'`(\w+)`', names)}
    assert [name for name, module in modules.items() if name not in alone and not hasattr(module, '__all__')] == []
    # Whoever follows the table of codes finds the class of each.
    codes = page.split('\n### Codes of errors\n')[1].split('\n## ')[0]
    classes = set(re.findall(r'^\| `.*?` \| `(\w+)` ', codes, re.MULTILINE)) - {'OperatorFunctionError'}
    public = {name for key, module in modules.items() if key not in alone for name in module.__all__} | named
    assert classes and classes <= public


def test_the_page_on_who_can_send_what_names_only_checks_and_tests_that_exist() -> None:
    page = (ROOT / 'docs' / 'trust.md').read_text(encoding='utf-8')
    rows = re.findall(r'^\| (.+?) \| (.+) \|$', page, re.MULTILINE)
    tests = {
        path.name: set(re.findall(r'^def (test_\w+)', path.read_text(encoding='utf-8'), re.MULTILINE))
        for path in (ROOT / 'tests').glob('test_*.py')
    }

    held = 0
    for never, by in rows:
        if never in {'Must never happen', '---'}:
            continue
        file, before = '', held
        for name in re.findall(r'`([\w.]+)`', by):
            if name.endswith('.py'):
                file = name
            else:
                assert name in (tests[file] if name.startswith('test_') else CHECKS), (never, file, name)
                held += 1
        assert held > before, never
    assert held > 20


def test_the_conformance_suite_needs_no_other_file_of_the_tests(tmp_path: Path) -> None:
    """As the page for adopters says to those who write a store."""
    _ = shutil.copy(ROOT / 'tests' / 'store_contract.py', tmp_path)
    code = f'import sys; sys.path.insert(0, {str(tmp_path)!r}); import store_contract; assert store_contract.CHECKS'

    done = subprocess.run([sys.executable, '-I', '-c', code], capture_output=True, text=True, check=False, cwd=tmp_path)  # noqa: S603 - this Python

    assert (done.returncode, done.stderr) == (0, '')
