from __future__ import annotations

import json
from pathlib import Path
import re
import tomllib
from typing import TYPE_CHECKING
from typing import Any

from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.evaluation_sets import read_set
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.sources import load_source
from terminology_semantic_index.sources import profile_of
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    import pytest

ROOT = Path(__file__).resolve().parents[1]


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
    pages = {'Overview': 'index.md', 'Command': 'command.md', 'Operations': 'operations.md', 'Adoption': 'adopting.md'}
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


def test_the_adoption_page_lists_every_code_of_an_error_and_only_modules_that_exist() -> None:
    page = (ROOT / 'docs' / 'adopting.md').read_text(encoding='utf-8')
    source = ROOT / 'src' / 'terminology_semantic_index'
    raised = {
        code
        for path in source.glob('*.py')
        for code in re.findall(r"code(?:: str)? ?= ?'([a-z_]+)'", path.read_text(encoding='utf-8'))
    }
    codes = page.split('\n### Codes of errors\n')[1].split('\n## ')[0]
    listed = {code for row in re.findall(r'^\| (`.*?) \|', codes, re.MULTILINE) for code in re.findall('`(.*?)`', row)}
    assert listed == raised

    table = page.split('**Modules that you can import,**')[1].split('Everything else is internal')[0]
    modules = [name for row in re.findall(r'^\| (`.*?) \|', table, re.MULTILINE) for name in re.findall('`(.*?)`', row)]
    assert modules and all((source / f'{name}.py').is_file() for name in modules)
