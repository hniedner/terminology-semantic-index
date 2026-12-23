from __future__ import annotations

import json
from pathlib import Path
import re
import tomllib
from typing import TYPE_CHECKING
from typing import Any

from terminology_semantic_index.evaluation_sets import read_set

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
    assert site['nav'] == [{'Overview': 'index.md'}, {'Operations': 'operations.md'}, {'Adoption': 'adopting.md'}]
    assert (ROOT / site['docs_dir'] / 'index.md').is_file()


def example_of(language: str) -> str:
    overview = (ROOT / 'docs' / 'index.md').read_text(encoding='utf-8')
    (example,) = re.findall(rf'^```{language}\n(.*?)^```\n', overview, re.MULTILINE | re.DOTALL)
    return example


def test_the_example_of_the_overview_prints_what_it_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)

    exec(compile(example_of('python'), 'docs/index.md', 'exec'), {})  # noqa: S102 - our own page

    assert f'It prints `{capsys.readouterr().out.strip()}`' in (ROOT / 'docs' / 'index.md').read_text(encoding='utf-8')


def test_the_evaluation_set_of_the_overview_fits_the_example_except_for_the_shortened_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    example: dict[str, Any] = {}
    exec(compile(example_of('python'), 'docs/index.md', 'exec'), example)  # noqa: S102 - our own page
    index, build_id = example['index'], example['build'].build_id
    written = json.loads(example_of('json')) | {'profile': index.evaluation_binding(build_id)['profile']}

    report = index.evaluate(build_id, read_set(json.dumps(written).encode()))

    assert report['missing'] == {'count': 0, 'records': []}
