from __future__ import annotations

from pathlib import Path
import re
import tomllib
from typing import TYPE_CHECKING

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


def test_the_example_of_the_overview_prints_what_it_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    overview = (ROOT / 'docs' / 'index.md').read_text(encoding='utf-8')
    (example, said) = re.findall(r'^```python\n(.*?)^```\n\nIt prints `(.*?)`', overview, re.MULTILINE | re.DOTALL)[0]
    monkeypatch.chdir(tmp_path)

    exec(compile(example, 'docs/index.md', 'exec'), {})  # noqa: S102 - our own page

    assert capsys.readouterr().out == f'{said}\n'
