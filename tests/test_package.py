from importlib.metadata import metadata
from pathlib import Path
import re
import tomllib

from terminology_semantic_index import __version__


def test_installed_package_reports_the_declared_version_without_runtime_dependencies() -> None:
    # PRD-P1: the installed distribution exposes its version without runtime dependencies.
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))
    assert config['build-system']['build-backend'] == 'hatchling.build'
    source = root / config['tool']['hatch']['version']['path']
    (declared,) = re.findall(r"^__version__ = '([^']+)'$", source.read_text(encoding='utf-8'), re.MULTILINE)
    installed = metadata('terminology-semantic-index')

    assert __version__ == installed['Version'] == declared
    assert installed['Requires-Python'] == '>=3.14'
    assert installed['License-Expression'] == 'Apache-2.0'
    requirements = installed.get_all('Requires-Dist', [])
    assert requirements
    assert all(re.search(r';\s*extra\s*==\s*[\"\'](?:index|embeddings)[\"\']$', line) for line in requirements)
    assert set(installed.get_all('Provides-Extra', [])) == {'index', 'embeddings'}
