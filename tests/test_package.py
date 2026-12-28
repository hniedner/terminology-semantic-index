from __future__ import annotations

from importlib.metadata import metadata
from importlib.resources import files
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
    assert installed['Requires-Python'] == '>=3.12'
    assert installed['License-Expression'] == 'Apache-2.0'
    assert installed.get_all('Requires-Dist', []) == ["numpy<3,>=2.5.2; extra == 'index'"]
    assert installed.get_all('Provides-Extra', []) == ['index']


def test_a_type_checker_of_an_application_sees_the_types_of_the_package() -> None:
    assert files('terminology_semantic_index').joinpath('py.typed').is_file()
