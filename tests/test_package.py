import tomllib
from importlib.metadata import metadata
from pathlib import Path

from terminology_semantic_index import __version__


def test_installed_package_reports_the_declared_version_without_runtime_dependencies():
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    installed = metadata("terminology-semantic-index")

    assert __version__ == installed["Version"] == project["version"]
    assert installed["Requires-Python"] == ">=3.14"
    assert installed["License-Expression"] == "Apache-2.0"
    assert installed.get_all("Requires-Dist", []) == []
