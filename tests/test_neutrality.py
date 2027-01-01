"""The package names no terminology, model, server or command, and only the SQLite store knows SQLite."""

from __future__ import annotations

from pathlib import Path
import re
import tomllib

import pytest

import terminology_semantic_index

PACKAGE = Path(terminology_semantic_index.__file__).parent
MODULES = {path.stem: path for path in PACKAGE.rglob('*.py')}
POLICY = re.compile(
    r'ncit|nci_|nci-|\bNCI\b|(?<![a-z])(?:EVS|MCP)|mondo|snomed|conceptStatus|cursorRelease|bert|'
    r'index-(?:build|rebuild|sample|activate)',
    re.IGNORECASE,
)


@pytest.mark.parametrize('module', sorted(MODULES))
def test_a_module_names_no_policy_of_a_source_or_a_caller(module: str) -> None:
    # PRD-P6: the package holds no policy of a particular source, model, server or command.
    text = MODULES[module].read_text(encoding='utf-8')
    assert [line.strip() for line in text.splitlines() if POLICY.search(line)] == []


def test_the_package_holds_only_code() -> None:
    assert {path.suffix for path in PACKAGE.rglob('*') if path.is_file() and '__pycache__' not in path.parts} <= {
        '.py',
        '.typed',
    }


def test_the_import_rule_on_sqlite_covers_every_other_module() -> None:
    config = tomllib.loads((Path(__file__).parent.parent / 'pyproject.toml').read_text(encoding='utf-8'))
    [rule] = [entry for entry in config['tool']['importlinter']['contracts'] if 'sqlite3' in entry['forbidden_modules']]
    opens_every_store = {'__main__', 'command', 'deployment'}
    sqlite_utilities = {'publication'}  # Copies SQLite data files with sqlite3.
    others = {module for module in MODULES if module != '__init__' and not module.startswith('sqlite_')}
    others -= opens_every_store | sqlite_utilities
    assert set(rule['source_modules']) == {f'terminology_semantic_index.{module}' for module in others}
