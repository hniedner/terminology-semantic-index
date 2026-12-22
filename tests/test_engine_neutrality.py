"""The engine names no source, server or command: that policy is in the ``ncit`` adapter and in the caller."""

from importlib.resources import files
from pathlib import Path
import re
import tomllib

import pytest

import terminology_semantic_index

_POLICY = re.compile(
    r'ncit|nci_|nci-|\bNCI\b|\bEVS\b|\bMCP\b|conceptStatus|sapbert|index-(?:build|rebuild|sample|activate)',
    re.IGNORECASE,
)
_MODULES = sorted(
    entry.name
    for entry in files(terminology_semantic_index).iterdir()
    if entry.name.endswith('.py') and entry.name != 'ncit.py'
)


@pytest.mark.parametrize('module', _MODULES)
def test_an_engine_module_names_no_source_policy(module: str) -> None:
    # PRD-P6: the engine holds no policy of a particular source, server or command.
    text = files(terminology_semantic_index).joinpath(module).read_text(encoding='utf-8')
    assert [line.strip() for line in text.splitlines() if _POLICY.search(line)] == []


def test_the_import_contract_covers_every_engine_module() -> None:
    config = tomllib.loads((Path(__file__).parent.parent / 'pyproject.toml').read_text(encoding='utf-8'))
    [contract] = [
        entry
        for entry in config['tool']['importlinter']['contracts']
        if entry['forbidden_modules'] == ['terminology_semantic_index.ncit']
    ]
    covered = {name.rpartition('.')[2] + '.py' for name in contract['source_modules']}
    assert covered == set(_MODULES) - {'__init__.py'}
