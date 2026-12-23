"""The engine names no source, server or command: that policy is in the ``ncit`` adapter and in the caller."""

from __future__ import annotations

from pathlib import Path
import re
import tomllib

import pytest

import terminology_semantic_index

_POLICY = re.compile(
    r'ncit|nci_|nci-|\bNCI\b|(?<![a-z])(?:EVS|MCP)|conceptStatus|cursorRelease|sapbert|index-(?:build|rebuild|sample|activate)',
    re.IGNORECASE,
)
_PACKAGE = Path(terminology_semantic_index.__file__).parent
_ADAPTERS = {'ncit'}  # modules that may hold the policy of a source; everything else is engine
_ENGINE = {
    '.'.join(path.relative_to(_PACKAGE).with_suffix('').parts).removesuffix('.__init__'): path
    for path in _PACKAGE.rglob('*.py')
}
for _adapter in _ADAPTERS:
    del _ENGINE[_adapter]


@pytest.mark.parametrize('module', sorted(_ENGINE))
def test_an_engine_module_names_no_source_policy(module: str) -> None:
    # PRD-P6: the engine holds no policy of a particular source, server or command.
    text = _ENGINE[module].read_text(encoding='utf-8')
    assert [line.strip() for line in text.splitlines() if _POLICY.search(line)] == []


def test_the_import_contract_covers_every_engine_module() -> None:
    config = tomllib.loads((Path(__file__).parent.parent / 'pyproject.toml').read_text(encoding='utf-8'))
    package = 'terminology_semantic_index.'
    [contract] = [
        entry
        for entry in config['tool']['importlinter']['contracts']
        if entry['name'] == 'The engine does not import a source adapter'
    ]
    assert set(contract['forbidden_modules']) == {package + adapter for adapter in _ADAPTERS}
    assert set(contract['source_modules']) == {package + module for module in _ENGINE if module != '__init__'}
