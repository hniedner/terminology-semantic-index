"""Whatever an operator writes into a source file or a deployment file, it is read or refused with one kind of error."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any

from hypothesis import given
from hypothesis import strategies as st

from json_documents import edited
from terminology_semantic_index.deployment import load_deployment
from terminology_semantic_index.errors import ConfigurationError
from terminology_semantic_index.sources import read_source

SOURCE = {
    'format': 1,
    'source': 's',
    'key': 'k',
    'key_pattern': 'K[0-9]+',
    'text_policy': 'p',
    'text': [{'kind': 't', 'path': 'names[type=a].text', 'required': True, 'words': True}, {'kind': 'u', 'path': 'u'}],
    'attributes': {'state': 'state'},
    'must_equal': {'source': 'origin', 'release': 'version'},
    'release': {'address': 'https://source.test/', 'version': '[].version', 'date': '[].date'},
    'pages': {'address': 'https://source.test/{release}', 'size': 2, 'total': 'total', 'records': 'records'},
}
_POSTGRES = {'kind': 'postgresql', 'schema': 'terms', 'role': 'reader', 'connect': 'own.database:connect'}
_DEPLOYMENT = {
    'format': 1,
    'sources': ['a.toml', 'b.toml'],
    'evaluation': 'set.json',
    'provider': 'own.model:provider',
    'fetch': 'own.http:fetch',
    'keep': 2,
    'ranking': {'lexical_weight': 0.5, 'vector_weight': 0.5},
}


def _toml(value: object) -> str:
    """A value on one line. What TOML does not have, such as null, becomes text that is no TOML."""
    if isinstance(value, dict):
        return '{' + ', '.join(f'{json.dumps(key)} = {_toml(one)}' for key, one in value.items()) + '}'
    if isinstance(value, list):
        return '[' + ', '.join(map(_toml, value)) + ']'
    return json.dumps(value)


def toml_file(document: Any) -> bytes:
    if not isinstance(document, dict):
        return _toml(document).encode()
    return ''.join(f'{json.dumps(key)} = {_toml(value)}\n' for key, value in document.items()).encode()


@given(edited(st.just(SOURCE)))
def test_any_source_file_is_read_or_refused(document: Any) -> None:
    try:
        source = read_source(toml_file(document))
    except ConfigurationError as error:
        assert error.code == 'invalid_configuration' and str(error)
        return

    assert source.name.strip() and any(kind.embedded for kind in source.kinds)
    assert source.pages is None or source.pages.address.startswith('https://')


@given(
    edited(
        st.sampled_from([{'kind': 'sqlite', 'path': 'i.sqlite3'}, _POSTGRES]).map(
            lambda store: _DEPLOYMENT | {'store': store}
        )
    )
)
def test_any_deployment_file_is_read_or_refused_and_loads_no_function(document: Any) -> None:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'deployment.toml'
        _ = path.write_bytes(toml_file(document))
        try:
            deployment = load_deployment(path)
        except ConfigurationError as error:
            assert str(path) in str(error)
            return

    assert deployment.keep >= 1
    assert all(name is None or name.count(':') == 1 for name in (deployment.provider, deployment.fetch))
