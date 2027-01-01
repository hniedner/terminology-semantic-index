"""Only the deployment file can name functions: every other file that an operator writes stays data."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterator
from copy import deepcopy
import json
from typing import Any

import pytest

from store_contract import started_code
from terminology_semantic_index.errors import SemanticIndexError
from terminology_semantic_index.evaluation_sets import read_questions
from terminology_semantic_index.evaluation_sets import read_set
from terminology_semantic_index.sources import read_source
from test_evaluation_sets import DOCUMENT
from test_operator_files_properties import SOURCE
from test_operator_files_properties import toml_file

# A function that every Python has. The deployment file names one in this form.
FUNCTION = 'antigravity:geohash'
KEYS = ('fetch', 'provider', 'connect', 'send', 'evaluation', 'function', 'module', '__class__')
QUESTIONS = {
    'format': 1,
    'version': 'q',
    'sources': ['ncit'],
    'queries': [{'query': 'alpha', 'category': 'name', 'expected': ['C1']}],
}
# The tables of an evaluation set that take any key: the names of the sources, and the ranking, which is only compared.
OPEN = ('releases', 'ranking')
FILES: dict[str, tuple[dict[str, Any], Callable[[Any], object]]] = {
    'source': (SOURCE, lambda document: read_source(toml_file(document))),
    'evaluation-set': (DOCUMENT, lambda document: read_set(json.dumps(document).encode())),
    'questions': (QUESTIONS, lambda document: read_questions(json.dumps(document).encode())),
}


def tables(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
    for one in value.values() if isinstance(value, dict) else value if isinstance(value, list) else ():
        yield from tables(one)


def places(document: Any) -> Iterator[tuple[Any, Any]]:
    """Each container of the document with the key or the position of each value in it that is a text."""
    for one in document.items() if isinstance(document, dict) else enumerate(document):
        if isinstance(one[1], str):
            yield document, one[0]
        elif isinstance(one[1], dict | list):
            yield from places(one[1])


def with_a_function(document: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The document with the name of a function in place of one text after the other."""
    for number, _ in enumerate(places(document)):
        copy = deepcopy(document)
        container, key = list(places(copy))[number]
        container[key] = FUNCTION
        yield copy


def with_a_key(document: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    """The document with one more key in one table after the other."""
    for number, table in enumerate(tables(document)):
        if any(table is document.get(name) for name in OPEN):
            continue
        for key in KEYS:
            copy = deepcopy(document)
            changed = list(tables(copy))[number]
            if key not in changed:
                changed[key] = FUNCTION
                yield key, copy


@pytest.mark.parametrize('name', FILES)
def test_a_function_that_a_file_names_as_a_value_is_not_loaded(name: str) -> None:
    document, read = FILES[name]
    _ = read(document)
    changed = list(with_a_function(document))

    with started_code() as started:
        for one in changed:
            try:
                _ = read(one)
            except SemanticIndexError:
                continue

    assert len(changed) > 3
    assert started == []


@pytest.mark.parametrize('name', FILES)
def test_a_key_for_a_function_is_refused(name: str) -> None:
    document, read = FILES[name]
    accepted: list[tuple[str, dict[str, Any]]] = []

    with started_code() as started:
        for key, one in with_a_key(document):
            try:
                _ = read(one)
            except SemanticIndexError:
                continue
            accepted.append((key, one))

    assert accepted == []
    assert started == []
