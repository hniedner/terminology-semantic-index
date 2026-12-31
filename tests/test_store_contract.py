"""Every check of ``store_contract`` on every store."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import pytest

from memory_store import NarrowingStore
from memory_store import memory_subject
from postgres_client import OWNER
from sqlite_subject import sqlite_subject
from store_contract import CHECKS
from store_contract import SMALL
from store_contract import Subject
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    from pathlib import Path

# One factory for each store. It gets an empty directory and returns collections that are new and empty.
SUBJECTS: dict[str, Callable[[Path], Subject]] = {
    'memory-exact': lambda _: memory_subject(),
    'memory-window': lambda _: memory_subject(window=SMALL, tells=False),
    'memory-narrowing': lambda _: replace(memory_subject(NarrowingStore), narrows=True),
    'sqlite': sqlite_subject,
}


@pytest.mark.parametrize('check', CHECKS)
@pytest.mark.parametrize('subject', SUBJECTS)
def test_the_store_keeps_its_promise(tmp_path: Path, subject: str, check: str) -> None:
    made = SUBJECTS[subject](tmp_path)
    try:
        CHECKS[check](made)
    finally:
        made.close()


@pytest.mark.parametrize('given', [None, 3, b'terms'], ids=['none', 'number', 'bytes'])
@pytest.mark.parametrize(
    'store',
    [
        SqliteStore,
        lambda name: PostgresStore(cast('Any', print), name, role=OWNER),
        lambda name: OpenSearchStore(cast('Any', print), name),
    ],
    ids=['sqlite', 'postgres', 'opensearch'],
)
def test_a_place_that_is_no_text_is_a_wrong_value(store: Callable[[Any], object], given: object) -> None:
    """Such as one that is missing in the settings of an application."""
    with pytest.raises(ValueError, match=r'^The (path|name|prefix) of '):
        _ = store(given)


@pytest.mark.parametrize('given', ['', '.', '/'])
def test_a_path_without_a_name_of_a_file_is_a_wrong_value(given: str) -> None:
    with pytest.raises(ValueError, match='path of a store'):
        _ = SqliteStore(cast('Any', given))


@pytest.mark.parametrize('given', [None, 'postgresql://someone:hunter2@db.example/terms'], ids=['none', 'address'])
@pytest.mark.parametrize('store', [partial(PostgresStore, role=OWNER), OpenSearchStore], ids=['postgres', 'opensearch'])
def test_what_is_no_function_is_a_wrong_value_and_not_shown(store: Callable[[Any, str], object], given: object) -> None:
    """At once, and not at the first use. An address in its place can hold a password."""
    with pytest.raises(ValueError, match='must be a function') as refused:
        _ = store(given, 'terms')

    assert 'hunter2' not in str(refused.value)
