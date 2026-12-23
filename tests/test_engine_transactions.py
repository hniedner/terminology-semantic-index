"""What another handle may do to a store between two statements of one call.

Each test runs the other handle's call on the same thread, from the embedding provider or just before a statement, so the
interleaving is the same every run. A statement is chosen by what it does to which table, not by its full text, and a
test fails if no statement matches. A connection of the other handle does not wait for a lock: a write it may not make
now fails at once.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from contextlib import contextmanager
import re
import sqlite3
from typing import TYPE_CHECKING
from typing import Any
from typing import override
from unittest.mock import patch

import pytest

from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.index import LocalIndex
from terminology_semantic_index.index import evaluation_identity
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.sources import SourceProfile

if TYPE_CHECKING:
    from pathlib import Path

    from terminology_semantic_index.records import IndexManifest

SOURCE = 'a-source'
RELEASE = SourceRelease(SOURCE, 'v1')
PROVIDER = HashingEmbeddingProvider(8)
RECORDS = [SourceRecord('K1', (('name', 'alpha'),)), SourceRecord('K2', (('name', 'beta'),))]

FIRST_WRITE = r'^(CREATE|INSERT|UPDATE|DELETE)\b'
MANIFEST_UPDATE = r'^UPDATE manifests\b'
RECORD_READ = r'\bFROM concepts\b'
FIELD_READ = r'\bFROM fields\b'


def opened(directory: Path) -> LocalIndex:
    return LocalIndex(directory, profile=SourceProfile('store.sqlite3'))


@contextmanager
def before(pattern: str, action: Callable[[], object]) -> Iterator[None]:
    """Run ``action`` once, before the first statement on an index connection that matches ``pattern``."""
    connect = sqlite3.connect
    pending = [action]

    def without_waiting(path: str, **options: Any) -> sqlite3.Connection:
        settings: dict[str, Any] = {'timeout': 0, **options}
        return connect(path, **settings)

    class Interleaved(sqlite3.Connection):
        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            if pending and re.search(pattern, sql, re.IGNORECASE):
                act = pending.pop()
                with patch.object(sqlite3, 'connect', without_waiting):
                    _ = act()
            return super().execute(sql, parameters)

    with patch.object(sqlite3, 'connect', lambda path, **options: connect(path, factory=Interleaved, **options)):
        yield
    assert not pending, f'no statement matched {pattern!r}'


def locked_out(write: Callable[[], object]) -> Callable[[], None]:
    def attempt() -> None:
        with pytest.raises(IndexStorageError, match='database is locked'):
            _ = write()

    return attempt


def replaced_twice(other: LocalIndex) -> Callable[[], None]:
    """Two sample updates: the build that was active before them is removed from the store."""

    def act() -> None:
        for _ in range(2):
            _ = other.upsert_records(RECORDS, RELEASE, PROVIDER)

    return act


def passing_report(store: LocalIndex, build: str) -> dict[str, object]:
    manifest, _ = store.evaluation_inputs(build, set())
    return evaluation_identity(manifest) | {'evaluation_version': 'v', 'evaluation_score': 1.0, 'passed': True}


def test_no_other_writer_removes_a_candidate_while_its_evaluation_is_recorded(tmp_path: Path) -> None:
    store, other = opened(tmp_path), opened(tmp_path)
    _ = store.upsert_records(RECORDS, RELEASE, PROVIDER)
    candidate = store.build(RECORDS, RELEASE, PROVIDER, build_kind='production').build_id
    successor = other.build(RECORDS, RELEASE, PROVIDER).build_id
    report = passing_report(store, candidate)

    with before(MANIFEST_UPDATE, locked_out(lambda: other.activate(successor))):
        _ = store.record_evaluation(candidate, report)

    assert [item.evaluation_report for item in store.list_builds() if item.build_id == candidate] == [report]


def test_no_other_source_is_registered_while_a_build_is_being_registered(tmp_path: Path) -> None:
    store, other = opened(tmp_path), opened(tmp_path)
    foreign = SourceRelease('another-source', 'v1')

    with before(FIRST_WRITE, locked_out(lambda: other.build(RECORDS, foreign, PROVIDER))):
        _ = store.build(RECORDS, RELEASE, PROVIDER)

    assert [item.terminology for item in store.list_builds()] == [SOURCE]


def test_no_other_activation_runs_between_the_checks_and_the_switch_of_an_activation(tmp_path: Path) -> None:
    store, other = opened(tmp_path), opened(tmp_path)
    _ = store.upsert_records(RECORDS, RELEASE, PROVIDER)
    wanted, rival = (store.build(RECORDS, RELEASE, PROVIDER).build_id for _ in range(2))

    with before(MANIFEST_UPDATE, locked_out(lambda: other.activate(rival))):
        _ = store.activate(wanted)

    active = store.get_active_manifest()
    assert active is not None and active.build_id == wanted


def test_no_other_activation_runs_between_the_base_check_and_the_switch_of_a_sample_update(tmp_path: Path) -> None:
    store, other = opened(tmp_path), opened(tmp_path)
    _ = store.upsert_records(RECORDS, RELEASE, PROVIDER)
    rival = other.build(RECORDS, RELEASE, PROVIDER).build_id

    with before(MANIFEST_UPDATE, locked_out(lambda: other.activate(rival))):
        sample = store.upsert_records(RECORDS, RELEASE, PROVIDER)

    assert store.get_active_manifest() == sample


class ActivatingWhileEmbedding(HashingEmbeddingProvider):
    pending: Callable[[], object] | None = None

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        action, self.pending = self.pending, None
        if action is not None:
            _ = action()
        return super().embed(texts)


@pytest.mark.parametrize('entry_point', ['search', 'search_build'])
def test_a_search_answers_from_the_build_it_started_on_after_that_build_is_removed(
    tmp_path: Path, entry_point: str
) -> None:
    store = opened(tmp_path)
    provider = ActivatingWhileEmbedding(8)
    first = store.upsert_records(RECORDS, RELEASE, provider).build_id
    provider.pending = replaced_twice(opened(tmp_path))

    if entry_point == 'search':
        hits = store.search('alpha', provider)
    else:
        hits, _ = store.search_build(first, 'alpha', provider)

    assert [hit.record.key for hit in hits] == ['K1', 'K2']
    assert first not in {item.build_id for item in store.list_builds()}


def record_key_snapshot(store: LocalIndex) -> object:
    manifest, record = store.get_record_snapshot('K1')
    return manifest, record and record.key


@pytest.mark.parametrize(
    ('checked_before', 'read', 'expected'),
    [
        pytest.param(False, LocalIndex.get_active_manifest, lambda first: first, id='get_active_manifest'),
        pytest.param(False, lambda store: store.verify_active(PROVIDER), lambda first: first, id='verify_active'),
        # Checked before, so that the statement the removal precedes is the read of the record itself.
        pytest.param(True, record_key_snapshot, lambda first: (first, 'K1'), id='get_record_snapshot'),
        pytest.param(
            False,
            lambda store: store.evaluation_inputs(None, {'K1', 'K9'}),
            lambda first: (first, ['K9']),
            id='evaluation_inputs',
        ),
    ],
)
def test_a_read_of_the_active_build_answers_from_it_although_it_is_removed_meanwhile(
    tmp_path: Path,
    checked_before: bool,
    read: Callable[[LocalIndex], object],
    expected: Callable[[IndexManifest], object],
) -> None:
    store = opened(tmp_path)
    first = store.upsert_records(RECORDS, RELEASE, PROVIDER)
    if checked_before:
        _ = store.get_active_manifest()

    with before(RECORD_READ, replaced_twice(opened(tmp_path))):
        found = read(store)

    assert found == expected(first)
    assert first.build_id not in {item.build_id for item in store.list_builds()}


def test_a_rebuild_copies_a_build_that_is_removed_while_it_is_read(tmp_path: Path) -> None:
    store, other = opened(tmp_path), opened(tmp_path)
    _ = store.upsert_records(RECORDS, RELEASE, PROVIDER)
    source, successor = (store.build(RECORDS, RELEASE, PROVIDER).build_id for _ in range(2))

    with before(RECORD_READ, lambda: other.activate(successor)):
        rebuilt = store.rebuild(source, PROVIDER)

    assert rebuilt.concept_count == len(RECORDS)
    assert source not in {item.build_id for item in store.list_builds()}


def test_a_sample_update_whose_base_is_removed_while_it_is_read_asks_for_a_retry(tmp_path: Path) -> None:
    store = opened(tmp_path)
    # One record: the statement over the base's records is finished before the record's fields are read.
    _ = store.upsert_records(RECORDS[:1], RELEASE, PROVIDER)

    with (
        before(FIELD_READ, replaced_twice(opened(tmp_path))),
        pytest.raises(IndexStateError, match=r'^The active index changed during sample indexing; retry the sample$'),
    ):
        _ = store.upsert_records(RECORDS[1:], RELEASE, PROVIDER)
