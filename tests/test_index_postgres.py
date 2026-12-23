"""``SemanticIndex`` on PostgreSQL: the whole life of a collection, and what a failure leaves in the database."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import pytest

from index_subject import PROFILE
from index_subject import RELEASE
from index_subject import Events
from index_subject import built
from index_subject import opened
from index_subject import record
from index_subject import records
from index_subject import served
from postgres_subject import Server
from postgres_subject import server
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import Filter

if TYPE_CHECKING:
    from pathlib import Path

    from terminology_semantic_index.fusion import Mode
    from terminology_semantic_index.ingest import SourceRecord


@pytest.fixture
def database() -> Iterator[Server]:
    made = Server(server())
    try:
        yield made
    finally:
        made.close()


@pytest.fixture
def store(database: Server) -> PostgresStore:
    return PostgresStore(database.connect, database.schema())


def builds_with_tables(database: Server) -> set[str]:
    """The builds of which any table is left."""
    names = database.execute(
        'SELECT table_name FROM information_schema.tables WHERE table_schema = %s', (database.schemas[0],)
    )
    return {name.rpartition('_')[2] for (name,) in names if '_' in name}


@pytest.mark.parametrize('mode', ['lexical', 'vector', 'hybrid'])
def test_a_page_holds_the_same_records_with_the_same_scores_as_on_sqlite(
    store: PostgresStore, tmp_path: Path, mode: Mode
) -> None:
    pages = []
    for index in (opened(store), opened(SqliteStore(tmp_path / 'index.sqlite3'))):
        _ = served(index)
        pages.append(
            [
                index.search_page('alpha delta', mode=mode, condition=condition)
                for condition in (Filter(), Filter(none_of={'status': ('Retired',)}))
            ]
        )

    for ours, theirs in zip(*pages, strict=True):
        assert [(hit.record, hit.rank, hit.matched_on) for hit in ours.hits] == [
            (hit.record, hit.rank, hit.matched_on) for hit in theirs.hits
        ]
        assert [hit.score for hit in ours.hits] == pytest.approx([hit.score for hit in theirs.hits])
        assert (ours.total, ours.window) == (theirs.total, None)


def test_builds_are_updated_activated_rolled_back_and_removed(database: Server, store: PostgresStore) -> None:
    index = opened(store)
    first = served(index)
    second = index.upsert_records([record('C9', 'delta')], [RELEASE], PROFILE)

    assert index.search_page('delta').hits[0].record.key == 'C9'
    assert index.rollback(second.build_id).manifest.build_id == first.build_id
    assert index.get_record_snapshot('C9').record is None

    index.discard_build(second.build_id)
    third = index.rebuild(first.build_id)
    _ = index.activate(third.build_id)

    assert {status.manifest.build_id for status in index.list_builds()} == {first.build_id, third.build_id}
    assert builds_with_tables(database) == {first.build_id, third.build_id}
    assert index.verify_active().manifest == third


def test_an_interrupted_build_leaves_no_table(database: Server, store: PostgresStore) -> None:
    index = opened(store)
    active = served(index).build_id

    def interrupted() -> Iterator[SourceRecord]:
        yield from (record(f'C{number}', 'alpha') for number in range(65))
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _ = built(index, interrupted())

    assert builds_with_tables(database) == {active}


def test_a_running_build_of_another_host_is_reported_and_loses_against_a_discard(store: PostgresStore) -> None:
    events = Events()
    index, operator = opened(store), SemanticIndex(store)

    def discarded() -> Iterator[SourceRecord]:
        yield from records()
        yield from (record(f'D{number}', 'alpha') for number in range(64))
        _ = built(opened(store, on_event=events))
        (running,) = (status for status in operator.list_builds() if status.state == 'building')
        assert running.abandoned is None
        operator.discard_build(running.manifest.build_id)
        yield record('E1', 'alpha')

    with pytest.raises(IndexStateError):
        _ = built(index, discarded())

    (reported,) = events.named('index_build_unfinished')
    (left,) = operator.list_builds()
    assert left.state == 'complete'
    assert reported['build_id'] != left.manifest.build_id
