"""``SemanticIndex`` on OpenSearch: the whole life of a collection, its window, and what a failure leaves.

Needs a server, see ``opensearch_subject``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import suppress
import itertools
import json
from typing import TYPE_CHECKING

import pytest

from index_subject import PROFILE
from index_subject import RELEASE
from index_subject import Events
from index_subject import answers_during
from index_subject import built
from index_subject import opened
from index_subject import record
from index_subject import records
from index_subject import seen_during_a_build
from index_subject import served
from index_subject import stepping
from opensearch_client import Kept
from opensearch_subject import Server
from opensearch_subject import server
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexQueryError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import SemanticIndexError
from terminology_semantic_index.fusion import MODES
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import Filter

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from opensearch_subject import Answer
    from terminology_semantic_index.fusion import Mode
    from terminology_semantic_index.ingest import SourceRecord
    from terminology_semantic_index.results import Page

CONDITIONS = (Filter(), Filter(none_of={'status': ('Retired',)}))


@pytest.fixture
def database() -> Iterator[Server]:
    made = Server(server())
    try:
        yield made
    finally:
        made.close()


@pytest.fixture
def prefix(database: Server) -> str:
    return database.prefix()


@pytest.fixture
def store(database: Server, prefix: str) -> OpenSearchStore:
    return OpenSearchStore(database.send, prefix)


def builds_with_indexes(database: Server, prefix: str) -> set[str]:
    return {name.removeprefix(f'{prefix}-') for name in database.indexes(prefix)} - {'catalog'}


def pages(index: SemanticIndex, query: str, mode: Mode) -> list[Page]:
    return [index.search_page(query, mode=mode, condition=condition) for condition in CONDITIONS]


def both(store: OpenSearchStore, tmp_path: Path, query: str, mode: Mode) -> list[tuple[Page, Page]]:
    """The pages of the same build on this store and on SQLite."""
    found: list[list[Page]] = []
    for index in (opened(store), opened(SqliteStore(tmp_path / 'index.sqlite3'))):
        _ = served(index)
        found.append(pages(index, query, mode))
    return list(zip(*found, strict=True))


def test_vector_search_gives_the_page_of_sqlite(store: OpenSearchStore, tmp_path: Path) -> None:
    for ours, theirs in both(store, tmp_path, 'alpha delta', 'vector'):
        assert [(hit.record, hit.rank, hit.matched_on) for hit in ours.hits] == [
            (hit.record, hit.rank, hit.matched_on) for hit in theirs.hits
        ]
        assert [hit.score for hit in ours.hits] == pytest.approx([hit.score for hit in theirs.hits], abs=1e-6, rel=0)
        assert (ours.total, ours.window) == (theirs.total, 1000)


@pytest.mark.parametrize('mode', MODES)
def test_an_exact_name_and_the_total_are_those_of_sqlite(store: OpenSearchStore, tmp_path: Path, mode: Mode) -> None:
    """Lexical scores of the two are not comparable, so the order of the other records can differ."""
    for ours, theirs in both(store, tmp_path, 'beta', mode):
        first, expected = ours.hits[0], theirs.hits[0]
        assert (first.record, first.score) == (expected.record, 1.0)
        assert {hit.record.key for hit in ours.hits} == {hit.record.key for hit in theirs.hits}
        assert ours.total == theirs.total


@pytest.mark.parametrize('mode', MODES)
def test_no_page_reaches_beyond_the_window(store: OpenSearchStore, mode: Mode) -> None:
    index = opened(store)
    _ = served(index, [record(f'C{number:04}', f'name {number}', 'alpha') for number in range(1005)])

    last = index.search_page('alpha', mode=mode, offset=999, limit=1)

    assert [hit.rank for hit in last.hits] == [1000]
    assert (last.total, last.window) == (1005, 1000)
    for offset, limit in ((1000, 1), (999, 2), (0, 1001)):
        with pytest.raises(IndexQueryError, match='1000'):
            _ = index.search_page('alpha', mode=mode, offset=offset, limit=limit)


def test_builds_are_updated_activated_rolled_back_and_removed(
    database: Server, prefix: str, store: OpenSearchStore
) -> None:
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
    assert builds_with_indexes(database, prefix) == {first.build_id, third.build_id}
    assert index.verify_active().manifest == third


def test_an_interrupted_build_leaves_no_index(database: Server, prefix: str, store: OpenSearchStore) -> None:
    index = opened(store)
    active = served(index).build_id

    def interrupted() -> Iterator[SourceRecord]:
        yield from (record(f'C{number}', 'alpha') for number in range(65))
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _ = built(index, interrupted())

    assert builds_with_indexes(database, prefix) == {active}


def lose(database: Server, number: int, loss: str) -> list[str]:
    """The connection is lost at one request, counted from 0, or from it on. The list holds the paths that met that."""
    requests = itertools.count()
    lost: list[str] = []

    def instead(_method: str, path: str, body: bytes | None, on: Callable[[bytes | None], Answer]) -> Answer:
        at = next(requests)
        if at < number:
            return on(body)
        if loss != 'stays-lost':
            database.instead = None
        lost.append(path)
        if loss == 'answer-lost':
            _ = on(body)
        raise ConnectionResetError('the connection was lost')

    database.instead = instead
    return lost


def discard_the_others(index: SemanticIndex, active: str, *, total: int) -> None:
    """A build that is complete is whole."""
    for status in index.list_builds():
        build_id = status.manifest.build_id
        if build_id != active:
            assert status.state != 'complete' or index.search_build(build_id, 'alpha', mode='vector').total == total
            index.discard_build(build_id)


@pytest.mark.parametrize('loss', ['answer-lost', 'request-lost', 'stays-lost'])
def test_a_lost_connection_during_a_build_leaves_the_active_build_served(
    database: Server, store: OpenSearchStore, loss: str
) -> None:
    """At each request of a build in turn."""
    index = opened(store)
    active = served(index)
    before = [index.search_page('alpha delta', mode=mode).to_dict() for mode in MODES]
    supplied = [*records(), record('C9', 'alpha')]
    for number in itertools.count():
        assert number < 200, 'a build of five records makes too many requests'
        lost = lose(database, number, loss)
        with suppress(SemanticIndexError):
            _ = built(index, supplied)
        database.instead = None

        assert index.verify_active().manifest == active, (number, lost)
        assert [index.search_page('alpha delta', mode=mode).to_dict() for mode in MODES] == before, (number, lost)
        discard_the_others(index, active.build_id, total=5)
        if not lost:
            break


def test_a_running_build_of_another_host_is_reported_and_loses_against_a_discard(
    database: Server, prefix: str, store: OpenSearchStore
) -> None:
    events = Events()
    index, operator = opened(store), SemanticIndex(store)

    def discarded() -> Iterator[SourceRecord]:
        yield from records()
        yield from (record(f'D{number}', 'alpha') for number in range(64))
        _ = built(opened(OpenSearchStore(database.send, prefix), on_event=events))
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
    assert builds_with_indexes(database, prefix) == {left.manifest.build_id}


SWITCHED_OFF = {
    # As 2.19.7 and 3.10.0 answer a search with an inline script that they forbid.
    'inline-scripts': (400, 'search_phase_execution_exception', 'cannot execute [inline] scripts'),
    'expensive-queries': (400, 'exception', 'search.allow_expensive_queries is false'),
}


@pytest.mark.parametrize('setting', SWITCHED_OFF)
def test_after_scripts_are_switched_off_words_are_searched_and_vectors_are_a_missing_capability(
    database: Server, store: OpenSearchStore, setting: str
) -> None:
    """The setting is one of the whole server, so it is not changed: the answers are those of a server that has it."""
    index = opened(store)
    _ = served(index)
    words = index.search_page('alpha', mode='lexical')
    assert index.verify_active().modes == MODES
    status, kind, reason = SWITCHED_OFF[setting]

    def refuse(_method: str, _path: str, body: bytes | None, on: Callable[[bytes | None], Answer]) -> Answer:
        if b'"script"' not in (body or b''):
            return on(body)
        error = {'type': kind, 'reason': reason}
        return status, json.dumps({'error': {'root_cause': [error], **error}, 'status': status}).encode()

    database.instead = refuse

    assert index.verify_active().modes == ('lexical',)
    assert index.search_page('alpha', mode='lexical') == words
    for mode in ('vector', 'hybrid'):
        with pytest.raises(IndexCapabilityError):
            _ = index.search_page('alpha', mode=mode)


@pytest.mark.parametrize('change', ['supersede', 'roll-back-and-discard'])
def test_no_removal_by_another_index_during_a_check_or_a_search_is_taken_for_a_loss(
    database: Server, prefix: str, change: str
) -> None:
    """Else the check would stop all searches of a healthy service."""
    # With a new connection for each of its many requests, Docker's port forwarding runs out of ports.
    send = Kept(database.address)
    found = answers_during(
        lambda moment: stepping(OpenSearchStore(send, prefix), moment),
        opened(OpenSearchStore(send, prefix)),
        change,
    )

    assert {moment: said for moment, said in found.items() if said} == {}
    assert {*found} >= {'check 3', 'search 3'}, 'the change came at too few moments'


def test_a_check_and_a_search_go_on_while_another_index_writes_a_build(database: Server, prefix: str) -> None:
    index = opened(OpenSearchStore(database.send, prefix))
    active = served(index).build_id

    assert seen_during_a_build(index, opened(OpenSearchStore(database.send, prefix))) == [(active, 4)] * 2
