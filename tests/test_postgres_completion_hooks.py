"""PostgreSQL completion through the real store and adapter, without a server."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import override

import pytest

from store_contract import BUILD
from terminology_semantic_index.completion import NameMatch
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import RecordId
from test_postgres_statements import DatabaseError
from test_postgres_statements import Noting
from test_postgres_statements import server
from test_postgres_statements import store_on

if TYPE_CHECKING:
    from collections.abc import Sequence


_LOCK_FINISH = 'FOR UPDATE'
_INDEX = 'left(name, 256)'
_MARK = 'tsi.name_completion=1'
_ANALYZE_FIELDS = 'ANALYZE "terms".records_'
_FINISHED = "SET state = 'finished'"
_LOCK_READ = 'IN ACCESS SHARE MODE'
_STATUS = 'obj_description('
_DECLARE = 'NO SCROLL CURSOR FOR'
_FETCH = 'FETCH FORWARD'
_GATHER_OFF = 'SET LOCAL max_parallel_workers_per_gather = 0'
_MAINTENANCE_OFF = 'SET LOCAL max_parallel_maintenance_workers = 0'


class CompletionServer(Noting):
    """Keep connection boundaries as well as the existing commit and rollback trace."""

    @override
    def connect(self) -> Any:
        self.sent.append(('CONNECT', ()))
        return super().connect()

    @override
    def close(self) -> None:
        self.sent.append(('CLOSE', ()))

    def attempts(self, operation: str) -> list[list[str]]:
        connections: list[list[str]] = []
        for query, _ in self.sent:
            if query == 'CONNECT':
                connections.append([])
            else:
                connections[-1].append(query)
        return [queries for queries in connections if any(operation in query for query in queries)]


def pretend(**answers: list[list[Any]]) -> CompletionServer:
    return CompletionServer(server(**answers).answers)


def ordered(queries: Sequence[str], *fragments: str) -> None:
    positions = []
    for fragment in fragments:
        matching = [
            position
            for position, query in enumerate(queries)
            if (query == fragment if fragment in {'COMMIT', 'CLOSE'} else fragment in query)
        ]
        assert len(matching) == 1, (fragment, queries)
        positions.extend(matching)
    assert positions == sorted(positions), (fragments, queries)


def disk_full() -> DatabaseError:
    return DatabaseError({'C': '53100', 'M': 'not enough shared memory for this statement'})


def test_finish_creates_completion_objects_before_field_statistics_in_the_locked_transaction() -> None:
    database = pretend()

    store_on(database).finish(BUILD)

    [write] = database.attempts(_LOCK_FINISH)
    ordered(write, _LOCK_FINISH, _INDEX, _MARK, _ANALYZE_FIELDS, _FINISHED, 'COMMIT', 'CLOSE')
    assert len(database.statements(_INDEX)) == len(database.statements(_MARK)) == 1


def test_finishing_a_finished_build_does_not_create_completion_objects() -> None:
    database = pretend(**{_LOCK_FINISH: [[('finished', 2, 'cosine')]]})

    store_on(database).finish(BUILD)

    [write] = database.attempts(_LOCK_FINISH)
    ordered(write, _LOCK_FINISH, 'COMMIT', 'CLOSE')
    assert not database.statements(_INDEX) and not database.statements(_MARK)
    assert not database.statements(_ANALYZE_FIELDS) and not database.statements(_FINISHED)


def test_finish_replays_a_failed_completion_index_without_parallel_workers() -> None:
    database = pretend(**{_INDEX: [[disk_full()], []]})

    store_on(database).finish(BUILD)

    attempts = database.attempts(_LOCK_FINISH)
    assert len(attempts) == 2, 'the 53100 from the completion index must cause a second finish transaction'
    first, second = attempts
    ordered(first, _LOCK_FINISH, _INDEX, 'CLOSE')
    assert 'COMMIT' not in first
    assert not any(
        fragment in query for query in first for fragment in ('max_parallel', _MARK, _ANALYZE_FIELDS, _FINISHED)
    )
    ordered(
        second,
        _GATHER_OFF,
        _MAINTENANCE_OFF,
        _LOCK_FINISH,
        _INDEX,
        _MARK,
        _ANALYZE_FIELDS,
        _FINISHED,
        'COMMIT',
        'CLOSE',
    )


def test_completion_uses_the_locked_read_and_the_existing_record_filter() -> None:
    rows = [('alpha', 'alpha', 'A', 's', 0, 0, 'Alpha'), ('alpine', 'alpine', 'B', 's', 1, 0, 'Alpine')]
    database = pretend(**{_STATUS: [[(_MARK, True)]], _FETCH: [rows, []]})
    condition = Filter(any_of={'status': ('open', 'new')}, none_of={'stage': ('hidden',)})

    found = store_on(database).complete_names(BUILD, 'al', condition, 2)

    assert found == (NameMatch(RecordId('A', 's'), 0, 'Alpha'), NameMatch(RecordId('B', 's'), 1, 'Alpine'))
    [read] = database.attempts(_LOCK_READ)
    ordered(read, _LOCK_READ, _STATUS, _DECLARE, 'COMMIT', 'CLOSE')
    [statement] = database.statements(_DECLARE)
    sql, parameters = statement
    assert 'r.attributes -> %s::text ?| %s::text[]' in sql
    assert 'NOT coalesce(r.attributes -> %s::text ?| %s::text[], false)' in sql
    assert list(parameters) == ['al', 'am', 'status', '{"open","new"}', 'stage', '{"hidden"}']


def test_the_first_of_two_texts_with_the_same_name_is_suggested_in_whatever_order_they_come() -> None:
    rows = [('alpha', 'alpha', 'A', 's', 0, 1, 'ALPHA'), ('alpha', 'alpha', 'A', 's', 0, 0, 'Alpha')]
    database = pretend(**{_STATUS: [[(_MARK, True)]], _FETCH: [rows, []]})

    assert store_on(database).complete_names(BUILD, 'al', Filter(), 2) == (NameMatch(RecordId('A', 's'), 0, 'Alpha'),)


@pytest.mark.parametrize('supported', [True, False], ids=['present', 'legacy'])
def test_a_blank_prefix_still_checks_for_completion_data_under_the_read_lock(supported: bool) -> None:
    database = pretend(**{_STATUS: [[(_MARK if supported else None, supported)]]})
    store = store_on(database)

    if supported:
        assert store.complete_names(BUILD, '', Filter(), 10) == ()
    else:
        with pytest.raises(IndexCapabilityError, match='build again') as error:
            _ = store.complete_names(BUILD, '', Filter(), 10)
        assert error.value.code == 'missing_capability'

    [read] = database.attempts(_LOCK_READ)
    ordered(read, _LOCK_READ, _STATUS, 'CLOSE')
    assert not database.statements(_DECLARE) and not database.statements(_FETCH)


@pytest.mark.parametrize('fails_again', [False, True], ids=['replayed', 'second-error'])
def test_completion_retries_the_entire_tuple_once_after_a_late_53100(fails_again: bool) -> None:
    partial = [('alder', 'alder', 'old1', 's', 0, 0, 'Alder'), ('alpha', 'alpha', 'old2', 's', 0, 0, 'Alpha')]
    replay = [('alpine', 'alpine', 'new', 's', 0, 0, 'Alpine')]
    fetched = [partial, [disk_full()], [disk_full()] if fails_again else replay, []]
    database = pretend(**{_STATUS: [[(_MARK, True)]], _FETCH: fetched})
    store = store_on(database)

    if fails_again:
        with pytest.raises(IndexStorageError):
            _ = store.complete_names(BUILD, 'al', Filter(), 2)
    else:
        assert store.complete_names(BUILD, 'al', Filter(), 2) == (NameMatch(RecordId('new', 's'), 0, 'Alpine'),)

    first, second = database.attempts(_LOCK_READ)
    ordered(first, _LOCK_READ, _STATUS, _DECLARE, 'CLOSE')
    ordered(second, _GATHER_OFF, _LOCK_READ, _STATUS, _DECLARE, 'CLOSE')
    assert sum(_FETCH in query for query in first) == 2
    assert not any('max_parallel' in query for query in first)
    assert 'COMMIT' not in first
    assert ('COMMIT' in second) == (not fails_again)


def test_word_starts_are_looked_up_once_more_without_workers() -> None:
    names = 'WITH names AS'
    database = pretend(**{_STATUS: [[(None, False)]], names: [[disk_full()], [('A', 's', 0, 'Red Alpha')]]})

    found = store_on(database).complete_word_starts(BUILD, 'red al', ('red', 'al'), Filter(), 2)

    assert found == (NameMatch(RecordId('A', 's'), 0, 'Red Alpha'),)
    first, second = database.attempts(_LOCK_READ)
    ordered(first, _LOCK_READ, names, 'CLOSE')
    assert _GATHER_OFF not in first
    ordered(second, _GATHER_OFF, _LOCK_READ, names, 'COMMIT', 'CLOSE')
