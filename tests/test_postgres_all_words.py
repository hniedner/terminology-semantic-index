"""One eligible field per match, with unchanged PostgreSQL scoring."""

from __future__ import annotations

from contextlib import closing

import pytest

from store_contract import BUILD
from terminology_semantic_index.store import Filter
from test_postgres_statements import server
from test_postgres_statements import store_on


def test_a_word_absent_from_statistics_is_still_required_but_does_not_change_raw_weights() -> None:
    database = server(**{'SELECT word, holders': [[('ruby', 1), ('teal', 1)]]})
    store = store_on(database)
    words = ('ruby', 'teal', 'absent', 'ruby')
    condition = Filter(none_of={'status': ('hidden',)})
    with closing(store.words(BUILD, words, condition)) as rows:
        assert list(rows) == []

    with closing(store.words_all(BUILD, words, (('ruby', 'teal'), ('absent',)), condition)) as rows:
        assert list(rows) == []

    [any_query, all_query] = database.statements('DECLARE answer')
    assert all_query[1][:-1] == any_query[1]
    assert all_query[1][-1] == "('ruby' | 'teal') & ('absent')"
    assert all_query[0].endswith('AND f.words @@ %s::tsquery')


@pytest.mark.parametrize(('groups', 'term'), [((('ruby',), ('teal',)), "('ruby') & ('teal')"), ((), None)])
def test_total_counts_records_in_the_field_and_exact_name_union(
    groups: tuple[tuple[str, ...], ...], term: str | None
) -> None:
    database = server(**{'SELECT count(*) FROM': [[(3,)]]})
    store = store_on(database)

    assert store.total_all(BUILD, groups, 'ruby teal', Filter(any_of={'status': ('open',)})) == 3

    [(query, values)] = database.statements('SELECT count(*) FROM')
    assert 'r.number IN (SELECT record FROM' in query
    assert 'WHERE words @@ %s::tsquery UNION ALL SELECT record FROM' in query
    assert 'WHERE name = %s' in query
    assert list(values) == ['status', '{"open"}', term, 'ruby teal']
