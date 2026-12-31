"""The OpenSearch word window admits only eligible fields; exact totals count records."""

from __future__ import annotations

from contextlib import closing
import json
from typing import TYPE_CHECKING
from typing import Any

import pytest

from index_subject import opened
from index_subject import record
from index_subject import served
import opensearch_subject
from store_contract import BUILD
from terminology_semantic_index.errors import IndexQueryError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.opensearch_search import attribute_token
from terminology_semantic_index.opensearch_search import digest
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import RecordId
from test_opensearch_requests import DONE
from test_opensearch_requests import NOTHING_FOUND
from test_opensearch_requests import answer

if TYPE_CHECKING:
    from collections.abc import Mapping

    from test_opensearch_requests import Answer

_GROUPS = (('ruby', 'rubies'), ('teal',))
_FILTER = Filter(any_of={'status': ('open',)})


def result(*hits: Mapping[str, object], count: int | None = None, relation: str = 'eq') -> Answer:
    total = {'total': {'value': count, 'relation': relation}} if count is not None else {}
    return answer(200, NOTHING_FOUND | {'hits': {'hits': hits, **total}})


def buckets(
    *keys: str, docs: int | None = None, per_record: int = 1, after: str | None = None, relation: str = 'eq'
) -> Answer:
    hits: dict[str, object] = {'hits': []}
    if docs is not None:
        hits['total'] = {'value': docs, 'relation': relation}
    page: dict[str, object] = {'buckets': [{'key': {'record': key}, 'doc_count': per_record} for key in keys]}
    if after is not None:
        page['after_key'] = {'record': after}
    return answer(200, NOTHING_FOUND | {'hits': hits, 'aggregations': {'records': page}})


def attribute_witness(path: str, asked: dict[str, Any]) -> Answer | None:
    """Take the read check out of the list of requests that the page assertions examine."""
    witness = 'witness\0s'
    identity = digest(witness)
    if '/_mget?' in path:
        assert asked['ids'] == [identity]
        stored = {'fields': [], 'attributes': {'status': ['open']}}
        return answer(200, {'docs': [{'_id': identity, 'found': True, '_source': {'stored': stored}}]})
    if asked['query'] == {'exists': {'field': 'attributes'}}:
        return result({'_id': identity, 'sort': [witness, 1]})
    clauses = asked['query'].get('bool', {}).get('filter', [])
    if {'ids': {'values': [identity]}} in clauses:
        assert attribute_token('status', 'open') in json.dumps(clauses)
        return result(count=1)
    return None


def scripted(*answers: Answer) -> tuple[OpenSearchStore, list[dict[str, Any]]]:
    responses = iter(answers)
    requests: list[dict[str, Any]] = []

    def send(_method: str, path: str, body: bytes | None) -> Answer:
        if '/_mapping' in path:
            built = path.split('/')[1]
            return answer(200, {built: {'mappings': {}}} | DONE)
        asked = json.loads(body or b'{}')
        checked = attribute_witness(path, asked)
        if checked is not None:
            return checked
        assert '/_search?' in path
        requests.append(asked)
        return next(responses)

    return OpenSearchStore(send, 'terms'), requests


def test_group_filters_choose_the_window_and_the_returned_fields_without_scoring_twice() -> None:
    store, requests = scripted(
        result({'sort': [2.5, 'A\0s']}),
        result({'sort': ['A\0s', 0, 1, 2], '_score': 2.5}),
    )
    words = ('ruby', 'teal', 'ruby', 'rubies')

    with closing(store.words_all(BUILD, words, _GROUPS, _FILTER)) as rows:
        assert list(rows) == [(RecordId('A', 's'), 1, 2.5)]

    [window, fields] = requests
    assert window['collapse'] == {'field': 'record'} and 'collapse' not in fields
    before, after = window['query']['bool'], fields['query']['bool']
    [disjunction] = before['must']
    assert after['must'] == [disjunction]
    assert disjunction['bool']['should'][0] == {'term': {'words': {'value': 'ruby', 'boost': 2}}}
    for alternatives in _GROUPS:
        expected = {'bool': {'should': [{'terms': {'words': list(alternatives)}}], 'minimum_should_match': 1}}
        assert expected in before['filter'] and expected in after['filter']
    assert attribute_token('status', 'open') in json.dumps(before['filter'])


def test_total_counts_the_uncollapsed_union_and_reconciles_pages_in_record_order() -> None:
    first = [f'A{position:05}\0s' for position in range(10_000)]
    # Each first-page record contributes both a record document and a matching field, but still one bucket.
    after = 'A~after-page\0s'
    store, requests = scripted(buckets(*first, docs=20_001, per_record=2, after=after), buckets('B\0s'))

    assert store.total_all(BUILD, _GROUPS, 'ruby teal', _FILTER) == 10_001

    [initial, tail] = requests
    assert initial['track_total_hits'] is True and tail['track_total_hits'] is False
    assert initial['query'] == tail['query']
    assert initial['size'] == tail['size'] == 0
    page = initial['aggs']['records']['composite']
    assert page['size'] == 10_000 and page['sources'] == [{'record': {'terms': {'field': 'record'}}}]
    assert tail['aggs']['records']['composite'] == {**page, 'after': {'record': after}}
    predicate = json.dumps(initial['query'])
    assert all(value in predicate for value in ('"role": "field"', '"role": "record"', digest('ruby teal')))
    assert 'all_words' not in predicate and attribute_token('status', 'open') in predicate


@pytest.mark.parametrize('bad', ['partial', 'duplicate', 'approximate'])
def test_total_does_not_accept_an_incomplete_or_estimated_union(bad: str) -> None:
    keys = ('A\0s', 'A\0s') if bad == 'duplicate' else ('A\0s',)
    store, _ = scripted(buckets(*keys, docs=2, relation='gte' if bad == 'approximate' else 'eq'))

    with pytest.raises(IndexStorageError) as error:
        _ = store.total_all(BUILD, _GROUPS, None, Filter())
    assert error.value.code == 'storage'


def test_total_refuses_a_union_above_the_prototype_cap_without_fetching_more() -> None:
    pages = [
        buckets(
            *(f'A{key:06}\0s' for key in range(first, first + 10_000)),
            docs=200_002 if first == 0 else None,
            per_record=2,
            after=f'A{first + 9999:06}\0s',
        )
        for first in range(0, 100_000, 10_000)
    ]
    store, requests = scripted(*pages, buckets('B\0s', per_record=2))

    with pytest.raises(IndexQueryError) as error:
        _ = store.total_all(BUILD, _GROUPS, None, Filter())

    assert error.value.code == 'exact_total_limit'
    assert error.value.details['record_limit'] == 100_000 and error.value.details['matched_records'] == 100_001
    assert len(requests) == 11


@pytest.mark.parametrize(
    'groups',
    [(), (('ruby', 'rubies'),), (('ruby',), ('ruby',))],
    ids=['exact-name-only', 'one-group', 'repeated-group'],
)
def test_total_can_count_record_documents_directly_when_no_cross_field_match_is_possible(
    groups: tuple[tuple[str, ...], ...],
) -> None:
    store, requests = scripted(result(count=4))

    assert store.total_all(BUILD, groups, 'ruby', _FILTER) == 4

    [request] = requests
    predicate = json.dumps(request['query'])
    assert request['size'] == 0 and request['track_total_hits'] is True
    assert '"role": "record"' in predicate and '"role": "field"' not in predicate
    assert ('all_words' in predicate) == bool(groups) and digest('ruby') in predicate


def test_opensearch_window_keeps_eligible_rows_and_total_counts_beyond_it() -> None:
    with closing(opensearch_subject.Server(opensearch_subject.server())) as server:
        store = OpenSearchStore(server.send, server.prefix())
        index = opened(store)
        window = store.window
        assert window is not None
        _ = served(
            index,
            [record(f'M{number:04}', 'Colours', 'ruby teal stone') for number in range(window + 2)]
            + [record('split', 'Split', 'ruby ruby ruby', 'teal teal teal')],
        )

        first = index.search_page('ruby teal', mode='lexical', word_match='all', limit=1)
        last = index.search_page('ruby teal', mode='lexical', word_match='all', offset=window - 1, limit=1)
        absent = index.search_page('ruby absent', mode='lexical', word_match='all', limit=1)

    assert first.total == last.total == window + 2
    assert [hit.record.key for hit in first.hits] == ['M0000']
    assert [hit.record.key for hit in last.hits] == [f'M{window - 1:04}']
    assert (absent.total, absent.hits) == (0, ())
