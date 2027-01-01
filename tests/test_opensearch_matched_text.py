"""OpenSearch matched text uses the same raw scores and reads only page records."""

from __future__ import annotations

from contextlib import closing
import json
import math
from struct import pack
from typing import TYPE_CHECKING
from typing import Any

import pytest

from index_subject import served
import opensearch_subject
from store_contract import BUILD
from store_contract import cell
from store_contract import pack as packed
from store_contract import record
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.fusion import MODES
from terminology_semantic_index.opensearch_requests import MOST_BYTES
from terminology_semantic_index.opensearch_search import digest
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import PageFields
from terminology_semantic_index.store import RecordId
from test_matched_text import Directed
from test_matched_text import aliases
from test_matched_text import without_matched_text
from test_opensearch_requests import answer
from test_opensearch_requests import kept

if TYPE_CHECKING:
    from test_opensearch_requests import Answer
    from test_opensearch_requests import Keeping


class ScoreReplies:
    def __init__(self, keeping: Keeping, missing_field: bool) -> None:
        self.keeping = keeping
        self.missing_field = missing_field
        self.selected = False
        self.field_reads: list[list[str]] = []

    def send(self, method: str, path: str, body: bytes | None) -> Answer:
        status, response = self.keeping.send(method, path, body)
        wanted = json.loads(body or b'{}')
        if self.selected and '/_mget?' in path:
            assert '_source_includes=stored.fields' in path
            self.field_reads.append(wanted['ids'])
        if '/_search?' not in path or not wanted.get('track_scores'):
            return status, response
        found = json.loads(response)
        return answer(status, self.scored(wanted, found))

    def scored(self, wanted: dict[str, Any], found: dict[str, Any]) -> dict[str, Any]:
        hits = found['hits']['hits']
        if self.selected:
            assert all(hit['sort'][0] == 'page\0s' for hit in hits)
        compares = 'script_score' in json.dumps(wanted['query'])
        if compares and self.selected and self.missing_field:
            hits[:] = [hit for hit in hits if hit['sort'][1] != 1]
        scores = (1.0, 3.5, 0.0) if compares else (1.25, 3.5, 5.0)
        for hit in hits:
            hit['_score'] = scores[hit['sort'][1]]
        return found


def score_bits(form: str, value: float | None) -> bytes | None:
    return None if value is None or math.isnan(value) else pack(form, value)


@pytest.mark.parametrize('missing_field', [False, True], ids=['complete', 'lost-field'])
def test_opensearch_page_fields_match_the_ranker_by_position_and_reject_a_lost_field(missing_field: bool) -> None:
    texts = ('ruby on wood', 'ruby in stone', 'teal without a vector')
    page = RecordId('page', 's')
    keeping, _ = kept(
        [
            record('page', *(cell(text, vector=None if at == 2 else (1, 0, 0)) for at, text in enumerate(texts))),
            record('outside', cell('ruby teal')),
        ]
    )
    server = ScoreReplies(keeping, missing_field)
    store = OpenSearchStore(server.send, 'terms')
    vector = packed((1.0, 0.0, 0.0))
    words = ('ruby', 'teal')
    ranked = store.candidates(BUILD, words, vector, Filter())
    slots = [at for at, found in enumerate(ranked.record) if ranked.records[int(found)] == page]
    assert len(slots) == len(texts) and math.isnan(float(ranked.similarity[slots[2]]))
    server.selected = True

    assert isinstance(store, PageFields)
    if missing_field:
        with pytest.raises(IndexStorageError):
            _ = store.page_fields(BUILD, (page,), words, vector)
        return

    fields = store.page_fields(BUILD, (page,), words, vector)

    assert len(fields) == len(texts)
    assert fields[2].similarity is None  # and not `nan`, which would be refused as damage
    assert server.field_reads == [[digest('page\0s')]]
    for position, (row, at) in enumerate(zip(fields, slots, strict=True)):
        assert (row.record, row.position, row.text, row.kind) == (page, position, texts[position], ranked.kind[at])
        assert score_bits('>d', row.lexical) == score_bits('>d', float(ranked.lexical[at]))
        assert score_bits('>f', row.similarity) == score_bits('>f', float(ranked.similarity[at]))


def test_live_opensearch_returns_the_winning_stored_alias_without_changing_the_page() -> None:
    early, middle, best = 'ruby wild twig', 'ruby teal smooth rock', 'RuBy \tRUBY  ruby teal'
    with closing(opensearch_subject.Server(opensearch_subject.server())) as server:
        store = OpenSearchStore(server.send, server.prefix())
        index = SemanticIndex(store, Directed({'Ruby': 16.0, early: 2.0, middle: 4.0, best: 8.0}))
        _ = served(
            index,
            [aliases('exact', 'Ruby'), aliases('later', 'Stone', early, middle, best), aliases('other', 'Gravel')],
        )

        for mode in MODES:
            baseline = index.search_page('ruby', mode=mode, limit=1, offset=1)
            with_text = index.search_page('ruby', mode=mode, limit=1, offset=1, include_matched_text=True)
            assert without_matched_text(with_text) == without_matched_text(baseline)
            [hit] = with_text.hits
            assert (hit.record.key, hit.matched_on, hit.matched_text) == ('later', 'synonym', best)

        all_words = index.search_page('ruby teal', mode='lexical', word_match='all', include_matched_text=True)
        assert (all_words.total, [hit.matched_text for hit in all_words.hits]) == (1, [best])


def test_opensearch_splits_stored_page_fields_by_bytes() -> None:
    texts = {'left': 'a' * (MOST_BYTES // 2), 'right': 'b' * (MOST_BYTES // 2)}
    keeping, store = kept([record(key, cell(text, searched=False, vector=None)) for key, text in texts.items()])

    assert isinstance(store, PageFields)
    fields = store.page_fields(BUILD, tuple(RecordId(key, 's') for key in texts), (), None)

    assert {row.record.key: row.text for row in fields} == texts
    assert len(fields) == 2
    assert [len(batch) for batch in keeping.pages] == [1, 1]
