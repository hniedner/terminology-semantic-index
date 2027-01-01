"""Rules of the page reconciliation that hold for whatever a source sends."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from typing import Any

from hypothesis import given
from hypothesis import strategies as st

from json_documents import JSON
from terminology_semantic_index.ingest import IngestError
from terminology_semantic_index.ingest import SourcePage
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.ingest import reconcile_pages

type Pages = dict[str | None, SourcePage]

_RELEASE = SourceRelease('source', '1')
_ANY_TEXT = st.text(st.characters(), max_size=5)
_RECORDS = st.builds(
    SourceRecord,
    st.text(st.characters(), min_size=1, max_size=3),
    st.lists(st.tuples(_ANY_TEXT, _ANY_TEXT), max_size=2).map(tuple),
    st.dictionaries(_ANY_TEXT, JSON, max_size=2),
    st.none() | st.just(_RELEASE.source),
)
# What a source can get wrong in one page.
_FAULTS: st.SearchStrategy[dict[str, Any]] = st.one_of(
    st.fixed_dictionaries({'total': st.integers(-1, 6) | st.booleans()}),
    st.fixed_dictionaries({'continuation': st.sampled_from([None, '', '1', '2', 'unknown'])}),
    st.fixed_dictionaries({'records': st.lists(_RECORDS, max_size=2).map(tuple)}),
    st.fixed_dictionaries({'records': _RECORDS.map(lambda row: (replace(row, source='other'),))}),
    st.fixed_dictionaries({'expected_count': st.integers(0, 3)}),
    st.fixed_dictionaries({'release': st.builds(SourceRelease, st.just('source'), st.sampled_from(['1', '2']))}),
)


@st.composite
def whole_pages(draw: st.DrawFn) -> Pages:
    """The pages of a complete release by their cursor, each with at least one record."""
    records = tuple(draw(st.lists(_RECORDS, min_size=1, max_size=6, unique_by=lambda record: record.key)))
    cuts = [cut for cut in range(1, len(records)) if draw(st.booleans())]
    pages: Pages = {}
    for number, (begin, end) in enumerate(pairwise([0, *cuts, len(records)])):
        following = str(number + 1) if number < len(cuts) else None
        pages[str(number) if number else None] = SourcePage(_RELEASE, records[begin:end], len(records), following)
    return pages


@st.composite
def faulty_pages(draw: st.DrawFn) -> Pages:
    pages = draw(whole_pages())
    for _ in range(draw(st.integers(0, 2))):
        cursor = draw(st.sampled_from(list(pages)))
        pages[cursor] = replace(pages[cursor], **draw(_FAULTS))
    return pages


def written(records: list[SourceRecord]) -> str:
    """The records for a comparison in which NaN equals NaN."""
    return repr(records)


@given(whole_pages())
def test_a_complete_release_comes_out_as_it_was_sent(pages: Pages) -> None:
    with reconcile_pages(_RELEASE, pages.__getitem__) as records:
        received = list(records)

    assert written(received) == written([record for page in pages.values() for record in page.records])


@given(faulty_pages())
def test_any_pages_give_a_complete_release_or_are_refused(pages: Pages) -> None:
    read: list[str | None] = []

    def read_page(cursor: str | None) -> SourcePage:
        assert cursor not in read, 'the same page is not read twice, so reading ends'
        read.append(cursor)
        return pages.get(cursor, pages[None])

    try:
        with reconcile_pages(_RELEASE, read_page) as records:
            received = list(records)
    except IngestError:
        return
    sent = [pages[cursor] for cursor in read]
    assert written(received) == written([record for page in sent for record in page.records])
    assert len({record.key for record in received}) == len(received)
    assert all(record.source in (None, _RELEASE.source) for record in received)
    assert {(page.release, page.total) for page in sent} == {(_RELEASE, len(received))}
    assert all(page.expected_count in (None, len(page.records)) for page in sent)
