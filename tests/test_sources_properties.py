"""Rules of a source configuration that hold for whatever a file or a source says."""

from __future__ import annotations

import json
import re
from typing import Any

from hypothesis import assume
from hypothesis import example
from hypothesis import given
from hypothesis import strategies as st

from json_documents import edited
from terminology_semantic_index.errors import ConfigurationError
from terminology_semantic_index.ingest import IngestError
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.sources import read_source

_HEAD = 'format = 1\nsource = "s"\nkey = "k"\ntext_policy = "p"\n[[text]]\nkind = "t"\n'

# The grammar of a path, written from the design page.
_KEY = '[A-Za-z0-9_-]+'
_TEXT = r'[ -Z\\^-~]+'
_STEPS = rf'{_KEY}(\.{_KEY})*'
_PATH = re.compile(rf'{_STEPS}|({_KEY}\.)*{_KEY}\[(\]|{_KEY}={_TEXT}\])(\.{_KEY})*|\[\](\.{_KEY})+')
_PARTS = ['a', 'B_1', '-', '.', '[]', '[', ']', '[t=', '=', ' ', '"', '*', 'é']


@given(st.lists(st.sampled_from(_PARTS), max_size=8).map(''.join))
@example('a[t=x].b')
@example('[].a')
def test_a_path_is_accepted_exactly_if_it_follows_the_grammar(path: str) -> None:
    # The page does not settle a document list by itself, or an empty text of a filter.
    assume(path != '[]' and '=]' not in path)
    content = f'{_HEAD}path = {json.dumps(path, ensure_ascii=False)}\n'.encode()

    try:
        _ = read_source(content)
    except ConfigurationError as error:
        assert 'text[0].path' in str(error)
        assert not _PATH.fullmatch(path)
    else:
        assert _PATH.fullmatch(path)


_CONFIG = (
    f'{_HEAD}path = "entries[].text"\n[attributes]\nstate = "props[type=State].value"\n'
    '[must_equal]\nrelease = "version"\n'
).encode()
_RECORDS: st.SearchStrategy[Any] = st.just(
    {'k': 'K1', 'version': '1', 'entries': [{'text': 'one'}], 'props': [{'type': 'State', 'value': 'live'}]}
)


@given(edited(_RECORDS))
def test_any_record_gives_texts_that_are_not_blank_or_is_refused(document: Any) -> None:
    source = read_source(_CONFIG)

    try:
        found = list(source.read_lines([json.dumps(document).encode()], SourceRelease('s', '1')))
    except IngestError as error:
        assert (error.code, error.details['record'] is not None) == ('invalid_record', True)
        return

    [record] = found
    assert repr(record.payload) == repr(document)  # in which NaN equals NaN
    assert set(record.attributes) == {'state'}
    texts = [text for _, text in record.fields] + list(record.attributes['state'])
    assert all(isinstance(text, str) and text.strip() for text in texts)
