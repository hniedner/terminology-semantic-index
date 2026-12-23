"""From a record of the caller to the rows of a store: what is refused, what is indexed, and under which kind."""

from __future__ import annotations

from dataclasses import replace
import json

import pytest

from terminology_semantic_index.entries import embedded_texts
from terminology_semantic_index.entries import prepare
from terminology_semantic_index.entries import store_row
from terminology_semantic_index.errors import IndexBuildError
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.store import RecordId

KINDS = (
    TextKind(name='name', required=True, single=True, exact=True),
    TextKind(name='synonym'),
    TextKind(name='code', embedded=False, words=False, exact=True),
    TextKind(name='note', embedded=False),
    TextKind(name='label', embedded=False, exact=True),
)
NAME, SYNONYM, CODE, NOTE, LABEL = range(5)
PROFILE = Profile(kinds=KINDS, policies={'ncit': TextPolicy(name='p')}, attributes=('status', 'semantic_type'))
TWO_SOURCES = replace(PROFILE, policies={'ncit': TextPolicy(name='p'), 'mondo': TextPolicy(name='p')})


def record(*fields: tuple[str, str], key: str = 'C1') -> SourceRecord:
    return SourceRecord(key, fields or (('name', 'alpha'),))


def test_a_record_becomes_an_entry_with_its_texts_in_the_order_of_the_kinds() -> None:
    given = SourceRecord(
        'C1',
        (('note', 'n'), ('synonym', 'second'), ('name', 'alpha'), ('synonym', 'first'), ('synonym', ' ')),
        payload={'ü': [1, None, {'a': True}], 'code': 'mine'},
        source='mondo',
        attributes={'semantic_type': ('x', 'y')},
    )

    entry = prepare(given, TWO_SOURCES)

    assert entry.id == RecordId('C1', 'mondo')
    assert entry.texts == ((NAME, 'alpha'), (SYNONYM, 'second'), (SYNONYM, 'first'), (NOTE, 'n'))
    assert json.loads(entry.payload) == given.payload
    assert dict(entry.attributes) == {'semantic_type': ('x', 'y')}


def test_a_record_may_leave_out_the_only_source() -> None:
    assert prepare(record(), PROFILE).id == RecordId('C1', 'ncit')


@pytest.mark.parametrize(
    ('fields', 'stored'),
    [
        ([('synonym', 'a'), ('name', 'a')], [(NAME, 'a')]),
        ([('name', 'a'), ('code', 'a'), ('note', 'a'), ('label', 'a')], [(NAME, 'a')]),
        ([('name', 'n'), ('synonym', 'a'), ('note', 'a')], [(NAME, 'n'), (SYNONYM, 'a')]),
        ([('name', 'n'), ('synonym', 'a'), ('synonym', 'a')], [(NAME, 'n'), (SYNONYM, 'a')]),
        ([('name', 'n'), ('synonym', 'a'), ('code', 'a')], [(NAME, 'n'), (SYNONYM, 'a'), (CODE, 'a')]),
        ([('name', 'n'), ('code', 'a'), ('note', 'a')], [(NAME, 'n'), (CODE, 'a'), (NOTE, 'a')]),
        ([('name', 'n'), ('synonym', 'a'), ('code', 'a'), ('label', 'a')], [(NAME, 'n'), (SYNONYM, 'a'), (CODE, 'a')]),
        ([('name', 'a'), ('synonym', 'A')], [(NAME, 'a'), (SYNONYM, 'A')]),
    ],
    ids=[
        'first-of-its-kinds',
        'later-kinds-add-no-use',
        'fewer-uses',
        'twice-in-one-kind',
        'adds-exact',
        'adds-words',
        'uses-held-by-two-copies',
        'another-letter-case-is-another-text',
    ],
)
def test_a_repeated_text_is_stored_again_only_for_a_use_that_no_copy_has(
    fields: list[tuple[str, str]], stored: list[tuple[int, str]]
) -> None:
    assert prepare(record(*fields), PROFILE).texts == tuple(stored)


NAMED = ('name', 'alpha')
REFUSED: dict[str, SourceRecord] = {
    'unknown-source': replace(record(), source='cl'),
    'unknown-attribute': replace(record(), attributes={'colour': ('red',)}),
    'unknown-kind': record(NAMED, ('definition', 'd')),
    'required-missing': record(('synonym', 's')),
    'required-blank': record(('name', ' \n'), ('synonym', 's')),
    'second-of-a-single-kind': record(NAMED, ('name', 'beta')),
    'equal-second-of-a-single-kind': record(NAMED, NAMED),
    'nul-in-key': record(key='C1\0'),
    'surrogate-in-key': record(key='C1\ud800'),
    'nul-in-text': record(NAMED, ('synonym', 'a\0b')),
    'surrogate-in-text': record(NAMED, ('synonym', 'a\udfff')),
    'nul-in-value': replace(record(), attributes={'status': ('ok', '\0')}),
    'surrogate-in-value': replace(record(), attributes={'status': ('\ud800',)}),
    'payload-no-json-type': replace(record(), payload={'a': {1, 2}}),
    'payload-not-a-number': replace(record(), payload={'a': float('nan')}),
}


@pytest.mark.parametrize('given', REFUSED.values(), ids=REFUSED)
def test_a_record_that_cannot_be_indexed_is_refused_by_its_key(given: SourceRecord) -> None:
    with pytest.raises(IndexBuildError) as refusal:
        _ = prepare(given, PROFILE)

    assert 'C1' in f'{refusal.value} {getattr(refusal.value, "details", "")}'


@pytest.mark.parametrize('key', ['', ' \t'])
def test_a_blank_key_is_refused(key: str) -> None:
    with pytest.raises(IndexBuildError):
        _ = prepare(record(key=key), PROFILE)


def test_a_record_must_name_its_source_if_there_are_several() -> None:
    with pytest.raises(IndexBuildError):
        _ = prepare(record(), TWO_SOURCES)


def test_a_record_without_an_embedded_text_is_refused() -> None:
    optional = replace(PROFILE, kinds=(replace(KINDS[NAME], required=False), *KINDS[1:]))

    with pytest.raises(IndexBuildError):
        _ = prepare(record(('note', 'n'), ('synonym', ' ')), optional)


LONG_NAME = 'Stra\u00dfe  CAFE\u0301\n one'


def test_the_row_holds_for_each_text_what_its_kind_is_used_for() -> None:
    given = SourceRecord(
        'C1',
        (('synonym', 'Alpha-Beta'), ('name', LONG_NAME), ('code', 'X  9'), ('note', 'Gamma'), ('synonym', '--')),
        payload={'n': 1},
        attributes={'status': ('live',)},
    )
    entry = prepare(given, PROFILE)
    vectors = [b'\1\0\0\0', b'\2\0\0\0', b'\3\0\0\0']

    texts = embedded_texts(entry, PROFILE)
    row, left_out = store_row(entry, PROFILE, vectors)

    assert texts == [LONG_NAME, 'Alpha-Beta', '--']
    assert (row.id, row.payload, dict(row.attributes)) == (RecordId('C1', 'ncit'), entry.payload, {'status': ('live',)})
    assert [(f.kind, f.text, f.words, f.name, f.vector) for f in row.fields] == [
        (NAME, LONG_NAME, ('straße', 'cafe', 'one'), 'strasse café one', vectors[0]),
        (SYNONYM, 'Alpha-Beta', ('alpha', 'beta'), None, vectors[1]),
        (SYNONYM, '--', (), None, vectors[2]),
        (CODE, 'X  9', None, 'x 9', None),
        (NOTE, 'Gamma', ('gamma',), None, None),
    ]
    assert left_out == 0


def test_the_row_counts_the_words_that_are_too_long_for_the_word_index() -> None:
    long, longer, longest = 'a' * 256, 'b' * 300, 'c' * 256
    entry = prepare(record(('name', f'x {long}'), ('note', longer), ('code', longest)), PROFILE)

    row, left_out = store_row(entry, PROFILE, [b'\0\0\0\0'])

    assert left_out == 2
    assert [f.words for f in row.fields] == [('x',), None, ()]


@pytest.mark.parametrize('vectors', [[], [b'1', b'2']], ids=['too-few', 'too-many'])
def test_the_row_needs_one_vector_for_each_embedded_text(vectors: list[bytes]) -> None:
    with pytest.raises(ValueError, match='vector'):
        _ = store_row(prepare(record(), PROFILE), PROFILE, vectors)
