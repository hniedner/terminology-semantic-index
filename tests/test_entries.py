"""From a record of the caller to the rows of a store: what is refused, what is indexed, and under which kind."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import replace
import json
import traceback
from typing import Any
from typing import cast
from typing import override

import numpy as np
import pytest

from terminology_semantic_index.entries import embedded_texts
from terminology_semantic_index.entries import is_prepared
from terminology_semantic_index.entries import prepare
from terminology_semantic_index.entries import store_row
from terminology_semantic_index.errors import IndexBuildError
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.store import LONGEST_ID
from terminology_semantic_index.store import RecordId
from with_keys import WITH_KEYS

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


LONG = 'STORED a whole definition ' * 400
WITH_CONTENT = {
    'text-as-kind': record((LONG, 'name')),
    'text-as-attribute': replace(record(), attributes={LONG: ('live',)}),
    'text-as-key': record(key=LONG),
    'payload-that-is-no-json': replace(record(), payload={LONG: {1}}),
}


@pytest.mark.parametrize('given', WITH_CONTENT.values(), ids=WITH_CONTENT)
def test_a_refused_record_shows_its_content_in_no_part_of_the_error(given: SourceRecord) -> None:
    """Of a name that is wrong, the first 200 characters are shown at most."""
    with pytest.raises(IndexBuildError) as refusal:
        _ = prepare(given, PROFILE)

    shown = ''.join(traceback.format_exception(refusal.value))
    assert max(map(len, shown.splitlines())) < 400


def test_a_payload_that_is_nested_too_deeply_is_refused_as_that() -> None:
    nested: list[object] = []
    for _ in range(200_000):
        nested = [nested]

    with pytest.raises(IndexBuildError, match='nested too deeply'):
        _ = prepare(replace(record(), payload={'a': nested}), PROFILE)


def test_values_that_can_be_read_only_once_are_refused() -> None:
    """The next build of the same record would have none of them."""
    lazy = replace(record(), attributes={'status': cast('Any', iter(('live', 'old')))})

    for _ in range(2):
        with pytest.raises(IndexBuildError, match="needs texts in a tuple, a list or a set for the attribute 'status'"):
            _ = prepare(lazy, PROFILE)


def test_the_keys_of_a_mapping_can_be_the_values_of_an_attribute() -> None:
    given = replace(record(), attributes={'status': cast('Any', {'live': 1, 'old': 2}.keys())})

    assert prepare(given, PROFILE).attributes == {'status': ('live', 'old')}


class Apart(str):
    """A text that Python takes for another one than its content, but only as a key."""

    __slots__: tuple[()] = ()

    @override
    def __hash__(self) -> int:
        return 1


PAIRS: dict[str, Callable[[], Any]] = {
    'objects': lambda: np.array([['name', 'alpha'], ['synonym', 'beta']], dtype=object),  # as pandas gives its rows
    'texts': lambda: np.array([['name', 'alpha'], ['synonym', 'beta']]),
    'deque': lambda: (deque(('name', 'alpha')), ['synonym', 'beta']),
    'iterator': lambda: iter([('name', 'alpha'), ('synonym', 'beta')]),
}


@pytest.mark.parametrize('pairs', PAIRS.values(), ids=PAIRS)
def test_the_pairs_of_a_record_can_be_rows_of_any_kind(pairs: Callable[[], Any]) -> None:
    assert prepare(replace(record(), fields=pairs()), PROFILE).texts == ((0, 'alpha'), (1, 'beta'))


@pytest.mark.parametrize('wrong', [None, 'C1', {'key': 'C1'}], ids=str)
def test_what_is_no_record_is_refused(wrong: Any) -> None:
    with pytest.raises(IndexBuildError, match='must be a SourceRecord'):
        _ = prepare(wrong, PROFILE)


def test_a_record_that_names_an_attribute_twice_is_refused() -> None:
    twice = {Apart('status'): ('live',), 'status': ('old',)}
    assert len(twice) == 2

    with pytest.raises(IndexBuildError, match='names an attribute twice'):
        _ = prepare(replace(record(), attributes=twice), PROFILE)


def test_a_record_may_leave_out_the_only_source() -> None:
    assert prepare(record(), PROFILE).id == RecordId('C1', 'ncit')


LONGEST_KEY = LONGEST_ID - len('ncit')


@pytest.mark.parametrize('key', ['x' * LONGEST_KEY, 'é' * (LONGEST_KEY // 2)], ids=['ascii', 'two-bytes'])
def test_the_longest_key_is_taken_and_one_byte_more_is_refused(key: str) -> None:
    assert prepare(record(key=key), PROFILE).id.key == key

    with pytest.raises(IndexBuildError, match='more than 2,048 bytes together') as refusal:
        _ = prepare(record(key=key + 'x'), PROFILE)

    message = str(refusal.value)
    assert message.startswith(f"Record '{key[:20]}")
    assert key[-20:] + "x'" in message  # keys often begin alike


@pytest.mark.parametrize('wrong', [{'key': 'x' * 100_000}, {'key': 'x' * 100_000, 'source': 'unknown'}])
def test_an_error_does_not_quote_a_whole_document_as_the_key(wrong: dict[str, str]) -> None:
    with pytest.raises(IndexBuildError) as refusal:
        _ = prepare(replace(record(), **wrong), PROFILE)

    assert len(str(refusal.value)) < 400


def test_a_long_name_of_the_source_leaves_less_room_for_the_key() -> None:
    source = 's' * 1_000
    profile = replace(PROFILE, policies={source: TextPolicy(name='p')})

    assert prepare(record(key='x' * 1_048), profile).id.source == source
    with pytest.raises(IndexBuildError, match='more than 2,048 bytes together'):
        _ = prepare(record(key='x' * 1_049), profile)


@pytest.mark.parametrize(
    ('fields', 'stored'),
    [
        ([('synonym', 'a'), ('name', 'a')], [(NAME, 'a')]),
        ([('name', 'a'), ('code', 'a'), ('note', 'a'), ('label', 'a')], [(NAME, 'a')]),
        ([('name', 'n'), ('synonym', 'a'), ('note', 'a')], [(NAME, 'n'), (SYNONYM, 'a')]),
        ([('name', 'n'), ('synonym', 'a'), ('synonym', 'a')], [(NAME, 'n'), (SYNONYM, 'a')]),
        ([('name', 'n'), ('synonym', 'a'), ('code', 'a')], [(NAME, 'n'), (SYNONYM, 'a'), (CODE, 'a')]),
        ([('name', 'n'), ('code', 'a'), ('note', 'a')], [(NAME, 'n'), (CODE, 'a'), (NOTE, 'a')]),
        (
            [('name', 'n'), ('synonym', 'a'), ('code', 'a'), ('label', 'a')],
            [(NAME, 'n'), (SYNONYM, 'a'), (CODE, 'a'), (LABEL, 'a')],
        ),
        ([('name', 'a'), ('synonym', 'A')], [(NAME, 'a'), (SYNONYM, 'A')]),
    ],
    ids=[
        'first-of-its-kinds',
        'later-kinds-add-no-use',
        'fewer-uses',
        'twice-in-one-kind',
        'adds-exact',
        'adds-words',
        'adds-words-in-a-name',
        'another-letter-case-is-another-text',
    ],
)
def test_a_repeated_text_is_stored_again_only_for_a_use_that_no_copy_has(
    fields: list[tuple[str, str]], stored: list[tuple[int, str]]
) -> None:
    assert prepare(record(*fields), PROFILE).texts == tuple(stored)


def test_a_stored_record_can_lack_the_combined_name_and_word_field_dropped_by_earlier_builders() -> None:
    profile = replace(
        PROFILE,
        kinds=(replace(KINDS[NAME], embedded=False), *KINDS[1:-1], replace(KINDS[LABEL], required=True, embedded=True)),
    )
    entry = prepare(record(('name', 'n'), ('synonym', 'a'), ('code', 'a'), ('label', 'a')), profile)
    legacy = entry._replace(texts=((NAME, 'n'), (SYNONYM, 'a'), (CODE, 'a')))

    assert is_prepared(legacy, profile)


NAMED = ('name', 'alpha')
REFUSED: dict[str, tuple[SourceRecord, str]] = {
    'unknown-source': (replace(record(), source='cl'), 'names a source that the build does not have'),
    'unknown-attribute': (
        replace(record(), attributes={'colour': ('red',)}),
        "has the attribute 'colour', which the profile does not have",
    ),
    'unknown-kind': (record(NAMED, ('definition', 'd')), "has a text of the unknown kind 'definition'"),
    'required-missing': (record(('synonym', 's')), "has no text of the kind 'name'"),
    'required-blank': (record(('name', ' \n'), ('synonym', 's')), "has no text of the kind 'name'"),
    'required-unseen': (record(('name', '\u200b\ufe0f'), ('synonym', 's')), "has no text of the kind 'name'"),
    'second-of-a-single-kind': (record(NAMED, ('name', 'beta')), "has several texts of the kind 'name'"),
    'equal-second-of-a-single-kind': (record(NAMED, NAMED), "has several texts of the kind 'name'"),
    'nul-in-key': (record(key='C1\0'), 'has a key with a NUL character or a lone surrogate'),
    'surrogate-in-key': (record(key='C1\ud800'), 'has a key with a NUL character or a lone surrogate'),
    'nul-in-text': (record(NAMED, ('synonym', 'a\0b')), 'has a text with a NUL character or a lone surrogate'),
    'surrogate-in-text': (record(NAMED, ('synonym', 'a\udfff')), 'has a text with a NUL character or a lone surrogate'),
    'nul-in-value': (
        replace(record(), attributes={'status': ('ok', '\0')}),
        'has a value of an attribute with a NUL character or a lone surrogate',
    ),
    'surrogate-in-value': (
        replace(record(), attributes={'status': ('\ud800',)}),
        'has a value of an attribute with a NUL character or a lone surrogate',
    ),
    'text-instead-of-values': (
        replace(record(), attributes=cast('Any', {'status': 'live'})),
        "needs texts in a tuple, a list or a set for the attribute 'status'",
    ),
    'number-instead-of-a-value': (
        replace(record(), attributes=cast('Any', {'status': (1,)})),
        "needs texts in a tuple, a list or a set for the attribute 'status'",
    ),
    'nothing-instead-of-values': (
        replace(record(), attributes=cast('Any', {'status': None})),
        "needs texts in a tuple, a list or a set for the attribute 'status'",
    ),
    'mapping-instead-of-values': (
        replace(record(), attributes=cast('Any', {'status': {'live': False}})),
        "needs texts in a tuple, a list or a set for the attribute 'status'",
    ),
    'fields-without-a-comma': (
        replace(record(), fields=cast('Any', ('name', 'alpha'))),
        'needs pairs of a kind and a text as its fields',
    ),
    'fields-of-three': (
        replace(record(), fields=cast('Any', (('name', 'alpha', 'x'),))),
        'needs pairs of a kind and a text as its fields',
    ),
    'fields-a-text-of-two-letters': (
        replace(record(), fields=cast('Any', ('na',))),
        'needs pairs of a kind and a text as its fields',
    ),
    'fields-a-set': (
        replace(record(), fields=cast('Any', ({'name', 'alpha'},))),
        'needs pairs of a kind and a text as its fields',
    ),
    'fields-a-number-of-numpy': (
        replace(record(), fields=cast('Any', (np.array(5),))),
        'needs pairs of a kind and a text as its fields',
    ),
    'attributes-nothing': (
        replace(record(), attributes=cast('Any', None)),
        'needs a mapping of names to tuples of texts as its attributes',
    ),
    'attributes-a-list': (
        replace(record(), attributes=cast('Any', ['status'])),
        'needs a mapping of names to tuples of texts as its attributes',
    ),
    'fields-nothing': (
        replace(record(), fields=cast('Any', None)),
        'needs pairs of a kind and a text as its fields',
    ),
    'payload-nothing': (replace(record(), payload=cast('Any', None)), 'has a payload that is no dictionary'),
    'payload-a-list': (replace(record(), payload=cast('Any', [1])), 'has a payload that is no dictionary'),
    'payload-a-text': (replace(record(), payload=cast('Any', 'x')), 'has a payload that is no dictionary'),
    'source-no-text': (replace(record(), source=cast('Any', 7)), 'has a source that is no text'),
    **{
        f'attribute-{type(values).__name__}': (
            replace(record(), attributes={'status': cast('Any', values)}),
            "needs texts in a tuple, a list or a set for the attribute 'status'",
        )
        for values in WITH_KEYS
    },
    'attribute-no-text': (
        replace(record(), attributes=cast('Any', {7: ('x',)})),
        'has the attribute 7, which the profile does not have',
    ),
    'kind-no-text': (record(cast('Any', (['x' * 900], 'name'))), 'has a text of the unknown kind of the type list'),
    'text-no-text': (record(cast('Any', ('name', 1))), 'has a text that is no text'),
    'key-no-text': (record(key=cast('Any', 1)), 'has a key that is no text'),
    'payload-no-json-type': (replace(record(), payload={'a': {1, 2}}), 'has a payload that is not JSON'),
    'payload-key-no-text': (
        replace(record(), payload={'a': [({'b': 1}, {2: 'c'})]}),
        'has a payload with a key that is no text',
    ),
    'payload-not-a-number': (replace(record(), payload={'a': float('nan')}), 'has a payload that is not JSON'),
    'blank-key': (record(key=' \t'), 'has no key'),
    'empty-key': (record(key=''), 'has no key'),
}


@pytest.mark.parametrize(('given', 'reason'), REFUSED.values(), ids=REFUSED)
def test_a_record_that_cannot_be_indexed_is_refused_with_its_key_and_the_reason(
    given: SourceRecord, reason: str
) -> None:
    with pytest.raises(IndexBuildError) as refusal:
        _ = prepare(given, PROFILE)

    assert str(refusal.value) == f'Record {given.key!r} {reason}'


def test_a_record_must_name_its_source_if_there_are_several() -> None:
    with pytest.raises(IndexBuildError, match=r'names no source, and the build has several$'):
        _ = prepare(record(), TWO_SOURCES)


def test_a_record_without_an_embedded_text_is_refused() -> None:
    optional = replace(PROFILE, kinds=(replace(KINDS[NAME], required=False), *KINDS[1:]))

    with pytest.raises(IndexBuildError, match=r'has no text that is embedded$'):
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
