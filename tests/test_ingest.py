from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import traceback
from types import MappingProxyType
from typing import Any
from typing import Literal
from typing import cast

import pytest

from terminology_semantic_index.ingest import DuplicateKeyError
from terminology_semantic_index.ingest import IngestError
from terminology_semantic_index.ingest import SourcePage
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.ingest import reconcile_pages
from with_keys import WITH_KEYS

RELEASE = SourceRelease('another-vocabulary', 'bundle/26+rev:1')
FIRST = SourceRecord('item/a.1', (('alias', 'First'), ('annotation', 'Details')), payload={'rank': 7})
SECOND = SourceRecord('b:opaque', (('translation', 'Second'),))
CURSOR = 'opaque/next+1'


INCOMPLETE = '^index page was incomplete or exceeded its total; retry the build$'


def input_pages() -> dict[str | None, SourcePage]:
    return {None: SourcePage(RELEASE, (FIRST,), 2, CURSOR, 1), CURSOR: SourcePage(RELEASE, (SECOND,), 2, None, 1)}


def test_complete_opaque_pages_are_exposed_in_order() -> None:
    # PRD-P3: all pages reconcile before the caller can see the first record.
    pages = input_pages()
    requested: list[str | None] = []
    updates: list[tuple[int, int, int]] = []

    def read(cursor: str | None) -> SourcePage:
        requested.append(cursor)
        return pages[cursor]

    def progress(pages_read: int, records_read: int, total: int) -> None:
        updates.append((pages_read, records_read, total))

    with reconcile_pages(RELEASE, read, progress=progress) as records:
        assert requested == [None, CURSOR]
        assert list(records) == [FIRST, SECOND]
    assert updates == [(2, 2, 2)]


def test_the_source_and_the_attributes_of_a_record_pass_through() -> None:
    record = replace(FIRST, source='another-vocabulary', attributes={'status': ('live', 'new'), 'none': ()})
    page = SourcePage(RELEASE, (record, SECOND), 2)

    with reconcile_pages(RELEASE, lambda _cursor: page) as records:
        assert list(records) == [record, SECOND]


def test_a_record_from_another_source_prevents_exposing_any_records() -> None:
    pages = input_pages()
    pages[CURSOR] = replace(pages[CURSOR], records=(replace(SECOND, source='other-vocabulary'),))

    with pytest.raises(IngestError) as refusal, reconcile_pages(RELEASE, pages.__getitem__):
        pytest.fail('a release with a record from another source must not expose any records')
    assert refusal.value.code == 'invalid_record'


def test_release_date_is_preserved_in_the_identity_record_but_does_not_gate_pages() -> None:
    dated = replace(RELEASE, date='2026-12-01')
    pages = input_pages()
    assert (
        repr(dated)
        == "SourceRelease(source='another-vocabulary', version='bundle/26+rev:1', date='2026-12-01', retrieved_at=None)"
    )
    with reconcile_pages(dated, pages.__getitem__) as records:
        assert list(records) == [FIRST, SECOND]


def test_release_repr_keeps_the_concrete_type_name() -> None:
    class DerivedRelease(SourceRelease):
        pass

    assert repr(DerivedRelease('source', 'version')).endswith(
        ".DerivedRelease(source='source', version='version', date=None, retrieved_at=None)"
    )


@pytest.mark.parametrize('kind', ['function', 'falsey_callable', 'none', 'false'])
def test_progress_is_reported_every_tenth_page_and_at_completion(kind: str) -> None:
    total = 11
    rows = tuple(SourceRecord(str(number), ()) for number in range(total))
    updates: list[tuple[int, int, int]] = []

    def read(cursor: str | None) -> SourcePage:
        index = 0 if cursor is None else int(cursor)
        next_cursor = str(index + 1) if index + 1 < total else None
        return SourcePage(RELEASE, (rows[index],), total, next_cursor)

    def progress(pages_read: int, records_read: int, expected_total: int) -> None:
        updates.append((pages_read, records_read, expected_total))

    class FalseyProgress:
        def __bool__(self) -> bool:
            return False

        def __call__(self, pages_read: int, records_read: int, expected_total: int) -> None:
            progress(pages_read, records_read, expected_total)

    callbacks: dict[str, Callable[[int, int, int], None] | Literal[False] | None] = {
        'function': progress,
        'falsey_callable': FalseyProgress(),
        'none': None,
        'false': False,
    }
    with reconcile_pages(RELEASE, read, progress=callbacks[kind]) as records:
        assert tuple(records) == rows
    expected = [] if kind in {'none', 'false'} else [(10, 10, 11), (11, 11, 11)]
    assert updates == expected


@pytest.mark.parametrize('release', [replace(RELEASE, source=' \t'), replace(RELEASE, version='')])
def test_unpinned_read_never_requests_a_page(release: SourceRelease) -> None:
    def unexpected(_cursor: str | None) -> SourcePage:
        pytest.fail('an unpinned request must not read any pages')

    with (
        pytest.raises(IngestError, match='source and release version must be pinned') as refusal,
        reconcile_pages(release, unexpected),
    ):
        pytest.fail('an unpinned request must not expose records')
    assert refusal.value.code == 'invalid_release'


def test_a_release_of_one_record_is_complete() -> None:
    page = SourcePage(RELEASE, (FIRST,), 1)
    with reconcile_pages(RELEASE, lambda _cursor: page) as records:
        assert list(records) == [FIRST]


@pytest.mark.parametrize('total', [0, -1, True, 2.0, '2'])
def test_invalid_total_is_not_a_complete_release(total: int) -> None:
    pages = input_pages()
    pages[CURSOR] = replace(pages[CURSOR], total=total)
    with (
        pytest.raises(IngestError, match=r'^index search page has no positive integer total$') as refusal,
        reconcile_pages(RELEASE, pages.__getitem__),
    ):
        pytest.fail('an invalid total must not expose records')
    assert refusal.value.code == 'incomplete_release'


@pytest.mark.parametrize(
    ('mutate', 'error', 'code', 'message'),
    [
        (
            lambda page: replace(page, release=replace(RELEASE, source='other')),
            IngestError,
            'incomplete_release',
            '^index page source or version did not match the selected release$',
        ),
        (
            lambda page: replace(page, release=replace(RELEASE, version='bundle/26+rev:2')),
            IngestError,
            'incomplete_release',
            '^index page source or version did not match the selected release$',
        ),
        (
            lambda page: replace(page, records=(replace(SECOND, key=''),)),
            IngestError,
            'invalid_record',
            '^index page contains a missing record key$',
        ),
        (
            lambda page: replace(page, records=(FIRST,)),
            DuplicateKeyError,
            'duplicate_key',
            '^index pages contain a duplicate record key$',
        ),
        (
            lambda page: replace(page, continuation=CURSOR),
            IngestError,
            'incomplete_release',
            '^index page continuation stalled before completion$',
        ),
        (
            lambda page: replace(page, continuation='', records=(SECOND,)),
            IngestError,
            'incomplete_release',
            '^index page continuation stalled before completion$',
        ),
        (
            lambda page: replace(page, continuation='next', records=(), expected_count=None),
            IngestError,
            'incomplete_release',
            '^index page continuation stalled before completion$',
        ),
        (
            lambda page: replace(page, total=3),
            IngestError,
            'incomplete_release',
            '^index page total changed during the build; retry the build$',
        ),
        (lambda page: replace(page, continuation='extra'), IngestError, 'incomplete_release', INCOMPLETE),
        (lambda page: replace(page, records=()), IngestError, 'incomplete_release', INCOMPLETE),
        (lambda page: replace(page, records=(), expected_count=None), IngestError, 'incomplete_release', INCOMPLETE),
        (
            lambda page: replace(page, records=(SECOND, replace(SECOND, key='third')), expected_count=None),
            IngestError,
            'incomplete_release',
            INCOMPLETE,
        ),
    ],
)
def test_a_failed_final_page_exposes_no_partial_records(
    mutate: Callable[[SourcePage], SourcePage], error: type[IngestError], code: str, message: str
) -> None:
    pages = input_pages()
    pages[CURSOR] = mutate(pages[CURSOR])
    with pytest.raises(error, match=message) as rejected, reconcile_pages(RELEASE, pages.__getitem__):
        pytest.fail('a failed release must not expose partial records')
    assert type(rejected.value) is error
    assert rejected.value.code == code


@pytest.mark.parametrize('values', ['live', {'live': False}, *WITH_KEYS], ids=['text', 'mapping', 'message', 'keys'])
def test_a_text_or_a_mapping_in_place_of_the_values_of_an_attribute_is_refused(values: object) -> None:
    """A text would be split, and of a mapping only the keys would be kept."""
    attributes = cast('dict[str, tuple[str, ...]]', {'status': values})
    page = SourcePage(RELEASE, (replace(FIRST, attributes=attributes),), 1)

    with pytest.raises(IngestError, match='status') as refusal, reconcile_pages(RELEASE, lambda _: page):
        pytest.fail('the page was accepted')
    assert refusal.value.code == 'invalid_record'


def test_a_mapping_that_cannot_be_changed_is_taken_for_the_attributes() -> None:
    page = SourcePage(RELEASE, (replace(FIRST, attributes=MappingProxyType({'status': ('live',)})),), 1)

    with reconcile_pages(RELEASE, lambda _: page) as found:
        assert [dict(record.attributes) for record in found] == [{'status': ('live',)}]


def test_a_payload_with_a_key_that_is_no_text_is_refused_before_the_temporary_file_changes_it() -> None:
    page = SourcePage(RELEASE, (SourceRecord('C1', (('name', 'alpha'),), payload={'a': [{1: 'x', '1': 'y'}]}),), 1)

    with (
        pytest.raises(IngestError, match=r'C1.* key that is no text') as refusal,
        reconcile_pages(RELEASE, lambda _cursor: page),
    ):
        pass
    assert refusal.value.code == 'invalid_record'


def test_a_long_name_of_an_attribute_is_shown_in_part() -> None:
    record = SourceRecord('C1', (), attributes=cast('Any', {'n' * 5_000: 'live'}))

    with (
        pytest.raises(IngestError, match='needs texts in a tuple, a list or a set') as refusal,
        reconcile_pages(RELEASE, lambda _: SourcePage(RELEASE, (record,), 1)),
    ):
        pytest.fail('records were given')

    assert len(str(refusal.value)) < 400


@pytest.mark.parametrize(
    'values',
    [('live',), ['live'], {'live'}, frozenset({'live'}), {'live': 1}.keys()],
    ids=['tuple', 'list', 'set', 'frozenset', 'keys'],
)
def test_the_values_of_an_attribute_are_taken_as_in_a_build(values: object) -> None:
    record = SourceRecord('C1', (('name', 'alpha'),), attributes=cast('Any', {'status': values}))

    with reconcile_pages(RELEASE, lambda _: SourcePage(RELEASE, (record,), 1)) as records:
        assert [one.attributes for one in records] == [{'status': ('live',)}]


def of_record(record: object) -> object:
    return SourcePage(RELEASE, cast('Any', (record,)), 1)


ODD_PAGES: dict[str, tuple[object, str, str]] = {
    'no-page': (None, 'invalid_page', 'must return a SourcePage'),
    'records-none': (SourcePage(RELEASE, cast('Any', None), 1), 'invalid_page', 'must return a SourcePage'),
    'release-none': (SourcePage(cast('Any', None), (), 1), 'invalid_page', 'must return a SourcePage'),
    'record-none': (of_record(None), 'invalid_record', 'must be a SourceRecord'),
    'key-no-text': (of_record(SourceRecord(cast('Any', ['C1']), ())), 'invalid_record', 'key that is no text'),
    'payload-a-list': (
        of_record(SourceRecord('C1', (), payload=cast('Any', [1]))),
        'invalid_record',
        "'C1' has a payload that is no dictionary",
    ),
    'payload-none': (
        of_record(SourceRecord('C1', (), payload=cast('Any', None))),
        'invalid_record',
        "'C1' has a payload that is no dictionary",
    ),
    'source-no-text': (
        of_record(SourceRecord('C1', (), source=cast('Any', 5))),
        'invalid_record',
        "'C1' has a source that is no text",
    ),
    'attribute-no-text': (
        of_record(SourceRecord('C1', (), attributes=cast('Any', {5: ('a',)}))),
        'invalid_record',
        "'C1' has an attribute whose name is no text",
    ),
    'attributes-none': (
        of_record(SourceRecord('C1', (), attributes=cast('Any', None))),
        'invalid_record',
        "'C1' needs a mapping",
    ),
    'value-no-text': (
        of_record(SourceRecord('C1', (), attributes=cast('Any', {'status': (1,)}))),
        'invalid_record',
        "the attribute 'status' of a record",
    ),
    'fields-none': (of_record(SourceRecord('C1', cast('Any', None))), 'invalid_record', "'C1' needs pairs"),
    'field-of-three': (
        of_record(SourceRecord('C1', cast('Any', (('name', 'a', 'b'),)))),
        'invalid_record',
        "'C1' needs pairs",
    ),
    'field-a-set': (
        of_record(SourceRecord('C1', cast('Any', ({'name', 'alpha'},)))),
        'invalid_record',
        "'C1' needs pairs",
    ),
    'field-a-text': (of_record(SourceRecord('C1', cast('Any', ('ab',)))), 'invalid_record', "'C1' needs pairs"),
    'field-a-dictionary': (
        of_record(SourceRecord('C1', cast('Any', ({'kind': 'name', 'text': 'alpha'},)))),
        'invalid_record',
        "'C1' needs pairs",
    ),
    'text-no-text': (
        of_record(SourceRecord('C1', cast('Any', (('name', {1}),)))),
        'invalid_record',
        "'C1' needs pairs",
    ),
}


@pytest.mark.parametrize(('page', 'code', 'told'), ODD_PAGES.values(), ids=ODD_PAGES)
def test_a_page_with_something_of_another_type_is_refused_by_name(page: object, code: str, told: str) -> None:
    with pytest.raises(IngestError, match=told) as refusal, reconcile_pages(RELEASE, lambda _: cast('Any', page)):
        pytest.fail('records were given')

    assert refusal.value.code == code


def test_records_that_are_only_read_by_their_number_are_taken() -> None:
    """Such as a page that a client reads from its source one record after the other."""

    class Lazy:
        def __len__(self) -> int:
            return 2

        def __getitem__(self, at: int) -> SourceRecord:
            return (SourceRecord('C1', (('name', 'a'),)), SourceRecord('C2', (['name', 'b'],)))[at]  # pyright: ignore[reportArgumentType]

    with reconcile_pages(RELEASE, lambda _: SourcePage(RELEASE, cast('Any', Lazy()), 2)) as records:
        assert [(one.key, one.fields) for one in records] == [('C1', (('name', 'a'),)), ('C2', (('name', 'b'),))]


def test_a_release_of_another_type_is_refused() -> None:
    with (
        pytest.raises(IngestError, match='must be a SourceRelease') as refusal,
        reconcile_pages(cast('Any', None), lambda _: pytest.fail('was read')),
    ):
        pytest.fail('records were given')

    assert refusal.value.code == 'invalid_release'


def test_a_payload_that_is_no_json_is_refused_without_its_content() -> None:
    page = SourcePage(RELEASE, (SourceRecord('C1', (), {'the content': {1}}),), 1)

    with pytest.raises(IngestError, match=r'C1.* not JSON') as refusal, reconcile_pages(RELEASE, lambda _cursor: page):
        pytest.fail('records were given')

    assert refusal.value.code == 'invalid_record'
    assert 'the content' not in ''.join(traceback.format_exception(refusal.value))


def test_a_payload_that_is_nested_too_deeply_for_the_temporary_file_is_refused() -> None:
    payload: dict[str, object] = {}
    for _ in range(100_000):
        payload = {'inner': payload}
    page = SourcePage(RELEASE, (SourceRecord('C1', (), payload),), 1)

    with (
        pytest.raises(IngestError, match=r'C1.* nested too deeply') as refusal,
        reconcile_pages(RELEASE, lambda _cursor: page),
    ):
        pytest.fail('records were given')
    assert refusal.value.code == 'invalid_record'


@pytest.mark.parametrize('name', [1, True, None, 1.5], ids=repr)
def test_the_name_of_an_attribute_that_is_no_text_is_refused(name: object) -> None:
    one = SourceRecord('C1', (('name', 'a'),), attributes=cast('Any', {name: ('x',), '1': ('y',)}))

    with (
        pytest.raises(IngestError, match=r'C1.*attribute.*no text') as refusal,
        reconcile_pages(RELEASE, lambda _: SourcePage(RELEASE, (one,), 1)),
    ):
        pytest.fail('records were given')
    assert refusal.value.code == 'invalid_record'


@pytest.mark.parametrize(('source', 'version'), [('s', 1), ('s', None), (2, '1')])
def test_a_release_with_another_type_in_its_name_is_refused(source: object, version: object) -> None:
    release = SourceRelease(cast('Any', source), cast('Any', version))

    with (
        pytest.raises(IngestError, match=r'source and version.*texts') as refusal,
        reconcile_pages(release, lambda _: pytest.fail('was read')),
    ):
        pytest.fail('records were given')
    assert refusal.value.code == 'invalid_release'


@pytest.mark.parametrize('page', ['uncountable', 'cursor'])
def test_a_page_that_cannot_be_counted_or_continued_is_refused(page: str) -> None:
    one = SourceRecord('C1', (('name', 'a'),))
    pages = {
        'uncountable': SourcePage(RELEASE, cast('Any', iter([one])), 1, expected_count=1),
        'cursor': SourcePage(RELEASE, (one,), 2, continuation=cast('Any', ['next'])),
    }

    with (
        pytest.raises(IngestError, match='read_page must return') as refusal,
        reconcile_pages(RELEASE, lambda _: pages[page]),
    ):
        pytest.fail('records were given')
    assert refusal.value.code == 'invalid_page'


def test_records_that_can_be_read_only_once_are_taken_if_nobody_counts_them() -> None:
    one = SourceRecord('C1', (('name', 'a'),))

    with reconcile_pages(RELEASE, lambda _: SourcePage(RELEASE, cast('Any', iter([one])), 1)) as found:
        assert [each.key for each in found] == ['C1']


def test_an_empty_iterator_page_cannot_advance_a_continuation() -> None:
    next_cursor = 'opaque/next+2'
    pages: dict[str | None, SourcePage] = {
        None: SourcePage(RELEASE, (FIRST,), 2, CURSOR),
        CURSOR: SourcePage(RELEASE, cast('Any', iter(())), 2, next_cursor),
        next_cursor: SourcePage(RELEASE, (SECOND,), 2),
    }
    requested: list[str | None] = []

    def read(cursor: str | None) -> SourcePage:
        requested.append(cursor)
        return pages[cursor]

    with (
        pytest.raises(IngestError, match=r'^index page continuation stalled before completion$') as refusal,
        reconcile_pages(RELEASE, read),
    ):
        pytest.fail(f'an empty continuing page exposed records after requesting {requested!r}')
    assert refusal.value.code == 'incomplete_release'
    assert requested == [None, CURSOR]


def test_a_nonempty_iterator_page_can_advance_a_continuation() -> None:
    pages = input_pages()
    pages[None] = SourcePage(RELEASE, cast('Any', iter([FIRST])), 2, CURSOR)

    with reconcile_pages(RELEASE, pages.__getitem__) as records:
        assert list(records) == [FIRST, SECOND]
