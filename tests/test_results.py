"""Results as JSON, for a service that sends them and a client that reads them."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import json
import sys
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import pytest

from index_subject import SOURCE
from index_subject import Limited
from index_subject import admit
from index_subject import built
from index_subject import opened
from index_subject import record
from index_subject import served
from memory_store import Database
from memory_store import MemoryStore
from terminology_semantic_index import decoding
from terminology_semantic_index.catalog import Manifest
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.results import Hit
from terminology_semantic_index.results import Page
from terminology_semantic_index.results import Readiness
from terminology_semantic_index.results import Record
from terminology_semantic_index.results import RecordSnapshot

if TYPE_CHECKING:
    from terminology_semantic_index.engine import SemanticIndex

type Answer = Hit | Manifest | Page | Readiness | Record | RecordSnapshot

ANSWERS: dict[str, Callable[[SemanticIndex], Answer]] = {
    'manifest': lambda index: index.verify_active().manifest,
    'readiness': lambda index: index.verify_active(),
    'record': lambda index: index.get_record_snapshot('C1'),
    'the-record': lambda index: _one(index.get_record_snapshot('C1').record),
    'hit': lambda index: index.search_page('alpha').hits[0],
    'no-record': lambda index: index.get_record_snapshot('C9'),
    'page': lambda index: index.search_page('alpha'),
    'empty-page': lambda index: index.search_page(' ', mode='lexical'),
    'manifest-with-shortened-texts': lambda _: shortened_manifest(),
}


def shortened_manifest() -> Manifest:
    index = opened(MemoryStore(Database('m')), Limited(4, '4 characters'))
    manifest = served(index, [record('C1', 'alpha', 'beta')])
    assert manifest.shortened is not None
    return manifest


def _one(record: Record | None) -> Record:
    assert record is not None
    return record


def small_index() -> SemanticIndex:
    index = opened(MemoryStore(Database('m'), window=20))
    _ = served(index, [record('C1', 'alpha', 'beta'), record('C2', 'gamma')])
    return index


@pytest.mark.parametrize('ask', ANSWERS.values(), ids=ANSWERS)
def test_an_answer_that_was_sent_as_json_is_equal_when_it_is_read(ask: Callable[[SemanticIndex], Answer]) -> None:
    answer = ask(small_index())

    sent = json.dumps(answer.to_dict())

    assert type(answer).from_dict(json.loads(sent)) == answer
    assert answer.to_dict() == json.loads(sent)


def _with_news(value: object, *own: str) -> object:
    """The same document as a later version could send it, with one more field in every object of the package.

    The keys of a payload, of the policies and of the counted kinds are those of the caller; ``own`` is the name of the
    object that holds this one.
    """
    if isinstance(value, list):
        return [_with_news(part, *own) for part in value]
    if not isinstance(value, dict):
        return value
    newer = {
        key: part if key in {'payload', 'texts'} or (key == 'kinds' and 'shortened' in own) else _with_news(part, key)
        for key, part in value.items()
    }
    return newer if 'policies' in own else newer | {'added-later': 1}


@pytest.mark.parametrize('ask', ANSWERS.values(), ids=ANSWERS)
def test_a_client_ignores_the_fields_that_a_later_version_adds(ask: Callable[[SemanticIndex], Answer]) -> None:
    answer = ask(small_index())
    newer: Any = _with_news(answer.to_dict())
    if not isinstance(answer, Hit | Record):
        manifest = newer if isinstance(answer, Manifest) else newer['manifest']
        assert manifest['profile']['policies'][SOURCE]['added-later'] == 1

    assert type(answer).from_dict(newer) == answer


@pytest.mark.parametrize('name', ['manifest', 'page', 'no-record', 'readiness'])
def test_a_document_of_a_candidate_is_read_as_one_that_names_no_rule_for_words(name: str) -> None:
    answer = ANSWERS[name](small_index())
    sent: Any = answer.to_dict()
    manifest = sent if name == 'manifest' else sent['manifest']
    _ = manifest.pop('words', None)

    read: Any = type(answer).from_dict(sent).to_dict()

    assert (read if name == 'manifest' else read['manifest']).get('words', 'no key') is None
    manifest['words'] = None
    assert read == sent


def _with_payload(hit: dict[str, Any], value: object) -> dict[str, Any]:
    return hit | {'record': hit['record'] | {'payload': {'value': value}}}


WRONG: dict[str, Callable[[dict[str, Any]], object]] = {
    'nested-too-deeply': lambda _: json.loads('[' * 5000 + ']' * 5000),
    'no-object': lambda _: ['SENTINEL'],
    'field-missing': lambda sent: {key: part for key, part in sent.items() if key != 'total'},
    'wrong-type': lambda sent: sent | {'total': 'SENTINEL'},
    'wrong-hit': lambda sent: sent | {'hits': [{'record': 'SENTINEL'}]},
    'wrong-score': lambda sent: sent | {'hits': [sent['hits'][0] | {'score': 'SENTINEL'}]},
    'endless-score': lambda sent: sent | {'hits': [sent['hits'][0] | {'score': float('inf')}]},
    'huge-score': lambda sent: sent | {'hits': [sent['hits'][0] | {'score': 10**400}]},
    'payload-with-nan': lambda sent: sent | {'hits': [_with_payload(sent['hits'][0], float('nan'))]},
    'payload-that-is-no-json': lambda sent: sent | {'hits': [_with_payload(sent['hits'][0], {'SENTINEL'})]},
    'wrong-manifest': lambda sent: sent | {'manifest': sent['manifest'] | {'kind': 'SENTINEL'}},
}


@pytest.mark.parametrize('change', WRONG.values(), ids=WRONG)
def test_a_document_that_is_no_page_is_refused_without_its_text(change: Callable[[dict[str, Any]], object]) -> None:
    sent = small_index().search_page('alpha').to_dict()

    with pytest.raises(IndexCompatibilityError, match=r'^The document is not a Page of this version$') as refused:
        _ = Page.from_dict(change(sent))

    assert refused.value.code == 'unreadable_answer'
    assert refused.value.__cause__ is None and refused.value.__context__ is None


@pytest.mark.parametrize(
    ('sent_modes', 'read'),
    [
        (['SENTINEL', 'lexical', 'vector'], ('lexical', 'vector')),
        (['lexical', 'SENTINEL', 'hybrid'], ('lexical', 'hybrid')),
        (['SENTINEL'], ()),
    ],
    ids=['at-the-start', 'in-the-middle', 'alone'],
)
def test_a_client_leaves_out_a_mode_that_a_later_service_has(sent_modes: list[str], read: tuple[str, ...]) -> None:
    answer = small_index().verify_active()

    received = Readiness.from_dict(answer.to_dict() | {'modes': sent_modes})

    assert (received.modes, received.manifest) == (read, answer.manifest)


UNREADABLE: dict[str, Callable[[dict[str, Any]], dict[str, object]]] = {
    'a-number-as-a-mode': lambda _: {'modes': ['lexical', 1]},
    'none-as-a-mode': lambda _: {'modes': [None]},
    'a-list-as-a-mode': lambda _: {'modes': [['lexical']]},
    'an-object-as-a-mode': lambda _: {'modes': [{}]},
    'a-text-for-the-list': lambda _: {'modes': 'lexical'},
    'unknown-kind-of-manifest': lambda sent: {'manifest': sent['manifest'] | {'kind': 'SENTINEL'}},
}


@pytest.mark.parametrize('change', UNREADABLE.values(), ids=UNREADABLE)
def test_a_readiness_with_anything_else_unknown_or_wrong_is_refused(
    change: Callable[[dict[str, Any]], dict[str, object]],
) -> None:
    sent = small_index().verify_active().to_dict()

    with pytest.raises(IndexCompatibilityError, match='Readiness'):
        _ = Readiness.from_dict(sent | change(sent))


@pytest.mark.parametrize(
    'answer', [Hit, Manifest, Page, Readiness, Record, RecordSnapshot], ids=lambda answer: answer.__name__
)
def test_the_refusal_names_the_answer_that_was_expected(answer: type[Answer]) -> None:
    with pytest.raises(IndexCompatibilityError, match=rf'is not a {answer.__name__} of this version$'):
        _ = answer.from_dict({})


def test_an_activation_and_the_list_of_builds_are_plain_data_too() -> None:
    database = Database('m')
    index = opened(MemoryStore(database))
    build_id = built(index, [record('C1', 'alpha')], kind='production').build_id
    admit(database, build_id)

    activation = index.activate(build_id).to_dict()
    listed = index.list_builds()[0].to_dict()

    assert activation == {'manifest': index.verify_active().manifest.to_dict(), 'pending': []}
    assert json.loads(json.dumps(listed)) == listed
    assert (listed['state'], listed['active'], listed['admitted']) == ('complete', True, True)
    reports: Any = listed['reports']
    assert [report['passed'] for report in reports.values()] == [True]


def test_the_largest_number_is_still_a_score() -> None:
    sent: Any = small_index().search_page('alpha').hits[0].to_dict()

    assert Hit.from_dict(sent | {'score': sys.float_info.max}).score == sys.float_info.max


def test_lists_that_hold_each_other_twice_are_refused_before_they_are_written_out() -> None:
    """Thirty of them would be a text of gigabytes. JSON never gives such a value, but code can."""
    twice: list[object] = []
    for _ in range(30):
        twice = [twice, twice]

    with pytest.raises(IndexCompatibilityError) as refused:
        _ = Page.from_dict({'hits': twice})

    assert refused.value.code == 'unreadable_answer'


def test_a_large_payload_is_read_back() -> None:
    sent = small_index().get_record_snapshot('C1').to_dict()
    cast('dict[str, Any]', sent['record'])['payload'] = {'numbers': [0] * 1_100_000}

    read = RecordSnapshot.from_dict(sent)

    assert read.record is not None
    assert len(cast('list[int]', read.record.payload['numbers'])) == 1_100_000


@pytest.mark.parametrize('place', ['text', 'key'])
def test_a_long_text_that_is_there_very_often_is_refused(place: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each time is a copy in the text that is written out."""
    long = 'x' * 1_000_000
    many: list[object] = [long] * 300 if place == 'text' else [{long: 1} for _ in range(300)]
    monkeypatch.setattr(json, 'dumps', lambda *_, **__: pytest.fail('it was written out'))

    with pytest.raises(IndexCompatibilityError) as refused:
        _ = Page.from_dict({'hits': many})

    assert refused.value.code == 'unreadable_answer'


def test_an_answer_counts_as_large_as_it_is_and_what_it_holds_twice_counts_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no room beside what the objects hold: an answer from JSON always passes, and one object more does not."""
    monkeypatch.setattr(decoding, '_MOST_CHARACTERS', 0)
    monkeypatch.setattr(decoding, '_MOST_TIMES', 1)
    long = {'long': 'x' * 5_000, 'x' * 2_000: ['y' * 1_000, 'z' * 1_001, 1, None, [], {}]}
    index = opened(MemoryStore(Database('m')))
    _ = served(index, [replace(record('C1', 'alpha'), payload=long), record('C2', 'alpha')])
    sent = json.loads(json.dumps(index.search_page('alpha').to_dict()))

    assert Page.from_dict(sent).to_dict() == sent
    for twice in (sent['hits'][0], sent['hits'][0]['record']['payload']['long']):
        with pytest.raises(IndexCompatibilityError):
            _ = Page.from_dict(sent | {'news': [twice, twice]})


def test_hits_can_share_one_object_and_a_list_that_holds_itself_is_refused() -> None:
    sent = small_index().search_page('alpha').to_dict()
    (hit, *_) = cast('list[object]', sent['hits'])
    many = Page.from_dict(sent | {'hits': [hit] * 5_000})
    assert len(many.hits) == 5_000

    itself: list[object] = []
    itself.append(itself)
    with pytest.raises(IndexCompatibilityError):
        _ = Page.from_dict(sent | {'hits': itself})
