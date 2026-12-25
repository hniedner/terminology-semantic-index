"""What the OpenSearch store sends and how it takes the answers, on a server that is only pretended.

For what a real server does not do on demand: an old version, a missing plugin, a full queue, a proxy that answers with
a page. ``test_opensearch_store`` holds everything that a real server can show.

The pretended server answers by the kind of a path. It keeps indexes and documents, and it knows nothing about
searches: each one finds nothing.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from dataclasses import field
from enum import Enum
import gc
import itertools
import json
import math
import re
import sys
import time
import traceback
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from urllib.parse import parse_qs
from urllib.parse import unquote
from urllib.parse import urlsplit
import uuid
import weakref

import pytest

from store_contract import ALIGNED
from store_contract import BUILD
from store_contract import EVERY
from store_contract import OTHER_BUILD
from store_contract import READS
from store_contract import SAMPLE
from store_contract import cell
from store_contract import layout
from store_contract import pack
from store_contract import record
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import SemanticIndexError
from terminology_semantic_index.errors import StoreTimeoutError
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import CatalogConflictError
from terminology_semantic_index.store import FieldRow
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.store import RecordRow
from terminology_semantic_index.store import StoredCatalog

if TYPE_CHECKING:
    from terminology_semantic_index.embeddings import Similarity

type Answer = tuple[int, bytes]

MOST_BYTES = 5 * 1024 * 1024
OPENSEARCH = {'distribution': 'opensearch', 'number': '2.19.0'}


def answer(status: int, body: object) -> Answer:
    return status, json.dumps(body).encode()


def failure(status: int, kind: str, reason: str = 'as the server says') -> Answer:
    error = {'type': kind, 'reason': reason}
    return answer(status, {'error': {'root_cause': [error], **error}, 'status': status})


def forbidden_script() -> Answer:
    """As 2.19.7 and 3.10.0 answer a search with an inline script that they forbid."""
    cause = {'type': 'query_shard_exception', 'reason': 'failed to create query: cannot execute [inline] scripts'}
    error = {'type': 'search_phase_execution_exception', 'reason': 'all shards failed', 'root_cause': [cause]}
    return answer(400, {'error': error, 'status': 400})


SHARDS = {'total': 1, 'successful': 1, 'skipped': 0, 'failed': 0}
NOTHING_FOUND = {'took': 1, 'timed_out': False, '_shards': SHARDS, 'hits': {'total': {'value': 0}, 'hits': []}}
DONE = {'acknowledged': True, 'shards_acknowledged': True, '_shards': SHARDS}


def flat(settings: dict[str, Any], start: str = '') -> dict[str, Any]:
    found: dict[str, Any] = {}
    for name, value in settings.items():
        if isinstance(value, dict):
            found |= flat(value, f'{start}{name}.')
        else:
            found[f'{start}{name}'] = value
    return {name if name.startswith('index.') else f'index.{name}': value for name, value in found.items()}


def nested(settings: dict[str, Any]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for name, value in settings.items():
        *path, last = name.split('.')
        place = found
        for part in path:
            place = place.setdefault(part, {})
        place[last] = value
    return found


def none_counted(asked: dict[str, Any]) -> dict[str, Any]:
    """The answer to aggregations over no document."""
    return {name: {'doc_count': 0, 'value': 0.0} | none_counted(one.get('aggs', {})) for name, one in asked.items()}


@dataclass
class Pretended:
    """A server with what a test says it can do.

    ``replication`` is what an index ends up with whatever its creation asks for. ``refuse`` gets the id of each item of
    a bulk request and its position, and gives its status and the type of its error to refuse it.
    """

    version: dict[str, str] = field(default_factory=lambda: dict(OPENSEARCH))
    knn: bool = True
    # Without the plugin, a server may refuse the setting before it sees the type.
    knn_setting: bool = True
    scripts: bool = True
    replication: str | None = None
    refuse: Callable[[str, int], tuple[int, str] | None] = lambda _id, _at: None
    sent: list[tuple[str, str, bytes | None]] = field(default_factory=list[tuple[str, str, bytes | None]])
    indexes: dict[str, dict[str, Any]] = field(default_factory=dict[str, dict[str, Any]])
    aliases: dict[str, str] = field(default_factory=dict[str, str])
    documents: dict[tuple[str, str], tuple[int, Any]] = field(default_factory=dict[tuple[str, str], tuple[int, Any]])
    requests: itertools.count[int] = field(default_factory=itertools.count)

    def send(self, method: str, path: str, body: bytes | None) -> Answer:
        self.sent.append((method, path, body))
        assert next(self.requests) < 1000, 'the store does not stop asking'
        parts = urlsplit(path)
        names = [unquote(one) for one in parts.path.split('/') if one]
        query = {name: values[0] for name, values in parse_qs(parts.query).items()}
        if not self.scripts and b'"script"' in (body or b''):
            return forbidden_script()
        if not names:
            return answer(200, {'name': 'node', 'version': self.version})
        if names[-1] == '_bulk':
            return self._bulk(names[:-1], body or b'')
        if names[0].startswith('_'):
            return self._cluster(names, body)
        return self._index(method, self.aliases.get(names[0], names[0]), names[1:], query, body)

    def _cluster(self, names: list[str], body: bytes | None) -> Answer:
        if names[0] == '_msearch':
            return answer(200, {'responses': [NOTHING_FOUND] * (len((body or b'').splitlines()) // 2)})
        if names[0] == '_aliases':
            for action in json.loads(body or b'{}')['actions']:
                if 'add' in action:
                    self.aliases[action['add']['alias']] = action['add']['index']
        return answer(200, DONE)

    def _index(self, method: str, name: str, rest: list[str], query: dict[str, str], body: bytes | None) -> Answer:
        if not rest and method == 'PUT':
            return self._create(name, json.loads(body or b'{}'))
        if name not in self.indexes:
            return failure(404, 'index_not_found_exception', f'no such index [{name}]')
        if not rest:
            return self._whole(method, name, query)
        return self._part(method, name, rest, query, body)

    def _part(self, method: str, name: str, rest: list[str], query: dict[str, str], body: bytes | None) -> Answer:
        if rest[0] in ('_doc', '_create'):
            return self._document(method, name, rest, query, body)
        if rest[0] in ('_settings', '_mapping') and method == 'GET':
            return self._whole(method, name, query)
        if rest[0] == '_alias' and method == 'PUT':
            self.aliases[rest[1]] = name
        if rest[0] == '_stats':
            return self._stats(name)
        return self._searched(rest, body)

    def _stats(self, name: str) -> Answer:
        last = max((number for (index, _), (number, _) in self.documents.items() if index == name), default=-1)
        shards = {'0': [{'seq_no': {'max_seq_no': last}}]}
        return answer(200, {**DONE, '_shards': SHARDS, 'indices': {name: {'shards': shards}}})

    def _searched(self, rest: list[str], body: bytes | None) -> Answer:
        if rest[0] == '_search':
            return answer(
                200, NOTHING_FOUND | {'aggregations': none_counted(json.loads(body or b'{}').get('aggs', {}))}
            )
        if rest[0] == '_mget':
            return answer(200, {'docs': [{'_id': one, 'found': False} for one in json.loads(body or b'{}')['ids']]})
        if rest[0] == '_msearch':
            return self._cluster(rest, body)
        if rest[0] == '_count':
            return answer(200, {'count': 0, '_shards': SHARDS})
        return answer(200, DONE)

    def _create(self, name: str, body: dict[str, Any]) -> Answer:
        if name in self.indexes:
            return failure(400, 'resource_already_exists_exception')
        if not self.knn_setting and 'index.knn' in flat(body.get('settings', {})):
            return failure(400, 'illegal_argument_exception', 'unknown setting [index.knn]')
        if not self.knn and 'knn_vector' in json.dumps(body):
            return failure(400, 'mapper_parsing_exception', 'No handler for type [knn_vector] declared on field [v]')
        self.indexes[name] = body
        self.aliases |= dict.fromkeys(body.get('aliases', {}), name)
        return answer(200, {**DONE, 'index': name})

    def _whole(self, method: str, name: str, query: dict[str, str]) -> Answer:
        if method == 'DELETE':
            del self.indexes[name]
            return answer(200, DONE)
        settings = {'index.number_of_shards': '1', 'index.replication.type': 'DOCUMENT'}
        settings |= {key: str(value) for key, value in flat(self.indexes[name].get('settings', {})).items()}
        if self.replication is not None:
            settings['index.replication.type'] = self.replication
        shown = settings if query.get('flat_settings') == 'true' else nested(settings)
        mappings = self.indexes[name].get('mappings', {})
        return answer(200, {name: {'settings': shown, 'mappings': mappings, 'aliases': {}}})

    def _document(self, method: str, name: str, rest: list[str], query: dict[str, str], body: bytes | None) -> Answer:
        number = rest[1] if len(rest) > 1 else uuid.uuid4().hex
        held = self.documents.get((name, number))
        if method in ('GET', 'HEAD'):
            if held is None:
                return answer(404, {'_index': name, '_id': number, 'found': False})
            found = {'_index': name, '_id': number, 'found': True, '_seq_no': held[0], '_primary_term': 1}
            return answer(200, {**found, '_source': held[1]})
        creates = rest[0] == '_create' or query.get('op_type') == 'create'
        stale = 'if_seq_no' in query and (held is None or int(query['if_seq_no']) != held[0])
        if (creates and held is not None) or stale:
            return failure(409, 'version_conflict_engine_exception')
        sequence = 0 if held is None else held[0] + 1
        self.documents[name, number] = sequence, json.loads(body or b'{}')
        written = {'_index': name, '_id': number, '_seq_no': sequence, '_primary_term': 1, '_shards': SHARDS}
        return answer(201, {**written, 'result': 'created'})

    def _bulk(self, names: list[str], body: bytes) -> Answer:
        items: list[dict[str, Any]] = []
        for at, (action, _source) in enumerate(actions(body)):
            [(operation, meta)] = action.items()
            item = {'_index': meta.get('_index', names[0] if names else ''), '_id': meta.get('_id', str(at))}
            refused = self.refuse(item['_id'], at)
            if refused is None:
                items.append({operation: {**item, 'status': 201, 'result': 'created', '_shards': SHARDS}})
            else:
                error = {'type': refused[1], 'reason': 'failed on the text zebra of the document'}
                items.append({operation: {**item, 'status': refused[0], 'error': error}})
        errors = any('error' in one for item in items for one in item.values())
        return answer(200, {'took': 1, 'errors': errors, 'items': items})

    def bulks(self) -> list[bytes]:
        return [body or b'' for _, path, body in self.sent if urlsplit(path).path.endswith('_bulk')]


def actions(body: bytes) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """The pairs of action and document of a bulk request. The store only creates."""
    lines = [json.loads(line) for line in body.splitlines()]
    assert body.endswith(b'\n') and len(lines) % 2 == 0, 'not the form of a bulk request'
    return list(zip(lines[::2], lines[1::2], strict=True))


def ids(body: bytes) -> list[str]:
    return [next(iter(action.values()))['_id'] for action, _ in actions(body)]


def store_on(pretended: Pretended) -> OpenSearchStore:
    return OpenSearchStore(pretended.send, 'terms')


def prepared(pretended: Pretended) -> OpenSearchStore:
    """A store with a collection and an empty build."""
    store = store_on(pretended)
    _ = store.replace_catalog('{}', None)
    store.create(BUILD, layout())
    pretended.sent.clear()
    return store


@pytest.fixture
def naps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """No test waits. The list holds how long the store would have waited."""
    waited: list[float] = []
    monkeypatch.setattr(time, 'sleep', waited.append)
    return waited


def shown(error: BaseException) -> str:
    """Everything that a log would show of the error."""
    return ''.join(traceback.format_exception(error)) + repr(error)


# Names, window and ranking.


@pytest.mark.parametrize(
    'prefix', ['', 'Upper', '1st', '-a', '_a', 'a b', 'a.b', 'a*', 'a?', 'a/b', 'a,b', 'é', 'a\n', 'x' * 64]
)
def test_a_prefix_that_needs_care_is_refused(prefix: str) -> None:
    pretended = Pretended()

    with pytest.raises(ValueError, match='prefix'):
        _ = OpenSearchStore(pretended.send, prefix)

    assert pretended.sent == []


def test_a_prefix_can_be_a_member_of_an_enum() -> None:
    class Name(str, Enum):  # noqa: UP042 - ``StrEnum`` shows its value
        TERMS = 'terms'

    assert OpenSearchStore(Pretended().send, Name.TERMS).location == OpenSearchStore(Pretended().send, 'terms').location


@pytest.mark.parametrize('prefix', ['a', 'x' * 63, 'terms-2_b'])
def test_an_ordinary_prefix_is_accepted(prefix: str) -> None:
    assert OpenSearchStore(Pretended().send, prefix).window == 1000


@pytest.mark.parametrize('build', ['*', '_all', '0*', '../other', 'A' * 32, '0' * 33])
@pytest.mark.parametrize('name', ['create', 'write', 'finish', 'compact', 'remove', *READS])
def test_a_text_that_is_no_build_id_never_becomes_part_of_a_request(name: str, build: str) -> None:
    pretended = Pretended()
    store = store_on(pretended)
    calls: dict[str, Callable[[], object]] = {
        'create': lambda: store.create(build, layout()),
        'write': lambda: store.write(build, SAMPLE),
        'finish': lambda: store.finish(build),
        'compact': lambda: store.compact(build),
        'remove': lambda: store.remove(build),
        **{read: lambda call=call: call(store, build) for read, (call, _) in READS.items()},
    }

    with pytest.raises((ValueError, SemanticIndexError)):
        _ = calls[name]()

    assert pretended.sent == []


def ranking_of(number: str) -> str:
    return store_on(Pretended(version={**OPENSEARCH, 'number': number})).ranking


def test_the_ranking_holds_the_window_and_only_the_major_version_of_the_server() -> None:
    assert ranking_of('2.19.0') == ranking_of('2.25.7')
    assert ranking_of('2.19.0') != ranking_of('3.10.1')
    assert '1000' in ranking_of('2.19.0')


# A server that cannot hold a collection.


@pytest.mark.parametrize('number', ['2.19.0', '2.19.9', '3.0.0-SNAPSHOT', '10.0.0'])
def test_a_collection_is_created_on_a_server_that_can_hold_it(number: str) -> None:
    store = store_on(Pretended(version={**OPENSEARCH, 'number': number}))
    assert store.read_catalog() is None

    version = store.replace_catalog('first', None)

    assert store.read_catalog() == StoredCatalog(version, 'first')
    assert store.catalog_version() == version


UNFIT: dict[str, tuple[dict[str, Any], str]] = {
    'another-server': ({'version': {'number': '8.15.0'}}, 'OpenSearch'),
    'compatibility-mode': (
        {'version': {'number': '7.10.2'}},
        r'OpenSearch.*\(compatibility\.override_main_response_version\)',
    ),
    'below-2.19': ({'version': {**OPENSEARCH, 'number': '2.18.0'}}, r'2\.19'),
    'below-2.19-by-number': ({'version': {**OPENSEARCH, 'number': '2.2.1'}}, r'2\.19'),
    'no-knn-plugin': ({'knn': False}, '(?i)k-?nn'),
    'no-knn-plugin-unknown-setting': ({'knn': False, 'knn_setting': False}, '(?i)k-?nn'),
    'no-inline-scripts': ({'scripts': False}, '(?i)script'),
    'segment-replication': ({'replication': 'SEGMENT'}, '(?i)segment'),
}


def begin(store: OpenSearchStore, build: str = BUILD) -> None:
    """What the engine does before it stores the first record. An earlier attempt may have left a catalog."""
    if store.catalog_version() is None:
        _ = store.replace_catalog('first', None)
    store.create(build, layout())


@pytest.mark.parametrize('unfit', UNFIT)
def test_a_server_that_cannot_hold_an_index_is_refused_with_the_reason(unfit: str) -> None:
    server, reason = UNFIT[unfit]

    with pytest.raises(IndexCapabilityError, match=reason):
        begin(store_on(Pretended(**server)))


@pytest.mark.parametrize('arrives', [True, False], ids=['answer-lost', 'request-lost'])
@pytest.mark.parametrize('unfit', UNFIT)
def test_a_first_attempt_that_was_cut_off_does_not_hide_that_a_server_is_unfit(unfit: str, arrives: bool) -> None:
    """At each request in turn."""
    server, reason = UNFIT[unfit]
    for number in itertools.count():
        pretended = Pretended(**server)
        store, lost = lost_at(pretended, number, arrives=arrives)
        with pytest.raises((IndexStorageError, IndexCapabilityError)):
            begin(store)

        with pytest.raises(IndexCapabilityError, match=reason):
            begin(store_on(pretended), OTHER_BUILD)

        if not lost:
            break


def test_a_server_that_refuses_expensive_queries_is_told_by_the_name_of_the_setting() -> None:
    """As 2.19.0 and 3.10.1 answer with ``search.allow_expensive_queries: false``."""
    pretended = Pretended()

    def send(method: str, path: str, body: bytes | None) -> Answer:
        return failure(400, 'exception') if b'"script"' in (body or b'') else pretended.send(method, path, body)

    with pytest.raises(IndexCapabilityError, match='allow_expensive_queries'):
        begin(OpenSearchStore(send, 'terms'))


@pytest.mark.parametrize('status', [429, 500, 503])
def test_a_server_with_a_passing_fault_is_not_called_unfit(status: int) -> None:
    pretended = Pretended()

    def send(method: str, path: str, body: bytes | None) -> Answer:
        fault = failure(status, 'some_exception')
        return fault if b'"script"' in (body or b'') else pretended.send(method, path, body)

    with pytest.raises(IndexStorageError, match=f'{status} some_exception'):
        begin(OpenSearchStore(send, 'terms'))


# What an operator switches off after a build.

SWITCHED_OFF: dict[str, Answer] = {
    'inline-scripts': forbidden_script(),
    # As 2.19.0 and 3.10.1 answer with ``search.allow_expensive_queries: false``.
    'expensive-queries': failure(400, 'exception'),
}


def scripts_answered_by(result: Answer) -> tuple[OpenSearchStore, list[bool]]:
    """A build that was made where scripts work, and a switch after which a search with one gets ``result``."""
    pretended, switched = Pretended(), [False]
    _ = prepared(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if switched[0] and b'"script"' in (body or b''):
            return result
        return pretended.send(method, path, body)

    return OpenSearchStore(send, 'terms'), switched


def vector_search(store: OpenSearchStore) -> object:
    return store.candidates(BUILD, [], pack([1.0, 0.0, 0.0]), Filter())


ASKING_ABOUT_VECTORS: dict[str, Operation] = {
    'require_vectors': lambda store: cast('Any', store).require_vectors(BUILD),
    'candidates': vector_search,
}


@pytest.mark.parametrize('asking', ASKING_ABOUT_VECTORS)
@pytest.mark.parametrize('setting', SWITCHED_OFF)
def test_a_search_by_vector_that_the_server_no_longer_allows_is_a_missing_capability(setting: str, asking: str) -> None:
    store, switched = scripts_answered_by(SWITCHED_OFF[setting])
    assert hasattr(store, 'require_vectors'), 'the store cannot be asked whether it can compare vectors'
    _ = ASKING_ABOUT_VECTORS[asking](store)
    switched[0] = True

    with pytest.raises(IndexCapabilityError) as refused:
        _ = ASKING_ABOUT_VECTORS[asking](store)

    assert refused.value.code == 'missing_capability'


@pytest.mark.parametrize('asking', ASKING_ABOUT_VECTORS)
@pytest.mark.parametrize('status', [429, 500, 503])
def test_a_passing_fault_of_a_search_by_vector_stays_a_storage_error(status: int, asking: str) -> None:
    store, switched = scripts_answered_by(failure(status, 'some_exception'))
    assert hasattr(store, 'require_vectors'), 'the store cannot be asked whether it can compare vectors'
    switched[0] = True

    with pytest.raises(IndexStorageError) as failed:
        _ = ASKING_ABOUT_VECTORS[asking](store)

    assert failed.value.code == ('store_overloaded' if status == 429 else 'storage')


@pytest.mark.parametrize('asking', ASKING_ABOUT_VECTORS)
def test_a_server_that_refuses_a_search_without_a_script_too_does_not_lack_scripts(asking: str) -> None:
    """A closed index, for example, has the same status as a script that is not allowed."""
    pretended = Pretended()
    _ = prepared(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        return failure(400, 'index_closed_exception') if '/_search' in path else pretended.send(method, path, body)

    with pytest.raises(IndexStorageError, match='400 index_closed_exception') as failed:
        _ = ASKING_ABOUT_VECTORS[asking](OpenSearchStore(send, 'terms'))

    assert failed.value.code == 'storage'


@pytest.mark.parametrize('asking', ASKING_ABOUT_VECTORS)
@pytest.mark.parametrize('dimensions', [500_000, 4, 0, -1, '3'])
def test_another_width_than_that_of_the_field_is_damage_and_makes_no_long_request(
    dimensions: object, asking: str
) -> None:
    pretended = Pretended()
    _ = prepared(pretended)
    [mappings] = [one['mappings'] for one in pretended.indexes.values() if 'dimensions' in str(one)]
    mappings['_meta']['dimensions'] = dimensions

    with pytest.raises(IndexStorageError, match='width of its vectors') as damaged:
        _ = ASKING_ABOUT_VECTORS[asking](store_on(pretended))

    assert damaged.value.location is not None
    assert all(len(body or b'') < 10_000 for _, _, body in pretended.sent)


def test_an_unknown_similarity_of_a_build_is_damage_that_the_error_names() -> None:
    pretended = Pretended()
    _ = prepared(pretended)
    [mappings] = [one['mappings'] for one in pretended.indexes.values() if 'dimensions' in str(one)]
    mappings['_meta']['similarity'] = 'euclid'

    with pytest.raises(IndexStorageError, match='it states an unknown similarity'):
        _ = store_on(pretended).candidates(BUILD, [], pack([1.0, 0.0, 0.0]), Filter())


DAMAGED_RECORDS: dict[str, object] = {
    'nothing': {},
    'payload-no-text': {'payload': 1, 'fields': [], 'attributes': {}},
    'no-fields': {'payload': '{}', 'attributes': {}},
    'field-too-short': {'payload': '{}', 'fields': [[0, 'alpha']], 'attributes': {}},
    'attributes-a-list': {'payload': '{}', 'fields': [], 'attributes': ['x']},
    'attribute-of-numbers': {'payload': '{}', 'fields': [], 'attributes': {'status': [1]}},
    'field-of-numbers': {'payload': '{}', 'fields': [[0, 1, None]], 'attributes': {}},
    'field-with-a-number-as-name': {'payload': '{}', 'fields': [[0, 'alpha', 2]], 'attributes': {}},
    'field-with-a-text-as-kind': {'payload': '{}', 'fields': [['0', 'alpha', None]], 'attributes': {}},
}


@pytest.mark.parametrize('stored', DAMAGED_RECORDS.values(), ids=DAMAGED_RECORDS)
def test_a_damaged_record_is_a_storage_error(stored: object) -> None:
    pretended = Pretended()
    _ = prepared(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if '/_search' in path:
            hit = {'_source': {'stored': stored}, 'sort': ['K1\0s']}
            return answer(200, NOTHING_FOUND | {'hits': {'hits': [hit]}})
        return pretended.send(method, path, body)

    with pytest.raises(IndexStorageError, match='damaged') as raised:
        _ = list(OpenSearchStore(send, 'terms').scan(BUILD))

    assert raised.value.location is not None


@pytest.mark.parametrize(('similarity', 'asked'), [('cosine', [0.6, 0.0, 0.8]), ('dot', [6e14, 0.0, 8e14])])
def test_the_query_has_the_length_1_for_cosine_and_the_greatest_one_for_dot(
    similarity: Similarity, asked: list[float]
) -> None:
    """Of the dot product only: the numbers of a cosine search stay as they were in 1.0.0rc1."""
    pretended = Pretended()
    store = store_on(pretended)
    _ = store.replace_catalog('{}', None)
    store.create(BUILD, layout(similarity))
    pretended.sent.clear()

    with suppress(IndexStorageError):  # the pretended server finds nothing
        _ = store.candidates(BUILD, [], pack([3.0, 0.0, 4.0]), Filter())

    [first, *_] = [json.loads(body) for _, _, body in pretended.sent if body and b'"script"' in body]
    assert first['query']['script_score']['script']['params']['q'] == pytest.approx(asked, rel=1e-12)


def finding(pretended: Pretended, records: Sequence[str | None], kind: int) -> Callable[..., Answer]:
    """Every search finds one field of each record: first as the best of its record, then with its place."""

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if '/_search' not in path:
            return pretended.send(method, path, body)
        is_best = b'"collapse"' in (body or b'')
        hits = [{'sort': [1.5, one] if is_best else [one, 0, kind, 1], '_score': 1.5} for one in records]
        return answer(200, NOTHING_FOUND | {'hits': {'hits': hits}})

    return send


@pytest.mark.parametrize('kind', [300, 2**63 - 1], ids=['too-large', 'missing'])
def test_a_field_of_an_impossible_kind_is_a_storage_error(kind: int) -> None:
    """The server sorts a field without a kind as the largest number."""
    pretended = Pretended()
    _ = prepared(pretended)
    send = finding(pretended, ['K1\0s'], kind)

    with pytest.raises(IndexStorageError, match='unknown kind') as raised:
        _ = vector_search(OpenSearchStore(send, 'terms'))

    assert raised.value.location is not None


FIELD_SEARCHES: dict[str, Callable[[OpenSearchStore], object]] = {
    'vector': vector_search,
    'hybrid': lambda store: store.candidates(BUILD, ['alpha'], pack([1.0, 0.0, 0.0]), Filter()),
    'words': lambda store: list(store.words(BUILD, ['alpha'], Filter())),
    'exact': lambda store: store.exact(BUILD, 'alpha', Filter(), EVERY),
}


@pytest.mark.parametrize('search', FIELD_SEARCHES.values(), ids=FIELD_SEARCHES)
def test_a_field_that_names_no_record_is_a_storage_error(search: Callable[[OpenSearchStore], object]) -> None:
    pretended = Pretended()
    _ = prepared(pretended)

    with pytest.raises(IndexStorageError, match='A stored record is damaged') as raised:
        _ = search(OpenSearchStore(finding(pretended, ['K1\0s', None], 0), 'terms'))

    assert raised.value.location is not None


def test_a_server_that_gives_the_same_page_again_is_an_error_and_no_endless_scan() -> None:
    pretended = Pretended()
    _ = prepared(pretended)
    stored = {'key': 'K1', 'source': 's', 'payload': '{}', 'attributes': {}, 'fields': []}
    hit = {'_id': 'x', '_source': {'stored': stored}, 'sort': ['K1']}

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if '/_search' not in path:
            return pretended.send(method, path, body)
        pretended.sent.append((method, path, body))
        size = json.loads(body or b'{}')['size']
        return answer(200, NOTHING_FOUND | {'hits': {'hits': [hit] * size}})

    with pytest.raises(IndexStorageError, match='same part of an answer'):
        for _ in itertools.islice(OpenSearchStore(send, 'terms').scan(BUILD), 100_000):
            pass

    assert len(pretended.sent) < 10


def test_the_first_refusal_is_told_if_nobody_can_ask_for_its_reason() -> None:
    pretended, refused = Pretended(), [False]
    _ = prepared(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if b'"script"' not in (body or b''):
            return pretended.send(method, path, body)
        if refused[0]:
            raise ConnectionResetError
        refused[0] = True
        return failure(400, 'too_many_clauses')

    with pytest.raises(IndexStorageError, match='400 too_many_clauses'):
        _ = vector_search(OpenSearchStore(send, 'terms'))


# A request without an answer, and errors of the caller's function.

type Operation = Callable[[OpenSearchStore], object]


def on_build(name: str) -> Operation:
    read = READS[name][0]
    return lambda store: read(store, BUILD)


OPERATIONS: dict[str, Operation] = {
    'ranking': lambda store: store.ranking,
    'catalog_version': lambda store: store.catalog_version(),
    'read_catalog': lambda store: store.read_catalog(),
    'create_catalog': lambda store: store.replace_catalog('new', None),
    'replace_catalog': lambda store: store.replace_catalog('new', str(uuid.UUID(int=1))),
    'create': lambda store: store.create(BUILD, layout()),
    'write': lambda store: store.write(BUILD, SAMPLE),
    'finish': lambda store: store.finish(BUILD),
    'compact': lambda store: store.compact(BUILD),
    'remove': lambda store: store.remove(BUILD),
    **{name: on_build(name) for name in READS},
}


def answering(result: Answer | BaseException) -> OpenSearchStore:
    def send(_method: str, _path: str, _body: bytes | None) -> Answer:
        if isinstance(result, BaseException):
            raise result
        return result

    return OpenSearchStore(send, 'terms')


@pytest.mark.parametrize('operation', OPERATIONS)
def test_a_server_that_does_not_answer_is_a_storage_error_by_the_type_alone(operation: str) -> None:
    lost = ConnectionRefusedError('https://someone:hunter2@search.example:9200 refused')

    with pytest.raises(IndexStorageError) as failed:
        _ = OPERATIONS[operation](answering(lost))

    text = shown(failed.value)
    assert 'ConnectionRefusedError' in text and 'terms-*' in text
    assert 'hunter2' not in text and 'search.example' not in text, text
    names_its_place_once(failed.value)
    assert failed.value.code == 'storage'


def is_timeout(error: IndexStorageError) -> bool:
    return isinstance(error, StoreTimeoutError) and error.code == 'store_timeout'


def limit_of_the_server(kind: str, reason: str) -> Answer:
    """As 3.10.1 answered a search when `search.default_search_timeout` or `search.cancel_after_time_interval` struck."""
    cause = {'type': kind, 'reason': reason}
    error = {'type': 'search_phase_execution_exception', 'reason': 'all shards failed', 'root_cause': [cause]}
    return answer(500, {'error': error, 'status': 500})


LIMITS_OF_THE_SERVER = {
    'default-timeout': limit_of_the_server('query_phase_execution_exception', 'Time exceeded'),
    'cancelled': limit_of_the_server(
        'task_cancelled_exception', 'cancelled task with reason: Cancellation timeout of 1ms is expired'
    ),
    'proxy-stopped-waiting': (504, b'<html>'),
    'request-timeout': (408, b'<html>'),
}


@pytest.mark.parametrize('name', ['scan', 'exact', 'words', 'candidates', 'total'])
@pytest.mark.parametrize('late', LIMITS_OF_THE_SERVER.values(), ids=LIMITS_OF_THE_SERVER)
def test_a_search_that_a_limit_of_the_server_ends_is_told_as_a_timeout(name: str, late: Answer) -> None:
    pretended = Pretended()
    _ = prepared(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        return late if '/_search' in path else pretended.send(method, path, body)

    with pytest.raises(IndexStorageError) as failed:
        _ = READS[name][0](OpenSearchStore(send, 'terms'), BUILD)

    assert is_timeout(failed.value), (type(failed.value).__name__, failed.value.code)
    names_its_place_once(failed.value)


ADVICE = {
    'shards-of-3.10.1': (
        'validation_exception',
        'Validation Failed: 1: this action would add [2] total LOCAL_ONLY shards, but this cluster currently has '
        '[16]/[1] maximum LOCAL_ONLY shards open;',
        'cluster.max_shards_per_node',
    ),
    'shards': (
        'validation_exception',
        'Validation Failed: 1: this action would add [2] total shards, but this cluster currently has [1]/[1] '
        'maximum shards open;',
        'cluster.max_shards_per_node',
    ),
    'window': (
        'illegal_argument_exception',
        'Result window is too large, from + size must be less than or equal to: [50] but was [1000].',
        'index.max_result_window',
    ),
    'search-timeout': ('query_phase_execution_exception', 'Time exceeded', 'search.default_search_timeout'),
    'cancelled': (
        'task_cancelled_exception',
        'cancelled task with reason: Cancellation timeout of 1ms is expired',
        'search.cancel_after_time_interval',
    ),
}


@pytest.mark.parametrize(('kind', 'reason', 'setting'), ADVICE.values(), ids=ADVICE)
def test_a_limit_of_an_operator_is_named_with_its_setting(kind: str, reason: str, setting: str) -> None:
    with pytest.raises(IndexStorageError, match=setting) as failed:
        _ = answering(limit_of_the_server(kind, reason)).read_catalog()

    assert kind in str(failed.value)
    assert reason not in str(failed.value)


def writes_of(*sequences: int) -> Answer:
    """The statistics of the index of the catalog, with the last number of a write for each copy."""
    copies = [{'seq_no': {'max_seq_no': number}} for number in sequences]
    return answer(200, {'_shards': SHARDS, 'indices': {'terms-catalog': {'shards': {'0': copies}}}})


CATALOGS: dict[str, tuple[Answer, bool]] = {
    'never-written': (writes_of(-1, -1), False),
    'written': (writes_of(-1, 0), True),
    'no-right-to-ask': (failure(403, 'security_exception'), False),
    'not-signed-in': (failure(401, 'security_exception'), False),
    'no-index': (failure(404, 'index_not_found_exception'), False),
    'no-shard-yet': (answer(200, {'_shards': SHARDS, 'indices': {}}), False),
    'copy-is-starting': (
        answer(
            200,
            {'_shards': SHARDS, 'indices': {'terms-catalog': {'shards': {'0': [{'seq_no': {'max_seq_no': -1}}, {}]}}}},
        ),
        False,
    ),
}


@pytest.mark.parametrize(('stats', 'lost'), CATALOGS.values(), ids=CATALOGS)
def test_a_catalog_that_was_there_is_lost_and_not_absent(stats: Answer, lost: bool) -> None:
    def send(_method: str, path: str, _body: bytes | None) -> Answer:
        return stats if '/_stats' in path else answer(404, {'_id': 'catalog', 'found': False})

    store = OpenSearchStore(send, 'terms')

    if not lost:
        assert store.read_catalog() is None
        assert store.catalog_version() is None
        return
    with pytest.raises(IndexStorageError, match='has lost its catalog'):
        _ = store.read_catalog()


@pytest.mark.parametrize('status', [429, 500, 503, 504])
def test_a_server_in_trouble_is_no_empty_collection(status: int) -> None:
    """The next build would begin a new collection beside the old one."""

    def send(_method: str, path: str, _body: bytes | None) -> Answer:
        return failure(status, 'es_rejected') if '/_stats' in path else answer(404, {'found': False})

    with pytest.raises(IndexStorageError, match=str(status)):
        _ = OpenSearchStore(send, 'terms').read_catalog()


def test_statistics_that_a_copy_failed_to_give_are_no_empty_collection() -> None:
    failed = answer(200, {'_shards': SHARDS | {'failed': 1, 'successful': 0}, 'indices': {}})

    def send(_method: str, path: str, _body: bytes | None) -> Answer:
        return failed if '/_stats' in path else answer(404, {'found': False})

    with pytest.raises(IndexStorageError, match='failed'):
        _ = OpenSearchStore(send, 'terms').read_catalog()


def test_a_record_with_very_many_fields_of_one_name_takes_few_requests() -> None:
    """All of them are read, because any could have the first kind. The next record ends it."""
    fields = [['K1\0s', at, 5 if at < 1999 else 1, 2000] for at in range(2000)] + [['K2\0s', 0, 0, 1]]
    searches = list[int]()

    def send(_method: str, _path: str, body: bytes | None) -> Answer:
        asked = json.loads(body or b'{}')
        searches.append(asked['size'])
        begin = fields.index(asked['search_after']) + 1 if 'search_after' in asked else 0
        hits = [{'_id': str(one[:2]), 'sort': one} for one in fields[begin : begin + asked['size']]]
        return answer(200, {'timed_out': False, '_shards': SHARDS, 'hits': {'hits': hits}})

    assert dict(OpenSearchStore(send, 'terms').exact(BUILD, 'alpha', Filter(), 1)) == {RecordId('K1', 's'): 1}
    assert len(searches) <= 5


def test_a_catalog_that_another_process_writes_at_this_moment_is_read() -> None:
    written = {'found': True, '_source': {'format': 1, 'version': 'v', 'document': '{}'}}
    documents = iter([answer(404, {'found': False}), answer(200, written)])

    def send(_method: str, path: str, _body: bytes | None) -> Answer:
        return writes_of(0) if '/_stats' in path else next(documents)

    assert OpenSearchStore(send, 'terms').catalog_version() == 'v'


def test_after_a_timeout_the_server_is_asked_nothing_more() -> None:
    pretended, after = Pretended(), list[str]()
    _ = prepared(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if '/_search' in path:
            after.append(path)
            raise TimeoutError
        if after:
            after.append(path)
            return failure(404, 'index_not_found_exception')
        return pretended.send(method, path, body)

    with pytest.raises(StoreTimeoutError):
        _ = OpenSearchStore(send, 'terms').total(BUILD, None, None, Filter())

    assert len(after) == 1


def test_a_server_that_cancels_because_it_has_too_much_to_do_is_overloaded_and_not_late() -> None:
    with pytest.raises(IndexStorageError) as failed:
        _ = answering(failure(429, 'task_cancelled_exception')).read_catalog()

    assert failed.value.code == 'store_overloaded'
    assert not isinstance(failed.value, StoreTimeoutError)


def test_another_failure_of_the_query_phase_is_no_timeout() -> None:
    store = answering(limit_of_the_server('query_phase_execution_exception', 'Result window is too large'))

    with pytest.raises(IndexStorageError) as failed:
        _ = store.read_catalog()

    assert not is_timeout(failed.value)
    assert failed.value.code == 'storage'


@pytest.mark.parametrize('operation', OPERATIONS)
def test_a_request_that_times_out_is_told_as_a_timeout(operation: str) -> None:
    late = TimeoutError('https://someone:hunter2@search.example:9200 timed out')

    with pytest.raises(IndexStorageError) as failed:
        _ = OPERATIONS[operation](answering(late))

    assert is_timeout(failed.value), (type(failed.value).__name__, failed.value.code)
    text = shown(failed.value)
    assert 'hunter2' not in text and 'search.example' not in text, text
    names_its_place_once(failed.value)


@pytest.mark.parametrize('name', ['scan', 'exact', 'words', 'candidates', 'total'])
def test_a_search_that_the_server_says_it_stopped_is_told_as_a_timeout(name: str) -> None:
    pretended, late = Pretended(), list[str]()
    _ = prepared(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        status, content = pretended.send(method, path, body)
        if '/_search' not in path:
            return status, content
        late.append(path)
        return status, json.dumps(json.loads(content) | {'timed_out': True}).encode()

    with pytest.raises(IndexStorageError, match='stopped a search before its end') as failed:
        _ = READS[name][0](OpenSearchStore(send, 'terms'), BUILD)

    assert late
    assert is_timeout(failed.value), (type(failed.value).__name__, failed.value.code)
    names_its_place_once(failed.value)


@pytest.mark.parametrize('operation', OPERATIONS)
def test_a_failure_of_the_caller_s_own_function_is_passed_on(operation: str) -> None:
    error = KeyError('no such secret')

    with pytest.raises(KeyError) as passed:
        _ = OPERATIONS[operation](answering(error))

    assert passed.value is error


def names_its_place_once(error: IndexStorageError) -> None:
    place = 'OpenSearch indexes terms-*'
    assert error.location == place
    assert str(error).count(place) == 1, str(error)


# Answers that cannot be used.

UNUSABLE: dict[str, Answer] = {
    'page-of-a-proxy': (200, b'<html>please log in</html>'),
    'empty': (200, b''),
    'a-list': (200, b'[]'),
    'unauthorized': (401, b'Unauthorized'),
    'unavailable': failure(503, 'cluster_block_exception'),
    'server-error': failure(500, 'null_pointer_exception'),
    'another-object': (200, b'{"message": "ok"}'),
    'an-error-with-success': (200, b'{"error": "no upstream"}'),
    'an-error-of-another-form': (502, b'{"error": {"root_cause": ["bad"]}}'),
    'not-found-by-a-proxy': (404, b'<html>default backend - 404</html>'),
    'no-route-in-a-proxy': (404, b'{"message": "no Route matched"}'),
}


@pytest.mark.parametrize('unusable', UNUSABLE)
@pytest.mark.parametrize('operation', OPERATIONS)
def test_an_answer_that_cannot_be_used_is_a_storage_error(operation: str, unusable: str) -> None:
    with pytest.raises(IndexStorageError) as failed:
        _ = OPERATIONS[operation](answering(UNUSABLE[unusable]))

    names_its_place_once(failed.value)


@pytest.mark.parametrize('unusable', ['page-of-a-proxy', 'empty', 'a-list'])
def test_a_success_without_an_object_names_the_indexes_and_what_is_wrong(unusable: str) -> None:
    with pytest.raises(IndexStorageError, match=r'gave an answer that is not JSON \(.*terms-\*\)'):
        _ = answering(UNUSABLE[unusable]).read_catalog()


@pytest.mark.parametrize('content', [b'Unauthorized', b'{"error": {"type": {"zebra": 1}}}'], ids=['page', 'object'])
def test_a_refusal_without_a_known_type_gives_the_request_and_the_status_alone(content: bytes) -> None:
    with pytest.raises(IndexStorageError) as refused:
        _ = answering((401, content)).read_catalog()

    assert re.match(r'OpenSearch refused GET /terms-catalog/[\w/]+: 401($| \(OpenSearch )', str(refused.value))


@pytest.mark.parametrize('operation', OPERATIONS)
def test_an_error_names_status_and_type_and_quotes_nothing(operation: str) -> None:
    reason = 'failed to parse [zebra] for user admin with password hunter2'
    store = answering(failure(503, 'cluster_block_exception', reason))

    with pytest.raises(IndexStorageError) as failed:
        _ = OPERATIONS[operation](store)

    text = shown(failed.value)
    assert '503' in text and 'cluster_block_exception' in text, text
    assert 'zebra' not in text and 'hunter2' not in text, text


# The catalog when the connection is lost.


def lost_at(pretended: Pretended, number: int, *, arrives: bool) -> tuple[OpenSearchStore, list[str]]:
    """A store that loses the connection at one request from now on. The list holds its path once that happened."""
    seen: list[str] = []
    lost: list[str] = []

    def send(method: str, path: str, body: bytes | None) -> Answer:
        seen.append(path)
        if len(seen) != number + 1:
            return pretended.send(method, path, body)
        lost.append(path)
        if arrives:
            _ = pretended.send(method, path, body)
        raise ConnectionResetError('the connection was lost')

    return OpenSearchStore(send, 'terms'), lost


@pytest.mark.parametrize('arrives', [True, False], ids=['answer-lost', 'request-lost'])
@pytest.mark.parametrize('exists', [False, True], ids=['creation', 'replacement'])
def test_a_catalog_that_met_a_lost_connection_is_old_or_new_and_can_be_replaced(exists: bool, arrives: bool) -> None:
    """At each request in turn. A creation that stops between the index and the document leaves no collection."""
    for number in itertools.count():
        pretended = Pretended()
        before = store_on(pretended).replace_catalog('old', None) if exists else None
        store, lost = lost_at(pretended, number, arrives=arrives)

        try:
            _ = store.replace_catalog('new', before)
        except IndexStorageError:
            failed = True
        else:
            failed = False

        assert failed == bool(lost), (number, lost)
        other = store_on(pretended)
        found = other.read_catalog()
        document = None if found is None else found.document
        assert document in ('new', 'old' if exists else None), (number, lost)
        version = None if found is None else found.version
        assert other.read_catalog() == found
        assert other.replace_catalog('next', version) == other.catalog_version(), (number, lost)
        if not lost:
            assert document == 'new'
            break


def test_a_document_that_cannot_be_read_is_told_with_the_cause() -> None:
    """As for an index without a shard. The outer type of such an error says less than its first cause."""
    pretended = Pretended()
    _ = prepared(pretended)
    cause = {'type': 'no_shard_available_action_exception', 'reason': 'No shard available for zebra'}
    broken = {'_id': 'totals', 'error': {'root_cause': [cause], 'type': 'exception', 'reason': 'zebra'}}

    def send(method: str, path: str, body: bytes | None) -> Answer:
        return answer(200, {'docs': [broken]}) if '_mget' in path else pretended.send(method, path, body)

    for name in ('counts', 'read'):
        with pytest.raises(IndexStorageError, match='could not read a document: no_shard_available'):
            _ = OPERATIONS[name](OpenSearchStore(send, 'terms'))


def repeating(pretended: Pretended) -> OpenSearchStore:
    """A store whose requests all reach the server twice, as after an answer that was lost."""

    def send(method: str, path: str, body: bytes | None) -> Answer:
        _ = pretended.send(method, path, body)
        return pretended.send(method, path, body)

    return OpenSearchStore(send, 'terms')


def test_a_creation_or_replacement_that_reaches_the_server_twice_is_no_conflict() -> None:
    pretended = Pretended()
    store = repeating(pretended)

    first = store.replace_catalog('first', None)
    second = store.replace_catalog('second', first)
    store.create(BUILD, layout())

    assert store_on(pretended).read_catalog() == StoredCatalog(second, 'second')
    with pytest.raises(CatalogConflictError, match='changed since it was read'):
        _ = store.replace_catalog('third', first)
    with pytest.raises(IndexStateError, match=f'{BUILD} exists already'):
        store.create(BUILD, layout())


def test_a_catalog_without_its_alias_is_damage_and_no_lost_race() -> None:
    pretended = Pretended()
    version = store_on(pretended).replace_catalog('first', None)
    pretended.aliases.clear()

    with pytest.raises(IndexStorageError, match='terms-catalog-write'):
        _ = store_on(pretended).replace_catalog('second', version)


UNCONFIRMED: dict[str, tuple[Operation, str, Answer, str]] = {
    'create': (
        lambda store: store.create(OTHER_BUILD, layout()),
        f'PUT /terms-{OTHER_BUILD}',
        answer(200, {'acknowledged': True, 'shards_acknowledged': False}),
        r'shard of a new index did not start in time \(.*terms-\*\)',
    ),
    'finish': (
        lambda store: store.finish(BUILD),
        '_block/write',
        answer(200, {'acknowledged': False}),
        r'did not block writes to a finished build \(.*terms-\*\)',
    ),
    'remove': (
        lambda store: store.remove(BUILD),
        'DELETE',
        answer(200, {'acknowledged': False}),
        r'did not delete a build \(.*terms-\*\)',
    ),
    'counts': (
        lambda store: store.counts(BUILD),
        '_mget',
        answer(200, {'docs': [{'_id': 'totals', 'found': False}]}),
        r'is not finished, or has lost rows .*\(.*terms-\*\)',
    ),
    'replace_catalog': (
        lambda store: store.replace_catalog('new', store.catalog_version()),
        'PUT /terms-catalog-write/_doc',
        answer(200, {'message': 'ok'}),
        'lacks _seq_no',
    ),
    'write': (
        lambda store: store.write(BUILD, SAMPLE),
        '_bulk',
        answer(200, {'items': []}),
        r'answered for 0 of 1 documents \(.*terms-\*\)',
    ),
}


@pytest.mark.parametrize('operation', UNCONFIRMED)
def test_a_step_that_the_server_does_not_confirm_raises(operation: str) -> None:
    run, request, unconfirmed, message = UNCONFIRMED[operation]
    pretended = Pretended()
    _ = prepared(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        result = pretended.send(method, path, body)
        return unconfirmed if request in f'{method} {path}' else result

    with pytest.raises(IndexStorageError, match=message) as failed:
        _ = run(OpenSearchStore(send, 'terms'))

    names_its_place_once(failed.value)


def test_a_search_without_words_still_notices_that_the_build_is_not_there() -> None:
    with pytest.raises(BuildGoneError):
        _ = list(store_on(Pretended()).words(BUILD, (), Filter()))


# Bulk requests.


def test_items_that_a_full_queue_refused_are_sent_again_and_only_these(naps: list[float]) -> None:
    refused: set[str] = set()

    def once(number: str, at: int) -> tuple[int, str] | None:
        if at == 0 or number in refused:
            return None
        refused.add(number)
        return 429, 'es_rejected_execution_exception'

    pretended = Pretended()
    store = prepared(pretended)
    pretended.refuse = once

    store.write(BUILD, SAMPLE)

    assert refused
    times = Counter(number for body in pretended.bulks() for number in ids(body))
    assert times == {number: 2 if number in refused else 1 for number in times}
    assert naps and all(nap > 0 for nap in naps)


def test_a_queue_that_stays_full_ends_in_an_error_after_a_limited_number_of_tries(naps: list[float]) -> None:
    pretended = Pretended()
    store = prepared(pretended)
    pretended.refuse = lambda _id, _at: (429, 'es_rejected_execution_exception')

    with pytest.raises(IndexStorageError) as failed:
        store.write(BUILD, SAMPLE)

    assert failed.value.code == 'store_overloaded'
    assert re.search(r'is overloaded .*\(.*terms-\*\)', str(failed.value))
    names_its_place_once(failed.value)
    assert 1 < len(pretended.bulks()) <= 100
    assert naps and all(nap > 0 for nap in naps)
    with pytest.raises(IndexStateError, match=f'{BUILD} lacks the records of a write that failed'):
        store.finish(BUILD)


def test_a_request_that_is_refused_as_a_whole_for_lack_of_time_is_sent_again(naps: list[float]) -> None:
    pretended = Pretended()
    _ = prepared(pretended)
    refused: list[bytes] = []

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if '_bulk' in path and body not in refused:
            refused.append(body or b'')
            return failure(429, 'rejected_execution_exception')
        return pretended.send(method, path, body)

    OpenSearchStore(send, 'terms').write(BUILD, SAMPLE)

    assert refused == pretended.bulks()
    assert len(naps) == len(refused)


@pytest.mark.parametrize('answers', [True, False], ids=['then-answers', 'then-fails'])
@pytest.mark.parametrize('whole', [False, True], ids=['items', 'request'])
def test_a_full_disk_is_not_waited_for_and_is_named(naps: list[float], whole: bool, answers: bool) -> None:
    """OpenSearch gives the block of a full disk the status of a full queue."""
    pretended = Pretended()
    _ = prepared(pretended)
    pretended.refuse = lambda _id, _at: (429, 'cluster_block_exception')

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if '_mget' in path and not answers:
            return failure(503, 'no_shard_available_action_exception')
        full = whole and '_bulk' in path
        return failure(429, 'cluster_block_exception') if full else pretended.send(method, path, body)

    with pytest.raises(IndexStorageError, match='429 cluster_block_exception') as failed:
        OpenSearchStore(send, 'terms').write(BUILD, SAMPLE)

    assert (failed.value.code, naps) == ('storage', [])


def test_a_second_failure_does_not_hide_the_first(naps: list[float]) -> None:
    """The store asks whether the build is still there, and the server does not answer that either."""
    pretended = Pretended()
    _ = prepared(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if '_bulk' in path or naps:
            return failure(429, 'rejected_execution_exception')
        return pretended.send(method, path, body)

    with pytest.raises(IndexStorageError) as failed:
        OpenSearchStore(send, 'terms').write(BUILD, SAMPLE)

    assert failed.value.code == 'store_overloaded'


def test_an_item_that_exists_already_counts_as_written(naps: list[float]) -> None:
    pretended = Pretended()
    store = prepared(pretended)
    pretended.refuse = lambda _id, _at: (409, 'version_conflict_engine_exception')

    store.write(BUILD, SAMPLE)

    sent = [number for body in pretended.bulks() for number in ids(body)]
    assert sent and len(sent) == len(set(sent))


def test_an_item_that_is_refused_for_another_reason_fails_the_write(naps: list[float]) -> None:
    pretended = Pretended()
    store = prepared(pretended)
    pretended.refuse = lambda _id, _at: (400, 'mapper_parsing_exception')

    with pytest.raises(IndexStorageError) as failed:
        store.write(BUILD, SAMPLE)

    text = shown(failed.value)
    assert 'refused a document: 400 mapper_parsing_exception' in text, text
    assert 'zebra' not in text, text
    sent = [number for body in pretended.bulks() for number in ids(body)]
    assert len(sent) == len(set(sent)), 'it was sent again'


def test_the_store_only_creates_documents(naps: list[float]) -> None:
    """No document is changed or deleted, which keeps the scores of all copies equal."""
    pretended = Pretended()

    prepared(pretended).write(BUILD, SAMPLE)

    operations = {name for body in pretended.bulks() for action, _ in actions(body) for name in action}
    assert operations == {'create'}


def stored_texts(bodies: list[bytes]) -> set[str]:
    held = [document for body in bodies for _, document in actions(body)]
    return {text for kind, text in leaves(held) if kind == 'text'}


def test_every_document_of_a_build_says_what_it_is() -> None:
    """A later version may ask for any of these kinds in a build of this one."""
    pretended = Pretended()
    store = prepared(pretended)

    store.write(BUILD, SAMPLE)
    store.finish(BUILD)

    stored = [pair for body in pretended.bulks() for pair in actions(body)]
    assert {document['role'] for _, document in stored} == {'write', 'record', 'field', 'totals'}
    assert [action['create']['_id'] for action, document in stored if document['role'] == 'totals'] == ['totals']


def test_a_large_write_is_cut_into_requests_of_at_most_5_mib() -> None:
    payloads = [json.dumps({'at': one, 'text': 'x' * 400_000}) for one in range(40)]
    pretended = Pretended()
    store = prepared(pretended)

    store.write(BUILD, [record(f'K{one:02}', payload=payload) for one, payload in enumerate(payloads)])

    sizes = [len(body) for body in pretended.bulks()]
    assert len(sizes) > 1
    assert max(sizes) <= MOST_BYTES, sizes
    assert set(payloads) <= stored_texts(pretended.bulks())


def test_only_a_single_document_makes_a_request_larger_than_5_mib() -> None:
    large = json.dumps({'text': 'x' * (MOST_BYTES + 1)})
    pretended = Pretended()
    store = prepared(pretended)

    store.write(BUILD, [record('K1'), record('K2', payload=large), record('K3')])

    assert large in stored_texts(pretended.bulks())
    assert [len(actions(body)) for body in pretended.bulks() if len(body) > MOST_BYTES] == [1]


# Texts are data.

# No word of the engine looks like this. None holds a space, so words in one text of a query stay apart.
ODD = ('zq*', 'zq?', '"zq', 'zq)', 'zq~1', 'zq^2', 'text:zq', '/zq.*/', 'zqé', 'zq%2F..')


def use_every_operation(store: OpenSearchStore) -> None:
    """With odd texts in every place. The pretended server finds nothing, so some operations may raise."""
    row = record(ODD[0], cell(ODD[1], name=ODD[2]), source=ODD[3], attributes={'status': (ODD[4],)})
    condition = Filter(any_of={'status': (ODD[5], ODD[0])}, none_of={'type': (ODD[6],)})
    calls: list[Callable[[], object]] = [
        lambda: store.write(BUILD, [row]),
        lambda: store.finish(BUILD),
        lambda: store.counts(BUILD),
        lambda: store.read(BUILD, [row.id]),
        lambda: list(store.scan(BUILD)),
        lambda: store.exact(BUILD, ODD[7], condition, EVERY),
        lambda: list(store.words(BUILD, ODD, condition)),
        lambda: store.candidates(BUILD, ODD, pack(ALIGNED), condition),
        lambda: store.total(BUILD, ODD, ODD[8], condition),
        lambda: store.compact(BUILD),
        lambda: store.remove(BUILD),
    ]
    for call in calls:
        with suppress(IndexStateError, IndexStorageError):
            _ = call()


def parts(body: bytes | None) -> list[Any]:
    """The documents of a body: one of JSON, or one in each line."""
    if not body:
        return []
    try:
        return [json.loads(body)]
    except json.JSONDecodeError:
        return [json.loads(line) for line in body.splitlines()]


def leaves(value: Any) -> list[tuple[str, str]]:
    """Every name and every text of a document, each as a kind and the text."""
    if isinstance(value, dict):
        return [('name', name) for name in value] + [leaf for one in value.values() for leaf in leaves(one)]
    if isinstance(value, list):
        return [leaf for one in value for leaf in leaves(one)]
    return [('text', value)] if isinstance(value, str) else []


def test_no_request_holds_a_wildcard_and_method_and_path_are_ascii() -> None:
    pretended = Pretended()
    store = prepared(pretended)

    use_every_operation(store)

    paths = [path for _, path, _ in pretended.sent]
    assert any('_bulk' in path for path in paths) and any('search' in path for path in paths)
    assert {body for method, _, body in pretended.sent if method in {'GET', 'DELETE'}} == {None}
    for method, path, _ in pretended.sent:
        assert (method + path).isascii() and path.startswith('/'), (method, path)
        assert '*' not in path and '%2a' not in path.lower(), path
        first = path.split('?')[0].split('/')[1]
        assert first in ('', '_bulk') or first.startswith('terms-'), path


def test_words_and_values_that_look_like_query_syntax_stay_values() -> None:
    pretended = Pretended()
    store = prepared(pretended)

    use_every_operation(store)

    searches = [leaf for _, path, body in pretended.sent if 'search' in path for leaf in leaves(parts(body))]
    assert any('zq' in text for _, text in searches), 'no search held a word of the query'
    names = {text for kind, text in searches if kind == 'name'}
    assert not names & {'query_string', 'simple_query_string', 'regexp', 'wildcard', 'fuzzy', 'prefix'}
    for _, text in searches:
        for piece in text.split(' '):
            assert 'zq' not in piece or any(piece in (one, f'{one}\0{ODD[3]}') for one in ODD), text
    assert not any('zq' in unquote(path) for _, path, _ in pretended.sent if 'search' in path)


# Giving back the space of a finished build.

MAX_SEQ_NO = 24188
DOCUMENTS = MAX_SEQ_NO + 1
INDEX = f'terms-{BUILD}'
PROXY_PAGE = b'<html>gateway time-out</html>'
# What the merge request can meet when nobody knows whether the merge runs.
NO_ANSWER: dict[str, Answer | BaseException] = {
    'time-limit-of-send': TimeoutError('timed out'),
    'connection-lost': ConnectionResetError('the connection was lost'),
    'bad-gateway': (502, PROXY_PAGE),
    'gateway-timeout': (504, PROXY_PAGE),
}


def lease(retained: int) -> dict[str, object]:
    return {'id': 'peer_recovery/n1', 'retaining_seq_no': retained, 'timestamp': 1, 'source': 'peer recovery'}


def copy(*, segments: int = 2, committed: int = MAX_SEQ_NO, retained: tuple[int, ...] = (DOCUMENTS,)) -> Any:
    """The entry of one assigned copy in the statistics, as 2.19.0 and 3.10.1 give it; ready for a merge by default."""
    user_data = {'local_checkpoint': str(committed), 'max_seq_no': str(committed)}
    checkpoints = dict.fromkeys(('max_seq_no', 'local_checkpoint', 'global_checkpoint'), MAX_SEQ_NO)
    return {
        'routing': {'state': 'STARTED', 'primary': True, 'node': 'n1', 'relocating_node': None},
        'merges': {'current': 0},
        'segments': {'count': segments},
        'commit': {'generation': 3, 'user_data': user_data, 'num_docs': DOCUMENTS},
        'seq_no': checkpoints,
        'retention_leases': {'primary_term': 1, 'version': 2, 'leases': [lease(one) for one in retained]},
    }


def without(*way: str | int) -> Any:
    """A copy that is ready but for one field, which its entry lacks."""
    entry = copy()
    place = entry
    for step in way[:-1]:
        place = place[step]
    del place[way[-1]]
    return entry


def fresh() -> Any:
    """A copy right after the end of a build, before a flush and before its lease moved."""
    return copy(committed=-1, retained=(0,))


@dataclass
class Merging:
    """A server on which the copies of a build change from one answer of the statistics to the next.

    ``before`` are the answers until a merge is asked for and ``after`` the ones from then on; the last of each repeats.
    A request whose name is ``refused`` is not allowed, from the merge on if ``late``. ``merge`` is what the merge
    request meets instead of the answer of a merge that is done: an answer, or an error of ``send``.
    A copy that is None in an answer of the statistics failed to give any, and the answer of ``half_done`` says that a
    copy failed. The build has ``vectors`` vectors of 256 numbers, by default just enough to be worth a merge.
    """

    before: list[list[Any]]
    after: list[list[Any]] = field(default_factory=lambda: [[copy(segments=1)]])
    refused: str | None = None
    status: int = 403
    late: bool = False
    merge: Answer | BaseException | None = None
    asked: list[str] = field(default_factory=list[str])
    queries: dict[str, dict[str, list[str]]] = field(default_factory=dict[str, dict[str, list[str]]])
    merging: bool = False
    vectors: int | None = 32 * 1024
    half_done: str | None = None
    lost: dict[str, int] = field(default_factory=lambda: {'total': 2, 'successful': 1, 'failed': 1})

    def send(self, method: str, path: str, _body: bytes | None) -> Answer:
        parts = urlsplit(path)
        index, name = parts.path.split('/')[1:3]
        assert index == INDEX, path
        if name == '_mapping':  # how the store asks, after a failure, whether the build is still there
            width = {'properties': {'vector': {'dimension': 256}}}
            return answer(200, {INDEX: {'mappings': {'_meta': {'dimensions': 256, 'similarity': 'cosine'}, **width}}})
        if name == '_mget' != self.refused:  # what `finish` counted
            stored = {'role': 'totals', 'stored': {'field.vector': self.vectors}}
            found = {'found': False} if self.vectors is None else {'found': True, '_source': stored}
            return answer(200, {'docs': [{'_id': 'totals', **found}]})
        self.asked.append(f'{method} {name}')
        assert len(self.asked) < 1000, 'the store does not stop asking'
        self.queries[name] = parse_qs(parts.query)
        if self.refused == name and self.merging >= self.late:
            return failure(self.status, 'security_exception')
        if name == '_stats':
            return self._statistics()
        done = answer(200, {'_shards': self.lost if name == self.half_done else SHARDS})
        return self._merge() if name == '_forcemerge' else done

    def _merge(self) -> Answer:
        self.merging = True
        if isinstance(self.merge, BaseException):
            raise self.merge
        return answer(200, {'_shards': SHARDS}) if self.merge is None else self.merge

    def _statistics(self) -> Answer:
        answers = self.after if self.merging else self.before
        copies = answers.pop(0) if len(answers) > 1 else answers[0]
        failed = copies.count(None)
        copies = [one for one in copies if one is not None]
        shards = {'total': 2, 'successful': len(copies), 'failed': failed}
        return answer(200, {'_shards': shards, 'indices': {INDEX: {'shards': {'0': copies}}}})

    def compact(self) -> None:
        OpenSearchStore(self.send, 'terms').compact(BUILD)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """No test waits, and time passes only while the store sleeps. The list holds how long it slept each time."""
    slept: list[float] = []
    monkeypatch.setattr(time, 'sleep', slept.append)
    monkeypatch.setattr(time, 'monotonic', lambda: float(sum(slept)))
    monkeypatch.setattr(time, 'time', lambda: float(sum(slept)))
    return slept


def test_a_build_is_flushed_then_merged_when_each_copy_is_ready_and_then_refreshed(clock: list[float]) -> None:
    server = Merging(
        before=[[fresh(), fresh()], [copy(), fresh()], [copy(), copy()]],
        after=[[copy(segments=1), copy(segments=1)]],
    )

    server.compact()

    waiting = ['GET _stats'] * 3
    assert server.asked == ['POST _flush', *waiting, 'POST _forcemerge', 'POST _refresh', 'GET _stats']
    assert server.queries['_stats']['level'] == ['shards']
    assert server.queries['_forcemerge'] == {'max_num_segments': ['1']}
    assert clock and set(clock) == {2}


def test_a_build_of_which_every_copy_has_one_segment_is_neither_merged_nor_waited_for(clock: list[float]) -> None:
    server = Merging(before=[[copy(segments=1, committed=-1, retained=(0,)), copy(segments=0)]])

    server.compact()

    assert server.asked == ['POST _flush', 'GET _stats']
    assert clock == []


def test_a_build_with_less_than_32_mib_of_vectors_is_left_as_it_is_without_a_request_or_a_wait(
    clock: list[float],
) -> None:
    server = Merging(before=[[fresh()]], vectors=32 * 1024 - 1)

    server.compact()

    assert server.asked == []
    assert clock == []


@pytest.mark.parametrize('met', NO_ANSWER)
def test_a_merge_without_an_answer_is_watched_until_each_copy_has_one_segment(clock: list[float], met: str) -> None:
    done, not_done = copy(segments=1), copy()
    server = Merging(
        before=[[copy()]], after=[[not_done, not_done], [done, not_done], [done, done]], merge=NO_ANSWER[met]
    )

    server.compact()

    assert server.asked[server.asked.index('POST _forcemerge') + 1 :] == ['POST _refresh', 'GET _stats'] * 3
    assert clock and set(clock) == {2}


NOT_READY: dict[str, Any] = {
    'old-commit': copy(committed=-1),
    'commit-one-behind': copy(committed=MAX_SEQ_NO - 1),
    'old-lease': copy(retained=(0,)),
    'lease-that-asks-for-the-last-operation': copy(retained=(MAX_SEQ_NO,)),
    'one-old-lease-of-two': copy(retained=(DOCUMENTS, 0)),
    'no-commit': without('commit'),
    'no-checkpoint-of-the-commit': without('commit', 'user_data', 'local_checkpoint'),
    'no-sequence-numbers': without('seq_no', 'max_seq_no'),
    'no-leases': without('retention_leases'),
    'a-lease-without-a-number': without('retention_leases', 'leases', 0, 'retaining_seq_no'),
}


def test_a_copy_that_failed_to_give_its_statistics_is_waited_for_before_and_after_the_merge(
    clock: list[float],
) -> None:
    one = copy(segments=1)
    # Twice before the merge: the first look only asks whether there is anything to merge.
    server = Merging(before=[[copy(), None], [copy(), None], [copy(), copy()]], after=[[one, None], [one, one]])

    server.compact()

    assert server.asked[:5] == ['POST _flush', *['GET _stats'] * 3, 'POST _forcemerge']
    assert server.asked[5:] == ['POST _refresh', 'GET _stats'] * 2


def test_statistics_without_any_copy_are_no_sign_that_the_build_is_ready_or_merged(clock: list[float]) -> None:
    server = Merging(before=[[], [], [copy()]], after=[[], [copy(segments=1)]])

    server.compact()

    assert server.asked.count('GET _stats') == 5


@pytest.mark.parametrize('successful', [0, 1])
@pytest.mark.parametrize(('request_name', 'merged'), [('_flush', False), ('_refresh', True)])
def test_a_flush_or_a_refresh_that_failed_on_a_copy_or_reached_none_is_a_failure(
    clock: list[float], request_name: str, merged: bool, successful: int
) -> None:
    server = Merging(before=[[copy()]], half_done=request_name)
    server.lost = {'total': 2, 'successful': successful, 'failed': successful}

    with pytest.raises(IndexStorageError, match='A copy of the shard failed') as failed:
        server.compact()

    assert server.merging is merged
    names_its_place_once(failed.value)


def requires_the_requests(error: IndexStorageError) -> None:
    """The text says that the build is complete and how to do the whole work later."""
    text = str(error)
    for held in ('complete', '_flush', '_forcemerge?max_num_segments=1', '_refresh'):
        assert held in text, text


@pytest.mark.parametrize('second', NOT_READY)
def test_nothing_is_merged_while_one_copy_is_not_ready_also_not_when_the_time_runs_out(
    clock: list[float], second: str
) -> None:
    server = Merging(before=[[copy(), NOT_READY[second]]])

    with pytest.raises(IndexStorageError) as failed:
        server.compact()

    assert 'POST _forcemerge' not in server.asked
    assert set(clock) == {2} and 118 <= sum(clock) <= 120, sum(clock)
    assert 'did not show within 120 s' in str(failed.value)
    requires_the_requests(failed.value)


@pytest.mark.parametrize('refused', ['_mget', '_flush', '_stats'])
def test_a_refused_count_flush_or_statistics_fails_at_once_with_nothing_merged(
    clock: list[float], refused: str
) -> None:
    server = Merging(before=[[copy()]], refused=refused)

    with pytest.raises(IndexStorageError) as failed:
        server.compact()

    assert server.asked[-1].endswith(refused) and not server.merging, server.asked
    assert clock == []
    assert 'Nothing was merged' in str(failed.value)
    assert re.search(rf'refused (GET|POST) /{INDEX}/{refused}(/segments)?: 403 security_exception', str(failed.value))
    requires_the_requests(failed.value)


@pytest.mark.parametrize('status', [403, 429, 500, 503])
def test_a_refused_merge_fails_at_once_with_the_status_and_kind_of_the_server(clock: list[float], status: int) -> None:
    server = Merging(before=[[copy()]], after=[[copy()]], refused='_forcemerge', status=status)

    with pytest.raises(IndexStorageError) as failed:
        server.compact()

    assert server.asked[-1] == 'POST _forcemerge', 'it went on after the refusal'
    assert clock == []
    requires_the_requests(failed.value)
    assert f'{status} security_exception' in str(failed.value)


def requires_a_look_and_perhaps_the_merge(error: IndexStorageError) -> None:
    """The text claims neither that the merge ran nor that it did not, and what it asks for is right in both cases."""
    text = str(error)
    assert 'complete' in text and 'not known whether the merge ended' in text, text
    assert '_flush' not in text, text
    refresh, look, merge = (
        text.index(one, text.index('send:')) for one in ('/_refresh', '/_stats/segments', '/_forcemerge?')
    )
    assert refresh < look < merge < text.rindex('/_refresh'), text


@pytest.mark.parametrize('met', NO_ANSWER)
def test_a_merge_that_is_not_seen_to_end_is_given_up_after_10_minutes(clock: list[float], met: str) -> None:
    server = Merging(before=[[copy()]], after=[[copy(segments=1), copy()]], merge=NO_ANSWER[met])

    with pytest.raises(IndexStorageError) as failed:
        server.compact()

    assert server.asked.count('POST _forcemerge') == 1
    assert set(clock) == {2} and 598 <= sum(clock) <= 600, sum(clock)
    assert server.asked.count('POST _refresh') >= 299
    assert 'did not show within 600 s' in str(failed.value)
    requires_a_look_and_perhaps_the_merge(failed.value)


@pytest.mark.parametrize('refused', ['_refresh', '_stats'])
def test_a_merge_after_which_the_server_refuses_to_show_the_result_asks_for_a_look_first(
    clock: list[float], refused: str
) -> None:
    server = Merging(before=[[copy()]], refused=refused, late=True)

    with pytest.raises(IndexStorageError) as failed:
        server.compact()

    requires_a_look_and_perhaps_the_merge(failed.value)


def test_the_time_that_the_requests_take_counts_too(clock: list[float], monkeypatch: pytest.MonkeyPatch) -> None:
    """Each look at the clock is 30 seconds after the one before, as if the server were slow."""
    now = itertools.count(step=30)
    monkeypatch.setattr(time, 'monotonic', lambda: float(next(now)))
    server = Merging(before=[[copy(committed=-1)]])

    with pytest.raises(IndexStorageError):
        server.compact()

    assert 2 <= server.asked.count('GET _stats') <= 7


def test_a_merge_that_failed_on_a_shard_is_a_failure(clock: list[float]) -> None:
    failed_shard = answer(200, {'_shards': {'total': 2, 'successful': 1, 'failed': 1}})
    server = Merging(before=[[copy()]], after=[[copy(segments=1)]], merge=failed_shard)

    with pytest.raises(IndexStorageError, match='complete') as failed:
        server.compact()

    # The other copy was merged.
    assert 'The merge did not succeed on every copy' in str(failed.value)
    assert 'Nothing was merged' not in str(failed.value)


def test_a_build_that_is_not_finished_is_not_compacted(clock: list[float]) -> None:
    server = Merging(before=[[copy()]], vectors=None)

    with pytest.raises(IndexStateError, match=f'{BUILD} is not finished'):
        server.compact()

    assert server.asked == []


def test_compacting_a_build_that_is_gone_says_so(clock: list[float]) -> None:
    with pytest.raises(BuildGoneError):
        store_on(Pretended()).compact(BUILD)


# Answers of another form, such as those of a proxy or of a service that only looks like OpenSearch.


STORED = {'payload': '{}', 'fields': [[0, 'alpha', 'alpha']], 'attributes': {'status': ['live']}}


def full(pretended: Pretended) -> Callable[..., Answer]:
    """Every search finds the one field or the one record, and every document that is asked for is there."""

    def send(method: str, path: str, body: bytes | None) -> Answer:
        status, content = pretended.send(method, path, body)
        if '/_mget' in path:
            held = [
                {'_id': one, 'found': True, '_source': {'stored': STORED}} for one in json.loads(body or b'')['ids']
            ]
            return answer(200, {'docs': held})
        if '/_search' not in path or '"aggs"' in (body or b'').decode():
            return status, content
        sort = json.loads(body or b'{}').get('sort', [])
        placed = {1: ['K1\0s'], 2: [1.5, 'K1\0s']}.get(len(sort), ['K1\0s', 0, 0, 1])
        hit = {
            '_id': 'x',
            '_score': 1.5,
            'sort': placed,
            '_source': {'stored': STORED},
            'fields': {'vector': [[1.0, 0, 0]]},
        }
        return answer(200, NOTHING_FOUND | {'hits': {'total': {'value': 1}, 'hits': [hit]}})

    return send


def places(value: object, way: tuple[str | int, ...] = ()) -> Iterator[tuple[str | int, ...]]:
    """The way to each part of an answer, but only to the first ones of a list."""
    if way:
        yield way
    parts = value.items() if isinstance(value, dict) else enumerate(value[:4]) if isinstance(value, list) else ()
    for name, part in cast('Iterable[tuple[str | int, object]]', parts):
        yield from places(part, (*way, name))


def changed(content: bytes, way: tuple[str | int, ...], new: object) -> bytes:
    document = json.loads(content)
    holder = document
    for name in way[:-1]:
        holder = holder[name]
    if new is ...:
        del holder[way[-1]]
    else:
        holder[way[-1]] = new
    return json.dumps(document).encode()


ASKED: dict[str, Callable[[OpenSearchStore], object]] = {
    **FIELD_SEARCHES,
    'ranking': lambda store: store.ranking,
    'catalog_version': lambda store: store.catalog_version(),
    'read_catalog': lambda store: store.read_catalog(),
    'replace_catalog': lambda store: store.replace_catalog('{"a": 1}', store.catalog_version()),
    'create': lambda store: store.create('1' * 32, layout()),
    'write': lambda store: store.write(BUILD, SAMPLE),
    'finish': lambda store: store.finish(BUILD),
    'compact': lambda store: store.compact(BUILD),
    'remove': lambda store: store.remove(BUILD),
    'counts': lambda store: store.counts(BUILD),
    'read': lambda store: store.read(BUILD, [RecordId('K1', 's')]),
    'scan': lambda store: list(store.scan(BUILD)),
    'embedded': lambda store: list(store.embedded(BUILD)),
    'total': lambda store: store.total(BUILD, ['alpha'], 'alpha', Filter()),
    'require_vectors': lambda store: store.require_vectors(BUILD),
}


def test_a_stored_record_is_read_as_it_was_written() -> None:
    pretended = Pretended()
    _ = prepared(pretended)
    first = FieldRow(kind=0, text='alpha', words=None, name='alpha', vector=None)
    second = FieldRow(kind=2, text='Beta 2', words=None, name=None, vector=None)
    stored = {
        'payload': '{"a": 1}',
        'fields': [[0, 'alpha', 'alpha'], [2, 'Beta 2', None]],
        'attributes': {'status': ['live', 'old'], 'type': []},
    }
    honest = full(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        status, content = honest(method, path, body)
        return status, content.replace(json.dumps(STORED).encode(), json.dumps(stored).encode())

    assert list(OpenSearchStore(send, 'terms').scan(BUILD)) == [
        RecordRow(
            id=RecordId('K1', 's'),
            payload='{"a": 1}',
            fields=(first, second),
            attributes={'status': ('live', 'old'), 'type': ()},
        )
    ]


def test_an_answer_for_fewer_documents_than_asked_does_not_say_that_a_record_is_missing() -> None:
    pretended = Pretended()
    _ = prepared(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        return answer(200, {'docs': []}) if '/_mget' in path else pretended.send(method, path, body)

    with pytest.raises(IndexStorageError, match='answered for 0 of 2 documents'):
        _ = OpenSearchStore(send, 'terms').read(BUILD, [RecordId('K1', 's')])


def answers_to(name: str, number: int = -1, way: tuple[str | int, ...] = (), new: object = None) -> list[bytes]:
    """What the server says while an operation runs. One value of the answer with this number is another one."""
    pretended = Pretended()
    _ = prepared(pretended)
    honest, answers = full(pretended), list[bytes]()

    def send(method: str, path: str, body: bytes | None) -> Answer:
        status, content = honest(method, path, body)
        answers.append(content)
        return status, changed(content, way, new) if len(answers) == number + 1 else content

    with suppress(SemanticIndexError):
        _ = ASKED[name](OpenSearchStore(send, 'terms'))
    return answers


@pytest.mark.usefixtures('naps')
@pytest.mark.parametrize('name', ASKED)
def test_an_answer_of_another_form_is_an_error_of_the_package_and_never_one_of_python(name: str) -> None:
    """Each value of each answer is taken away once, and once replaced by one of each other type."""
    given = answers_to(name)

    assert given
    for number, content in enumerate(given):
        for way, new in itertools.product(places(json.loads(content)), (..., None, 'zz', 7, -1.5, True, [], {})):
            _ = answers_to(name, number, way, new)


@pytest.mark.parametrize('score', [math.nan, math.inf, True, '1.5', None], ids=str)
def test_a_field_whose_score_is_no_number_is_damage(score: object) -> None:
    pretended = Pretended()
    _ = prepared(pretended)
    honest = full(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        status, content = honest(method, path, body)
        return status, content.replace(b'"_score": 1.5', f'"_score": {json.dumps(score)}'.encode())

    with pytest.raises(IndexStorageError, match='A stored record is damaged'):
        _ = list(OpenSearchStore(send, 'terms').words(BUILD, ['alpha'], Filter()))


def test_a_search_without_words_asks_for_no_words() -> None:
    pretended = Pretended()
    _ = prepared(pretended)

    _ = OpenSearchStore(full(pretended), 'terms').candidates(BUILD, [], pack([1.0, 0.0, 0.0]), Filter())

    searched = [json.loads(body or b'') for _, path, body in pretended.sent if '/_search' in path]
    assert len(searched) == 2, 'the records with the best vectors, and then their fields'


@pytest.mark.parametrize('kind', [lambda content: content.decode(), bytearray], ids=['text', 'bytearray'])
def test_an_answer_can_be_a_text_or_a_bytearray(kind: Callable[[bytes], Any]) -> None:
    pretended = Pretended()
    _ = prepared(pretended)

    def send(method: str, path: str, body: bytes | None) -> Any:
        status, content = pretended.send(method, path, body)
        return status, kind(content)

    assert OpenSearchStore(send, 'terms').read_catalog() == store_on(pretended).read_catalog()
    assert store_on(pretended).read_catalog() is not None


@pytest.mark.parametrize(
    'wrong', [None, 200, (200,), (200, None), ('200', b'{}'), (200, {}), (200, b'{}', 1), [None, b'{}']], ids=str
)
def test_what_send_returns_must_be_a_status_and_bytes(wrong: Any) -> None:
    store = OpenSearchStore(lambda _method, _path, _body: wrong, 'terms')

    with pytest.raises(IndexStorageError, match='send must return a status and the bytes') as refused:
        _ = store.read_catalog()

    assert refused.value.location is not None


@pytest.mark.parametrize('kind', [ValueError, TypeError, KeyError, RuntimeError])
def test_an_error_of_send_that_is_none_of_the_network_reaches_the_caller_unchanged(kind: type[Exception]) -> None:
    error = kind('a bug of the function')

    def send(_method: str, _path: str, _body: bytes | None) -> Answer:
        raise error

    with pytest.raises(kind) as raised:
        _ = OpenSearchStore(send, 'terms').read_catalog()

    assert raised.value is error


def test_the_error_for_an_answer_of_another_form_says_so_and_quotes_nothing() -> None:
    pretended = Pretended()
    _ = prepared(pretended)
    secret = {'hits': {'hits': [{'sort': ['zebra'], '_score': 1.5}]}}

    def send(method: str, path: str, body: bytes | None) -> Answer:
        return answer(200, NOTHING_FOUND | secret) if '/_search' in path else pretended.send(method, path, body)

    with pytest.raises(IndexStorageError, match='gave an answer of another form') as refused:
        _ = OpenSearchStore(send, 'terms').exact(BUILD, 'alpha', Filter(), EVERY)

    assert 'zebra' not in shown(refused.value)
    assert refused.value.__context__ is not None


class DefectError(ValueError):
    """An error of the caller's own function."""


def test_an_error_of_send_reaches_each_of_several_threads_unchanged() -> None:
    """One store serves all of them, and each has an error of its own."""

    def send(_method: str, path: str, _body: bytes | None) -> Answer:
        raise DefectError(path)

    store = OpenSearchStore(send, 'terms')

    def ask(_: int) -> type[BaseException]:
        try:
            found = store.read_catalog()
        except Exception as error:
            return type(error)
        raise AssertionError(found)

    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(8) as pool:
            assert set(pool.map(ask, range(4_000))) == {DefectError}
    finally:
        sys.setswitchinterval(before)


def test_a_store_keeps_nothing_of_an_error_of_send() -> None:
    """Which holds all that the failed call held, such as a password."""

    def send(_method: str, _path: str, _body: bytes | None) -> Answer:
        raise DefectError

    store = OpenSearchStore(send, 'terms')
    with pytest.raises(DefectError) as raised:
        _ = store.read_catalog()
    kept = weakref.ref(raised.value)

    del raised
    _ = gc.collect()

    assert kept() is None
    assert store.window == 1000


@pytest.mark.parametrize(
    'stored',
    [
        STORED | {'fields': [[0, 'a\ud800', None]]},
        STORED | {'fields': [[0, 'alpha', 'a\0']]},
        STORED | {'attributes': {'status': ['\udc00']}},
        STORED | {'payload': '"\ud800"'},
    ],
    ids=['text', 'name', 'attribute', 'payload'],
)
def test_a_stored_text_that_no_build_accepts_is_damage(stored: object) -> None:
    pretended = Pretended()
    _ = prepared(pretended)
    honest = full(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        status, content = honest(method, path, body)
        return status, content.replace(json.dumps(STORED).encode(), json.dumps(stored).encode())

    with pytest.raises(IndexStorageError, match='damaged'):
        _ = list(OpenSearchStore(send, 'terms').scan(BUILD))
