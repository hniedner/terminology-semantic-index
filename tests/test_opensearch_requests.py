"""What the OpenSearch store sends and how it takes the answers, on a server that is only pretended.

For what a real server does not do on demand: an old version, a missing plugin, a full queue, a proxy that answers with
a page. ``test_opensearch_store`` holds everything that a real server can show.

The pretended server answers by the kind of a path. It keeps indexes and documents, and it knows nothing about
searches: each one finds nothing. ``Keeping`` also keeps the documents of builds and evaluates simple searches.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from enum import Enum
import gc
from hashlib import sha256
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
from typing import override
from urllib.parse import parse_qs
from urllib.parse import unquote
from urllib.parse import urlsplit
import uuid
import weakref

import pytest

from index_subject import CHANGES
from index_subject import FILTERS
from index_subject import HIDDEN
from index_subject import HIDDEN_LATER
from index_subject import NOT_RETIRED
from index_subject import PLACES
from index_subject import PROFILE
from index_subject import RELEASE
from index_subject import SEARCHES
from index_subject import WITHOUT_VALUES
from index_subject import Limited
from index_subject import Moment
from index_subject import answers
from index_subject import answers_during
from index_subject import answers_of_the_store
from index_subject import answers_while_hidden
from index_subject import checked
from index_subject import not_refused
from index_subject import opened
from index_subject import record as source_record
from index_subject import records
from index_subject import right_answers
from index_subject import served
from index_subject import with_attributes
from index_subject import without_attributes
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
from terminology_semantic_index import opensearch_compact
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import SemanticIndexError
from terminology_semantic_index.errors import StoreTimeoutError
from terminology_semantic_index.fusion import MODES
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.opensearch_requests import PAUSES
from terminology_semantic_index.opensearch_requests import divided
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import CatalogConflictError
from terminology_semantic_index.store import FieldRow
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import PageFields
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.store import RecordRow
from terminology_semantic_index.store import StoredCatalog

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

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


def as_text(value: object) -> object:
    """A setting as a server gives it back."""
    if isinstance(value, list):
        return [as_text(one) for one in cast('list[object]', value)]
    return json.dumps(value) if isinstance(value, bool) else str(value)


# What holds for a setting that nobody set.
DEFAULTS = {
    'index.max_result_window': '10000',
    'index.max_terms_count': '65536',
    'index.max_script_fields': '32',
    'index.mapping.total_fields.limit': '1000',
    'index.mapping.depth.limit': '20',
    'index.mapping.field_name_length.limit': '50000',
    'index.refresh_interval': '1s',
}
# What a server adds to every index by itself.
ADDED = {
    'index.number_of_shards': '1',
    'index.number_of_replicas': '1',
    'index.replication.type': 'DOCUMENT',
    'index.uuid': 'Yb0fWqbHQ4iGZy0v7dPx2A',
    'index.creation_date': '1760000000000',
    'index.version.created': '136387927',
}


def nested(settings: dict[str, Any]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for name, value in settings.items():
        *path, last = name.split('.')
        place = found
        for part in path:
            place = place.setdefault(part, {})
            if not isinstance(place, dict):
                break  # a name that is also the start of another one has no nested form
        else:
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
    routings: dict[tuple[str, str], str | None] = field(default_factory=dict[tuple[str, str], str | None])
    # The documents that were loaded whole for an answer, also for one part of them.
    loaded: list[str] = field(default_factory=list[str])
    requests: itertools.count[int] = field(default_factory=itertools.count)
    # An index template of an operator, which changes the body of each new index.
    template: Callable[[str, dict[str, Any]], None] = lambda _name, _body: None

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
        shards = {'0': [{'routing': {'primary': True}, 'seq_no': {'max_seq_no': last}}]}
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
        self.template(name, body)
        self.indexes[name] = body
        self.aliases |= dict.fromkeys(body.get('aliases', {}), name)
        return answer(200, {**DONE, 'index': name})

    def _whole(self, method: str, name: str, query: dict[str, str]) -> Answer:
        if method == 'DELETE':
            del self.indexes[name]
            return answer(200, DONE)
        settings: dict[str, Any] = ADDED | {'index.provided_name': name}
        settings |= {key: as_text(value) for key, value in flat(self.indexes[name].get('settings', {})).items()}
        if self.replication is not None:
            settings['index.replication.type'] = self.replication
        shown = settings if query.get('flat_settings') == 'true' else nested(settings)
        mappings = self.indexes[name].get('mappings', {})
        found: dict[str, Any] = {'settings': shown, 'mappings': mappings, 'aliases': {}}
        if query.get('include_defaults') == 'true':
            unset = {key: value for key, value in DEFAULTS.items() if key not in settings}
            found['defaults'] = unset if query.get('flat_settings') == 'true' else nested(unset)
        return answer(200, {name: found})

    def _document(self, method: str, name: str, rest: list[str], query: dict[str, str], body: bytes | None) -> Answer:
        number = rest[1] if len(rest) > 1 else uuid.uuid4().hex
        held = self.documents.get((name, number))
        if method in ('GET', 'HEAD'):
            if held is None:
                return answer(404, {'_index': name, '_id': number, 'found': False})
            return self._shown(name, number, query)
        creates = rest[0] == '_create' or query.get('op_type') == 'create'
        stale = 'if_seq_no' in query and (held is None or int(query['if_seq_no']) != held[0])
        if (creates and held is not None) or stale:
            return failure(409, 'version_conflict_engine_exception')
        sequence = 0 if held is None else held[0] + 1
        self.documents[name, number] = sequence, json.loads(body or b'{}')
        self.routings[name, number] = query.get('routing')
        written = {'_index': name, '_id': number, '_seq_no': sequence, '_primary_term': 1, '_shards': SHARDS}
        return answer(201, {**written, 'result': 'created'})

    def _shown(self, name: str, number: str, query: dict[str, str]) -> Answer:
        sequence, source = self.documents[name, number]
        found = {'_index': name, '_id': number, 'found': True, '_seq_no': sequence, '_primary_term': 1}
        whole, routing = query.get('_source') != 'false', self.routings[name, number]
        if routing is not None and (whole or query.get('stored_fields') == '_routing'):
            found['_routing'] = routing
        if whole:
            self.loaded.append(number)
            found['_source'] = source
        return answer(200, found)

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


@pytest.mark.parametrize('wrong', [None, 'http://localhost:9200'], ids=str)
def test_what_is_no_function_is_refused_as_send_at_once(wrong: Any) -> None:
    with pytest.raises(ValueError, match='`send` must be a function'):
        _ = OpenSearchStore(wrong, 'terms')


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
    'segment-replication': ({'replication': 'SEGMENT'}, 'by segment replication'),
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
    switched = [False]
    keeping, _ = kept(SAMPLE)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if switched[0] and b'"script"' in (body or b''):
            return result
        return keeping.send(method, path, body)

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
            return answer(200, NOTHING_FOUND | {'hits': {'hits': [{'sort': ['K1\0s', 100]}]}})
        if '/_mget' in path:
            [name] = json.loads(body or b'')['ids']
            return answer(200, {'docs': [{'_id': name, 'found': True, '_source': {'stored': stored}}]})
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

    _ = OpenSearchStore(full(pretended), 'terms').candidates(BUILD, [], pack([3.0, 0.0, 4.0]), Filter())

    [first, *_] = [json.loads(body) for _, _, body in pretended.sent if body and b'"script_score"' in body]
    assert first['query']['script_score']['script']['params']['q'] == pytest.approx(asked, rel=1e-12)


def finding(pretended: Pretended, records: Sequence[str | None], kind: int) -> Callable[..., Answer]:
    """Every search finds one field of each record: first as the best of its record, then with its place."""

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if '/_search' not in path:
            return pretended.send(method, path, body)
        if b'"script_fields"' in (body or b''):  # the look at one vector before the first search by meaning
            return answer(200, NOTHING_FOUND | {'hits': {'hits': [{'fields': {'vector': [[1.0, 0.0, 0.0]]}}]}})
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
    stored = {'payload': '{}', 'attributes': {}, 'fields': []}

    def send(method: str, path: str, body: bytes | None) -> Answer:
        pretended.sent.append((method, path, body))
        asked = json.loads(body or b'{}')
        if '/_mget' in path:
            return answer(
                200, {'docs': [{'_id': one, 'found': True, '_source': {'stored': stored}} for one in asked['ids']]}
            )
        if '/_search' not in path:
            return pretended.send(method, path, body)
        hits = [{'sort': [f'K{at:05}\0s', 100]} for at in range(asked['size'])]
        return answer(200, NOTHING_FOUND | {'hits': {'hits': hits}})

    with pytest.raises(IndexStorageError, match='same part of an answer'):
        for _ in itertools.islice(OpenSearchStore(send, 'terms').scan(BUILD), 100_000):
            pass

    assert len(pretended.sent) < 50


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


def limit_of_the_server(kind: str, reason: str | None, status: int = 500) -> Answer:
    """As 3.10.1 answered a search when `search.default_search_timeout` or `search.cancel_after_time_interval` struck."""
    cause = {'type': kind, 'reason': reason}
    error = {'type': 'search_phase_execution_exception', 'reason': 'all shards failed', 'root_cause': [cause]}
    return answer(status, {'error': error, 'status': status})


def failed_shard(kind: str, reason: str | None) -> Answer:
    """The cause stands only with the shard that failed."""
    shard = {'shard': 0, 'index': 'terms', 'reason': {'type': kind, 'reason': reason}}
    error = {'type': 'search_phase_execution_exception', 'reason': 'all shards failed', 'root_cause': []}
    return answer(500, {'error': error | {'failed_shards': [shard]}, 'status': 500})


LIMITS_OF_THE_SERVER = {
    'default-timeout-of-a-fetch': limit_of_the_server('fetch_phase_execution_exception', 'Time exceeded'),
    'default-timeout-of-totals': limit_of_the_server('aggregation_execution_exception', 'Time exceeded'),
    'time-exceeded-in-a-shard': failed_shard('time_exceeded_exception', None),
    'time-exceeded-alone': answer(500, {'error': {'type': 'time_exceeded_exception', 'reason': None}, 'status': 500}),
    'default-timeout': limit_of_the_server('query_phase_execution_exception', 'Time exceeded'),
    'cancelled': limit_of_the_server(
        'task_cancelled_exception', 'cancelled task with reason: Cancellation timeout of 1ms is expired'
    ),
    # As 3.10.1 answers if the limit comes while the documents of a page are read.
    'cancelled-in-the-fetch-phase': answer(
        500,
        {
            'error': {
                'root_cause': [],
                'type': 'search_phase_execution_exception',
                'reason': '',
                'phase': 'fetch',
                'grouped': True,
                'failed_shards': [],
                'caused_by': {'type': 'task_cancelled_exception', 'reason': 'request has been terminated'},
            },
            'status': 500,
        },
    ),
    # As a server answers that is older than 3.10.
    'time-exceeded': limit_of_the_server('time_exceeded_exception', None),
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
    'time-exceeded': ('time_exceeded_exception', None, 'search.default_search_timeout'),
    'clauses': (
        'query_shard_exception',
        'failed to create query: maxClauseCount is set to 5',
        'indices.query.bool.max_clause_count',
    ),
    'terms': (
        'query_shard_exception',
        'failed to create query: The number of terms [6] used in the Terms Query request has exceeded the allowed '
        'maximum of [3]. This maximum can be set by changing the [index.max_terms_count] index level setting.',
        'index.max_terms_count',
    ),
    'script-fields': (
        'illegal_argument_exception',
        'Trying to retrieve too many script_fields. Must be less than or equal to: [0] but was [1]. This limit can be '
        'set by changing the [index.max_script_fields] index level setting.',
        'index.max_script_fields',
    ),
}


@pytest.mark.parametrize(('kind', 'reason', 'setting'), ADVICE.values(), ids=ADVICE)
def test_a_limit_of_an_operator_is_named_with_its_setting(kind: str, reason: str | None, setting: str) -> None:
    status = 400 if kind in {'query_shard_exception', 'illegal_argument_exception'} else 500

    with pytest.raises(IndexStorageError, match=re.escape(setting)) as failed:
        _ = answering(limit_of_the_server(kind, reason, status)).read_catalog()

    assert kind in str(failed.value)
    assert reason is None or reason not in str(failed.value)


@pytest.mark.parametrize('late', LIMITS_OF_THE_SERVER.values(), ids=LIMITS_OF_THE_SERVER)
def test_a_refusal_that_names_a_time_limit_is_a_timeout_and_the_other_way_round(late: Answer) -> None:
    """One place decides, so that the text and the code never disagree. A proxy has no such setting."""
    with pytest.raises(StoreTimeoutError) as failed:
        _ = answering(late).read_catalog()

    is_of_a_proxy = late[1] == b'<html>'
    assert ('the time limit search.' in str(failed.value)) is not is_of_a_proxy


def test_a_search_that_a_person_cancelled_is_stopped_and_names_no_setting() -> None:
    with pytest.raises(StoreTimeoutError) as failed:
        _ = answering(limit_of_the_server('task_cancelled_exception', 'by user request')).read_catalog()

    assert 'search.' not in str(failed.value)


@pytest.mark.parametrize(
    'reason', ['No field [Time exceeded] or time_exceeded_exception', 'No field [Cancellation timeout]']
)
def test_a_query_that_only_quotes_the_words_of_a_time_limit_is_no_timeout(reason: str) -> None:
    late = limit_of_the_server('query_shard_exception', reason, 400)

    with pytest.raises(IndexStorageError) as failed:
        _ = answering(late).read_catalog()

    assert failed.value.code == 'storage'
    assert 'time limit' not in str(failed.value)


def test_an_index_whose_mapping_is_blocked_names_the_setting() -> None:
    pretended = Pretended()
    store = finished(pretended)
    blocked = failure(403, 'cluster_block_exception', 'index [terms] blocked by: [FORBIDDEN/9/index metadata (api)];')

    def send(method: str, path: str, body: bytes | None) -> Answer:
        return blocked if '/_mapping' in path else pretended.send(method, path, body)

    require_as_made(store)
    with pytest.raises(IndexStorageError, match=r'index\.blocks\.metadata'):
        require_as_made(OpenSearchStore(send, 'terms'))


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
    with pytest.raises(IndexStorageError, match='has lost its catalog') as failed:
        _ = store.read_catalog()
    names_its_place_once(failed.value)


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

    with pytest.raises(IndexStorageError, match='failed on a copy') as raised:
        _ = OpenSearchStore(send, 'terms').read_catalog()
    names_its_place_once(raised.value)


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


def test_many_records_of_one_name_take_one_request_for_them_and_one_more() -> None:
    fields = [[f'K{at:04}\0s', 0, 1, 1] for at in range(700)]
    sizes = list[int]()

    def send(_method: str, _path: str, body: bytes | None) -> Answer:
        sizes.append(json.loads(body or b'{}')['size'])
        hits = [{'_id': str(one[:2]), 'sort': one} for one in fields[: sizes[-1]]]
        return answer(200, {'timed_out': False, '_shards': SHARDS, 'hits': {'hits': hits}})

    found = OpenSearchStore(send, 'terms').exact(BUILD, 'alpha', Filter(), 600)

    assert list(found) == [RecordId(f'K{at:04}', 's') for at in range(600)]
    assert sizes == [601]


def test_a_catalog_that_another_process_writes_at_this_moment_is_read() -> None:
    written = {'found': True, '_routing': 'v', '_seq_no': 0, '_primary_term': 1}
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


@pytest.mark.parametrize('fault', ['timeout', 'shard', 'truncated', 'missing'])
def test_open_search_completion_refuses_an_incomplete_second_page(fault: str) -> None:
    head = 'a' * 256
    keeping, _ = kept([completion_record(position, f'{head}{position:04}') for position in range(160)])
    searches: list[dict[str, Any]] = []

    def send(method: str, path: str, body: bytes | None) -> Answer:
        asked = json.loads(body or b'{}')
        if '/_search' not in path or asked.get('sort', [None])[:1] != ['name_prefix']:
            return keeping.send(method, path, body)
        searches.append(asked)
        status, content = keeping.send(method, path, body)
        if 'search_after' not in asked:
            return status, content
        return incomplete_name_answer(fault, status, content)

    expected = StoreTimeoutError if fault == 'timeout' else IndexStorageError
    with pytest.raises(expected):
        _ = OpenSearchStore(send, 'terms').complete_names(BUILD, head, Filter(), 2)
    assert len(searches) == 2 and 'search_after' in searches[-1]


def incomplete_name_answer(fault: str, status: int, content: bytes) -> Answer:
    if fault == 'missing':
        return failure(404, 'index_not_found_exception')
    found = json.loads(content)
    if fault == 'timeout':
        found['timed_out'] = True
    elif fault == 'shard':
        found['_shards'] = SHARDS | {'failed': 1, 'successful': 0}
    else:
        found['hits']['hits'].pop()
    return answer(status, found)


def test_open_search_completion_finishes_an_equal_head_across_requests_before_limiting() -> None:
    head = 'a' * 256
    keeping, _ = kept([completion_record(position, f'{head}{159 - position:04}') for position in range(160)])
    after: list[list[object]] = []

    def send(method: str, path: str, body: bytes | None) -> Answer:
        asked = json.loads(body or b'{}')
        if '/_search' in path and asked.get('sort', [None])[:1] == ['name_prefix'] and 'search_after' in asked:
            after.append(asked['search_after'])
        return keeping.send(method, path, body)

    found = OpenSearchStore(send, 'terms').complete_names(BUILD, head, Filter(), 2)
    assert [row.record.key for row in found] == ['K0159', 'K0158']
    assert after


def test_open_search_completion_detects_a_missing_advertised_keyword() -> None:
    # The affected name is outside the initial sample of records used for the masking probe.
    keeping, _ = kept([completion_record(position, f'alpha {position:04}') for position in range(32)])
    fields = [one for one in keeping.builds[f'terms-{BUILD}'].values() if one['role'] == 'field']
    target = max(fields, key=lambda one: one['record'])
    _ = target.pop('name_prefix', None)

    with pytest.raises(IndexStorageError, match='name completion'):
        _ = OpenSearchStore(keeping.send, 'terms').complete_names(BUILD, 'a', Filter(), 2)


def test_open_search_completion_keeps_its_capability_during_readiness() -> None:
    keeping, _ = kept([completion_record(0, 'alpha')])
    store = OpenSearchStore(keeping.send, 'terms')
    expected = store.complete_names(BUILD, 'a', Filter(), 2)
    assert [row.text for row in expected] == ['alpha']

    class ReadinessStarts(set[str]):
        @override
        def __contains__(self, value: object, /) -> bool:
            found = super().__contains__(value)
            if found:
                # Another thread begins a readiness check between membership lookups.
                self.discard(cast('str', value))
            return found

    checked = store._completion_checked  # pyright: ignore[reportPrivateUsage]
    store._completion_checked = ReadinessStarts(checked)  # pyright: ignore[reportPrivateUsage]
    assert store.complete_names(BUILD, 'a', Filter(), 2) == expected


def test_open_search_completion_of_a_legacy_build_only_reads_its_mapping() -> None:
    keeping, _ = kept([completion_record(0, 'alpha')])
    name = f'terms-{BUILD}'
    made = keeping.pretended.indexes[name]['mappings']
    del made['_meta']['name_completion'], made['properties']['name_prefix']
    for document in keeping.builds[name].values():
        _ = document.pop('name_prefix', None)
    requests: list[tuple[str, str]] = []

    def send(method: str, path: str, body: bytes | None) -> Answer:
        requests.append((method, path))
        return keeping.send(method, path, body)

    with pytest.raises(IndexCapabilityError, match='build again'):
        _ = OpenSearchStore(send, 'terms').complete_names(BUILD, 'a', Filter(), 2)
    assert requests == [('GET', f'/{name}/_mapping')]


def test_open_search_completion_checks_again_after_failed_readiness() -> None:
    keeping, _ = kept([completion_record(0, 'alpha')])
    store = OpenSearchStore(keeping.send, 'terms')
    assert store.complete_names(BUILD, 'a', Filter(), 2)
    [field_doc] = [doc for doc in keeping.builds[f'terms-{BUILD}'].values() if doc['role'] == 'field']
    del field_doc['name_prefix']

    with pytest.raises(IndexStorageError, match='name completion'):
        store.require_as_made(BUILD)
    with pytest.raises(IndexStorageError, match='name completion'):
        _ = store.complete_names(BUILD, 'a', Filter(), 2)


@pytest.mark.parametrize('hidden', [False, True], ids=['shown', 'masked'])
def test_the_first_names_of_a_build_can_come_after_the_records_that_a_check_looks_at(hidden: bool) -> None:
    without = [record(f'K{position:04}', cell(f'text {position}')) for position in range(20)]
    keeping, _ = kept([*without, completion_record(20, 'alpha')])
    store = OpenSearchStore(keeping.send, 'terms')
    if not hidden:
        assert [row.text for row in store.complete_names(BUILD, 'a', Filter(), 2)] == ['alpha']
        return

    keeping.hiding = MASKED, ('name_prefix',)
    with pytest.raises(IndexCapabilityError, match='`name_prefix`'):
        store.require_as_made(BUILD)
    with pytest.raises(IndexCapabilityError, match='`name_prefix`'):
        _ = store.complete_names(BUILD, 'a', Filter(), 2)


def completion_record(position: int, name: str) -> RecordRow:
    return record(f'K{position:04}', cell(name, name=name, searched=False))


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


def test_only_a_read_of_the_catalog_loads_it() -> None:
    """It holds the reports of all evaluations, and each search asks twice for its version."""
    pretended = Pretended()
    store = store_on(pretended)

    first = store.replace_catalog('first', None)
    assert store.catalog_version() == first
    second = store.replace_catalog('second', first)
    assert store_on(pretended).catalog_version() == second
    assert pretended.loaded == []

    assert store.read_catalog() == StoredCatalog(second, 'second')
    assert pretended.loaded == ['catalog']


def test_a_catalog_that_a_candidate_wrote_has_its_version_and_can_be_replaced() -> None:
    pretended = Pretended()
    store = store_on(pretended)
    _ = store.replace_catalog('first', None)
    body = json.dumps({'format': 1, 'version': 'theirs', 'document': 'second'}).encode()
    _ = pretended.send('PUT', '/terms-catalog-write/_doc/catalog?if_seq_no=0&if_primary_term=1', body)

    assert store.catalog_version() == 'theirs'
    assert store.read_catalog() == StoredCatalog('theirs', 'second')
    third = store.replace_catalog('third', 'theirs')

    pretended.loaded.clear()
    assert (store.catalog_version(), pretended.loaded) == (third, [])


@pytest.mark.parametrize('version', [{}, {'version': 'later'}], ids=['no-version', 'version'])
def test_a_catalog_of_a_later_format_without_a_routing_is_told_as_that(version: dict[str, str]) -> None:
    pretended = Pretended()
    store = store_on(pretended)
    _ = store.replace_catalog('first', None)
    body = json.dumps({'format': 2, **version}).encode()
    _ = pretended.send('PUT', '/terms-catalog-write/_doc/catalog', body)

    for ask in (store.catalog_version, store.read_catalog):
        with pytest.raises(IndexCompatibilityError, match=r'^OpenSearch indexes terms-\* has format 2') as refused:
            _ = ask()
        assert refused.value.code == 'unsupported_format'


def removed_after(request: int) -> tuple[OpenSearchStore, Pretended]:
    """A store on a server that loses the other build after this request, counted from 1."""
    pretended = Pretended()
    _ = prepared(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        result = pretended.send(method, path, body)
        if len(pretended.sent) == request:
            del pretended.indexes[f'terms-{OTHER_BUILD}']
        return result

    return OpenSearchStore(send, 'terms'), pretended


@pytest.mark.parametrize('request_number', [1, 2, 3])
def test_a_build_that_is_removed_while_its_index_is_made_is_gone(request_number: int) -> None:
    store, pretended = removed_after(request_number)

    with pytest.raises(BuildGoneError, match=OTHER_BUILD):
        store.create(OTHER_BUILD, layout())

    assert len(pretended.sent) > request_number, 'the store did not ask again'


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


def test_an_overloaded_merge_reports_the_refusal_and_leaves_the_completed_build_readable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keeping, _ = kept(SAMPLE)
    monkeypatch.setattr(opensearch_compact, 'WORTH', 0)
    merging = Merging(before=[[copy()]], merge=failure(429, 'es_rejected_execution_exception'))

    def send(method: str, path: str, body: bytes | None) -> Answer:
        request = urlsplit(path).path.removeprefix(f'/{INDEX}/')
        if request in ('_flush', '_stats/segments', '_forcemerge'):
            return merging.send(method, path, body)
        return keeping.send(method, path, body)

    store = OpenSearchStore(send, 'terms')
    with pytest.raises(IndexStorageError, match='429 es_rejected_execution_exception') as failed:
        store.compact(BUILD)

    assert failed.value.code == 'store_overloaded'
    assert 'The merge did not succeed on every copy' in str(failed.value)
    requires_the_requests(failed.value)
    assert store.read(BUILD, [row.id for row in SAMPLE]) == {row.id: row.payload for row in SAMPLE}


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
        placed = ['K1\0s', 100] if 'bytes' in str(sort) else [1.5, 'K1\0s'] if len(sort) == 2 else ['K1\0s', 0, 0, 1]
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

    with pytest.raises(IndexStorageError, match='answered for 0 of 1 documents'):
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
    assert ['script_fields' in one for one in searched] == [True, False, False], (
        'one vector to see that nothing masks it, the records with the best vectors, and then their fields'
    )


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
    cause = refused.value.__context__
    assert cause is not None and f'({type(cause).__name__})' in str(refused.value)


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


# The indexes are as the store made them.

CATALOG_INDEX = 'terms-catalog'


def in_mapping(way: str, value: object) -> Callable[[dict[str, Any]], None]:
    """A change of one part of the mapping, or with ``...`` its removal."""

    def change(body: dict[str, Any]) -> None:
        *path, last = way.split('/')
        place = body['mappings']
        for part in path:
            place = place.setdefault(part, {})
        if value is ...:
            del place[last]
        else:
            place[last] = value

    return change


def in_settings(name: str, value: object) -> Callable[[dict[str, Any]], None]:
    def change(body: dict[str, Any]) -> None:
        body['settings'][name] = value

    return change


# The index, the change, and what the error has to name.
type Change = tuple[str, Callable[[dict[str, Any]], None], tuple[str, ...]]

CHANGED_BUILD: dict[str, Change] = {
    'ignore-above': (BUILD, in_mapping('properties/attributes/ignore_above', 8), ('attributes', 'ignore_above')),
    'norms': (BUILD, in_mapping('properties/words/norms', False), ('words', 'norms')),
    'copy-to': (BUILD, in_mapping('properties/words/copy_to', ['all_words']), ('words', 'copy_to')),
    # The value that was sent and the value that was found.
    'changed-value': (
        BUILD,
        in_mapping('properties/attributes/doc_values', True),
        ('attributes', 'doc_values', 'false', 'true'),
    ),
    'missing': (BUILD, in_mapping('properties/all_names', ...), ('all_names',)),
    'extra-field': (BUILD, in_mapping('properties/added', {'type': 'keyword'}), ('added',)),
    'dynamic-templates': (BUILD, in_mapping('dynamic_templates', [{'all': {}}]), ('dynamic_templates',)),
    'source-excludes': (BUILD, in_mapping('_source/excludes', ['stored.payload']), ('_source', 'excludes')),
    'date-detection': (BUILD, in_mapping('date_detection', False), ('date_detection',)),
    'catalog-ignore-above': (
        CATALOG_INDEX,
        in_mapping('properties/version/ignore_above', 8),
        ('version', 'ignore_above'),
    ),
    'catalog-extra-field': (CATALOG_INDEX, in_mapping('properties/added', {'type': 'keyword'}), ('added',)),
}
UNWANTED_SETTINGS: dict[str, tuple[object, tuple[str, ...]]] = {
    'index.append_only.enabled': (True, ()),
    'index.sort.field': (['record'], ()),
    'index.max_ngram_diff': (3, ()),
    'index.codec_of_another': ('other', ()),
    'index.similarity.default.type': ('boolean', ()),
    'index.number_of_routing_shards': (8, ()),
    'index.routing_partition_size': (2, ()),
    'index.plugins.index_state_management.rollover_alias': ('other', ()),
    'index.blocks.read_only_allow_delete': (True, ()),
    'index.max_terms_count': (7, ('65536', '7')),
    'index.default_pipeline': ('other', ('_none', 'other')),
    'index.translog.durability': ('async', ('request', 'async')),
}
CHANGED: dict[str, Change] = {
    **CHANGED_BUILD,
    **{
        f'{of}-{name}': (index, in_settings(name, value), (name, *values))
        for name, (value, values) in UNWANTED_SETTINGS.items()
        for of, index in (('build', BUILD), ('catalog', CATALOG_INDEX))
    },
}


def templated(index: str, change: Callable[[dict[str, Any]], None]) -> Pretended:
    """A server with a template for one index: that of the catalog, or that of the build with this id."""

    def template(name: str, body: dict[str, Any]) -> None:
        if name == (index if index == CATALOG_INDEX else f'terms-{index}'):
            change(body)

    return Pretended(template=template)


def requires_the_difference(error: SemanticIndexError, named: tuple[str, ...]) -> None:
    text = str(error)
    assert all(name.lower() in text.lower() for name in named), text
    assert 'template' in text, text
    assert text.count('The index terms-') == 1, text


@pytest.mark.parametrize(('index', 'change', 'named'), CHANGED.values(), ids=CHANGED)
def test_a_new_index_that_differs_from_what_was_sent_is_refused_before_it_is_used(
    index: str, change: Callable[[dict[str, Any]], None], named: tuple[str, ...]
) -> None:
    pretended = templated(index, change)

    with pytest.raises(IndexCapabilityError) as refused:
        begin(store_on(pretended))

    requires_the_difference(refused.value, named)
    assert pretended.bulks() == []
    if index == CATALOG_INDEX:
        assert pretended.documents == {}
        assert CATALOG_INDEX not in pretended.indexes, 'the refused catalog index stays'
        pretended.template = lambda _name, _body: None
        begin(store_on(pretended))
        assert store_on(pretended).read_catalog() is not None


def extra_field_in_the_catalog() -> Pretended:
    return templated(CATALOG_INDEX, in_mapping('properties/added', {'type': 'keyword'}))


def test_a_refused_catalog_index_of_a_creation_that_was_repeated_is_deleted() -> None:
    pretended = extra_field_in_the_catalog()

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if method == 'PUT' and path == f'/{CATALOG_INDEX}':
            _ = pretended.send(method, path, body)  # whose answer was lost
        return pretended.send(method, path, body)

    with pytest.raises(IndexCapabilityError):
        _ = OpenSearchStore(send, 'terms').replace_catalog('first', None)

    assert CATALOG_INDEX not in pretended.indexes


def written_by_another(pretended: Pretended) -> None:
    body = json.dumps({'format': 1, 'version': 'theirs', 'document': '{}'}).encode()
    _ = pretended.send('PUT', f'/{CATALOG_INDEX}-write/_doc/catalog?op_type=create', body)


def test_a_catalog_index_that_another_has_written_to_is_left_and_named() -> None:
    """Two first builds at the same time: the other one writes before this one has looked at the index."""
    pretended = extra_field_in_the_catalog()
    written: list[bool] = []

    def send(method: str, path: str, body: bytes | None) -> Answer:
        result = pretended.send(method, path, body)
        if method == 'PUT' and path == f'/{CATALOG_INDEX}' and not written:
            written.append(True)
            written_by_another(pretended)
        return result

    with pytest.raises(IndexCapabilityError, match=CATALOG_INDEX):
        _ = OpenSearchStore(send, 'terms').replace_catalog('second', None)

    assert CATALOG_INDEX in pretended.indexes
    assert [method for method, _, _ in pretended.sent if method == 'DELETE'] == []


@pytest.mark.parametrize('written', [False, True], ids=['empty', 'written'])
def test_a_catalog_index_that_another_made_is_refused_and_not_deleted(written: bool) -> None:
    body = {'mappings': {'properties': {}}, 'aliases': {f'{CATALOG_INDEX}-write': {}}}
    pretended = Pretended()
    _ = pretended.send('PUT', f'/{CATALOG_INDEX}', json.dumps(body).encode())
    if written:
        written_by_another(pretended)

    with pytest.raises(IndexCapabilityError, match=CATALOG_INDEX):
        _ = store_on(pretended).replace_catalog('first', None)

    assert CATALOG_INDEX in pretended.indexes
    assert len(pretended.documents) == int(written)


HARMLESS: dict[str, object] = {
    'index.number_of_replicas': '2',
    'index.auto_expand_replicas': '0-1',
    'index.version.upgraded': '136387927',
    'index.routing.allocation.include._tier_preference': 'data_content',
    'index.unassigned.node_left.delayed_timeout': '5m',
    'index.priority': '5',
    'index.hidden': True,
    'index.codec': 'zstd',
    'index.codec.compression_level': '3',
    'index.merge.policy.max_merged_segment': '4gb',
    'index.translog.sync_interval': '10s',
    'index.translog.flush_threshold_size': '256mb',
    'index.requests.cache.enable': False,
    'index.search.slowlog.threshold.query.warn': '10s',
    'index.indexing.slowlog.threshold.index.warn': '10s',
}


def harmless(_name: str, body: dict[str, Any]) -> None:
    """What says where and how copies are kept, or how the server logs, and notes of another in ``_meta``."""
    body['settings'] |= HARMLESS
    if 'refresh_interval' not in body['settings']['index']:
        body['settings']['index.refresh_interval'] = '30s'
    body['mappings'].setdefault('_meta', {})['owner'] = 'operator'
    if 'vector' in body['mappings']['properties']:
        body['mappings']['properties']['vector']['doc_values'] = True


def test_an_index_with_harmless_settings_of_an_operator_is_taken() -> None:
    pretended = Pretended(template=harmless)

    begin(store_on(pretended))

    assert set(pretended.indexes) == {CATALOG_INDEX, f'terms-{BUILD}'}


# A finished build.


def require_as_made(store: OpenSearchStore) -> None:
    assert hasattr(store, 'require_as_made'), 'the store cannot be asked whether a build is as it was made'
    cast('Any', store).require_as_made(BUILD)


def finished(pretended: Pretended) -> OpenSearchStore:
    store = prepared(pretended)
    store.finish(BUILD)
    pretended.sent.clear()
    return store


def of_an_older_candidate(body: dict[str, Any]) -> None:
    """No number of the size of a record, and limits that were left to the defaults of the server."""
    body['mappings']['properties'].pop('bytes', None)
    for name in [name for name in body['settings']['index'] if name.startswith(('max_', 'mapping.'))]:
        del body['settings']['index'][name]


def several(*changes: Callable[[dict[str, Any]], None]) -> Callable[[dict[str, Any]], None]:
    def change(body: dict[str, Any]) -> None:
        for one in changes:
            one(body)

    return change


IGNORE_ABOVE = in_mapping('properties/attributes/ignore_above', 8)
CHANGED_LATER: dict[str, tuple[Callable[[dict[str, Any]], None], str]] = {
    'changed-value': (in_mapping('properties/attributes/doc_values', True), 'doc_values'),
    'missing': (in_mapping('properties/all_names', ...), 'all_names'),
    'search-analyzer': (in_mapping('properties/all_words/search_analyzer', 'simple'), 'search_analyzer'),
    'norms': (in_mapping('properties/attributes/norms', True), 'norms'),
    'boost': (in_mapping('properties/words/boost', 3.0), 'boost'),
    'setting': (in_settings('index.max_terms_count', 5), 'index.max_terms_count'),
    'search-analyzer-of-the-name-nothing': (
        in_mapping('properties/all_words/search_analyzer', 'nothing'),
        'search_analyzer',
    ),
    'extra-in-an-older-build': (several(of_an_older_candidate, IGNORE_ABOVE), 'ignore_above'),
}


@pytest.mark.parametrize(('change', 'named'), CHANGED_LATER.values(), ids=CHANGED_LATER)
def test_a_finished_build_that_was_changed_is_refused(change: Callable[[dict[str, Any]], None], named: str) -> None:
    pretended = Pretended()
    store = finished(pretended)
    require_as_made(store)

    change(pretended.indexes[f'terms-{BUILD}'])

    with pytest.raises(SemanticIndexError, match=f'The index terms-{BUILD} .*{re.escape(named)}'):
        require_as_made(store)


def changed_in_its_life(body: dict[str, Any]) -> None:
    body['settings'] |= HARMLESS
    body['settings'] |= {name: value for name, (value, values) in UNWANTED_SETTINGS.items() if not values}
    body['settings'] |= {
        'index.blocks.write': True,
        'index.verified_before_close': True,
        'index.refresh_interval': '30s',
    }


LIMITS = {
    'index.max_result_window': 10_000,
    'index.max_terms_count': 65_536,
    'index.max_script_fields': 1,
}


def with_all_limits_at(factor: float) -> Callable[[dict[str, Any]], None]:
    return several(*(in_settings(name, int(least * factor)) for name, least in LIMITS.items()))


# What counts only while documents are written. Nothing writes to a finished build.
FOR_WRITING = {
    'index.translog.durability': 'async',
    'index.default_pipeline': 'of-an-operator',
    'index.final_pipeline': 'of-an-operator',
}


def extra_parameter(body: dict[str, Any]) -> None:
    assert 'bytes' in body['mappings']['properties'], 'a record does not say how large it is'
    IGNORE_ABOVE(body)


STILL_AS_MADE: dict[str, Callable[[dict[str, Any]], None]] = {
    'in-its-life': changed_in_its_life,
    'extra-parameter': extra_parameter,
    'raised-limits': with_all_limits_at(5),
    'for-writing': several(*(in_settings(name, value) for name, value in FOR_WRITING.items())),
    'older': several(of_an_older_candidate, in_mapping('properties/vector/doc_values', True)),
}


@pytest.mark.parametrize('change', STILL_AS_MADE.values(), ids=STILL_AS_MADE)
def test_a_finished_build_that_still_serves_as_made_is_taken(change: Callable[[dict[str, Any]], None]) -> None:
    pretended = Pretended()
    store = finished(pretended)
    body = pretended.indexes[f'terms-{BUILD}']
    body.update(deepcopy(body))

    change(body)

    require_as_made(store)


@pytest.mark.parametrize(('setting', 'least'), LIMITS.items(), ids=LIMITS)
def test_a_limit_of_a_finished_build_can_be_higher_and_not_lower(setting: str, least: int) -> None:
    pretended = Pretended()
    store = finished(pretended)
    body = pretended.indexes[f'terms-{BUILD}']
    in_settings(setting, str(least + 1))(body)
    require_as_made(store)

    in_settings(setting, str(least - 1))(body)

    told = f"{setting} is '{least - 1}', and the store needs at least {least}. Requests could fail, but no answer was wrong: setting it back is enough"
    with pytest.raises(IndexCapabilityError, match=re.escape(told)):
        require_as_made(store)


@pytest.mark.parametrize('index', [CATALOG_INDEX, BUILD])
def test_a_new_index_with_higher_limits_is_taken(index: str) -> None:
    limits = {
        **LIMITS,
        'index.max_script_fields': 32,
        'index.mapping.total_fields.limit': 1000,
        'index.mapping.depth.limit': 20,
    }
    raised = several(*(in_settings(name, 2 * least) for name, least in limits.items()))

    begin(store_on(templated(index, raised)))


@pytest.mark.parametrize(
    'change',
    [
        in_mapping('properties/role/null_value', 'nothing'),
        in_mapping('properties/nothing', 'nothing'),
        in_settings('index.sort.field', 'nothing'),
    ],
    ids=['parameter', 'field', 'setting'],
)
def test_what_a_template_adds_is_found_whatever_its_value_is(change: Callable[[dict[str, Any]], None]) -> None:
    with pytest.raises(IndexCapabilityError, match="is 'nothing', and the store set nothing"):
        begin(store_on(templated(BUILD, change)))


@pytest.mark.parametrize(
    ('change', 'told'),
    [
        (in_settings('index.max_ngram_diff', '5'), "index.max_ngram_diff is '5', and the store set nothing. Answers"),
        (in_mapping('properties/limit', {'type': 'long'}), 'and the store set nothing. Answers'),
    ],
    ids=['setting', 'field'],
)
def test_a_limit_that_was_added_is_told_as_every_other_addition(
    change: Callable[[dict[str, Any]], None], told: str
) -> None:
    with pytest.raises(IndexCapabilityError, match=re.escape(told)):
        begin(store_on(templated(BUILD, change)))


def test_only_a_limit_can_be_higher_than_what_the_store_set() -> None:
    with pytest.raises(IndexCapabilityError, match='number_of_shards'):
        begin(store_on(templated(BUILD, in_settings('index.number_of_shards', 2))))


def test_the_block_that_ends_a_build_is_no_difference() -> None:
    pretended = Pretended()
    store = prepared(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if path.endswith('/_block/write'):  # which a server then shows as a setting
            in_settings('index.blocks.write', 'true')(pretended.indexes[f'terms-{BUILD}'])
        return pretended.send(method, path, body)

    OpenSearchStore(send, 'terms').finish(BUILD)

    require_as_made(store)


@pytest.mark.parametrize('setting', FOR_WRITING)
def test_a_setting_for_writing_that_was_changed_during_the_build_ends_it(setting: str) -> None:
    pretended = Pretended()
    store = prepared(pretended)
    in_settings(setting, FOR_WRITING[setting])(pretended.indexes[f'terms-{BUILD}'])

    with pytest.raises(IndexCapabilityError, match=re.escape(setting)):
        store.finish(BUILD)


@pytest.mark.parametrize('status', [401, 403])
def test_a_reader_without_the_right_to_read_settings_is_told_which_right_it_needs(status: int) -> None:
    pretended = Pretended()
    _ = finished(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        forbidden = '/_settings' in path
        return failure(status, 'security_exception') if forbidden else pretended.send(method, path, body)

    with pytest.raises(IndexCapabilityError, match='indices:monitor/settings/get'):
        require_as_made(OpenSearchStore(send, 'terms'))


# A server that keeps the documents of builds.

NO_VALUE = 2**63 - 1


def held_values(document: dict[str, Any], name: str) -> list[Any]:
    value = document.get(name)
    values = cast('list[Any]', value if isinstance(value, list) else [value])
    if name in ('words', 'all_words'):
        return [word for text in values if text for word in str(text).split()]
    return [one for one in values if one is not None]


def matches(query: dict[str, Any], number: str, document: dict[str, Any]) -> bool:  # noqa: C901, PLR0911 - one per query
    [(kind, asked)] = query.items()
    if kind == 'bool':
        clauses: dict[str, list[dict[str, Any]]] = {}
        for name in ('filter', 'must', 'must_not', 'should'):
            one = asked.get(name, [])
            clauses[name] = one if isinstance(one, list) else [one]
        found = {name: [matches(one, number, document) for one in each] for name, each in clauses.items()}
        least = asked.get('minimum_should_match', 0 if clauses['filter'] or clauses['must'] else 1)
        needed = all(found['filter'] + found['must']) and not any(found['must_not'])
        return needed and (not clauses['should'] or sum(found['should']) >= least)
    if kind == 'exists':
        return bool(held_values(document, asked['field']))
    if kind in ('term', 'terms'):
        [(name, wanted)] = [(name, one) for name, one in asked.items() if name != 'boost']
        wanted = cast('dict[str, Any]', wanted).get('value') if isinstance(wanted, dict) else wanted
        wanted = cast('list[Any]', wanted if isinstance(wanted, list) else [wanted])
        return any(one in wanted for one in held_values(document, name))
    if kind == 'range':
        [(name, limits)] = asked.items()
        holds: dict[str, Callable[[Any, Any], bool]] = {
            'gt': lambda a, b: a > b,
            'gte': lambda a, b: a >= b,
            'lt': lambda a, b: a < b,
            'lte': lambda a, b: a <= b,
        }
        values = held_values(document, name)
        return any(all(holds[how](one, limit) for how, limit in limits.items()) for one in values)
    if kind == 'ids':
        return number in asked['values']
    if kind == 'script_score':
        return matches(asked['query'], number, document)
    assert kind in ('match_all', 'match_none'), f'the pretended server does not know the query {kind}'
    return kind == 'match_all'


def aggregated(asked: dict[str, Any], documents: list[dict[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for name, one in asked.items():
        if 'filter' in one:
            some = [each for each in documents if matches(one['filter'], '', each)]
            found[name] = {'doc_count': len(some)} | aggregated(one.get('aggs', {}), some)
        elif 'composite' in one:
            found[name] = record_buckets(one['composite'], documents)
        else:
            found[name] = {'value': float(sum(each.get(one['sum']['field'], 0) for each in documents))}
    return found


def record_buckets(asked: dict[str, Any], documents: list[dict[str, Any]]) -> dict[str, Any]:
    assert asked['sources'] == [{'record': {'terms': {'field': 'record'}}}]
    held = Counter(document['record'] for document in documents)
    after = asked.get('after', {}).get('record', '')
    keys = [key for key in sorted(held) if key > after][: asked['size']]
    return {'buckets': [{'key': {'record': key}, 'doc_count': held[key]} for key in keys]}


def parts_of_stored(source: object) -> list[str] | None:
    """The parts of what is stored that a ``_source`` filter asks for, or None for all of it."""
    if isinstance(source, dict):
        source = cast('dict[str, object]', source).get('includes')
    names = source.split(',') if isinstance(source, str) else source
    if not isinstance(names, list) or 'stored' in names:
        return None
    return [str(name).removeprefix('stored.') for name in cast('list[object]', names)]


# The two rules of the security plugin that hide a field, by their names in a role.
MASKED, FIELD_LEVEL = 'masked_fields', 'fls'
# The first one as OpenSearch 2.19.0 applies it to a vector.
OTHER_WIDTH = 'masked_fields of 2.19.0'
# The rule that hides documents. Its query stands in the place of the fields.
DOCUMENT_LEVEL = 'dls'


class Keeping:
    """A pretended server that also keeps the documents of builds, and evaluates ``_mget`` and searches.

    It scores nothing. ``hiding`` is a rule of the security plugin and the fields that it hides: by a masked one
    a document is found with `exists` and not with a value, and a hit is sorted by a hash; with field-level security it is
    as if no document had the field, and the mapping does not name it. A masked vector is as if no document had it, but
    the mapping names it (3.10.1), or has 16 other numbers (2.19.0). What a document stores is shown under each rule.
    ``pages`` holds, for each request that gave records, the size of what is stored of each, and ``given`` the names of
    the parts that the answers held. Document-level security hides the documents that its query does not find, and adds
    1 to the score of each hit, also if the query only filters.
    """

    def __init__(self) -> None:
        self.pretended: Pretended = Pretended()
        self.builds: dict[str, dict[str, dict[str, Any]]] = {}
        self.pages: list[list[int]] = []
        self.given: set[str] = set()
        self.requests: int = 0
        self.hiding: tuple[str, tuple[str, ...]] | None = None

    def _searched(self, index: str) -> list[tuple[str, dict[str, Any]]]:
        """The documents as a search sees them."""
        documents = [(number, one) for number, one in self.builds.get(index, {}).items() if self._is_shown(number, one)]
        if self.hiding is None or self.hiding[0] == DOCUMENT_LEVEL:
            return documents
        return [(number, one | self._disguised(one, *self.hiding)) for number, one in documents]

    def _document_rule(self) -> dict[str, Any] | None:
        is_one = self.hiding is not None and self.hiding[0] == DOCUMENT_LEVEL
        return json.loads(self.hiding[1][0]) if self.hiding is not None and is_one else None

    def _is_shown(self, number: str, document: dict[str, Any]) -> bool:
        rule = self._document_rule()
        return rule is None or matches(rule, number, document)

    def _score(self) -> float:
        return 1.0 if self._document_rule() is None else 2.0

    @staticmethod
    def _disguised(document: dict[str, Any], rule: str, fields: Sequence[str]) -> dict[str, Any]:
        """The hidden fields that the document has, as the user of the store has them."""
        held = {name: held_values(document, name) for name in fields if name in document}
        if rule == FIELD_LEVEL:
            return dict.fromkeys(held)
        vector = {'vector': [2.08e23] * 16 if rule == OTHER_WIDTH else None} if held.pop('vector', None) else {}
        hashed = {name: [sha256(one.encode()).hexdigest() for one in values] for name, values in held.items() if values}
        return vector | {name: values if name == 'attributes' else values[0] for name, values in hashed.items()}

    def send(self, method: str, path: str, body: bytes | None) -> Answer:
        self.requests += 1
        assert self.requests < 20_000, 'the store does not stop asking'
        parts = urlsplit(path)
        names = parts.path.split('/')[1:]
        if names[-1] == '_bulk':
            return self._keep(names[0].removesuffix('-write'), method, path, body or b'')
        if names[0] in self.pretended.indexes and names[1:] in (['_search'], ['_mget']):
            query = {name: values[0] for name, values in parse_qs(parts.query).items()}
            asked = json.loads(body or b'{}')
            if names[1] == '_search':
                return self._search(names[0], asked)
            return self._mget(names[0], asked, query.get('_source_includes', query.get('_source')))
        status, content = self.pretended.send(method, path, body)
        if method == 'DELETE':
            _ = self.builds.pop(names[0], None)
        return self._without_hidden(names, status, content)

    def _without_hidden(self, names: list[str], status: int, content: bytes) -> Answer:
        if names[1:] != ['_mapping'] or status != 200 or self.hiding is None or self.hiding[0] != FIELD_LEVEL:
            return status, content
        shown = json.loads(content)
        for name in self.hiding[1]:
            _ = shown[names[0]]['mappings']['properties'].pop(name, None)
        return answer(status, shown)

    def _keep(self, index: str, method: str, path: str, body: bytes) -> Answer:
        status, content = self.pretended.send(method, path, body)
        items = json.loads(content).get('items', [])
        for (action, document), item in zip(actions(body), items, strict=False):
            if item['create']['status'] == 201:
                _ = self.builds.setdefault(index, {}).setdefault(action['create']['_id'], document)
        return status, content

    def _source(self, document: dict[str, Any], source: object, sizes: list[int]) -> dict[str, Any]:
        """The source of a document, which holds only what is stored."""
        if source in (False, 'false') or 'stored' not in document:
            return {}
        stored = document['stored']
        if document['role'] == 'record':
            sizes.append(len(json.dumps(stored, ensure_ascii=False).encode()))
            wanted = parts_of_stored(source)
            stored = stored if wanted is None else {name: stored[name] for name in wanted if name in stored}
            self.given |= set(stored)
        return {'_source': {'stored': stored} if stored else {}}

    def _mget(self, index: str, asked: dict[str, Any], source: object) -> Answer:
        sizes = list[int]()
        wanted = asked.get('docs') or [{'_id': one} for one in asked['ids']]
        found: list[dict[str, Any]] = []
        for one in wanted:
            document = self.builds.get(index, {}).get(one['_id'])
            if document is not None and not self._is_shown(one['_id'], document):
                document = None
            given = {} if document is None else self._source(document, one.get('_source', source), sizes)
            found.append({'_id': one['_id'], 'found': document is not None} | given)
        if sizes:
            self.pages.append(sizes)
        return answer(200, {'docs': found})

    def _search(self, index: str, asked: dict[str, Any]) -> Answer:  # noqa: C901 - the parts of a search
        query = asked.get('query', {'match_all': {}})
        query = query['script_score']['query'] if 'script_score' in query else query
        hits = [(number, seen) for number, seen in self._searched(index) if matches(query, number, seen)]
        mapped = self.pretended.indexes[index]['mappings']['properties']
        order: list[tuple[str, dict[str, Any]]] = []
        for one in asked.get('sort', []):
            name, how = (one, {}) if isinstance(one, str) else next(iter(cast('dict[str, Any]', one).items()))
            order.append((name, how if isinstance(how, dict) else {'order': how}))
        if any(name not in ('_score', *mapped) and 'unmapped_type' not in how for name, how in order):
            return failure(400, 'query_shard_exception', 'No mapping found in order to sort on')

        def place(document: dict[str, Any]) -> list[Any]:
            values = [self._score() if name == '_score' else document.get(name) for name, _ in order]
            return [NO_VALUE if one is None else one for one in values]

        def rank(values: list[Any]) -> list[Any]:
            return [-one if how.get('order') == 'desc' else one for one, (_, how) in zip(values, order, strict=True)]

        hits.sort(key=lambda hit: rank(place(hit[1])))
        total, everything = len(hits), [one for _, one in hits]
        if 'search_after' in asked:
            hits = [hit for hit in hits if rank(place(hit[1])) > rank(asked['search_after'])]
        sizes = list[int]()
        given: list[dict[str, Any]] = []
        for number, document in hits[: asked.get('size', 10)]:
            hit: dict[str, Any] = {'_id': number, '_score': self._score(), 'sort': place(document)}
            hit |= self._source(self.builds[index][number], asked.get('_source', True), sizes)
            values: dict[str, Any] = {'vector': [document.get('vector')]} if 'script_fields' in asked else {}
            for one in [*asked.get('docvalue_fields', []), *asked.get('fields', [])]:
                name = one if isinstance(one, str) else one['field']
                values |= {name: held_values(document, name)} if held_values(document, name) else {}
            given.append(hit | ({'fields': values} if values else {}))
        if sizes:
            self.pages.append(sizes)
        found = NOTHING_FOUND | {'hits': {'total': {'value': total, 'relation': 'eq'}, 'hits': given}}
        return answer(200, found | {'aggregations': aggregated(asked.get('aggs', {}), everything)})


def kept(rows: Sequence[RecordRow]) -> tuple[Keeping, OpenSearchStore]:
    """A finished build with these records."""
    keeping = Keeping()
    store = OpenSearchStore(keeping.send, 'terms')
    _ = store.replace_catalog('{}', None)
    store.create(BUILD, layout())
    store.write(BUILD, rows)
    store.finish(BUILD)
    keeping.pages.clear()
    return keeping, store


# Reads are divided by bytes.


def rows_of(*payloads: str, text: str = 'alpha') -> list[RecordRow]:
    return [record(f'K{at:04}', cell(text), payload=json.dumps(one)) for at, one in enumerate(payloads)]


LARGE: dict[str, Callable[[], list[RecordRow]]] = {
    'payloads': lambda: rows_of(*['x' * 1_000_000] * 12),
    'not-ascii': lambda: rows_of(*['\u00e9' * 500_000] * 12),
    'texts': lambda: rows_of(*[''] * 12, text='x' * 1_000_000),
    'one-larger-than-the-limit': lambda: rows_of('a', 'b', 'x' * (MOST_BYTES + 1), 'c', 'd'),
}


def reads(store: OpenSearchStore, keeping: Keeping, rows: list[RecordRow]) -> Iterator[tuple[str, list[list[int]]]]:
    """Each way to read whole records, checked for what it gives. It says what each of its requests gave."""
    found = store.read(BUILD, [*(row.id for row in rows), RecordId('absent', 's')])
    assert found == {row.id: row.payload for row in rows}
    yield 'read', keeping.pages[:]
    keeping.pages.clear()
    scanned = [(row.id, row.payload, [one.text for one in row.fields]) for row in store.scan(BUILD)]
    assert scanned == [(row.id, row.payload, [one.text for one in row.fields]) for row in rows]
    yield 'scan', keeping.pages[:]
    keeping.pages.clear()
    assert list(store.embedded(BUILD)) == [
        (row.id, one.kind, one.text, pack(ALIGNED)) for row in rows for one in row.fields
    ]
    yield 'embedded', keeping.pages[:]
    keeping.pages.clear()


@pytest.mark.parametrize('rows', LARGE.values(), ids=LARGE)
def test_no_request_for_whole_records_asks_for_more_than_the_limit_of_bytes(
    rows: Callable[[], list[RecordRow]],
) -> None:
    given = rows()
    keeping, store = kept(given)

    for name, pages in reads(store, keeping, given):
        assert sum(map(len, pages)) == len(given), name
        too_large = [(len(page), sum(page)) for page in pages if len(page) > 1 and sum(page) > MOST_BYTES]
        assert too_large == [], f'{name}: (records, bytes) of one request'


def test_small_records_still_take_few_requests() -> None:
    given = rows_of(*['a'] * 500)
    keeping, store = kept(given)

    requests = {name: len(pages) for name, pages in reads(store, keeping, given)}

    assert requests['read'] <= 3 and requests['scan'] <= 3, requests
    assert requests['embedded'] <= 6, requests


def test_a_build_that_does_not_say_the_sizes_of_its_records_is_read_in_small_groups() -> None:
    given = rows_of(*['a'] * 120)
    keeping, store = kept(given)
    del keeping.pretended.indexes[f'terms-{BUILD}']['mappings']['properties']['bytes']
    for document in keeping.builds[f'terms-{BUILD}'].values():
        _ = document.pop('bytes', None)

    for name, pages in reads(store, keeping, given):
        assert sum(map(len, pages)) == len(given), name
        assert max(map(len, pages)) <= 50, name


def test_a_read_asks_the_server_for_the_payloads_alone() -> None:
    rows = rows_of('a', 'b')
    keeping, store = kept(rows)
    keeping.given.clear()

    assert store.read(BUILD, [row.id for row in rows]) == {row.id: row.payload for row in rows}

    assert keeping.given == {'payload'}


# A build waits for a server that has too much to do.

FULL_QUEUE = 'es_rejected_execution_exception'


class Refusing:
    """Refuses with 429 the request of one number, counted from 0, and with ``always`` each repetition of it too."""

    def __init__(
        self, send: Callable[[str, str, bytes | None], Answer], number: int, *, always: bool, kind: str = FULL_QUEUE
    ) -> None:
        self.number: int = number
        self.refused: tuple[str, str, bytes | None] | None = None
        self.times: int = 0
        self._send = send
        self._always: bool = always
        self._kind: str = kind
        self._seen: int = 0

    def send(self, method: str, path: str, body: bytes | None) -> Answer:
        this = (method, path, body)
        first = self._seen == self.number and self.refused is None
        self._seen += 1
        if first:
            self.refused = this
        if first or (self._always and this == self.refused):
            self.times += 1
            return failure(429, self._kind)
        return self._send(method, path, body)


def replace_later(store: OpenSearchStore) -> None:
    _ = store.replace_catalog('second', store.catalog_version())


# Each with what has to be there before.
BUILDING: dict[str, tuple[str, Operation]] = {
    'first-catalog': ('nothing', lambda store: store.replace_catalog('first', None)),
    'later-catalog': ('catalog', replace_later),
    'create': ('catalog', lambda store: store.create(BUILD, layout())),
    'write': ('build', lambda store: store.write(BUILD, SAMPLE)),
    'finish': ('written', lambda store: store.finish(BUILD)),
    'remove': ('finished', lambda store: store.remove(BUILD)),
    'scan': ('finished', lambda store: list(store.scan(BUILD))),
    'read_catalog': ('finished', lambda store: store.read_catalog()),
    'counts': ('finished', lambda store: store.counts(BUILD)),
    'read': ('finished', lambda store: store.read(BUILD, [row.id for row in SAMPLE])),
    'total': ('finished', lambda store: store.total(BUILD, None, None, Filter())),
}


def brought_to(state: str) -> Keeping:
    keeping = Keeping()
    store = OpenSearchStore(keeping.send, 'terms')
    steps: list[tuple[str, Callable[[], object]]] = [
        ('catalog', lambda: store.replace_catalog('{}', None)),
        ('build', lambda: store.create(BUILD, layout())),
        ('written', lambda: store.write(BUILD, SAMPLE)),
        ('finished', lambda: store.finish(BUILD)),
    ]
    for reached, step in steps if state != 'nothing' else []:
        _ = step()
        if reached == state:
            break
    keeping.pretended.sent.clear()
    return keeping


def waiting(store: OpenSearchStore) -> AbstractContextManager[None]:
    assert hasattr(store, 'waiting'), 'the store cannot be told to wait for a server with too much to do'
    return cast('Any', store).waiting()


def requests_of(operation: str) -> int:
    state, run = BUILDING[operation]
    keeping = brought_to(state)
    before = keeping.requests
    _ = run(OpenSearchStore(keeping.send, 'terms'))
    return keeping.requests - before


@pytest.mark.parametrize('operation', BUILDING)
def test_inside_waiting_one_refusal_for_lack_of_time_at_any_request_is_waited_out(
    naps: list[float], operation: str
) -> None:
    for number in range(requests_of(operation)):
        state, run = BUILDING[operation]
        refusing = Refusing(brought_to(state).send, number, always=False)
        store = OpenSearchStore(refusing.send, 'terms')
        naps.clear()

        with waiting(store):
            _ = run(store)

        assert naps == [PAUSES[0]], (number, refusing.refused)


@pytest.mark.parametrize('operation', BUILDING)
def test_inside_waiting_a_server_that_stays_full_is_given_up_after_all_pauses(
    naps: list[float], operation: str
) -> None:
    for number in range(requests_of(operation)):
        state, run = BUILDING[operation]
        refusing = Refusing(brought_to(state).send, number, always=True)
        store = OpenSearchStore(refusing.send, 'terms')
        naps.clear()

        with pytest.raises(IndexStorageError) as failed, waiting(store):
            _ = run(store)

        assert failed.value.code == 'store_overloaded', (number, refusing.refused)
        # Twice if the store then asks with the same request whether the build is there.
        assert naps in (list(PAUSES), list(PAUSES) * 2), (number, refusing.refused)


@pytest.mark.parametrize('operation', BUILDING)
def test_outside_waiting_one_refusal_is_told_at_once(naps: list[float], operation: str) -> None:
    for number in range(requests_of(operation)):
        state, run = BUILDING[operation]
        refusing = Refusing(brought_to(state).send, number, always=False)
        naps.clear()

        try:
            _ = run(OpenSearchStore(refusing.send, 'terms'))
        except IndexStorageError as error:
            assert error.code == 'store_overloaded', (number, refusing.refused)
            assert (naps, refusing.times) == ([], 1), (number, refusing.refused)
        else:
            # Only ``_bulk`` waits by itself.
            assert refusing.refused is not None and '_bulk' in refusing.refused[1], (number, refusing.refused)


@pytest.mark.parametrize('status', [429, 'TOO_MANY_REQUESTS'])
@pytest.mark.parametrize('inside', [True, False], ids=['inside', 'outside'])
def test_a_refresh_that_a_shard_had_no_time_for_is_waited_for_only_inside_waiting(
    naps: list[float], inside: bool, status: object
) -> None:
    failed = {'shard': 0, 'status': status, 'reason': {'type': FULL_QUEUE, 'reason': 'full'}}
    shards = {'total': 1, 'successful': 0, 'failed': 1, 'failures': [failed]}
    keeping = brought_to('written')
    refused: list[str] = []

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if '/_refresh' in path and not refused:
            refused.append(path)
            return answer(200, {'_shards': shards})
        return keeping.send(method, path, body)

    store = OpenSearchStore(send, 'terms')

    if inside:
        with waiting(store):
            store.finish(BUILD)
        assert naps == [PAUSES[0]]
        return
    with pytest.raises(IndexStorageError) as failure_told:
        store.finish(BUILD)
    assert (failure_told.value.code, naps) == ('store_overloaded', [])


ASKED_ONCE: dict[str, Operation] = {
    **FIELD_SEARCHES,
    'total': BUILDING['total'][1],
    'read': BUILDING['read'][1],
    'require_vectors': ASKING_ABOUT_VECTORS['require_vectors'],
    'require_as_made': require_as_made,
}


@pytest.mark.parametrize('operation', ASKED_ONCE)
def test_a_search_that_is_refused_for_lack_of_time_is_not_repeated(naps: list[float], operation: str) -> None:
    keeping = brought_to('finished')
    refused: list[str] = []

    def send(method: str, path: str, body: bytes | None) -> Answer:
        searching = operation == 'require_as_made' or '/_search' in path or '/_mget' in path
        if searching and not refused:
            refused.append(path)
            return failure(429, FULL_QUEUE)
        return keeping.send(method, path, body)

    with pytest.raises(IndexStorageError) as failed:
        _ = ASKED_ONCE[operation](OpenSearchStore(send, 'terms'))

    assert (failed.value.code, naps) == ('store_overloaded', [])


def refusing_a_part(keeping: Keeping, part: int, times: int) -> tuple[OpenSearchStore, list[int]]:
    """Refuses this request for payloads, counted from 1, so often. The first request of a read asks for the totals."""
    asked, left = list[int](), [times]

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if '/_mget' in path and b'totals' not in (body or b''):
            if len(asked) + 1 == part and left[0]:
                left[0] -= 1
                return failure(429, 'circuit_breaking_exception')
            asked.append(1)
        return keeping.send(method, path, body)

    return OpenSearchStore(send, 'terms'), asked


WHOLE_READS: dict[str, Callable[[OpenSearchStore, list[RecordRow]], int]] = {
    'read': lambda store, rows: len(store.read(BUILD, [row.id for row in rows])),
    'scan': lambda store, _rows: len(list(store.scan(BUILD))),
}


@pytest.mark.parametrize('operation', WHOLE_READS)
@pytest.mark.parametrize('part', [2, 3])
@pytest.mark.parametrize('times', [1, 3])
def test_between_the_parts_of_large_payloads_a_full_memory_is_waited_out(
    naps: list[float], operation: str, part: int, times: int
) -> None:
    """The parts before it filled the memory. The server frees it by itself some seconds later."""
    rows = LARGE['payloads']()
    keeping, _ = kept(rows)
    store, asked = refusing_a_part(keeping, part, times)

    assert WHOLE_READS[operation](store, rows) == len(rows)

    assert naps == [1, 2, 4][:times]
    assert len(asked) == 3


@pytest.mark.parametrize(('part', 'pauses'), [(1, []), (2, [1, 2, 4])], ids=['first', 'later'])
def test_a_page_waits_for_no_first_part_and_not_long_for_a_later_one(
    naps: list[float], part: int, pauses: list[float]
) -> None:
    rows = LARGE['payloads']()
    keeping, _ = kept(rows)
    store, asked = refusing_a_part(keeping, part, 100)

    with pytest.raises(IndexStorageError) as failed:
        _ = store.read(BUILD, [row.id for row in rows])

    assert (failed.value.code, naps, len(asked)) == ('store_overloaded', pauses, part - 1)


def refusing_requests(keeping: Keeping, which: Callable[[dict[str, Any]], bool], number: int) -> OpenSearchStore:
    """Refuses once the request of this number, counted from 1, among those whose body is of a kind."""
    seen = list[int]()

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if '/_search' in path and which(json.loads(body or b'{}')):
            seen.append(1)
            if len(seen) == number:
                return failure(429, 'circuit_breaking_exception')
        return keeping.send(method, path, body)

    return OpenSearchStore(send, 'terms')


@pytest.mark.parametrize('number', [1, 2, 3])
def test_an_export_waits_out_a_full_memory_when_it_asks_for_vectors(naps: list[float], number: int) -> None:
    rows = LARGE['payloads']()
    keeping, _ = kept(rows)
    store = refusing_requests(keeping, lambda body: 'script_fields' in body, number)

    assert len(list(store.embedded(BUILD))) == len(rows)

    assert naps == [1]


@pytest.mark.parametrize('number', [1, 2])
def test_an_export_waits_at_each_request_for_the_vectors_of_one_record(naps: list[float], number: int) -> None:
    row = record('K', *(cell('alpha') for _ in range(700)))
    keeping, _ = kept([row])
    store = refusing_requests(keeping, lambda body: 'script_fields' in body, number)

    assert len(list(store.embedded(BUILD))) == 700

    assert naps == [1]


def test_an_export_asks_for_the_vectors_of_100_records_at_once() -> None:
    """Each of them can have many texts, and the server holds the vectors of all in its memory."""
    keeping, _ = kept([record(f'K{number:03}', cell('alpha')) for number in range(250)])
    asked = list[str]()

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if '/_search' in path and 'script_fields' in json.loads(body or b'{}'):
            asked.append((body or b'').decode())
        return keeping.send(method, path, body)

    assert len(list(OpenSearchStore(send, 'terms').embedded(BUILD))) == 250

    assert [len({*re.findall(r'K\d{3}', body)}) for body in asked] == [100, 100, 50]


@pytest.mark.parametrize(('number', 'pauses'), [(1, None), (2, [1])], ids=['first', 'later'])
def test_only_the_first_question_for_sizes_is_refused_at_once(
    naps: list[float], monkeypatch: pytest.MonkeyPatch, number: int, pauses: list[float] | None
) -> None:
    monkeypatch.setattr('terminology_semantic_index.opensearch_store._FOUND', 5)
    rows = LARGE['payloads']()
    keeping, _ = kept(rows)
    store = refusing_requests(keeping, lambda body: 'bytes' in json.dumps(body.get('sort')), number)

    if pauses is None:
        with pytest.raises(IndexStorageError) as failed:
            _ = list(store.scan(BUILD))
        assert (failed.value.code, naps) == ('store_overloaded', [])
        return
    assert len(list(store.scan(BUILD))) == len(rows)
    assert naps == pauses


@pytest.mark.parametrize('operation', WHOLE_READS)
@pytest.mark.parametrize(('number', 'last'), [(8, 2), (12, 3)], ids=['two', 'three'])
def test_after_the_last_of_several_parts_a_full_memory_is_waited_out(
    naps: list[float], operation: str, number: int, last: int
) -> None:
    """The index looks into its catalog next. A refusal of that would lose the whole answer."""
    rows = LARGE['payloads']()[:number]
    keeping, _ = kept(rows)
    parts, left = list[int](), [2]

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if len(parts) == last and left[0]:
            left[0] -= 1
            return failure(429, 'circuit_breaking_exception')
        parts.extend([1] if '/_mget' in path and b'totals' not in (body or b'') else [])
        return keeping.send(method, path, body)

    store = OpenSearchStore(send, 'terms')
    assert WHOLE_READS[operation](store, rows) == len(rows)

    assert store.read_catalog() is not None
    assert naps == [1, 2]


@pytest.mark.parametrize('times', [1, 3])
def test_a_large_page_waits_out_a_full_memory_at_its_last_look_into_the_catalog(naps: list[float], times: int) -> None:
    keeping = Keeping()
    large = [SourceRecord(f'K{at:02}', (('name', 'alpha'),), payload={'x': 'x' * 1_000_000}) for at in range(12)]
    builder = SemanticIndex(OpenSearchStore(keeping.send, 'terms'), Limited(None))
    _ = builder.activate(builder.build(large, [RELEASE], PROFILE, kind='sample').build_id)
    naps.clear()
    read, left = list[int](), [times]

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if len(read) == 3 and '-catalog/_doc/' in path and left[0]:
            left[0] -= 1
            return failure(429, 'circuit_breaking_exception')
        read.extend([1] if '/_mget' in path and 'stored.fields' not in path and b'totals' not in (body or b'') else [])
        return keeping.send(method, path, body)

    page = SemanticIndex(OpenSearchStore(send, 'terms')).search_page('alpha', limit=12, mode='lexical')

    assert (len(page.hits), left, naps) == (12, [0], [1, 2, 4][:times])


def as_a_candidate_wrote_it(answered: Answer) -> Answer:
    """Its catalog does not say the version in the routing."""
    status, content = answered
    return status, json.dumps({key: one for key, one in json.loads(content).items() if key != '_routing'}).encode()


@pytest.mark.parametrize('refused', [1, 2], ids=['the-version', 'the-whole'])
@pytest.mark.parametrize('case', ['changed-meanwhile', 'written-by-a-candidate'])
def test_a_large_page_waits_at_each_request_of_its_last_look_into_the_catalog(
    naps: list[float], case: str, refused: int
) -> None:
    """The look is two requests then: the version, and the whole catalog."""
    keeping = Keeping()
    large = [SourceRecord(f'K{at:02}', (('name', 'alpha'),), payload={'x': 'x' * 1_000_000}) for at in range(12)]
    builder = SemanticIndex(OpenSearchStore(keeping.send, 'terms'), Limited(None))
    build_id = builder.activate(builder.build(large, [RELEASE], PROFILE, kind='sample').build_id).manifest.build_id
    read, looks = list[int](), list[int]()

    def look(method: str, path: str) -> Answer:
        if not looks and case == 'changed-meanwhile':
            with ThreadPoolExecutor(1) as other:
                _ = other.submit(builder.build, large[:1], [RELEASE], PROFILE, kind='sample').result()
            naps.clear()
        looks.append(1)
        if len(looks) == refused:
            return failure(429, 'circuit_breaking_exception')
        return keeping.send(method, path, None)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        is_look = '-catalog/_doc/' in path
        answered = look(method, path) if is_look and len(read) == 3 else keeping.send(method, path, body)
        read.extend([1] if '/_mget' in path and 'stored.fields' not in path and b'totals' not in (body or b'') else [])
        is_old = is_look and case == 'written-by-a-candidate' and answered[0] == 200
        return as_a_candidate_wrote_it(answered) if is_old else answered

    naps.clear()
    page = SemanticIndex(OpenSearchStore(send, 'terms')).search_page('alpha', limit=12, mode='lexical')

    assert (len(page.hits), page.manifest.build_id, len(looks), naps) == (12, build_id, 3, [1])


def test_only_the_look_after_a_large_read_waits_and_not_the_next_one(naps: list[float]) -> None:
    rows = LARGE['payloads']()
    keeping, _ = kept(rows)
    refuse = [False]

    def send(method: str, path: str, body: bytes | None) -> Answer:
        return failure(429, FULL_QUEUE) if refuse[0] else keeping.send(method, path, body)

    store = OpenSearchStore(send, 'terms')
    _ = store.read(BUILD, [row.id for row in rows])
    assert store.catalog_version() == store.catalog_version()  # that of the page, and that of the next search
    refuse[0] = True

    for look in (store.read_catalog, store.catalog_version):
        with pytest.raises(IndexStorageError):
            _ = look()

    assert naps == []


def test_the_next_search_after_a_large_page_does_not_wait_at_its_look(naps: list[float]) -> None:
    rows = LARGE['payloads']()
    keeping, _ = kept(rows)
    looks = list[int]()

    def send(method: str, path: str, body: bytes | None) -> Answer:
        looks.extend([1] if '-catalog/_doc/' in path else [])
        return failure(429, FULL_QUEUE) if len(looks) > 1 else keeping.send(method, path, body)

    store = OpenSearchStore(send, 'terms')
    _ = store.read(BUILD, [row.id for row in rows])
    assert store.catalog_version() is not None  # the last look of the page

    with pytest.raises(IndexStorageError):
        _ = store.catalog_version()

    assert naps == []


def test_only_the_first_request_after_a_large_read_waits(naps: list[float]) -> None:
    rows = LARGE['payloads']()
    keeping, _ = kept(rows)
    refuse = [False]

    def send(method: str, path: str, body: bytes | None) -> Answer:
        return failure(429, FULL_QUEUE) if refuse[0] else keeping.send(method, path, body)

    store = OpenSearchStore(send, 'terms')
    _ = store.read(BUILD, [row.id for row in rows])
    _ = store.read_catalog()
    refuse[0] = True

    with pytest.raises(IndexStorageError):
        _ = store.read_catalog()

    assert naps == []


def test_after_a_large_read_without_a_look_one_request_of_another_handle_waits(naps: list[float]) -> None:
    rows = LARGE['payloads']()
    keeping, _ = kept(rows)
    refuse = [False]

    def send(method: str, path: str, body: bytes | None) -> Answer:
        return failure(429, FULL_QUEUE) if refuse[0] else keeping.send(method, path, body)

    _ = OpenSearchStore(send, 'terms').read(BUILD, [row.id for row in rows])
    refuse[0], other = True, OpenSearchStore(send, 'terms')

    for _ in range(2):
        with pytest.raises(IndexStorageError) as failed:
            _ = other.read_catalog()
        assert (failed.value.code, naps) == ('store_overloaded', [1, 2, 4])


def test_a_read_of_one_part_asks_nothing_more() -> None:
    rows = rows_of('a', 'b')
    keeping, store = kept(rows)
    before = keeping.requests

    _ = store.read(BUILD, [row.id for row in rows])

    assert keeping.requests - before == 3, 'the totals, the sizes and the payloads'


def test_a_build_waits_as_long_between_parts_as_everywhere(naps: list[float]) -> None:
    rows = LARGE['payloads']()
    keeping, _ = kept(rows)
    store, _ = refusing_a_part(keeping, 2, len(PAUSES))

    with waiting(store):
        assert len(list(store.scan(BUILD))) == len(rows)

    assert naps == list(PAUSES)


def test_what_reads_a_build_in_parts_waits_nowhere_else(naps: list[float]) -> None:
    """Whoever takes the records one by one can ask for other things in between."""
    rows = LARGE['payloads']()
    keeping, _ = kept(rows)
    refuse = [False]

    def send(method: str, path: str, body: bytes | None) -> Answer:
        return failure(429, FULL_QUEUE) if refuse[0] else keeping.send(method, path, body)

    store = OpenSearchStore(send, 'terms')
    records_read = store.scan(BUILD)
    for _ in range(7):  # into the second part
        _ = next(records_read)
    refuse[0] = True

    with pytest.raises(IndexStorageError):
        _ = store.read_catalog()

    assert naps == []


@pytest.mark.parametrize('operation', ['first-catalog', 'create', 'finish', 'remove', 'scan'])
def test_inside_waiting_a_full_disk_is_not_waited_for(naps: list[float], operation: str) -> None:
    state, run = BUILDING[operation]
    refusing = Refusing(brought_to(state).send, 0, always=False, kind='cluster_block_exception')
    store = OpenSearchStore(refusing.send, 'terms')

    with pytest.raises(IndexStorageError, match='429 cluster_block_exception'), waiting(store):
        _ = run(store)

    assert naps == []


def test_waiting_lasts_as_long_as_its_block_and_only_in_its_thread(naps: list[float]) -> None:
    keeping = brought_to('finished')
    refuse = [False]

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if refuse[0]:
            refuse[0] = False
            return failure(429, FULL_QUEUE)
        return keeping.send(method, path, body)

    store = OpenSearchStore(send, 'terms')

    def refused_once() -> object:
        refuse[0] = True
        return store.read_catalog()

    with waiting(store):
        with waiting(store):
            assert refused_once() is not None
        assert refused_once() is not None, 'the outer block ended with the inner one'
        with ThreadPoolExecutor(1) as other, pytest.raises(IndexStorageError):
            _ = other.submit(refused_once).result()
    assert naps == [PAUSES[0]] * 2
    with pytest.raises(IndexStorageError):
        _ = refused_once()
    with pytest.raises(KeyError), waiting(store):
        raise KeyError
    with pytest.raises(IndexStorageError):
        _ = refused_once()
    assert naps == [PAUSES[0]] * 2


# A whole build, through ``SemanticIndex``.


def building(index: SemanticIndex, operation: str, old: str) -> object:
    if operation == 'build':
        return index.build(records(), [RELEASE], PROFILE, kind='sample')
    if operation == 'rebuild':
        return index.rebuild(old)
    return index.upsert_records([source_record('C9', 'delta')], [RELEASE], PROFILE)


@pytest.mark.parametrize('operation', ['build', 'rebuild', 'upsert_records'])
def test_a_build_waits_out_one_refusal_at_any_request_and_embeds_each_text_once(
    naps: list[float], operation: str
) -> None:
    undisturbed = list[str]()
    for number in itertools.chain([10_000], itertools.count()):  # the first without any refusal
        keeping, model = Keeping(), Limited(None)
        old = ''
        if operation != 'build':
            first = SemanticIndex(OpenSearchStore(keeping.send, 'terms'), Limited(None))
            old = first.build(records(), [RELEASE], PROFILE, kind='sample').build_id
        refusing = Refusing(keeping.send, number, always=False)
        naps.clear()

        _ = building(SemanticIndex(OpenSearchStore(refusing.send, 'terms'), model), operation, old)

        if number == 10_000:
            undisturbed = model.embedded
        assert model.embedded and model.embedded == undisturbed, (number, refusing.refused)
        if refusing.refused is None and number < 10_000:
            break
        assert naps == ([] if refusing.refused is None else [PAUSES[0]]), (number, refusing.refused)


@pytest.mark.parametrize('read', ['search_page', 'verify_active', 'get_record_snapshot'])
def test_a_search_of_an_index_does_not_wait(naps: list[float], read: str) -> None:
    keeping = Keeping()
    builder = SemanticIndex(OpenSearchStore(keeping.send, 'terms'), Limited(None))
    _ = builder.activate(builder.build(records(), [RELEASE], PROFILE, kind='sample').build_id)
    number = 0
    for number in itertools.count():
        refusing = Refusing(keeping.send, number, always=False)
        index = SemanticIndex(OpenSearchStore(refusing.send, 'terms'))
        reads: dict[str, Callable[[], object]] = {
            'search_page': lambda index=index: index.search_page('absent', mode='lexical'),
            'verify_active': index.verify_active,
            'get_record_snapshot': lambda index=index: index.get_record_snapshot('C1'),
        }
        try:
            _ = reads[read]()
        except IndexStorageError as error:
            assert error.code == 'store_overloaded', (number, refusing.refused)
        assert naps == [], (number, refusing.refused)
        if refusing.refused is None:
            break
    assert number > 1


def test_a_search_started_during_a_build_does_not_wait_for_overload(naps: list[float]) -> None:
    keeping = Keeping()
    refuse_next = False

    def send(method: str, path: str, body: bytes | None) -> Answer:
        nonlocal refuse_next
        if refuse_next:
            refuse_next = False
            return failure(429, FULL_QUEUE)
        return keeping.send(method, path, body)

    index = opened(OpenSearchStore(send, 'terms'))
    _ = served(index)

    def supplied() -> Iterator[SourceRecord]:
        nonlocal refuse_next
        # The build takes the first record before entering its waiting context.
        yield source_record('C9', 'delta')
        before = keeping.requests
        refuse_next = True
        with pytest.raises(IndexStorageError) as failed:
            _ = index.search_page('alpha', mode='lexical')
        assert (failed.value.code, keeping.requests, naps) == ('store_overloaded', before, [])
        refuse_next = True

    made = index.build(supplied(), [RELEASE], PROFILE, kind='sample')

    assert naps == [PAUSES[0]]
    assert made.counts is not None and made.counts.records == 1


# A server can also refuse a part of a request that it answers with success.


def without_time_for_documents(keeping: Keeping, kind: str) -> tuple[Callable[..., Answer], list[str]]:
    """The first request for documents is answered, but with an error for each of them."""
    refused = list[str]()

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if '/_mget' not in path or refused:
            return keeping.send(method, path, body)
        refused.append(path)
        error = {'type': kind, 'reason': 'full', 'root_cause': [{'type': kind, 'reason': 'full'}]}
        return answer(200, {'docs': [{'_id': one, 'error': error} for one in json.loads(body or b'')['ids']]})

    return send, refused


@pytest.mark.parametrize('kind', [FULL_QUEUE, 'rejected_execution_exception', 'circuit_breaking_exception'])
def test_a_build_waits_if_the_server_has_no_time_for_single_documents(naps: list[float], kind: str) -> None:
    send, refused = without_time_for_documents(Keeping(), kind)
    model = Limited(None)

    made = SemanticIndex(OpenSearchStore(send, 'terms'), model).build(records(), [RELEASE], PROFILE, kind='sample')

    assert (len(refused), naps) == (1, [PAUSES[0]])
    assert made.counts is not None and len(model.embedded) == made.counts.vectors


def test_a_read_that_the_server_has_no_time_for_is_told_at_once(naps: list[float]) -> None:
    send, _ = without_time_for_documents(brought_to('finished'), FULL_QUEUE)

    with pytest.raises(IndexStorageError) as failed:
        _ = OpenSearchStore(send, 'terms').read(BUILD, [RecordId('K1', 's')])

    assert (failed.value.code, naps) == ('store_overloaded', [])


def test_a_read_with_a_cancelled_multi_get_item_is_told_as_a_timeout() -> None:
    pretended = Pretended()
    _ = prepared(pretended)
    index = f'terms-{BUILD}'

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if urlsplit(path).path != f'/{index}/_mget':
            return pretended.send(method, path, body)
        [document_id] = json.loads(body or b'{}')['ids']
        error = {'type': 'task_cancelled_exception', 'reason': 'by user request'}
        return answer(200, {'docs': [{'_index': index, '_id': document_id, 'error': error}]})

    with pytest.raises(StoreTimeoutError) as failed:
        _ = OpenSearchStore(send, 'terms').read(BUILD, [RecordId('K1', 's')])

    assert failed.value.code == 'store_timeout'


def test_a_document_that_cannot_be_read_for_another_reason_is_not_waited_for(naps: list[float]) -> None:
    send, _ = without_time_for_documents(brought_to('finished'), 'illegal_state_exception')
    store = OpenSearchStore(send, 'terms')

    with pytest.raises(IndexStorageError, match='illegal_state_exception') as failed, store.waiting():
        _ = store.read(BUILD, [RecordId('K1', 's')])

    assert (failed.value.code, naps) == ('storage', [])


def test_a_build_whose_index_was_changed_while_it_was_written_is_not_finished() -> None:
    pretended = Pretended()
    store = prepared(pretended)
    extra_parameter(pretended.indexes[f'terms-{BUILD}'])

    with pytest.raises(IndexCapabilityError, match=f'The index terms-{BUILD} .*ignore_above'):
        store.finish(BUILD)


@pytest.mark.parametrize('failing', ['_stats', 'DELETE'])
@pytest.mark.parametrize('status', [403, 503])
def test_a_refused_catalog_index_that_cannot_be_deleted_is_left_and_named(failing: str, status: int) -> None:
    pretended = extra_field_in_the_catalog()

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if failing == method or failing in path:
            return failure(status, 'some_exception')
        return pretended.send(method, path, body)

    with pytest.raises(IndexCapabilityError, match=f'added.*delete the index {CATALOG_INDEX}'):
        _ = OpenSearchStore(send, 'terms').replace_catalog('first', None)

    assert CATALOG_INDEX in pretended.indexes


FIRST, SECOND = {'routing': {'primary': True}}, {'routing': {'primary': False}}
UNWRITTEN, WRITTEN = {'seq_no': {'max_seq_no': -1}}, {'seq_no': {'max_seq_no': 0}}


@pytest.mark.parametrize(
    ('copies', 'deleted'),
    [
        ([FIRST | UNWRITTEN], True),
        ([FIRST | UNWRITTEN, SECOND], True),
        ([], False),
        ([FIRST], False),
        ([SECOND | UNWRITTEN], False),
        ([UNWRITTEN], False),
        ([FIRST | WRITTEN], False),
        ([FIRST | UNWRITTEN, SECOND | WRITTEN], False),
    ],
    ids=[
        'unwritten',
        'other-copy-is-starting',
        'no-copy',
        'without-number',
        'without-the-first-copy',
        'copy-of-unknown-kind',
        'written',
        'written-in-another-copy',
    ],
)
def test_a_refused_catalog_index_is_deleted_only_if_the_first_copy_says_that_it_is_unwritten(
    copies: list[object], deleted: bool
) -> None:
    pretended = extra_field_in_the_catalog()
    stats = answer(200, {'_shards': SHARDS, 'indices': {CATALOG_INDEX: {'shards': {'0': copies}}}})

    def send(method: str, path: str, body: bytes | None) -> Answer:
        return stats if '/_stats' in path else pretended.send(method, path, body)

    with pytest.raises(IndexCapabilityError, match='added') as refused:
        _ = OpenSearchStore(send, 'terms').replace_catalog('first', None)

    assert (CATALOG_INDEX not in pretended.indexes) == deleted
    assert ('delete the index' not in str(refused.value)) == deleted


@pytest.mark.parametrize(
    ('change', 'told'),
    [
        (
            in_settings('index.append_only.enabled', True),
            "index.append_only.enabled is 'true', and the store set nothing.",
        ),
        (
            in_settings('index.default_pipeline', 'other'),
            "index.default_pipeline is 'other', and the store set '_none'.",
        ),
        (
            in_settings('index.analysis.analyzer.words.filter', ['lowercase']),
            "index.analysis.analyzer.words.filter is ['lowercase'], and the store set [].",
        ),
        (
            in_mapping('properties/all_names', ...),
            "properties.all_names is nothing, and the store set {'type': 'keyword', 'doc_values': False}.",
        ),
        (in_settings('index.default_pipeline', 'x' * 98), f"is '{'x' * 98}', and"),
        (in_settings('index.default_pipeline', 'x' * 99), f"is '{'x' * 99}..., and"),
    ],
    ids=['added', 'changed', 'list', 'missing', 'just-short-enough', 'too-long'],
)
def test_the_error_of_a_changed_index_says_what_was_found_and_what_was_set(
    change: Callable[[dict[str, Any]], None], told: str
) -> None:
    with pytest.raises(IndexCapabilityError) as refused:
        begin(store_on(templated(BUILD, change)))

    assert f'The index terms-{BUILD} is not as the store makes it: ' in str(refused.value)
    assert told in str(refused.value)


def test_a_setting_that_the_server_does_not_show_at_all_is_a_difference() -> None:
    pretended = Pretended()
    store = finished(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        status, content = pretended.send(method, path, body)
        if '/_settings' in path:
            shown = json.loads(content)
            del shown[f'terms-{BUILD}']['settings']['index.max_terms_count']
            content = json.dumps(shown).encode()
        return status, content

    require_as_made(store)
    with pytest.raises(IndexCapabilityError, match='max_terms_count is nothing, and the store needs at least 65536'):
        require_as_made(OpenSearchStore(send, 'terms'))


def test_an_answer_without_defaults_is_enough_if_everything_is_set() -> None:
    pretended = Pretended()
    _ = finished(pretended)

    def send(method: str, path: str, body: bytes | None) -> Answer:
        return pretended.send(method, path.replace('&include_defaults=true', ''), body)

    require_as_made(OpenSearchStore(send, 'terms'))


@pytest.mark.parametrize(
    ('failure_of_a_copy', 'code'),
    [
        ({'status': 429, 'reason': {'type': 'another_exception'}}, 'store_overloaded'),
        ({'status': 'TOO_MANY_REQUESTS', 'reason': {'type': 'another_exception'}}, 'store_overloaded'),
        ({'reason': {'type': 'rejected_execution_exception'}}, 'store_overloaded'),
        ({'status': 429, 'reason': {'type': 'cluster_block_exception'}}, 'storage'),
        ({'status': 500, 'reason': {'type': 'another_exception'}}, 'storage'),
        ({}, 'storage'),
    ],
    ids=['number', 'name', 'reason-alone', 'blocked', 'another', 'nothing'],
)
def test_a_copy_that_had_no_time_is_known_by_its_status_or_by_the_reason(failure_of_a_copy: object, code: str) -> None:
    keeping = brought_to('written')
    shards = {'total': 1, 'successful': 0, 'failed': 1, 'failures': [failure_of_a_copy]}

    def send(method: str, path: str, body: bytes | None) -> Answer:
        return answer(200, {'_shards': shards}) if '/_refresh' in path else keeping.send(method, path, body)

    with pytest.raises(IndexStorageError) as failed:
        OpenSearchStore(send, 'terms').finish(BUILD)

    assert failed.value.code == code
    told = str(failed.value)
    if code == 'store_overloaded':
        kind = cast('dict[str, dict[str, str]]', failure_of_a_copy)['reason']['type']
        assert f'OpenSearch refused a part of a request: 429 {kind}' in told, 'the kind helps an operator'
    else:
        assert 'A copy of the shard failed' in told


def test_groups_are_as_large_as_the_limits_allow_and_no_larger() -> None:
    def sizes(*lengths: int, most: int = 100) -> list[list[int]]:
        return list(divided([(length, length) for length in lengths], most))

    half = MOST_BYTES // 2
    assert sizes(half, half) == [[half, half]]
    assert sizes(half, half + 1) == [[half], [half + 1]]
    assert sizes(MOST_BYTES + 1, 1) == [[MOST_BYTES + 1], [1]]
    assert sizes(1, 2, 3, 4, 5, most=2) == [[1, 2], [3, 4], [5]]
    assert sizes() == []


@pytest.mark.parametrize(('dimensions', 'most'), [(3, 500), (4095, 80), (400_000, 1)])
def test_vectors_are_read_in_requests_that_hold_no_more_than_the_limit(dimensions: int, most: int) -> None:
    pretended = Pretended()
    store = store_on(pretended)
    _ = store.replace_catalog('{}', None)
    store.create(BUILD, replace(layout(), dimensions=dimensions))
    asked = list[int]()

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if b'script_fields' in (body or b''):
            asked.append(json.loads(body or b'')['size'])
            return answer(200, NOTHING_FOUND)
        return full(pretended)(method, path, body)

    assert list(OpenSearchStore(send, 'terms').embedded(BUILD)) == []
    assert asked == [most]


@pytest.mark.parametrize('notes', [{'_meta': {'team': 'search'}}, {}], ids=['replaced', 'removed'])
def test_a_build_whose_notes_were_replaced_is_refused_with_that_reason(notes: dict[str, object]) -> None:
    pretended = Pretended()
    store = finished(pretended)
    mappings = pretended.indexes[f'terms-{BUILD}']['mappings']
    del mappings['_meta']
    mappings |= notes

    with pytest.raises(IndexCapabilityError, match=f'terms-{BUILD} lacks the notes of the store in _meta'):
        require_as_made(store)


def test_a_build_whose_notes_were_removed_while_it_was_written_is_named() -> None:
    pretended = Pretended()
    store = prepared(pretended)
    del pretended.indexes[f'terms-{BUILD}']['mappings']['_meta']

    with pytest.raises(IndexCapabilityError, match=f'The index terms-{BUILD} lacks the notes of the store in _meta'):
        store.finish(BUILD)


def test_an_export_from_a_server_that_forbids_scripts_says_which_setting_it_needs() -> None:
    keeping, _ = kept(rows_of('a'))

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if b'"script' in (body or b''):
            return failure(400, 'illegal_argument_exception')
        return keeping.send(method, path, body)

    with pytest.raises(IndexCapabilityError, match=r'script\.allowed_types'):
        _ = list(OpenSearchStore(send, 'terms').embedded(BUILD))


def test_an_export_from_an_index_with_a_lowered_limit_fails_as_a_search_does() -> None:
    """One cause has one code, and the error says that setting it back is enough."""
    keeping, _ = kept(rows_of('a'))
    in_settings('index.max_script_fields', '0')(keeping.pretended.indexes[f'terms-{BUILD}'])
    kind, reason, _ = ADVICE['script-fields']

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if b'"script_fields' in (body or b''):
            return limit_of_the_server(kind, reason, 400)
        return keeping.send(method, path, body)

    with pytest.raises(IndexCapabilityError, match=r'index\.max_script_fields .* setting it back is enough'):
        _ = list(OpenSearchStore(send, 'terms').embedded(BUILD))


def test_a_build_with_a_setting_that_was_changed_while_it_was_written_is_not_finished() -> None:
    pretended = Pretended()
    store = prepared(pretended)
    in_settings('index.max_terms_count', 5)(pretended.indexes[f'terms-{BUILD}'])

    with pytest.raises(IndexCapabilityError, match=rf'The index terms-{BUILD} .*index\.max_terms_count'):
        store.finish(BUILD)


# A server that hides the attributes from the user of the store. It then finds nothing by them, and does not say so.

HIDING = pytest.mark.parametrize('rule', [MASKED, FIELD_LEVEL])
WHAT = pytest.mark.parametrize('hidden', HIDDEN)
# Records without an attribute: as many as a page can show beside the others, and more than the window holds.
A_PAGE, MANY = 990, 1500
WHERE = pytest.mark.parametrize(
    ('place', 'hidden'), [('first', 'attributes'), ('middle', 'attributes'), *(('last', hidden) for hidden in HIDDEN)]
)


def served_from(supplied: list[SourceRecord]) -> tuple[Keeping, Callable[[], SemanticIndex], str]:
    """A server with an active build of these records, and what opens a new index on it."""
    keeping = Keeping()

    def opening() -> SemanticIndex:
        return opened(OpenSearchStore(keeping.send, 'terms'))

    return keeping, opening, served(opening(), supplied).build_id


@HIDING
@WHERE
def test_no_exact_search_or_total_of_a_store_answers_a_filter_if_the_server_hides_the_attributes(
    place: str, hidden: str, rule: str
) -> None:
    """Nobody has asked this store whether the build is as it was made."""
    keeping, _, build = served_from(with_attributes(place, MANY))
    keeping.hiding = rule, HIDDEN[hidden]

    assert not_refused(answers_of_the_store(OpenSearchStore(keeping.send, 'terms'), build), hidden) == {}


@HIDING
@WHERE
def test_no_page_answers_a_filter_if_the_server_hides_the_attributes(place: str, hidden: str, rule: str) -> None:
    keeping, opening, _ = served_from(with_attributes(place, A_PAGE))
    keeping.hiding = rule, HIDDEN[hidden]

    assert not_refused(answers(opening()), hidden) == {}


@HIDING
@WHAT
def test_an_index_in_use_notices_that_the_server_hides_the_attributes_from_now_on(hidden: str, rule: str) -> None:
    keeping, opening, _ = served_from(with_attributes())
    index = opening()
    for _ in range(20):
        _ = answers(index, {'none_of': NOT_RETIRED})
        keeping.pretended.requests = itertools.count()  # which only guards against a store that never stops
    keeping.hiding = rule, HIDDEN[hidden]

    assert not_refused(answers(index), hidden) == {}


def answered(index: SemanticIndex, search: str) -> tuple[int, list[str]] | None:
    """The total and the keys of the hits without the retired records, or None if the search is refused."""
    text, mode = SEARCHES[search]
    try:
        page = index.search_page(text, mode=mode, condition=NOT_RETIRED, limit=1000)
    except SemanticIndexError:
        return None
    return page.total, sorted(hit.record.key for hit in page.hits)


def beginning(keeping: Keeping, rule: tuple[str, tuple[str, ...]], at: list[int]) -> Callable[..., Answer]:
    """The server, on which the rule begins just before it gets the request of this number."""

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if keeping.requests == at[0]:
            keeping.hiding = rule
        return keeping.send(method, path, body)

    return send


@HIDING
@pytest.mark.parametrize('search', SEARCHES)
def test_a_rule_that_begins_between_two_requests_of_a_search_shows_and_counts_no_hidden_record(
    search: str, rule: str
) -> None:
    """The search may be refused with any error of the package, or be right because it was asked before."""
    supplied, at = with_attributes(), [-1]
    keeping, _, _ = served_from(supplied)
    index = opened(OpenSearchStore(beginning(keeping, (rule, HIDDEN['attributes']), at), 'terms'))
    right = answered(index, search)
    assert right == right_answers(supplied, {'none_of': NOT_RETIRED})[f'none_of {search}']
    given = dict[int, object]()
    while keeping.hiding is not None or not given:
        keeping.hiding, keeping.requests, at[0] = None, 0, len(given)
        given[len(given)] = answered(index, search)

    assert {number: one for number, one in given.items() if one not in (None, right)} == {}


@pytest.mark.parametrize('place', PLACES)
def test_a_filter_gives_an_ordinary_user_the_records_that_pass_it(place: str) -> None:
    supplied = with_attributes(place, 50)
    _, opening, _ = served_from(supplied)

    filters = FILTERS | WITHOUT_VALUES
    assert answers(opening(), filters) == right_answers(supplied, filters)


@HIDING
def test_a_filter_without_values_is_refused_or_right_if_the_server_hides_the_attributes(rule: str) -> None:
    supplied = with_attributes('last', A_PAGE)
    keeping, opening, _ = served_from(supplied)
    keeping.hiding = rule, HIDDEN['attributes']

    given = not_refused(answers(opening(), WITHOUT_VALUES))

    assert given.items() <= right_answers(supplied, WITHOUT_VALUES).items()


@pytest.mark.parametrize('rule', [None, MASKED], ids=str)
def test_a_build_without_any_attribute_can_be_searched_with_a_filter(rule: str | None) -> None:
    supplied = without_attributes(20)
    keeping, opening, _ = served_from(supplied)
    keeping.hiding = None if rule is None else (rule, HIDDEN['attributes'])

    assert answers(opening()) == right_answers(supplied)


@HIDING
def test_an_index_in_use_still_searches_without_a_filter_if_the_server_hides_the_attributes(rule: str) -> None:
    supplied = with_attributes()
    keeping, opening, _ = served_from(supplied)
    index = opening()
    _ = answers(index)
    keeping.hiding = rule, HIDDEN['attributes']

    assert answers(index, {'no-filter': Filter()}) == right_answers(supplied, {'no-filter': Filter()})


def two_alpha_records() -> list[SourceRecord]:
    return [
        source_record('kept', 'Alpha stone spring'),
        source_record('retired', 'Alpha stone autumn', status='Retired'),
    ]


@HIDING
@pytest.mark.parametrize('condition', [NOT_RETIRED, Filter(any_of={'status': ('Active',)})], ids=['exclude', 'include'])
def test_completion_refuses_when_a_previously_working_filter_cannot_be_applied(rule: str, condition: Filter) -> None:
    keeping, opening, _ = served_from(two_alpha_records())
    index = opening()
    assert [choice.key for choice in index.complete('al', condition=condition).suggestions] == ['kept']

    keeping.hiding = rule, HIDDEN['attributes']

    with pytest.raises(IndexCapabilityError, match='`attributes`'):
        _ = index.complete('al', condition=condition)
    assert {choice.key for choice in index.complete('al').suggestions} == {'kept', 'retired'}


@HIDING
@pytest.mark.parametrize('groups', [(('alpha',),), (('alpha',), ('stone',))], ids=['direct', 'composite'])
def test_all_word_total_refuses_when_a_previously_working_filter_cannot_be_applied(
    rule: str, groups: tuple[tuple[str, ...], ...]
) -> None:
    keeping, _, build = served_from(two_alpha_records())
    store = OpenSearchStore(keeping.send, 'terms')
    assert store.total_all(build, groups, None, NOT_RETIRED) == 1

    keeping.hiding = rule, HIDDEN['attributes']

    with pytest.raises(IndexCapabilityError, match='`attributes`'):
        _ = store.total_all(build, groups, None, NOT_RETIRED)
    assert store.total_all(build, groups, None, Filter()) == 2


def read_new_page(
    index: SemanticIndex, query: str | None, with_text: bool
) -> tuple[int, list[tuple[str, str | None]]] | None:
    try:
        if query is None:
            found = index.complete('al', condition=NOT_RETIRED).suggestions
            return len(found), [(choice.key, choice.text) for choice in found]
        page = index.search_page(
            query, mode='lexical', word_match='all', condition=NOT_RETIRED, include_matched_text=with_text
        )
        return page.total, [(hit.record.key, hit.matched_text) for hit in page.hits]
    except SemanticIndexError:
        return None


@HIDING
@pytest.mark.parametrize(
    ('query', 'with_text'),
    [(None, False), ('alpha', False), ('alpha stone', False), ('alpha', True), ('alpha stone', True)],
    ids=['completion', 'one-word', 'two-words', 'one-word-text', 'two-words-text'],
)
def test_new_reads_do_not_show_excluded_records_when_a_filter_rule_changes_mid_call(
    rule: str, query: str | None, with_text: bool
) -> None:
    keeping, _, _ = served_from(two_alpha_records())
    at = [-1]
    index = opened(OpenSearchStore(beginning(keeping, (rule, HIDDEN['attributes']), at), 'terms'))
    if with_text:
        assert isinstance(index.store, PageFields)

    right = (1, [('kept', 'Alpha stone spring' if query is None or with_text else None)])
    assert read_new_page(index, query, with_text) == right
    observed: dict[int, object] = {}
    while keeping.hiding is not None or not observed:
        keeping.hiding, keeping.requests, at[0] = None, 0, len(observed)
        observed[len(observed)] = read_new_page(index, query, with_text)

    assert {number: answer for number, answer in observed.items() if answer not in (None, right)} == {}


@HIDING
@pytest.mark.parametrize('used', [True, False], ids=['in-use', 'fresh'])
def test_a_refused_filter_names_the_index_of_the_build_and_the_attributes(used: bool, rule: str) -> None:
    """So an operator knows where to look."""
    keeping, _, build = served_from(with_attributes())
    store = OpenSearchStore(keeping.send, 'terms')
    if used:
        assert store.total(build, None, None, NOT_RETIRED) == 2
    keeping.hiding = rule, HIDDEN['attributes']

    with pytest.raises(IndexCapabilityError) as refused:
        _ = store.total(build, None, None, NOT_RETIRED)

    assert f'index terms-{build} ' in str(refused.value) and '`attributes`' in str(refused.value)


# A server that hides another field than the attributes.

ON_VECTORS = pytest.mark.parametrize('rule', [MASKED, OTHER_WIDTH, FIELD_LEVEL])


@pytest.mark.parametrize('case', HIDDEN_LATER)
def test_an_index_in_use_refuses_what_a_check_found_hidden_until_the_rule_ends(case: str) -> None:
    supplied = with_attributes()
    keeping, opening, _ = served_from(supplied)
    rule, hidden, left, told = HIDDEN_LATER[case]
    index, everything = opening(), {'no-filter': Filter()}
    right = right_answers(supplied, everything)
    assert (checked(index), answers(index, everything)) == (MODES, right)
    keeping.hiding = rule, (hidden,)

    expected = answers_while_hidden(case, right)
    for one in (index, opening()):  # a check finds as much as an index that is opened now
        assert (checked(one), answers(one, everything)) == (left, expected)
        with pytest.raises(SemanticIndexError, match=told):
            _ = one.search_page('alpha')

    keeping.hiding = None
    assert answers(index, everything) == right, 'without another check'
    assert checked(index) == MODES


@ON_VECTORS
def test_the_first_search_by_meaning_of_an_index_in_use_is_refused_if_the_vectors_are_hidden(rule: str) -> None:
    keeping, opening, _ = served_from(with_attributes())
    index = opening()
    assert index.search_page('alpha', mode='lexical').total == 2
    keeping.hiding = rule, ('vector',)

    with pytest.raises(IndexCapabilityError, match='`vector`'):
        _ = index.search_page('alpha')


@ON_VECTORS
@pytest.mark.parametrize('asking', ASKING_ABOUT_VECTORS)
def test_a_new_store_refuses_hidden_vectors_also_if_only_some_records_have_one(asking: str, rule: str) -> None:
    keeping, _ = kept([record('K1', cell(vector=None)), record('K2')])
    _ = ASKING_ABOUT_VECTORS[asking](OpenSearchStore(keeping.send, 'terms'))
    keeping.hiding = rule, ('vector',)

    with pytest.raises(IndexCapabilityError) as refused:
        _ = ASKING_ABOUT_VECTORS[asking](OpenSearchStore(keeping.send, 'terms'))

    assert refused.value.code == 'missing_capability'
    said = 'has another width in' if rule == OTHER_WIDTH else 'is not found by'
    assert f'A record of the index terms-{BUILD} {said} its own field `vector`' in str(refused.value)
    assert '`masked_fields`' in str(refused.value)


@pytest.mark.parametrize('rule', [None, MASKED], ids=str)
@pytest.mark.parametrize('rows', [[], [record('K1', cell(vector=None))]], ids=['no-record', 'no-vector'])
def test_a_finished_build_that_has_no_vector_lacks_none(rows: list[RecordRow], rule: str | None) -> None:
    keeping, _ = kept(rows)
    keeping.hiding = None if rule is None else (rule, ('vector',))

    cast('Any', OpenSearchStore(keeping.send, 'terms')).require_vectors(BUILD)


@pytest.mark.parametrize('state', ['written', 'finished'], ids=['unfinished', 'totals-lost'])
def test_without_totals_nobody_can_tell_hidden_vectors_from_none(state: str) -> None:
    keeping = brought_to(state)
    _ = keeping.builds[f'terms-{BUILD}'].pop('totals', None)
    ask = ASKING_ABOUT_VECTORS['require_vectors']
    _ = ask(OpenSearchStore(keeping.send, 'terms'))  # which finds a vector, and needs no totals
    keeping.hiding = MASKED, ('vector',)

    store = OpenSearchStore(keeping.send, 'terms')
    with pytest.raises(IndexStorageError, match=f'Build {BUILD} .* nobody can tell whether it has vectors') as failed:
        _ = ask(store)

    assert (failed.value.code, failed.value.location) == ('storage', store.location)


@pytest.mark.parametrize('completion', [False, True], ids=['legacy', 'completion'])
def test_a_check_and_a_search_of_an_ordinary_user_take_no_more_requests_than_they_need(completion: bool) -> None:
    keeping, _, build = served_from(with_attributes())
    if not completion:
        mapping = keeping.pretended.indexes[f'terms-{build}']['mappings']
        del mapping['_meta']['name_completion']
        del mapping['properties']['name_prefix']
    completion_checks = list[str]()

    def send(method: str, path: str, body: bytes | None) -> Answer:
        if '/_search?' in path and b'"mismatch"' in (body or b'') and b'"name_prefix"' in (body or b''):
            completion_checks.append(path)
        return keeping.send(method, path, body)

    index = opened(OpenSearchStore(send, 'terms'))
    most = {'first search': 22 + completion, 'check': 17 + completion, 'later search': 12}
    sent = dict[str, int]()
    added = dict[str, int]()
    for name, ask in zip(most, (lambda: index.search_page('alpha'), index.verify_active) * 2, strict=False):
        before, checks = keeping.requests, len(completion_checks)
        _ = ask()
        sent[name] = keeping.requests - before
        added[name] = len(completion_checks) - checks

    assert added == {'first search': int(completion), 'check': int(completion), 'later search': 0}
    assert {name: number for name, number in sent.items() if number > most[name]} == {}


@pytest.mark.parametrize('change', CHANGES)
def test_no_change_by_another_index_between_two_requests_of_a_check_or_a_search_is_taken_for_a_loss(
    change: str,
) -> None:
    """Else the check would stop all searches of a healthy service."""
    keeping = Keeping()

    def open_at(moment: Moment) -> OpenSearchStore:
        def send(method: str, path: str, body: bytes | None) -> Answer:
            keeping.requests, keeping.pretended.requests = 0, itertools.count()  # which only guard against no end
            moment.is_reached()
            return keeping.send(method, path, body)

        return OpenSearchStore(send, 'terms')

    found = answers_during(open_at, opened(OpenSearchStore(keeping.send, 'terms')), change)

    assert {moment: said for moment, said in found.items() if said} == {}
    assert {*found} >= {'check 3', 'search 3'}, 'the change came at too few moments'
