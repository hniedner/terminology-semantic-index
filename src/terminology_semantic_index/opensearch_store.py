"""An index in OpenSearch: the store interface, with an exact comparison of all vectors and a window of records."""

from __future__ import annotations

from contextlib import contextmanager
from contextlib import nullcontext
from contextlib import suppress
from functools import partial
from itertools import batched
from itertools import chain
from itertools import islice
import json
import math
import re
import struct
from typing import TYPE_CHECKING
from typing import cast
import uuid

from .catalog import Counts
from .completion import HEAD_LENGTH
from .completion import NameRow
from .completion import after_prefix
from .completion import first_names
from .decoding import read_list
from .decoding import read_number
from .decoding import read_object
from .decoding import read_positive
from .decoding import read_text
from .embeddings import SIMILARITIES
from .errors import IndexCapabilityError
from .errors import IndexCompatibilityError
from .errors import IndexQueryError
from .errors import IndexStateError
from .errors import IndexStorageError
from .errors import SemanticIndexError
from .errors import StoreTimeoutError
from .errors import located
from .opensearch_compact import compact
from .opensearch_made import require_as_sent
from .opensearch_made import require_kept
from .opensearch_made import require_settings
from .opensearch_requests import BLOCKED
from .opensearch_requests import MOST_BYTES
from .opensearch_requests import SHORT_PAUSES
from .opensearch_requests import RefusedRequestError
from .opensearch_requests import Requests
from .opensearch_requests import divided
from .opensearch_requests import kind_of
from .opensearch_requests import part
from .opensearch_search import NAME_PREFIX
from .opensearch_search import SCORED
from .opensearch_search import all_of
from .opensearch_search import any_of
from .opensearch_search import any_word
from .opensearch_search import asked_of
from .opensearch_search import assembled
from .opensearch_search import attribute_of
from .opensearch_search import attribute_token
from .opensearch_search import compared
from .opensearch_search import digest
from .opensearch_search import not_found_by
from .opensearch_search import numbers_of
from .opensearch_search import one_of
from .opensearch_search import passing
from .opensearch_search import products
from .opensearch_search import record_id
from .opensearch_search import record_text
from .opensearch_search import ways_to
from .store import CatalogConflictError
from .store import FieldRow
from .store import PageField
from .store import RecordId
from .store import RecordRow
from .store import StoredCatalog
from .store import gone
from .store import require_build_id
from .store import stored_attributes
from .store import stored_fields
from .words import is_storable
from .words import plain

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence
    from contextlib import AbstractContextManager

    from .completion import NameMatch
    from .opensearch_requests import Json
    from .opensearch_requests import Send
    from .opensearch_search import Place
    from .store import Candidates
    from .store import Filter
    from .store import Layout

__all__ = ['OpenSearchStore']

# Of all indexes of a collection. A catalog of another format is refused. A handle that holds a catalog looks only at
# the routing, so every write in a later format needs a new version there, or no routing.
FORMAT = 1
# Raised by every change that alters a score or the order of equal scores.
_RANKING_VERSION = 1
# The oldest version on which the conformance suite passed.
MINIMUM_SERVER = (2, 19, 0)
WINDOW = 1000
# Documents in one answer: of a search the most that the server gives by default, and of whole records fewer.
_FOUND = 10_000
_READ = 500
# Provisional until composite totals are measured on both server versions.
_TOTAL_RECORD_LIMIT = 100_000
# Records at a time whose vectors are read.
_EMBEDDED = 100
# A record with the bytes that it stores. A build of a candidate of 1.0.0 does not say them: 50 of its records at once.
_SIZED = ['record', {'bytes': {'unmapped_type': 'integer', 'missing': MOST_BYTES // 50}}]
# So many records are looked for by what they hold, before a build is searched.
_LOOKED = 10
_COMPLETION = 'name_completion'
_PREFIX_MAPPING = {'type': 'keyword'}
_PREFIX_SORT = [NAME_PREFIX, *SCORED]
type _NamePlace = tuple[str, str, int, int, int]
# What the server writes for one number of a vector, at most.
_DIGITS = 16
# The vectors are not in `_source`, and only a script gives them back on every supported version.
_VECTOR = {'vector': {'script': {'lang': 'painless', 'source': "doc['vector'].value"}}}
# The statistics of each index: what each copy of each shard says.
type _Shards = dict[str, dict[str, dict[str, list[dict[str, dict[str, int]]]]]]
_CONFLICT = 409
_FORBIDDEN = {401, 403}
# How the server refuses a search with a script, by a setting for scripts or for expensive queries.
_NO_SCRIPT = 400

# Each index has one primary shard, so that a word has one weight for all fields. With segment replication, a copy of
# the shard could lag behind it after a refresh. The pipelines are named because a template of the operator could name
# others, which change documents and hits.
_INDEX = {
    'number_of_shards': 1,
    'replication.type': 'DOCUMENT',
    'default_pipeline': '_none',
    'final_pipeline': '_none',
    'search.default_pipeline': '_none',
    # The defaults, which a template of an operator could lower below what the store asks for.
    'max_result_window': _FOUND,
    'max_terms_count': 65_536,
    'max_script_fields': 32,
    'mapping.total_fields.limit': 1000,
    'mapping.depth.limit': 20,
    'mapping.field_name_length.limit': 1000,
    # What the server confirms is on the disk.
    'translog.durability': 'request',
}
_CATALOG: Json = {
    'dynamic': 'strict',
    'properties': {
        'format': {'type': 'integer', 'index': False},
        'version': {'type': 'keyword', 'index': False, 'doc_values': False},
        'document': {'type': 'text', 'index': False},
        # Holds nothing. A server without the k-NN plugin refuses it, before a build begins.
        'vector': {'type': 'knn_vector', 'dimension': 1},
    },
}
_TOKEN = {'type': 'keyword', 'doc_values': False}
_WORDS = {'type': 'text', 'analyzer': 'words', 'similarity': 'BM25'}
_NUMBER = {'type': 'integer', 'index': False}
# Of four kinds of document. A `field` is what a search scores. A `record` holds what is read, and all words and names
# of its fields for the exact total. A `write` says how many of both one call of `write` brings, and is stored before
# them. `totals` is what `finish` counted. No document is ever changed or deleted: equal scores from every copy of the
# shard depend on that.
_BUILD: Json = {
    'dynamic': 'strict',
    # What the server gives back. The rest would be stored a second time.
    '_source': {'includes': ['stored']},
    'properties': {
        'role': {'type': 'keyword'},
        'record': {'type': 'keyword'},
        'position': {'type': 'integer'},
        'kind': {'type': 'integer'},
        'siblings': {'type': 'integer'},
        'attributes': _TOKEN,
        'name': _TOKEN,
        'words': _WORDS | {'index_options': 'freqs'},
        'all_names': _TOKEN,
        'all_words': _WORDS | {'index_options': 'docs', 'norms': False},
        'records': _NUMBER,
        'fields': _NUMBER,
        # Of `stored`, so that a request can ask for as much as the server can hold.
        'bytes': _NUMBER,
        'stored': {'type': 'object', 'enabled': False},
    },
}
# The words come from the engine, so they are split at spaces and not changed. The longest has 255 characters, of which
# each can count as two here; a longer one would be cut in parts. The empty lists are named because a template of the
# operator could fill them.
_ANALYSIS: Json = {
    'analyzer': {'words': {'type': 'custom', 'tokenizer': 'words', 'filter': [], 'char_filter': []}},
    'tokenizer': {'words': {'type': 'whitespace', 'max_token_length': 1020}},
}


# Of the index of a build, beside `refresh_interval`: nothing in it changes after the build.
_SETTINGS: Json = {'index': {**_INDEX, 'knn': False}, 'analysis': _ANALYSIS}
# What counts only while documents are written. Nothing writes to a finished build, so there it changes no answer.
# Builds of candidates of 1.0.0 have other limits of a mapping.
_FOR_WRITING = ('mapping.', 'translog.', 'default_pipeline', 'final_pipeline')
_SEARCHED: Json = {
    'index': {name: value for name, value in _INDEX.items() if not name.startswith(_FOR_WRITING)}
    # An export asks for one, and a search for none.
    | {'knn': False, 'max_script_fields': 1},
    'analysis': _ANALYSIS,
}


def _mapping(noted: Json) -> Json:
    """Of the index of a build, for what is noted in it: the width of the vectors, their similarity and its creation."""
    vector = {'type': 'knn_vector', 'dimension': noted.get('dimensions')}
    properties = {**cast('Json', _BUILD['properties']), 'vector': vector}
    if _COMPLETION in noted:
        properties[NAME_PREFIX] = _PREFIX_MAPPING
    return {**_BUILD, '_meta': noted, 'properties': properties}


def _completion_mapping(made: Json) -> bool:
    noted = cast('Json', made.get('_meta', {}))
    if _COMPLETION not in noted:
        return False
    properties = cast('Json', made.get('properties', {}))
    if noted[_COMPLETION] != 1 or properties.get(NAME_PREFIX) != _PREFIX_MAPPING:
        raise IndexStorageError('The build has lost or changed its name completion mapping')
    return True


def _noted(name: str, made: Json) -> Json:
    noted = cast('Json', made.get('_meta', {}))
    if not {'dimensions', 'similarity'} <= noted.keys():
        raise IndexCapabilityError(
            f'The index {name} lacks the notes of the store in _meta. Somebody has replaced them. Build again'
        )
    return noted


def _role(name: str) -> Json:
    return {'term': {'role': name}}


def _counted(field: str) -> Json:
    return {'filter': {'exists': {'field': field}}}


# What a search could miss without an error.
_TOTALS: Json = {
    'field': {'filter': _role('field'), 'aggs': {name: _counted(name) for name in ('vector', 'name', 'words')}},
    'record': {'filter': _role('record'), 'aggs': {'fields': {'sum': {'field': 'siblings'}}}},
    'write': {
        'filter': _role('write'),
        'aggs': {name: {'sum': {'field': name}} for name in ('records', 'fields')},
    },
}


# Where the answer has each number.
_WAYS = {
    **{role: (role, 'doc_count') for role in ('field', 'record', 'write')},
    **{f'field.{name}': ('field', name, 'doc_count') for name in ('vector', 'name', 'words')},
    'record.fields': ('record', 'fields', 'value'),
    **{f'write.{name}': ('write', name, 'value') for name in ('records', 'fields')},
}


class OpenSearchStore:
    """A collection in the indexes whose names begin with ``prefix``, which the first catalog and each build create.

    ``send`` sends one HTTP request: ``send(method, path, body)`` returns the status and the body of the answer. It
    returns every answer, also a refusal such as 404, and raises an ``OSError`` if there is none. The body is JSON in
    bytes or None, and is always sent with ``Content-Type: application/json``. The address, credentials, TLS, a
    signature, time limits and the repetition of a request without an answer belong to ``send``. Several threads may
    call it at once.
    """

    def __init__(self, send: Send, prefix: str) -> None:
        if not isinstance(prefix, str) or not re.fullmatch(r'[a-z][a-z0-9_-]{0,62}', prefix):  # pyright: ignore[reportUnnecessaryIsInstance] - None from settings
            raise ValueError(
                'The prefix of the indexes has 1 to 63 of the characters a-z, 0-9, _ and -, and starts with a letter'
            )
        if not callable(send):
            raise ValueError('`send` must be a function that sends one request')  # pyright: ignore[reportUnreachable]
        self._prefix: str = plain(prefix)
        self._requests: Requests = Requests(send, self.location)
        self._failed: set[str] = set()
        self._layouts: dict[str, tuple[int, str, bool]] = {}
        self._completion_checked: set[str] = set()
        # The builds of which this handle has seen a vector.
        self._looked: set[str] = set()
        # For a build a query that finds one record by its attribute.
        self._known: dict[str, Json] = {}

    @property
    def location(self) -> str:
        return f'OpenSearch indexes {self._prefix}-*'

    @property
    def ranking(self) -> str:
        """Asks the server for its version each time, because it can be upgraded while this handle is open."""
        with self._answers():
            major, *_ = self._server()
            return f'opensearch/{_RANKING_VERSION} words=bm25 search=exact window={WINDOW} server={major}'

    @property
    def window(self) -> int | None:
        return WINDOW

    # The server

    def _server(self) -> tuple[int, ...]:
        """The version. In its compatibility mode, OpenSearch says 7.10 and leaves out what it is."""
        match part(self._requests.ask('GET', '/'), 'version'):
            case {'distribution': 'opensearch', 'number': str(number)}:
                return tuple(map(int, number.partition('-')[0].split('.')))
            case _:
                raise IndexCapabilityError(
                    'The server does not say that it is OpenSearch. Elasticsearch is not supported, and neither is the '
                    'compatibility mode of OpenSearch (compatibility.override_main_response_version)'
                )

    def _require_server(self) -> None:
        found = self._server()
        if found < MINIMUM_SERVER:
            least, version = ('.'.join(map(str, numbers)) for numbers in (MINIMUM_SERVER, found))
            raise IndexCapabilityError(f'The index needs OpenSearch {least} or later; this server has {version}')

    def require_vectors(self, build_id: str) -> None:
        """Whether a search may still bring a script, which an operator can switch off after the build."""
        with self._build(build_id):
            name, (dimensions, _, _) = self._name(build_id), self._layout(build_id)
            # No document has this role, so nothing is computed. First without a script: if the server refuses that too,
            # such as for a closed index, scripts are not the reason.
            _ = self._search(name, {'query': all_of([_role('none')])})
            self._require_scripts(name, compared([1.0] * dimensions, [_role('none')]))
            self._require_width(build_id)

    def _require_width(self, build_id: str) -> None:
        """Look at one vector. Of a masked one OpenSearch 2.19 gives another width, and compares it without an error.
        For OpenSearch 3 no document has it."""
        self._looked.discard(build_id)  # so that the next search looks again if this one refuses
        name, (dimensions, _, _) = self._name(build_id), self._layout(build_id)
        with_vector = all_of([_role('field'), {'exists': {'field': 'vector'}}])
        asked: Json = {'query': with_vector, 'sort': [*SCORED], 'size': 1, 'script_fields': _VECTOR}
        hits = _hits(self._search(name, asked))
        if any(len(_numbers(hit)) != dimensions for hit in hits):
            raise _hidden(name, 'vector', 'has another width in')
        if not hits and self._written_vectors(build_id):
            raise _hidden(name, 'vector')
        self._looked.add(build_id)

    def _written_vectors(self, build_id: str) -> int:
        totals = self._written_totals(self._name(build_id))
        if totals is None:
            raise IndexStorageError(
                f'Build {build_id} is not finished, or has lost its totals, so nobody can tell whether it has vectors',
                location=self.location,
            )
        return totals['field.vector']

    @contextmanager
    def _comparing(self, build_id: str) -> Generator[None]:
        """For what needs a script. If the server refused something, the error says whether a setting of the index was
        changed, or whether scripts are forbidden."""
        try:
            yield
        except RefusedRequestError as error:
            if error.status == _NO_SCRIPT:
                with suppress(IndexStorageError):  # if nobody can ask now, the first refusal is what counts
                    self.require_as_made(build_id)
                    self.require_vectors(build_id)
            raise

    def _require_scripts(self, name: str, query: Json) -> None:
        try:
            _ = self._search(name, {'query': query})
        except RefusedRequestError as error:
            if error.status != _NO_SCRIPT:
                raise
            raise IndexCapabilityError(
                f'The server refuses a search with a script ({error.status} {error.kind}). The index needs inline '
                'scripts (script.allowed_types) and expensive queries (search.allow_expensive_queries)'
            ) from None

    # The catalog

    def catalog_version(self) -> str | None:
        with self._answers(), self._requests.looking(whole=False):
            stored = self._catalog_head()
            return None if stored is None else _version_of(stored)

    def read_catalog(self) -> StoredCatalog | None:
        with self._answers(), self._requests.looking(whole=True):
            stored = self._catalog()
            if stored is None:
                return None
            _require_format(self.location, part(stored, '_source', 'format'))
            version, document = (read_text(part(stored, '_source', name)) for name in ('version', 'document'))
            return StoredCatalog(version, document)

    def _catalog_head(self) -> Json | None:
        """The version of the catalog and the numbers of its last write, without its document.

        For any part of the source the server loads all of it, with every evaluation report, and each search asks twice.
        """
        stored = self._catalog('&_source=false&stored_fields=_routing')
        if stored is not None and '_routing' not in stored:  # written by a candidate of 1.0.0
            stored = self._catalog()
            if stored is not None:
                _require_format(self.location, part(stored, '_source', 'format'))
        return stored

    def _catalog(self, chosen: str = '') -> Json | None:
        """The document, or None for a collection that nobody finished to create."""
        stored = self._stored_catalog(chosen)
        if stored is None and self._had_catalog():
            stored = self._stored_catalog(chosen)  # which another process may have written between the two requests
            if stored is None:
                raise IndexStorageError(
                    f'The collection has lost its catalog, or something else made the index {self._prefix}-catalog',
                    location=self.location,
                )
        return stored

    def _stored_catalog(self, chosen: str) -> Json | None:
        """From the primary shard, which has every write, without waiting for a refresh."""
        try:
            return self._requests.ask('GET', f'/{self._prefix}-catalog/_doc/catalog?preference=_primary{chosen}')
        except RefusedRequestError as error:
            if error.missing:
                return None
            raise

    def _had_catalog(self) -> bool:
        """Whether anything was ever written to its index. False if there is none, or if a reader may not ask."""
        try:
            return _was_written(self._catalog_statistics(), f'{self._prefix}-catalog')
        except RefusedRequestError as error:
            if error.missing or error.status in _FORBIDDEN:
                return False
            raise  # such as a server in trouble, whose silence would let the next build begin a new collection

    def _catalog_statistics(self) -> Json:
        stats = self._requests.ask('GET', f'/{self._prefix}-catalog/_stats?level=shards')
        if part(stats, '_shards', 'failed') != 0:
            raise IndexStorageError('The statistics of the catalog failed on a copy', location=self.location)
        return stats

    def replace_catalog(self, document: str, expected: str | None) -> str:
        with self._answers():
            # Not the number that OpenSearch counts up: that would come back after an old copy was restored.
            version = str(uuid.uuid4())
            condition = self._prepare_catalog_write(expected)
            body = {'format': FORMAT, 'version': version, 'document': document}
            try:
                # Through an alias that must exist, or else the server would make an index that was deleted meanwhile.
                # The routing says the version again, for `_catalog_head`. With one shard it leads nowhere else.
                path = f'/{self._prefix}-catalog-write/_doc/catalog?{condition}&require_alias=true&routing={version}'
                _ = part(self._requests.ask('PUT', path, body), '_seq_no')
            except RefusedRequestError as error:
                if not self._has_lost(error):
                    raise
                # A request that was repeated after a lost answer conflicts with itself.
                if self.catalog_version() != version:
                    raise _changed() from None
            return version

    def _has_lost(self, error: RefusedRequestError) -> bool:
        """Whether the catalog is another one now, or gone. An index that is there without its alias is damage."""
        return error.status == _CONFLICT or (error.missing and not self._exists(f'{self._prefix}-catalog'))

    def _prepare_catalog_write(self, expected: str | None) -> str:
        """Create the index for a new catalog, or find the write condition for an existing version."""
        if expected is None:
            self._create_catalog_index()
            return 'op_type=create'
        stored = self._catalog_head()
        if stored is None or _version_of(stored) != expected:
            raise _changed()
        number, term = (read_number(part(stored, name)) for name in ('_seq_no', '_primary_term'))
        return f'if_seq_no={number}&if_primary_term={term}'

    def _create_catalog_index(self) -> None:
        self._require_server()
        name, settings, creation = f'{self._prefix}-catalog', {'index': _INDEX}, uuid.uuid4().hex
        mapping = {**_CATALOG, '_meta': {'creation': creation}}
        try:
            self._create_index(name, settings, mapping)
        except RefusedRequestError as error:
            if error.kind == 'mapper_parsing_exception':
                raise IndexCapabilityError(
                    'The server refuses the field type knn_vector: it lacks the k-NN plugin, or a template of an '
                    'operator changes the index'
                ) from None
            raise
        self._require_catalog_index(name, mapping, settings)

    def _require_catalog_index(self, name: str, mapping: Json, settings: Json) -> None:
        made = cast('Json', self._mappings(name))
        is_own = _found_creation(made) == _found_creation(mapping)
        try:
            # Without the creation, which can be another one: two processes can begin the same collection.
            require_as_sent(name, _CATALOG, made)
            shown = self._settings(name)
            _require_whole_copies(shown)
            require_settings(name, settings, shown)
        except IndexCapabilityError as error:
            # Only what this call made and nobody used. It would refuse the next attempt too.
            if is_own and self._delete_if_unwritten(name):
                raise
            raise IndexCapabilityError(
                f'{error}. To begin the collection, delete the index {name} first, if it holds no catalog'
            ) from None

    def _delete_if_unwritten(self, name: str) -> bool:
        """False if anything is in doubt. A failure here does not hide why the index is refused."""
        with suppress(IndexStorageError):
            if _is_unwritten(self._catalog_statistics(), name):
                return part(self._requests.ask('DELETE', f'/{name}'), 'acknowledged') is True
        return False

    def _create_index(self, name: str, settings: Json, mapping: Json) -> None:
        """Create the index with an alias for writes, or leave the one that is there."""
        body: Json = {'settings': settings, 'mappings': mapping, 'aliases': {f'{name}-write': {}}}
        try:
            made = self._requests.ask('PUT', f'/{name}', body)
        except RefusedRequestError as error:
            if error.kind == 'resource_already_exists_exception':
                return
            raise
        if not part(made, 'shards_acknowledged'):
            raise IndexStorageError('The shard of a new index did not start in time', location=self.location)

    # Building

    def lease(self, build_id: str) -> AbstractContextManager[None]:
        """Does nothing: the builder can run on another host, and a lost connection would not prove that it is dead."""
        require_build_id(build_id)
        return nullcontext()

    def is_abandoned(self, build_id: str) -> bool | None:
        """Unknown, for the same reason."""
        require_build_id(build_id)
        return None

    def create(self, build_id: str, layout: Layout) -> None:
        name = self._name(build_id)
        with self._answers():
            # Tells a request that was repeated after a lost answer from a second creation.
            creation = uuid.uuid4().hex
            # Without the search structure for near vectors, which an exact search does not use. Until the end of the
            # build nobody searches.
            mapping = _mapping(
                {
                    'dimensions': layout.dimensions,
                    'similarity': layout.similarity,
                    'creation': creation,
                    _COMPLETION: 1,
                }
            )
            self._create_index(name, {**_SETTINGS, 'index.refresh_interval': '-1'}, mapping)
        with self._build(build_id):  # which can be discarded and removed from now on
            made, settings = cast('Json', self._mappings(name)), self._settings(name)
            if part(made, '_meta', 'creation') != creation:
                raise IndexStateError(f'Build {build_id} exists already')
            # For each build, and not once for the collection, because an operator can change the server in between.
            _require_whole_copies(settings)
            self._require_scripts(name, compared([1.0], []))
            require_as_sent(name, mapping, made)
            require_settings(name, _SETTINGS, settings)
            self._completion_checked.discard(build_id)
            _ = self._layouts.pop(build_id, None)
            self._failed.discard(build_id)  # from a write before the build existed

    def waiting(self) -> AbstractContextManager[None]:
        return self._requests.waiting()

    def require_as_made(self, build_id: str) -> None:
        """Only what can change the answers of a finished build: a newer server can show more than the one before it."""
        name = self._name(build_id)
        try:
            with self._build(build_id):
                made = cast('Json', self._mappings(name))
                mapping = _mapping(_noted(name, made))
                completion = _completion_mapping(made)
                if 'bytes' in cast('Json', part(made, 'properties')):
                    require_kept(name, mapping, made)
                else:  # a build of a candidate of 1.0.0, of which nobody knows how it was made
                    properties = _without(cast('Json', mapping['properties']), 'bytes')
                    require_as_sent(name, {**mapping, 'properties': properties}, made)
                require_settings(name, _SEARCHED, self._settings_of_a_reader(name), may_have_more=True)
                if completion:
                    self._require_completion_fields(name)
                self._require_found(build_id, completion=completion)
                if completion:
                    self._completion_checked.add(build_id)
        except BaseException:
            self._completion_checked.discard(build_id)
            raise

    def _require_found(self, build_id: str, *, completion: bool) -> None:
        """Look for some records by what they hold. By a masked field the server finds nothing, and does not say so."""
        name = self._name(build_id)
        # First one with an attribute, because the others can all be without.
        first = self._with_attribute(name)
        sizes = dict([*first, *self._sizes(name, _records(None), _LOOKED)])
        for texts in islice(divided(sizes.items()), 1):
            rows = self._held(name, texts)
            has_prefix = self._require_ways(name, texts, rows, completion=completion)
            if completion and not has_prefix:
                self._require_prefix_found(name)
            if first:
                self._known[build_id] = _known_by(rows[0])

    def _sizes(self, name: str, query: Json, most: int) -> list[tuple[str, int]]:
        hits = _hits(self._search(name, {'query': query, 'sort': _SIZED, 'size': most}))
        # The id of a field is that of its record and a position.
        if any(cast('str', hit['_id']).partition('-')[0] != digest(_size(hit)[0]) for hit in hits):
            raise _hidden(name, 'record')
        return list(map(_size, hits))

    def _with_attribute(self, name: str) -> list[tuple[str, int]]:
        """One record that has an attribute, if there is any. It is found also if the attributes are masked."""
        # By nothing else, because a rule can hide that too, and then it would seem that no record has one.
        found = self._sizes(name, {'exists': {'field': 'attributes'}}, 1)
        # A user from whom the field is hidden finds none either.
        if not found and 'attributes' not in cast('Json', part(self._mappings(name), 'properties')):
            raise _hidden(name, 'attributes')
        return found

    def _require_filter(self, build_id: str, condition: Filter) -> None:
        """Refuse an answer if its filter could not work: by an attribute that is masked or hidden the server finds
        nothing, so `none_of` would leave out nothing. Asked after the answer, because such a rule can come at any time.
        """
        if not (condition.any_of or condition.none_of):
            return
        with self._build(build_id):
            name, known = self._name(build_id), self._known_of(build_id)
            if known is not None and self._count(name, known) != 1:
                raise _hidden(name, 'attributes')

    def _known_of(self, build_id: str) -> Json | None:
        """What has to find one record of this build, or None if no record has an attribute."""
        if build_id not in self._known:
            name = self._name(build_id)
            texts = [text for text, _ in self._with_attribute(name)]
            if not texts:
                return None  # not kept, because it can be wrong while a rule changes
            self._known[build_id] = _known_by(self._held(name, texts)[0])
        return self._known[build_id]

    def _count(self, name: str, query: Json) -> int:
        # Not `_count`, which does not say that the server stopped it before its end.
        found = self._search(name, {'query': query, 'size': 0, 'track_total_hits': True})
        return read_number(part(found, 'hits', 'total', 'value'))

    def _held(self, name: str, texts: list[str]) -> list[RecordRow]:
        """Without the payload, which can be large and is found by nothing."""
        return [_record(one, lean=True) for one in self._part(name, texts, 'stored.fields,stored.attributes')]

    def _require_ways(self, name: str, texts: list[str], rows: Sequence[RecordRow], *, completion: bool) -> bool:
        ways = ways_to(rows, completion=completion)
        field = not_found_by(self._found_by(name, texts, ways)) if ways else None
        if field is not None:
            raise _hidden(name, field)
        return NAME_PREFIX in ways

    def _require_prefix_found(self, name: str) -> None:
        # A build's first few records may have no exact texts. Use a known legacy exact field to exercise the keyword.
        query = all_of([_role('field'), {'exists': {'field': 'name'}}])
        found = self._search(name, {'query': query, 'sort': [*SCORED], 'size': 1})
        for hit in _hits(found):
            record, _, _, _ = _place(hit)
            if not self._require_ways(name, [record], self._held(name, [record]), completion=True):
                raise _damaged()

    def _require_completion_fields(self, name: str) -> None:
        indexed_name = {'exists': {'field': 'name'}}
        head = {'exists': {'field': NAME_PREFIX}}
        mismatched = any_of(
            [
                {'bool': {'filter': [indexed_name], 'must_not': [head]}},
                {'bool': {'filter': [head], 'must_not': [indexed_name]}},
            ]
        )
        query = {'query': _role('field'), 'size': 0, 'aggs': {'mismatch': {'filter': mismatched}}}
        found = self._search(name, query)
        if read_number(part(found, 'aggregations', 'mismatch', 'doc_count')):
            raise IndexStorageError('The build has inconsistent name completion fields')

    def _found_by(self, name: str, texts: list[str], ways: Mapping[str, Json]) -> dict[str, int]:
        """How many documents of these records each query finds."""
        counted = {way: {'filter': query} for way, query in ways.items()}
        found = self._search(name, {'query': one_of('record', texts), 'size': 0, 'aggs': counted})
        return {way: read_number(part(found, 'aggregations', way, 'doc_count')) for way in ways}

    def _settings(self, name: str) -> Json:
        """Those that were set, and the defaults of the others."""
        shown = self._requests.ask('GET', f'/{name}/_settings?flat_settings=true&include_defaults=true')
        return cast('Json', part(shown, name))

    def _settings_of_a_reader(self, name: str) -> Json:
        try:
            return self._settings(name)
        except RefusedRequestError as error:
            if error.status not in _FORBIDDEN:
                raise
            raise IndexCapabilityError(
                f'The role may not read the settings of the index {name}, so nobody can tell whether they are as the '
                'store made them. Give it the right `indices:monitor/settings/get`'
            ) from None

    def write(self, build_id: str, rows: Sequence[RecordRow]) -> None:
        try:
            with self._build(build_id):
                _, similarity, completion = self._layout(build_id)
                announced = {'role': 'write', 'records': len(rows), 'fields': sum(len(row.fields) for row in rows)}
                # First and in a request of its own, so that `finish` misses every row that is not stored after it.
                self._store(build_id, [(f'write-{uuid.uuid4().hex}', json.dumps(announced).encode())])
                self._store(
                    build_id,
                    (document for row in rows for document in _documents(row, similarity, completion=completion)),
                )
        except BaseException:
            # The server may know nothing of it, for example if there was no connection.
            self._failed.add(build_id)
            raise

    def _store(self, build_id: str, documents: Iterable[tuple[str, bytes]]) -> None:
        name = self._name(build_id)
        try:
            self._requests.create_documents(f'{name}-write', documents)
        except RefusedRequestError as error:
            if error.kind == BLOCKED and self._is_finished(name):
                raise IndexStateError(f'Build {build_id} is finished, so it takes no more') from None
            raise

    def _is_finished(self, name: str) -> bool:
        """Also False if the server cannot say: then the failure that led here is what counts."""
        try:
            return self._written_totals(name) is not None
        except IndexStorageError:
            return False

    def finish(self, build_id: str) -> None:
        name = self._name(build_id)
        with self._build(build_id):
            if self._written_totals(name) is None:
                if build_id in self._failed:
                    raise IndexStateError(f'Build {build_id} lacks the records of a write that failed')
                self._write_totals(name, build_id)
            # A second call repeats this, because the first one can have been interrupted before it.
            if part(self._requests.ask('PUT', f'/{name}/_block/write'), 'acknowledged') is not True:
                raise IndexStorageError('The server did not block writes to a finished build')
            # Again, because a parameter that was added meanwhile holds for the records that came after it.
            made = cast('Json', self._mappings(name))
            require_as_sent(name, _mapping(_noted(name, made)), made)
            require_settings(name, _SETTINGS, self._settings(name), may_have_more=True)
            self._refresh(name)
            if _completion_mapping(made):
                self._require_completion_fields(name)

    def compact(self, build_id: str) -> None:
        """Give back about two thirds of the space, which can take minutes. A small build stays as it is."""
        with self._build(build_id):
            compact(self._requests, self._name(build_id), partial(self._size_of_vectors, build_id))

    def _size_of_vectors(self, build_id: str) -> int:
        totals = self._written_totals(self._name(build_id))
        if totals is None:
            raise IndexStateError(f'Build {build_id} is not finished')
        dimensions, _, _ = self._layout(build_id)
        return 4 * dimensions * totals['field.vector']

    def _write_totals(self, name: str, build_id: str) -> None:
        self._refresh(name)
        totals = self._totals(name)
        if (totals['record'], totals['field'], totals['record.fields']) != (
            totals['write.records'],
            totals['write.fields'],
            totals['write.fields'],
        ):
            raise IndexStorageError(f'Build {build_id} has lost rows before it was finished')
        self._store(build_id, [('totals', json.dumps({'role': 'totals', 'stored': totals}).encode())])

    def _refresh(self, name: str) -> None:
        """Make every row visible in every copy of the shard. One that is missing is later made from the others."""
        self._requests.require_shards(self._requests.ask('POST', f'/{name}/_refresh'))

    def _totals(self, name: str) -> dict[str, int]:
        # Without a query every document has the score 1. Document-level security adds to the scores of its user, even
        # if it hides nothing, and a similarity is read from a score: the hits would be wrong without a sign.
        answer = self._search(name, {'size': 1, 'sort': [{'_score': 'desc'}], 'aggs': _TOTALS})
        if any(_score(hit) != 1 for hit in _hits(answer)):
            raise IndexCapabilityError(
                'The server changes the scores of a search, as document-level security does, also if it hides nothing. '
                'The index needs one user that sees every document whole, without such a rule'
            )
        found = part(answer, 'aggregations')
        return {title: int(cast('float', part(found, *way))) for title, way in _WAYS.items()}

    def _written_totals(self, name: str) -> dict[str, int] | None:
        """What `finish` counted, or None before that. It is read by its id, so it needs no refresh."""
        found = dict(self._stored_under(name, ['totals']))
        return cast('dict[str, int] | None', found.get('totals'))

    def counts(self, build_id: str) -> Counts:
        name = self._name(build_id)
        with self._build(build_id):
            written, totals = self._written_totals(name), self._totals(name)
        if written != totals:
            # Everything is there but the vectors: for OpenSearch 3 no document has a masked one.
            if isinstance(written, dict) and {**written, 'field.vector': 0} == totals:
                raise _hidden(name, 'vector')
            raise IndexStorageError(
                f'Build {build_id} is not finished, or has lost rows or got others since then', location=self.location
            )
        return Counts(records=totals['record'], fields=totals['field'], vectors=totals['field.vector'])

    def remove(self, build_id: str) -> None:
        name = self._name(build_id)
        self._completion_checked.discard(build_id)
        with self._answers():
            try:
                deleted = self._requests.ask('DELETE', f'/{name}')
            except RefusedRequestError as error:
                if error.missing:
                    return
                raise
            if part(deleted, 'acknowledged') is not True:
                raise IndexStorageError('The server did not delete a build', location=self.location)

    # Reading

    def _name(self, build_id: str) -> str:
        require_build_id(build_id)
        return f'{self._prefix}-{build_id}'

    @contextmanager
    def _answers(self) -> Generator[None]:
        """Whatever fails while the answers of the server are read is an error of the store, which names it.

        A proxy, or a service that only looks like OpenSearch, can give answers of any other form. The cause can
        quote stored text, so it is not told and stays in ``__context__``.
        """
        with located(self.location):
            try:
                yield
            except SemanticIndexError:
                raise
            except (LookupError, TypeError, ValueError, AttributeError, OverflowError) as error:
                if self._requests.is_of_send(error):
                    raise
                raise IndexStorageError(f'OpenSearch gave an answer of another form ({type(error).__name__})') from None

    @contextmanager
    def _build(self, build_id: str) -> Generator[None]:
        """If a request fails and the index of the build is not there, the error says so."""
        name = self._name(build_id)
        try:
            with self._answers():
                yield
        except StoreTimeoutError:
            raise  # which says nothing about the index, and the next question could take as long
        except IndexStorageError:
            if self._exists(name):
                raise
            raise gone(build_id) from None

    def _exists(self, name: str) -> bool:
        """Whether an index is there, also if the server cannot say: then the failure that led here is what counts."""
        try:
            _ = self._mappings(name)
        except IndexStorageError as error:
            return not (isinstance(error, RefusedRequestError) and error.missing)
        return True

    def _mappings(self, name: str) -> object:
        """How an index stores its documents, with what the store noted in `_meta` when it created it."""
        return part(self._requests.ask('GET', f'/{name}/_mapping'), name, 'mappings')

    def _layout(self, build_id: str) -> tuple[int, str, bool]:
        """The dimensions and the similarity of a build, which never change."""
        if build_id not in self._layouts:
            mappings = cast('Json', self._mappings(self._name(build_id)))
            if 'vector' not in cast('Json', part(mappings, 'properties')):  # as field-level security shows it
                raise _hidden(self._name(build_id), 'vector')
            dimensions = part(mappings, '_meta', 'dimensions')
            if dimensions != part(mappings, 'properties', 'vector', 'dimension'):  # which the server keeps
                raise IndexStorageError(f'Build {build_id} is damaged: it states another width of its vectors')
            similarity = part(mappings, '_meta', 'similarity')
            if similarity not in SIMILARITIES:
                raise IndexStorageError(f'Build {build_id} is damaged: it states an unknown similarity')
            self._layouts[build_id] = cast('int', dimensions), cast('str', similarity), _completion_mapping(mappings)
        return self._layouts[build_id]

    def _search(self, name: str, body: Json) -> Json:
        """A complete answer. One copy of the shard answers all requests for a build, as long as it is there."""
        path = f'/{name}/_search?preference={name}&allow_partial_search_results=false'
        found = self._requests.ask('POST', path, {'track_total_hits': False, '_source': False, **body})
        if part(found, 'timed_out'):
            raise StoreTimeoutError('The server stopped a search before its end', location=self.location)
        self._requests.require_shards(found)
        return found

    def _hits(
        self, name: str, body: Json, size: int, *, first: tuple[int, ...] = (), later: tuple[int, ...] = ()
    ) -> Iterator[Json]:
        """All hits of a query with a unique order. A finished index does not change between two requests.

        ``first`` and ``later``: the pauses if the server has too much to do, for the first request and for the others.
        """
        after: Json = {}
        pauses = first
        while True:
            with self._requests.waiting(pauses):
                hits = _hits(self._search(name, {**body, **after, 'size': size}))
            pauses = later
            yield from hits
            if len(hits) < size:
                return
            if after == (after := {'search_after': hits[-1]['sort']}):
                raise IndexStorageError('The server gave the same part of an answer twice', location=self.location)

    def _stored_under(self, name: str, ids: Sequence[str], what: str = 'stored') -> Iterator[tuple[str, Json]]:
        """Each id that a document has, with what it stores, or with a part of that."""
        for some in batched(ids, _READ):
            path = f'/{name}/_mget?preference={name}&_source_includes={what}'
            found = self._requests.ask('POST', path, {'ids': some})
            self._requests.require_time(found)
            for document in _all_documents(found, len(some)):
                if part(document, 'found'):
                    yield cast('str', document['_id']), cast('Json', part(document, '_source', 'stored'))

    def read(self, build_id: str, records: Iterable[RecordId]) -> Mapping[RecordId, str]:
        asked = {record_text(record): record for record in records}
        name = self._name(build_id)
        with self._build(build_id):
            # So that a build that is not there raises also if no record is asked for.
            _ = self._written_totals(name)
            return {
                asked[text]: _payload(stored)
                for text, stored in chain.from_iterable(self._whole(name, asked, 'stored.payload'))
            }

    def scan(self, build_id: str) -> Generator[RecordRow]:
        with self._build(build_id):
            for records in self._whole(self._name(build_id)):
                yield from map(_record, records)

    def _whole(
        self, name: str, among: Iterable[str] | None = None, what: str = 'stored', most: int = _READ
    ) -> Iterator[list[tuple[str, Json]]]:
        """What the records store, in their order. No request asks for more than the server can hold at once."""
        query: Json = {'query': _records(among), 'sort': _SIZED}
        sizes = map(_size, self._hits(name, query, _FOUND, later=SHORT_PAUSES))
        parts = 0
        for texts in divided(sizes, most):
            with self._requests.waiting(SHORT_PAUSES if parts else ()):
                records = self._part(name, texts, what)
            parts += 1
            yield records
        if parts > 1:
            # The index looks into its catalog next, and a refusal of that would lose the whole answer.
            self._requests.wait_at_next_look(SHORT_PAUSES)

    def _part(self, name: str, texts: list[str], what: str) -> list[tuple[str, Json]]:
        stored = dict(self._stored_under(name, list(map(digest, texts)), what))
        if len(stored) != len(texts):
            raise _damaged()
        return [(text, stored[digest(text)]) for text in texts]

    def embedded(self, build_id: str) -> Generator[tuple[RecordId, int, str, bytes]]:
        name = self._name(build_id)
        with self._comparing(build_id), self._build(build_id):
            dimensions, _, _ = self._layout(build_id)
            size = max(1, min(_READ, MOST_BYTES // (_DIGITS * dimensions)))
            for records in self._whole(name, most=_EMBEDDED):
                rows = {row.id: row for row in map(_record, records)}
                clauses = [one_of('record', map(record_text, rows)), {'exists': {'field': 'vector'}}]
                asked: Json = {'query': all_of(clauses), 'sort': [*SCORED], 'script_fields': _VECTOR}
                for hit in self._hits(name, asked, size, first=SHORT_PAUSES, later=SHORT_PAUSES):
                    yield _embedded(hit, rows)

    def exact(self, build_id: str, name: str, condition: Filter, limit: int) -> Mapping[RecordId, int]:
        clauses: list[Json] = [{'term': {'name': digest(name)}}, *passing(condition)]
        body: Json = {'query': all_of(clauses), 'sort': [*SCORED]}
        kinds = dict[RecordId, int]()
        with self._build(build_id):
            # In the order of the records. The first field of one more record shows that the last one is complete. No
            # fewer than some hundred at once, because one record can have very many fields of this name.
            size = min(max(limit + 1, _READ), _FOUND)
            for hit in self._hits(self._name(build_id), body, size):
                place, _, kind, _ = _place(hit)
                record = record_id(place)
                if record not in kinds and len(kinds) == limit:
                    break
                kinds[record] = min(kind, kinds.get(record, kind))
        # A query without words ends here, and asks for no total.
        self._require_filter(build_id, condition)
        return kinds

    def complete_names(self, build_id: str, prefix: str, condition: Filter, limit: int) -> tuple[NameMatch, ...]:
        name = self._name(build_id)
        with self._build(build_id):
            if not self._layout(build_id)[2]:
                raise IndexCapabilityError('This build has no name completion keyword; build again')
            if build_id not in self._completion_checked:
                self.require_as_made(build_id)
            if not prefix:
                return ()
            head = prefix[:HEAD_LENGTH]
            query = all_of([_role('field'), _name_prefix_query(head), *passing(condition)])
            matches = first_names(self._completion_rows(name, query, head, limit), prefix, limit)
        self._require_filter(build_id, condition)
        return matches

    def _completion_rows(self, index: str, query: Json, head: str, limit: int) -> Iterator[NameRow]:
        for places in self._completion_pages(index, query, head, limit):
            fields = self._fields_of_places(index, places)
            for place in places:
                yield _name_row(place, fields[place[1]])

    def _fields_of_places(self, index: str, places: Sequence[_NamePlace]) -> dict[str, tuple[FieldRow, ...]]:
        """The stored fields of the records that these places name, read once for each record."""
        texts = list(dict.fromkeys(record for _, record, _, _, _ in places))
        held = self._part(index, texts, 'stored.fields')
        return {record: stored_fields(stored['fields']) for record, stored in held}

    def _completion_pages(self, index: str, query: Json, head: str, limit: int) -> Iterator[list[_NamePlace]]:
        after: Json = {}
        size = max(32, limit)
        seen, total = 0, None
        previous: tuple[str, str, int] | None = None
        while total is None or seen < total:
            with self._requests.waiting(SHORT_PAUSES if seen else ()):
                found = self._search(
                    index,
                    {
                        'query': query,
                        'sort': _PREFIX_SORT,
                        'size': size,
                        'track_total_hits': total is None,
                        **after,
                    },
                )
            hits, total = _complete_name_page(found, total, seen, size)
            if not hits:
                return
            places = _ordered_name_places(hits, head, previous)
            yield places
            previous = places[-1][:3]
            seen += len(hits)
            after = {'search_after': hits[-1]['sort']}
            size = min(_READ, size * 2)

    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        """Only ``exact`` and ``total`` notice that the server cannot apply the filter: ask one of them before you show
        anything of this."""
        with self._build(build_id):
            for (record, _, kind, _), score in self._lexical(
                build_id, words, self._best_by(build_id, words, condition)
            ):
                yield record_id(record), kind, score

    def words_all(
        self, build_id: str, words: Sequence[str], groups: Sequence[Sequence[str]], condition: Filter
    ) -> Generator[tuple[RecordId, int, float]]:
        """Only ``exact`` and ``total_all`` notice that the server cannot apply the filter: ask one of them before
        you show anything of this.
        """
        with self._build(build_id):
            eligible = _group_filters(groups)
            window = all_of([*passing(condition), *eligible], scored=any_word('words', words))
            for (record, _, kind, _), score in self._lexical(
                build_id, words, self._best(build_id, window), eligible=eligible
            ):
                yield record_id(record), kind, score

    def _best_by(self, build_id: str, words: Sequence[str], condition: Filter) -> list[str]:
        """The records with the best fields by words, as many as the window holds."""
        return self._best(build_id, all_of(passing(condition), scored=any_word('words', words)))

    def _best(self, build_id: str, query: Json) -> list[str]:
        body: Json = {'query': query, 'collapse': {'field': 'record'}, 'size': WINDOW}
        found = self._search(self._name(build_id), {**body, 'sort': [{'_score': 'desc'}, 'record']})
        return [_named(cast('list[object]', hit['sort'])[1]) for hit in _hits(found)]

    def _lexical(
        self, build_id: str, words: Sequence[str], records: Iterable[str], *, eligible: Sequence[Json] = ()
    ) -> Iterator[tuple[Place, float]]:
        """The fields of these records that match the flat scoring query and any eligibility filters."""
        if not words:
            return iter(())
        return self._scored(build_id, all_of([one_of('record', records), *eligible], scored=any_word('words', words)))

    def _scored(self, build_id: str, query: Json) -> Iterator[tuple[Place, float]]:
        body: Json = {'query': query, 'sort': [*SCORED], 'track_scores': True}
        for hit in self._hits(self._name(build_id), body, _FOUND):
            yield _place(hit), _score(hit)

    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        """Only ``exact`` and ``total`` notice that the server cannot apply the filter: ask one of them before you show
        anything of this."""
        with self._comparing(build_id), self._build(build_id):
            dimensions, similarity, _ = self._layout(build_id)
            if len(vector) != 4 * dimensions:
                raise IndexCompatibilityError('Query embedding dimensions do not match the build')
            if build_id not in self._looked:
                self._require_width(build_id)
            numbers, times = asked_of(vector, similarity)
            by_vector = self._best(build_id, compared(numbers, passing(condition)))
            by_words = self._best_by(build_id, words, condition) if words else []
            records = sorted({*by_words, *by_vector})
            fields = list(self._vector_fields(build_id, numbers, records))
            return assembled(fields, self._lexical(build_id, words, records), times)

    def _vector_fields(
        self, build_id: str, numbers: Sequence[float], records: Sequence[str]
    ) -> Iterator[tuple[Place, float]]:
        chosen = one_of('record', records)
        # Every field of these records, also without a vector: that clause only adds a score.
        query: Json = {'bool': {'filter': [chosen, _role('field')], 'should': [compared(numbers, [chosen])]}}
        return self._scored(build_id, query)

    def page_fields(
        self, build_id: str, records: Sequence[RecordId], words: Sequence[str], vector: bytes | None
    ) -> tuple[PageField, ...]:
        if not records:
            return ()
        wanted = sorted(set(map(record_text, records)))
        with self._build(build_id):
            held = dict(chain.from_iterable(self._whole(self._name(build_id), wanted, 'stored.fields')))
            if held.keys() != set(wanted):
                raise _damaged()
            lexical = dict(self._lexical(build_id, words, wanted))
            similarities = self._page_similarities(build_id, vector, wanted) if vector is not None else None
            return _stored_page_fields(held, lexical, similarities)

    def _page_similarities(self, build_id: str, vector: bytes, records: Sequence[str]) -> dict[Place, float | None]:
        with self._comparing(build_id):
            dimensions, similarity, _ = self._layout(build_id)
            if len(vector) != 4 * dimensions:
                raise IndexCompatibilityError('Query embedding dimensions do not match the build')
            numbers, times = asked_of(vector, similarity)
            fields = list(self._vector_fields(build_id, numbers, records))
            scores = products(fields, times).tolist()
        return {place: None if math.isnan(score) else score for (place, _), score in zip(fields, scores, strict=True)}

    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        clauses = [_role('record'), *passing(condition)]
        if words is not None or name is not None:
            named: list[Json] = [] if name is None else [{'term': {'all_names': digest(name)}}]
            clauses.append(any_of([any_word('all_words', words or ()), *named]))
        with self._build(build_id):
            number = self._count(self._name(build_id), all_of(clauses))
        self._require_filter(build_id, condition)
        return number

    def total_all(self, build_id: str, groups: Sequence[Sequence[str]], name: str | None, condition: Filter) -> int:
        index = self._name(build_id)
        # Repeated groups do not make it harder for one field to qualify.
        groups = tuple(dict.fromkeys(tuple(sorted(set(group))) for group in groups))
        named = one_of('all_names', () if name is None else (digest(name),))
        passes = passing(condition)
        with self._build(build_id):
            if len(groups) <= 1 or not all(groups):
                number = self._count_by_record_words(index, groups, named, passes)
            else:
                fields = all_of([_role('field'), *_group_filters(groups)])
                exact = all_of([_role('record'), named])
                number = self._distinct_word_records(index, all_of([*passes, any_of([fields, exact])]))
        self._require_filter(build_id, condition)
        return number

    def _count_by_record_words(
        self, index: str, groups: Sequence[Sequence[str]], named: Json, passes: Sequence[Json]
    ) -> int:
        """The count for at most one group, or for a group without words: the words of a whole record can tell it."""
        words = one_of('all_words', groups[0] if len(groups) == 1 else ())
        query = all_of([_role('record'), *passes, any_of([named, words])])
        return _exact_search_count(self._search(index, {'query': query, 'size': 0, 'track_total_hits': True}))

    def _distinct_word_records(self, index: str, query: Json) -> int:
        size = _FOUND
        after: str | None = None
        found = self._word_buckets(index, query, size, after)
        remaining = _exact_search_count(found)
        records = 0
        while True:
            page = read_object(part(found, 'aggregations', 'records'))
            count, documents, last = _record_bucket_counts(page, after)
            remaining -= documents
            _require_consistent_buckets(count, size, remaining)
            records += count
            _require_exact_total_size(records)
            if not remaining:
                return records
            after = _bucket_after(page, last)
            size = min(_FOUND, _TOTAL_RECORD_LIMIT - records + 1)
            found = self._word_buckets(index, query, size, after)

    def _word_buckets(self, index: str, query: Json, size: int, after: str | None) -> Json:
        composite: dict[str, object] = {'size': size, 'sources': [{'record': {'terms': {'field': 'record'}}}]}
        if after is not None:
            composite['after'] = {'record': after}
        return self._search(
            index,
            {
                'query': query,
                'size': 0,
                'track_total_hits': after is None,
                'aggs': {'records': {'composite': composite}},
            },
        )


def _group_filters(groups: Sequence[Sequence[str]]) -> list[Json]:
    return [one_of('words', group) for group in groups] or [any_of(())]


def _stored_page_fields(
    held: Mapping[str, Json], lexical: Mapping[Place, float], similarities: Mapping[Place, float | None] | None
) -> tuple[PageField, ...]:
    texts = _texts_by_place(held)
    _require_scores_of_stored_fields(texts, lexical, similarities)
    return tuple(
        PageField(
            record=record_id(place[0]),
            position=place[1],
            kind=place[2],
            text=text,
            lexical=lexical.get(place),
            similarity=similarities[place] if similarities is not None else None,
        )
        for place, text in texts.items()
    )


def _texts_by_place(held: Mapping[str, Json]) -> dict[Place, str]:
    texts: dict[Place, str] = {}
    for record, stored in held.items():
        fields = stored_fields(stored['fields'])
        for position, field in enumerate(fields):
            texts[record, position, field.kind, len(fields)] = field.text
    return texts


def _require_scores_of_stored_fields(
    texts: Mapping[Place, str],
    lexical: Mapping[Place, float],
    similarities: Mapping[Place, float | None] | None,
) -> None:
    """Scores by words are for stored fields only. Similarities, if asked for, are for each of them."""
    if not lexical.keys() <= texts.keys() or (similarities is not None and similarities.keys() != texts.keys()):
        raise _damaged()


def _exact_search_count(found: Json) -> int:
    if part(found, 'hits', 'total', 'relation') != 'eq':
        raise IndexStorageError('OpenSearch did not give an exact all-word count')
    return read_number(part(found, 'hits', 'total', 'value'))


def _record_bucket_counts(page: Json, after: str | None) -> tuple[int, int, str | None]:
    buckets = read_list(part(page, 'buckets'))
    documents = 0
    last = after
    for bucket in buckets:
        found = read_object(bucket)
        record = read_text(part(found, 'key', 'record'))
        if last is not None and record <= last:
            raise IndexStorageError('OpenSearch returned all-word count records out of order')
        last = record
        documents += read_positive(part(found, 'doc_count'))
    return len(buckets), documents, last


def _require_consistent_buckets(count: int, size: int, remaining: int) -> None:
    """A page holds no more buckets than asked for, and fewer only if no document remains."""
    if count > size or remaining < 0 or (remaining and count != size):
        raise IndexStorageError('OpenSearch returned incomplete or inconsistent all-word count buckets')


def _bucket_after(page: Json, last: str | None) -> str:
    after = read_text(part(page, 'after_key', 'record'))
    if last is None or after < last:
        raise IndexStorageError('OpenSearch returned a non-advancing all-word count cursor')
    return after


def _require_exact_total_size(records: int) -> None:
    if records > _TOTAL_RECORD_LIMIT:
        raise IndexQueryError(
            'Too many matching records for an exact all-word total; narrow the query or filter',
            code='exact_total_limit',
            record_limit=_TOTAL_RECORD_LIMIT,
            matched_records=records,
        )


def _changed() -> CatalogConflictError:
    return CatalogConflictError('The catalog changed since it was read')


def _version_of(stored: Json) -> str:
    return read_text(stored['_routing'] if '_routing' in stored else part(stored, '_source', 'version'))


def _require_format(location: str, found: object) -> None:
    if found != FORMAT:
        raise IndexCompatibilityError(
            f'{location} has format {found}, and this version of the package reads {FORMAT}', code='unsupported_format'
        )


def _require_whole_copies(settings: Json) -> None:
    if part(settings, 'settings', 'index.replication.type') != 'DOCUMENT':
        raise IndexCapabilityError(
            'The server copies indexes by segment replication, for example on OR1 instances of Amazon, and a copy '
            'can lag behind. The index needs document replication'
        )


def _was_written(stats: Json, name: str) -> bool:
    """A copy that is just starting, for an index that another process creates at this moment, says nothing yet."""
    return any(_last_write(copy) >= 0 for copy in _copies(stats, name))


def _is_unwritten(stats: Json, name: str) -> bool:
    """Whether the primary shard, which has every write first, says so itself, and no other copy says otherwise."""
    primary = [copy for copy in _copies(stats, name) if copy.get('routing', {}).get('primary') is True]
    is_told = any(copy.get('seq_no', {}).get('max_seq_no') == -1 for copy in primary)
    return is_told and not _was_written(stats, name)


def _copies(stats: Json, name: str) -> list[dict[str, dict[str, int]]]:
    return cast('_Shards', part(stats, 'indices')).get(name, {}).get('shards', {}).get('0', [])


def _last_write(copy: dict[str, dict[str, int]]) -> int:
    return copy.get('seq_no', {}).get('max_seq_no', -1)


def _hits(found: Json) -> list[Json]:
    return cast('list[Json]', part(found, 'hits', 'hits'))


def _place(hit: Json) -> Place:
    record, position, kind, siblings = cast('list[object]', hit['sort'])
    return _named(record), read_number(position), read_number(kind), read_number(siblings)


def _name_prefix_query(head: str) -> Json:
    if len(head) == HEAD_LENGTH:
        return {'term': {NAME_PREFIX: head}}
    bounds = {'gte': head}
    upper = after_prefix(head)
    if upper is not None:
        bounds['lt'] = upper
    return {'range': {NAME_PREFIX: bounds}}


def _name_place(hit: Json) -> _NamePlace:
    head, record, position, kind, siblings = cast('list[object]', hit['sort'])
    key, text, slot = read_text(head), _named(record), read_number(position)
    if hit['_id'] != f'{digest(text)}-{slot}':
        raise _damaged()
    return key, text, slot, read_number(kind), read_number(siblings)


def _ordered_name_places(hits: list[Json], head: str, previous: tuple[str, str, int] | None) -> list[_NamePlace]:
    places = [_name_place(hit) for hit in hits]
    for place in places:
        current = place[:3]
        _require_next_name(current, head, previous)
        previous = current
    return places


def _require_next_name(current: tuple[str, str, int], head: str, previous: tuple[str, str, int] | None) -> None:
    if not current[0].startswith(head) or (previous is not None and current <= previous):
        raise IndexStorageError('OpenSearch returned name fields out of order or outside their prefix')


def _complete_name_page(found: Json, total: int | None, seen: int, size: int) -> tuple[list[Json], int]:
    if total is None:
        if part(found, 'hits', 'total', 'relation') != 'eq':
            raise IndexStorageError('OpenSearch did not give an exact count of matching name fields')
        total = read_number(part(found, 'hits', 'total', 'value'))
    hits: list[Json] = [read_object(hit) for hit in read_list(part(found, 'hits', 'hits'))]
    if len(hits) != min(size, total - seen):
        raise IndexStorageError('OpenSearch returned an incomplete page of matching name fields')
    return hits, total


def _name_row(place: _NamePlace, fields: Sequence[FieldRow]) -> NameRow:
    """The row of a name field, checked against the stored fields of its record."""
    key, record, position, kind, siblings = place
    field = _field_of_place(fields, position, siblings)
    if field.kind != kind or field.name is None or field.name[:HEAD_LENGTH] != key:
        raise IndexStorageError('A name completion key disagrees with its stored field')
    return NameRow(key, field.name, record_id(record), kind, position, field.text)


def _field_of_place(fields: Sequence[FieldRow], position: int, siblings: int) -> FieldRow:
    if len(fields) != siblings or not 0 <= position < siblings:
        raise _damaged()
    return fields[position]


def _score(hit: Json) -> float:
    score = hit['_score']
    if isinstance(score, bool) or not isinstance(score, int | float) or not math.isfinite(score):
        raise _damaged()
    return score


def _named(record: object) -> str:
    """The record of a document. The server gives None for one that names none."""
    if not isinstance(record, str):
        raise _damaged()
    return record


def _damaged() -> IndexStorageError:
    return IndexStorageError('A stored record is damaged')


def _documents(row: RecordRow, similarity: str, *, completion: bool) -> Iterator[tuple[str, bytes]]:
    """The documents of a record under ids that are the same each time, so that a repeated request changes nothing."""
    text = record_text(row.id)
    shared: Json = {
        'record': text,
        'siblings': len(row.fields),
        'attributes': _attribute_tokens(row),
    }
    for position, field in enumerate(row.fields):
        document = {**shared, 'role': 'field', 'position': position, 'kind': field.kind, **_searched(field)}
        if completion and field.name is not None:
            document[NAME_PREFIX] = field.name[:HEAD_LENGTH]
        yield f'{digest(text)}-{position}', _packed(document, field.vector, similarity)
    stored = json.dumps(_stored(row))
    document = json.dumps({**shared, 'role': 'record', **_all_searched(row), 'bytes': len(stored)})
    yield digest(text), f'{document[:-1]}, "stored": {stored}}}'.encode()


def _attribute_tokens(row: RecordRow) -> list[str]:
    return [attribute_token(name, value) for name, values in row.attributes.items() for value in values]


def _all_searched(row: RecordRow) -> Json:
    searched = [_searched(field) for field in row.fields]
    return {
        'all_words': [each.get('words') for each in searched],
        'all_names': [each.get('name') for each in searched],
    }


def _stored(row: RecordRow) -> Json:
    """What is read back."""
    return {
        'payload': row.payload,
        'fields': [(field.kind, field.text, field.name) for field in row.fields],
        'attributes': dict(row.attributes),
    }


def _found_creation(made: Json) -> object:
    noted = made.get('_meta')
    return cast('Json', noted).get('creation') if isinstance(noted, dict) else None


def _hidden(name: str, field: str, what: str = 'is not found by') -> IndexCapabilityError:
    return IndexCapabilityError(
        f'A record of the index {name} {what} its own field `{field}`, so searches would be wrong. The usual '
        'reason is a rule that masks this field for the user of `send` (`masked_fields` of a role): give the store a '
        'user that sees every field as it is. The other reason is damage'
    )


def _known_by(row: RecordRow) -> Json:
    """What finds this record, but only if the server can find it by its attribute."""
    return all_of([{'ids': {'values': [digest(record_text(row.id))]}}, attribute_of(row)])


def _records(among: Iterable[str] | None) -> Json:
    return all_of([_role('record')] if among is None else [_role('record'), one_of('record', among)])


def _size(hit: Json) -> tuple[str, int]:
    """A record and the bytes that it stores."""
    text, size = cast('list[object]', hit['sort'])
    return _named(text), read_number(size)


def _without(properties: Json, name: str) -> Json:
    return {each: value for each, value in properties.items() if each != name}


def _searched(field: FieldRow) -> dict[str, str]:
    """What the server indexes of a field beside its vector."""
    words = {} if field.words is None else {'words': ' '.join(field.words)}
    return words if field.name is None else {**words, 'name': digest(field.name)}


def _packed(document: Json, vector: bytes | None, similarity: str) -> bytes:
    """Nine digits are enough to give a number of 32 bits again, and half as long as all digits."""
    text = json.dumps(document)
    if vector is not None:
        numbers = numbers_of(vector, similarity)
        text = f'{text[:-1]}, "vector": [{",".join(["%.9g"] * len(numbers)) % tuple(numbers)}]}}'
    return text.encode()


def _embedded(hit: Json, rows: Mapping[RecordId, RecordRow]) -> tuple[RecordId, int, str, bytes]:
    with _as_stored():
        text, position, kind, _ = _place(hit)
        numbers = _numbers(hit)
        vector = struct.pack(f'<{len(numbers)}f', *numbers)
        return record_id(text), kind, rows[record_id(text)].fields[position].text, vector


def _numbers(hit: Json) -> list[float]:
    [numbers] = cast('list[list[float]]', part(hit, 'fields', 'vector'))
    return numbers


def _all_documents(found: Json, asked: int) -> list[Json]:
    """One for each id that was asked for, also for one that has no document."""
    documents = cast('list[Json]', part(found, 'docs'))
    for document in documents:
        if 'error' in document:
            raise IndexStorageError(f'OpenSearch could not read a document: {kind_of(document)}')
    if len(documents) != asked:
        raise IndexStorageError(f'OpenSearch answered for {len(documents)} of {asked} documents')
    return documents


@contextmanager
def _as_stored() -> Generator[None]:
    """Whatever does not have the form in which the store wrote it is damage."""
    try:
        yield
    except (LookupError, TypeError, ValueError, AttributeError, struct.error):
        raise _damaged() from None


def _payload(stored: Json) -> str:
    payload = part(stored, 'payload')
    if not isinstance(payload, str) or not is_storable(payload):
        raise IndexStorageError('A stored payload is damaged')
    return payload


def _record(found: tuple[str, Json], *, lean: bool = False) -> RecordRow:
    """``lean``: without its payload, which was not asked for."""
    with _as_stored():
        text, stored = found
        fields, attributes = stored_fields(stored['fields']), stored_attributes(stored['attributes'])
        payload = '' if lean else _payload(stored)
        return RecordRow(id=record_id(text), payload=payload, fields=fields, attributes=attributes)
