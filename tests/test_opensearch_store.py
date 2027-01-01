"""The OpenSearch store: every check of the conformance suite, and what only this store promises.

Needs a server, see ``opensearch_subject``. Damage is made with requests of an operator. What can be shown without a
server is in ``test_opensearch_requests``.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterator
from contextlib import suppress
import itertools
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any
from typing import cast
from urllib.parse import quote

import numpy as np
import pytest

import opensearch_client
from opensearch_subject import Answer
from opensearch_subject import Server
from opensearch_subject import opensearch_subject
from opensearch_subject import server
from store_contract import ALIGNED
from store_contract import ALL
from store_contract import BUILD
from store_contract import CHECKS
from store_contract import NOT_BUILT
from store_contract import OTHER_BUILD
from store_contract import READS
from store_contract import SAMPLE
from store_contract import built
from store_contract import cell
from store_contract import collection
from store_contract import hits
from store_contract import layout
from store_contract import pack
from store_contract import record
from store_contract import rid
from store_contract import table
from terminology_semantic_index import opensearch_compact
from terminology_semantic_index.catalog import Counts
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import SemanticIndexError
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import RecordRow

# A search tells an application nothing by a warning.
pytestmark = pytest.mark.filterwarnings('error::RuntimeWarning')

type Sent = Callable[[bytes | None], Answer]

COMPLETE = Counts(records=2, fields=3, vectors=2)


@pytest.fixture
def made() -> Iterator[Server]:
    some = Server(server())
    try:
        yield some
    finally:
        some.close()


@pytest.fixture
def prefix(made: Server) -> str:
    return made.prefix()


@pytest.fixture
def store(made: Server, prefix: str) -> OpenSearchStore:
    return OpenSearchStore(made.send, prefix)


def lose(made: Server, number: int, *, arrives: bool) -> list[str]:
    """The connection is lost at one request, counted from 0. The list holds its path once that happened."""
    seen: list[str] = []
    lost: list[str] = []

    def instead(_method: str, path: str, body: bytes | None, on: Sent) -> Answer:
        seen.append(path)
        if len(seen) <= number:
            return on(body)
        made.instead = None
        lost.append(path)
        if arrives:
            _ = on(body)
        raise ConnectionResetError('the connection was lost')

    made.instead = instead
    return lost


def documents(made: Server, index: str, key: str) -> list[str]:
    """The ids of the documents of a record, as another program would find them."""
    _ = made.ask('POST', f'/{index}/_refresh')
    query = {'query': {'term': {'record': f'{key}\0s'}}, 'size': 100}
    return sorted(one['_id'] for one in made.ask('POST', f'/{index}/_search', query)['hits']['hits'])


def delete_document(made: Server, index: str, document: str) -> None:
    _ = made.ask('DELETE', f'/{index}/_doc/{quote(document, safe="")}?refresh=true')


# The conformance suite.


@pytest.mark.parametrize('check', CHECKS)
def test_the_store_keeps_its_promise(check: str) -> None:
    made = opensearch_subject()
    try:
        CHECKS[check](made)
    finally:
        made.close()


# Indexes and names.


def test_reading_and_removing_in_a_missing_collection_make_no_index(
    made: Server, prefix: str, store: OpenSearchStore
) -> None:
    assert store.catalog_version() is None
    assert store.read_catalog() is None
    store.remove(BUILD)

    assert made.indexes(prefix) == []


def test_a_collection_has_one_index_for_its_catalog_and_one_for_each_build(
    made: Server, prefix: str, store: OpenSearchStore
) -> None:
    built(store, SAMPLE)

    assert made.indexes(prefix) == [f'{prefix}-{BUILD}', f'{prefix}-catalog']
    aliases = made.ask('GET', f'/{prefix}-{BUILD}/_alias')[f'{prefix}-{BUILD}']['aliases']
    assert list(aliases) == [f'{prefix}-{BUILD}-write']

    store.remove(BUILD)

    assert made.indexes(prefix) == [f'{prefix}-catalog']


def test_no_request_holds_a_wildcard_or_leaves_the_prefix(made: Server, prefix: str, store: OpenSearchStore) -> None:
    """Every request of every operation, because all of them go through ``send``."""
    sent: list[tuple[str, str]] = []

    def watch(method: str, path: str, body: bytes | None, on: Sent) -> Answer:
        sent.append((method, path))
        return on(body)

    made.instead = watch
    built(store, SAMPLE)
    _ = store.read_catalog(), store.ranking
    for read, _nothing in READS.values():
        _ = read(store, BUILD)
    store.remove(BUILD)

    assert sent
    for method, path in sent:
        assert (method + path).isascii() and path.startswith('/'), (method, path)
        assert '*' not in path and '%2a' not in path.lower(), path
        first = path.split('?')[0].split('/')[1]
        assert first in ('', '_bulk') or first.startswith(f'{prefix}-'), path


def test_a_build_has_one_primary_shard_and_works_while_replicas_are_missing(
    made: Server, prefix: str, store: OpenSearchStore
) -> None:
    """An index template of an operator asks for more of both, and for other values of what the store sets itself."""
    changing = {'default_pipeline': 'absent', 'final_pipeline': 'absent', 'search.default_pipeline': 'absent'}
    settings = {
        'number_of_shards': 3,
        'number_of_replicas': 2,
        **changing,
        'max_result_window': 50,
        'max_terms_count': 5,
        'max_script_fields': 0,
        'mapping.total_fields.limit': 5,
        'mapping.depth.limit': 1,
        'mapping.field_name_length.limit': 3,
        'translog.durability': 'async',
    }
    template = {'index_patterns': [f'{prefix}-*'], 'priority': 500, 'template': {'settings': settings}}
    _ = made.ask('PUT', f'/_index_template/{prefix}', template)
    try:
        built(store, SAMPLE)

        index = f'{prefix}-{BUILD}'
        settled = made.ask('GET', f'/{index}/_settings')[index]['settings']['index']
        assert (settled['number_of_shards'], settled['knn']) == ('1', 'false')  # no structure for approximate search
        assert store.counts(BUILD) == COMPLETE
        assert (settled['max_result_window'], settled['max_terms_count']) == ('10000', '65536')
        assert settled['translog']['durability'] == 'request'
        assert len(list(store.embedded(BUILD))) == COMPLETE.vectors
        _ = made.ask('PUT', f'/{index}/_settings', {'index': {'max_result_window': 5000}})
        with pytest.raises(IndexStorageError, match=r'index\.max_result_window'):
            _ = list(store.words(BUILD, ['absent'], ALL))
    finally:
        _ = made.ask('DELETE', f'/_index_template/{prefix}')


SHORT = {'attributes': {'type': 'keyword', 'doc_values': False, 'ignore_above': 8}}


def add_template(made: Server, kind: str, prefix: str, properties: object) -> None:
    """For the indexes of builds, and not for that of the catalog."""
    changes = {'mappings': {'properties': properties}}
    template = changes if kind == '_template' else {'template': changes, 'priority': 500}
    _ = made.ask('PUT', f'/{kind}/{prefix}', {'index_patterns': [f'{prefix}-0*'], **template})


@pytest.mark.parametrize(
    ('kind', 'properties', 'named'),
    [('_template', SHORT, 'ignore_above'), ('_index_template', {'added': {'type': 'keyword'}}, 'added')],
    ids=['legacy', 'composable'],
)
def test_an_index_that_a_template_changes_is_refused(  # noqa: PLR0913, PLR0917 - fixtures
    made: Server, prefix: str, store: OpenSearchStore, kind: str, properties: object, named: str
) -> None:
    _ = collection(store)
    add_template(made, kind, prefix, properties)
    try:
        with pytest.raises(IndexCapabilityError, match=named):
            store.create(BUILD, layout())
    finally:
        _ = made.ask('DELETE', f'/{kind}/{prefix}')


def test_a_composable_template_does_not_change_a_field_and_switches_a_legacy_one_off(
    made: Server, prefix: str, store: OpenSearchStore
) -> None:
    """The way out for whoever may not change the legacy template."""
    _ = collection(store)
    for kind in ('_template', '_index_template'):
        add_template(made, kind, prefix, SHORT)
    try:
        store.create(BUILD, layout())
        store.require_as_made(BUILD)
    finally:
        for kind in ('_template', '_index_template'):
            _ = made.ask('DELETE', f'/{kind}/{prefix}')


SEARCHED_ANOTHER_WAY = {
    'type': 'text',
    'analyzer': 'words',
    'search_analyzer': 'simple',
    'similarity': 'BM25',
    'index_options': 'freqs',
}


@pytest.mark.parametrize(
    ('path', 'change', 'named'),
    [
        ('_settings', {'index': {'max_terms_count': 5}}, 'index.max_terms_count'),
        ('_mapping', {'properties': {'words': SEARCHED_ANOTHER_WAY}}, 'search_analyzer'),
    ],
    ids=['setting', 'mapping'],
)
def test_a_finished_build_that_an_operator_changed_is_not_as_it_was_made(  # noqa: PLR0913, PLR0917 - fixtures
    made: Server, prefix: str, store: OpenSearchStore, path: str, change: object, named: str
) -> None:
    built(store, SAMPLE)
    assert hasattr(store, 'require_as_made'), 'the store cannot be asked whether a build is as it was made'
    cast('Any', store).require_as_made(BUILD)

    _ = made.ask('PUT', f'/{prefix}-{BUILD}/{path}', change)

    with pytest.raises(SemanticIndexError, match=named):
        cast('Any', store).require_as_made(BUILD)


# What a finished build needs.
LIMITS = {'max_result_window': 10_000, 'max_terms_count': 65_536, 'max_script_fields': 1}


def limits_at(factor: float) -> dict[str, int]:
    return {name: int(least * factor) for name, least in LIMITS.items()}


@pytest.mark.parametrize(
    'rows',
    [
        [],
        [record('K1', cell(searched=False, vector=None))],
        [
            record('K1', cell('\u4e2d\u6587 caf\u00e9'), cell('alpha', kind=1, searched=False)),
            record('K2', attributes={'a': ()}),
        ],
        [record(f'K{number:02}', cell(f'Alpha_{number}')) for number in range(20)],
    ],
    ids=['no-record', 'text-that-nothing-finds', 'no-plain-word', 'more-than-are-looked-at'],
)
def test_a_healthy_build_is_never_taken_for_one_with_masked_fields(
    store: OpenSearchStore, rows: list[RecordRow]
) -> None:
    """A wrong refusal would stop a service at its first search."""
    built(store, rows)

    store.require_as_made(BUILD)


def test_a_look_for_masked_fields_costs_the_same_for_a_large_build(made: Server, prefix: str) -> None:
    asked: list[str] = []

    def send(method: str, path: str, body: bytes | None) -> Answer:
        asked.append(f'{method} {path.split("?", maxsplit=1)[0].rsplit("/", 1)[-1]}')
        return made.send(method, path, body)

    counts: list[list[str]] = []
    for build, number in ((BUILD, 1), (OTHER_BUILD, 700)):
        rows = [record(f'K{one:03}', cell(name='alpha'), attributes={'a': ('b',)}) for one in range(number)]
        built(OpenSearchStore(made.send, prefix), rows, build)
        asked.clear()
        OpenSearchStore(send, prefix).require_as_made(build)
        counts.append(list(asked))

    assert counts[0] == counts[1]
    assert counts[0][-3:] == ['POST _search', 'POST _mget', 'POST _search']


def masking(made: Server, field: str) -> Callable[[str, str, bytes | None], Answer]:
    """As a server answers whose security plugin masks the field: nothing is found by it, and no error says so."""
    asked = re.compile(b'({"terms?": {)"%b": ' % field.encode())
    return lambda method, path, body: made.send(method, path, body and asked.sub(rb'\1"masked": ', body))


@pytest.mark.parametrize('field', ['attributes', 'name', 'all_names', 'words', 'all_words'])
def test_a_record_that_is_not_found_by_what_it_holds_is_refused_and_the_field_is_named(
    made: Server, prefix: str, field: str
) -> None:
    built(OpenSearchStore(made.send, prefix), [record('K1', cell(name='alpha'), attributes={'a': ('b',)})])

    with pytest.raises(IndexCapabilityError, match=f'`{field}`.*`masked_fields`') as refused:
        OpenSearchStore(masking(made, field), prefix).require_as_made(BUILD)

    assert refused.value.code == 'missing_capability'
    assert f'the index {prefix}-{BUILD} is not found by its own field `{field}`' in str(refused.value)


def test_a_record_that_is_named_otherwise_than_it_is_stored_is_refused_and_the_field_is_named(
    made: Server, prefix: str, store: OpenSearchStore
) -> None:
    """As a server answers that masks the names of the records: it sorts by something else and says nothing."""
    built(store, [record('K1')])

    def send(method: str, path: str, body: bytes | None) -> Answer:
        status, content = made.send(method, path, body)
        if '/_search' not in path:
            return status, content
        answered = json.loads(content)
        for hit in answered['hits']['hits']:
            hit['sort'][0] = 'masked\0s'
        return status, json.dumps(answered).encode()

    with pytest.raises(IndexCapabilityError, match='`masked_fields`') as refused:
        OpenSearchStore(send, prefix).require_as_made(BUILD)

    assert f'the index {prefix}-{BUILD} is not found by its own field `record`' in str(refused.value)


def test_a_look_for_masked_fields_reads_large_records_in_one_request(
    made: Server, prefix: str, store: OpenSearchStore
) -> None:
    """Each of these records is as large as a group of records may be."""
    large = json.dumps({'text': 'x' * (5 * 1024 * 1024)})
    built(store, [record(f'K{number}', payload=large) for number in range(3)])
    read: list[str] = []

    def send(method: str, path: str, body: bytes | None) -> Answer:
        read.extend([path] if '/_mget' in path else [])
        return made.send(method, path, body)

    OpenSearchStore(send, prefix).require_as_made(BUILD)

    assert len(read) == 1


@pytest.mark.parametrize('field', ['words', 'all_words'])
@pytest.mark.parametrize('of_one_record', [True, False], ids=['one-record', 'two-records'])
def test_a_masked_field_of_words_is_noticed_behind_a_text_that_is_not_searched_by_words(
    made: Server, prefix: str, field: str, of_one_record: bool
) -> None:
    """Such as a joined text for the model alone, which many profiles have beside the names."""
    joined, name = cell('for the model alone', searched=False), cell('alpha', kind=1)
    rows = [record('K1', joined, name)] if of_one_record else [record('K1', joined), record('K2', name)]
    built(OpenSearchStore(made.send, prefix), rows)

    OpenSearchStore(made.send, prefix).require_as_made(BUILD)
    with pytest.raises(IndexCapabilityError, match=f'`{field}`'):
        OpenSearchStore(masking(made, field), prefix).require_as_made(BUILD)


def test_vectors_of_another_width_are_refused_before_they_are_compared(
    made: Server, prefix: str, store: OpenSearchStore
) -> None:
    """OpenSearch 2.19 gives 16 numbers for a masked vector, and compares them without an error."""
    built(store, SAMPLE)
    asked: list[bytes] = []

    def send(method: str, path: str, body: bytes | None) -> Answer:
        status, content = made.send(method, path, body)
        if b'script_fields' not in (body or b''):
            return status, content
        asked.append(content)
        answered = json.loads(content)
        for hit in answered['hits']['hits']:
            hit['fields']['vector'] = [[2.08e23] * 2]
        return status, json.dumps(answered).encode()

    reading = OpenSearchStore(send, prefix)
    for read in (
        lambda: reading.candidates(BUILD, ['alpha'], pack(ALIGNED), ALL),
        lambda: reading.require_vectors(BUILD),
    ):
        with pytest.raises(IndexCapabilityError, match=r'`vector`.*`masked_fields`') as refused:
            _ = read()
        assert f'the index {prefix}-{BUILD} has another width in its own field `vector`' in str(refused.value)
    assert dict(reading.exact(BUILD, 'alpha', ALL, 5)), 'a search by words needs no vector'


def test_the_width_of_the_vectors_is_looked_at_once_for_each_handle(made: Server, prefix: str) -> None:
    built(OpenSearchStore(made.send, prefix), SAMPLE)
    looks: list[str] = []

    def send(method: str, path: str, body: bytes | None) -> Answer:
        looks.extend([path] if b'script_fields' in (body or b'') else [])
        return made.send(method, path, body)

    reading = OpenSearchStore(send, prefix)
    for _ in range(3):
        _ = reading.candidates(BUILD, ['alpha'], pack(ALIGNED), ALL)

    assert len(looks) == 1


def test_a_finished_build_serves_with_higher_limits_and_not_with_lower_ones(
    made: Server, prefix: str, store: OpenSearchStore
) -> None:
    built(store, SAMPLE)
    settings = f'/{prefix}-{BUILD}/_settings'
    for_writing = {'translog.durability': 'async', 'default_pipeline': 'absent', 'final_pipeline': 'absent'}

    _ = made.ask('PUT', settings, {'index': limits_at(5) | for_writing})

    fresh = OpenSearchStore(made.send, prefix)
    fresh.require_as_made(BUILD)
    assert fresh.counts(BUILD) == COMPLETE
    for name, least in LIMITS.items():
        _ = made.ask('PUT', settings, {'index': limits_at(5) | {name: least - 1}})
        with pytest.raises(IndexCapabilityError, match=f'index.{name} is .* needs at least {least}'):
            fresh.require_as_made(BUILD)
    # The last one, which only an export needs. A reader who asks nothing before gets the same error.
    with pytest.raises(IndexCapabilityError, match=r'index\.max_script_fields is .* needs at least 1'):
        _ = list(fresh.embedded(BUILD))


@pytest.mark.parametrize('kind', ['_template', '_index_template'])
@pytest.mark.parametrize('factor', [5, 0.5], ids=['raised', 'lowered'])
def test_a_template_with_other_limits_harms_no_build(
    made: Server, prefix: str, store: OpenSearchStore, kind: str, factor: float
) -> None:
    changes = {'settings': {'index': limits_at(factor)}}
    template = changes if kind == '_template' else {'template': changes, 'priority': 500}
    _ = made.ask('PUT', f'/{kind}/{prefix}', {'index_patterns': [f'{prefix}-*'], **template})
    try:
        built(store, SAMPLE)
        fresh = OpenSearchStore(made.send, prefix)
        fresh.require_as_made(BUILD)
        assert fresh.counts(BUILD) == COMPLETE
    finally:
        _ = made.ask('DELETE', f'/{kind}/{prefix}')


def test_a_version_does_not_come_back_when_the_catalog_index_was_deleted(
    made: Server, prefix: str, store: OpenSearchStore
) -> None:
    before = [store.replace_catalog('first', None)]
    before.append(store.replace_catalog('second', before[0]))
    _ = made.ask('DELETE', f'/{prefix}-catalog')

    after = [store.replace_catalog('third', None)]
    after.append(store.replace_catalog('fourth', after[0]))

    assert len({*before, *after}) == 4


def of_format(value: Any, number: int) -> Any:
    """The same data with this number in every ``format``."""
    if not isinstance(value, dict):
        return value
    return {name: number if name == 'format' else of_format(held, number) for name, held in value.items()}


def change_documents(made: Server, index: str) -> int:
    """Set another format in every document that holds one, and count them."""
    changed = 0
    for found in made.ask('POST', f'/{index}/_search', {'size': 100})['hits']['hits']:
        if of_format(found['_source'], 999) != found['_source']:
            address = f'/{index}/_doc/{quote(found["_id"], safe="")}?refresh=true'
            _ = made.ask('PUT', address, of_format(found['_source'], 999))
            changed += 1
    return changed


def test_the_version_is_read_without_the_catalog_also_after_a_candidate_wrote_it(
    made: Server, prefix: str, store: OpenSearchStore
) -> None:
    _ = store.replace_catalog('first', None)
    theirs = {'format': 1, 'version': 'theirs', 'document': 'second'}
    _ = made.ask('PUT', f'/{prefix}-catalog-write/_doc/catalog?require_alias=true', theirs)
    assert store.catalog_version() == 'theirs'

    version = store.replace_catalog('x' * 1_000_000, 'theirs')

    answers: list[Answer] = []

    def watch(_method: str, _path: str, body: bytes | None, on: Sent) -> Answer:
        answers.append(on(body))
        return answers[-1]

    made.instead = watch
    assert store.catalog_version() == version
    [(status, content)] = answers
    assert status == 200 and b'_source' not in content
    made.instead = None
    _ = made.ask('POST', f'/{prefix}-catalog/_refresh')
    assert made.ask('GET', f'/{prefix}-catalog/_count')['count'] == 1


def test_a_catalog_of_another_format_is_refused(made: Server, prefix: str, store: OpenSearchStore) -> None:
    _ = store.replace_catalog('first', None)
    catalog = f'{prefix}-catalog'
    _ = made.ask('POST', f'/{catalog}/_refresh')
    assert change_documents(made, catalog), 'the catalog document holds no format'

    with pytest.raises(IndexCompatibilityError, match=f'{prefix}.* has format 999') as refused:
        _ = OpenSearchStore(made.send, prefix).read_catalog()

    assert refused.value.code == 'unsupported_format'


# Writing and finishing.


def test_a_request_that_reaches_the_server_twice_adds_nothing(made: Server, store: OpenSearchStore) -> None:
    collection(store).create(BUILD, layout())
    replayed: list[str] = []

    def twice(_method: str, path: str, body: bytes | None, on: Sent) -> Answer:
        if '_bulk' not in path:
            return on(body)
        replayed.append(path)
        _ = on(body)
        return on(body)

    made.instead = twice
    store.write(BUILD, SAMPLE)
    made.instead = None
    store.finish(BUILD)

    assert replayed
    assert store.counts(BUILD) == COMPLETE


@pytest.mark.parametrize('which', [0, 1])
def test_a_build_that_lost_a_document_before_its_end_is_not_finished(
    made: Server, prefix: str, store: OpenSearchStore, which: int
) -> None:
    """``K2`` has one field, so one document is that of the field and the other that of the record."""
    collection(store).create(BUILD, layout())
    store.write(BUILD, SAMPLE)
    index = f'{prefix}-{BUILD}'
    delete_document(made, index, documents(made, index, 'K2')[which])

    with pytest.raises(IndexStorageError, match=f'{BUILD} has lost rows before it was finished'):
        store.finish(BUILD)


@pytest.mark.parametrize('which', [0, 1])
def test_counts_notices_one_lost_document_of_a_finished_build(
    made: Server, prefix: str, store: OpenSearchStore, which: int
) -> None:
    built(store, SAMPLE)
    index = f'{prefix}-{BUILD}'
    assert store.counts(BUILD) == COMPLETE
    _ = made.ask('PUT', f'/{index}/_settings', {'index.blocks.write': None})
    delete_document(made, index, documents(made, index, 'K2')[which])

    with pytest.raises(IndexStorageError, match=f'{BUILD} is not finished, or has lost rows'):
        _ = store.counts(BUILD)


def wrote(store: OpenSearchStore, key: str) -> bool:
    try:
        store.write(BUILD, [record(key)])
    except (IndexStateError, IndexStorageError):
        return False
    return True


def test_a_write_that_arrives_while_a_build_is_finished_is_refused_or_noticed(
    made: Server, prefix: str, store: OpenSearchStore
) -> None:
    """Another host writes just before the request that blocks writes."""
    collection(store).create(BUILD, layout())
    store.write(BUILD, SAMPLE)
    late: list[bool] = []

    def before_the_block(method: str, path: str, body: bytes | None, on: Sent) -> Answer:
        if method == 'PUT' and '_block/write' in path:
            made.instead = None
            late.append(wrote(OpenSearchStore(made.send, prefix), 'K3'))
        return on(body)

    made.instead = before_the_block
    store.finish(BUILD)

    assert late, 'no request blocked the writes'
    if late == [True]:
        with pytest.raises(IndexStorageError):
            _ = store.counts(BUILD)
    else:
        assert store.counts(BUILD) == COMPLETE


@pytest.mark.parametrize('arrives', [True, False], ids=['answer-lost', 'request-lost'])
def test_a_write_that_lost_the_connection_is_complete_or_never_finished(
    made: Server, store: OpenSearchStore, arrives: bool
) -> None:
    """At each request of the write in turn."""
    _ = collection(store)
    for number in itertools.count():
        assert number < 50, 'a write of two records makes too many requests'
        build = f'{number + 16:032x}'
        store.create(build, layout())
        lost = lose(made, number, arrives=arrives)
        with suppress(IndexStorageError):
            store.write(build, SAMPLE)
        made.instead = None
        try:
            store.finish(build)
        except (IndexStateError, IndexStorageError):
            assert lost, 'a build whose write met no failure was refused'
        else:
            assert store.counts(build) == COMPLETE, (number, lost)
        if not lost:
            break


@pytest.mark.parametrize('arrives', [True, False], ids=['answer-lost', 'request-lost'])
def test_a_finish_that_lost_the_connection_can_be_repeated_by_another_host(
    made: Server, prefix: str, store: OpenSearchStore, arrives: bool
) -> None:
    """At each request of ``finish`` in turn. A second ``finish`` may only refuse or give the whole build."""
    _ = collection(store)
    for number in itertools.count():
        assert number < 50, 'finish makes too many requests'
        build = f'{number + 16:032x}'
        store.create(build, layout())
        store.write(build, SAMPLE)
        lost = lose(made, number, arrives=arrives)
        with suppress(IndexStorageError):
            store.finish(build)
        made.instead = None
        other = OpenSearchStore(made.send, prefix)
        try:
            other.finish(build)
        except IndexStateError:
            pass
        else:
            assert other.counts(build) == COMPLETE, (number, lost)
            assert {found.key for found, _, _ in hits(other, 'alpha', build=build)} == {'K1', 'K2'}
        if not lost:
            break


def test_items_that_the_server_keeps_refusing_end_in_an_unfinished_build(
    made: Server, prefix: str, store: OpenSearchStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server gets the first item of each bulk request. A full queue refuses the others."""
    naps: list[float] = []
    monkeypatch.setattr(time, 'sleep', naps.append)
    collection(store).create(BUILD, layout())

    def overloaded(_method: str, path: str, body: bytes | None, on: Sent) -> Answer:
        lines = (body or b'').splitlines(keepends=True)
        if '_bulk' not in path or len(lines) <= 2:
            return on(body)
        status, answer = on(b''.join(lines[:2]))
        refused = {'status': 429, 'error': {'type': 'es_rejected_execution_exception', 'reason': 'queue is full'}}
        items = json.loads(answer)['items'] + [{'create': refused}] * (len(lines) // 2 - 1)
        return status, json.dumps({'took': 1, 'errors': True, 'items': items}).encode()

    made.instead = overloaded
    with pytest.raises(IndexStorageError) as failed:
        store.write(BUILD, [record(f'K{one}') for one in range(8)])
    made.instead = None

    assert failed.value.code == 'store_overloaded'
    assert naps
    for handle in (store, OpenSearchStore(made.send, prefix)):
        with pytest.raises((IndexStateError, IndexStorageError)):
            handle.finish(BUILD)


@pytest.mark.parametrize('operation', ['write', 'finish'])
def test_a_refused_operation_on_a_removed_build_makes_no_index(
    made: Server, prefix: str, store: OpenSearchStore, operation: str
) -> None:
    """A server creates an index that a write names, unless the write requires an alias."""
    built(store, SAMPLE)
    store.remove(BUILD)

    for build in (BUILD, NOT_BUILT):
        with pytest.raises(BuildGoneError):
            _ = store.write(build, SAMPLE) if operation == 'write' else store.finish(build)

    assert made.indexes(prefix) == [f'{prefix}-catalog']


def test_a_build_that_another_host_removes_during_a_write_stays_removed(
    made: Server, prefix: str, store: OpenSearchStore
) -> None:
    collection(store).create(BUILD, layout())

    def remove_first(_method: str, path: str, body: bytes | None, on: Sent) -> Answer:
        if '_bulk' in path:
            made.instead = None
            OpenSearchStore(made.send, prefix).remove(BUILD)
        return on(body)

    made.instead = remove_first
    with pytest.raises(BuildGoneError):
        store.write(BUILD, SAMPLE)

    assert made.indexes(prefix) == [f'{prefix}-catalog']


def test_a_write_of_more_than_one_request_is_stored_whole(store: OpenSearchStore) -> None:
    payloads = {rid(f'K{one:02}'): json.dumps({'at': one, 'text': 'x' * 400_000}) for one in range(32)}

    built(store, [record(one.key, payload=payload) for one, payload in payloads.items()])

    assert store.counts(BUILD) == Counts(records=32, fields=32, vectors=32)
    assert dict(store.read(BUILD, list(payloads))) == payloads


# Answers that are not whole.


def spoil(value: Any, how: str) -> int:
    """Mark every part of an answer as partial that can say so, and count them."""
    if isinstance(value, list):
        return sum(spoil(one, how) for one in value)
    if not isinstance(value, dict):
        return 0
    found = sum(spoil(one, how) for one in value.values())
    if how == 'timed_out' and 'timed_out' in value:
        value['timed_out'] = True
        return found + 1
    if how == 'failed_shard' and '_shards' in value:
        value['_shards'] = {**value['_shards'], 'failed': 1}
        return found + 1
    return found


def spoiling(made: Server, how: str, only: str = '') -> list[int]:
    """From now on the answers of the server say that they are partial. The list counts the places."""
    spoiled: list[int] = []

    def instead(_method: str, path: str, body: bytes | None, on: Sent) -> Answer:
        status, answer = on(body)
        if status != 200 or not answer or only not in path:
            return status, answer
        data = json.loads(answer)
        spoiled.extend([1] * spoil(data, how))
        return status, json.dumps(data).encode()

    made.instead = instead
    return spoiled


@pytest.mark.parametrize(
    ('name', 'how'),
    [(name, 'failed_shard') for name in ('scan', 'exact', 'words', 'candidates', 'total')]
    + [(name, 'timed_out') for name in ('scan', 'exact', 'words', 'candidates', 'total')],
)
def test_a_search_with_a_partial_answer_raises(made: Server, store: OpenSearchStore, name: str, how: str) -> None:
    built(store, SAMPLE)
    spoiled = spoiling(made, how)

    said = {'timed_out': 'stopped a search before its end', 'failed_shard': 'A copy of the shard failed'}
    with pytest.raises(IndexStorageError, match=rf'{said[how]} \(.*tsi-test-'):
        _ = READS[name][0](store, BUILD)

    assert spoiled


@pytest.mark.parametrize('added', [1, -0.5])
def test_a_build_is_not_counted_if_the_server_changes_the_scores(
    made: Server, store: OpenSearchStore, added: float
) -> None:
    built(store, SAMPLE)

    def instead(_method: str, _path: str, body: bytes | None, on: Sent) -> Answer:
        status, answer = on(body)
        data = json.loads(answer)
        for hit in data.get('hits', {}).get('hits', []):
            hit['_score'] = hit.get('_score', 0) + added
        return status, json.dumps(data).encode()

    made.instead = instead

    with pytest.raises(IndexCapabilityError, match='document-level security'):
        _ = store.counts(BUILD)


def test_a_write_after_finish_says_why_it_is_refused(store: OpenSearchStore) -> None:
    built(store, SAMPLE)

    with pytest.raises(IndexStateError, match=f'^Build {BUILD} is finished, so it takes no more$'):
        store.write(BUILD, SAMPLE)


def test_a_query_with_other_dimensions_is_refused(store: OpenSearchStore) -> None:
    built(store, SAMPLE)

    with pytest.raises(IndexCompatibilityError, match=r'^Query embedding dimensions do not match the build$'):
        _ = store.candidates(BUILD, (), pack([1.0, 0.0]), ALL)


def test_candidates_notice_a_record_that_lost_one_of_its_fields(
    made: Server, prefix: str, store: OpenSearchStore
) -> None:
    built(store, SAMPLE)
    index = f'{prefix}-{BUILD}'
    _ = made.ask('PUT', f'/{index}/_settings', {'index.blocks.write': None})
    second = {'query': {'term': {'position': 1}}}
    assert made.ask('POST', f'/{index}/_delete_by_query?refresh=true', second)['deleted'] == 1

    with pytest.raises(IndexStorageError, match=r'^A record of the build has lost a field'):
        _ = store.candidates(BUILD, (), pack(ALIGNED), ALL)


def test_a_refresh_with_a_failed_copy_does_not_finish_the_build(made: Server, store: OpenSearchStore) -> None:
    collection(store).create(BUILD, layout())
    store.write(BUILD, SAMPLE)
    spoiled = spoiling(made, 'failed_shard', only='_refresh')

    with pytest.raises(IndexStorageError, match=r'A copy of the shard failed \(.*tsi-test-'):
        store.finish(BUILD)

    assert spoiled


@pytest.mark.parametrize('name', READS)
def test_a_closed_index_is_a_storage_error_and_not_an_empty_or_missing_build(
    made: Server, prefix: str, store: OpenSearchStore, name: str
) -> None:
    built(store, SAMPLE)
    _ = made.ask('POST', f'/{prefix}-{BUILD}/_close')

    with pytest.raises(IndexStorageError):
        _ = READS[name][0](store, BUILD)


# Scores and large results.


def test_dot_products_of_any_size_and_sign_come_back(store: OpenSearchStore) -> None:
    """A score of the server cannot be negative and has 32 bits."""
    vectors = ((1000.0, 2.0, 0.0), (-1000.0, 0.0, 0.0), (0.001, 0.0, 0.0), (-0.001, 0.0, 0.0), (0.0, 1.0, 0.0))
    query = (3.0, 0.5, 0.0)
    built(store, [record(f'K{at}', cell(vector=one)) for at, one in enumerate(vectors)], similarity='dot')

    found = [row[3] for row in table(store, query=query)]

    for similarity, vector in zip(found, vectors, strict=True):
        expected = float(np.array(query, dtype='<f4').astype(float) @ np.array(vector, dtype='<f4').astype(float))
        assert similarity == pytest.approx(expected, abs=2e-7 * max(1.0, abs(expected)), rel=0)


def test_more_fields_than_one_answer_holds_are_all_scored(store: OpenSearchStore) -> None:
    """A server gives at most 10,000 hits to one request. These records have 11,000 fields."""
    fields = [cell('apple', kind=kind) for kind in range(11)]
    built(store, [record(f'K{one:05}', *fields) for one in range(1000)])

    found = table(store, ['apple'])

    assert len(found) == 11_000
    assert all(lexical is not None and similarity == 1.0 for _, _, lexical, similarity in found)
    assert len(store.candidates(BUILD, ['apple'], pack((1.0, 0.0, 0.0)), ALL).records) == 1000
    assert len(hits(store, 'apple')) == 11_000


def test_scores_stay_the_same_after_the_segments_are_merged(made: Server, prefix: str, store: OpenSearchStore) -> None:
    index = f'{prefix}-{BUILD}'
    collection(store).create(BUILD, layout())
    for part in range(4):
        store.write(BUILD, [record(f'K{part}{one}', cell('alpha ' + 'beta ' * one)) for one in range(5)])
        _ = made.ask('POST', f'/{index}/_refresh')
    store.finish(BUILD)
    before = hits(store, 'alpha', 'beta'), table(store, ['alpha', 'beta'])

    _ = made.ask('POST', f'/{index}/_forcemerge?max_num_segments=1')
    _ = made.ask('POST', f'/{index}/_refresh')

    assert (hits(store, 'alpha', 'beta'), table(store, ['alpha', 'beta'])) == before


# NumPy.


def test_word_search_and_counts_do_not_load_numpy(made: Server, prefix: str, store: OpenSearchStore) -> None:
    built(store, SAMPLE)
    code = """
import sys
from opensearch_client import send
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.store import Filter
address, prefix, build = sys.argv[1:]
store = OpenSearchStore(lambda *request: send(address, *request), prefix)
assert store.counts(build).records == 2
assert len(list(store.words(build, ['alpha'], Filter()))) == 2
assert 'numpy' not in sys.modules
"""

    done = subprocess.run(  # noqa: S603 - fixed code
        [sys.executable, '-c', code, made.address, prefix, BUILD],
        cwd=Path(__file__).parent,  # for the import of the client
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )

    assert done.returncode == 0, done.stderr


# Space.

DIMENSIONS = 256


def size_and_segments(made: Server, index: str) -> tuple[int, int]:
    """Of the primary copy: the bytes of its segments and their number.

    The server counts the segments anew each time. The size of the whole store it keeps for 10 seconds.
    """
    [copies] = made.ask('GET', f'/{index}/_segments')['indices'][index]['shards'].values()
    [segments] = [copy['segments'].values() for copy in copies if copy['routing']['primary']]
    return sum(one['size_in_bytes'] for one in segments), len(segments)


def built_in_segments(made: Server, prefix: str, store: OpenSearchStore) -> Callable[[], tuple[object, ...]]:
    """A finished build of several segments, and what gives its answers to the same searches."""
    draw = random.Random(7)  # noqa: S311 - no secret
    collection(store).create(BUILD, layout(dimensions=DIMENSIONS))
    for batch in itertools.batched(range(1000), 250):
        rows = [
            record(f'K{n}', cell(f'alpha w{n % 9}', vector=[draw.uniform(-1, 1) for _ in range(DIMENSIONS)]))
            for n in batch
        ]
        store.write(BUILD, rows)
        _ = made.ask('POST', f'/{prefix}-{BUILD}/_refresh')  # so that each batch is a segment of its own
    store.finish(BUILD)
    query = [draw.uniform(-1, 1) for _ in range(DIMENSIONS)]

    def answers() -> tuple[object, ...]:
        words = ['alpha', 'w3']
        return store.counts(BUILD), list(store.words(BUILD, words, ALL)), table(store, words, query)

    assert size_and_segments(made, f'{prefix}-{BUILD}')[1] > 1, 'there is nothing to merge'
    return answers


@pytest.fixture
def merge_small_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    """So that a test needs no build of 32 MiB."""
    monkeypatch.setattr(opensearch_compact, 'WORTH', 0)


def test_a_small_build_is_not_compacted_although_it_has_several_segments(
    made: Server, prefix: str, store: OpenSearchStore
) -> None:
    _ = built_in_segments(made, prefix, store)
    _, segments = size_and_segments(made, f'{prefix}-{BUILD}')

    store.compact(BUILD)

    assert size_and_segments(made, f'{prefix}-{BUILD}')[1] == segments


@pytest.mark.usefixtures('merge_small_builds')
def test_compacting_a_build_of_several_segments_takes_less_than_half_the_space_and_changes_no_answer(
    made: Server, prefix: str, store: OpenSearchStore
) -> None:
    answers = built_in_segments(made, prefix, store)
    before = answers()
    size, _ = size_and_segments(made, f'{prefix}-{BUILD}')

    store.compact(BUILD)

    smaller, segments = size_and_segments(made, f'{prefix}-{BUILD}')
    assert segments == 1
    assert smaller < size / 2, (size, smaller)
    assert answers() == before


@pytest.mark.usefixtures('merge_small_builds')
@pytest.mark.parametrize('trouble', ['short-time-limit', 'repeated-request'])
def test_a_merge_whose_answer_does_not_come_in_time_or_that_is_asked_twice_still_ends_well(
    trouble: str, made: Server, prefix: str, store: OpenSearchStore
) -> None:
    answers = built_in_segments(made, prefix, store)
    before = answers()
    met: list[str] = []

    def troubled(method: str, path: str, body: bytes | None, on: Sent) -> Answer:
        if '_forcemerge' not in path:
            return on(body)
        if trouble == 'repeated-request':
            met.append(path)
            _ = on(body)
            return on(body)
        try:
            return opensearch_client.send(made.address, method, path, body, answer_within=0.001)
        except TimeoutError:
            met.append(path)
            raise

    made.instead = troubled
    store.compact(BUILD)
    made.instead = None

    assert met, 'the merge was answered in time, or was not asked for'
    assert size_and_segments(made, f'{prefix}-{BUILD}')[1] == 1
    assert answers() == before


def test_a_collection_that_lost_its_catalog_is_not_begun_anew(
    made: Server, prefix: str, store: OpenSearchStore
) -> None:
    """The next build would otherwise leave the indexes of the others behind without a word."""
    built(store, SAMPLE)
    _ = made.ask('DELETE', f'/{prefix}-catalog/_doc/catalog')

    for operation in (store.read_catalog, store.catalog_version):
        with pytest.raises(IndexStorageError, match='has lost its catalog'):
            _ = operation()
