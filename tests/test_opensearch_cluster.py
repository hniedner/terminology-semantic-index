"""The OpenSearch store on two nodes with the security plugin, under the roles that the design page names.

``TSI_TEST_OPENSEARCH_CLUSTER`` holds the addresses of the two nodes with an administrator, with a comma between them,
such as ``http://admin:password@127.0.0.1:9201,http://admin:password@127.0.0.1:9202``. A job of its own in CI sets it.
Requests of the store go to the nodes in turn.
"""

from __future__ import annotations

from collections.abc import Iterator
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from dataclasses import field
import itertools
import json
import os
from pathlib import Path
import random
import re
from typing import Any
from typing import override
from urllib.parse import quote
from urllib.parse import urlsplit

import pytest

import opensearch_client
from opensearch_subject import Answer
from opensearch_subject import Server
from store_contract import ALIGNED
from store_contract import ALL
from store_contract import BUILD
from store_contract import CHECKS
from store_contract import OTHER_BUILD
from store_contract import READS
from store_contract import SAMPLE
from store_contract import Subject
from store_contract import built
from store_contract import cell
from store_contract import collection
from store_contract import layout
from store_contract import pack
from store_contract import record
from store_contract import table
from terminology_semantic_index import opensearch_compact
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.opensearch_requests import RefusedRequestError
from terminology_semantic_index.opensearch_store import OpenSearchStore

VARIABLE = 'TSI_TEST_OPENSEARCH_CLUSTER'
PASSWORD = 'Only-4-the-tests!'  # noqa: S105 - of a server that is thrown away
_TRIES = 20
DESIGN = Path(__file__).parent.parent / 'docs' / 'design.md'

pytestmark = pytest.mark.skipif(not os.environ.get(VARIABLE), reason=f'{VARIABLE} names no cluster')


@dataclass
class Cluster(Server):
    """The store acts as ``user`` on the nodes in turn, and an operator as the administrator on the first node."""

    user: str = 'tsi-builder'
    nodes: list[str] = field(default_factory=lambda: os.environ[VARIABLE].split(','))
    turn: Iterator[int] = field(default_factory=itertools.count)

    @override
    def forward(self, method: str, path: str, body: bytes | None) -> Answer:
        node = urlsplit(self.nodes[next(self.turn) % len(self.nodes)])
        address = f'http://{self.user}:{quote(PASSWORD)}@{node.hostname}:{node.port}'
        return opensearch_client.send(address, method, path, body)


def cluster(user: str = 'tsi-builder') -> Cluster:
    return Cluster(os.environ[VARIABLE].split(',')[0], user=user)


def documented_rights() -> dict[str, tuple[list[str], list[str]]]:
    """The rights on the cluster and on the indexes out of the table of the design page."""
    rows = re.findall(r'^ *\| (Reader|Builder, in addition) \| (.*?) \| (.*?) \|$', DESIGN.read_text(), re.MULTILINE)
    return {role: (re.findall('`(.*?)`', first), re.findall('`(.*?)`', second)) for role, first, second in rows}


def grant(name: str, on_cluster: list[str], on_indexes: dict[str, Any]) -> None:
    """Make a user with the role of the same name."""
    admin, security = cluster(), '/_plugins/_security/api'
    role = {'cluster_permissions': on_cluster, 'index_permissions': [on_indexes]}
    _ = admin.ask('PUT', f'{security}/roles/{name}', role)
    _ = admin.ask('PUT', f'{security}/internalusers/{name}', {'password': PASSWORD})
    _ = admin.ask('PUT', f'{security}/rolesmapping/{name}', {'users': [name]})


@pytest.fixture(scope='module', autouse=True)
def roles() -> None:
    rights = documented_rights()
    reader, more = rights['Reader'], rights['Builder, in addition']
    builder = sorted({*reader[1], *more[1]})
    for name, on_cluster, on_indexes in (
        ('tsi-reader', reader[0], reader[1]),
        ('tsi-unsettled', reader[0], [one for one in reader[1] if 'settings' not in one]),
        ('tsi-builder', reader[0] + more[0], builder),
        ('tsi-unmerging', reader[0] + more[0], [one for one in builder if 'forcemerge' not in one]),
    ):
        # Wider than the page says, which is `<prefix>-*`: each test has a prefix of its own.
        allowed = {'index_patterns': ['tsi-test-*'], 'allowed_actions': on_indexes}
        grant(name, on_cluster, allowed)


@pytest.fixture
def made() -> Iterator[Cluster]:
    some = cluster()
    try:
        yield some
    finally:
        some.close()


@pytest.mark.parametrize('check', CHECKS)
def test_the_documented_rights_of_a_builder_are_enough_for_every_promise(check: str, made: Cluster) -> None:
    first, second = made.prefix(), made.prefix()
    CHECKS[check](
        Subject(
            open=lambda: OpenSearchStore(made.send, first),
            other=lambda: OpenSearchStore(made.send, second),
            tells_abandoned=False,
            secrets=(PASSWORD,),
            fail_next_write=made.fail_next_write,
            lose_record=lambda build, one: made.lose_record(f'{first}-{build}', one),
            during_next_read=made.during_next_read,
        )
    )


@pytest.mark.parametrize('rule', [{'match_all': {}}, {'bool': {'must_not': {'term': {'nowhere': 'x'}}}}])
def test_a_rule_that_hides_no_document_is_refused_because_it_changes_the_scores(
    made: Cluster, rule: dict[str, Any]
) -> None:
    prefix = made.prefix()
    built(OpenSearchStore(made.send, prefix), SAMPLE)
    on_cluster, on_indexes = documented_rights()['Reader']
    limited = {'index_patterns': [f'{prefix}-*'], 'allowed_actions': on_indexes, 'dls': json.dumps(rule)}
    grant('tsi-limited', on_cluster, limited)
    reading = OpenSearchStore(cluster('tsi-limited').send, prefix)

    with pytest.raises(IndexCapabilityError, match='document-level security'):
        _ = reading.counts(BUILD)


def test_the_documented_rights_of_a_reader_are_enough_to_read(made: Cluster) -> None:
    prefix = made.prefix()
    built(OpenSearchStore(made.send, prefix), SAMPLE)
    reading = OpenSearchStore(cluster('tsi-reader').send, prefix)

    assert reading.read_catalog() is not None
    assert reading.ranking
    assert reading.counts(BUILD).records == len(SAMPLE)
    for name, (read, nothing) in READS.items():
        assert read(reading, BUILD) != nothing, name


def test_a_reader_without_the_right_to_the_settings_is_told_which_one_is_missing(made: Cluster) -> None:
    prefix = made.prefix()
    built(OpenSearchStore(made.send, prefix), SAMPLE)

    OpenSearchStore(cluster('tsi-reader').send, prefix).require_as_made(BUILD)
    with pytest.raises(IndexCapabilityError, match='indices:monitor/settings/get'):
        OpenSearchStore(cluster('tsi-unsettled').send, prefix).require_as_made(BUILD)


def test_a_reader_with_the_documented_rights_is_told_that_the_catalog_is_lost(made: Cluster) -> None:
    prefix = made.prefix()
    built(OpenSearchStore(made.send, prefix), SAMPLE)
    _ = made.ask('DELETE', f'/{prefix}-catalog/_doc/catalog?refresh=true')

    with pytest.raises(IndexStorageError, match='has lost its catalog'):
        _ = OpenSearchStore(cluster('tsi-reader').send, prefix).read_catalog()


@pytest.mark.parametrize('change', ['replace_catalog', 'create', 'write', 'finish', 'remove'])
def test_a_reader_changes_nothing(change: str, made: Cluster) -> None:
    prefix = made.prefix()
    writing = OpenSearchStore(made.send, prefix)
    built(writing, SAMPLE)
    writing.create(OTHER_BUILD, layout())
    before = writing.read_catalog(), made.indexes(prefix), table(writing, ['alpha'])
    reading = OpenSearchStore(cluster('tsi-reader').send, prefix)
    version = reading.catalog_version()
    changes: dict[str, Any] = {
        'replace_catalog': lambda: reading.replace_catalog('{}', version),
        'create': lambda: reading.create('0' * 31 + '3', layout()),
        'write': lambda: reading.write(OTHER_BUILD, SAMPLE),
        'finish': lambda: reading.finish(OTHER_BUILD),
        'remove': lambda: reading.remove(BUILD),
    }

    with pytest.raises(RefusedRequestError) as caught:
        changes[change]()
    assert caught.value.status == 403

    assert (writing.read_catalog(), made.indexes(prefix), table(writing, ['alpha'])) == before
    writing.finish(OTHER_BUILD)
    assert writing.counts(OTHER_BUILD).records == 0


class Copies:
    """The two copies of one index, each asked alone."""

    def __init__(self, made: Cluster, prefix: str) -> None:
        self.made: Cluster = made
        self.prefix: str = prefix
        self.index: str = f'{prefix}-{BUILD}'

    def settled(self) -> list[dict[str, str]]:
        """The copies, when both are there."""
        health = self.made.ask('GET', f'/_cluster/health/{self.index}?wait_for_status=green&timeout=60s')
        assert not health['timed_out'], health
        return self.made.ask('GET', f'/_cat/shards/{self.index}?format=json&h=prirep,id,state')

    def segments(self) -> list[int]:
        """The number of segments of each copy."""
        found = self.made.ask('GET', f'/{self.index}/_stats/segments?level=shards')
        return [copy['segments']['count'] for copy in found['indices'][self.index]['shards']['0']]

    def answers(self) -> dict[str, list[object]]:
        """What each copy gives for some searches, by the node that holds it: to the last bit, and in its own order."""
        found: dict[str, list[object]] = {}
        for node in [copy['id'] for copy in self.settled()]:

            def ask(method: str, path: str, body: bytes | None, node: str = node) -> Answer:
                if '/_search' in path or '/_mget' in path:
                    assert f'?preference={self.index}' in path  # else both answers would come from any copy
                    path = path.replace(f'?preference={self.index}', f'?preference=_only_nodes:{node}')
                return self.made.send(method, path, body)

            store = OpenSearchStore(ask, self.prefix)
            words = (['tied'], ['w1'], ['w2', 'w7'], ['w3', 'w5', 'w11', 'w40'])
            vectors = (ALIGNED, (0.3, -0.5, 0.8))
            found[node] = [
                *(list(store.words(BUILD, some, ALL)) for some in words),
                *(played(store, some, vector) for some, vector in itertools.product(words, vectors)),
            ]
        return found

    def make_the_second_again(self) -> None:
        """Give up a copy and let the server make it new from the other.

        A server deletes the files of a copy later, and not if the cluster changes meanwhile. A copy that finds its old
        files is not new, so this is repeated until it is.
        """
        # Else the copy would get the documents again one by one instead of the files of the index.
        _ = self.made.ask('POST', f'/{self.index}/_flush')
        files: dict[str, int] = {}
        for _ in range(_TRIES):
            self._have_replicas(0)
            _ = self.made.ask('GET', '/_cluster/health?wait_for_events=languid&timeout=60s')
            self._have_replicas(1)
            _ = self.settled()
            copies = self.made.ask('GET', f'/{self.index}/_recovery')[self.index]['shards']
            [files] = [copy['index']['files'] for copy in copies if not copy['primary']]
            if files['recovered'] > 1 and files['reused'] == 0:  # one alone is the list of no segments
                return
        pytest.fail(f'The copy was never made from the files of the other: {files}')

    def _have_replicas(self, number: int) -> None:
        _ = self.made.ask('PUT', f'/{self.index}/_settings', {'index': {'number_of_replicas': number}})


def played(store: OpenSearchStore, words: list[str], vector: Sequence[float]) -> tuple[object, ...]:
    """The candidates of a search as they come."""
    found = store.candidates(BUILD, words, pack(vector), ALL)
    columns = (found.record, found.kind, found.lexical, found.similarity)
    return (list(found.records), *(column.tobytes() for column in columns))


def test_both_copies_of_a_build_give_the_same_records_scores_and_order(
    made: Cluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A search must not depend on the copy that answers it, also after one was lost and made again.

    It also must not change while the space of the build is given back, which merges the segments of both copies.
    More records than the window holds have the same words and the same vector, so ties are cut.
    """
    draw = random.Random(52)  # noqa: S311 - no secret
    copies = Copies(made, made.prefix())
    store = collection(OpenSearchStore(made.send, copies.prefix))
    store.create(BUILD, layout())
    assert len(copies.settled()) == 2
    keys = [f'K{number}' for number in range(1200)]
    draw.shuffle(keys)
    for part in itertools.batched(keys, 150):
        rows = [
            record(
                key,
                cell('tied', kind=1),
                *(
                    cell(
                        ' '.join(f'w{draw.randrange(60)}' for _ in range(draw.randint(1, 9))),
                        vector=[draw.uniform(-1, 1) for _ in range(3)],
                    )
                    for _ in range(2)
                ),
            )
            for key in part
        ]
        store.write(BUILD, rows)
        _ = made.ask('POST', f'/{copies.index}/_refresh')
    store.finish(BUILD)

    first, second = copies.answers().values()
    assert first == second
    assert min(copies.segments()) > 1, 'there is nothing to merge'

    monkeypatch.setattr(opensearch_compact, 'WORTH', 0)  # the build is small
    builder = OpenSearchStore(made.send, copies.prefix)
    with ThreadPoolExecutor(max_workers=1) as other:
        compacting = other.submit(builder.compact, BUILD)
        while True:
            assert list(copies.answers().values()) == [first, first]
            if compacting.done():
                break
        compacting.result()
    assert copies.segments() == [1, 1]
    assert list(copies.answers().values()) == [first, first]

    copies.make_the_second_again()
    assert list(copies.answers().values()) == [first, first]


def test_a_builder_without_the_right_to_merge_is_told_of_the_refusal_without_waiting_for_a_merge(
    made: Cluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(opensearch_compact, 'WORTH', 0)  # the build is small
    prefix = made.prefix()
    copies = Copies(made, prefix)
    store = collection(OpenSearchStore(made.send, prefix))
    store.create(BUILD, layout())
    assert len(copies.settled()) == 2  # or else the second copy gets everything as one segment
    for row in SAMPLE:
        store.write(BUILD, [row])
        _ = made.ask('POST', f'/{copies.index}/_refresh')
    store.finish(BUILD)
    assert min(copies.segments()) > 1, 'there is nothing to merge'
    lacking = cluster('tsi-unmerging')
    sent: list[str] = []

    def watched(method: str, path: str, body: bytes | None) -> Answer:
        if '/_mapping' not in path:  # how the store asks, after a failure, whether the build is still there
            sent.append(path)
        return lacking.send(method, path, body)

    with pytest.raises(IndexStorageError, match='403 security_exception') as failed:
        OpenSearchStore(watched, prefix).compact(BUILD)

    assert '_forcemerge' in sent[-1], 'it went on to watch a merge that was refused'
    assert 'complete' in str(failed.value)
    assert min(copies.segments()) > 1
