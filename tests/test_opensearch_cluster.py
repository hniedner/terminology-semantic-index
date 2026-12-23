"""The OpenSearch store on two nodes with the security plugin, under the roles that the design page names.

``TSI_TEST_OPENSEARCH_CLUSTER`` holds the addresses of the two nodes with an administrator, with a comma between them,
such as ``http://admin:password@127.0.0.1:9201,http://admin:password@127.0.0.1:9202``. A job of its own in CI sets it.
Requests of the store go to the nodes in turn.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from dataclasses import field
import itertools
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
from store_contract import BUILD
from store_contract import CHECKS
from store_contract import OTHER_BUILD
from store_contract import READS
from store_contract import SAMPLE
from store_contract import Subject
from store_contract import built
from store_contract import cell
from store_contract import collection
from store_contract import hits
from store_contract import layout
from store_contract import record
from store_contract import table
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.opensearch_store import OpenSearchStore

VARIABLE = 'TSI_TEST_OPENSEARCH_CLUSTER'
PASSWORD = 'Only-4-the-tests!'  # noqa: S105 - of a server that is thrown away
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


@pytest.fixture(scope='module', autouse=True)
def roles() -> None:
    rights = documented_rights()
    reader, more = rights['Reader'], rights['Builder, in addition']
    admin = cluster()
    for name, on_cluster, on_indexes in (
        ('tsi-reader', reader[0], reader[1]),
        ('tsi-builder', reader[0] + more[0], reader[1] + more[1]),
    ):
        allowed = {'index_patterns': ['tsi-test-*'], 'allowed_actions': on_indexes}
        security = '/_plugins/_security/api'
        role = {'cluster_permissions': on_cluster, 'index_permissions': [allowed]}
        _ = admin.ask('PUT', f'{security}/roles/{name}', role)
        _ = admin.ask('PUT', f'{security}/internalusers/{name}', {'password': PASSWORD})
        _ = admin.ask('PUT', f'{security}/rolesmapping/{name}', {'users': [name]})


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


def test_the_documented_rights_of_a_reader_are_enough_to_read(made: Cluster) -> None:
    prefix = made.prefix()
    built(OpenSearchStore(made.send, prefix), SAMPLE)
    reading = OpenSearchStore(cluster('tsi-reader').send, prefix)

    assert reading.read_catalog() is not None
    assert reading.ranking
    assert reading.counts(BUILD).records == len(SAMPLE)
    for name, (read, nothing) in READS.items():
        assert read(reading, BUILD) != nothing, name


@pytest.mark.parametrize('change', ['replace_catalog', 'create', 'write', 'finish', 'remove'])
def test_a_reader_changes_nothing(change: str, made: Cluster) -> None:
    prefix = made.prefix()
    writing = OpenSearchStore(made.send, prefix)
    built(writing, SAMPLE)
    writing.create(OTHER_BUILD, layout())
    before = writing.read_catalog(), made.indexes(prefix), table(writing, ['alpha'])
    reading = OpenSearchStore(cluster('tsi-reader').send, prefix)
    changes: dict[str, Any] = {
        'replace_catalog': lambda: reading.replace_catalog('{}', reading.catalog_version()),
        'create': lambda: reading.create('0' * 31 + '3', layout()),
        'write': lambda: reading.write(OTHER_BUILD, SAMPLE),
        'finish': lambda: reading.finish(OTHER_BUILD),
        'remove': lambda: reading.remove(BUILD),
    }

    with pytest.raises(IndexStorageError):
        changes[change]()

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

    def answers(self) -> dict[str, tuple[object, ...]]:
        """What each copy gives for some searches, by the node that holds it. Scores are compared to the last bit."""
        found: dict[str, tuple[object, ...]] = {}
        for node in [copy['id'] for copy in self.settled()]:

            def ask(method: str, path: str, body: bytes | None, node: str = node) -> Answer:
                if '/_search' in path or '/_mget' in path:
                    assert f'?preference={self.index}' in path  # else both answers would come from any copy
                    path = path.replace(f'?preference={self.index}', f'?preference=_only_nodes:{node}')
                return self.made.send(method, path, body)

            store = OpenSearchStore(ask, self.prefix)
            words = (['w1'], ['w2', 'w7'], ['w3', 'w5', 'w11', 'w40'])
            vectors = ((1.0, 0.0, 0.0), (0.3, -0.5, 0.8))
            found[node] = (
                *(hits(store, *some) for some in words),
                *(table(store, some, vector) for some, vector in itertools.product(words, vectors)),
            )
        return found


def test_both_copies_of_a_build_give_the_same_records_scores_and_order(made: Cluster) -> None:
    """A search must not depend on the copy that answers it, also after a copy was lost and made again."""
    draw = random.Random(52)  # noqa: S311 - no secret
    copies = Copies(made, made.prefix())
    store = collection(OpenSearchStore(made.send, copies.prefix))
    store.create(BUILD, layout())
    assert len(copies.settled()) == 2
    for part in range(8):
        rows = [
            record(
                f'K{part}-{one}',
                *(
                    cell(' '.join(f'w{draw.randrange(60)}' for _ in range(draw.randint(1, 9))), vector=vector)
                    for vector in [[draw.uniform(-1, 1) for _ in range(3)] for _ in range(3)]
                ),
            )
            for one in range(60)
        ]
        store.write(BUILD, rows)
        _ = made.ask('POST', f'/{copies.index}/_refresh')
    store.finish(BUILD)

    first, second = copies.answers().values()
    assert first == second

    for replicas in (0, 1):
        _ = made.ask('PUT', f'/{copies.index}/_settings', {'index': {'number_of_replicas': replicas}})
    assert list(copies.answers().values()) == [first, first]
