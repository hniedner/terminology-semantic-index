"""An OpenSearch store for the conformance suite, on the server that ``TSI_TEST_OPENSEARCH`` names.

The variable holds ``http://user:password@host:port`` for a server that is there for tests, with the rights to make and
delete indexes. The password should be no ordinary word, because the suite looks for it in messages. Each test makes
indexes with prefixes of its own and deletes them.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
import json
import os
from typing import TYPE_CHECKING
from typing import Any
from urllib.parse import unquote
from urllib.parse import urlsplit
import uuid

import pytest

import opensearch_client
from store_contract import Subject
from terminology_semantic_index.opensearch_store import OpenSearchStore

if TYPE_CHECKING:
    from collections.abc import Callable

    from terminology_semantic_index.store import RecordId

VARIABLE = 'TSI_TEST_OPENSEARCH'
# A command that restarts this server, such as `podman restart tsi-test-os`.
RESTART = 'TSI_TEST_OPENSEARCH_RESTART'

type Answer = tuple[int, bytes]


def server() -> str:
    """The address of the test server, or a skipped test. In CI a missing server fails instead."""
    address = os.environ.get(VARIABLE)
    if address:
        return address
    if os.environ.get('CI'):
        pytest.fail(f'{VARIABLE} names no OpenSearch server, and CI must test one')
    pytest.skip(f'{VARIABLE} names no OpenSearch server')


@dataclass
class Server:
    """Requests to the test server.

    ``instead`` gets each request of the store, and what sends it on, until it sets itself None. Its answer is the one
    that the store gets.
    """

    address: str
    instead: Callable[[str, str, bytes | None, Callable[[bytes | None], Answer]], Answer] | None = None
    prefixes: list[str] = field(default_factory=list[str])

    def forward(self, method: str, path: str, body: bytes | None) -> Answer:
        """One request of the store reaches the server."""
        return opensearch_client.send(self.address, method, path, body)

    def send(self, method: str, path: str, body: bytes | None) -> Answer:
        """What the store is given."""

        def on(sent: bytes | None) -> Answer:
            return self.forward(method, path, sent)

        return on(body) if self.instead is None else self.instead(method, path, body, on)

    def prefix(self) -> str:
        """A new name. The store makes the indexes."""
        self.prefixes.append(f'tsi-test-{uuid.uuid4().hex}')
        return self.prefixes[-1]

    def ask(self, method: str, path: str, body: object = None) -> Any:
        """One request of an operator, outside of the store, which must succeed."""
        packed = None if body is None else json.dumps(body).encode()
        status, answer = opensearch_client.send(self.address, method, path, packed)
        assert status < 300, (method, path, status, answer[:1000])
        return json.loads(answer or b'null')

    def indexes(self, prefix: str) -> list[str]:
        """The names of the indexes that begin with the prefix."""
        rows = self.ask('GET', f'/_cat/indices/{prefix}-*?format=json&h=index&expand_wildcards=all')
        return sorted(row['index'] for row in rows)

    def close(self) -> None:
        for prefix in self.prefixes:
            for name in self.indexes(prefix):
                self.ask('DELETE', f'/{name}')

    def fail_next_write(self) -> None:
        """The connection is lost when the server has got half of the rows."""

        def lose(_method: str, path: str, body: bytes | None, on: Callable[[bytes | None], Answer]) -> Answer:
            lines = (body or b'').splitlines(keepends=True)
            if '/_bulk' not in path or len(lines) < 4:
                return on(body)
            self.instead = None
            status, _ = on(b''.join(lines[: len(lines) // 4 * 2]))
            assert status == 200
            raise ConnectionResetError('the connection was lost')

        self.instead = lose

    def during_next_read(self, action: Callable[[], None]) -> None:
        """After the server has answered the first request of the next reader, before the store gets the answer."""

        def act(_method: str, _path: str, body: bytes | None, on: Callable[[bytes | None], Answer]) -> Answer:
            self.instead = None
            answer = on(body)
            action()
            return answer

        self.instead = act

    def lose_record(self, index: str, record: RecordId) -> None:
        """Delete every document of a record, as another program would: it lifts the write block for that."""
        self.ask('PUT', f'/{index}/_settings', {'index.blocks.write': None})
        query = {'query': {'term': {'record': '\0'.join(record)}}}
        found = self.ask('POST', f'/{index}/_delete_by_query?refresh=true', query)
        assert found['deleted'] > 0
        self.ask('PUT', f'/{index}/_settings', {'index.blocks.write': True})


def opensearch_subject() -> Subject:
    """Two new collections, each a prefix without an index."""
    made = Server(server())
    first, second = made.prefix(), made.prefix()
    return Subject(
        open=lambda: OpenSearchStore(made.send, first),
        other=lambda: OpenSearchStore(made.send, second),
        tells_abandoned=False,
        secrets=(unquote(urlsplit(made.address).password or ''),),
        fail_next_write=made.fail_next_write,
        lose_record=lambda build, record: made.lose_record(f'{first}-{build}', record),
        during_next_read=made.during_next_read,
        close=made.close,
    )
