"""The OpenSearch store with the two ways to send that index.md names, while the server restarts."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from collections.abc import Iterator
from functools import partial
import http.client
import threading
import time
from urllib.parse import urlsplit

import pytest

from index_subject import opened
from index_subject import served
import opensearch_client
from opensearch_subject import RESTART
from opensearch_subject import Answer
from opensearch_subject import Server
from opensearch_subject import server
from restarting import START
from restarting import answers
from restarting import failures_during
from restarting import restart
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.opensearch_store import OpenSearchStore


class Kept:
    """One connection for each thread, which is closed after every error. The next request opens it again."""

    def __init__(self, address: str) -> None:
        self._parts = urlsplit(address)
        self._of_thread = threading.local()

    def __call__(self, method: str, path: str, body: bytes | None) -> Answer:
        connection: http.client.HTTPConnection | None = getattr(self._of_thread, 'connection', None)
        if connection is None:
            connection = http.client.HTTPConnection(self._parts.hostname or '', self._parts.port or 9200, timeout=60)
            self._of_thread.connection = connection
        try:
            connection.request(method, path, body, {'Content-Type': 'application/json'})
            answer = connection.getresponse()
            return answer.status, answer.read()
        except http.client.HTTPException as error:
            connection.close()
            raise ConnectionError(type(error).__name__) from None
        except OSError:
            connection.close()
            raise


# Each makes the function `send` for an address.
WAYS: dict[str, Callable[[str], Callable[[str, str, bytes | None], Answer]]] = {
    'new': lambda address: partial(opensearch_client.send, address),
    'one-for-each-thread': Kept,
}


@pytest.fixture
def made() -> Iterator[Server]:
    some = Server(server())
    try:
        yield some
    finally:
        some.close()


def is_there(address: str) -> bool:
    try:
        status, _ = opensearch_client.send(address, 'GET', '/_cluster/health', None)
    except OSError:
        return False
    return status == 200


def test_tasks_share_a_handle(made: Server) -> None:
    index = opened(OpenSearchStore(Kept(made.address), made.prefix()))
    _ = served(index)
    right = answers(index)

    async def ask() -> list[list[object]]:
        return await asyncio.gather(*(asyncio.to_thread(answers, index) for _ in range(12)))

    assert asyncio.run(ask()) == [right] * 12


def test_services_go_on_after_the_server_was_restarted_while_they_searched(made: Server) -> None:
    """Until it has read its indexes again, every search is right or a storage error."""
    prefix = made.prefix()
    indexes = [opened(OpenSearchStore(way(made.address), prefix)) for way in WAYS.values()]
    _ = served(indexes[0])
    right = answers(indexes[0])

    assert all(failures_during(partial(restart, RESTART, partial(is_there, made.address)), indexes, right))

    end = time.monotonic() + START
    for index in indexes:
        while True:
            try:
                assert answers(index) == right
                break
            except IndexStorageError:
                assert time.monotonic() < end
                time.sleep(0.2)
        assert [answers(index) for _ in range(5)] == [right] * 5
