"""Requests to OpenSearch through a function of the caller, and which answers are failures of the store."""

from __future__ import annotations

from collections.abc import Callable
from itertools import compress
import json
import time
from typing import TYPE_CHECKING
from typing import cast

from .errors import IndexStorageError

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping

__all__ = ['Json', 'RefusedRequestError', 'Requests', 'Send']

# Sends one request: the method, the path with its query, and the body or None. It returns the status and the body of
# every answer, also of a refusal, and raises an `OSError` if there is none.
type Send = Callable[[str, str, bytes | None], tuple[int, bytes]]
type Json = Mapping[str, object]

# Of one bulk request in bytes. Amazon recommends 3 to 5 MiB, and its small instances take at most 10.
MOST_BYTES = 5 * 1024 * 1024
# In seconds, before single documents are sent again that the server refused because it had too much to do.
PAUSES = (1, 2, 4, 8, 16)
_DONE = range(200, 300)
_CREATED, _EXISTS, _BUSY = 201, 409, 429


class RefusedRequestError(IndexStorageError):
    """The server answered, but not with success. ``kind`` is the name that it gives the reason."""

    def __init__(self, what: str, status: int, kind: str) -> None:
        super().__init__(f'{what}: {status} {kind}'.rstrip())
        self.status: int = status
        self.kind: str = kind


class Requests:
    """No message quotes a body, which can hold stored text, or the text of an error of the caller's function."""

    def __init__(self, send: Send, location: str) -> None:
        self._send: Send = send
        self._location: str = location

    def ask(self, method: str, path: str, body: object = None) -> Json:
        """The JSON of a successful answer. ``RefusedRequestError`` for every other one."""
        return self._answer(method, path, None if body is None else json.dumps(body).encode())

    def _answer(self, method: str, path: str, body: bytes | None) -> Json:
        try:
            status, content = self._send(method, path, body)
        except OSError as error:
            # Not the cause, whose text can hold the address with a password.
            raise IndexStorageError(f'{self._location} gave no answer: {type(error).__name__}') from None
        # An answer to HEAD never has a body.
        answer = _parsed(b'{}' if method == 'HEAD' else content)
        if status not in _DONE:
            raise RefusedRequestError(f'{self._location} refused a request', status, _kind(answer))
        if answer is None:
            raise IndexStorageError(f'{self._location} gave an answer that is not JSON')
        return answer

    def create_documents(self, alias: str, documents: Iterable[tuple[str, bytes]]) -> None:
        """Store documents under their ids. One that is there already stays, because it can only be the same.

        The alias must exist, or else the server would make an index with this name.
        """
        path = f'/{alias}/_bulk?require_alias=true'
        for chunk in _chunks(documents):
            self._create(path, chunk)

    def _create(self, path: str, chunk: list[bytes]) -> None:
        for pause in PAUSES:
            chunk = self._refused(path, chunk)
            if not chunk:
                return
            time.sleep(pause)
        if self._refused(path, chunk):
            raise IndexStorageError(
                f'{self._location} is overloaded and refuses to store more', code='store_overloaded'
            )

    def _refused(self, path: str, chunk: list[bytes]) -> list[bytes]:
        """The documents of this request that the server had no time for."""
        items = cast('list[dict[str, Json]]', self._answer('POST', path, b''.join(chunk)).get('items', []))
        if len(items) != len(chunk):
            raise IndexStorageError(f'{self._location} answered for {len(items)} of {len(chunk)} documents')
        return list(compress(chunk, [self._is_refused_for_now(item['create']) for item in items]))

    def _is_refused_for_now(self, result: Json) -> bool:
        status = cast('int', result['status'])
        if status not in {_CREATED, _EXISTS, _BUSY}:
            raise RefusedRequestError(f'{self._location} refused a document', status, _kind(result))
        return status == _BUSY


def _parsed(content: bytes) -> Json | None:
    """The object, or None for anything else, such as the page of a proxy."""
    try:
        answer = cast('object', json.loads(content))
    except (ValueError, RecursionError):
        return None
    return cast('Json', answer) if isinstance(answer, dict) else None


def _kind(answer: Json | None) -> str:
    """The type of the first cause, or nothing if the answer has another form, for example that of a proxy."""
    error = (answer or {}).get('error')
    if not isinstance(error, dict):
        return ''
    reason = cast('dict[str, object]', error)
    causes = cast('list[dict[str, object]]', reason.get('root_cause') or [reason])
    return str(causes[0].get('type', ''))


def _chunks(documents: Iterable[tuple[str, bytes]]) -> Iterator[list[bytes]]:
    """Each document with its line of instruction, in groups that are not too large for one request."""
    chunk, size = list[bytes](), 0
    for name, document in documents:
        line = b'{"create":{"_id":"%s"}}\n%s\n' % (name.encode(), document)
        if chunk and size + len(line) > MOST_BYTES:
            yield chunk
            chunk, size = [], 0
        chunk.append(line)
        size += len(line)
    if chunk:
        yield chunk
