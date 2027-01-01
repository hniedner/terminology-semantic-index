"""Requests to OpenSearch through a function of the caller, and which answers are failures of the store."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import chain
from itertools import compress
import json
import sys
import time
from traceback import walk_tb
from typing import TYPE_CHECKING
from typing import cast

from .errors import IndexStorageError
from .errors import StoreTimeoutError

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping

__all__ = ['Json', 'NoAnswerError', 'RefusedRequestError', 'Requests', 'Send', 'divided', 'kind_of', 'part']

# Sends one request: the method, the path with its query, and the body or None. It returns the status and the body of
# every answer, also of a refusal, and raises an `OSError` if there is none: a `TimeoutError` if it stopped waiting.
type Send = Callable[[str, str, bytes | None], tuple[int, bytes]]
type Json = Mapping[str, object]

# Of one bulk request in bytes, and of the documents that one request reads. Amazon recommends 3 to 5 MiB, and its small
# instances take at most 10.
MOST_BYTES = 5 * 1024 * 1024
# In seconds, before a request of building is sent again that the server refused because it had too much to do.
PAUSES = (1, 2, 4, 8, 16)
# The same between two parts of a large answer. The parts before can have filled the memory of the server, which then
# refuses everything and tries to free it once in 5 seconds.
SHORT_PAUSES = PAUSES[:3]
_DONE = range(200, 300)
# Of a server or proxy that did not wait any longer.
_LATE = {408, 504}
_CREATED, _MISSING, _EXISTS, _BUSY = 201, 404, 409, 429
# A block of the whole index, for example because the disk is full. It does not go away while the store waits.
BLOCKED = 'cluster_block_exception'
_CANCELLED = 'task_cancelled_exception'
# The pauses of this thread. Others can search through the same handle meanwhile.
_pauses: ContextVar[tuple[int, ...]] = ContextVar('pauses', default=())
# Those of its next look into the catalog: for the version, and for the whole catalog if that is another one.
_look: ContextVar[tuple[tuple[int, ...], tuple[int, ...]]] = ContextVar('look', default=((), ()))
# How the server names a full queue and a full memory.
_FULL = {'es_rejected_execution_exception', 'rejected_execution_exception', 'circuit_breaking_exception'}
# Where an answer names the first cause of a failure. Some have an empty list of causes, or none.
_CAUSES = (
    ('error', 'root_cause', 0),
    ('error', 'failed_shards', 0, 'reason'),
    ('error', 'caused_by'),
    ('error',),
)
# What the server says of a limit that an operator set, and what to look at.
_ADVICE = {
    'shards open': 'the cluster has as many shards as its setting cluster.max_shards_per_node allows',
    'Result window is too large': 'the setting index.max_result_window of the index is too small for the store',
    'maxClauseCount': 'the setting indices.query.bool.max_clause_count of the cluster is too small for this search',
    'index.max_terms_count': 'the setting index.max_terms_count of the index is too small for this search',
    'index.max_script_fields': 'the setting index.max_script_fields of the index is too small for the store',
    'index metadata (api)': 'the setting index.blocks.metadata of the index hides from the store how it is made',
}


class NoAnswerError(IndexStorageError):
    """Nobody knows whether the server did what was asked."""


class LateAnswerError(NoAnswerError, StoreTimeoutError):
    """The function of the caller stopped waiting."""


def _advice(answer: Json | None) -> str:
    """What an operator can do, for reasons that the kind does not tell. The reason itself can quote stored text."""
    reason = str(_found(_cause(answer), 'reason'))
    advice = _time_limit(answer) or next((told for said, told in _ADVICE.items() if said in reason), None)
    return '' if advice is None else f' ({advice})'


def _time_limit(answer: Json | None) -> str | None:
    """Which limit of the server ended a search. It tells them as a failure of the shard, and not with ``timed_out``.

    The reason must be the words of the server alone, because others can quote what somebody searches for.
    """
    kind, reason = kind_of(answer), str(_found(_cause(answer), 'reason'))
    if kind == 'time_exceeded_exception' or reason == 'Time exceeded':
        return 'the time limit search.default_search_timeout of the cluster ended the search'
    return _cancellation(reason) if kind == _CANCELLED else None


def _cancellation(reason: str) -> str | None:
    if 'Cancellation timeout' in reason:
        return 'the time limit search.cancel_after_time_interval of the cluster ended the search'
    if reason == 'request has been terminated':  # while documents were read, for either reason
        return 'the time limit search.cancel_after_time_interval of the cluster, or a person, ended the search'
    return None


def _is_busy(status: int, kind: str) -> bool:
    return status == _BUSY and kind != BLOCKED


def _is_for_now(status: object, kind: object) -> bool:
    """A part of a request has a status in some answers, and only a name for the reason in others."""
    return kind in _FULL or (str(status) in {str(_BUSY), 'TOO_MANY_REQUESTS'} and kind != BLOCKED)


class RefusedRequestError(IndexStorageError):
    """The server answered, but not with success.

    ``kind`` is the name that it gives the reason. ``missing`` says that OpenSearch itself has no such index or
    document; another 404 can come from a proxy. ``busy`` says that it has too much to do now.
    """

    def __init__(self, what: str, status: int, answer: Json | None) -> None:
        kind = kind_of(answer)
        busy = _is_busy(status, kind)
        told = f'{what}: {status} {kind}'.rstrip() + _advice(answer)
        super().__init__(told, code='store_overloaded' if busy else None)
        self.status: int = status
        self.kind: str = kind
        self.missing: bool = status == _MISSING and (
            kind == 'index_not_found_exception' or _found(answer, 'found') is False
        )
        self.busy: bool = busy


# The first one passes everything on to the second.
class StoppedRequestError(RefusedRequestError, StoreTimeoutError):  # pyright: ignore[reportUnsafeMultipleInheritance]
    """The server, or a proxy before it, says that a time limit ended the request."""


def _is_stopped(status: int, answer: Json | None) -> bool:
    """By a time limit, or by a person who cancelled the task."""
    return status in _LATE or kind_of(answer) == _CANCELLED or _time_limit(answer) is not None


class Requests:
    """No message quotes a body, which can hold stored text, or the text of an error of the caller's function."""

    def __init__(self, send: Send, location: str) -> None:
        self._send: Send = send
        self._location: str = location

    @contextmanager
    def waiting(self, pauses: tuple[int, ...] = PAUSES) -> Generator[None]:
        """Inside, a request that the server refuses because it has too much to do is sent again after a pause.

        For building, which can lose hours of work by one refusal. A search is told at once, unless it has read a part
        of its answer. An inner block does not shorten the pauses of an outer one.
        """
        before = _pauses.set(max(pauses, _pauses.get(), key=len))
        try:
            yield
        finally:
            _pauses.reset(before)

    def wait_at_next_look(self, pauses: tuple[int, ...]) -> None:
        """If this thread looks into the catalog next, those requests are sent again after these pauses."""
        _ = _look.set((pauses, pauses))

    @contextmanager
    def looking(self, *, whole: bool) -> Generator[None]:
        """A look for the version of the catalog, or for the whole of it, which can follow the first one."""
        version, all_of_it = _look.get()
        with self.waiting(all_of_it if whole else version):
            yield
        _ = _look.set(((), () if whole else version))

    def ask(self, method: str, path: str, body: object = None) -> Json:
        """The JSON of a successful answer. ``RefusedRequestError`` for every other one."""
        content = None if body is None else json.dumps(body).encode()
        _ = _look.set(((), ()))
        for pause in _pauses.get():
            answer = self._answer_unless_busy(method, path, content)
            if answer is not None:
                return answer
            time.sleep(pause)
        return self._answer(method, path, content)

    def _answer_unless_busy(self, method: str, path: str, content: bytes | None) -> Json | None:
        try:
            answer = self._answer(method, path, content)
            self.require_time(answer)
        except RefusedRequestError as error:
            if error.busy:
                return None
            raise
        return answer

    def require_shards(self, answer: Json) -> None:
        """Refuse the answer of a part of the shards, which looks like a complete one."""
        self.require_time(answer)
        if part(answer, '_shards', 'failed') != 0 or part(answer, '_shards', 'successful') == 0:
            raise IndexStorageError('A copy of the shard failed', location=self._location)

    def require_time(self, answer: Json) -> None:
        """Report an overloaded or stopped shard or document in an otherwise successful answer."""
        for failure in chain(_listed(answer, '_shards', 'failures'), _listed(answer, 'docs')):
            self._require_part_in_time(failure)

    def _require_part_in_time(self, failure: object) -> None:
        """Raise if this failure of a shard or a document says that the server was busy or stopped."""
        reason = _failure_reason(failure)
        details = {'error': reason}
        status = _found(failure, 'status')
        if _is_for_now(status, _found(reason, 'type')):
            raise self._refusal('a part of a request', _BUSY, details)
        if _is_stopped(_status_number(status), details):
            raise StoreTimeoutError(
                _time_limit(details) or 'OpenSearch stopped part of the request', location=self._location
            )

    def _sent(self, method: str, path: str, body: bytes | None) -> object:
        """Does nothing else, so that an error that came through here is one of the caller's function."""
        return self._send(method, path, body)

    def is_of_send(self, error: BaseException) -> bool:
        """Told by its way. Nothing is noted, because several threads ask at once, and an error holds much."""
        return any(frame.f_code is type(self)._sent.__code__ for frame, _ in walk_tb(error.__traceback__))

    def _answer(self, method: str, path: str, body: bytes | None) -> Json:
        try:
            answered = self._sent(method, path, body)
        except OSError as error:
            # Not the cause, whose text can hold the address with a password.
            kind = LateAnswerError if isinstance(error, TimeoutError) else NoAnswerError
            raise kind(f'The server gave no answer: {type(error).__name__}', location=self._location) from None
        status, content = _status_and_bytes(answered)
        answer = _parsed(content)
        if status not in _DONE:
            raise self._refusal(f'{method} {path.partition("?")[0]}', status, answer)
        if answer is None:
            raise IndexStorageError('The server gave an answer that is not JSON', location=self._location)
        return answer

    def _refusal(self, request: str, status: int, answer: Json | None) -> RefusedRequestError:
        """The path in ``request`` holds nothing but names of the store and of the operation."""
        stopped = status != _BUSY and _is_stopped(status, answer)
        kind = StoppedRequestError if stopped else RefusedRequestError
        error = kind(f'OpenSearch refused {request}', status, answer)
        error.location = self._location
        return error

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
                'The server is overloaded and refuses to store more', location=self._location, code='store_overloaded'
            )

    def _refused(self, path: str, chunk: list[bytes]) -> list[bytes]:
        """The documents of this request that the server had no time for, which can be all of them."""
        try:
            items = cast('list[object]', part(self._answer('POST', path, b''.join(chunk)), 'items'))
        except RefusedRequestError as error:
            if error.busy:
                return chunk
            raise
        if len(items) != len(chunk):
            raise IndexStorageError(
                f'The server answered for {len(items)} of {len(chunk)} documents', location=self._location
            )
        return list(compress(chunk, map(self._is_refused_for_now, items)))

    def _is_refused_for_now(self, item: object) -> bool:
        result = part(item, 'create')
        status = cast('int', part(result, 'status'))
        if status in {_CREATED, _EXISTS}:
            return False
        refused = RefusedRequestError('OpenSearch refused a document', status, cast('Json', result))
        if refused.busy:
            return True
        raise refused


def _parsed(content: bytes) -> Json | None:
    """The object, or None for anything else, such as the page of a proxy."""
    try:
        answer = cast('object', json.loads(content))
    except (ValueError, RecursionError):
        return None
    return cast('Json', answer) if isinstance(answer, dict) else None


def _found(answer: object, *way: str | int) -> object:
    """What is at the end of the way through objects and lists, or None."""
    for step in way:
        try:
            answer = cast('dict[str | int, object]', answer)[step]
        except (KeyError, IndexError, TypeError):  # another name, a shorter list, or no container at all
            return None
    return answer


def _failure_reason(failure: object) -> object:
    return _found(failure, 'reason') or _found(failure, 'error')


def _status_number(status: object) -> int:
    """0 for a failure without a status that is a number."""
    return status if isinstance(status, int) else 0


def _listed(answer: object, *way: str) -> list[object]:
    found = _found(answer, *way)
    return cast('list[object]', found) if isinstance(found, list) else []


def _status_and_bytes(answered: object) -> tuple[int, bytes]:
    match answered:
        case (int(status), str() | bytes() | bytearray() as content):
            return status, content.encode() if isinstance(content, str) else bytes(content)
        case _:
            raise IndexStorageError('The function send must return a status and the bytes of the answer')


def part(answer: object, *way: str | int) -> object:
    """What an answer must have. A proxy, or a service that only looks like OpenSearch, can give another one."""
    found = _found(answer, *way)
    if found is None:
        raise IndexStorageError(f'An answer of OpenSearch lacks {".".join(map(str, way))}')
    return found


def kind_of(answer: Json | None) -> str:
    """The type of the first cause, or nothing if the answer has another form, for example that of a proxy."""
    return str(_found(_cause(answer), 'type') or '')


def _cause(answer: Json | None) -> object:
    causes = (_found(answer, *way) for way in _CAUSES)
    return next((cause for cause in causes if isinstance(_found(cause, 'type'), str)), None)


def _chunks(documents: Iterable[tuple[str, bytes]]) -> Iterator[list[bytes]]:
    """Each document with its line of instruction, in groups that are not too large for one request."""
    lines = (b'{"create":{"_id":"%s"}}\n%s\n' % (name.encode(), document) for name, document in documents)
    return divided((line, len(line)) for line in lines)


def divided[Item](sized: Iterable[tuple[Item, int]], most: int = sys.maxsize) -> Iterator[list[Item]]:
    """Groups of at most ``MOST_BYTES`` together, and of at most ``most`` items. A larger item has its own group."""
    group, size = list[Item](), 0
    for item, length in sized:
        size += length
        if group and max(size - MOST_BYTES, len(group) + 1 - most) > 0:
            yield group
            group, size = [], length
        group.append(item)
    if group:
        yield group
