"""Giving back the space that a finished build in OpenSearch does not need.

The server keeps a second copy of each document, from which it can bring another copy of the shard up to date. Only a
merge drops it, and only for what a commit holds and no retention lease asks for. So the order is fixed: a commit, the
leases, the merge. A merge that comes too early leaves one segment with all of it, which no later merge writes again.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from itertools import chain
import time
from typing import TYPE_CHECKING
from typing import cast

from .errors import IndexStorageError
from .errors import StoreTimeoutError
from .opensearch_requests import NoAnswerError
from .opensearch_requests import RefusedRequestError
from .opensearch_requests import part

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from .opensearch_requests import Json
    from .opensearch_requests import Requests

__all__ = ['compact']

# In seconds: between two looks, for the leases, which the server renews every 30, and for a merge without an answer.
PAUSE, READY, MERGED = 2, 120, 600
# Bytes of vectors below which the wait costs more than the space is worth.
WORTH = 32 * 1024 * 1024
_MERGE = '_forcemerge?max_num_segments=1'
# A proxy gives these when the server has not answered yet.
_UNKNOWN = {502, 504}

type _Check = Callable[[Sequence[object]], bool]


def compact(requests: Requests, name: str, size: Callable[[], int]) -> None:
    """Merge a finished build with ``size()`` bytes of vectors into one segment. An error says what to send later."""
    copies = partial(_copies, requests, name)
    later = (
        f'POST /{name}/_flush, when the retention leases have moved POST /{name}/{_MERGE}, then POST /{name}/_refresh'
    )
    with _explained('Nothing was merged', later):
        if size() < WORTH:
            return
        requests.require_shards(requests.ask('POST', f'/{name}/_flush'))
        if _are_merged(copies()):
            return
        if not _becomes(_are_ready, copies, READY):
            raise IndexStorageError(f'The server did not show within {READY} s that every copy is ready for a merge')
    with _explained('The merge did not succeed on every copy', later):
        _merge(requests, name)
    look = (
        f'POST /{name}/_refresh, and if GET /{name}/_stats/segments?level=shards shows several segments for a copy, '
        f'POST /{name}/{_MERGE}, then POST /{name}/_refresh'
    )
    with _explained('It is not known whether the merge ended', look):
        if not _becomes(_are_merged, partial(_refreshed, requests, name), MERGED):
            raise IndexStorageError(f'The server did not show within {MERGED} s that every copy has one segment')


@contextmanager
def _explained(state: str, later: str) -> Generator[None]:
    try:
        yield
    except IndexStorageError as error:
        kind = StoreTimeoutError if isinstance(error, StoreTimeoutError) else IndexStorageError
        raise kind(
            f'{error.args[0]}. {state}. The build is complete and only takes more space. To free it, send: {later}',
            location=error.location,
            code=error.code,
        ) from None


def _merge(requests: Requests, name: str) -> None:
    """Nobody knows whether a merge without an answer runs, so that is no error yet."""
    try:
        requests.require_shards(requests.ask('POST', f'/{name}/{_MERGE}'))
    except NoAnswerError:
        return
    except RefusedRequestError as error:
        if error.status not in _UNKNOWN:
            raise


def _refreshed(requests: Requests, name: str) -> Sequence[object]:
    """Nothing else refreshes a finished build, and until then the server keeps the files from before the merge."""
    requests.require_shards(requests.ask('POST', f'/{name}/_refresh'))
    return _copies(requests, name)


def _copies(requests: Requests, name: str) -> Sequence[object]:
    """What the server says about each started copy of the shard, or nothing if one of them failed to answer."""
    answer: Json = requests.ask('GET', f'/{name}/_stats/segments?level=shards')
    if part(answer, '_shards', 'failed') != 0:
        return []
    shards = cast('Mapping[str, Sequence[object]]', part(answer, 'indices', name, 'shards'))
    return list(chain.from_iterable(shards.values()))


def _becomes(check: _Check, copies: Callable[[], Sequence[object]], seconds: int) -> bool:
    end = time.monotonic() + seconds
    while not check(copies()):
        if time.monotonic() >= end:
            return False
        time.sleep(PAUSE)
    return True


def _are_merged(copies: Sequence[object]) -> bool:
    return bool(copies) and all(cast('int', part(copy, 'segments', 'count')) <= 1 for copy in copies)


def _are_ready(copies: Sequence[object]) -> bool:
    return bool(copies) and all(map(_is_ready, copies))


def _is_ready(copy: object) -> bool:
    """Whether a merge of this copy would drop everything. One that says too little is not ready."""
    try:
        last = cast('int', part(copy, 'seq_no', 'max_seq_no'))
        committed = int(cast('str', part(copy, 'commit', 'user_data', 'local_checkpoint')))
        leases = cast('Sequence[object]', part(copy, 'retention_leases', 'leases'))
        return committed >= last and all(cast('int', part(lease, 'retaining_seq_no')) > last for lease in leases)
    except (IndexStorageError, ValueError):
        return False
