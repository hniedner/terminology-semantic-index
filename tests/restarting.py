"""A restart of a server of the tests, and searches that go on meanwhile."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import shlex
import subprocess
import threading
import time
from typing import TYPE_CHECKING

import pytest

from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.fusion import MODES

if TYPE_CHECKING:
    from collections.abc import Callable

    from terminology_semantic_index.engine import SemanticIndex

# In seconds, for what should come at once, and for a server that starts.
SOON = 30
START = 120


def answers(index: SemanticIndex) -> list[object]:
    pages = [index.search_page('alpha delta', mode=mode) for mode in MODES]
    return [(page.total, [(hit.record.key, hit.score) for hit in page.hits]) for page in pages]


def restart(variable: str, is_there: Callable[[], bool]) -> None:
    """Run the command in this variable, such as ``podman restart tsi-test-pg``, and return when the server is there."""
    command = os.environ.get(variable)
    if not command:
        missing = f'{variable} names no command that restarts the server'
        if os.environ.get('CI'):
            pytest.fail(missing)
        pytest.skip(missing)
    _ = subprocess.run(shlex.split(command), check=True, timeout=START, capture_output=True)  # noqa: S603 - of the caller
    end = time.monotonic() + START
    while not is_there():
        assert time.monotonic() < end, 'the server did not come back'
        time.sleep(0.1)


def failures_during(event: Callable[[], None], indexes: list[SemanticIndex], right: list[object]) -> list[int]:
    """How many searches of each index failed while this happened, and a second longer. Each other one was right."""
    stop, began = threading.Event(), [threading.Event() for _ in indexes]
    with ThreadPoolExecutor(len(indexes)) as pool:
        work = [
            pool.submit(_searched_until, stop, index, right, one) for index, one in zip(indexes, began, strict=True)
        ]
        try:
            assert all(one.wait(SOON) for one in began)
            event()
            time.sleep(1)
        finally:
            stop.set()
        return [one.result(timeout=2 * SOON) for one in work]


def _searched_until(stop: threading.Event, index: SemanticIndex, right: list[object], began: threading.Event) -> int:
    failed = 0
    while not stop.is_set():
        try:
            assert answers(index) == right
            began.set()
        except IndexStorageError:
            failed += 1
            time.sleep(0.05)
    return failed
