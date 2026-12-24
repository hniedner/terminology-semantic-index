"""What Python starts while a test looks: compiled or executed code, modules, pickles and programs."""

from __future__ import annotations

from contextlib import contextmanager
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator

# Audit events of Python itself. A module that is there already gives no ``import``, so a test does everything once before.
_STARTS = (
    'compile',
    'exec',
    'import',
    'pickle.',
    'marshal.',
    'subprocess.',
    'ctypes.',
    'os.system',
    'os.exec',
    'os.posix_spawn',
)
_looking: list[list[str]] = []


def _note(event: str, arguments: tuple[object, ...]) -> None:
    if _looking and event.startswith(_STARTS):
        _looking[-1].append(f'{event} {arguments!r:.200}')


sys.addaudithook(_note)  # which stays until the process ends


@contextmanager
def started_code() -> Generator[list[str]]:
    """The list of what was started, which is complete when the block ends."""
    started: list[str] = []
    _looking.append(started)
    try:
        yield started
    finally:
        _ = _looking.pop()
