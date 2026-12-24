"""Every check of ``store_contract`` on every store."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from memory_store import NarrowingStore
from memory_store import memory_subject
from sqlite_subject import sqlite_subject
from store_contract import CHECKS
from store_contract import SMALL
from store_contract import Subject

if TYPE_CHECKING:
    from pathlib import Path

# One factory for each store. It gets an empty directory and returns collections that are new and empty.
SUBJECTS: dict[str, Callable[[Path], Subject]] = {
    'memory-exact': lambda _: memory_subject(),
    'memory-window': lambda _: memory_subject(window=SMALL, tells=False),
    'memory-narrowing': lambda _: replace(memory_subject(NarrowingStore), narrows=True),
    'sqlite': sqlite_subject,
}


@pytest.mark.parametrize('check', CHECKS)
@pytest.mark.parametrize('subject', SUBJECTS)
def test_the_store_keeps_its_promise(tmp_path: Path, subject: str, check: str) -> None:
    made = SUBJECTS[subject](tmp_path)
    try:
        CHECKS[check](made)
    finally:
        made.close()
