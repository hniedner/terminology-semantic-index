"""Every check of ``store_contract`` on every store."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from memory_store import memory_subject
from store_contract import CHECKS
from store_contract import SMALL
from store_contract import Subject

# One factory for each store. It returns collections that are new and empty.
SUBJECTS: dict[str, Callable[[], Subject]] = {
    'memory-exact': memory_subject,
    'memory-window': lambda: memory_subject(window=SMALL, tells=False),
}


@pytest.mark.parametrize('check', CHECKS)
@pytest.mark.parametrize('subject', SUBJECTS)
def test_the_store_keeps_its_promise(subject: str, check: str) -> None:
    made = SUBJECTS[subject]()
    try:
        CHECKS[check](made)
    finally:
        made.close()
