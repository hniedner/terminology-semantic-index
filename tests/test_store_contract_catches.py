"""The checks of ``store_contract`` can fail: each one catches a memory store that breaks its promise."""

from __future__ import annotations

import pytest

from broken_stores import BROKEN
from store_contract import CHECKS


def test_every_check_has_a_store_that_it_catches() -> None:
    assert set(BROKEN) == set(CHECKS)


@pytest.mark.parametrize('check', BROKEN)
def test_the_check_fails_on_a_store_that_breaks_its_promise(check: str) -> None:
    broken = BROKEN[check]

    try:
        with pytest.raises(broken.raises):
            CHECKS[check](broken.subject())
    except pytest.skip.Exception as skipped:
        pytest.fail(f'the check was skipped: {skipped}')
