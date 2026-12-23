"""The checks of ``store_contract`` can fail: each one catches a memory store that breaks its promise."""

from __future__ import annotations

import pytest

from broken_stores import BROKEN
from store_contract import CHECKS


def test_every_check_has_a_store_that_it_catches() -> None:
    assert {broken.check for broken in BROKEN.values()} == set(CHECKS)


@pytest.mark.parametrize('name', BROKEN)
def test_the_check_fails_on_a_store_that_breaks_its_promise(name: str) -> None:
    broken = BROKEN[name]
    subject = broken.subject()

    try:
        with pytest.raises(broken.raises):
            CHECKS[broken.check](subject)
    except pytest.skip.Exception as skipped:
        pytest.fail(f'the check was skipped: {skipped}')
    finally:
        subject.close()
