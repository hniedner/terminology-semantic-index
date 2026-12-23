"""The fixtures that several files share, and how the property tests run. Those are in the files ``test_*_properties.py``, one for each module that reads input.

A new parser gets its own file there. ``json_documents.py`` makes the documents that are almost right.

Every test run uses the profile ``fixed``, without a limit that depends on the speed of the machine. Its inputs are the
same each time for one commit, one version of Python and one set of collected files, because Hypothesis also takes values
from the source of the modules. So repeat a failure of CI with all tests and a name, ``pytest -k NAME``, not with a file.

``.github/workflows/property-tests.yml`` runs the profile ``random`` with a new seed. To run it here:
``uv run --frozen pytest -m hypothesis --hypothesis-profile=random --hypothesis-seed=1``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from hypothesis import HealthCheck
from hypothesis import settings
import pytest

from operator_site import Run
from terminology_semantic_index.command import main

if TYPE_CHECKING:
    from operator_site import Tsi

_SLOW_IS_FINE = [HealthCheck.too_slow]

settings.register_profile(
    'fixed', derandomize=True, max_examples=500, database=None, deadline=None, suppress_health_check=_SLOW_IS_FINE
)
settings.register_profile(
    'random', derandomize=False, max_examples=20_000, database=None, deadline=None, suppress_health_check=_SLOW_IS_FINE
)
# The option --hypothesis-profile is read later and wins.
settings.load_profile('fixed')


@pytest.fixture
def tsi(capsys: pytest.CaptureFixture[str]) -> Tsi:
    """One call of the command in this process, with its exit code and both streams."""

    def run(*arguments: str) -> Run:
        _ = capsys.readouterr()
        try:
            code = main(list(arguments))
        except KeyboardInterrupt:  # would end the whole test run
            pytest.fail('the interrupt left the command')
        captured = capsys.readouterr()
        return Run(code, captured.out, captured.err)

    return run
