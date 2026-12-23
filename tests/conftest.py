"""How the property tests run. They are in the files ``test_*_properties.py``, one for each module that reads input.

A new parser gets its own file there. ``json_documents.py`` makes the documents that are almost right.

Every test run uses the profile ``fixed``: the same inputs each time, and no limit that depends on the speed of the
machine. ``.github/workflows/property-tests.yml`` runs the profile ``random`` with a new seed. To run it here:
``uv run --frozen pytest -m hypothesis --hypothesis-profile=random --hypothesis-seed=1``.
"""

from __future__ import annotations

from hypothesis import HealthCheck
from hypothesis import settings

_SLOW_IS_FINE = [HealthCheck.too_slow]

settings.register_profile(
    'fixed', derandomize=True, max_examples=500, database=None, deadline=None, suppress_health_check=_SLOW_IS_FINE
)
settings.register_profile(
    'random', derandomize=False, max_examples=20_000, database=None, deadline=None, suppress_health_check=_SLOW_IS_FINE
)
# The option --hypothesis-profile is read later and wins.
settings.load_profile('fixed')
