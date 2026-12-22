"""Opens a store under the NCIt profile, for the tests of behaviour that is not about the profile."""

from collections.abc import Callable
from typing import TYPE_CHECKING

from terminology_semantic_index.index import LocalIndex

if TYPE_CHECKING:
    from pathlib import Path


def ncit_index(data_dir: Path, *, on_event: Callable[[str, dict[str, object]], None] | None = None) -> LocalIndex:
    # Imported here, so that a missing name fails the tests that open a store and not the collection of their file.
    from terminology_semantic_index.ncit import PROFILE

    return LocalIndex(data_dir, profile=PROFILE, on_event=on_event)
