"""Opens a store under the NCIt profile, for the tests of behaviour that is not about the profile."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from typing import TYPE_CHECKING
from typing import Any

from terminology_semantic_index.index import LocalIndex
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease

if TYPE_CHECKING:
    from pathlib import Path

    from terminology_semantic_index.ncit import Concept


def ncit_index(data_dir: Path, *, on_event: Callable[[str, dict[str, object]], None] | None = None) -> LocalIndex:
    # Imported here, so that a missing name fails the tests that open a store and not the collection of their file.
    from terminology_semantic_index.ncit import PROFILE

    return LocalIndex(data_dir, profile=PROFILE, on_event=on_event)


def ncit_concept(*args: Any, **values: Any) -> Concept:
    # Imported here for the same reason.
    from terminology_semantic_index.ncit import Concept

    return Concept(*args, **values)


def supplied(concepts: Iterable[Concept], release_date: str | None = None) -> tuple[list[SourceRecord], SourceRelease]:
    """NCIt concepts as the engine takes them: their records and the release the first one states."""
    items = list(concepts)
    release = SourceRelease(items[0].terminology, items[0].release_version, release_date)
    return [item.to_record() for item in items], release
