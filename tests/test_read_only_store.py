"""The copy that docs/operations.md prescribes serves searches from storage the process cannot write to."""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import pytest

from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.index import LocalIndex
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.sources import SourceProfile

PROFILE = SourceProfile('store.sqlite3')
PROVIDER = HashingEmbeddingProvider(16)
OPERATIONS = Path(__file__).resolve().parents[1] / 'docs' / 'operations.md'

pytestmark = pytest.mark.skipif(
    not hasattr(os, 'geteuid') or os.geteuid() == 0, reason='needs file permissions that bind this account'
)


@pytest.fixture
def store(tmp_path: Path) -> LocalIndex:
    """A store as the engine leaves it, with an active build and its predecessor."""
    index = LocalIndex(tmp_path / 'build', profile=PROFILE)
    words = ('alpha', 'beta', 'gamma')
    records = [SourceRecord(f'K{n}', (('name', f'{word} item'), ('synonym', word))) for n, word in enumerate(words)]
    for _ in range(2):
        _ = index.activate(index.build(records, SourceRelease('demo', '1'), PROVIDER).build_id)
    return index


@pytest.fixture
def served(tmp_path: Path) -> Iterator[Path]:
    directory = tmp_path / 'served'
    directory.mkdir()
    yield directory
    directory.chmod(0o700)  # so that pytest can remove it


def documented_copy(source: Path, target: Path) -> None:
    """Run the copy command of the documentation, with the paths of this test."""
    (command,) = re.findall(r'^ *python (-m sqlite3 .*VACUUM INTO.*)$', OPERATIONS.read_text('utf-8'), re.MULTILINE)
    options, build, statement = command.partition(' /build/nci_si.sqlite3 ')
    assert build
    arguments = [*shlex.split(options), str(source), *shlex.split(statement)]
    arguments[-1] = arguments[-1].replace('/release/new/nci_si.sqlite3', str(target))
    _ = subprocess.run([sys.executable, *arguments], check=True, timeout=60)  # noqa: S603 - the project's own docs


def make_read_only(directory: Path) -> None:
    (directory / PROFILE.file_name).chmod(0o444)
    directory.chmod(0o555)


def test_documented_copy_is_served_without_write_permission_and_without_a_new_file(
    store: LocalIndex, served: Path
) -> None:
    file = served / PROFILE.file_name
    documented_copy(store.db_path, file)
    before = file.read_bytes()
    make_read_only(served)

    copy = LocalIndex(served, profile=PROFILE)

    assert copy.verify_active(PROVIDER) == store.verify_active(PROVIDER)
    assert copy.list_builds() == store.list_builds()
    for mode in ('bm25', 'vector', 'hybrid'):
        hits = copy.search('alpha item', PROVIDER, mode=mode)
        assert hits[0].record.key == 'K0'
        assert hits == store.search('alpha item', PROVIDER, mode=mode)
    assert list(served.iterdir()) == [file]
    assert file.read_bytes() == before


def test_plain_copy_of_a_store_is_refused_without_write_permission(store: LocalIndex, served: Path) -> None:
    # The store is in WAL mode, so SQLite needs its two extra files also for reading.
    _ = (served / PROFILE.file_name).write_bytes(store.db_path.read_bytes())
    make_read_only(served)
    with pytest.raises(IndexStorageError):
        _ = LocalIndex(served, profile=PROFILE)
