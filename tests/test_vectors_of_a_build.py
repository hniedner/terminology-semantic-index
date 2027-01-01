"""The vectors of a build for a caller that compares them itself: ``read_vectors`` and ``export_vectors``."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import replace
import errno
import hashlib
from importlib import import_module
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import override

import numpy as np
import pytest

from index_subject import KINDS
from index_subject import PROFILE
from index_subject import SOURCE
from index_subject import Hooked
from index_subject import Model
from index_subject import built
from index_subject import fail
from index_subject import opened
from index_subject import record
from index_subject import served
from memory_store import Database
from memory_store import MemoryStore
from terminology_semantic_index import exporting
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import SemanticIndexError
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.store import RecordRow

if TYPE_CHECKING:
    from terminology_semantic_index.catalog import Manifest
    from terminology_semantic_index.embeddings import Similarity

type Numbers = np.ndarray[Any, np.dtype[Any]]

# The vector of the model for each of these texts, and for every other text. No length is 1, and those of
# ``huge`` and ``tiny`` are close to the ends of what is accepted.
VECTORS = {
    'first': (3.0, 4.0, 0.0),
    'zero': (0.0, 0.0, 0.0),
    'huge': (3e14, 0.0, 4e14),
    'tiny': (0.0, 3e-15, 4e-15),
}
OTHER = (1.0, 2.0, 2.0)
ODD_TEXT = ' line one\r\nline two\n\t"quoted" \'single\' \\n \u2028\u2029\x85 é e\u0301 日本語 עברית \U0001f600 '
CODE = TextKind(name='code', embedded=False, words=False, exact=True)
SIMILARITIES: tuple[Similarity, ...] = ('cosine', 'dot')


class Table(Model):
    """A model whose vectors are those of ``VECTORS``."""

    def __init__(self, similarity: Similarity = 'cosine') -> None:
        super().__init__(3, similarity=similarity)

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        return [VECTORS.get(text, OTHER) for text in texts]


def build_of(database: Database, similarity: Similarity = 'cosine') -> Manifest:
    """A complete build of two records. One text gets no vector, and one is repeated under another kind."""
    first = replace(
        record('B', 'first'),
        fields=(('name', 'first'), ('synonym', 'zero'), ('synonym', 'first'), ('definition', ODD_TEXT), ('code', 'x7')),
    )
    supplied = [record('a', 'huge', 'tiny'), first]
    index = opened(MemoryStore(database), Table(similarity))
    return built(index, supplied, profile=replace(PROFILE, kinds=(*KINDS, CODE)))


# Key, kind and text of every vector, in the order of the keys and then of the fields.
EXPECTED = (
    ('B', 'name', 'first'),
    ('B', 'synonym', 'zero'),
    ('B', 'definition', ODD_TEXT),
    ('a', 'name', 'huge'),
    ('a', 'synonym', 'tiny'),
)


def require_vectors(found: Numbers, similarity: Similarity) -> None:
    """Those of ``EXPECTED``: of length 1 or zeros for cosine, and as the model gave them for dot."""
    expected: list[Numbers] = []
    for _, _, text in EXPECTED:
        vector = np.array(VECTORS.get(text, OTHER), dtype=np.float32).astype(np.float64)
        length = float(np.linalg.norm(vector))
        expected.append(vector / length if similarity == 'cosine' and length else vector)
    assert found.dtype == np.float32
    # Relative, so that a number of 1e-15 counts as much as one of 1e14; a zero has to be exactly zero.
    np.testing.assert_allclose(found, np.array(expected), rtol=1e-6, atol=0)


def read_export(folder: Path) -> tuple[dict[str, Any], list[dict[str, str]], Numbers]:
    """A folder as a program without this package reads it: NumPy and the standard library only."""
    manifest = json.loads((folder / 'manifest.json').read_bytes())
    for name, digest in manifest['sha256'].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name
    lines = (folder / 'texts.jsonl').read_bytes().decode('utf-8').removesuffix('\n').split('\n')
    vectors = np.load(folder / 'vectors.npy', allow_pickle=False, mmap_mode='r')
    return manifest, [json.loads(line) for line in lines], vectors


@pytest.mark.parametrize('similarity', SIMILARITIES)
def test_without_a_model_every_vector_is_read_with_its_text_and_of_length_1_for_cosine(similarity: Similarity) -> None:
    database = Database('m')
    build_id = build_of(database, similarity).build_id

    found = list(SemanticIndex(MemoryStore(database)).read_vectors(build_id))

    embedded_text = import_module('terminology_semantic_index.exporting').EmbeddedText
    assert all(isinstance(one, embedded_text) for one in found)
    assert [(one.key, one.source, one.kind, one.text) for one in found] == [
        (key, SOURCE, kind, text) for key, kind, text in EXPECTED
    ]
    assert all(one.vector.dtype == np.float32 for one in found)
    require_vectors(np.stack([one.vector for one in found]), similarity)


@pytest.mark.parametrize('given', [Path, str])
@pytest.mark.parametrize('similarity', SIMILARITIES)
def test_an_export_is_a_new_folder_that_numpy_and_the_standard_library_read(
    tmp_path: Path, similarity: Similarity, given: Callable[[Path], Any]
) -> None:
    database = Database('m')
    manifest = build_of(database, similarity)

    returned = SemanticIndex(MemoryStore(database)).export_vectors(manifest.build_id, given(tmp_path / 'out'))

    assert returned == manifest
    assert [path.name for path in tmp_path.iterdir()] == ['out']
    assert sorted(path.name for path in (tmp_path / 'out').iterdir()) == ['manifest.json', 'texts.jsonl', 'vectors.npy']
    document, texts, vectors = read_export(tmp_path / 'out')
    assert document.pop('sha256').keys() == {'vectors.npy', 'texts.jsonl'}
    assert document == {
        'format': 1,
        'rows': len(EXPECTED),
        'dimensions': 3,
        'similarity': similarity,
        'normalised': similarity == 'cosine',
        'numbers': '32-bit little-endian',
        'profile': manifest.profile.digest,
        'manifest': manifest.to_dict(),
    }
    assert isinstance(document['normalised'], bool)
    assert texts == [{'key': key, 'source': SOURCE, 'kind': kind, 'text': text} for key, kind, text in EXPECTED]
    assert vectors.dtype == np.dtype('<f4')
    require_vectors(vectors, similarity)


class Numbered(Model):
    """The vector of the text ``K<n>`` starts with n."""

    def __init__(self) -> None:
        super().__init__(3, similarity='dot')

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        return [(float(text.removeprefix('K')), 1.0, 0.0) for text in texts]


def test_an_export_of_many_records_has_every_row_beside_its_line(tmp_path: Path) -> None:
    index = opened(MemoryStore(Database('m')), Numbered())
    keys = [f'K{number:04}' for number in range(1500)]
    build_id = built(index, [record(key, key) for key in keys]).build_id

    _ = index.export_vectors(build_id, tmp_path / 'out')

    document, texts, vectors = read_export(tmp_path / 'out')
    assert document['rows'] == len(keys)
    assert [line['key'] for line in texts] == keys
    np.testing.assert_array_equal(vectors, [(number, 1, 0) for number in range(len(keys))])


type Use = Callable[[SemanticIndex, str, Path], object]

USES: dict[str, Use] = {
    'read': lambda index, build_id, folder: list(index.read_vectors(build_id)),
    'export': lambda index, build_id, folder: index.export_vectors(build_id, folder),
}


def refusal(action: Callable[[], object]) -> tuple[type[SemanticIndexError], str, str]:
    try:
        _ = action()
    except SemanticIndexError as error:
        return type(error), error.code, str(error)
    pytest.fail('nothing was refused')


@pytest.mark.parametrize('case', ['unknown', 'building', 'no-collection'])
def test_a_build_that_is_unknown_or_not_complete_is_refused_as_by_a_search(tmp_path: Path, case: str) -> None:
    database = Database('m')
    reader = SemanticIndex(MemoryStore(database))
    refused: list[str] = []

    def ask(build_id: str) -> None:
        searched = refusal(lambda: reader.search_build(build_id, 'first', mode='lexical'))
        for name, use in USES.items():
            assert refusal(lambda use=use: use(reader, build_id, tmp_path / 'out')) == searched, name
            refused.append(name)

    if case == 'building':
        store = Hooked(database)
        store.actions['finish'] = lambda: ask(next(iter(database.builds)))
        _ = built(opened(store))
    else:
        if case == 'unknown':
            _ = served(opened(MemoryStore(database)))
        ask('0' * 32)

    assert refused == list(USES)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('use', USES.values(), ids=USES)
def test_without_numpy_the_vectors_are_refused_as_a_missing_capability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use: Use
) -> None:
    database = Database('m')
    build_id = build_of(database).build_id
    monkeypatch.setitem(sys.modules, 'numpy', None)

    with pytest.raises(IndexCapabilityError):
        _ = use(SemanticIndex(MemoryStore(database)), build_id, tmp_path / 'out')

    assert list(tmp_path.iterdir()) == []


def test_without_numpy_reading_says_that_first_also_for_an_unknown_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'numpy', None)

    with pytest.raises(IndexCapabilityError):
        _ = next(SemanticIndex(MemoryStore(Database('m'))).read_vectors('0' * 32))


@pytest.mark.parametrize('searched_before', [False, True], ids=['new-handle', 'handle-that-has-searched'])
def test_a_build_that_has_lost_a_record_gives_no_vector(tmp_path: Path, searched_before: bool) -> None:
    database = Database('m')
    build_id = build_of(database).build_id
    index = SemanticIndex(MemoryStore(database))
    if searched_before:
        _ = index.search_build(build_id, 'first', mode='lexical')
    database.lose_record(build_id, RecordId('a', SOURCE))

    with pytest.raises(IndexStorageError):
        _ = next(iter(index.read_vectors(build_id)))
    with pytest.raises(IndexStorageError):
        _ = index.export_vectors(build_id, tmp_path / 'out')

    assert list(tmp_path.iterdir()) == []


class Midway(MemoryStore):
    """Reads all vectors, as a database does from a snapshot, and runs an action after it gave the first one."""

    def __init__(self, database: Database, action: Callable[[], None] = lambda: None, *, lost: int = 0) -> None:
        super().__init__(database)
        self.action: Callable[[], None] = action
        self.lost: int = lost

    @override
    def embedded(self, build_id: str) -> Generator[tuple[RecordId, int, str, bytes]]:
        rows = list(super().embedded(build_id))
        yield rows[0]
        self.action()
        yield from rows[1 : len(rows) - self.lost]


def lost_at_the_end(database: Database, build_id: str) -> MemoryStore:
    """The counts are right, but the last vector does not come."""
    return Midway(database, lost=1)


def removed_meanwhile(database: Database, build_id: str) -> MemoryStore:
    return Midway(database, lambda: SemanticIndex(MemoryStore(database)).discard_build(build_id))


def unreachable(database: Database, build_id: str) -> MemoryStore:
    return Midway(database, fail(IndexStorageError('the connection is gone')))


def interrupted(database: Database, build_id: str) -> MemoryStore:
    return Midway(database, fail(KeyboardInterrupt()))


FAILURES: dict[str, tuple[Callable[[Database, str], MemoryStore], type[BaseException]]] = {
    'lost-at-the-end': (lost_at_the_end, IndexStorageError),
    'removed': (removed_meanwhile, IndexStateError),
    'unreachable': (unreachable, IndexStorageError),
    'interrupted': (interrupted, KeyboardInterrupt),
}


@pytest.mark.parametrize(('make', 'error'), FAILURES.values(), ids=FAILURES)
@pytest.mark.parametrize('use', USES.values(), ids=USES)
def test_vectors_that_cannot_be_read_to_the_end_raise_and_an_export_leaves_nothing(
    tmp_path: Path, use: Use, make: Callable[[Database, str], MemoryStore], error: type[BaseException]
) -> None:
    database = Database('m')
    build_id = build_of(database).build_id

    with pytest.raises(error):
        _ = use(SemanticIndex(make(database, build_id)), build_id, tmp_path / 'out')

    assert list(tmp_path.iterdir()) == []


def tree(root: Path) -> dict[str, tuple[int, bytes | None]]:
    """Every path below the root, with its identity and, for a file, its content."""
    return {
        path.relative_to(root).as_posix(): (path.stat().st_ino, path.read_bytes() if path.is_file() else None)
        for path in root.rglob('*')
    }


@pytest.mark.skipif(not hasattr(os, 'pathconf'), reason='needs the filesystem component limit')
def test_an_export_folder_can_use_the_full_filesystem_component_length(tmp_path: Path) -> None:
    database = Database('m')
    manifest = build_of(database)
    index = SemanticIndex(MemoryStore(database))
    out = tmp_path / ('x' * os.pathconf(tmp_path, 'PC_NAME_MAX'))

    assert index.export_vectors(manifest.build_id, out) == manifest

    assert list(tmp_path.iterdir()) == [out]
    assert {path.name for path in out.iterdir()} == {'manifest.json', 'texts.jsonl', 'vectors.npy'}
    _, texts, vectors = read_export(out)
    assert [(row['key'], row['kind'], row['text']) for row in texts] == list(EXPECTED)
    require_vectors(vectors, 'cosine')
    before = tree(tmp_path)
    with pytest.raises(FileExistsError) as refused:
        _ = index.export_vectors(manifest.build_id, out)
    assert (refused.value.errno, refused.value.filename) == (errno.EEXIST, str(out))
    assert tree(tmp_path) == before


@pytest.mark.parametrize('there', ['empty-folder', 'folder-with-files', 'file'])
def test_an_export_to_a_path_that_is_taken_raises_and_changes_nothing(tmp_path: Path, there: str) -> None:
    database = Database('m')
    build_id = build_of(database).build_id
    out = tmp_path / 'out'
    if there == 'file':
        _ = out.write_text('kept')
    else:
        out.mkdir()
    if there == 'folder-with-files':
        _ = (out / 'vectors.npy').write_text('kept')
    before = tree(tmp_path)

    with pytest.raises(FileExistsError) as refused:
        _ = SemanticIndex(MemoryStore(database)).export_vectors(build_id, out)

    assert (refused.value.errno, refused.value.filename) == (errno.EEXIST, str(out))
    assert tree(tmp_path) == before


def test_an_unfinished_export_is_in_a_hidden_folder_beside_the_target(tmp_path: Path) -> None:
    database = Database('m')
    build_id = build_of(database).build_id
    seen: list[str] = []
    store = Midway(database, lambda: seen.extend(path.name for path in tmp_path.iterdir()))

    _ = SemanticIndex(store).export_vectors(build_id, tmp_path / 'out')

    assert len(seen) == 1 and seen[0].startswith('.')


def test_an_export_on_windows_where_a_rename_replaces_no_folder_is_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rename = Path.rename

    def refusing(self: Path, target: Path) -> Path:
        if target.exists():
            raise FileExistsError(target)
        return rename(self, target)

    index = opened(MemoryStore(Database('first')))
    build = served(index).build_id
    monkeypatch.setattr(exporting, 'os', SimpleNamespace(name='nt'))
    monkeypatch.setattr(Path, 'rename', refusing)

    index.export_vectors(build, tmp_path / 'out')

    assert {path.name for path in (tmp_path / 'out').iterdir()} == {'manifest.json', 'texts.jsonl', 'vectors.npy'}
    assert [path.name for path in tmp_path.iterdir()] == ['out']


def test_of_two_exports_to_one_folder_at_the_same_time_one_writes_it_and_the_other_is_refused(tmp_path: Path) -> None:
    database = Database('m')
    build_id = build_of(database).build_id
    outcomes: list[str] = []

    def export(store: MemoryStore) -> None:
        with suppress(FileExistsError):
            _ = SemanticIndex(store).export_vectors(build_id, tmp_path / 'out')
            outcomes.append('written')
            return
        outcomes.append('refused')

    export(Midway(database, lambda: export(MemoryStore(database))))

    assert sorted(outcomes) == ['refused', 'written']
    assert [path.name for path in tmp_path.iterdir()] == ['out']
    _, texts, vectors = read_export(tmp_path / 'out')
    assert (len(texts), len(vectors)) == (len(EXPECTED), len(EXPECTED))


class Gone(MemoryStore):
    """The rows of the build are gone when all of them are asked for, after they were counted."""

    def __init__(self, database: Database, *, listed: bool) -> None:
        super().__init__(database)
        self.listed: bool = listed

    def _vanish(self, build_id: str) -> None:
        if not self.listed:
            SemanticIndex(MemoryStore(self._db)).discard_build(build_id)
        else:
            MemoryStore(self._db).remove(build_id)

    @override
    def embedded(self, build_id: str) -> Generator[tuple[RecordId, int, str, bytes]]:
        self._vanish(build_id)
        return super().embedded(build_id)

    @override
    def scan(self, build_id: str) -> Generator[RecordRow]:
        self._vanish(build_id)
        return super().scan(build_id)


def read_all(index: SemanticIndex, build_id: str) -> None:
    _ = list(index.read_vectors(build_id))


def rebuild(index: SemanticIndex, build_id: str) -> None:
    _ = index.rebuild(build_id)


@pytest.mark.parametrize('read', [read_all, rebuild])
@pytest.mark.parametrize(('listed', 'error'), [(True, IndexStorageError), (False, IndexStateError)])
def test_rows_that_vanish_are_damage_if_the_build_is_still_listed(
    listed: bool, error: type[SemanticIndexError], read: Callable[[SemanticIndex, str], None]
) -> None:
    database = Database('m')
    build_id = build_of(database).build_id

    with pytest.raises(SemanticIndexError) as raised:
        read(opened(Gone(database, listed=listed), Table()), build_id)

    assert (type(raised.value), raised.value.code) == (error, error.code)


type Row = tuple[RecordId, int, str, bytes]


def not_finite(value: float) -> Callable[[Row], Row]:
    return lambda row: (*row[:3], np.float32(value).tobytes() + row[3][4:])


def of_kind(number: int) -> Callable[[Row], Row]:
    return lambda row: (row[0], number, *row[2:])


DAMAGED_ROWS = {
    'nan': not_finite(math.nan),
    'infinity': not_finite(math.inf),
    'kind-past-the-last': of_kind(len(KINDS) + 1),
    'kind-below-the-first': of_kind(-1),
}


@pytest.mark.parametrize('damage', DAMAGED_ROWS.values(), ids=DAMAGED_ROWS)
def test_a_stored_vector_that_cannot_be_one_of_the_build_is_damage(damage: Callable[[Row], Row]) -> None:
    class Damaged(MemoryStore):
        @override
        def embedded(self, build_id: str) -> Generator[Row]:
            yield from map(damage, super().embedded(build_id))

    database = Database('m')
    build_id = build_of(database).build_id

    with pytest.raises(IndexStorageError, match=r'^A stored vector is damaged \(memory://m\)$'):
        _ = list(SemanticIndex(Damaged(database)).read_vectors(build_id))


def test_a_vector_that_does_not_come_is_named_with_the_build_and_the_store() -> None:
    database = Database('m')
    build_id = build_of(database).build_id

    with pytest.raises(IndexStorageError, match=rf'^Build {build_id} has lost a vector \(memory://m\)$'):
        _ = list(SemanticIndex(lost_at_the_end(database, build_id)).read_vectors(build_id))


def test_files_that_somebody_puts_into_the_folder_during_an_export_stay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = Database('m')
    build_id = build_of(database).build_id
    out = tmp_path / 'out'
    rename = Path.rename

    def after_another_program(begun: Path, folder: Path) -> Path:
        _ = (folder / 'theirs').write_text('kept')
        return rename(begun, folder)

    monkeypatch.setattr('pathlib.Path.rename', after_another_program)

    with pytest.raises(OSError) as refused:
        _ = SemanticIndex(MemoryStore(database)).export_vectors(build_id, out)

    assert refused.value.errno in {errno.ENOTEMPTY, errno.EEXIST}  # by the file system
    assert sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob('*')) == ['out', 'out/theirs']


def test_an_empty_folder_that_somebody_makes_during_an_export_is_not_replaced(tmp_path: Path) -> None:
    database = Database('m')
    build_id = build_of(database).build_id
    out = tmp_path / 'out'
    store = Midway(database, out.mkdir)

    with pytest.raises(FileExistsError):
        _ = SemanticIndex(store).export_vectors(build_id, out)

    assert list(tmp_path.iterdir()) == [out] and list(out.iterdir()) == []


def test_an_interrupt_at_the_last_step_of_an_export_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = Database('m')
    build_id = build_of(database).build_id

    def interrupted(*_: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr('pathlib.Path.rename', interrupted)

    with pytest.raises(KeyboardInterrupt):
        _ = SemanticIndex(MemoryStore(database)).export_vectors(build_id, tmp_path / 'out')

    assert list(tmp_path.iterdir()) == []
