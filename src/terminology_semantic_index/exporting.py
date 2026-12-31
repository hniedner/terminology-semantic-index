"""The vectors of a build for another program, as rows or as files."""

from __future__ import annotations

from contextlib import closing
from contextlib import suppress
import errno
import hashlib
import json
import os
from os import fspath
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from typing import NamedTuple

from .addresses import is_no_file
from .arrays import load_numpy
from .errors import IndexStateError
from .errors import IndexStorageError
from .profile import has_kind

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Iterable

    import numpy as np

    from .arrays import Array
    from .catalog import Manifest
    from .store import Store

__all__ = ['EmbeddedText', 'embedded_texts_of', 'write_vectors']

FORMAT = 1
_FILES = ('vectors.npy', 'texts.jsonl')


class EmbeddedText(NamedTuple):
    """One text that was embedded. ``vector`` holds 32-bit numbers."""

    key: str
    source: str
    kind: str
    text: str
    vector: Array[np.float32]


def embedded_texts_of(store: Store, manifest: Manifest) -> Generator[EmbeddedText]:
    """All of them, or ``IndexStorageError``."""
    (vectors, dimensions), found = _shape(manifest), 0
    with closing(store.embedded(manifest.build_id)) as rows:
        for record, kind, text, packed in rows:
            if not _is_sound(packed, dimensions) or not has_kind(manifest.profile, kind):
                raise IndexStorageError('A stored vector is damaged', location=store.location)
            found += 1
            yield EmbeddedText(*record, manifest.profile.kinds[kind].name, text, _vector(packed, manifest))
    if found != vectors:
        raise IndexStorageError(f'Build {manifest.build_id} has lost a vector', location=store.location)


def _is_sound(packed: bytes, dimensions: int) -> bool:
    numpy = load_numpy()
    return len(packed) == 4 * dimensions and bool(numpy.isfinite(numpy.frombuffer(packed, dtype='<f4')).all())


def _shape(manifest: Manifest) -> tuple[int, int]:
    """How many vectors a complete build has, and how many numbers each of them."""
    if manifest.counts is None or manifest.embedding is None:
        raise IndexStateError(f'Build {manifest.build_id} is not complete')
    return manifest.counts.vectors, manifest.embedding.dimensions


def _is_normalised(manifest: Manifest) -> bool:
    return manifest.embedding is not None and manifest.embedding.similarity == 'cosine'


def _vector(packed: bytes, manifest: Manifest) -> Array[np.float32]:
    vector = load_numpy().frombuffer(packed, dtype='<f4')
    return _of_length_1(vector) if _is_normalised(manifest) else vector


def _of_length_1(vector: Array[np.float32]) -> Array[np.float32]:
    """The same direction. A vector of zeros has none and stays."""
    numpy = load_numpy()
    wide = vector.astype(numpy.float64)
    length = float(numpy.linalg.norm(wide))
    return (wide / length).astype(numpy.float32) if length else vector


def write_vectors(folder: Path, manifest: Manifest, texts: Iterable[EmbeddedText]) -> None:
    """Write three files, which appear in the new folder all at once when they are complete.

    Row i of ``vectors.npy`` belongs to line i of ``texts.jsonl``. ``manifest.json`` says what they are, with the
    SHA-256 of both. The rows are written one by one as the store gives them.
    ``FileExistsError`` if the folder is there. ``FileNotFoundError`` for a new path that looks like a server address.
    """
    if is_no_file(fspath(folder), Path()):
        raise FileNotFoundError(errno.ENOENT, 'The export destination is the address of a server')
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(errno.EEXIST, 'File exists', str(folder))
    with TemporaryDirectory(dir=folder.parent, prefix=f'.{folder.name}-') as holder:
        begun = Path(holder) / 'begun'
        begun.mkdir()
        _write_rows(begun, manifest, texts)
        about = _described(manifest) | {'sha256': {name: _digest(begun / name) for name in _FILES}}
        _ = (begun / 'manifest.json').write_text(json.dumps(about, indent=2) + '\n', encoding='utf-8')
        publish_folder(begun, folder)


def publish_folder(begun: Path, folder: Path) -> None:
    """Give the folder its name, or ``FileExistsError`` if somebody else has taken it meanwhile."""
    if os.name == 'nt':
        _ = begun.rename(folder)  # which replaces nothing there
        return
    # Elsewhere a rename would replace an empty folder of somebody else. It replaces this one in one step.
    folder.mkdir()
    try:
        _ = begun.rename(folder)
    except BaseException:
        with suppress(OSError):  # somebody has put files into it, which is why the rename failed
            folder.rmdir()
        raise


def _described(manifest: Manifest) -> dict[str, object]:
    """What a reader needs who does not have this package."""
    rows, dimensions = _shape(manifest)
    return {
        'format': FORMAT,
        'rows': rows,
        'dimensions': dimensions,
        'numbers': '32-bit little-endian',
        'similarity': None if manifest.embedding is None else manifest.embedding.similarity,
        'normalised': _is_normalised(manifest),
        'profile': manifest.profile.digest,
        'manifest': manifest.to_dict(),
    }


def _digest(path: Path) -> str:
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def _write_rows(folder: Path, manifest: Manifest, texts: Iterable[EmbeddedText]) -> None:
    numpy = load_numpy()
    header = {'descr': '<f4', 'fortran_order': False, 'shape': _shape(manifest)}
    with (folder / 'vectors.npy').open('wb') as vectors, (folder / 'texts.jsonl').open('w', encoding='utf-8') as lines:
        numpy.lib.format.write_array_header_1_0(vectors, header)
        for one in texts:
            _ = vectors.write(one.vector.astype('<f4').tobytes())
            line = {'key': one.key, 'source': one.source, 'kind': one.kind, 'text': one.text}
            _ = lines.write(json.dumps(line) + '\n')
