"""The vectors of a build for another program, as rows or as files."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from typing import NamedTuple

from .arrays import load_numpy
from .errors import IndexStateError
from .errors import IndexStorageError

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Iterable

    import numpy as np

    from .arrays import Array
    from .catalog import Manifest
    from .store import Store

__all__ = ['EmbeddedText', 'embedded_texts_of', 'write_vectors']

FORMAT = 1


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
            if len(packed) != 4 * dimensions or not 0 <= kind < len(manifest.profile.kinds):
                raise IndexStorageError('A stored vector is damaged', location=store.location)
            found += 1
            yield EmbeddedText(*record, manifest.profile.kinds[kind].name, text, _vector(packed, manifest))
    if found != vectors:
        raise IndexStorageError(f'Build {manifest.build_id} has lost a vector', location=store.location)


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
    """Write three files into a new folder, which has its name only once they are complete.

    ``vectors.npy`` has a row for each line of ``texts.jsonl``, and ``manifest.json`` says what they are.
    ``FileExistsError`` if the folder is there.
    """
    if folder.exists():
        raise FileExistsError(f'{folder} exists already')
    with TemporaryDirectory(dir=folder.parent, prefix=f'.{folder.name}-') as holder:
        begun = Path(holder) / 'begun'
        begun.mkdir()
        _write_rows(begun, manifest, texts)
        about = {'format': FORMAT, 'normalised': _is_normalised(manifest), 'manifest': manifest.to_dict()}
        _ = (begun / 'manifest.json').write_text(json.dumps(about, indent=2) + '\n', encoding='utf-8')
        _ = begun.rename(folder)


def _write_rows(folder: Path, manifest: Manifest, texts: Iterable[EmbeddedText]) -> None:
    numpy = load_numpy()
    header = {'descr': '<f4', 'fortran_order': False, 'shape': _shape(manifest)}
    with (folder / 'vectors.npy').open('wb') as vectors, (folder / 'texts.jsonl').open('w', encoding='utf-8') as lines:
        numpy.lib.format.write_array_header_1_0(vectors, header)
        for one in texts:
            _ = vectors.write(one.vector.astype('<f4').tobytes())
            line = {'key': one.key, 'source': one.source, 'kind': one.kind, 'text': one.text}
            _ = lines.write(json.dumps(line, ensure_ascii=False) + '\n')
