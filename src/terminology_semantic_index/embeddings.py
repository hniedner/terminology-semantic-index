"""Embedding provider abstraction.

The hashing provider is intentionally simple and deterministic so tests and
local smoke runs do not require model downloads. Production evaluation can use
SentenceTransformersProvider for SapBERT, MiniLM, or internal models.
"""

from __future__ import annotations

from abc import ABC
from abc import abstractmethod
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
import hashlib
from importlib import import_module
import math
import os
from pathlib import Path
import re
from typing import NamedTuple
from typing import Protocol
from typing import cast
from typing import override

from .errors import IndexCompatibilityError


class EmbeddingProvider(ABC):
    name: str
    model: str
    # Commit, content hash or algorithm name of the model in use; None when unknown.
    revision: str | None = None

    @abstractmethod
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        """Return one vector per text, all of one length."""


class HashingEmbeddingProvider(EmbeddingProvider):
    # Names the algorithm of `_embed_one`; change it whenever those vectors change.
    revision: str | None = 'hashing-v1'

    def __init__(self, dimensions: int = 128) -> None:
        if dimensions < 1:
            raise ValueError('Hashing embedding dimensions must be at least 1')
        self.name: str = 'hashing'
        self.model: str = f'hashing-{dimensions}'
        self.dimensions: int = dimensions

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode('utf-8')).digest()
            idx = int.from_bytes(digest[:4], 'big') % self.dimensions
            sign = -1.0 if digest[4] % 2 else 1.0
            vector[idx] += sign
        return _unit_vector(vector)


def _unit_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


# Only the slice of each optional library used by this provider is needed for typing.
class _Encoder(Protocol):
    def encode(self, texts: list[str], /, **_options: bool) -> object: ...


class _SentenceTransformerFactory(Protocol):
    def __call__(self, path: str, *, local_files_only: bool = False) -> _Encoder: ...


class _SnapshotDownload(Protocol):
    def __call__(self, model: str, *, local_files_only: bool, cache_dir: str | None) -> str: ...


class SentenceTransformersProvider(EmbeddingProvider):
    def __init__(self, model_name: str, *, local_files_only: bool = False) -> None:
        resolved = _local_model(model_name, local_files_only)
        self.name: str = 'sentence-transformers'
        self.model: str = model_name
        # Load from the path the revision is taken from, so the record names what was loaded.
        self._model: _Encoder = _sentence_transformer()(resolved.path, local_files_only=True)
        self.revision: str | None = _loaded_revision(model_name, resolved)

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        vectors = self._model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        # float32 rows go to storage as they are; vector_bytes packs them without Python floats.
        asarray = cast('Callable[[object, str], Iterable[Sequence[float]]]', import_module('numpy').asarray)
        return list(asarray(vectors, '<f4'))


def _sentence_transformer() -> _SentenceTransformerFactory:
    return cast('_SentenceTransformerFactory', _embedding_export('sentence_transformers', 'SentenceTransformer'))


_MISSING_EXPORT = object()


def _embedding_export(module_name: str, name: str) -> object:
    try:
        module = import_module(module_name)
        export = cast('object', getattr(module, name, _MISSING_EXPORT))
    except ImportError as exc:
        raise _missing_extra(str(exc)) from exc
    if export is _MISSING_EXPORT:
        location = cast('str | None', getattr(module, '__file__', None))
        reason = f"cannot import name '{name}' from '{module_name}' ({location or 'unknown location'})"
        raise _missing_extra(reason) from ImportError(reason)
    return export


def _missing_extra(reason: str) -> RuntimeError:
    return RuntimeError(
        "The sentence-transformers provider needs the 'embeddings' extra "
        f'(uv sync --extra embeddings). Import failed: {reason}'
    )


class _ResolvedModel(NamedTuple):
    path: str
    is_directory: bool  # supplied as a directory, not resolved from the Hub cache


def _local_model(model_name: str, local_files_only: bool) -> _ResolvedModel:
    """The one place a model name becomes a path: a directory as given, else the cached snapshot.

    A cached snapshot wins; updating a Hub model is an explicit cache refresh. Only when online
    and nothing is cached does the library's own load by name download it, once. Both look in
    the library's cache: `SENTENCE_TRANSFORMERS_HOME` when set, else the Hub cache.
    """
    path = Path(model_name)
    if path.is_dir():
        return _ResolvedModel(str(path), True)
    if path.is_absolute():
        raise FileNotFoundError('Supply the external model directory')
    return _hub_model(model_name, local_files_only)


def _hub_model(model_name: str, local_files_only: bool) -> _ResolvedModel:
    snapshot_download: _SnapshotDownload = cast(
        '_SnapshotDownload', _embedding_export('huggingface_hub', 'snapshot_download')
    )
    # A load by name downloads into SENTENCE_TRANSFORMERS_HOME, else the Hub cache (None); the
    # lookup must name the same folder or it finds another snapshot, or none. The library reads
    # that variable itself, so the load needs no argument.
    cache_dir = os.environ.get('SENTENCE_TRANSFORMERS_HOME')
    try:
        return _ResolvedModel(snapshot_download(model_name, local_files_only=True, cache_dir=cache_dir), False)
    except FileNotFoundError:
        if local_files_only:
            raise
    _ = _sentence_transformer()(model_name)  # downloads; the object is discarded
    return _ResolvedModel(snapshot_download(model_name, local_files_only=True, cache_dir=cache_dir), False)


def _loaded_revision(model_name: str, resolved: _ResolvedModel) -> str:
    """Identify what was loaded: a directory by its hash, a Hub snapshot by its commit."""
    if resolved.is_directory:
        return model_directory_revision(Path(resolved.path))
    commit = Path(resolved.path).name
    if not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise IndexCompatibilityError(
            f'The cached snapshot of model {model_name} is not a commit folder; refresh the model cache from the Hub.'
        )
    return commit


def model_directory_revision(path: Path) -> str:
    """Identify a model directory by its content: `sha256:` plus a hash of sorted file lines.

    Each line is `<relative POSIX path>\\0<file SHA-256 hex>\\n`. A file link counts as its
    target's content under the link's own path, because Hub snapshot folders hold links into
    `blobs/`. Location, modification time and ordering on disk do not count; a changed byte, a
    rename or an added file does. Anything that cannot be hashed as a file is refused by path.
    """
    lines = sorted(f'{relative}\0{_file_hash(file, relative)}\n' for relative, file in _model_files(path))
    return 'sha256:' + hashlib.sha256(''.join(lines).encode()).hexdigest()


def _model_files(root: Path) -> Iterable[tuple[str, Path]]:
    for current, directories, names in os.walk(root, onerror=_unlistable(root)):
        here = Path(current)
        if not any((directories, names)):
            raise IndexCompatibilityError(f'Model directory {_relative(here, root)} is empty')
        for name in directories:
            _require_real_directory(here / name, root)
        for name in names:
            yield _relative(here / name, root), _require_file(here / name, root)


def _unlistable(root: Path) -> Callable[[OSError], None]:
    """os.walk skips a directory it cannot list unless told otherwise; hashing must not."""

    def refuse(error: OSError) -> None:
        filename = cast('object', error.filename)
        raise IndexCompatibilityError(
            f'Model directory entry {_relative(Path(str(filename)), root)} cannot be listed'
        ) from error

    return refuse


def _require_real_directory(path: Path, root: Path) -> None:
    if path.is_symlink():
        raise IndexCompatibilityError(f'Model directory entry {_relative(path, root)} is a directory link')


def _require_file(path: Path, root: Path) -> Path:
    if not path.is_file():
        raise IndexCompatibilityError(f'Model directory entry {_relative(path, root)} is not a regular file')
    return path


def _relative(path: Path, root: Path) -> str:
    return '.' if path == root else path.relative_to(root).as_posix()


def _file_hash(path: Path, relative: str) -> str:
    digest = hashlib.sha256()
    try:
        with path.open('rb') as stream:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
    except OSError as error:
        raise IndexCompatibilityError(f'Model directory entry {relative} cannot be read: {error.strerror}') from error
    return digest.hexdigest()


def normalize_embedding_settings(provider: str, model: str) -> tuple[str, str]:
    """Return the normalized provider and model, or raise if they do not go together."""

    normalized_provider = provider.strip().lower()
    normalized_model = model.strip()
    if normalized_provider == 'hashing':
        if normalized_model not in {'hashing', 'hashing-128'}:
            raise ValueError("NCI_SIP_EMBEDDING_MODEL must be 'hashing' when NCI_SIP_EMBEDDING_PROVIDER is 'hashing'")
    elif normalized_provider == 'sentence-transformers':
        if normalized_model in {'', 'hashing'}:
            raise ValueError(
                "NCI_SIP_EMBEDDING_MODEL must name a model when NCI_SIP_EMBEDDING_PROVIDER is 'sentence-transformers'"
            )
    else:
        raise ValueError(f"NCI_SIP_EMBEDDING_PROVIDER must be 'hashing' or 'sentence-transformers', not {provider!r}")
    return normalized_provider, normalized_model


def create_embedding_provider(provider: str, model: str) -> EmbeddingProvider:
    provider, model = normalize_embedding_settings(provider, model)
    if provider == 'hashing':
        return HashingEmbeddingProvider()
    return SentenceTransformersProvider(model)
