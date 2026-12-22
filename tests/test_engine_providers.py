"""Offline contracts for provider configuration, revision identity and vector storage."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
import struct
import sys
from types import ModuleType
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest

from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.embeddings import SentenceTransformersProvider
from terminology_semantic_index.embeddings import create_embedding_provider
from terminology_semantic_index.embeddings import model_directory_revision
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.storage import vector_bytes

if TYPE_CHECKING:
    from pathlib import Path


def _library(name: str, **exports: object) -> ModuleType:
    module = ModuleType(name)
    vars(module).update(exports)
    return module


def test_hashing_provider_identity_and_packed_vectors() -> None:
    provider = create_embedding_provider(' Hashing ', ' hashing-128 ')
    assert (provider.name, provider.model, provider.revision) == ('hashing', 'hashing-128', 'hashing-v1')
    [blank, alpha] = HashingEmbeddingProvider(2).embed(['', 'Alpha alpha'])
    assert vector_bytes(blank) == struct.pack('<ff', 0.0, 0.0)
    assert vector_bytes(alpha) == struct.pack('<ff', 0.0, 1.0)


def test_hashing_provider_refuses_zero_dimensions() -> None:
    with pytest.raises(ValueError, match='Hashing embedding dimensions must be at least 1'):
        HashingEmbeddingProvider(0)


@pytest.mark.parametrize(
    ('provider', 'model', 'message'),
    [
        ('hashing', 'model', "NCI_SIP_EMBEDDING_MODEL must be 'hashing' when NCI_SIP_EMBEDDING_PROVIDER is 'hashing'"),
        (
            'sentence-transformers',
            '',
            "NCI_SIP_EMBEDDING_MODEL must name a model when NCI_SIP_EMBEDDING_PROVIDER is 'sentence-transformers'",
        ),
        ('other', 'model', "NCI_SIP_EMBEDDING_PROVIDER must be 'hashing' or 'sentence-transformers', not 'other'"),
    ],
)
def test_invalid_provider_configuration_is_refused(provider: str, model: str, message: str) -> None:
    with pytest.raises(ValueError) as refused:
        create_embedding_provider(provider, model)
    assert str(refused.value) == message


@pytest.mark.parametrize('cached', [True, False])
def test_hub_provider_pins_the_snapshot_it_loads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cached: bool) -> None:
    model_id = 'org/model'
    first, refreshed = 'a' * 40, 'b' * 40
    home = str(tmp_path / 'cache')
    ref = first if cached else None
    monkeypatch.setenv('SENTENCE_TRANSFORMERS_HOME', home)

    def snapshot(model: str, /, *, local_files_only: bool, cache_dir: str | None) -> str:
        assert (model, local_files_only, cache_dir) == (model_id, True, home)
        if ref is None:
            raise FileNotFoundError('No cached snapshot')
        return f'{home}/snapshots/{ref}'

    def load(path: str, *, local_files_only: bool = False) -> _LocalModel:
        nonlocal ref
        if path == model_id:
            assert (local_files_only, cached, ref) == (False, False, None)
            ref = first
        else:
            assert (path, local_files_only) == (f'{home}/snapshots/{first}', True)
            ref = refreshed
        return _LocalModel()

    _install_model_libraries(monkeypatch, load, snapshot)
    provider = SentenceTransformersProvider(model_id, local_files_only=cached)
    assert (provider.name, provider.model, provider.revision) == ('sentence-transformers', model_id, first)


class _LocalModel:
    def encode(self, texts: list[str], *, normalize_embeddings: bool, show_progress_bar: bool) -> np.ndarray:
        assert (texts, normalize_embeddings, show_progress_bar) == (['example'], True, False)
        return np.array([[0.25, -0.5, 0.1, -0.0]], dtype=np.float64)


def _install_model_libraries(
    monkeypatch: pytest.MonkeyPatch, load: Callable[..., _LocalModel], snapshot: Callable[..., str]
) -> None:
    monkeypatch.setitem(
        sys.modules, 'sentence_transformers', _library('sentence_transformers', SentenceTransformer=load)
    )
    monkeypatch.setitem(sys.modules, 'huggingface_hub', _library('huggingface_hub', snapshot_download=snapshot))


@pytest.mark.parametrize(
    ('snapshot', 'exception', 'message'),
    [
        (None, FileNotFoundError, 'No cached snapshot'),
        (
            'main',
            IndexCompatibilityError,
            'The cached snapshot of model org/model is not a commit folder; refresh the model cache from the Hub.',
        ),
    ],
)
def test_offline_hub_rejects_missing_or_unpinned_snapshots(
    monkeypatch: pytest.MonkeyPatch, snapshot: str | None, exception: type[Exception], message: str
) -> None:
    def resolve(*_args: object, **_kwargs: object) -> str:
        if snapshot is None:
            raise FileNotFoundError('No cached snapshot')
        return f'/cache/snapshots/{snapshot}'

    def load(path: str, *, local_files_only: bool = False) -> _LocalModel:
        assert (path, local_files_only) == ('/cache/snapshots/main', True)
        return _LocalModel()

    _install_model_libraries(monkeypatch, load, resolve)
    with pytest.raises(exception) as refused:
        SentenceTransformersProvider('org/model', local_files_only=True)
    assert str(refused.value) == message


@pytest.fixture
def local_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    model_path = tmp_path / ('f' * 40)
    model_path.mkdir()
    (model_path / 'model.json').write_text('{}', encoding='utf-8')

    def load(path: str, *, local_files_only: bool = False) -> _LocalModel:
        assert (path, local_files_only) == (str(model_path), True)
        return _LocalModel()

    monkeypatch.setitem(
        sys.modules, 'sentence_transformers', _library('sentence_transformers', SentenceTransformer=load)
    )
    return model_path


def test_local_model_reports_its_content_revision(local_model: Path) -> None:
    provider = create_embedding_provider('Sentence-Transformers', str(local_model))
    assert provider.model == str(local_model)
    assert provider.revision == 'sha256:59868cf6f812531905a8c326849dca15becfdfba34c67fc98f802974c7103455'


def test_model_returns_little_endian_float32_rows(local_model: Path) -> None:
    provider = SentenceTransformersProvider(str(local_model), local_files_only=True)
    [encoded] = provider.embed(['example'])
    assert isinstance(encoded, np.ndarray)
    assert encoded.dtype.str == '<f4'
    assert vector_bytes(encoded) == struct.pack('<ffff', 0.25, -0.5, 0.1, -0.0)


def test_missing_model_dependency_reports_the_embeddings_extra(tmp_path: Path) -> None:
    with patch.dict(sys.modules, {'sentence_transformers': None}), pytest.raises(RuntimeError) as refused:
        SentenceTransformersProvider(str(tmp_path), local_files_only=True)
    assert str(refused.value) == (
        "The sentence-transformers provider needs the 'embeddings' extra "
        '(uv sync --extra embeddings). Import failed: import of sentence_transformers halted; None in sys.modules'
    )


def test_missing_model_export_reports_the_unusable_embeddings_extra(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, 'sentence_transformers', _library('sentence_transformers'))
    with pytest.raises(RuntimeError) as refused:
        SentenceTransformersProvider(str(tmp_path), local_files_only=True)
    assert str(refused.value) == (
        "The sentence-transformers provider needs the 'embeddings' extra "
        "(uv sync --extra embeddings). Import failed: cannot import name 'SentenceTransformer' "
        "from 'sentence_transformers' (unknown location)"
    )


def test_missing_absolute_model_path_requires_an_external_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match='Supply the external model directory'):
        SentenceTransformersProvider(str(tmp_path / 'not-a-model'))


def test_model_revision_refuses_unhashable_entries(tmp_path: Path) -> None:
    with pytest.raises(IndexCompatibilityError, match=r'Model directory \. is empty'):
        model_directory_revision(tmp_path)
    directory = tmp_path / 'nested'
    directory.mkdir()
    (tmp_path / 'directory-link').symlink_to(directory, target_is_directory=True)
    with pytest.raises(IndexCompatibilityError, match='Model directory entry directory-link is a directory link'):
        model_directory_revision(tmp_path)


@pytest.mark.parametrize(
    ('value', 'message'),
    [
        (float('nan'), 'An embedding contains non-finite values'),
        (float('inf'), 'An embedding contains non-finite values'),
        (1e300, 'An embedding value cannot be stored as float32'),
    ],
)
def test_unstorable_list_and_array_embeddings_are_refused(value: float, message: str) -> None:
    array = cast('Sequence[float]', cast('object', np.array([value], dtype=np.float64)))
    for vector in ([value], array):
        with pytest.raises(IndexCompatibilityError) as refused:
            vector_bytes(vector)
        assert str(refused.value) == message
