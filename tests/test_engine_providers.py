"""Offline contracts for the hashing provider and vector storage."""

from array import array
from collections.abc import Sequence
import struct
from typing import cast

import numpy as np
import pytest

from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.storage import vector_bytes


def test_hashing_provider_identity_and_packed_vectors() -> None:
    provider = HashingEmbeddingProvider(2)
    assert (provider.name, provider.model, provider.revision) == ('hashing', 'hashing-2', 'hashing-v1')
    [blank, alpha] = provider.embed(['', 'Alpha alpha'])
    assert vector_bytes(blank) == struct.pack('<ff', 0.0, 0.0)
    assert vector_bytes(alpha) == struct.pack('<ff', 0.0, 1.0)


def test_hashing_provider_refuses_zero_dimensions() -> None:
    with pytest.raises(ValueError, match='Hashing embedding dimensions must be at least 1'):
        HashingEmbeddingProvider(0)


def array_row(values: Sequence[float]) -> Sequence[float]:
    return cast('Sequence[float]', cast('object', np.array(values, dtype='>f8')))


def test_caller_array_is_stored_as_little_endian_float32() -> None:
    assert vector_bytes(array_row([0.25, -0.5, 0.1, -0.0])) == struct.pack('<ffff', 0.25, -0.5, 0.1, -0.0)


def test_standard_library_array_is_stored_as_a_numeric_sequence() -> None:
    vector = array('f', [0.25, -0.5, -0.0])
    assert vector_bytes(vector) == struct.pack('<fff', 0.25, -0.5, -0.0)


@pytest.mark.parametrize(
    ('value', 'message'),
    [
        (float('nan'), 'An embedding contains non-finite values'),
        (float('inf'), 'An embedding contains non-finite values'),
        (1e300, 'An embedding value cannot be stored as float32'),
    ],
)
def test_unstorable_list_and_array_embeddings_are_refused(value: float, message: str) -> None:
    for vector in ([value], array_row([value])):
        with pytest.raises(IndexCompatibilityError) as refused:
            vector_bytes(vector)
        assert str(refused.value) == message
