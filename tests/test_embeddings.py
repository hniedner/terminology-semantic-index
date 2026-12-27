"""The packaged hashing model, and how the vector of any model is packed for a store."""

from __future__ import annotations

from array import array
from collections.abc import Sequence
import struct
from typing import cast

import numpy as np
import pytest

from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.vectors import is_alike
from terminology_semantic_index.vectors import vector_bytes


def array_row(values: Sequence[float]) -> Sequence[float]:
    return cast('Sequence[float]', cast('object', np.array(values, dtype='>f8')))


def test_the_hashing_model_states_its_identity_and_gives_the_same_vectors_as_before() -> None:
    model = HashingEmbeddingProvider(2)

    blank, alpha, repeated = model.embed(['', 'Alpha alpha', 'alpha alpha delta'])

    assert (model.name, model.model, model.revision) == ('hashing', 'hashing-2', 'hashing-v1')
    assert vector_bytes(blank) == struct.pack('<ff', 0.0, 0.0)
    assert vector_bytes(alpha) == struct.pack('<ff', 0.0, 1.0)
    # A repeated word counts each time: two in one bucket against one in the other.
    assert vector_bytes(repeated) == struct.pack('<ff', -(5**-0.5), 2 * 5**-0.5)


def test_the_hashing_model_refuses_zero_dimensions_and_takes_one() -> None:
    with pytest.raises(ValueError, match=r'^Hashing embedding dimensions must be at least 1$'):
        _ = HashingEmbeddingProvider(0)

    [vector] = HashingEmbeddingProvider(1).embed(['alpha'])
    assert len(vector) == 1


@pytest.mark.parametrize(
    'vector',
    [array_row([0.25, -0.5, 0.1, -0.0]), array('f', [0.25, -0.5, 0.1, -0.0]), (0.25, -0.5, 0.1, -0.0)],
    ids=['numpy-big-endian-float64', 'standard-library-array', 'tuple'],
)
def test_a_vector_of_any_kind_is_packed_as_little_endian_float32(vector: Sequence[float]) -> None:
    assert vector_bytes(vector) == struct.pack('<ffff', 0.25, -0.5, 0.1, -0.0)


@pytest.mark.filterwarnings('error')  # the refusal is the only report: NumPy must not warn as well
@pytest.mark.parametrize(
    ('value', 'message'),
    [
        (float('nan'), 'An embedding contains non-finite values'),
        (float('inf'), 'An embedding contains non-finite values'),
        (1e300, 'An embedding value cannot be stored as float32'),
        (1.1e15, 'The length of an embedding must be 0 or from 1e-15 to 1e+15'),
        (-1.1e15, 'The length of an embedding must be 0 or from 1e-15 to 1e+15'),
        (1e-50, 'The length of an embedding must be 0 or from 1e-15 to 1e+15'),
        (0.9e-15, 'The length of an embedding must be 0 or from 1e-15 to 1e+15'),
    ],
    ids=['nan', 'inf', 'too-large', 'too-long', 'too-long-below-0', 'zero-as-float32', 'too-short'],
)
@pytest.mark.parametrize('kind', [list, array_row], ids=['list', 'numpy'])
def test_a_value_that_no_store_can_compare_is_refused(kind: type[list[float]], value: float, message: str) -> None:
    with pytest.raises(IndexCompatibilityError) as refused:
        _ = vector_bytes(kind([value]))

    assert str(refused.value) == message


@pytest.mark.parametrize('value', [0.0, 1e-15, 1e15])
@pytest.mark.parametrize('kind', [list, array_row], ids=['list', 'numpy'])
def test_the_longest_and_the_shortest_vector_are_accepted(kind: type[list[float]], value: float) -> None:
    assert vector_bytes(kind([0.0, value])) == struct.pack('<ff', 0.0, value)


def test_a_vector_of_the_most_numbers_is_accepted() -> None:
    assert len(vector_bytes([1.0] * 65_536)) == 4 * 65_536


@pytest.mark.parametrize('length', [1e-15, 1e15])
@pytest.mark.parametrize('shape', [(0.6, 0.8), (0.8, 0.6), (1 / 3, 2 / 3, 2 / 3), (0.28, 0.96)], ids=str)
def test_a_vector_at_a_limit_is_accepted_and_its_rounded_copy_too(shape: tuple[float, ...], length: float) -> None:
    """The command checks a copy with 32 bits, whose length can be a little beyond the limit."""
    packed = vector_bytes([part * length for part in shape])

    assert vector_bytes(struct.unpack(f'<{len(shape)}f', packed)) == packed


def test_the_length_counts_and_not_each_number() -> None:
    with pytest.raises(IndexCompatibilityError, match='length of an embedding'):
        _ = vector_bytes([9e14, 9e14])
    assert vector_bytes([1.0, 1e-25]) == struct.pack('<ff', 1.0, 1e-25)


@pytest.mark.parametrize(
    ('one', 'other', 'alike'),
    [
        ([30.0, 0.0], [30.0, 0.1], True),
        ([30.0, 0.0], [30.0, 10.0], False),
        ([0.03, 0.0], [0.03, 0.01], False),
        ([1.0, 0.0], [1.0, 0.0, 0.0], False),
        ([0.0, 0.0], [0.0, 0.0], True),
        ([0.0, 0.0], [0.0, 1.0], False),
    ],
)
def test_vectors_of_any_length_are_alike_if_their_directions_are(
    one: list[float], other: list[float], alike: bool
) -> None:
    assert is_alike(vector_bytes(one), vector_bytes(other)) is alike
