"""How a vector of any provider is packed for a store."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from importlib import import_module
import math
import struct
from typing import TYPE_CHECKING
from typing import Protocol
from typing import cast
from typing import runtime_checkable

from .errors import IndexCompatibilityError

if TYPE_CHECKING:
    from numpy import errstate

__all__ = ['vector_bytes', 'width_of']


@runtime_checkable
class _ArrayRow(Protocol):
    def astype(self, _dtype: str, /) -> _ArrayRow: ...
    def tobytes(self) -> bytes: ...


class _FiniteMask(Protocol):
    def all(self) -> bool: ...


_NO_ROW = 'An embedding is not a row of numbers, such as one that is a list of vectors'


def width_of(vector: Sequence[float]) -> int:
    """How many numbers a provider gave for one text."""
    try:
        return len(vector)
    except TypeError:
        raise IndexCompatibilityError(_NO_ROW) from None


def vector_bytes(vector: Sequence[float]) -> bytes:
    """Round all providers consistently to the stored little-endian float32 format."""
    if getattr(vector, 'ndim', 1) != 1:  # an array of any library that holds a list of vectors
        raise IndexCompatibilityError(_NO_ROW)
    if isinstance(vector, _ArrayRow):  # a NumPy row, not just a byte-exporting sequence
        return _array_bytes(vector)
    try:
        values = iter(vector)
    except TypeError:
        raise IndexCompatibilityError(_NO_ROW) from None
    return _list_bytes(list(values))  # apart, because an error of the provider in here is not ours


def _list_bytes(vector: Sequence[float]) -> bytes:
    try:
        if not all(math.isfinite(value) for value in vector):
            raise IndexCompatibilityError('An embedding contains non-finite values')
        return struct.pack(f'<{len(vector)}f', *vector)
    except (TypeError, ValueError):  # a value that is no number, also a row of another library
        raise IndexCompatibilityError(_NO_ROW) from None
    except (OverflowError, struct.error):
        raise IndexCompatibilityError('An embedding value cannot be stored as float32') from None


def _array_bytes(vector: _ArrayRow) -> bytes:
    np = import_module('numpy')  # an array exists only where NumPy is installed
    isfinite: Callable[[_ArrayRow], _FiniteMask] = cast('Callable[[_ArrayRow], _FiniteMask]', np.isfinite)
    suppress_overflow = cast('type[errstate]', np.errstate)
    try:
        finite = isfinite(vector).all()
    except TypeError:  # an array of texts or objects
        raise IndexCompatibilityError(_NO_ROW) from None
    if not finite:
        raise IndexCompatibilityError('An embedding contains non-finite values')
    with suppress_overflow(over='ignore'):
        rounded = vector.astype('<f4')
    if not isfinite(rounded).all():
        raise IndexCompatibilityError('An embedding value cannot be stored as float32')
    return rounded.tobytes()
