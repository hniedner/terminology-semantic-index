"""How a vector of any provider is packed for a store."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from collections.abc import Set
from importlib import import_module
from itertools import islice
import math
from numbers import Complex
from numbers import Real
import struct
from typing import TYPE_CHECKING
from typing import Protocol
from typing import cast
from typing import runtime_checkable

from .errors import IndexCompatibilityError

if TYPE_CHECKING:
    from numpy import errstate

__all__ = ['LONGEST', 'is_alike', 'vector_bytes']


@runtime_checkable
class _ArrayRow(Protocol):
    def astype(self, _dtype: str, /) -> _ArrayRow: ...
    def tobytes(self) -> bytes: ...
    def tolist(self) -> list[float | None]: ...


class _FiniteMask(Protocol):
    def all(self) -> bool: ...


# Far more than a model gives and than a server stores.
_MOST_NUMBERS = 65_536
# Stores multiply in float32. Beyond these lengths a square or a product can become 0 or infinite there, and then the
# order of the results is wrong without an error.
_SHORTEST, LONGEST = 1e-15, 1e15
# The cosine of two vectors that a model gives for one text.
_ALIKE = 0.99
_NORM_ROUNDING = 1e-2
# More than the rounding to 32 bits can change a length.
_ROUNDING = 1e-6
# The kinds of a NumPy array that would become numbers in silence: complex numbers, dates and spans of time.
_NO_NUMBERS = ('c', 'M', 'm')
_NO_ROW = 'An embedding is not a row of numbers, such as one that is a list of vectors'


def vector_bytes(vector: Sequence[float]) -> bytes:
    """Round all providers consistently to the stored little-endian float32 format."""
    if _holds_no_numbers(vector):
        raise IndexCompatibilityError(_NO_ROW)
    if isinstance(vector, _ArrayRow):  # a NumPy row, not just a byte-exporting sequence
        return _array_bytes(vector)
    try:
        values = iter(vector.tolist() if isinstance(vector, memoryview) else vector)
    except (TypeError, NotImplementedError):  # the second one of a view with a format that Python cannot read
        raise IndexCompatibilityError(_NO_ROW) from None
    # Apart, because an error of the provider in here is not ours. One more than allowed, as it could have no end.
    return _list_bytes(list(islice(values, _MOST_NUMBERS + 1)))


def is_alike(one: bytes, other: bytes, *, compare_norms: bool = False) -> bool:
    """Whether the directions agree, and, for dot products, the lengths agree apart from batch rounding."""
    if len(one) != len(other):
        return False
    ours, theirs = _numbers(one), _numbers(other)
    left, right = math.hypot(*ours), math.hypot(*theirs)
    if compare_norms and not math.isclose(left, right, rel_tol=_NORM_ROUNDING):
        return False
    lengths = left * right
    return math.sumprod(ours, theirs) > _ALIKE * lengths if lengths else ours == theirs


def _numbers(packed: bytes) -> tuple[float, ...]:
    """The numbers of a stored vector."""
    return cast('tuple[float, ...]', struct.unpack(f'<{len(packed) // 4}f', packed))


def _holds_no_numbers(vector: Sequence[float]) -> bool:
    """Whether it is an array of any library with a list of vectors, or something else that would pass in silence."""
    kind = getattr(getattr(vector, 'dtype', None), 'kind', '')
    return getattr(vector, 'ndim', 1) != 1 or kind in _NO_NUMBERS or _is_no_row(vector)


def _is_no_row(vector: object) -> bool:
    """Bytes, also a view of them; a dictionary, which would give its keys; and a set, which has an order of its own."""
    is_view = isinstance(vector, memoryview) and vector.itemsize == 1
    return is_view or isinstance(vector, bytes | bytearray | Mapping | Set)


def _require_real(vector: Sequence[float]) -> None:
    """Refuse complex numbers, because those of NumPy would lose a part in silence, and its spans of time."""
    if any(
        (issubclass(kind, Complex) and not issubclass(kind, Real)) or kind.__name__ == 'timedelta64'
        for kind in set(map(type, vector))
    ):
        raise IndexCompatibilityError(_NO_ROW)


def _require_length(given: Sequence[float], packed: bytes) -> None:
    """The length of the rounded numbers, so that a copy with 32 bits passes if the vector did."""
    if len(given) > _MOST_NUMBERS:
        raise IndexCompatibilityError(f'An embedding can have at most {_MOST_NUMBERS} numbers')
    length = math.hypot(*cast('tuple[float, ...]', struct.unpack(f'<{len(given)}f', packed)))
    # Small numbers can all become 0, and then the vector is too short and not one of zeros.
    if any(given) and not _SHORTEST * (1 - _ROUNDING) <= length <= LONGEST * (1 + _ROUNDING):
        raise IndexCompatibilityError(f'The length of an embedding must be 0 or from {_SHORTEST:g} to {LONGEST:g}')


def _list_bytes(vector: Sequence[float]) -> bytes:
    _require_real(vector)
    try:
        if not all(math.isfinite(value) for value in vector):
            raise IndexCompatibilityError('An embedding contains non-finite values')
        packed = struct.pack(f'<{len(vector)}f', *vector)
    except (TypeError, ValueError):  # a value that is no number, also a row of another library
        raise IndexCompatibilityError(_NO_ROW) from None
    except (OverflowError, struct.error):
        raise IndexCompatibilityError('An embedding value cannot be stored as float32') from None
    _require_length(vector, packed)
    return packed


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
    given, packed = vector.tolist(), rounded.tobytes()
    if None in given:  # a masked number
        raise IndexCompatibilityError(_NO_ROW)
    _require_length(cast('list[float]', given), packed)
    return packed
