"""NumPy, which only the extra ``index`` installs: loaded when a search by vector needs it."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from .errors import IndexCapabilityError

if TYPE_CHECKING:
    import numpy as np

    type Array[Scalar: np.generic] = np.ndarray[tuple[int], np.dtype[Scalar]]

__all__ = ['load_numpy']

# Use the real NumPy stubs while loading the optional module only for vector scoring.
if TYPE_CHECKING:

    def load_numpy():
        return np

else:

    def load_numpy():
        try:
            return import_module('numpy')
        except ImportError:
            raise IndexCapabilityError(
                "Exact indexed search needs NumPy. Install the 'index' extra and retry.",
                capability='semantic/hybrid index scoring',
            ) from None
