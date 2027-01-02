"""Array inputs. Every model accepts numbers, lists, arrays and table columns, and broadcasts them together."""

from collections.abc import Sequence
from typing import Any, Protocol, TypeAlias

import numpy as np


class SupportsArray(Protocol):
    """Any object that NumPy can convert to an array, such as a pandas Series."""

    def __array__(self) -> np.ndarray[Any, np.dtype[Any]]:
        """Creates the array."""


# The type of every argument documented as float | np.ndarray: a number, list, array or pandas Series.
Numbers: TypeAlias = float | Sequence[float] | SupportsArray


def broadcast_floats(*values: Numbers) -> tuple[np.ndarray, ...]:
    """Converts numbers and arrays to float arrays of the same shape.

    Args:
        *values (float | np.ndarray): Numbers or arrays.

    Returns:
        tuple[np.ndarray, ...]: One array per input. They may share memory, so don't modify them.

    Example:
        >>> [array.tolist() for array in broadcast_floats(1, [2, 3])]
        [[1.0, 1.0], [2.0, 3.0]]
    """
    return tuple(np.broadcast_arrays(*(np.asarray(value, dtype=float) for value in values)))
