"""Validation of values at the public boundary."""

import math
import operator

from .errors import ModelError


def number(value, name):
    """A finite float. Ranges (E > 0, ...) are checked by the solver."""
    try:
        if isinstance(value, (str, bytes, bool)):
            raise TypeError
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ModelError(f"{name} must be a number, got {value!r}") from None
    if not math.isfinite(result):
        raise ModelError(f"{name} must be finite, got {result!r}")
    return result


def index(value, count, name):
    """A 0-based index below `count`."""
    try:
        if isinstance(value, bool):
            raise TypeError
        result = operator.index(value)
    except TypeError:
        raise ModelError(f"{name} index must be an integer, got {value!r}") from None
    if not 0 <= result < count:
        raise ModelError(f"{name} index {result} is out of range 0..{count - 1}")
    return result
