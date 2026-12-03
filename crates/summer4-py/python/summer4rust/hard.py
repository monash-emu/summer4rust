"""Hard conditions (decision 0004): exact 0/1 comparisons, spelled out.

Smooth conditions are the default (``x.gt(at, width)``); a hard comparison is a step function
whose gradient with respect to its threshold is zero, so a model that uses one on a parameter is
refused for calibration unless ``CompiledModel.allow_hard_conditions()`` is called.
"""

from __future__ import annotations

from ._native import Cond, hard_ge, hard_gt, hard_le, hard_lt
from ._native import where_ as where_

__all__ = ["Cond", "ge", "gt", "le", "lt", "where_"]


def gt(a: object, b: object) -> Cond:
    """The hard condition ``a > b``."""
    return hard_gt(a, b)


def ge(a: object, b: object) -> Cond:
    """The hard condition ``a >= b``."""
    return hard_ge(a, b)


def lt(a: object, b: object) -> Cond:
    """The hard condition ``a < b``."""
    return hard_lt(a, b)


def le(a: object, b: object) -> Cond:
    """The hard condition ``a <= b``."""
    return hard_le(a, b)
