"""Time-varying functions of a rate expression (summer4's ``timevarying`` module).

Each takes an argument (usually ``Time()``), breakpoints and values; breakpoints and values may
be numbers or rate expressions, so knot times and heights can be calibrated.
"""

from __future__ import annotations

from collections.abc import Sequence

from ._native import Expr, tv_gaussian_pulse, tv_linear, tv_sigmoidal, tv_step

__all__ = ["gaussian_pulse", "linear", "piecewise", "sigmoidal", "step"]


def linear(arg: object, breakpoints: Sequence[object], values: Sequence[object]) -> Expr:
    """Linear interpolation of ``values`` at ``breakpoints``, clamped outside the knots."""
    return tv_linear(arg, breakpoints, values)


def sigmoidal(
    arg: object,
    breakpoints: Sequence[object],
    values: Sequence[object],
    *,
    sharpness: float = 1.0,
) -> Expr:
    """Piecewise sigmoidal blend between neighbouring knots."""
    return tv_sigmoidal(arg, breakpoints, values, float(sharpness))


def step(arg: object, breakpoints: Sequence[object], values: Sequence[object]) -> Expr:
    """Right-continuous piecewise-constant function; ``len(values) == len(breakpoints) + 1``."""
    return tv_step(arg, breakpoints, values)


def piecewise(arg: object, breakpoints: Sequence[object], values: Sequence[object]) -> Expr:
    """Alias of :func:`step` (summer2's ``get_piecewise_function``)."""
    return tv_step(arg, breakpoints, values)


def gaussian_pulse(arg: object, centre: object, width: object, height: object) -> Expr:
    """``height * exp(-0.5 * ((arg - centre) / width) ** 2)``."""
    return tv_gaussian_pulse(arg, centre, width, height)
