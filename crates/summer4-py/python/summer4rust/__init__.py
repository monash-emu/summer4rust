"""summer4rust: a summer4-like Python API backed by Rust (decision 0002).

The names are summer4's. Classes live in the native module ``summer4rust._native``; later cards
add rates, flows, models, outputs and calibration here.
"""

from __future__ import annotations

from ._native import (
    Absent,
    And,
    Dest,
    Everything,
    IsIn,
    Not,
    Nothing,
    Or,
    Present,
    Property,
    PropertyMap,
    Selector,
    Source,
    Stratification,
    Trait,
)

__all__ = [
    "Absent",
    "And",
    "Dest",
    "Everything",
    "IsIn",
    "Not",
    "Nothing",
    "Or",
    "Present",
    "Property",
    "PropertyMap",
    "Selector",
    "Source",
    "Stratification",
    "Trait",
]
