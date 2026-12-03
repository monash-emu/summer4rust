"""Epidemiological building blocks: force of infection and mixing (summer4's ``epi``)."""

from __future__ import annotations

from enum import StrEnum

from ._native import ForceOfInfection, MixingMatrix, Param

__all__ = [
    "FOIKind",
    "ForceOfInfection",
    "InfectiousnessNormalize",
    "MixingMatrix",
    "MixingNormalize",
    "Param",
]


class FOIKind(StrEnum):
    """Built-in force-of-infection shapes."""

    FREQUENCY = "frequency"
    DENSITY = "density"
    GENERALISED = "generalised"


class InfectiousnessNormalize(StrEnum):
    """How the weighted infectious pool is rescaled."""

    POPULATION = "population"
    MEAN = "mean"


class MixingNormalize(StrEnum):
    """Row normalisation of a mixing matrix."""

    ROWS = "rows"
    NONE = "none"
