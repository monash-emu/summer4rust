"""Epidemiological building blocks: force of infection and mixing (summer4's ``epi``)."""

from __future__ import annotations

from enum import StrEnum

from ._native import ForceOfInfection, MixingMatrix, Param, Target, TargetSet
from .calibration import (
    BayesianModel,
    NegativeBinomial,
    NormalLikelihood,
    Poisson,
)
from .priors import (
    Beta,
    Gamma,
    LogNormal,
    NormalPrior,
    NumpyroPrior,
    TruncatedNormal,
    Uniform,
)

__all__ = [
    "BayesianModel",
    "Beta",
    "FOIKind",
    "ForceOfInfection",
    "Gamma",
    "InfectiousnessNormalize",
    "LogNormal",
    "MixingMatrix",
    "MixingNormalize",
    "NegativeBinomial",
    "NormalLikelihood",
    "NormalPrior",
    "NumpyroPrior",
    "Param",
    "Poisson",
    "Target",
    "TargetSet",
    "TruncatedNormal",
    "Uniform",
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
