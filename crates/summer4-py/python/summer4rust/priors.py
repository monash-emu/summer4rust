"""Priors (summer4's ``epi.priors``): plain Python objects with a ``name`` and a numpyro
distribution (``to_numpyro()``). numpyro is imported only when a distribution is built, so
``import summer4rust`` stays free of JAX (decision D6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "Beta",
    "Gamma",
    "LogNormal",
    "NormalPrior",
    "NumpyroPrior",
    "Prior",
    "TruncatedNormal",
    "Uniform",
]


class Prior:
    """Base class: a named parameter and its numpyro distribution."""

    name: str

    def to_numpyro(self) -> Any:  # pragma: no cover - interface
        """The numpyro distribution (built with ``validate_args=True``)."""
        raise NotImplementedError

    def _native(self) -> tuple:  # pragma: no cover - interface
        """Tuple form of this prior for the native NUTS binder (`docs/specs/native-nuts.md` §2.1)."""
        raise NotImplementedError


@dataclass(frozen=True)
class Uniform(Prior):
    """``Uniform(lo, hi)``."""

    name: str
    lo: float
    hi: float

    def to_numpyro(self):
        import numpyro.distributions as dist

        return dist.Uniform(self.lo, self.hi, validate_args=True)

    def _native(self) -> tuple:
        return ("uniform", self.lo, self.hi)


@dataclass(frozen=True)
class NormalPrior(Prior):
    """``Normal(loc, scale)``."""

    name: str
    loc: float
    scale: float

    def to_numpyro(self):
        import numpyro.distributions as dist

        return dist.Normal(self.loc, self.scale, validate_args=True)

    def _native(self) -> tuple:
        return ("normal", self.loc, self.scale)


@dataclass(frozen=True)
class LogNormal(Prior):
    """``LogNormal(loc, scale)`` (parameters of the underlying normal)."""

    name: str
    loc: float
    scale: float

    def to_numpyro(self):
        import numpyro.distributions as dist

        return dist.LogNormal(self.loc, self.scale, validate_args=True)

    def _native(self) -> tuple:
        return ("lognormal", self.loc, self.scale)


@dataclass(frozen=True)
class TruncatedNormal(Prior):
    """``TruncatedNormal(loc, scale, low, high)``."""

    name: str
    loc: float
    scale: float
    low: float | None = None
    high: float | None = None

    def to_numpyro(self):
        import numpyro.distributions as dist

        return dist.TruncatedNormal(
            loc=self.loc, scale=self.scale, low=self.low, high=self.high, validate_args=True
        )

    def _native(self) -> tuple:
        return ("truncnorm", self.loc, self.scale, self.low, self.high)


@dataclass(frozen=True)
class Beta(Prior):
    """``Beta(a, b)``."""

    name: str
    a: float
    b: float

    def to_numpyro(self):
        import numpyro.distributions as dist

        return dist.Beta(self.a, self.b, validate_args=True)

    def _native(self) -> tuple:
        return ("beta", self.a, self.b)


@dataclass(frozen=True)
class Gamma(Prior):
    """``Gamma(concentration, rate)``."""

    name: str
    concentration: float
    rate: float

    def to_numpyro(self):
        import numpyro.distributions as dist

        return dist.Gamma(self.concentration, self.rate, validate_args=True)

    def _native(self) -> tuple:
        return ("gamma", self.concentration, self.rate)


@dataclass(frozen=True)
class NumpyroPrior(Prior):
    """Any numpyro distribution, by name."""

    name: str
    dist: Any

    def to_numpyro(self):
        return self.dist

    def _native(self) -> tuple:
        raise NotImplementedError(
            "BayesianModel.sample supports Uniform, NormalPrior, LogNormal, "
            f"TruncatedNormal, Beta and Gamma priors; site '{self.name}' is a NumpyroPrior. "
            "Use numpyro NUTS with bm.numpyro_model() instead."
        )
