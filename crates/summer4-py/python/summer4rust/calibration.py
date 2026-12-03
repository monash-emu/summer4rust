"""Likelihoods and ``BayesianModel`` (spec sections 2.5 and 6.4).

Priors and the numpyro model are Python; the model run, the likelihood and their gradient are
Rust (``Problem``). ``import summer4rust`` does not import JAX: ``log_likelihood`` and
``numpyro_model`` import ``summer4rust.jax`` (which turns on float64) when first used.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._native import TargetSet, normal_tolerance_sd

__all__ = ["BayesianModel", "NegativeBinomial", "NormalLikelihood", "Poisson"]

_FAILURE = -1e30


def _check_aggregate(aggregate: str) -> str:
    if aggregate not in ("mean", "sum"):
        raise ValueError(f"aggregate must be 'mean' or 'sum', got '{aggregate}'.")
    return aggregate


@dataclass(frozen=True)
class NormalLikelihood:
    """``Normal(prediction, sd)``. ``sd`` is a number, a prior (its name becomes
    ``Param(name)`` and a sample site) or a parameter-only expression."""

    sd: Any
    aggregate: str = "mean"
    kind = "normal"

    def __post_init__(self):
        _check_aggregate(self.aggregate)

    @property
    def scale(self):
        """The scale (``sd``)."""
        return self.sd

    @staticmethod
    def from_tolerance(data, tol_pct: float, aggregate: str = "mean") -> NormalLikelihood:
        """``sd = (tol_pct / 100) * mean(|data|) / 1.96``."""
        return NormalLikelihood(normal_tolerance_sd(data, tol_pct, aggregate), aggregate)


@dataclass(frozen=True)
class Poisson:
    """``Poisson(prediction)``."""

    aggregate: str = "mean"
    kind = "poisson"
    scale = None

    def __post_init__(self):
        _check_aggregate(self.aggregate)


@dataclass(frozen=True)
class NegativeBinomial:
    """``NegativeBinomial2(mean=prediction, concentration=dispersion)``."""

    dispersion: Any
    aggregate: str = "mean"
    kind = "negbin"

    def __post_init__(self):
        _check_aggregate(self.aggregate)

    @property
    def scale(self):
        """The scale (``dispersion``)."""
        return self.dispersion


def _is_prior(x) -> bool:
    return hasattr(x, "to_numpyro") and isinstance(getattr(x, "name", None), str)


def _get_path(tree: dict, path: tuple[str, ...]):
    node = tree
    for part in path:
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"Parameters have no field {path!r}.")
        node = node[part]
    return node


def _set_path(tree: dict, path: tuple[str, ...], value) -> None:
    node = tree
    for part in path[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = node[part] = {}
        node = nxt
    node[path[-1]] = value


class BayesianModel:
    """A model, priors and targets as a numpyro model backed by Rust.

    The log-likelihood is Rust's (``likelihood="rust"``, one callback per call). summer4's
    default, scoring the targets with numpyro distributions over Rust outputs
    (``likelihood="numpyro"``, decision D6), needs a reverse pass over the exported targets that
    ``summer4-outputs`` does not have yet; it raises ``NotImplementedError``.
    """

    def __init__(
        self,
        compiled,
        fixed_params,
        priors,
        targets,
        *,
        outputs=None,
        y0=None,
        run_kwargs=None,
        likelihood: str = "rust",
        preprocess=None,
    ):
        if preprocess is not None:
            raise TypeError(
                "BayesianModel(preprocess=...) is not supported by summer4rust: the model is "
                "compiled to Rust and runs without Python callbacks."
            )
        if likelihood == "numpyro":
            raise NotImplementedError(
                "likelihood='numpyro' needs Problem::vjp over the exported targets, which "
                "summer4-outputs does not provide yet; use likelihood='rust'."
            )
        if likelihood != "rust":
            raise ValueError(f"likelihood must be 'rust' or 'numpyro', got '{likelihood}'.")
        run_kwargs = dict(run_kwargs or {})
        if "save" in run_kwargs:
            raise ValueError(
                "run_kwargs must not contain 'save': BayesianModel plans the saves from the "
                "targets and outputs."
            )
        if not isinstance(targets, TargetSet):
            targets = TargetSet(targets)
        priors = list(priors)
        seen: set[str] = set()
        for p in priors:
            if p.name in seen:
                raise ValueError(f"Duplicate prior name '{p.name}'.")
            seen.add(p.name)
        sites = list(priors)
        for t in targets.targets:
            sc = getattr(t.likelihood, "scale", None) if t.likelihood is not None else None
            if sc is not None and _is_prior(sc) and sc.name not in seen:
                seen.add(sc.name)
                sites.append(sc)
        # Refuse hard conditions on parameters before any work (decision 0004).
        compiled.check_calibratable()

        self.compiled = compiled
        self.fixed_params = copy.deepcopy(dict(fixed_params or {}))
        self.priors = tuple(priors)
        self._sites = tuple(sites)
        self.targets = targets
        self.outputs = outputs
        self.likelihood = likelihood
        self.run_kwargs = run_kwargs
        paths: list[tuple[str, ...]] = [tuple(p) for p in compiled.param_names()]
        for s in sites:
            if (s.name,) not in paths:
                paths.append((s.name,))
        from ._native import build_problem

        self.problem = build_problem(
            compiled,
            targets,
            outputs=outputs,
            fixed=self.fixed_params,
            y0=y0,
            free=paths,
            export="loglik",
            **run_kwargs,
        )
        self._paths = [tuple(p) for p, _ in self.problem.param_paths()]
        self._fn = None

    # ---- names and parameters

    def prior_names(self) -> tuple[str, ...]:
        """The sample sites: priors, then prior-valued likelihood scales, unique by name."""
        return tuple(s.name for s in self._sites)

    def site_priors(self) -> tuple:
        """The priors of the sample sites, in order."""
        return self._sites

    def merge_params(self, draws) -> dict:
        """The fixed parameters overlaid with ``draws`` (a draw overrides a fixed value)."""
        params = copy.deepcopy(self.fixed_params)
        for name, value in dict(draws).items():
            _set_path(params, (name,), value)
        return params

    def check_params(self, params) -> None:
        """Raise ``KeyError`` for a parameter the model reads that ``params`` lacks."""
        missing = []
        for path in self._paths:
            try:
                _get_path(params, path)
            except KeyError:
                missing.append(path)
        if missing:
            raise KeyError(f"Parameters have no field {missing[0]!r}.")

    def _theta(self, params, xp):
        parts = []
        for path in self._paths:
            parts.append(xp.ravel(xp.asarray(_get_path(params, path))))
        return xp.concatenate(parts) if parts else xp.zeros((0,))

    # ---- JAX

    def _rust_fn(self):
        if self._fn is None:
            from .jax import rust_function

            self._fn = rust_function(self.problem)
        return self._fn

    def log_likelihood(self, draws, *, strict: bool = False):
        """The log-likelihood at ``draws`` (a traceable JAX scalar; gradients flow to draws)."""
        import jax.numpy as jnp

        f = self._rust_fn()
        params = self.merge_params(draws)
        if strict:
            self.check_params(params)
        values, ok = f(self._theta(params, jnp))
        ll = jnp.where(ok > 0.5, values[0], _FAILURE)
        return jnp.nan_to_num(ll, nan=_FAILURE, posinf=_FAILURE, neginf=_FAILURE)

    def numpyro_model(self):
        """A numpyro model: each site sampled from its prior, then ``factor`` of the likelihood."""
        import numpyro

        sites = self._sites

        def model():
            draws = {}
            for p in sites:
                draws[p.name] = numpyro.sample(p.name, p.to_numpyro())
            numpyro.factor("likelihood", self.log_likelihood(draws))

        return model

    # ---- native, no JAX

    def log_likelihood_and_grad(self, draws) -> tuple[float, dict[str, np.ndarray]]:
        """``(value, grads)`` computed natively (no JAX) with the failure rule: ``-1e30`` and
        exactly zero gradients when the solve fails. ``grads`` has one array per draw."""
        params = self.merge_params(draws)
        self.check_params(params)
        theta = np.ascontiguousarray(self._theta(params, np), dtype=np.float64)
        value, _status, grad = self.problem.log_likelihood_and_grad(theta)
        out: dict[str, np.ndarray] = {}
        at = 0
        for (path, shape) in self.problem.param_paths():
            n = int(np.prod(shape)) if len(shape) else 1
            if len(path) == 1 and path[0] in draws:
                out[path[0]] = np.asarray(grad[at : at + n]).reshape(shape)
            at += n
        return value, out
