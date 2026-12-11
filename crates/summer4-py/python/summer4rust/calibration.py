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
        raise ValueError(f"Unknown likelihood aggregate '{aggregate}'. Known: 'mean', 'sum'.")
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

    ``likelihood`` picks who scores the targets (open decision D16):

    * ``"rust"`` (the default for now): Rust computes the log-likelihood and its gradient in one
      solve; the JAX bridge has one callback per call.
    * ``"numpyro"`` (summer4's own idiom, decision D6): Rust exports the aligned target
      predictions (and the resolved scales) and numpyro's ``Normal``, ``Poisson`` and
      ``NegativeBinomial2`` score them, with summer4's aggregation. Gradients flow through numpyro
      into Rust's VJP over the exported vector. Use it when a likelihood must stay in JAX.

    ``run_kwargs`` are passed to ``build_problem`` (as ``CompiledModel.run``'s keywords). That
    includes summer4rust's ``jumps="auto"`` (the default) or ``"off"``: with ``"auto"`` the
    adaptive solver is told where time interpolators and hard time switches have kinks (decision
    D14); ``run_kwargs={"jumps": "off"}`` takes the step sequence summer4 takes. It also includes
    ``observation="exact"`` (the default) or ``"trapezoid"``, passed through to
    ``CompiledModel.run`` / ``build_problem``.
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
        if likelihood not in ("rust", "numpyro"):
            raise ValueError(f"likelihood must be 'rust' or 'numpyro', got '{likelihood}'.")
        run_kwargs = dict(run_kwargs or {})
        if "save" in run_kwargs:
            raise ValueError(
                "run_kwargs must not include save=; BayesianModel builds the save plan from "
                "targets and outputs."
            )
        if not isinstance(targets, TargetSet):
            targets = TargetSet(targets)
        seen: dict[str, Any] = {}
        given, priors = list(priors), []
        for p in given:
            if p.name in seen:
                if seen[p.name] != p:
                    raise ValueError(f"Duplicate prior name '{p.name}'.")
                continue  # the same prior given twice is one site, as in summer4
            seen[p.name] = p
            priors.append(p)
        sites = list(priors)
        for t in targets.targets:
            sc = getattr(t.likelihood, "scale", None) if t.likelihood is not None else None
            if sc is not None and _is_prior(sc) and sc.name not in seen:
                seen[sc.name] = sc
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
        # Every prior site is a candidate free parameter: the model reads some, the outputs
        # (`Param("rho")` in an `OutputSet`) and prior-valued likelihood scales read others. A
        # prior nothing reads is an unused sample site, as in summer4: the builder drops it.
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
            drop_unused_free=True,
            export="loglik" if likelihood == "rust" else "targets",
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

        for t in self.targets.targets:
            if t.likelihood is None:
                raise ValueError(
                    f"Target '{t.key}' has no likelihood; set Target(..., likelihood=...) before "
                    "log_likelihood."
                )
        f = self._rust_fn()
        params = self.merge_params(draws)
        if strict:
            missing = [n for n in self.prior_names() if n not in dict(draws)]
            if missing:
                raise ValueError(f"missing prior sites: {missing}")
            self.check_params(params)
        values, ok = f(self._theta(params, jnp))
        ll = values[0] if self.likelihood == "rust" else self._score(values)
        ll = jnp.where(ok > 0.5, ll, _FAILURE)
        return jnp.nan_to_num(ll, nan=_FAILURE, posinf=_FAILURE, neginf=_FAILURE)

    def _score(self, values):
        """Sum over targets of the aggregated numpyro log density of the exported predictions
        (``values``: per target its predictions, then its scale if the likelihood has one)."""
        import jax.numpy as jnp
        import numpyro.distributions as dist

        total = 0.0
        at = 0
        for t in self.targets.targets:
            lk = t.likelihood
            if lk is None:
                raise ValueError(
                    f"Target '{t.key}' has no likelihood; set Target(..., likelihood=...) before "
                    "log_likelihood."
                )
            n = len(t.times)
            pred = values[at : at + n]
            at += n
            obs = jnp.asarray(t.values)
            if lk.kind == "poisson":
                d = dist.Poisson(pred)
            else:
                scale = values[at]
                at += 1
                if lk.kind == "normal":
                    d = dist.Normal(pred, scale)
                else:
                    d = dist.NegativeBinomial2(pred, scale)
            lp = d.log_prob(obs)
            total = total + (jnp.mean(lp) if lk.aggregate == "mean" else jnp.sum(lp))
        return total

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

    def sample(
        self,
        *,
        num_warmup: int = 1000,
        num_samples: int = 1000,
        num_chains: int = 4,
        seed: int = 0,
        max_tree_depth: int = 10,
        min_tree_depth: int = 0,
        target_accept_prob: float = 0.8,
        mass: str = "low_rank",
        init: str = "median",
        low_rank_gamma: float = 1e-5,
        low_rank_eigval_cutoff: float = 2.0,
    ):
        """Draw from the posterior with native NUTS (no JAX, no numpyro).

        Requires ``likelihood="rust"``. Keyword names follow numpyro's ``MCMC`` /
        ``NUTS``. ``mass`` is ``"low_rank"`` or ``"diag"``; ``init`` is ``"median"``
        (numpyro ``init_to_median``) or ``"uniform"`` (``init_to_uniform``).
        ``min_tree_depth`` (default 0, ``<= max_tree_depth``) forbids early stops before
        that tree depth. ``low_rank_gamma`` (> 0, default 1e-5) and ``low_rank_eigval_cutoff`` (>= 1,
        default 2.0) tune the low-rank mass matrix and are used only with
        ``mass="low_rank"``: only eigen-directions with eigenvalue above the cutoff or
        below its reciprocal get a low-rank correction, so a cutoff near 1 approaches a
        dense mass. ``seed`` is a non-negative integer below ``2**64``. Raises ``ValueError`` for
        out-of-range arguments or ``likelihood != "rust"``, and ``NotImplementedError`` if a
        site's prior is a ``NumpyroPrior`` (use numpyro NUTS with ``bm.numpyro_model()``).
        """
        _checks = (
            ("num_warmup", num_warmup >= 0),
            ("num_samples", num_samples >= 1),
            ("num_chains", num_chains >= 1),
            ("max_tree_depth", max_tree_depth >= 1),
            (
                "min_tree_depth",
                isinstance(min_tree_depth, (int, np.integer))
                and not isinstance(min_tree_depth, bool)
                and 0 <= min_tree_depth <= max_tree_depth,
            ),
            ("target_accept_prob", 0.0 < target_accept_prob < 1.0),
            ("low_rank_gamma", 0.0 < low_rank_gamma < float("inf")),
            ("low_rank_eigval_cutoff", 1.0 <= low_rank_eigval_cutoff < float("inf")),
            (
                "seed",
                isinstance(seed, (int, np.integer))
                and not isinstance(seed, bool)
                and 0 <= seed < 2**64,
            ),
        )
        for _name, _ok in _checks:
            if not _ok:
                raise ValueError(f"BayesianModel.sample: invalid {_name}={locals()[_name]!r}")
        if self.likelihood != "rust":
            raise ValueError(
                "BayesianModel.sample requires likelihood='rust' "
                f"(got '{self.likelihood}'); the native sampler scores targets in Rust."
            )
        from ._native import sample_nuts
        from .nuts import NutsResult

        sites = [(s.name, s._native()) for s in self._sites]
        settings = dict(
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            seed=seed,
            max_tree_depth=max_tree_depth,
            min_tree_depth=min_tree_depth,
            target_accept_prob=target_accept_prob,
            mass=mass,
            init=init,
            low_rank_gamma=low_rank_gamma,
            low_rank_eigval_cutoff=low_rank_eigval_cutoff,
        )
        options = dict(
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            seed=seed,
            max_tree_depth=max_tree_depth,
            min_tree_depth=min_tree_depth,
            target_accept=target_accept_prob,
            mass=mass,
            init=init,
            low_rank_gamma=low_rank_gamma,
            low_rank_eigval_cutoff=low_rank_eigval_cutoff,
        )
        raw = sample_nuts(self.problem, sites, options)
        names = list(raw["names"])
        flat = np.asarray(raw["draws"], dtype=np.float64)
        draws = {name: flat[:, :, i] for i, name in enumerate(names)}
        return NutsResult(
            draws=draws,
            stats=dict(raw["stats"]),
            warmup_stats=dict(raw["warmup_stats"]),
            wall_seconds=float(raw["wall_seconds"]),
            gradient_evals=np.asarray(raw["gradient_evals"]),
            settings=settings,
        )
