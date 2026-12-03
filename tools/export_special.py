#!/usr/bin/env python
"""Export special-function and likelihood-kernel references (card X1, consumed by card O2).

Writes ``parity/refs/special.npz`` from JAX 0.6 / numpyro 0.18 in float64. Keys:

* ``x``: grid (200 log-spaced points on [1e-3, 1e3], plus 0.5, 1, 2, 7.999, 8, 8.001, 1e5);
  ``gammaln`` = ``jax.scipy.special.gammaln(x)``; ``digamma`` = ``jax.scipy.special.digamma(x)``.
* ``betaln.a``, ``betaln.b`` (30 log-spaced points each, 0.1 .. 60, so that ``max(a, b)`` falls
  on both sides of JAX's ``b < 8`` branch); ``betaln.value``, ``betaln.da``, ``betaln.db``
  (30 x 30, index ``[i_a, j_b]``): ``betaln(a, b)`` and ``jax.grad`` in each argument.
* ``normal.{y,mu,scale}``, ``poisson.{y,mu}``, ``negbin.{y,mu,scale}`` (50 each, ``y = 0`` in
  the first rows; ``scale`` is the NegativeBinomial2 concentration for ``negbin``), with
  ``<lik>.logp`` = ``numpyro.distributions.<D>(...).log_prob(y)`` (``validate_args=False``),
  ``<lik>.dmu`` and, where there is a scale, ``<lik>.dscale`` = ``jax.grad`` of ``logp``.

Decision 0005 adds arbitrary-precision references (mpmath, 50 digits, same points, rounded to
float64), prefixed ``mp.``: ``mp.gammaln``, ``mp.digamma`` (= d gammaln), ``mp.trigamma`` (= d
digamma), ``mp.betaln.{value,da,db}`` and ``mp.<lik>.{logp,dmu[,dscale]}`` for the three
likelihoods, using the same inputs. ``jaxerr.abs.<key>`` and ``jaxerr.rel.<key>`` hold JAX's
absolute error and its relative error ``|jax - mp| / max(|mp|, 1e-12)`` for every ``mp.<key>``
that JAX also produced (``<key>`` is the name after ``mp.``); ``mp.trigamma`` has no JAX
counterpart here. This is JAX's error baseline.

Usage: ``pixi run -e parity python tools/export_special.py``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import numpyro.distributions as dist  # noqa: E402
from jax.scipy.special import betaln, digamma, gammaln  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "parity" / "refs" / "special.npz"
N_TRIPLES = 50


def x_grid() -> np.ndarray:
    return np.concatenate(
        [np.logspace(-3, 3, 200), [0.5, 1.0, 2.0, 7.999, 8.0, 8.001, 1e5]]
    ).astype(np.float64)


def _vmap_grad(f, argnums, *cols):
    g = jax.vmap(jax.grad(f, argnums=argnums))
    out = g(*[jnp.asarray(c) for c in cols])
    return [np.asarray(o) for o in out] if isinstance(argnums, tuple) else np.asarray(out)


def triples(rng: np.random.Generator, integer_y: bool) -> tuple[np.ndarray, ...]:
    """50 (y, mu, scale) triples; the first rows have y = 0."""
    mu = np.exp(rng.uniform(np.log(0.05), np.log(500.0), N_TRIPLES))
    scale = np.exp(rng.uniform(np.log(0.1), np.log(100.0), N_TRIPLES))
    if integer_y:
        y = rng.poisson(mu).astype(np.float64)
    else:
        y = rng.normal(mu, 1.0 + scale)
    y[:4] = 0.0
    y[4:8] = np.array([1.0, 2.0, 7.0, 8.0]) if integer_y else np.array([-3.0, 0.5, 1.0, 10.0])
    return y, mu, scale


def build() -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    x = x_grid()
    arrays["x"] = x
    arrays["gammaln"] = np.asarray(gammaln(jnp.asarray(x)))
    arrays["digamma"] = np.asarray(digamma(jnp.asarray(x)))

    ga = np.logspace(-1, np.log10(60.0), 30)
    gb = np.logspace(-1, np.log10(60.0), 30)
    A, B = np.meshgrid(ga, gb, indexing="ij")
    arrays["betaln.a"], arrays["betaln.b"] = ga, gb
    arrays["betaln.value"] = np.asarray(jax.vmap(betaln)(A.ravel(), B.ravel())).reshape(A.shape)
    da, db = _vmap_grad(betaln, (0, 1), A.ravel(), B.ravel())
    arrays["betaln.da"], arrays["betaln.db"] = da.reshape(A.shape), db.reshape(A.shape)

    rng = np.random.default_rng(20261203)
    # Normal(mu, sd)
    y, mu, sc = triples(rng, integer_y=False)
    f = lambda y, m, s: dist.Normal(m, s, validate_args=False).log_prob(y)  # noqa: E731
    arrays.update({"normal.y": y, "normal.mu": mu, "normal.scale": sc})
    arrays["normal.logp"] = np.asarray(jax.vmap(f)(y, mu, sc))
    arrays["normal.dmu"], arrays["normal.dscale"] = _vmap_grad(f, (1, 2), y, mu, sc)
    # Poisson(mu)
    y, mu, _ = triples(rng, integer_y=True)
    f = lambda y, m: dist.Poisson(m, validate_args=False).log_prob(y)  # noqa: E731
    arrays.update({"poisson.y": y, "poisson.mu": mu})
    arrays["poisson.logp"] = np.asarray(jax.vmap(f)(y, mu))
    arrays["poisson.dmu"] = _vmap_grad(f, 1, y, mu)
    # NegativeBinomial2(mean, concentration)
    y, mu, sc = triples(rng, integer_y=True)
    f = lambda y, m, c: dist.NegativeBinomial2(m, c, validate_args=False).log_prob(y)  # noqa: E731
    arrays.update({"negbin.y": y, "negbin.mu": mu, "negbin.scale": sc})
    arrays["negbin.logp"] = np.asarray(jax.vmap(f)(y, mu, sc))
    arrays["negbin.dmu"], arrays["negbin.dscale"] = _vmap_grad(f, (1, 2), y, mu, sc)
    return arrays


MP_DPS = 50
REL_FLOOR = 1e-12


def mp_references(a: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Arbitrary-precision values at the points already in ``a`` (mpmath, 50 digits)."""
    import mpmath as mpm

    mpm.mp.dps = MP_DPS
    F = mpm.mpf
    lg = mpm.loggamma  # real for x > 0
    dg = mpm.digamma
    out: dict[str, np.ndarray] = {}

    def fl(rows) -> np.ndarray:
        return np.asarray([float(v) for v in rows], dtype=np.float64)

    x = [F(v) for v in a["x"]]
    out["mp.gammaln"] = fl(lg(v) for v in x)
    out["mp.digamma"] = fl(dg(v) for v in x)
    out["mp.trigamma"] = fl(mpm.psi(1, v) for v in x)

    ga, gb = [F(v) for v in a["betaln.a"]], [F(v) for v in a["betaln.b"]]
    val = np.empty((len(ga), len(gb)))
    da, db = np.empty_like(val), np.empty_like(val)
    for i, p in enumerate(ga):
        for j, q in enumerate(gb):
            val[i, j] = float(lg(p) + lg(q) - lg(p + q))
            da[i, j] = float(dg(p) - dg(p + q))
            db[i, j] = float(dg(q) - dg(p + q))
    out["mp.betaln.value"], out["mp.betaln.da"], out["mp.betaln.db"] = val, da, db

    pi2 = 2 * mpm.pi
    ys, mus, sc = ([F(v) for v in a[f"normal.{k}"]] for k in ("y", "mu", "scale"))
    out["mp.normal.logp"] = fl(
        -((y - m) / s) ** 2 / 2 - mpm.log(s) - mpm.log(pi2) / 2 for y, m, s in zip(ys, mus, sc)
    )
    out["mp.normal.dmu"] = fl((y - m) / s**2 for y, m, s in zip(ys, mus, sc))
    out["mp.normal.dscale"] = fl(((y - m) ** 2 / s**2 - 1) / s for y, m, s in zip(ys, mus, sc))

    ys, mus = ([F(v) for v in a[f"poisson.{k}"]] for k in ("y", "mu"))
    out["mp.poisson.logp"] = fl(y * mpm.log(m) - m - lg(y + 1) for y, m in zip(ys, mus))
    out["mp.poisson.dmu"] = fl(y / m - 1 for y, m in zip(ys, mus))

    ys, mus, cs = ([F(v) for v in a[f"negbin.{k}"]] for k in ("y", "mu", "scale"))
    # NegativeBinomial2(mean mu, concentration c): Gamma(c, rate c/mu)-Poisson mixture.
    out["mp.negbin.logp"] = fl(
        lg(y + c) - lg(c) - lg(y + 1) + c * mpm.log(c / (c + m)) + y * mpm.log(m / (c + m))
        for y, m, c in zip(ys, mus, cs)
    )
    out["mp.negbin.dmu"] = fl(y / m - (y + c) / (c + m) for y, m, c in zip(ys, mus, cs))
    out["mp.negbin.dscale"] = fl(
        dg(y + c) - dg(c) + mpm.log(c / (c + m)) + (m - y) / (c + m)
        for y, m, c in zip(ys, mus, cs)
    )
    return out


def jax_errors(a: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """JAX's error against the ``mp.`` values: absolute and relative (floor 1e-12)."""
    out: dict[str, np.ndarray] = {}
    for k in [k for k in a if k.startswith("mp.")]:
        name = k[3:]
        if name not in a:
            continue
        err = np.abs(a[name] - a[k])
        out[f"jaxerr.abs.{name}"] = err
        out[f"jaxerr.rel.{name}"] = err / np.maximum(np.abs(a[k]), REL_FLOOR)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    arrays = build()
    arrays.update(mp_references(arrays))
    arrays.update(jax_errors(arrays))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **arrays)
    print(f"special: {len(arrays)} arrays, {args.out.stat().st_size / 1024:.1f} KiB -> {args.out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
