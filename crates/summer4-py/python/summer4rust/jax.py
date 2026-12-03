"""The JAX bridge (decision D6, spec section 6.2): a Rust ``Problem`` as a JAX function.

``import summer4rust.jax`` turns on JAX's float64 mode, as ``import summer4`` does (N30);
``import summer4rust`` alone never imports JAX.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

__all__ = ["problem", "rust_function"]


def problem(
    compiled,
    targets,
    *,
    run_kwargs,
    outputs=None,
    fixed=None,
    y0=None,
    free=None,
    export="loglik",
    export_names=None,
):
    """Build a native ``Problem`` (see ``summer4rust._native.build_problem``)."""
    from ._native import build_problem

    return build_problem(
        compiled,
        targets,
        outputs=outputs,
        fixed=fixed,
        y0=y0,
        free=free,
        export=export,
        export_names=export_names,
        **run_kwargs,
    )


def rust_function(problem):
    """``theta (n_free,) float64 -> (values (export_len,), ok ())`` with a Rust VJP.

    The primal and its callbacks are ``jax.pure_callback``s with ``vmap_method="broadcast_all"``:
    under ``vmap`` every argument reaches the host with the full batch shape, the leading
    dimensions are flattened into one ``(B, n)`` batch and Rust runs it in parallel with the GIL
    released. ``jit``, ``grad``, ``vmap``, ``value_and_grad`` and their compositions work; second
    derivatives do not.

    One solve per differentiated call, not two:

    * ``export="loglik"``: the forward rule returns the value and the gradient together
      (``forward_grad_batch``); the backward rule scales the gradient by the cotangent and calls
      nothing.
    * ``export="targets"`` / ``"outputs"``: the forward rule solves once with a tape and keeps it
      in the problem's tape cache (keyed by the bits of ``theta``); the backward callback finds
      it there, and re-solves only on a cache miss.

    A call that is not differentiated uses the tape-free ``forward_batch``.
    """
    n_theta, n_out = problem.n_free, problem.export_len
    loglik = problem.export == "loglik"
    out_spec = (
        jax.ShapeDtypeStruct((n_out,), jnp.float64),
        jax.ShapeDtypeStruct((), jnp.float64),
    )

    def _flat(theta):
        th = np.asarray(theta, dtype=np.float64)
        return th.shape[:-1], np.ascontiguousarray(th.reshape(-1, n_theta))

    def _fwd_host(theta):
        batch, th = _flat(theta)
        vals, ok = problem.forward_batch(th)
        return vals.reshape(*batch, n_out), ok.reshape(batch)

    def _fwd_taped_host(theta):
        batch, th = _flat(theta)
        vals, ok = problem.forward_taped_batch(th)
        return vals.reshape(*batch, n_out), ok.reshape(batch)

    def _fwd_grad_host(theta):
        batch, th = _flat(theta)
        vals, ok, grad = problem.forward_grad_batch(th)
        return vals.reshape(*batch, n_out), ok.reshape(batch), grad.reshape(*batch, n_theta)

    def _bwd_host(theta, cot):
        batch, th = _flat(theta)
        g = problem.vjp_batch(th, np.ascontiguousarray(np.asarray(cot, np.float64).reshape(-1, n_out)))
        return g.reshape(*batch, n_theta)

    def _check(theta):
        if theta.dtype != jnp.float64:
            raise TypeError(
                "summer4rust's JAX bridge needs float64: theta has dtype "
                f"{theta.dtype}. Enable x64 before building arrays."
            )

    @jax.custom_vjp
    def f(theta):
        _check(theta)
        return jax.pure_callback(_fwd_host, out_spec, theta, vmap_method="broadcast_all")

    if loglik:
        grad_spec = jax.ShapeDtypeStruct((n_theta,), jnp.float64)

        def f_fwd(theta):
            _check(theta)
            vals, ok, grad = jax.pure_callback(
                _fwd_grad_host, (*out_spec, grad_spec), theta, vmap_method="broadcast_all"
            )
            return (vals, ok), grad

        def f_bwd(grad, cts):
            cot_vals, _cot_ok = cts  # `ok` carries no gradient
            return (cot_vals[0] * grad,)

    else:

        def f_fwd(theta):
            _check(theta)
            out = jax.pure_callback(
                _fwd_taped_host, out_spec, theta, vmap_method="broadcast_all"
            )
            return out, theta

        def f_bwd(theta, cts):
            cot_vals, _cot_ok = cts
            spec = jax.ShapeDtypeStruct(theta.shape, jnp.float64)
            return (
                jax.pure_callback(_bwd_host, spec, theta, cot_vals, vmap_method="broadcast_all"),
            )

    f.defvjp(f_fwd, f_bwd)
    return f
