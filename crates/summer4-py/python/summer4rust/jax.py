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

    Forward and backward are ``jax.pure_callback``s with ``vmap_method="broadcast_all"``: under
    ``vmap`` every argument reaches the host with the full batch shape, the leading dimensions
    are flattened into one ``(B, n)`` batch and Rust runs it in parallel with the GIL released.
    ``jit``, ``grad``, ``vmap``, ``value_and_grad`` and their compositions work; second
    derivatives do not (the backward callback has no VJP).
    """
    n_theta, n_out = problem.n_free, problem.export_len
    out_spec = (
        jax.ShapeDtypeStruct((n_out,), jnp.float64),
        jax.ShapeDtypeStruct((), jnp.float64),
    )

    def _fwd_host(theta):
        th = np.asarray(theta, dtype=np.float64)
        batch = th.shape[:-1]
        vals, ok = problem.forward_batch(np.ascontiguousarray(th.reshape(-1, n_theta)))
        return vals.reshape(*batch, n_out), ok.reshape(batch)

    def _bwd_host(theta, cot):
        th = np.asarray(theta, dtype=np.float64)
        batch = th.shape[:-1]
        g = problem.vjp_batch(
            np.ascontiguousarray(th.reshape(-1, n_theta)),
            np.ascontiguousarray(np.asarray(cot, np.float64).reshape(-1, n_out)),
        )
        return g.reshape(*batch, n_theta)

    @jax.custom_vjp
    def f(theta):
        if theta.dtype != jnp.float64:
            raise TypeError(
                "summer4rust's JAX bridge needs float64: theta has dtype "
                f"{theta.dtype}. Enable x64 before building arrays."
            )
        return jax.pure_callback(_fwd_host, out_spec, theta, vmap_method="broadcast_all")

    def f_fwd(theta):
        return f(theta), theta

    def f_bwd(theta, cts):
        cot_vals, _cot_ok = cts  # `ok` carries no gradient
        spec = jax.ShapeDtypeStruct(theta.shape, jnp.float64)
        return (
            jax.pure_callback(_bwd_host, spec, theta, cot_vals, vmap_method="broadcast_all"),
        )

    f.defvjp(f_fwd, f_bwd)
    return f
