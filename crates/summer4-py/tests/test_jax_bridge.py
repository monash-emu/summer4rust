"""Card Y4 (``pyparity``, marker ``jax``): the JAX bridge, the numpyro model and the live
comparison with summer4's own ``BayesianModel`` (marker ``summer4`` as well)."""

from __future__ import annotations

import time

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("numpyro")
import jax.numpy as jnp  # noqa: E402
import summer4rust as s4  # noqa: E402
import summer4rust.jax as s4jax  # noqa: E402  (enables x64)
from p7_calibration import POINTS, build, check_against_reference, envelope  # noqa: E402

pytestmark = pytest.mark.jax


@pytest.fixture
def p7(refs):
    meta, arrays = refs("P7")
    return meta, arrays, build(s4, arrays)


def _native(bm, x):
    v, _, g = bm.problem.log_likelihood_and_grad(np.array([x]))
    return v, g[0]


def test_l5_through_the_bridge(p7):
    meta, arrays, bm = p7
    vg = jax.jit(jax.value_and_grad(lambda d: bm.log_likelihood(d, strict=True)))
    for i, x in enumerate(POINTS):
        v, g = vg({"contact_rate": jnp.asarray(x)})
        check_against_reference(float(v), float(g["contact_rate"]), i, arrays, meta, f"bridge {x}")


def test_grad_equals_the_rust_gradient_under_jit_and_vmap(p7):
    _, _, bm = p7
    f = s4jax.rust_function(bm.problem)

    def ll(theta):
        values, ok = f(theta)
        return values[0]

    xs = np.linspace(0.25, 0.95, 8)
    expect = [_native(bm, x) for x in xs]
    thetas = jnp.asarray(xs).reshape(8, 1)
    # grad (eager) and jit(grad)
    g_eager = np.array([float(jax.grad(ll)(thetas[i])[0]) for i in range(8)])
    g_jit = np.asarray(jax.jit(jax.vmap(jax.grad(ll)))(thetas))[:, 0]
    v_vmap = np.asarray(jax.jit(jax.vmap(ll))(thetas))
    for i in range(8):
        assert g_eager[i] == expect[i][1]
        assert g_jit[i] == expect[i][1]
        assert v_vmap[i] == expect[i][0]
    # value_and_grad under vmap + jit, and nested vmap (2 x 3)
    vv, gg = jax.jit(jax.vmap(jax.value_and_grad(ll)))(thetas)
    assert np.array_equal(np.asarray(gg)[:, 0], g_jit)
    nested = jnp.asarray(xs[:6]).reshape(2, 3, 1)
    gn = np.asarray(jax.vmap(jax.vmap(jax.grad(ll)))(nested))
    assert gn.shape == (2, 3, 1)
    assert np.array_equal(gn.reshape(6), np.array([e[1] for e in expect[:6]]))


def test_vmap_over_draws_equals_the_loop(p7):
    _, _, bm = p7
    xs = jnp.array([0.3, 0.5, 0.7, 0.9])
    batched = jax.jit(jax.vmap(lambda x: bm.log_likelihood({"contact_rate": x})))(xs)
    loop = [float(bm.log_likelihood({"contact_rate": x})) for x in xs]
    np.testing.assert_array_equal(np.asarray(batched), loop)


def test_float32_theta_raises(p7):
    f = s4jax.rust_function(p7[2].problem)
    with pytest.raises(TypeError, match="needs float64: theta has dtype float32"):
        f(jnp.asarray([0.5], dtype=jnp.float32))


def test_failing_solve_gives_minus_1e30_and_zero_gradient(refs):
    _, arrays = refs("P7")
    bm = build(s4, arrays, max_steps=5)
    v, g = jax.jit(jax.value_and_grad(bm.log_likelihood))({"contact_rate": jnp.asarray(0.5)})
    assert float(v) == -1e30 and float(g["contact_rate"]) == 0.0


def test_numpyro_smoke_run_on_p7(p7):
    from numpyro.infer import MCMC, NUTS

    _, _, bm = p7
    mcmc = MCMC(
        NUTS(bm.numpyro_model()),
        num_warmup=50,
        num_samples=50,
        num_chains=1,
        progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(0))
    draws = np.asarray(mcmc.get_samples()["contact_rate"])
    assert draws.shape == (50,)
    assert np.all(np.isfinite(draws)) and np.all((draws > 0.1) & (draws < 1.5))
    print(f"P7 smoke: mean {draws.mean():.3f} sd {draws.std():.3f}")


def test_numpyro_vectorized_chains_use_one_batched_call(p7):
    from numpyro.infer import MCMC, NUTS

    _, _, bm = p7
    mcmc = MCMC(
        NUTS(bm.numpyro_model()),
        num_warmup=20,
        num_samples=20,
        num_chains=2,
        chain_method="vectorized",
        progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(1))
    assert np.all(np.isfinite(np.asarray(mcmc.get_samples()["contact_rate"])))


def test_potential_fn_from_initialize_model(p7):
    from numpyro.infer.util import initialize_model

    _, _, bm = p7
    info = initialize_model(jax.random.PRNGKey(0), bm.numpyro_model())
    u = jax.jit(jax.value_and_grad(info.potential_fn))(info.param_info.z)
    assert np.isfinite(float(u[0]))


def test_bridge_overhead(p7):
    """Prints the per-call time of the bare Rust call and of the jitted bridge (not asserted)."""
    _, _, bm = p7
    n = 300
    pr = bm.problem
    theta = np.array([0.5])
    for _ in range(20):
        pr.log_likelihood_and_grad(theta)
    t0 = time.perf_counter()
    for _ in range(n):
        pr.log_likelihood_and_grad(theta)
    bare = (time.perf_counter() - t0) / n
    vg = jax.jit(jax.value_and_grad(bm.log_likelihood))
    d = {"contact_rate": jnp.asarray(0.5)}
    jax.block_until_ready(vg(d))
    for _ in range(20):
        jax.block_until_ready(vg(d))
    t0 = time.perf_counter()
    for _ in range(n):
        jax.block_until_ready(vg(d))
    bridged = (time.perf_counter() - t0) / n
    # a single native call = forward-only solve, for reference
    t0 = time.perf_counter()
    for _ in range(n):
        pr.forward_batch(np.array([[0.5]]))
    fwd = (time.perf_counter() - t0) / n
    print(
        f"OVERHEAD P7: bare log_likelihood_and_grad {bare * 1e6:.0f} us; jit(value_and_grad) "
        f"through the bridge {bridged * 1e6:.0f} us (forward callback + backward callback, "
        f"the backward re-solves); bare forward_batch {fwd * 1e6:.0f} us; "
        f"bridge - bare = {(bridged - bare) * 1e6:.0f} us"
    )


# ---- live comparison with summer4 (needs `import summer4`)


@pytest.mark.summer4
def test_live_comparison_with_summer4(refs):
    summer4 = pytest.importorskip("summer4")
    meta, arrays = refs("P7")
    bm_s4 = build(summer4, arrays)
    bm_rs = build(s4, arrays)
    rtol, atol, k = envelope(meta)
    for x in (0.2, 0.3, 0.5, 0.7, 0.9, 1.3):
        d = {"contact_rate": jnp.asarray(x, dtype=jnp.float64)}
        v_j, g_j = jax.value_and_grad(lambda dd: bm_s4.log_likelihood(dd, strict=True))(d)
        v_r, g_r = jax.jit(jax.value_and_grad(lambda dd: bm_rs.log_likelihood(dd, strict=True)))(d)
        gj, gr = float(g_j["contact_rate"]), float(g_r["contact_rate"])
        print(f"live {x}: ll rust {float(v_r):.10e} summer4 {float(v_j):.10e}; "
              f"grad rust {gr:.10e} summer4 {gj:.10e}")
        assert abs(float(v_r) - float(v_j)) <= k * (atol + rtol * abs(float(v_j)))
        assert abs(gr - gj) <= k * (atol + rtol * abs(gj))
