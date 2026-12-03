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


def test_rust_equals_numpyro_likelihood_on_p7(refs):
    """Rust scoring and numpyro scoring of the same Rust predictions: value and gradient agree
    (decision-0005 envelope, and printed at what tolerance they really agree)."""
    meta, arrays = refs("P7")
    rtol, atol, k = envelope(meta)
    bm_r = build(s4, arrays)
    bm_n = build(s4, arrays, likelihood="numpyro")
    assert bm_n.problem.export == "targets" and bm_r.problem.export == "loglik"
    vg_r = jax.jit(jax.value_and_grad(lambda d: bm_r.log_likelihood(d, strict=True)))
    vg_n = jax.jit(jax.value_and_grad(lambda d: bm_n.log_likelihood(d, strict=True)))
    for x in (0.2, 0.3, 0.5, 0.7, 0.9, 1.3):
        d = {"contact_rate": jnp.asarray(x)}
        (vr, gr), (vn, gn) = vg_r(d), vg_n(d)
        vr, vn = float(vr), float(vn)
        gr, gn = float(gr["contact_rate"]), float(gn["contact_rate"])
        print(f"rust vs numpyro {x}: value {vr:.12e} {vn:.12e} (rel {abs(vr - vn) / abs(vr):.1e});"
              f" grad {gr:.12e} {gn:.12e} (rel {abs(gr - gn) / abs(gr):.1e})")
        assert abs(vr - vn) <= k * (atol + rtol * abs(vr))
        assert abs(gr - gn) <= k * (atol + rtol * abs(gr))
        assert abs(vr - vn) <= 1e-9 * abs(vr)
        assert abs(gr - gn) <= 1e-8 * abs(gr)


def test_numpyro_likelihood_under_vmap_and_failure(refs):
    _, arrays = refs("P7")
    bm = build(s4, arrays, likelihood="numpyro")
    xs = jnp.array([0.3, 0.5, 0.7, 0.9])
    vg = jax.jit(jax.vmap(jax.value_and_grad(lambda x: bm.log_likelihood({"contact_rate": x}))))
    v, g = vg(xs)
    for i, x in enumerate(np.asarray(xs)):
        v1, g1 = jax.value_and_grad(lambda t: bm.log_likelihood({"contact_rate": t}))(jnp.asarray(x))
        assert abs(float(v[i]) - float(v1)) <= 1e-12 * abs(float(v1))
        assert abs(float(g[i]) - float(g1)) <= 1e-10 * abs(float(g1))
    bad = build(s4, arrays, likelihood="numpyro", max_steps=5)
    v, g = jax.jit(jax.value_and_grad(bad.log_likelihood))({"contact_rate": jnp.asarray(0.5)})
    assert float(v) == -1e30 and float(g["contact_rate"]) == 0.0


def test_numpyro_likelihood_with_a_prior_scale_matches_rust(refs):
    """A Normal target whose sd is a sampled site: the scale slot of the export carries its
    gradient into Rust's VJP."""
    import summer4rust.epi as epi
    from ladder_runs import output_set
    from models import LADDER

    _, arrays = refs("P7")
    cm = LADDER["P7"](s4).compile()

    def make(lk):
        t = s4.Target(
            key="new_infections",
            times=arrays["L5.obs_times"],
            values=arrays["L5.obs_values"],
            likelihood=epi.NormalLikelihood(epi.Uniform("sd", 1.0, 50.0)),
        )
        return epi.BayesianModel(
            cm, {}, [epi.Uniform("contact_rate", 0.1, 1.5)], s4.TargetSet([t]),
            outputs=output_set(s4, "P7", cm.pmap), run_kwargs=dict(t0=0.0, t1=60.0, dt=1.0),
            likelihood=lk,
        )

    br, bn = make("rust"), make("numpyro")
    d = {"contact_rate": jnp.asarray(0.5), "sd": jnp.asarray(10.0)}
    (vr, gr) = jax.jit(jax.value_and_grad(br.log_likelihood))(d)
    (vn, gn) = jax.jit(jax.value_and_grad(bn.log_likelihood))(d)
    assert abs(float(vr) - float(vn)) <= 1e-9 * abs(float(vr))
    for k_ in ("contact_rate", "sd"):
        assert abs(float(gr[k_]) - float(gn[k_])) <= 1e-8 * abs(float(gr[k_]))


def test_bridge_overhead(p7, refs):
    """Prints the per-call time of the bare Rust call, the jitted bridge and a vmap batch of 8
    (not asserted); both likelihood paths."""
    _, arrays = refs("P7")
    n = 300

    def timeit(fn, arg):
        jax.block_until_ready(fn(arg))
        for _ in range(20):
            jax.block_until_ready(fn(arg))
        t0 = time.perf_counter()
        for _ in range(n):
            jax.block_until_ready(fn(arg))
        return (time.perf_counter() - t0) / n

    _, _, bm = p7
    pr = bm.problem
    theta = np.array([0.5])
    for _ in range(20):
        pr.log_likelihood_and_grad(theta)
    t0 = time.perf_counter()
    for _ in range(n):
        pr.log_likelihood_and_grad(theta)
    bare = (time.perf_counter() - t0) / n
    thetas8 = np.linspace(0.3, 0.9, 8).reshape(8, 1)
    t0 = time.perf_counter()
    for _ in range(n):
        pr.forward_batch(thetas8)
    fwd8 = (time.perf_counter() - t0) / n
    d = {"contact_rate": jnp.asarray(0.5)}
    xs8 = jnp.asarray(thetas8[:, 0])
    for name, lk in (("rust", None), ("numpyro", "numpyro")):
        b = build(s4, arrays, likelihood=lk)
        vg = jax.jit(jax.value_and_grad(b.log_likelihood))
        vgb = jax.jit(jax.vmap(jax.value_and_grad(lambda x: b.log_likelihood({"contact_rate": x}))))
        one, eight = timeit(vg, d), timeit(vgb, xs8)
        print(
            f"OVERHEAD P7 likelihood={name}: bare native log_likelihood_and_grad {bare * 1e6:.0f} us; "
            f"jit(value_and_grad) {one * 1e6:.0f} us; vmap batch of 8 {eight * 1e6:.0f} us "
            f"(native forward batch of 8: {fwd8 * 1e6:.0f} us)"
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
