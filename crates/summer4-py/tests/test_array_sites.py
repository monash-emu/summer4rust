"""Card G2 (``pyparity``, marker ``jax``): an array-valued numpyro site end to end.

SIR x age(3) with a contact rate ``exp(Hermite(2, "centred")(Time(), knots, Param("rw_x")))``.
The array build has one site ``rw_x`` of shape (6,); the scalar build has six scalar sites
``rw_x_0 .. rw_x_5`` read as ``[Param("rw_x_0"), ...]``. Value and gradient must agree to
rtol 1e-13 under ``jit``, ``vmap`` and ``grad``; NUTS with ``dense_mass=True`` must run; and
``log_likelihood_and_grad`` must return ``rw_x`` with shape (6,).
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("numpyro")
import jax.numpy as jnp  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
import summer4rust as s4  # noqa: E402
import summer4rust.jax  # noqa: E402,F401  (enables x64)
from numpyro.infer import MCMC, NUTS  # noqa: E402

pytestmark = pytest.mark.jax

N = 6
KNOTS = [0.0, 6.0, 12.0, 18.0, 24.0, 30.0]
TIMES = np.array([3.0, 7.0, 11.0, 15.0, 19.0, 23.0, 27.0])
COUNTS = np.array([12.0, 30.0, 61.0, 80.0, 70.0, 45.0, 25.0])


def _model(values):
    state = s4.Property("state", ("S", "I", "R"))
    age = s4.Property("age", ("a", "b", "c"))
    pm = s4.PropertyMap.from_property(state).stratify(age)
    mixing = s4.epi.MixingMatrix(age, np.ones((3, 3)), normalize="rows", check_reciprocal=False)
    contact = np.exp(s4.Hermite(2, "centred")(s4.Time(), KNOTS, values))
    foi = s4.epi.ForceOfInfection(
        "foi", infectious=state["I"], group_by=age, mixing=mixing, contact_rate=0.5 * contact
    )
    m = s4.FlowModel(pm)
    m.add_flow(s4.TransitionFlow("infection", state["S"], state["I"], foi))
    m.add_flow(s4.TransitionFlow("recovery", state["I"], state["R"], 0.2))
    m.set_initial_population(
        {
            state["S"] & age["a"]: 3000.0,
            state["S"] & age["b"]: 5000.0,
            state["S"] & age["c"]: 2000.0,
            state["I"] & age["a"]: 10.0,
            state["I"] & age["b"]: 10.0,
        }
    )
    return m


def _bayes(cm, priors):
    outputs = s4.OutputSet()
    outputs["new_infections"] = s4.FlowMass("infection").sum_by()
    target = s4.Target(
        key="new_infections", times=TIMES, values=COUNTS, likelihood=s4.epi.Poisson("sum")
    )
    return s4.epi.BayesianModel(
        cm,
        {},
        priors,
        s4.TargetSet((target,)),
        outputs=outputs,
        run_kwargs=dict(t0=0.0, t1=30.0, dt=1.0),
    )


@pytest.fixture(scope="module")
def array_bm():
    cm = _model(s4.Param("rw_x")).compile(params={"rw_x": np.zeros(N)})
    prior = s4.epi.NumpyroPrior("rw_x", dist.Normal(0.0, 0.3).expand([N]).to_event(1))
    return _bayes(cm, [prior])


@pytest.fixture(scope="module")
def scalar_bm():
    names = [f"rw_x_{i}" for i in range(N)]
    cm = _model([s4.Param(n) for n in names]).compile(params={n: 0.0 for n in names})
    return _bayes(cm, [s4.epi.NormalPrior(n, 0.0, 0.3) for n in names])


def _scalar_draws(x):
    return {f"rw_x_{i}": x[i] for i in range(N)}


def _ll_array(bm):
    return lambda x: bm.log_likelihood({"rw_x": x})


def _ll_scalar(bm):
    return lambda x: bm.log_likelihood(_scalar_draws(x))


XS = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.2, -0.1, 0.3, 0.1, -0.2, 0.05],
        [-0.3, 0.2, 0.1, -0.1, 0.25, 0.0],
        [0.1, 0.4, -0.2, 0.3, -0.4, 0.2],
    ]
)


def _close(a, b):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-13, atol=0.0)


def test_site_shapes(array_bm, scalar_bm):
    assert array_bm.prior_names() == ("rw_x",)
    assert array_bm.problem.n_free == N
    assert array_bm.problem.param_paths() == [(("rw_x",), (N,))]
    assert scalar_bm.problem.n_free == N


def test_log_likelihood_and_grad_returns_the_array(array_bm, scalar_bm):
    x = XS[1]
    value, grads = array_bm.log_likelihood_and_grad({"rw_x": x})
    assert set(grads) == {"rw_x"}
    assert grads["rw_x"].shape == (N,)
    assert np.all(np.isfinite(grads["rw_x"])) and np.any(grads["rw_x"] != 0.0)
    sv, sg = scalar_bm.log_likelihood_and_grad(_scalar_draws(x))
    _close(value, sv)
    _close(grads["rw_x"], [sg[f"rw_x_{i}"] for i in range(N)])


def test_value_and_grad_equal_the_scalar_build_under_jit_and_grad(array_bm, scalar_bm):
    fa, fs = _ll_array(array_bm), _ll_scalar(scalar_bm)
    for x in XS:
        xj = jnp.asarray(x)
        va, ga = jax.jit(jax.value_and_grad(fa))(xj)
        vs, gs = jax.jit(jax.value_and_grad(fs))(xj)
        assert ga.shape == (N,)
        _close(va, vs)
        _close(ga, gs)
        # eager grad, no jit
        _close(jax.grad(fa)(xj), gs)


def test_value_and_grad_equal_the_scalar_build_under_vmap(array_bm, scalar_bm):
    fa, fs = _ll_array(array_bm), _ll_scalar(scalar_bm)
    xs = jnp.asarray(XS)
    va, ga = jax.jit(jax.vmap(jax.value_and_grad(fa)))(xs)
    vs, gs = jax.jit(jax.vmap(jax.value_and_grad(fs)))(xs)
    assert ga.shape == (len(XS), N)
    _close(va, vs)
    _close(ga, gs)
    # the batch equals the loop
    for i, x in enumerate(XS):
        v, g = jax.value_and_grad(fa)(jnp.asarray(x))
        _close(va[i], v)
        _close(ga[i], g)


def test_nuts_dense_mass_runs(array_bm):
    mcmc = MCMC(
        NUTS(array_bm.numpyro_model(), dense_mass=True, max_tree_depth=5),
        num_warmup=5,
        num_samples=5,
        progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(0))
    draws = mcmc.get_samples()["rw_x"]
    assert draws.shape == (5, N)
    assert np.all(np.isfinite(np.asarray(draws)))
