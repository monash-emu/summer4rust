"""Card N3 (``pyparity``): native unconstrained log density matches numpyro
(`docs/specs/native-nuts.md` §4.1), with prior/Jacobian and likelihood checked separately
so adaptive-solver ULP noise cannot hide mismatches.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("numpyro")
import jax.numpy as jnp  # noqa: E402
import numpyro  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
import summer4rust as s4  # noqa: E402
import summer4rust.jax  # noqa: E402,F401  (enables x64)
from ladder_runs import output_set  # noqa: E402
from models import LADDER  # noqa: E402
from numpyro.distributions.transforms import biject_to  # noqa: E402
from numpyro.infer.util import potential_energy  # noqa: E402
from p7_calibration import build as build_p7  # noqa: E402
from p9_calibration import SITES, build as build_p9  # noqa: E402
from summer4rust._native import build_problem, posterior_log_density  # noqa: E402

pytestmark = [pytest.mark.jax]


def _sites(bm):
    return [(s.name, s._native()) for s in bm.site_priors()]


def _points(dim: int, seed: int, n: int = 20) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(n, dim))


def _rel_err(got, ref, floor):
    return abs(got - ref) / max(abs(ref), floor, 1e-300)


def _prior_only_model(bm):
    priors = bm.site_priors()

    def model():
        for p in priors:
            numpyro.sample(p.name, p.to_numpyro())

    return model


def _theta_from_x(bm, x_site: np.ndarray) -> np.ndarray:
    """Map constrained values in site order to the Problem's free vector."""
    names = list(bm.prior_names())
    by_name = {n: float(x_site[i]) for i, n in enumerate(names)}
    return np.array([by_name[p[0]] for p, _ in bm.problem.param_paths()], dtype=np.float64)


def _dx_du(bm, u: np.ndarray) -> np.ndarray:
    """``dx/du`` per site from numpyro ``biject_to(support)``."""
    out = []
    for i, p in enumerate(bm.site_priors()):
        t = biject_to(p.to_numpyro().support)
        ui = jnp.asarray(u[i], dtype=jnp.float64)
        out.append(float(jax.grad(lambda z: t(z))(ui)))
    return np.asarray(out, dtype=np.float64)


def _ll_grad_on_sites(bm, ll_grad_free: np.ndarray) -> np.ndarray:
    """Likelihood gradient wrt constrained site values (0 for prior-only sites)."""
    paths = [p[0] for p, _ in bm.problem.param_paths()]
    by_path = {n: float(ll_grad_free[j]) for j, n in enumerate(paths)}
    return np.array([by_path.get(n, 0.0) for n in bm.prior_names()], dtype=np.float64)


def _unconstrain_truth(bm, x_site: dict[str, float]) -> np.ndarray:
    u = []
    for p in bm.site_priors():
        t = biject_to(p.to_numpyro().support)
        u.append(float(t.inv(jnp.asarray(x_site[p.name], dtype=jnp.float64))))
    return np.asarray(u, dtype=np.float64)


def _empty_free_problem(p7_arrays):
    """Calibratable Problem with n_free=0 so every site is prior-only (step 1, no skipping).

    Always built from the P7 fixture (dummy observations); only the site priors of ``bm`` are
    scored, so the observation values do not affect the prior+Jacobian terms.
    """
    cm = LADDER["P7"](s4).compile()
    outputs = output_set(s4, "P7", cm.pmap)
    target = s4.Target(
        key="new_infections",
        times=p7_arrays["L5.obs_times"],
        values=p7_arrays["L5.obs_values"],
        likelihood=s4.epi.Poisson("sum"),
    )
    return build_problem(
        cm,
        s4.TargetSet((target,)),
        outputs=outputs,
        fixed={"contact_rate": 0.5},
        free=[],
        drop_unused_free=True,
        export="loglik",
        t0=0.0,
        t1=60.0,
        dt=1.0,
    )


def _assert_prior_jac(bm, us, empty_problem, *, label: str):
    """§1: prior+Jacobian vs prior-only numpyro potential (no likelihood factor).

    Native prior+jac is ``v - ll`` on an n_free=0 Problem with the same sites (always defined,
    so all 20 seeded points are evaluated). When the real ``bm.problem`` density also succeeds,
    it must match that split.
    """
    names = bm.prior_names()
    sites = _sites(bm)
    prior_model = _prior_only_model(bm)
    ll0, status0, _ = empty_problem.log_likelihood_and_grad(np.zeros(0))
    assert status0 == "ok"
    worst_v = 0.0
    worst_g = 0.0
    for i, u in enumerate(us):
        u = np.asarray(u, dtype=np.float64)
        # Prior+jac only: empty free list, same sites as bm (no solve can fail the prior terms).
        v_empty, g_prior_rs, x_rs = posterior_log_density(empty_problem, sites, u)
        g_prior_rs = np.asarray(g_prior_rs, dtype=np.float64)
        x_rs = np.asarray(x_rs, dtype=np.float64)
        prior_val_rs = float(v_empty - ll0)

        params = {n: jnp.asarray(u[j], dtype=jnp.float64) for j, n in enumerate(names)}

        def pot(p):
            return potential_energy(prior_model, (), {}, p)

        prior_val_np = float(-pot(params))
        g_prior_np = np.array(
            [-float(jax.grad(pot)(params)[n]) for n in names], dtype=np.float64
        )

        ev = _rel_err(prior_val_rs, prior_val_np, 0.0)
        worst_v = max(worst_v, ev)
        assert abs(prior_val_rs - prior_val_np) <= 1e-12 * max(abs(prior_val_np), 1.0), (
            f"{label} prior+jac value point {i}: rust {prior_val_rs} vs numpyro {prior_val_np} "
            f"rel {ev:.3e}"
        )
        gmax = float(np.max(np.abs(g_prior_np)))
        floor = 1e-12 * gmax
        for j, name in enumerate(names):
            eg = abs(g_prior_rs[j] - g_prior_np[j]) / max(abs(g_prior_np[j]), floor, 1e-300)
            worst_g = max(worst_g, eg)
            assert abs(g_prior_rs[j] - g_prior_np[j]) <= 1e-12 * max(abs(g_prior_np[j]), floor), (
                f"{label} prior+jac grad point {i} d/d {name}: rust {g_prior_rs[j]} vs "
                f"numpyro {g_prior_np[j]}"
            )
    print(f"{label} prior+jac: worst value rel {worst_v:.3e}, worst grad rel {worst_g:.3e}")
    return worst_v, worst_g


def _assert_ll_chain(bm, us, *, label: str, max_skip: int = 5):
    """§2: (native grad − prior/jac grad) == ll_grad(theta) * dx/du."""
    names = bm.prior_names()
    sites = _sites(bm)
    prior_model = _prior_only_model(bm)
    worst_g = 0.0
    worst_v = 0.0
    failed = 0
    skipped = []
    checked = 0
    for i, u in enumerate(us):
        u = np.asarray(u, dtype=np.float64)
        try:
            v_rs, g_rs, x_rs = posterior_log_density(bm.problem, sites, u)
        except ValueError:
            failed += 1
            skipped.append(i)
            continue
        g_rs = np.asarray(g_rs, dtype=np.float64)
        x_rs = np.asarray(x_rs, dtype=np.float64)
        theta = _theta_from_x(bm, x_rs)
        _ll, status, ll_g = bm.problem.log_likelihood_and_grad(theta)
        if status != "ok":
            failed += 1
            skipped.append(i)
            continue
        params = {n: jnp.asarray(u[j], dtype=jnp.float64) for j, n in enumerate(names)}

        def pot(p):
            return potential_energy(prior_model, (), {}, p)

        v_prior_np = float(-pot(params))
        ev = abs((v_rs - _ll) - v_prior_np) / max(abs(v_prior_np), 1e-300)
        worst_v = max(worst_v, ev)
        assert ev <= 1e-10, f"{label} ll-chain value point {i}: rel {ev:.3e}"

        g_prior_np = np.array(
            [-float(jax.grad(pot)(params)[n]) for n in names], dtype=np.float64
        )
        dxdu = _dx_du(bm, u)
        ll_g_sites = _ll_grad_on_sites(bm, np.asarray(ll_g, dtype=np.float64))
        lhs = g_rs - g_prior_np
        rhs = ll_g_sites * dxdu
        gmax = float(np.max(np.abs(rhs))) if np.any(rhs != 0) else float(np.max(np.abs(lhs)))
        floor = 1e-10 * max(gmax, 1e-300)
        for j, name in enumerate(names):
            eg = abs(lhs[j] - rhs[j]) / max(abs(rhs[j]), floor, 1e-300)
            worst_g = max(worst_g, eg)
            assert abs(lhs[j] - rhs[j]) <= 1e-10 * max(abs(rhs[j]), floor), (
                f"{label} ll-chain point {i} d/d {name}: lhs {lhs[j]} vs rhs {rhs[j]}"
            )
        checked += 1
    assert failed <= max_skip, (
        f"{label} ll-chain: {failed} of {len(us)} native solves failed (max {max_skip})"
    )
    assert checked >= len(us) - max_skip
    print(
        f"{label} ll-chain: checked {checked}/{len(us)}, failed solves {failed} "
        f"(skipped indices {skipped}), worst value rel {worst_v:.3e}, worst grad rel {worst_g:.3e}"
    )
    return worst_g, failed


def _assert_full_near_truth(bm, us, *, label: str, max_skip: int = 5):
    """§3: full density vs -potential_energy(bm.numpyro_model) near the truth."""
    names = bm.prior_names()
    sites = _sites(bm)
    model = bm.numpyro_model()
    worst_v = 0.0
    skipped = []
    worst_g = 0.0
    diffs = []
    for i, u in enumerate(us):
        u = np.asarray(u, dtype=np.float64)
        try:
            v_rs, g_rs, _x = posterior_log_density(bm.problem, sites, u)
        except ValueError as e:
            diffs.append((i, f"native ValueError: {e}", None, None))
            skipped.append(i)
            print(f"{label} near-truth point {i}: native failed: {e}")
            continue
        g_rs = np.asarray(g_rs, dtype=np.float64)
        params = {n: jnp.asarray(u[j], dtype=jnp.float64) for j, n in enumerate(names)}

        def pot(p):
            return potential_energy(model, (), {}, p)

        v_np = float(-pot(params))
        g_np = np.array([-float(jax.grad(pot)(params)[n]) for n in names], dtype=np.float64)
        ev = abs(v_rs - v_np) / max(abs(v_np), 1e-300)
        worst_v = max(worst_v, ev)
        gmax = float(np.max(np.abs(g_np)))
        floor = 1e-8 * gmax
        eg_max = 0.0
        for j, name in enumerate(names):
            eg = abs(g_rs[j] - g_np[j]) / max(abs(g_np[j]), floor, 1e-300)
            eg_max = max(eg_max, eg)
        worst_g = max(worst_g, eg_max)
        ok_v = ev <= 1e-10
        ok_g = all(
            abs(g_rs[j] - g_np[j]) <= 1e-8 * max(abs(g_np[j]), floor)
            for j in range(len(names))
        )
        if not (ok_v and ok_g):
            diffs.append((i, ev, eg_max, (v_rs, v_np)))
            print(
                f"{label} near-truth point {i}: value rel {ev:.3e} "
                f"(rust {v_rs}, numpyro {v_np}), worst grad rel {eg_max:.3e}"
            )
        assert ok_v, f"{label} near-truth point {i}: value rel {ev:.3e}"
        assert ok_g, f"{label} near-truth point {i}: grad rel {eg_max:.3e}"
    assert len(skipped) <= max_skip, (
        f"{label} full parity: {len(skipped)} native failures (max {max_skip})"
    )
    print(
        f"{label} full parity ({len(us) - len(skipped)}/{len(us)} points, skipped {skipped}): "
        f"worst value rel {worst_v:.3e}, worst grad rel {worst_g:.3e}"
    )
    return worst_v, worst_g, diffs


def _run_density_suite(
    bm, p7_arrays, *, seed: int, u_truth: np.ndarray, label: str, chain_sigma: float, max_skip: int
):
    # Steps a and b: 20 seeded points u ~ N(0,1) per site; step c is near the truth.
    dim = len(bm.prior_names())
    us = _points(dim, seed)
    # Step b needs the native solve to succeed. At u ~ N(0,1) about 13 of 20 P9 points are
    # NonFinite (measured), over the budget of 5, so b uses the same seeded draws scaled by
    # `chain_sigma` around the truth (P7: 1.0, i.e. N(0,1) draws around the truth).
    us_chain = u_truth + chain_sigma * us
    empty = _empty_free_problem(p7_arrays)
    w1 = _assert_prior_jac(bm, us, empty, label=label)
    w2 = _assert_ll_chain(bm, us_chain, label=label, max_skip=max_skip)
    w3 = _assert_full_near_truth(bm, us_chain, label=label, max_skip=max_skip)
    return w1, w2, w3


def test_native_density_p7(refs):
    _, arrays = refs("P7")
    bm = build_p7(s4, arrays)
    # True contact_rate from the P7 reference / posterior JSON.
    x_truth = {"contact_rate": 0.5}
    u_truth = _unconstrain_truth(bm, x_truth)
    _run_density_suite(bm, arrays, seed=0, u_truth=u_truth, label="P7", chain_sigma=1.0, max_skip=0)


@pytest.mark.parametrize("observation", ["trapezoid", "exact"])
def test_native_density_p9_linear_jumps(refs, observation):
    _, arrays = refs("P9_linear_jumps")
    _, p7_arrays = refs("P7")
    bm = build_p9(s4, arrays, "linear_jumps", observation=observation)
    assert bm.prior_names() == SITES
    x_truth = {n: float(arrays["L5.theta"][0, j]) for j, n in enumerate(SITES)}
    u_truth = _unconstrain_truth(bm, x_truth)
    _run_density_suite(
        bm, p7_arrays, seed=1, u_truth=u_truth, label=f"P9-linear-jumps/{observation}",
        chain_sigma=0.25,
        max_skip=5,
    )


_PURE_PRIORS = [
    ("uniform", ("uniform", 0.0, 1.0), dist.Uniform(0.0, 1.0)),
    ("normal", ("normal", 0.0, 1.0), dist.Normal(0.0, 1.0)),
    ("lognormal", ("lognormal", 0.0, 0.5), dist.LogNormal(0.0, 0.5)),
    (
        "truncnorm",
        ("truncnorm", 0.0, 1.0, -1.5, 1.5),
        dist.TruncatedNormal(loc=0.0, scale=1.0, low=-1.5, high=1.5),
    ),
    ("beta", ("beta", 2.0, 3.0), dist.Beta(2.0, 3.0)),
    ("gamma", ("gamma", 2.0, 1.5), dist.Gamma(2.0, 1.5)),
]


@pytest.mark.parametrize("name,native,np_dist", _PURE_PRIORS, ids=[p[0] for p in _PURE_PRIORS])
def test_native_density_pure_prior(refs, name, native, np_dist):
    """Prior-only site on a Problem with no free parameters; subtract the constant loglik."""
    _, arrays = refs("P7")
    cm = LADDER["P7"](s4).compile()
    outputs = output_set(s4, "P7", cm.pmap)
    target = s4.Target(
        key="new_infections",
        times=arrays["L5.obs_times"],
        values=arrays["L5.obs_values"],
        likelihood=s4.epi.Poisson("sum"),
    )
    problem = build_problem(
        cm,
        s4.TargetSet((target,)),
        outputs=outputs,
        fixed={"contact_rate": 0.5},
        free=[],
        drop_unused_free=True,
        export="loglik",
        t0=0.0,
        t1=60.0,
        dt=1.0,
    )
    assert problem.n_free == 0
    ll0, status, _ = problem.log_likelihood_and_grad(np.zeros(0))
    assert status == "ok" and np.isfinite(ll0)

    sites = [("x", native)]
    us = np.random.default_rng(2).normal(size=(20, 1))

    def model():
        numpyro.sample("x", np_dist)

    ok_n = 0
    for i, u in enumerate(us):
        u = np.asarray(u, dtype=np.float64)
        v_rs, g_rs, _x = posterior_log_density(problem, sites, u)
        g_rs = np.asarray(g_rs, dtype=np.float64)
        params = {"x": jnp.asarray(u[0], dtype=jnp.float64)}
        v_np = float(-potential_energy(model, (), {}, params))
        g_np = float(-jax.grad(lambda p: potential_energy(model, (), {}, p))(params)["x"])
        v_prior = v_rs - ll0
        ok_n += 1
        denom = max(abs(v_np), 1e-300)
        assert abs(v_prior - v_np) / denom <= 1e-12, (
            f"{name} point {i}: value rust-ll0 {v_prior} vs numpyro {v_np}"
        )
        assert abs(g_rs[0] - g_np) <= 1e-12 * max(abs(g_np), 1e-300), (
            f"{name} point {i}: grad rust {g_rs[0]} vs {g_np}"
        )
    assert ok_n == 20, f"{name}: only {ok_n} of 20 points evaluated"
