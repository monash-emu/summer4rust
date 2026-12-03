"""Card Y4 (no JAX): ``Target``/``TargetSet``, the native ``Problem`` and ``BayesianModel``'s
native log-likelihood and gradient against the exported L5 reference and truth (decision 0005),
the failure rule and the refusal of hard thresholds."""

from __future__ import annotations

import numpy as np
import pytest
import summer4rust as s4
from ladder_runs import output_set
from models import LADDER
from p7_calibration import POINTS, build, check_against_reference


@pytest.fixture
def p7(refs):
    meta, arrays = refs("P7")
    return meta, arrays, build(s4, arrays)


def test_l5_value_and_gradient_from_python(p7):
    meta, arrays, bm = p7
    assert bm.prior_names() == ("contact_rate",)
    for i, x in enumerate(POINTS):
        assert arrays["L5.theta"][i, 0] == x
        value, grads = bm.log_likelihood_and_grad({"contact_rate": x})
        assert set(grads) == {"contact_rate"}
        check_against_reference(value, float(grads["contact_rate"]), i, arrays, meta, f"theta {x}")


def test_problem_methods_agree(p7):
    _, _, bm = p7
    pr = bm.problem
    assert pr.n_free == 1 and pr.export_len == 1 and pr.export == "loglik"
    assert pr.param_paths() == [(("contact_rate",), ())]
    thetas = np.array([[0.3], [0.5], [0.9]])
    vals, ok = pr.forward_batch(thetas)
    assert vals.shape == (3, 1) and ok.tolist() == [1.0, 1.0, 1.0]
    cot = np.array([[1.0], [2.0], [-0.5]])
    bar = pr.vjp_batch(thetas, cot)
    for i in range(3):
        v, st, g = pr.log_likelihood_and_grad(thetas[i])
        assert st == "ok"
        assert v == vals[i, 0]
        assert bar[i, 0] == cot[i, 0] * g[0]


def test_shape_errors(p7):
    pr = p7[2].problem
    with pytest.raises(ValueError, match=r"thetas must have shape \(B, 1\), got \(3, 2\)"):
        pr.forward_batch(np.zeros((3, 2)))
    with pytest.raises(ValueError, match=r"cot must have shape \(2, 1\), got \(2, 3\)"):
        pr.vjp_batch(np.zeros((2, 1)), np.zeros((2, 3)))


def test_failed_solve_is_minus_1e30_with_zero_gradient(refs):
    _, arrays = refs("P7")
    bm = build(s4, arrays, max_steps=5)
    value, grads = bm.log_likelihood_and_grad({"contact_rate": 0.5})
    assert value == -1e30
    assert grads["contact_rate"] == 0.0
    v, status, g = bm.problem.log_likelihood_and_grad(np.array([0.5]))
    assert (v, status, g.tolist()) == (-1e30, "max_steps_reached", [0.0])
    vals, ok = bm.problem.forward_batch(np.array([[0.5]]))
    assert ok.tolist() == [0.0] and vals[0, 0] == -1e30


def test_missing_parameter_is_a_key_error(p7):
    with pytest.raises(KeyError, match="Parameters have no field"):
        p7[2].log_likelihood_and_grad({})


def test_constructor_checks(refs):
    _, arrays = refs("P7")
    bm = build(s4, arrays)
    with pytest.raises(TypeError, match="preprocess"):
        s4.epi.BayesianModel(bm.compiled, {}, bm.priors, bm.targets, preprocess=lambda p: p)
    with pytest.raises(ValueError, match="must not include save="):
        build(s4, arrays, save=s4.SavePlan())
    with pytest.raises(ValueError, match="Duplicate prior name 'contact_rate'"):
        s4.epi.BayesianModel(
            bm.compiled, {}, [*bm.priors, s4.epi.Uniform("contact_rate", 0.2, 1.0)], bm.targets, outputs=bm.outputs, run_kwargs=bm.run_kwargs
        )
    with pytest.raises(ValueError, match="likelihood must be 'rust' or 'numpyro', got 'jax'"):
        s4.epi.BayesianModel(bm.compiled, {}, bm.priors, bm.targets, likelihood="jax")


def _numpyro_bm(refs):
    _, arrays = refs("P7")
    bm = build(s4, arrays)
    return bm, s4.epi.BayesianModel(
        bm.compiled,
        {},
        bm.priors,
        bm.targets,
        outputs=bm.outputs,
        run_kwargs=bm.run_kwargs,
        likelihood="numpyro",
    )


def test_numpyro_mode_exports_the_targets_and_has_the_same_native_gradient(refs):
    bm, bn = _numpyro_bm(refs)
    pr = bn.problem
    assert pr.export == "targets" and pr.export_len == len(bm.targets.targets[0].times)
    for x in POINTS:
        a = bm.log_likelihood_and_grad({"contact_rate": x})
        b = bn.log_likelihood_and_grad({"contact_rate": x})
        assert a[0] == b[0] and a[1]["contact_rate"] == b[1]["contact_rate"]


def test_vjp_of_the_targets_export_with_the_poisson_cotangent_is_the_loglik_gradient(refs):
    bm, bn = _numpyro_bm(refs)
    obs = bn.targets.targets[0].values
    thetas = np.array([[0.3], [0.5], [0.9]])
    pred, ok = bn.problem.forward_batch(thetas)
    assert ok.tolist() == [1.0] * 3
    cot = obs[None, :] / pred - 1.0
    bar = bn.problem.vjp_batch(thetas, cot)
    for i in range(3):
        _, _, g = bm.problem.log_likelihood_and_grad(thetas[i])
        assert abs(bar[i, 0] - g[0]) <= 1e-10 * max(1.0, abs(g[0]))


def test_taped_forward_feeds_vjp_without_changing_values(refs):
    bm, bn = _numpyro_bm(refs)
    thetas = np.array([[0.3], [0.5], [0.9], [0.5]])
    pred, ok = bn.problem.forward_batch(thetas)
    tpred, tok = bn.problem.forward_taped_batch(thetas)
    assert np.array_equal(pred, tpred) and np.array_equal(ok, tok)
    cot = np.cos(np.arange(pred.size, dtype=float)).reshape(pred.shape)
    hit = bn.problem.vjp_batch(thetas, cot)
    # a fresh problem has an empty tape cache: the same answer, bit for bit
    _, bn2 = _numpyro_bm(refs)
    assert np.array_equal(hit, bn2.problem.vjp_batch(thetas, cot))
    # the loglik export's value and gradient together
    v, okg, g = bm.problem.forward_grad_batch(thetas)
    assert okg.tolist() == [1.0] * 4
    for i in range(4):
        v1, _, g1 = bm.problem.log_likelihood_and_grad(thetas[i])
        assert v[i, 0] == v1 and g[i, 0] == g1[0]


def test_vjp_of_the_outputs_export_matches_finite_differences(refs):
    from summer4rust._native import build_problem

    bm, _ = _numpyro_bm(refs)
    pr = build_problem(
        bm.compiled,
        bm.targets,
        **{**bm.run_kwargs, "rtol": 1e-12, "atol": 1e-14},
        outputs=bm.outputs,
        free=[("contact_rate",)],
        export="outputs",
        export_names=["new_infections"],
    )
    m = pr.export_len
    cot = np.sin(np.arange(m, dtype=float))[None, :]
    x, h = 0.5, 1e-3

    def f(t):
        return float(pr.forward_batch(np.array([[t]]))[0][0] @ cot[0])

    fd = (8 * (f(x + h) - f(x - h)) - (f(x + 2 * h) - f(x - 2 * h))) / (12 * h)
    g = pr.vjp_batch(np.array([[x]]), cot)[0, 0]
    # tight tolerances: the discretised-solve gradient is the derivative to about 1e-5
    assert abs(g - fd) <= 1e-5 * max(1.0, abs(fd))


def test_prior_valued_scale_becomes_a_site(refs):
    _, arrays = refs("P7")
    cm = LADDER["P7"](s4).compile()
    sd = s4.epi.Uniform("sd", 1.0, 50.0)
    t = s4.Target(
        key="new_infections",
        times=arrays["L5.obs_times"],
        values=arrays["L5.obs_values"],
        likelihood=s4.epi.NormalLikelihood(sd),
    )
    bm = s4.epi.BayesianModel(
        cm,
        {},
        [s4.epi.Uniform("contact_rate", 0.1, 1.5)],
        s4.TargetSet([t]),
        outputs=output_set(s4, "P7", cm.pmap),
        run_kwargs=dict(t0=0.0, t1=60.0, dt=1.0),
    )
    assert bm.prior_names() == ("contact_rate", "sd")
    v, g = bm.log_likelihood_and_grad({"contact_rate": 0.5, "sd": 10.0})
    assert np.isfinite(v) and g["sd"] != 0.0

    def f(s):
        return bm.log_likelihood_and_grad({"contact_rate": 0.5, "sd": s})[0]

    fd = (f(10.0 + 1e-4) - f(10.0 - 1e-4)) / 2e-4
    assert abs(g["sd"] - fd) <= 1e-5 * max(1.0, abs(fd))


def _hard_model():
    state = s4.Property("state", ("S", "I"))
    m = s4.FlowModel(s4.PropertyMap.from_property(state))
    rate = s4.hard.where_(s4.hard.gt(s4.Time(), s4.Param("t_on")), 0.2, 0.0)
    m.add_flow(s4.TransitionFlow("f", state["S"], state["I"], rate))
    m.set_initial_population({state["S"]: 10.0})
    return state, m.compile()


def test_hard_thresholds_are_refused_unless_opted_in():
    state, cm = _hard_model()
    t = s4.Target(
        key="inf",
        times=[1.0, 2.0],
        values=[1.0, 2.0],
        quantity=s4.Compartments(where=state["I"]),
        likelihood=s4.epi.Poisson(),
    )
    args = (s4.TargetSet([t]),)
    kw = dict(run_kwargs=dict(t0=0.0, t1=5.0, dt=1.0))
    priors = [s4.epi.Uniform("t_on", 0.0, 5.0)]
    with pytest.raises(ValueError, match="hard conditions on parameters"):
        s4.epi.BayesianModel(cm, {}, priors, *args, **kw)
    s4.epi.BayesianModel(cm.allow_hard_conditions(), {}, priors, *args, **kw)


def test_likelihood_validation():
    with pytest.raises(ValueError, match="Unknown likelihood aggregate 'median'. Known: 'mean', 'sum'"):
        s4.epi.Poisson("median")
    nl = s4.epi.NormalLikelihood.from_tolerance(np.array([10.0, -20.0]), 10.0)
    assert nl.sd == pytest.approx(0.10 * 15.0 / 1.96)
