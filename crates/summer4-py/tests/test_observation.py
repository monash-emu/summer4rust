"""Card X4: the ``observation=`` keyword of ``CompiledModel.run`` and ``build_problem``, and the
hidden accumulator saves (``docs/specs/cumulative-outputs.md`` 2.2, 3.7 and 6.7).

The decay model has one state, an exit flow ``out`` at rate ``k`` and no entry, so the flow mass
``out`` integrates to ``1 - exp(-k t)`` from ``y0 = [1]``.
"""

from __future__ import annotations

import numpy as np
import pytest
import summer4rust as s4
from models import LADDER
from summer4rust import (
    Everything,
    ExitFlow,
    FlowMass,
    FlowModel,
    OutputSet,
    Param,
    Property,
    PropertyMap,
)
from summer4rust import epi as s4epi
from summer4rust._native import build_problem

K = 0.5
RUN = dict(t0=0.0, t1=20.0, dt=1.0)
RTOL, ATOL = 1e-6, 1e-9
HIDDEN = "__cumulative"


def _decay():
    state = Property("state", ("A",))
    m = FlowModel(PropertyMap.from_property(state))
    m.add_flow(ExitFlow("out", Everything(), Param("k")))
    m.set_initial_population({state["A"]: 1.0})
    return m.compile()


def _outputs():
    o = OutputSet()
    o["rate"] = FlowMass("out").sum_by()
    o["inc"] = o.ref("rate").integrate_intervals()
    return o


def _truth_increments():
    t = np.arange(0.0, 21.0)
    truth = 1.0 - np.exp(-K * t)
    return np.diff(truth), truth[1:]


def test_run_observation():
    cm = _decay()
    params = {"k": K}
    y0 = np.array([1.0])
    inc, truth_t = _truth_increments()

    exact = cm.run(params, y0, observation="exact", outputs=_outputs(), **RUN)
    err = np.abs(exact["inc"].array() - inc)
    assert np.all(err <= 10 * (ATOL + RTOL * np.abs(inc)))

    trap = cm.run(params, y0, observation="trapezoid", outputs=_outputs(), **RUN)
    rate = trap["rate"].array()
    expected = 0.5 * (rate[:-1] + rate[1:]) * RUN["dt"]
    assert np.array_equal(trap["inc"].array(), expected)

    default = cm.run(params, y0, outputs=_outputs(), **RUN)
    assert np.array_equal(default["inc"].array(), exact["inc"].array())
    none = cm.run(params, y0, observation=None, outputs=_outputs(), **RUN)
    assert np.array_equal(none["inc"].array(), exact["inc"].array())


def test_observation_errors():
    cm = _decay()
    with pytest.raises(ValueError) as e:
        cm.run({"k": K}, np.array([1.0]), observation="x", outputs=_outputs(), **RUN)
    assert str(e.value) == "observation must be 'exact' or 'trapezoid', got 'x'."
    with pytest.raises(ValueError) as e:
        cm.run({"k": K}, np.array([1.0]), observation=1, outputs=_outputs(), **RUN)
    assert str(e.value) == "observation must be 'exact' or 'trapezoid', got int."


def test_hidden_keys():
    cm = _decay()
    outputs = _outputs()
    plan = outputs.plan()
    hidden = [k for k in plan.requests if k.endswith(HIDDEN)]
    assert hidden, "the exact plan lists hidden FlowCumulative requests"
    res = cm.run({"k": K}, np.array([1.0]), save=plan, **RUN)
    assert not any(k.endswith(HIDDEN) for k in res.keys())
    # arrays is always empty in this release; guard the hidden-key rule if it gains entries.
    assert dict(res.arrays) == {}
    assert not any(k.endswith(HIDDEN) for k in res)
    for k in hidden:
        assert k not in res
        with pytest.raises(KeyError):
            res[k]
    assert len(res) == len(res.keys())
    assert np.asarray(res.final_state.data).size == 1
    evaluated = cm.run({"k": K}, np.array([1.0]), outputs=outputs, **RUN)
    assert not any(k.endswith(HIDDEN) for k in evaluated.keys())
    assert np.asarray(evaluated.final_state.data).size == 1


def _p7_outputs():
    o = OutputSet()
    o["new_infections"] = FlowMass("infection").sum_by().integrate_intervals()
    return o


def test_build_problem_observation():
    cm = LADDER["P7"](s4).compile()
    target = s4.Target(
        key="new_infections",
        times=np.arange(5.0, 61.0, 5.0),
        values=np.full(12, 100.0),
        likelihood=s4epi.Poisson("sum"),
    )
    targets = s4.TargetSet((target,))
    run = dict(t0=0.0, t1=60.0, dt=1.0)
    theta = np.array([0.5])

    problem = build_problem(
        cm, targets, outputs=_p7_outputs(), observation="trapezoid", **run
    )
    ll_problem, status, _ = problem.log_likelihood_and_grad(theta)
    assert status == "ok"

    def bayes(**extra):
        return s4epi.BayesianModel(
            cm,
            {},
            [s4epi.Uniform("contact_rate", 0.1, 1.5)],
            targets,
            outputs=_p7_outputs(),
            run_kwargs={**run, **extra},
        )

    ll_bayes, _ = bayes(observation="trapezoid").log_likelihood_and_grad({"contact_rate": 0.5})
    assert ll_problem == ll_bayes
    ll_default, _ = bayes().log_likelihood_and_grad({"contact_rate": 0.5})
    assert abs(ll_default - ll_bayes) > 1e-9


def test_build_problem_hidden_export_name():
    cm = LADDER["P7"](s4).compile()
    target = s4.Target(
        key="new_infections",
        times=np.arange(5.0, 61.0, 5.0),
        values=np.full(12, 100.0),
        likelihood=s4epi.Poisson("sum"),
    )
    targets = s4.TargetSet((target,))
    run = dict(t0=0.0, t1=60.0, dt=1.0)
    with pytest.raises(KeyError, match="OutputSet has no output"):
        build_problem(
            cm,
            targets,
            outputs=_p7_outputs(),
            export="outputs",
            export_names=["new_infections__cumulative"],
            **run,
        )
