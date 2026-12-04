"""Card SJ4: the ``jumps=`` keyword of ``CompiledModel.run`` and ``build_problem``
(``docs/specs/jump-times.md`` 4.2 and 6.8; decision D-sj-1).

A two-state model whose infection rate is ``beta * linear(Time(), knots, values)`` has a kink at
every knot. ``jumps="auto"`` (the default) tells the adaptive controller where they are;
``jumps="off"`` takes the step sequence summer4 takes.
"""

from __future__ import annotations

import numpy as np
import pytest
import summer4rust as s4
from summer4rust import timevarying as tv

KNOTS = [float(k) for k in range(0, 22, 2)]
VALUES = [0.02, 0.6, 0.05, 0.7, 0.03, 0.8, 0.02, 0.6, 0.05, 0.7, 0.03]
RUN = dict(t0=0.0, t1=20.0, dt=0.1)


def _compiled():
    state = s4.Property("state", ("S", "I"))
    m = s4.FlowModel(s4.PropertyMap.from_property(state))
    rate = s4.Param("beta") * tv.linear(s4.Time(), KNOTS, VALUES)
    m.add_flow(s4.TransitionFlow("infection", state["S"], state["I"], rate))
    m.set_initial_population({state["S"]: 1000.0})
    return m.compile()


@pytest.fixture(scope="module")
def cm():
    return _compiled()


def _y0():
    return np.array([900.0, 100.0])


def _steps(res):
    return res.solver.num_accepted_steps, res.solver.num_rejected_steps


def test_default_is_auto(cm):
    p = {"beta": 1.0}
    default = cm.run(p, _y0(), **RUN)
    auto = cm.run(p, _y0(), jumps="auto", **RUN)
    off = cm.run(p, _y0(), jumps="off", **RUN)
    assert _steps(default) == _steps(auto)
    # Measured on this model: auto 52 / 11, off 69 / 88 (accepted / rejected).
    assert auto.solver.num_rejected_steps <= 15
    assert off.solver.num_rejected_steps >= 60
    assert np.asarray(default["compartments"].values).tobytes() == np.asarray(auto["compartments"].values).tobytes()


def test_jumps_errors(cm):
    with pytest.raises(ValueError) as e:
        cm.run({"beta": 1.0}, _y0(), jumps="on", **RUN)
    assert str(e.value) == "jumps must be 'auto' or 'off', got 'on'."
    with pytest.raises(TypeError) as e:
        cm.run({"beta": 1.0}, _y0(), jumps=1, **RUN)
    assert str(e.value) == "jumps must be 'auto' or 'off', got int."


def test_euler_ignores_jumps(cm):
    kw = dict(t0=0.0, t1=20.0, dt=0.05, solver="euler")
    a = cm.run({"beta": 1.0}, _y0(), jumps="auto", **kw)["compartments"].values
    b = cm.run({"beta": 1.0}, _y0(), jumps="off", **kw)["compartments"].values
    assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def _bayes(**run_kwargs):
    out = s4.OutputSet()
    out["new_infections"] = s4.FlowMass("infection").sum_by()
    target = s4.Target(
        key="new_infections",
        times=np.array([4.0, 8.0, 12.0, 16.0, 20.0]),
        values=np.array([60.0, 90.0, 70.0, 40.0, 25.0]),
        likelihood=s4.epi.Poisson("sum"),
    )
    return s4.epi.BayesianModel(
        _compiled(),
        {},
        [s4.epi.Uniform("beta", 0.1, 3.0)],
        s4.TargetSet((target,)),
        outputs=out,
        run_kwargs={**RUN, **run_kwargs},
    )


def test_build_problem_jumps():
    theta = np.array([1.0])
    ll = {}
    for name, kw in (("default", {}), ("auto", {"jumps": "auto"}), ("off", {"jumps": "off"})):
        v, st, _ = _bayes(**kw).problem.log_likelihood_and_grad(theta)
        assert st == "ok"
        ll[name] = v
    assert ll["default"] == ll["auto"]
    assert ll["off"] != ll["auto"]
    # `BayesianModel` forwards the keyword to `build_problem` unchanged.
    v_off = _bayes(jumps="off").log_likelihood_and_grad({"beta": 1.0})[0]
    assert v_off == ll["off"]
    with pytest.raises(ValueError, match="jumps must be 'auto' or 'off', got 'on'."):
        _bayes(jumps="on")
