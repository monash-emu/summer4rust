"""Card D1b (spec perf-phase-d.md section 5.7): ``Problem.freeze_step_grid`` / ``clear_step_grid``
/ ``step_grid_stats`` on the two-state kinked model of ``test_jumps.py`` with ``jumps="auto"``.
No JAX.
"""

from __future__ import annotations

import numpy as np
import pytest
import summer4rust as s4
from summer4rust import timevarying as tv
from summer4rust._native import build_problem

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


def _problem():
    out = s4.OutputSet()
    out["new_infections"] = s4.FlowMass("infection").sum_by()
    target = s4.Target(
        key="new_infections",
        times=np.array([4.0, 8.0, 12.0, 16.0, 20.0]),
        values=np.array([60.0, 90.0, 70.0, 40.0, 25.0]),
        likelihood=s4.epi.Poisson("sum"),
    )
    return build_problem(
        _compiled(),
        s4.TargetSet((target,)),
        outputs=out,
        free=["beta"],
        y0=np.array([900.0, 100.0]),
        jumps="auto",
        **RUN,
    )


def test_freeze_step_grid_replays_at_recording_point():
    pr = _problem()
    theta = np.array([1.0])
    v0, st0, g0 = pr.log_likelihood_and_grad(theta)
    assert st0 == "ok"
    n = pr.freeze_step_grid(theta)
    assert isinstance(n, int) and n > 0
    assert pr.step_grid_stats()["steps"] == n
    v1, st1, g1 = pr.log_likelihood_and_grad(theta)
    assert st1 == "ok"
    assert v1 == v0
    assert np.array_equal(g1, g0)
    after = pr.step_grid_stats()
    assert after["calls"] >= 1
    assert after["calls_over_tol"] == 0
    pr.clear_step_grid()
    assert pr.step_grid_stats()["steps"] is None


def test_freeze_step_grid_shape_error():
    pr = _problem()
    with pytest.raises(ValueError, match=r"theta must have shape \(1,\), got \(2\)"):
        pr.freeze_step_grid(np.array([1.0, 2.0]))
