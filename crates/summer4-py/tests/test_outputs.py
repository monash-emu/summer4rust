"""Card Y3: ``run``, ``SavePlan``, ``Output``, ``OutputSet``, frames and arrays, from Python.

Ported from summer4's ``test_results.py``, ``test_saveplan_ts_grid.py``, ``test_output_set.py``,
``test_sum_by.py`` and ``test_time_free_outputs.py`` (see the "Not ported" list at the end of the
file). Cases that need JAX (``jit``, ``grad``), ``Result.to_frame``, ``defer``, targets, epochs or
hand-built ``Result`` objects are skipped: they have no counterpart in this release.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest
import summer4rust as s4
from summer4rust import (
    EVERYTHING,
    Compartments,
    FlowMass,
    FlowModel,
    Output,
    OutputSet,
    Param,
    Property,
    PropertyData,
    PropertyMap,
    SavedExpr,
    SavePlan,
    SaveRequest,
    Split,
    TransitionFlow,
    tanh,
)
from summer4rust.epi import ForceOfInfection  # noqa: E402
from summer4rust.frames import frame_columns  # noqa: E402

STATE = Property("state", ("S", "I", "R"))
AGE = Property("age", ("child", "adult"))
RUN = dict(t0=0.0, t1=70.0, dt=1.0, solver="euler")
PARAMS = {"contact_rate": 0.2, "recovery_time": 20.0}


def _trapezoid(y, t):
    return np.sum((y[:-1] + y[1:]) * 0.5 * np.diff(t)[(...,) + (None,) * (y.ndim - 1)], axis=0)


def _model():
    model = FlowModel(PropertyMap.from_property(STATE).stratify(AGE))
    foi = ForceOfInfection("foi", infectious=STATE["I"], contact_rate=Param("contact_rate"))
    model.add_flow(TransitionFlow("infection", STATE["S"], STATE["I"], foi))
    model.add_flow(TransitionFlow("recovery", STATE["I"], STATE["R"], 1.0 / Param("recovery_time")))
    model.set_initial_population(
        {AGE["child"]: 1000.0, AGE["adult"]: 1500.0},
        [Split(STATE, {"S": 0.9, "I": 0.1, "R": 0.0})],
    )
    return model.compile()


def _solve(outputs, params=None, observation=None):
    cm = _model()
    params = PARAMS if params is None else params
    if observation is not None:
        # ``plan`` and ``evaluate`` use the default (exact) mode; the keyword is on ``run``.
        return cm.run(params, outputs=outputs, observation=observation, **RUN)
    result = cm.run(params, save=outputs.plan(), **RUN)
    return outputs.evaluate(result, params)


def _series(values, t0=0.0):
    values = np.asarray(values, dtype=np.float64)
    return Output(np.arange(values.shape[0], dtype=np.float64) + t0, values, ("time",))


# --- SavePlan, SaveRequest, quantities -----------------------------------------------------


def test_everything_is_the_empty_plan():
    assert EVERYTHING == SavePlan()
    assert dict(EVERYTHING.requests) == {}
    assert EVERYTHING.ts is None
    assert EVERYTHING.dense is False and EVERYTHING.solver_stats is True


def test_plan_equality_hash_and_fields():
    a = SavePlan(requests={"c": SaveRequest(Compartments(), ts=[0.0, 2.0])}, ts=[0.0, 1.0])
    b = SavePlan(requests={"c": SaveRequest(Compartments(), ts=[0.0, 2.0])}, ts=[0.0, 1.0])
    assert a == b and hash(a) == hash(b)
    assert a != SavePlan(requests={"c": SaveRequest(Compartments())}, ts=[0.0, 1.0])
    np.testing.assert_array_equal(a.requests["c"].ts, [0.0, 2.0])
    np.testing.assert_array_equal(a.ts, [0.0, 1.0])
    assert a.requests["c"].what == Compartments()
    assert SavePlan(requests={"f": FlowMass("a")}).flow_reads() == frozenset({"a"})
    assert SavePlan(requests={"f": FlowMass(("a", "b"))}).flow_reads() == frozenset({"a", "b"})


def test_unsupported_plan_options_are_refused():
    with pytest.raises(NotImplementedError, match="N23"):
        SavePlan(dense=True)
    with pytest.raises(NotImplementedError, match="N23"):
        SavePlan(solver_stats=False)


def test_quantity_equality_and_fields():
    assert Compartments(where=STATE["I"]) == Compartments(where=STATE["I"])
    assert Compartments(where=STATE["I"]) != Compartments()
    assert FlowMass("a") == FlowMass(("a",))
    assert FlowMass("a", group_by=(AGE, "source")) != FlowMass("a")
    with pytest.raises(ValueError, match="at least one flow"):
        FlowMass(())
    with pytest.raises(ValueError, match="repeats a name"):
        FlowMass(("a", "a"))
    with pytest.raises(TypeError, match="Unknown quantity"):
        SaveRequest(1.0)
    with pytest.raises(TypeError, match="needs a rate expression"):
        SavedExpr(1.0)


def test_group_by_at_save_time():
    cm = _model()
    plan = SavePlan(
        requests={
            "by_age": SaveRequest(Compartments(group_by=AGE)),
            "mass": SaveRequest(FlowMass("infection", group_by=(AGE, "dest"))),
        }
    )
    res = cm.run(PARAMS, save=plan, **RUN)
    assert res["by_age"].dims == ("time", "group")
    assert res["by_age"].array().shape == (71, 2)
    assert res["mass"].array().shape == (71, 2)
    np.testing.assert_allclose(res["by_age"].array()[0], [1000.0, 1500.0])


# --- run ------------------------------------------------------------------------------------


def test_run_returns_everything_by_default():
    res = _model().run(PARAMS, **RUN)
    assert list(res.keys()) == ["compartments", "infection", "recovery", "foi"]
    assert "compartments" in res and "nope" not in res
    assert len(res) == 4
    assert res["compartments"].array().shape == (71, 6)
    assert res["infection"].dims == ("time", "edge")
    np.testing.assert_array_equal(res.times.values, np.arange(71.0))
    assert res.final_time == 70.0
    assert res.final_state.data.shape == (6,)
    assert res.arrays == {}
    with pytest.raises(KeyError, match="Unknown result key 'nope'"):
        res["nope"]


@pytest.mark.parametrize("solver", ["euler", "tsit5"])
def test_plan_ts_is_the_save_grid(solver):
    state = Property("state", ("S", "I"))
    model = FlowModel(PropertyMap.from_property(state))
    model.add_flow(TransitionFlow("infect", state["S"], state["I"], 0.1))
    cm = model.compile()
    ts = np.linspace(0.0, 40.0, 81)
    plan = SavePlan(
        requests={
            "comp": SaveRequest(Compartments()),
            "flow": SaveRequest(FlowMass(flow="infect")),
        },
        ts=ts,
    )
    res = cm.run({}, np.array([1.0, 0.0]), t0=0.0, t1=40.0, dt=0.1, save=plan, solver=solver)
    for key in ("comp", "flow"):
        np.testing.assert_allclose(res[key].times.values, ts)
        assert res[key].array().shape[0] == ts.size
    np.testing.assert_allclose(res.times.values, ts)
    np.testing.assert_allclose(res["comp"].array()[:, 0], np.exp(-0.1 * ts), rtol=2e-2)


def test_request_ts_still_overrides_plan_ts():
    state = Property("state", ("S", "I"))
    model = FlowModel(PropertyMap.from_property(state))
    model.add_flow(TransitionFlow("infect", state["S"], state["I"], 0.1))
    plan = SavePlan(
        requests={
            "coarse": SaveRequest(Compartments()),
            "fine": SaveRequest(Compartments(), ts=np.linspace(0.0, 10.0, 101)),
        },
        ts=np.linspace(0.0, 10.0, 11),
    )
    res = model.compile().run(
        {}, np.array([1.0, 0.0]), t0=0.0, t1=10.0, dt=0.1, save=plan, solver="euler"
    )
    assert res["coarse"].times.values.size == 11
    assert res["fine"].times.values.size == 101


def test_window_rules():
    cm = _model()
    with pytest.raises(ValueError, match="exactly one of t1 or steps"):
        cm.run(PARAMS, t0=0.0, dt=1.0)
    with pytest.raises(ValueError, match="exactly one of t1 or steps"):
        cm.run(PARAMS, t0=0.0, t1=5.0, steps=5, dt=1.0)
    with pytest.raises(ValueError, match="dt must be > 0"):
        cm.run(PARAMS, t0=0.0, t1=5.0, dt=0.0)
    with pytest.raises(ValueError, match="t1 must be >= t0"):
        cm.run(PARAMS, t0=5.0, t1=0.0, dt=1.0)
    by_steps = cm.run(PARAMS, t0=2.0, steps=4, dt=0.5, solver="euler")
    np.testing.assert_allclose(by_steps.times.values, [2.0, 2.5, 3.0, 3.5, 4.0])
    assert by_steps.final_time == 4.0


def test_euler_and_tsit5_solver_info():
    cm = _model()
    e = cm.run(PARAMS, **RUN).solver
    assert (e.solver, e.num_steps, e.result_code, e.ok) == ("euler", 70, 0, True)
    assert e.num_accepted_steps is None and e.num_rejected_steps is None
    t = cm.run(PARAMS, t0=0.0, t1=70.0, dt=1.0).solver
    assert t.solver == "tsit5" and t.ok and t.result_code == 0
    assert t.num_steps == t.num_accepted_steps + t.num_rejected_steps
    assert t.max_steps == 70 * 64  # summer4's rule: max(4096, ceil((t1 - t0) / dt) * 64)
    assert t.dense is False and t.event is False
    assert cm.run(PARAMS, t0=0.0, t1=70.0, dt=1.0, max_steps=7000).solver.max_steps == 7000


def test_failed_solve_is_a_status_not_an_exception():
    cm = _model()
    res = cm.run(PARAMS, t0=0.0, t1=70.0, dt=1.0, max_steps=3)
    assert not res.solver.ok and res.solver.result_code == 1
    assert "maximum number of solver steps" in res.solver.message
    comp = res["compartments"].array()
    assert np.isfinite(comp[0]).all() and np.isinf(comp[-1]).all()
    with pytest.raises(RuntimeError, match="maximum number of solver steps"):
        cm.run(PARAMS, t0=0.0, t1=70.0, dt=1.0, max_steps=3, throw=True)


def test_final_state_continues_the_run():
    cm = _model()
    full = cm.run(PARAMS, **RUN)
    half = cm.run(PARAMS, t0=0.0, t1=35.0, dt=1.0, solver="euler")
    rest = cm.run(PARAMS, half.final_state, t0=half.final_time, t1=70.0, dt=1.0, solver="euler")
    np.testing.assert_allclose(rest.final_state.data, full.final_state.data, rtol=1e-12)
    assert isinstance(half.final_state, PropertyData)


def test_run_argument_errors():
    cm = _model()
    with pytest.raises(NotImplementedError, match="N25"):
        cm.run(PARAMS, epoch=object(), **RUN)
    with pytest.raises(TypeError, match="solver must be"):
        cm.run(PARAMS, **{**RUN, "solver": object()})
    with pytest.raises(TypeError, match="save must be a SavePlan"):
        cm.run(PARAMS, save={"a": Compartments()}, **RUN)
    with pytest.raises(TypeError, match="outputs must be an OutputSet"):
        cm.run(PARAMS, outputs=object(), **RUN)
    with pytest.raises(ValueError, match="rtol/atol apply to adaptive"):
        cm.run(PARAMS, t0=0.0, t1=1.0, dt=0.1, solver="euler", rtol=1e-3)
    with pytest.raises(KeyError, match="contact_rate"):
        cm.run({"recovery_time": 20.0}, **RUN)


def test_initial_state_is_property_data():
    y0 = _model().initial_state(PARAMS)
    assert isinstance(y0, PropertyData)
    assert y0.pmap.size == 6 and len(y0.labels()) == 6
    np.testing.assert_allclose(np.asarray(y0).sum(), 2500.0)
    np.testing.assert_allclose(y0.data[0], 900.0)
    assert y0.shape == (6,)


def test_run_with_outputs_equals_plan_then_evaluate():
    cm = _model()
    outputs = OutputSet()
    outputs["rate"] = FlowMass("infection").sum_by()
    outputs["total"] = outputs.ref("rate").integrate()
    direct = cm.run(PARAMS, outputs=outputs, **RUN)
    two_step = outputs.evaluate(cm.run(PARAMS, save=outputs.plan(), **RUN), PARAMS)
    assert list(direct.keys()) == list(two_step.keys()) == ["rate", "total"]
    np.testing.assert_array_equal(direct["rate"].array(), two_step["rate"].array())
    assert direct.solver.ok and direct.final_state is not None


# --- OutputSet ------------------------------------------------------------------------------


def test_plan_saves_leaves_only_and_dedups_specs():
    outputs = OutputSet()
    outputs["by_age"] = Compartments(where=STATE["I"])
    outputs["infected"] = Compartments(where=STATE["I"]).sum_by()
    outputs["population"] = Compartments().sum_by()
    outputs["prevalence"] = outputs.ref("infected") / outputs.ref("population")
    plan = outputs.plan()
    assert set(plan.requests) == {"by_age", "population"}
    assert plan.requests["by_age"].what == Compartments(where=STATE["I"])
    assert "prevalence" not in plan.requests and "infected" not in plan.requests


def test_several_leaves_in_one_expression_get_suffixed_keys():
    outputs = OutputSet()
    outputs["ratio"] = Compartments(where=STATE["I"]).sum_by() / Compartments().sum_by()
    assert set(outputs.plan().requests) == {"ratio", "ratio__2"}


def test_plan_keeps_existing_times_and_rejects_a_different_quantity():
    outputs = OutputSet()
    outputs["I"] = Compartments(where=STATE["I"])
    base = SavePlan(
        requests={"I": SaveRequest(Compartments(where=STATE["I"]), ts=np.array([0.0, 2.0]))}
    )
    merged = outputs.plan(base)
    np.testing.assert_array_equal(merged.requests["I"].ts, [0.0, 2.0])
    clash = SavePlan(requests={"I": SaveRequest(FlowMass("death"))})
    with pytest.raises(ValueError, match="already"):
        outputs.plan(clash)
    with pytest.raises(TypeError, match="save must be a SavePlan"):
        outputs.plan({})


def test_cycle_missing_ref_and_naming_errors():
    outputs = OutputSet()
    outputs["a"] = outputs.ref("b")
    outputs["b"] = outputs.ref("a") + 1.0
    with pytest.raises(ValueError, match="a -> b -> a"):
        outputs.plan()
    missing = OutputSet()
    missing["a"] = missing.ref("nope")
    with pytest.raises(KeyError, match="nope"):
        missing.plan()
    with pytest.raises(KeyError, match="OutputSet has no output 'zzz'"):
        missing["zzz"]
    with pytest.raises(ValueError, match="flow_values"):
        OutputSet(flow_values="x")


def test_assignment_rejects_a_constant():
    outputs = OutputSet()
    # summer4 raises TypeError("... save spec ..."); summer4rust says what is wrong with a number
    # (ValueError, "is a constant"): recorded in the card report as a message difference.
    with pytest.raises(ValueError, match="is a constant"):
        outputs["x"] = 1.0
    with pytest.raises(TypeError):
        outputs["x"] = "text"


def test_forward_ref_and_parameter_scale():
    outputs = OutputSet()
    outputs["scaled"] = 2.0 * outputs.ref("pop") * Param("scale")
    outputs["warped"] = outputs.ref("pop") * tanh(Param("s"))
    outputs["pop"] = Compartments().sum_by()
    cm = _model()
    res = cm.run(PARAMS, save=outputs.plan(), **RUN)
    named = outputs.evaluate(res, {**PARAMS, "scale": 2.0, "s": 0.0})
    pop = named["pop"].array()
    np.testing.assert_allclose(named["scaled"].array(), 4.0 * pop)
    np.testing.assert_allclose(named["warped"].array(), 0.0, atol=1e-9)
    assert list(named.keys()) == ["scaled", "warped", "pop"]
    # A different parameter value changes the result without a new solve.
    again = outputs.evaluate(res, {**PARAMS, "scale": 3.0, "s": 0.0})
    np.testing.assert_allclose(again["scaled"].array(), 6.0 * pop)
    # An evaluated result holds no raw saves.
    with pytest.raises(ValueError, match="no raw saves"):
        outputs.evaluate(named, {**PARAMS, "scale": 1.0, "s": 0.0})


def test_chain_on_a_quantity_is_an_expression():
    e = Compartments().sum_by()
    assert isinstance(e, s4.Expr) and s4.OutputExpr is s4.Expr
    assert e.stage == "post"
    assert Compartments().sum_by() == Compartments().sum_by()


def test_evaluate_matches_manual_output_algebra():
    cm = _model()
    outputs = OutputSet()
    outputs["by_age"] = Compartments(where=STATE["I"])
    outputs["infected"] = Compartments(where=STATE["I"]).sum_by()
    outputs["population"] = Compartments().sum_by()
    outputs["incidence"] = FlowMass("infection").sum_by().midpoint()
    outputs["prevalence"] = outputs.ref("infected") / outputs.ref("population")
    outputs["cum"] = outputs.ref("incidence").cumsum(start=2.0)
    outputs["scaled"] = outputs.ref("incidence") * Param("scale")

    params = {**PARAMS, "scale": 3.0}
    plan = outputs.plan(SavePlan())
    assert set(plan.requests) == {"by_age", "population", "incidence"}
    res = cm.run(params, save=plan, **RUN)
    # The solve stores the raw leaf under the first name that used the spec.
    assert res["population"].array().ndim == 2
    assert res["incidence"].array().ndim == 2

    named = outputs.evaluate(res, params)
    infected = res["by_age"].sum_by()
    population = res["population"].sum_by()
    raw = res["incidence"].sum_by().array()
    np.testing.assert_allclose(named["infected"].array(), infected.array())
    np.testing.assert_allclose(named["population"].array(), population.array())
    assert named["population"].array().ndim == 1
    mid = named["incidence"].array()
    assert mid[0] == pytest.approx(float(raw[0]))
    np.testing.assert_allclose(mid[1:], 0.5 * (raw[1:] + raw[:-1]))
    np.testing.assert_allclose(named["prevalence"].array(), infected.array() / population.array())
    cum = named["cum"].array()
    assert cum[1] == 0.0 and cum[2] == pytest.approx(mid[2])
    np.testing.assert_allclose(named["scaled"].array(), 3.0 * mid)
    # Hidden outputs and names=: only what is asked for (and what it reads) is computed.
    part = outputs.evaluate(res, params, names=["cum"])
    assert list(part.keys()) == ["cum"]
    np.testing.assert_array_equal(part["cum"].array(), cum)


def test_eager_post_ops_equal_the_output_set_path():
    cm = _model()
    outputs = OutputSet()
    outputs["by_age"] = FlowMass("infection").sum_by(AGE, side="dest")
    outputs["prev"] = Compartments(where=STATE["I"]).sum_by("age") / Compartments().sum_by("age")
    outputs["rate"] = FlowMass("infection").sum_by()
    outputs["cum"] = outputs.ref("rate").cumulative_integral()
    outputs["win"] = outputs.ref("rate").rolling(5, how="sum")
    outputs["tot"] = outputs.ref("rate").integrate()
    outputs["at"] = outputs.ref("rate").at(10.0)
    outputs["sub"] = Compartments().select(STATE["I"]).sum_by()
    plan = SavePlan(
        requests={
            "flow": SaveRequest(FlowMass("infection")),
            "comp": SaveRequest(Compartments()),
        }
    )
    res = cm.run(PARAMS, save=plan, **RUN)
    # Compared with trapezoid hand values (eager ops): observation="trapezoid",
    # docs/specs/cumulative-outputs.md section 5.1.
    named = cm.run(PARAMS, save=plan, outputs=outputs, observation="trapezoid", **RUN)
    flow, comp = res["flow"], res["comp"]
    eager = {
        "by_age": flow.sum_by(AGE, side="dest"),
        "prev": comp.select(STATE["I"]).sum_by("age") / comp.sum_by("age"),
        "rate": flow.sum_by(),
        "cum": flow.sum_by().cumulative_integral(),
        "win": flow.sum_by().rolling(5, how="sum"),
        "tot": flow.sum_by().integrate(),
        "at": flow.sum_by().at(10.0),
        "sub": comp.select(STATE["I"]).sum_by(),
    }
    for name, e in eager.items():
        np.testing.assert_allclose(
            np.asarray(named[name].array()), np.asarray(e.array()), rtol=1e-12, equal_nan=True,
            err_msg=name,
        )
        assert named[name].dims == e.dims, name


def test_outputset_requests_and_fan_out():
    outputs = OutputSet()
    outputs.compartments("infectious", STATE["I"], by=AGE)
    outputs.flow("incidence", "infection", by=[AGE], side="dest")
    outputs.aggregate("both", ["infectious", "incidence"])
    outputs.cumulative_integral("cum_incidence", "incidence")
    assert set(outputs.kept()) >= {"infectiousXage_child", "incidenceXage_adult", "both"}
    assert not any("[" in k for k in outputs.kept())
    assert any("[" in k for k in outputs.keys())
    named = _solve(outputs)
    child = named["infectiousXage_child"].array()
    adult = named["infectiousXage_adult"].array()
    np.testing.assert_allclose(child + adult, named["infectious"].array())
    np.testing.assert_allclose(child[0], 100.0)
    assert len(outputs) == len(list(outputs)) == len(outputs.keys())
    with pytest.raises(ValueError, match="at least one source"):
        outputs.aggregate("none", [])
    with pytest.raises(TypeError, match="not one string"):
        outputs.aggregate("none", "infectious")
    with pytest.raises(NotImplementedError, match="N21"):
        outputs.function("f", lambda x: x, "infectious")
    sub = outputs.subset(["infectious", "both"])
    assert sub.keys() == ("infectious", "both")
    with pytest.raises(KeyError, match="no outputs"):
        outputs.subset(["nope"])


def test_naming_templates_and_callables():
    outputs = OutputSet(naming="{name}_in_{age}")
    outputs.compartments("pop", by=AGE)
    assert {"pop_in_child", "pop_in_adult"} <= set(outputs.keys())
    calls = []

    def namer(name, traits):
        calls.append((name, tuple(t.name for t in traits)))
        return f"{name}__{traits[0].name}"

    named = OutputSet(naming=namer)
    named.compartments("pop", by=AGE)
    assert calls == [("pop", ("child",)), ("pop", ("adult",))]
    assert {"pop__child", "pop__adult"} <= set(named.keys())

    def broken(name, traits):
        raise RuntimeError("naming failed")

    with pytest.raises(RuntimeError, match="naming failed"):
        OutputSet(naming=broken).compartments("pop", by=AGE)
    with pytest.raises(ValueError, match="two strata"):
        OutputSet(naming="X").compartments("pop", by=AGE)
    with pytest.raises(KeyError, match="does not have"):
        OutputSet(naming="{nope}").compartments("pop", by=AGE)


# --- Output: sum_by, time-free outputs, arrays ------------------------------------------------


def test_sum_by_keeps_time_and_side_rules():
    res = _model().run(PARAMS, **RUN)
    comps = res["compartments"]
    assert comps.sum_by().dims == ("time",)
    np.testing.assert_allclose(comps.sum_by().array(), comps.array().sum(axis=-1))
    by_two = comps.sum_by(AGE, STATE)
    assert by_two.dims == ("time", "group")
    assert by_two.labels() == tuple(f"age={a}_state={s}" for a in AGE.traits for s in STATE.traits)
    with pytest.raises(ValueError, match="keeps time"):
        comps.sum_by().sum_by()
    with pytest.raises(ValueError, match="side"):
        res["recovery"].sum_by(AGE)
    with pytest.raises(ValueError, match="side"):
        comps.sum_by(AGE, side="source")
    with pytest.raises(ValueError, match="side"):
        comps.sum_by(side="source")
    with pytest.raises(ValueError, match="source"):
        res["recovery"].sum_by(AGE, side="middle")


def test_edge_sum_by_one_property():
    flow = _model().run(PARAMS, **RUN)["recovery"]
    mass = flow.array()
    by_age = flow.sum_by(AGE, side="source")
    np.testing.assert_allclose(by_age.array().sum(axis=-1), mass.sum(axis=-1), rtol=1e-6)
    assert by_age.dims == ("time", "group")


def test_select_on_compartments_and_edges():
    res = _model().run(PARAMS, **RUN)
    infectious = res["compartments"].select(STATE["I"])
    assert infectious.array().shape == (71, 2)
    assert infectious.labels() == ("state=I_age=child", "state=I_age=adult")
    mask = np.array([False, False, True, True, False, False])
    np.testing.assert_array_equal(
        res["compartments"].select(mask).array(), infectious.array()
    )
    edges = res["infection"].select(s4.Source(AGE["child"]))
    assert edges.array().shape == (71, 1)
    assert edges.labels() == ("state=S_age=child -> state=I_age=child",)


def test_time_free_outputs_broadcast_over_time():
    y = np.array([0.0, 1.0, 4.0, 9.0, 16.0, 25.0])
    rate = _series(y)
    share = rate / rate.integrate()
    total = _trapezoid(y, np.arange(6.0))
    np.testing.assert_allclose(share.array(), y / total)
    assert share.dims == ("time",)
    np.testing.assert_array_equal(share.times.values, np.arange(6.0))
    flipped = rate.integrate() / rate
    np.testing.assert_array_equal(flipped.times.values, np.arange(6.0))
    np.testing.assert_allclose(flipped.array()[1:], total / y[1:])
    np.testing.assert_allclose((rate - rate.at(2.0)).array(), y - 4.0)
    ratio = _series([1.0, 2.0, 3.0]).integrate() / _series([1.0, 2.0, 3.0]).at(0.0)
    assert ratio.dims == ()
    np.testing.assert_allclose(ratio.scalar(), 4.0)


def test_two_series_on_different_grids_still_raise():
    with pytest.raises(ValueError, match="time axes differ"):
        _series(np.ones(4)) + _series(np.ones(4), t0=1.0)


def test_lazy_share_of_the_whole_period_total_matches_eager():
    outputs = OutputSet()
    outputs["rate"] = FlowMass("infection").sum_by()
    outputs["total"] = outputs.ref("rate").integrate()
    outputs["share"] = outputs.ref("rate") / outputs.ref("total")
    outputs["inline"] = FlowMass("infection").sum_by() / FlowMass("infection").sum_by().integrate()
    # Trapezoid hand values: docs/specs/cumulative-outputs.md section 5.1.
    named = _solve(outputs, observation="trapezoid")
    rate = named["rate"].array()
    t = named["rate"].times.values
    expected = rate / _trapezoid(rate, t)
    np.testing.assert_allclose(named["share"].array(), expected, rtol=1e-6)
    np.testing.assert_allclose(named["inline"].array(), expected, rtol=1e-6)
    np.testing.assert_allclose(_trapezoid(expected, t), 1.0, rtol=1e-6)


def test_lazy_at_on_refs_and_save_specs():
    outputs = OutputSet()
    outputs["prev"] = Compartments(where=STATE["I"]).sum_by()
    outputs["at10"] = Compartments(where=STATE["I"]).sum_by().at(10.0)
    outputs["change"] = outputs.ref("prev") - outputs.ref("prev").at(10.0)
    named = _solve(outputs)
    prev = named["prev"].array()
    assert named["at10"].dims == ()
    np.testing.assert_allclose(named["at10"].scalar(), prev[10])
    np.testing.assert_allclose(named["change"].array(), prev - prev[10])


def test_per_age_over_all_age_total_keeps_the_labels():
    outputs = OutputSet()
    outputs["by_age"] = FlowMass("infection").sum_by(AGE, side="dest")
    outputs["share_of_all"] = outputs.ref("by_age") / outputs.ref("by_age").integrate().sum_by()
    outputs["attack_share"] = (
        outputs.ref("by_age").integrate() / outputs.ref("by_age").integrate().sum_by()
    )
    # Trapezoid hand values: docs/specs/cumulative-outputs.md section 5.1.
    named = _solve(outputs, observation="trapezoid")
    by_age = named["by_age"].array()
    t = named["by_age"].times.values
    total = _trapezoid(by_age.sum(axis=1), t)
    share = named["share_of_all"]
    assert share.dims == ("time", "group")
    assert isinstance(share.values, PropertyData)
    np.testing.assert_allclose(share.array(), by_age / total, rtol=1e-6)
    attack = named["attack_share"]
    assert attack.dims == ("group",)
    assert isinstance(attack.values, PropertyData)
    np.testing.assert_allclose(attack.array().sum(), 1.0, rtol=1e-6)


def test_at_times_on_a_time_free_output_raises():
    total = _series([1.0, 2.0, 3.0]).integrate()
    with pytest.raises(ValueError, match="reduced over time"):
        total.at_times([1.0])


def test_array_scalar_and_with_values():
    y = np.array([1.0, 2.0, 3.0])
    rate = _series(y)
    np.testing.assert_allclose(rate.array(), y)
    total = rate.integrate()
    np.testing.assert_allclose(total.scalar(), 4.0)
    with pytest.raises(ValueError, match="0-d output"):
        rate.scalar()
    back = rate.with_values(rate.array() / total.scalar())
    np.testing.assert_allclose(back.array(), (rate / total).array())
    np.testing.assert_array_equal(back.times.values, rate.times.values)
    with pytest.raises(ValueError, match=r"shape \(2,\)"):
        rate.with_values(np.ones(2))
    with pytest.raises(TypeError, match="not an Output"):
        rate.with_values(rate)


def test_array_unwraps_property_data_and_with_values_restores_the_labels():
    res = _model().run(PARAMS, **RUN)
    comps = res["compartments"]
    assert isinstance(comps.values, PropertyData)
    assert comps.values.pmap.size == 6
    doubled = comps.with_values(comps.array() * 2.0)
    assert isinstance(doubled.values, PropertyData)
    assert doubled.labels() == comps.labels()
    np.testing.assert_allclose(doubled.array(), 2.0 * comps.array())


def test_output_constructor_checks_shapes():
    with pytest.raises(ValueError, match="shape"):
        Output([0.0, 1.0, 2.0], np.ones(2), ("time",))
    o = Output([0.0, 1.0], np.ones(2), ("time",))
    assert o.dims == ("time",) and o.shape == (2,)
    assert o.labels() == ()
    assert not isinstance(o.values, PropertyData)


def test_algebra_and_numpy_dispatch():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    o = _series(y)
    np.testing.assert_allclose((o + 1.0).array(), y + 1.0)
    np.testing.assert_allclose((2.0 * o).array(), 2.0 * y)
    np.testing.assert_allclose((10.0 - o).array(), 10.0 - y)
    np.testing.assert_allclose((1.0 / o).array(), 1.0 / y)
    np.testing.assert_allclose((o ** 2).array(), y**2)
    np.testing.assert_allclose((-o).array(), -y)
    np.testing.assert_allclose(abs(-o).array(), y)
    np.testing.assert_allclose(np.exp(o).array(), np.exp(y))
    np.testing.assert_allclose(np.maximum(o, 2.5).array(), np.maximum(y, 2.5))
    np.testing.assert_allclose((np.float64(2.0) * o).array(), 2.0 * y)
    assert isinstance(np.exp(o), Output)
    with pytest.raises(TypeError):
        o + "x"
    comp = _model().run(PARAMS, **RUN)["compartments"]
    scaled = comp * np.arange(1.0, 7.0)
    np.testing.assert_allclose(scaled.array(), comp.array() * np.arange(1.0, 7.0))
    assert scaled.labels() == comp.labels()
    with pytest.raises(ValueError, match="broadcast"):
        comp * np.ones(4)


def test_time_axis_and_cumulative_ops():
    y = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    o = _series(y)
    np.testing.assert_allclose(o.cumsum().array(), np.cumsum(y))
    np.testing.assert_allclose(o.cumsum(start=2.0).array(), [0.0, 0.0, 1.0, 2.0, 3.0])
    np.testing.assert_allclose(o.cumulative_integral().array(), [0.0, 1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(o.integrate_intervals().array(), np.ones(4))
    np.testing.assert_allclose(o.integrate().array(), 4.0)
    np.testing.assert_allclose(o.integrate("simpson").array(), 4.0)
    np.testing.assert_allclose(o.at_times([0.5, 2.0]).array(), [1.0, 1.0])
    np.testing.assert_allclose(o.midpoint().array(), y)
    roll = o.rolling(2, how="sum").array()
    assert np.isnan(roll[0]) and roll[1] == 2.0
    with pytest.raises(ValueError, match="trapezoid"):
        o.cumulative_integral(method="simpson")
    assert len(o.times) == 5 and o.times.epoch is None


# --- arrays, frames, threads -------------------------------------------------------------------


def test_arrays_out_are_read_only_and_cached():
    res = _model().run(PARAMS, **RUN)
    out = res["compartments"]
    a, b = out.array(), out.array()
    assert not a.flags.writeable and not out.times.values.flags.writeable
    assert np.shares_memory(a, b)
    assert np.shares_memory(out.values.data, a)
    assert np.shares_memory(out.times.values, out.times.values)
    with pytest.raises(ValueError, match="read-only"):
        a[0, 0] = 1.0
    assert not res.final_state.data.flags.writeable
    assert not res.times.values.flags.writeable
    assert not out.sum_by().array().flags.writeable


def test_frame_columns_names():
    res = _model().run(PARAMS, **RUN)
    comps = res["compartments"]
    cols = frame_columns(comps)
    assert list(cols) == ["time", *comps.labels()]
    assert list(cols)[1] == "state=S_age=child"
    np.testing.assert_array_equal(cols["time"], np.arange(71.0))
    edge_cols = frame_columns(res["infection"])
    assert list(edge_cols)[1:] == [
        "state=S_age=child -> state=I_age=child",
        "state=S_age=adult -> state=I_age=adult",
    ]
    series = frame_columns(comps.sum_by())
    assert list(series) == ["time", "value"]
    by_age = frame_columns(res["infection"].sum_by(AGE, side="dest"))
    assert list(by_age) == ["time", "age=child", "age=adult"]
    free = frame_columns(comps.sum_by().integrate())
    assert list(free) == ["time", "v0"]
    row = frame_columns(comps.at(10.0))
    assert list(row) == ["time", *comps.labels()] and len(row["time"]) == 1
    bare = frame_columns(Output([0.0, 1.0], np.ones((2, 3)), ("time", "group")))
    assert list(bare) == ["time", "v0", "v1", "v2"]


def test_to_frame_and_to_pandas_need_their_libraries():
    pl = pytest.importorskip("polars")
    res = _model().run(PARAMS, **RUN)
    comps = res["compartments"]
    frame = comps.to_frame()
    assert isinstance(frame, pl.DataFrame)
    assert frame.columns == ["time", *comps.labels()]
    assert frame.height == 71
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    pdf = comps.to_pandas()
    assert pdf.index.name == "time" and list(pdf.columns) == list(comps.labels())


def test_runs_from_several_threads_agree():
    cm = _model()
    serial = cm.run(PARAMS, **RUN)["compartments"].array().copy()
    results, errors = [], []

    def work():
        try:
            results.append(cm.run(PARAMS, **RUN)["compartments"].array().copy())
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(results) == 4
    for r in results:
        np.testing.assert_array_equal(r, serial)


# Not ported from summer4 (no counterpart in this release):
#   test_results.py: ``describe`` / ``PlanDescription``, ``dense=True`` (N23), ``Epoch`` axes (N25),
#     ``Result`` as a pytree and ``jax.jit`` / ``vmap`` of ``run`` (JAX), ``Result.to_frame``
#     wide / long (not in the MVP surface), ``with_params``.
#   test_output_set.py: hand-built ``Result`` / ``Output(times=TimeAxis(...))`` with epochs, the
#     ``jax.jit`` / ``jax.grad`` cell (the gradient of an ``OutputSet`` is card Y4), ``TargetSet``
#     plans (card Y4), ``OutputExpr.kind`` / ``.method`` introspection (summer4 internals).
#   test_time_free_outputs.py: ``defer`` and ``Output.array()`` / ``scalar()`` as lazy
#     ``OutputExpr`` methods (N21), ``Target`` on a time-free output (Y4), ``BayesianModel`` cells.
#   test_sum_by.py: ``PropertyData.sum_by`` (the Rust ``PropertyData`` is a thin carrier), ragged
#     strains cases that need ``Reduce(prop)`` on state (a rate-expression test, not Y3).
#   test_cumulative_integral.py, test_output_algebra.py, test_output_requests.py,
#     test_flow_outputs.py, test_save_expressions.py, test_solve_composable.py,
#     test_default_solver.py: their JAX-independent cases are covered by ``test_run_parity.py``
#     (L3/L4 through the same code paths) and the cases above; the remainder use
#     ``jax.numpy``, ``diffrax`` backends, ``set_default_solver`` or ``SUMMER4_SOLVER``.
