"""Live comparison with summer4 itself (``pyparity`` environment, marker ``summer4``).

The same builder functions (``models.py``, written in summer4's spelling) run with
``import summer4`` and ``import summer4rust``; the compiled structure and the initial state must
agree, and error cases must raise the same class with the same message. Differences found are
listed in ``KNOWN_DIFFERENCES`` with the reason; a difference not listed fails the test.
"""

from __future__ import annotations

import numpy as np
import pytest

summer4 = pytest.importorskip("summer4")
import summer4rust as rust  # noqa: E402
from equivalence import Envelope, assert_equivalent, euler_envelope, jax_error_of  # noqa: E402
from ladder_runs import (  # noqa: E402
    as_array,
    l3_keys,
    l4_keys,
    run_outputs,
    run_saves,
    solver_kwargs,
    tolerances,
)
from models import LADDER  # noqa: E402

pytestmark = pytest.mark.summer4

CASES = list(LADDER)


def _arr(x):
    return np.asarray(getattr(x, "data", x))


# ---- structure of the ladder


@pytest.mark.parametrize("case", CASES)
def test_ladder_structure_agrees(case, refs):
    meta, _ = refs(case)
    a = LADDER[case](summer4).compile()
    b = LADDER[case](rust).compile()
    assert tuple(a.pmap.labels()) == tuple(b.pmap.labels())
    np.testing.assert_array_equal(np.asarray(a.pmap.codes), np.asarray(b.pmap.codes))
    assert tuple(a.order) == tuple(b.order)
    for name in a.order:
        ea, eb = a.edges(name), b.edges(name)
        assert tuple(ea.labels()) == tuple(eb.labels()), name
        for attr in ("src_idx", "dest_idx"):
            xa, xb = getattr(ea, attr), getattr(eb, attr)
            if xa is None or xb is None:
                assert xa is None and xb is None
            else:
                np.testing.assert_array_equal(np.asarray(xa), np.asarray(xb))
        fa = a.flows[name]
        fb = b.flow_arrays(name)
        np.testing.assert_allclose(np.asarray(fa.weight), fb["weight"], rtol=1e-15, atol=0)
        np.testing.assert_allclose(np.asarray(fa.scale), fb["scale"], rtol=1e-15, atol=0)
    if case == "P3":
        # No population on either side (summer4's export passes an explicit y0): both refuse, with
        # the same class and different wording (deviation recorded in the card report).
        oa = _outcome(lambda m: a.initial_state(meta["runs"][0]["params"]), None)
        ob = _outcome(lambda m: b.initial_state(meta["runs"][0]["params"]), None)
        assert oa[0] == ob[0] == "ValueError"
        return
    for run in meta["runs"]:
        ya = _arr(a.initial_state(run["params"]))
        yb = b.initial_state(run["params"])
        np.testing.assert_allclose(yb, ya, rtol=1e-12, atol=0)


# ---- error cases: same class, same message


def _expr_case(f):
    return lambda m: f(m)


def _flow_model(m):
    state = m.Property("state", ("S", "I", "R"))
    age = m.Property("age", ("0-4", "5-9", "10+"))
    pm = m.PropertyMap.from_property(state).stratify(age)
    return state, age, pm, m.FlowModel(pm)


def _empty_compile(m):
    state, _age, _pm, model = _flow_model(m)
    model.compile()


def _duplicate_flow(m):
    state, _age, _pm, model = _flow_model(m)
    model.add_flow(m.ExitFlow("d", m.Everything(), 0.1))
    model.add_flow(m.ExitFlow("d", m.Everything(), 0.2))


def _unknown_flow_adjust(m):
    state, _age, _pm, model = _flow_model(m)
    model.add_flow(m.ExitFlow("d", m.Everything(), 0.1))
    model.adjust_flow("nope", m.Multiply(0.5))


def _adjust_no_adjustments(m):
    state, _age, _pm, model = _flow_model(m)
    model.add_flow(m.ExitFlow("d", m.Everything(), 0.1))
    model.adjust_flow("d")


def _cycle(m):
    state, _age, _pm, model = _flow_model(m)
    model.add_flow(m.ExitFlow("a", state["S"], m.FlowRef("b").sum_by()))
    model.add_flow(m.ExitFlow("b", state["I"], m.FlowRef("a").sum_by()))
    model.compile()


def _strict_pairing(m):
    state, age, _pm, model = _flow_model(m)
    model.add_flow(m.TransitionFlow("f", age.present() & state["S"], state["I"], 0.1))
    model.compile()


def _split_missing_trait(m):
    state, age, pm, model = _flow_model(m)
    sev = m.Property("severity", ("mild", "severe"))
    model.stratify(sev, where=state["I"])
    model.add_flow(m.TransitionFlow("f", state["S"], state["I"], 0.1, split={sev: {"mild": 1.0}}))
    model.compile()


def _split_bad_sum(m):
    state, age, pm, model = _flow_model(m)
    sev = m.Property("severity", ("mild", "severe"))
    model.stratify(sev, where=state["I"])
    model.add_flow(
        m.TransitionFlow("f", state["S"], state["I"], 0.1, split={sev: {"mild": 0.5, "severe": 0.6}})
    )
    model.compile()


def _split_matched_property(m):
    state, age, pm, model = _flow_model(m)
    model.add_flow(
        m.TransitionFlow(
            "f", state["S"], state["I"], 0.1, split={age: {"0-4": 1.0, "5-9": 0.0, "10+": 0.0}}
        )
    )
    model.compile()


def _trait_chain_empty(m):
    _state, age, _pm, _model = _flow_model(m)
    m.TraitChain(age, ())


def _trait_chain_unknown(m):
    _state, age, _pm, _model = _flow_model(m)
    m.TraitChain(age, (("0-4", "nope"),))


def _trait_chain_rates(m):
    _state, age, _pm, _model = _flow_model(m)
    m.TraitChain(age, (("0-4", "5-9"),), rates=(0.1, 0.2))


def _from_breakpoints_text(m):
    m.TraitChain.from_breakpoints(m.Property("age", ("0-4", "5-9", "10+")))


def _from_breakpoints_order(m):
    m.TraitChain.from_breakpoints(m.Property("age", ("0", "10", "5")))


def _from_breakpoints_one(m):
    m.TraitChain.from_breakpoints(m.Property("age", ("0",)))


def _from_breakpoints_unit(m):
    m.TraitChain.from_breakpoints(m.Property("age", ("0", "5")), unit=0.0)


def _epi(m):
    import importlib

    return importlib.import_module(m.__name__ + ".epi")


def _foi_no_exponent(m):
    state, *_ = _flow_model(m)
    _epi(m).ForceOfInfection("f", infectious=state["I"], kind="generalised")


def _foi_exponent_wrong_kind(m):
    state, *_ = _flow_model(m)
    _epi(m).ForceOfInfection("f", infectious=state["I"], exponent=2.0)


def _foi_mixing_no_group(m):
    state, age, *_ = _flow_model(m)
    mix = _epi(m).MixingMatrix(age, np.ones((3, 3)))
    _epi(m).ForceOfInfection("f", infectious=state["I"], mixing=mix)


def _foi_mixing_other_property(m):
    state, age, *_ = _flow_model(m)
    other = m.Property("other", ("x", "y"))
    mix = _epi(m).MixingMatrix(age, np.ones((3, 3)))
    _epi(m).ForceOfInfection("f", infectious=state["I"], group_by=other, mixing=mix)


def _mixing_shape(m):
    _state, age, *_ = _flow_model(m)
    _epi(m).MixingMatrix(age, np.ones((2, 2)))


def _mixing_zero_row(m):
    _state, age, *_ = _flow_model(m)
    _epi(m).MixingMatrix(age, np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))


def _tv(name, *args, **kwargs):
    def case(m):
        import importlib

        tv = importlib.import_module(m.__name__ + ".timevarying")
        getattr(tv, name)(m.Time(), *args, **kwargs)

    return case


def _clip_none(m):
    m.clip(m.Param("x"), None, None)


def _lookup_scalar(m):
    m.Lookup(2.0, m.Time())


def _sum_by_two(m):
    state, age, *_ = _flow_model(m)
    m.FlowRef("f").sum_by(state, age)


def _init(split_fn, base=None):
    def case(m):
        age = m.Property("age", ("0", "5", "15"))
        pm = m.PropertyMap.from_property(age)
        model = m.FlowModel(pm)
        model.add_flow(m.ExitFlow("idle", m.Everything(), 0.0))
        base_ = {m.Everything(): 1.0} if base is None else base(m, age)
        model.set_initial_population(base_, splits=split_fn(m, age))
        model.compile()

    return case


CASES_ERR = {
    "compile_no_flows": _empty_compile,
    "duplicate_flow": _duplicate_flow,
    "adjust_unknown_flow": _unknown_flow_adjust,
    "adjust_none": _adjust_no_adjustments,
    "flow_cycle": _cycle,
    "strict_pairing": _strict_pairing,
    "split_missing_trait": _split_missing_trait,
    "split_bad_sum": _split_bad_sum,
    "split_matched_property": _split_matched_property,
    "chain_empty": _trait_chain_empty,
    "chain_unknown_trait": _trait_chain_unknown,
    "chain_rates_length": _trait_chain_rates,
    "breakpoints_text": _from_breakpoints_text,
    "breakpoints_order": _from_breakpoints_order,
    "breakpoints_one": _from_breakpoints_one,
    "breakpoints_unit": _from_breakpoints_unit,
    "foi_no_exponent": _foi_no_exponent,
    "foi_exponent_wrong_kind": _foi_exponent_wrong_kind,
    "foi_mixing_no_group": _foi_mixing_no_group,
    "foi_mixing_other_property": _foi_mixing_other_property,
    "mixing_shape": _mixing_shape,
    "mixing_zero_row": _mixing_zero_row,
    "tv_linear_empty": _tv("linear", [], []),
    "tv_linear_values_empty": _tv("linear", [0.0], []),
    "tv_linear_order": _tv("linear", [1.0, 1.0], [0.0, 1.0]),
    "tv_linear_lengths": _tv("linear", [0.0, 1.0], [0.0, 1.0, 2.0]),
    "tv_step_lengths": _tv("step", [0.0, 1.0], [0.0, 1.0]),
    "tv_sigmoidal_one": _tv("sigmoidal", [0.0], [1.0]),
    "clip_no_bounds": _clip_none,
    "lookup_scalar": _lookup_scalar,
    "sum_by_two": _sum_by_two,
    "init_unknown_property": _init(
        lambda m, age: (m.Split(m.Property("other", ("a", "b")), {"a": 0.5, "b": 0.5}),)
    ),
    "init_missing_keys": _init(lambda m, age: (m.Split(age, {"0": 0.5}),)),
    "init_two_remainders": _init(
        lambda m, age: (m.Split(age, {"0": m.REMAINDER, "5": m.REMAINDER, "15": 0.1}),)
    ),
    "init_negative": _init(lambda m, age: (m.Split(age, {"0": -0.1, "5": 1.0, "15": 0.1}),)),
    "init_not_sum_one": _init(lambda m, age: (m.Split(age, {"0": 0.2, "5": 0.2, "15": 0.2}),)),
    "init_remainder_over_one": _init(
        lambda m, age: (m.Split(age, {"0": 1.5, "5": m.REMAINDER, "15": 0.0}),)
    ),
    "init_where_mentions_prop": _init(
        lambda m, age: (m.Split(age, {"0": 0.5, "5": 0.5, "15": 0.0}, where=age["0"]),)
    ),
    "init_step_stage_base": _init(lambda m, age: (), base=lambda m, age: {age["0"]: m.Time()}),
    "init_empty_selector": _init(lambda m, age: (), base=lambda m, age: {m.Nothing(): 1.0}),
    "init_no_base": _init(lambda m, age: (), base=lambda m, age: {}),
}

# Differences found by this comparison, each with the reason. A case listed here must still agree
# on the exception class unless the reason says otherwise.
KNOWN_DIFFERENCES: dict[str, str] = {}


def _outcome(fn, m):
    try:
        fn(m)
    except Exception as e:  # noqa: BLE001 - the comparison is of any raised error
        return type(e).__name__, str(e)
    return "ok", ""


@pytest.mark.parametrize("name", list(CASES_ERR))
def test_error_cases_match_summer4(name):
    fn = CASES_ERR[name]
    a = _outcome(fn, summer4)
    b = _outcome(fn, rust)
    if name in KNOWN_DIFFERENCES:
        assert a[0] == b[0], f"{name}: class differs: {a[0]} vs {b[0]} ({KNOWN_DIFFERENCES[name]})"
        return
    assert a == b, f"{name}:\n  summer4:     {a}\n  summer4rust: {b}"
    assert a[0] != "ok", f"{name}: the case no longer raises in either package"


def test_refusals_that_are_deliberate_deviations():
    """N29/N33: where summer4rust refuses on purpose, summer4 does something else."""
    t = rust.Time()
    with pytest.raises(TypeError, match="use x.gt"):
        t > 5.0
    state = rust.Property("state", ("S", "I"))
    model = rust.FlowModel(rust.PropertyMap.from_property(state))
    model.add_flow(rust.ExitFlow("d", rust.Everything(), 0.1))
    with pytest.raises(TypeError, match="not supported by summer4rust"):
        model.compile(prepare_fn=lambda p: p)


# ---- running: L3 saves and L4 outputs, the same builders on both packages


def _env(run):
    rtol, atol, euler = tolerances(run)
    return euler_envelope() if euler else Envelope.solver(rtol, atol)


def _runs(meta):
    return [r for r in meta["runs"] if solver_kwargs(r) is not None]


def _flat(x):
    return np.asarray(x, dtype=np.float64).reshape(-1)


def _info(res):
    s = res.solver
    return {
        "solver": s.solver,
        "num_steps": None if s.num_steps is None else int(s.num_steps),
        "accepted": None if s.num_accepted_steps is None else int(s.num_accepted_steps),
        "rejected": None if s.num_rejected_steps is None else int(s.num_rejected_steps),
        "result_code": None if s.result_code is None else int(s.result_code),
        "max_steps": None if s.max_steps is None else int(s.max_steps),
        "ok": bool(s.ok),
    }


@pytest.mark.parametrize("case", CASES)
def test_run_saves_agree_with_summer4(case, refs, capsys):
    """L3 live: both packages run the exported runs; saves agree within the envelope and
    summer4rust is as accurate as summer4 against the high-accuracy truth."""
    meta, arrays = refs(case)
    cm_a = LADDER[case](summer4).compile()
    cm_b = LADDER[case](rust).compile()
    lines = []
    for run in _runs(meta):
        name = run["name"]
        a = run_saves(summer4, cm_a, case, run, arrays)
        b = run_saves(rust, cm_b, case, run, arrays)
        assert list(a.keys()) == list(b.keys()) == l3_keys(run)
        env = _env(run)
        for key in l3_keys(run):
            va, vb = np.asarray(a[key].array()), as_array(b[key])
            assert va.shape == vb.shape, f"{case}/{name}/{key}"
            np.testing.assert_array_equal(np.asarray(a[key].times.values), b[key].times.values)
            assert tuple(a[key].dims) == tuple(b[key].dims), f"{case}/{name}/{key}: dims"
            width = vb.shape[-1] if vb.ndim > 1 else 1
            r = assert_equivalent(
                f"{case}/{name}/{key}",
                vb,
                va,  # summer4's live values play the baseline
                _flat(arrays[f"TRUTH.{name}.saves.{key}"]),
                width,
                jax_error_of(arrays, name, "saves", key),
                env,
            )
            lines.append(f"{case}/{name}/{key:<22} agree {r['agree_ratio']:8.2e} x envelope")
        ia, ib = _info(a), _info(b)
        for field in ("solver", "max_steps", "result_code", "ok"):
            assert ia[field] == ib[field], f"{case}/{name}: SolverInfo.{field}: {ia} vs {ib}"
        if run["solver"]["name"] == "euler":
            assert ia["num_steps"] == ib["num_steps"], f"{case}/{name}: Euler step count"
        lines.append(f"{case}/{name} steps summer4 {ia} | summer4rust {ib}")
        fa, fb = np.asarray(a.final_state.data), np.asarray(b.final_state.data)
        np.testing.assert_allclose(fb, fa, rtol=env.k * env.rtol, atol=env.k * env.atol)
        np.testing.assert_allclose(float(b.final_time), float(a.final_time))
    with capsys.disabled():
        print(f"\nlive L3 {case}")
        for line in lines:
            print("  " + line)


@pytest.mark.parametrize("case", [c for c in CASES if c not in ("P1", "P2")])
def test_run_outputs_agree_with_summer4(case, refs, capsys):
    """L4 live: ``OutputSet`` outputs of both packages, same names, dims and values."""
    meta, arrays = refs(case)
    cm_a = LADDER[case](summer4).compile()
    cm_b = LADDER[case](rust).compile()
    lines = []
    for run in _runs(meta):
        if not l4_keys(run):
            continue
        name = run["name"]
        a = run_outputs(summer4, cm_a, case, run, arrays)
        b = run_outputs(rust, cm_b, case, run, arrays)
        assert list(a.keys()) == list(b.keys())
        env = _env(run)
        for key in l4_keys(run):
            va, vb = np.asarray(a[key].array()), as_array(b[key])
            assert va.shape == vb.shape, f"{case}/{name}/{key}"
            assert tuple(a[key].dims) == tuple(b[key].dims), f"{case}/{name}/{key}: dims"
            width = vb.shape[-1] if vb.ndim > 1 else 1
            r = assert_equivalent(
                f"{case}/{name}/{key}",
                vb,
                va,
                _flat(arrays[f"TRUTH.{name}.outputs.{key}"]),
                width,
                jax_error_of(arrays, name, "outputs", key),
                env,
            )
            lines.append(f"{case}/{name}/{key:<26} agree {r['agree_ratio']:8.2e} x envelope")
    with capsys.disabled():
        print(f"\nlive L4 {case}")
        for line in lines:
            print("  " + line)


# ---- frames: column names and the index name, byte for byte (D18)


@pytest.mark.parametrize("case", ["P5a", "P6_assortative"])
def test_to_frame_columns_match_summer4(case, refs):
    pytest.importorskip("polars")
    meta, arrays = refs(case)
    run = _runs(meta)[0]
    cm_a = LADDER[case](summer4).compile()
    cm_b = LADDER[case](rust).compile()
    a = run_saves(summer4, cm_a, case, run, arrays)
    b = run_saves(rust, cm_b, case, run, arrays)
    for key in l3_keys(run):
        fa, fb = a[key].to_frame(), b[key].to_frame()
        assert list(fa.columns) == list(fb.columns), f"{case}/{key}"
        np.testing.assert_allclose(fb["time"].to_numpy(), fa["time"].to_numpy())
        # The reduced and time-free shapes too (one row; a series; per-group columns).
        for label, ea, eb in (
            ("sum_by", a[key].sum_by(), b[key].sum_by()),
            ("integrate", a[key].sum_by().integrate(), b[key].sum_by().integrate()),
            ("at", a[key].at(10.0), b[key].at(10.0)),
        ):
            assert list(ea.to_frame().columns) == list(eb.to_frame().columns), (
                f"{case}/{key}/{label}"
            )
    if l4_keys(run):
        oa = run_outputs(summer4, cm_a, case, run, arrays)
        ob = run_outputs(rust, cm_b, case, run, arrays)
        for key in l4_keys(run):
            assert list(oa[key].to_frame().columns) == list(ob[key].to_frame().columns), key
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    key = l3_keys(run)[0]
    pa, pb = a[key].to_pandas(), b[key].to_pandas()
    assert pa.index.name == pb.index.name == "time"
    assert list(pa.columns) == list(pb.columns)


# ---- error cases of running and outputs: same class, same message


def _sir(m):
    state = m.Property("state", ("S", "I", "R"))
    age = m.Property("age", ("child", "adult"))
    model = m.FlowModel(m.PropertyMap.from_property(state).stratify(age))
    model.add_flow(m.TransitionFlow("infection", state["S"], state["I"], 0.2))
    model.add_flow(m.TransitionFlow("recovery", state["I"], state["R"], 0.1))
    y0 = np.arange(1.0, 7.0)
    return state, age, model.compile(), y0


def _result(m):
    state, age, cm, y0 = _sir(m)
    return state, age, cm.run({}, y0, t0=0.0, t1=5.0, dt=1.0, solver="euler")


def _run_kw(**kw):
    def case(m):
        _s, _a, cm, y0 = _sir(m)
        cm.run({}, y0, **{"t0": 0.0, "dt": 1.0, **kw})

    return case


def _res_op(fn):
    def case(m):
        state, age, res = _result(m)
        fn(m, state, age, res)

    return case


def _outputs_case(fn):
    def case(m):
        state, age, cm, y0 = _sir(m)
        fn(m, state, age, cm, y0)

    return case


def _o_cycle(m, state, age, cm, y0):
    o = m.OutputSet()
    o["a"] = o.ref("b")
    o["b"] = o.ref("a") + 1.0
    o.plan()


def _o_missing(m, state, age, cm, y0):
    o = m.OutputSet()
    o["a"] = o.ref("nope")
    o.plan()


def _o_clash(m, state, age, cm, y0):
    o = m.OutputSet()
    o["I"] = m.Compartments(where=state["I"])
    o.plan(m.SavePlan(requests={"I": m.SaveRequest(m.FlowMass("recovery"))}))


def _o_flow_values(m, state, age, cm, y0):
    m.OutputSet(flow_values="x")


def _o_aggregate_empty(m, state, age, cm, y0):
    m.OutputSet().aggregate("a", [])


def _o_getitem(m, state, age, cm, y0):
    m.OutputSet()["zzz"]


def _o_unknown_flow(m, state, age, cm, y0):
    o = m.OutputSet()
    o["x"] = m.FlowMass("nope").sum_by()
    cm.run({}, y0, t0=0.0, t1=3.0, dt=1.0, solver="euler", outputs=o)


CASES_ERR_RUN = {
    "run_no_window": _run_kw(),
    "run_both_t1_and_steps": _run_kw(t1=3.0, steps=3),
    "run_dt_zero": _run_kw(t1=3.0, dt=0.0),
    "run_t1_before_t0": _run_kw(t0=5.0, t1=1.0),
    "run_unknown_solver": _run_kw(t1=3.0, solver="nope"),
    "run_euler_tolerances": _run_kw(t1=3.0, solver="euler", rtol=1e-3),
    "run_bad_save": _run_kw(t1=3.0, save={"a": 1}),
    "flowmass_empty": lambda m: m.FlowMass(()),
    "flowmass_repeat": lambda m: m.FlowMass(("a", "a")),
    "sum_by_flow_without_side": _res_op(lambda m, s, a, r: r["recovery"].sum_by(a)),
    "sum_by_compartments_with_side": _res_op(
        lambda m, s, a, r: r["compartments"].sum_by(a, side="source")
    ),
    "sum_by_series": _res_op(lambda m, s, a, r: r["compartments"].sum_by().sum_by()),
    "scalar_on_series": _res_op(lambda m, s, a, r: r["compartments"].sum_by().scalar()),
    "at_times_time_free": _res_op(
        lambda m, s, a, r: r["compartments"].sum_by().integrate().at_times([1.0])
    ),
    "with_values_shape": _res_op(lambda m, s, a, r: r["compartments"].with_values(np.ones(2))),
    "with_values_output": _res_op(
        lambda m, s, a, r: r["compartments"].with_values(r["compartments"])
    ),
    "cumulative_integral_method": _res_op(
        lambda m, s, a, r: r["compartments"].cumulative_integral(method="simpson")
    ),
    "result_unknown_key": _res_op(lambda m, s, a, r: r["nope"]),
    "outputset_cycle": _outputs_case(_o_cycle),
    "outputset_missing_ref": _outputs_case(_o_missing),
    "outputset_key_clash": _outputs_case(_o_clash),
    "outputset_flow_values": _outputs_case(_o_flow_values),
    "outputset_aggregate_empty": _outputs_case(_o_aggregate_empty),
    "outputset_getitem": _outputs_case(_o_getitem),
    "outputset_unknown_flow": _outputs_case(_o_unknown_flow),
}

# Message differences found by this comparison, with the reason (as ``KNOWN_DIFFERENCES`` above).
# A case listed here must still raise the same class in both packages.
KNOWN_RUN_DIFFERENCES: dict[str, str] = {
    "outputset_key_clash": "summer4-outputs prints the two quantities with Rust Debug formatting "
    "instead of Python reprs (OutputSet::plan); class and the 'is already' text agree",
}


@pytest.mark.parametrize("name", list(CASES_ERR_RUN))
def test_run_and_output_error_cases_match_summer4(name):
    fn = CASES_ERR_RUN[name]
    a = _outcome(fn, summer4)
    b = _outcome(fn, rust)
    assert a[0] != "ok" and b[0] != "ok", f"{name}: summer4 {a}, summer4rust {b}"
    if name in KNOWN_RUN_DIFFERENCES:
        assert a[0] == b[0], f"{name}: class differs: {a[0]} vs {b[0]}"
        return
    assert a == b, f"{name}:\n  summer4:     {a}\n  summer4rust: {b}"
