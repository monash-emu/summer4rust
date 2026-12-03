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
