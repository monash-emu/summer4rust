"""Card Y2: the parity ladder built through the Python API.

L0 (compiled structure) is checked exactly against ``parity/refs/models/<case>/arrays.npz``; L1
(the initial state ``y0``) at relative 1e-14, inside the decision-0005 envelope. The model code is
``models.py``, written once in summer4's spelling.
"""

from __future__ import annotations

import numpy as np
import pytest
import summer4rust as s4
from models import LADDER

CASES = list(LADDER)


def _arr(arrays, key):
    return arrays.get(key)


def _same_or_both_absent(want, have, what):
    if want is None or have is None:
        assert want is None and have is None, f"{what}: one side is absent"
        return
    np.testing.assert_array_equal(np.asarray(have), np.asarray(want), err_msg=what)


@pytest.mark.parametrize("case", CASES)
def test_l0_structure(case, refs):
    meta, arrays = refs(case)
    cm = LADDER[case](s4).compile()
    np.testing.assert_array_equal(cm.pmap.codes, arrays["L0.pmap.codes"])
    assert list(cm.order) == meta["flow_order"], "topological order"
    for name in cm.order:
        fa = cm.flow_arrays(name)
        p = f"L0.flow.{name}."
        w = f"{case}/{name}"
        _same_or_both_absent(_arr(arrays, p + "src_idx"), fa["src_idx"], f"{w}: src_idx")
        _same_or_both_absent(_arr(arrays, p + "dest_idx"), fa["dest_idx"], f"{w}: dest_idx")
        np.testing.assert_allclose(fa["weight"], arrays[p + "weight"], rtol=1e-15, atol=0)
        np.testing.assert_allclose(fa["scale"], arrays[p + "scale"], rtol=1e-15, atol=0)
        masks = fa["adjust_masks"]
        for k, m in enumerate(masks):
            want = _arr(arrays, f"{p}adjust_mask.{k}")
            if want is not None:
                want = want.astype(np.uint8)
            _same_or_both_absent(want, m, f"{w}: adjust_mask.{k}")
        assert f"{p}adjust_mask.{len(masks)}" not in arrays, f"{w}: extra adjust masks exported"
        _same_or_both_absent(
            _arr(arrays, p + "pair_src_codes"), fa["pair_src_codes"], f"{w}: pair_src_codes"
        )
        _same_or_both_absent(
            _arr(arrays, p + "pair_dest_codes"), fa["pair_dest_codes"], f"{w}: pair_dest_codes"
        )
        _same_or_both_absent(
            _arr(arrays, p + "dynsplit.codes"), fa["dynsplit_codes"], f"{w}: dynsplit.codes"
        )
        _same_or_both_absent(
            _arr(arrays, p + "dynsplit.group"), fa["dynsplit_group"], f"{w}: dynsplit.group"
        )
        single = _arr(arrays, p + "dynsplit.singleton")
        _same_or_both_absent(
            None if single is None else single.astype(np.uint8),
            fa["dynsplit_singleton"],
            f"{w}: dynsplit.singleton",
        )


@pytest.mark.parametrize("case", CASES)
def test_l1_y0(case, refs):
    meta, arrays = refs(case)
    cm = LADDER[case](s4).compile()
    if case == "P3":
        # summer4's export passes an explicit y0 to `run`; the model has no population to evaluate.
        with pytest.raises(ValueError, match="No initial population"):
            cm.initial_state(meta["runs"][0]["params"])
        return
    for run in meta["runs"]:
        want = arrays[f"L1.{run['name']}.y0"]
        got = cm.initial_state(run["params"])
        assert got.shape == want.shape
        np.testing.assert_allclose(got, want, rtol=1e-14, atol=0, err_msg=f"{case}/{run['name']}")
        assert not got.flags.writeable


@pytest.mark.parametrize("case", CASES)
def test_edges_and_labels(case, refs):
    refs(case)
    cm = LADDER[case](s4).compile()
    for name in cm.order:
        e = cm.edges(name)
        fa = cm.flow_arrays(name)
        assert len(e) == e.n_edges == fa["n_edges"]
        assert len(e.labels()) == e.n_edges
        if fa["src_idx"] is not None:
            np.testing.assert_array_equal(e.src_idx, fa["src_idx"])
        else:
            assert e.src_idx is None


def test_param_names_and_n_states():
    cm = LADDER["P5b"](s4).compile()
    names = cm.param_names()
    assert sorted(names) == sorted(
        [
            ("progression_rate",),
            ("prop_infectious",),
            ("clearance_rate",),
            ("high_focus_clearance",),
        ]
    )
    assert cm.n_states == 4
    assert cm.pmap.size == 4


def test_compile_refuses_summer4_only_arguments():
    m = LADDER["P1"](s4)
    for kw in ("prepare_fn", "hoist", "fuse_compartment_updates", "fuse_reductions", "init"):
        with pytest.raises(TypeError, match="not supported by summer4rust"):
            m.compile(**{kw: True})


def test_compile_without_flows_is_summer4_error():
    state = s4.Property("state", ("S", "I"))
    m = s4.FlowModel(s4.PropertyMap.from_property(state))
    with pytest.raises(ValueError, match="FlowModel has no flows."):
        m.compile()


def test_array_parameter_shape_from_params():
    age = s4.Property("age", ("a", "b", "c"))
    state = s4.Property("state", ("S", "I", "R"))
    pm = s4.PropertyMap.from_property(state).stratify(age)
    m = s4.FlowModel(pm)
    mixing = s4.epi.MixingMatrix(age, s4.Param("contacts"))
    foi = s4.epi.ForceOfInfection(
        "foi", infectious=state["I"], group_by=age, mixing=mixing, contact_rate=s4.Param("beta")
    )
    m.add_flow(s4.TransitionFlow("infection", state["S"], state["I"], foi))
    m.add_flow(s4.TransitionFlow("recovery", state["I"], state["R"], 0.1))
    cm = m.compile(params={"contacts": np.ones((3, 3)), "beta": 0.5})
    assert sorted(cm.param_names()) == [("beta",), ("contacts",)]


def test_missing_parameter_is_a_key_error():
    cm = LADDER["P5b"](s4).compile()
    with pytest.raises(KeyError, match="Parameters have no field"):
        cm.initial_state({"progression_rate": 0.1})


def test_initial_state_without_population():
    state = s4.Property("state", ("S", "I"))
    m = s4.FlowModel(s4.PropertyMap.from_property(state))
    m.add_flow(s4.TransitionFlow("f", state["S"], state["I"], 0.1))
    cm = m.compile()
    with pytest.raises((ValueError, KeyError), match="initial population"):
        cm.initial_state({})


def test_allow_hard_conditions_returns_a_model():
    state = s4.Property("state", ("S", "I"))
    m = s4.FlowModel(s4.PropertyMap.from_property(state))
    rate = s4.hard.where_(s4.hard.gt(s4.Time(), s4.Param("t_on")), 0.2, 0.0)
    m.add_flow(s4.TransitionFlow("f", state["S"], state["I"], rate))
    m.set_initial_population({state["S"]: 10.0})
    cm = m.compile()
    diags = cm.diagnostics()
    assert diags and all(d["kind"] in ("hard_threshold", "discontinuity") for d in diags)
    cm2 = cm.allow_hard_conditions()
    assert cm2.order == cm.order
