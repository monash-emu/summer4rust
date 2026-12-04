"""``Item(expr, k)``: one element of an array-valued expression along its first axis (card G1).

summer4 has ``Item`` with no ``__getitem__``; so does summer4rust. The array spelling of a
two-knot model must equal the scalar spelling bitwise.
"""

from __future__ import annotations

import numpy as np
import pytest
import summer4rust as s4
from summer4rust import (
    FlowModel,
    InitialPopulation,
    Item,
    Param,
    Property,
    PropertyMap,
    Time,
    TransitionFlow,
)


def _model(array: bool) -> FlowModel:
    state = Property("state", ("S", "I", "R"))
    k0, k1 = (Item(Param("rw"), 0), Item(Param("rw"), 1)) if array else (Param("rw0"), Param("rw1"))
    w = Time() / 10.0
    m = FlowModel(PropertyMap.from_property(state))
    m.add_flow(TransitionFlow("inf", state["S"], state["I"], k0 * (1.0 - w) + k1 * w))
    m.add_flow(TransitionFlow("rec", state["I"], state["R"], Param("gamma")))
    seed = k0 * 100.0
    m.set_initial_population(InitialPopulation({state["S"]: Param("pop") - seed, state["I"]: seed}))
    return m


def test_array_spelling_equals_scalar_spelling_bitwise():
    knots = [0.35, 0.8]
    ca = _model(True).compile(params={"rw": np.zeros(2)})
    cs = _model(False).compile()
    pa = {"rw": np.array(knots), "gamma": 0.2, "pop": 1000.0}
    ps = {"rw0": knots[0], "rw1": knots[1], "gamma": 0.2, "pop": 1000.0}
    ya, ys = np.asarray(ca.initial_state(pa)), np.asarray(cs.initial_state(ps))
    assert ya.tobytes() == ys.tobytes()
    assert ya[1] == 35.0
    kw = dict(t0=0.0, t1=10.0, dt=0.05, solver="euler")
    ra = ca.run(pa, save=None, **kw)["compartments"].values
    rs = cs.run(ps, save=None, **kw)["compartments"].values
    assert np.asarray(ra).tobytes() == np.asarray(rs).tobytes()


def test_repr_and_no_getitem():
    assert repr(Item(Param("v"), 1)) == "Item(arg=FieldRef(path=('v',)), key=1)"
    assert "Item" in s4.__all__
    with pytest.raises(TypeError):
        Param("v")[0]  # noqa: B018 - summer4 has no __getitem__ on rate expressions


def test_out_of_range_raises_at_compile():
    state = Property("state", ("S", "I"))
    m = FlowModel(PropertyMap.from_property(state))
    m.add_flow(TransitionFlow("inf", state["S"], state["I"], Item(Param("v"), 3)))
    with pytest.raises(ValueError, match="Item index 3 is out of range"):
        m.compile(params={"v": np.zeros(3)})


def test_item_of_a_scalar_raises():
    state = Property("state", ("S", "I"))
    m = FlowModel(PropertyMap.from_property(state))
    m.add_flow(TransitionFlow("inf", state["S"], state["I"], Item(Param("v"), 0)))
    with pytest.raises(TypeError, match="not an array"):
        m.compile()


def test_negative_index_is_rejected():
    with pytest.raises(OverflowError):
        Item(Param("v"), -1)
