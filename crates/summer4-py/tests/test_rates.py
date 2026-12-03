"""Rate expressions through the Python API (spec 2.2): operators, NumPy dispatch, stages,
conditions, Hermite, time-varying functions, tables and flow references.

Ported where summer4 has the case (``test_rate_dispatch.py``, ``test_time_varying.py``,
``test_table_interp.py``); the smooth/hard conditions and Hermite are summer4rust's own
(decision 0004, ``docs/specs/conditions-and-hermite.md``).
"""

from __future__ import annotations

import numpy as np
import pytest
import summer4rust as s4
from summer4rust import (
    Expr,
    Param,
    Property,
    Reduce,
    Time,
    clip,
    exp,
    floor,
    hard,
    log,
    maximum,
    minimum,
    ramp,
    sqrt,
    staircase,
    tanh,
    timevarying,
    where_,
    window,
)


def x():
    return Param("x")


def y():
    return Param("y")


# ---- operators and reprs


def test_operator_reprs_follow_summer4():
    assert repr(Param("x")) == "FieldRef(path=('x',))"
    assert repr(Param("x") * 2) == "BinOp(op='mul', left=FieldRef(path=('x',)), right=Const(value=2.0))"
    assert repr(2 - Param("x")) == "BinOp(op='sub', left=Const(value=2.0), right=FieldRef(path=('x',)))"
    assert repr(-Param("x")) == "UnaryOp(op='neg', arg=FieldRef(path=('x',)))"
    assert repr(abs(Param("x"))) == "UnaryOp(op='abs', arg=FieldRef(path=('x',)))"
    assert repr(Time()) == "Time()"
    assert repr(exp(Param("x"))) == "UnaryOp(op='exp', arg=FieldRef(path=('x',)))"
    assert repr(x() ** 2).startswith("BinOp(op='pow'")
    assert repr(2**x()).startswith("BinOp(op='pow', left=Const(value=2.0)")
    assert repr(x() / y()).startswith("BinOp(op='div'")
    assert isinstance(Param("x"), Expr)
    assert s4.OutputExpr is Expr


def test_module_functions():
    assert repr(log(x())) == "UnaryOp(op='log', arg=FieldRef(path=('x',)))"
    assert repr(sqrt(x())).startswith("UnaryOp(op='sqrt'")
    assert repr(tanh(x())).startswith("UnaryOp(op='tanh'")
    assert repr(floor(x())).startswith("UnaryOp(op='floor'")
    assert repr(maximum(x(), 1.0)) == (
        "BinOp(op='maximum', left=FieldRef(path=('x',)), right=Const(value=1.0))"
    )
    assert repr(minimum(1.0, x())).startswith("BinOp(op='minimum', left=Const(value=1.0)")
    assert clip(x(), 0.0, 1.0) == minimum(maximum(x(), 0.0), 1.0)
    assert clip(x(), 0.0, None) == maximum(x(), 0.0)
    assert clip(x(), None, 1.0) == minimum(x(), 1.0)
    with pytest.raises(ValueError, match="clip requires"):
        clip(x(), None, None)


def test_equality_and_hash_are_structural():
    assert Param("x") == Param("x")
    assert Param("x") != Param("y")
    assert (x() * 2) == (x() * 2)
    assert x() != 3
    assert {Param("x"): 1}[Param("x")] == 1


def test_nested_parameter_paths():
    p = s4.FieldRef("D", "migration", "baseline")
    assert p == Param("D").migration.baseline
    assert repr(p) == "FieldRef(path=('D', 'migration', 'baseline'))"
    with pytest.raises(AttributeError):
        Param("x")._private
    with pytest.raises(AttributeError):
        (x() + 1).foo
    with pytest.raises(ValueError, match="at least one component"):
        s4.FieldRef()


def test_unsupported_operands_are_type_errors():
    with pytest.raises(TypeError):
        x() + "a"
    with pytest.raises(TypeError):
        x() * np.array([1j])
    with pytest.raises(TypeError):
        s4.TransitionFlow("f", Property("p", ("a",))["a"], Property("p", ("a",))["a"], object())


# ---- comparisons are refused (decision 0004, N29)


@pytest.mark.parametrize("op", ["__gt__", "__ge__", "__lt__", "__le__"])
def test_ordering_comparisons_raise_and_point_to_conditions(op):
    with pytest.raises(TypeError, match=r"use x\.gt\(at, width\) for a smooth condition"):
        getattr(x(), op)(1.0)


def test_python_comparison_syntax_raises():
    with pytest.raises(TypeError, match="summer4rust.hard.gt"):
        Time() > 5.0
    with pytest.raises(TypeError, match="smooth condition"):
        5.0 < Time()
    with pytest.raises(TypeError, match="smooth condition"):
        Time() <= Param("t")


# ---- NumPy dispatch


def test_ufunc_aliases_match_operators():
    left, right = x(), y()
    pairs = (
        (np.multiply(left, right), left * right),
        (np.add(left, right), left + right),
        (np.subtract(left, right), left - right),
        (np.divide(left, right), left / right),
        (np.true_divide(left, right), left / right),
        (np.power(left, right), left**right),
        (np.negative(left), -left),
        (np.absolute(left), abs(left)),
        (np.fabs(left), abs(left)),
        (np.exp(left), exp(left)),
        (np.log(left), log(left)),
        (np.sqrt(left), sqrt(left)),
        (np.tanh(left), tanh(left)),
        (np.floor(left), floor(left)),
        (np.maximum(left, right), maximum(left, right)),
        (np.minimum(left, right), minimum(left, right)),
    )
    for via_numpy, via_op in pairs:
        assert isinstance(via_numpy, Expr)
        assert via_numpy == via_op


def test_sin_cos_dispatch_and_staging_follows_the_argument():
    assert repr(np.sin(Param("p"))) == "UnaryOp(op='sin', arg=FieldRef(path=('p',)))"
    assert repr(np.cos(Param("p"))).startswith("UnaryOp(op='cos'")
    assert np.sin(Param("p")).stage == "run"
    assert np.sin(Time()).stage == "step"


def test_numpy_scalar_interop():
    assert np.float64(2.0) * x() == 2.0 * x()
    assert x() * np.float64(2.0) == x() * 2.0
    assert np.int32(3) * x() == 3.0 * x()
    node = np.array([1.0, 2.0]) * x()
    assert isinstance(node, Expr)
    assert not isinstance(node, np.ndarray)
    assert repr(node) == (
        "BinOp(op='mul', left=ArrayConst(value=array(shape=(2,))), right=FieldRef(path=('x',)))"
    )
    assert repr(x() * np.array([[1.0, 2.0]])).endswith("right=ArrayConst(value=array(shape=(1, 2))))")
    assert np.float64(1.0) + x() == 1.0 + x()


def test_unsupported_ufuncs_and_calls_are_refused():
    with pytest.raises(TypeError, match="greater"):
        np.greater(x(), 1.0)
    with pytest.raises(TypeError, match="matmul"):
        np.matmul(x(), y())
    with pytest.raises(TypeError, match="nope|arctan2|unknown|jax.numpy"):
        np.arctan2(x(), y())
    with pytest.raises(TypeError):
        np.add.reduce(x())
    with pytest.raises(TypeError):
        np.exp(x(), out=np.array(0.0))


# ---- stages (B6)


def test_stage_is_computed_on_demand():
    assert Param("a").stage == "run"
    assert (Param("a") * 2.0).stage == "run"
    assert Time().stage == "step"
    assert (Param("a") * Time()).stage == "step"
    state = Property("state", ("S", "I"))
    assert Reduce(where=state["S"]).stage == "step"
    assert s4.FlowRef("f").stage == "step"
    assert s4.Capture("c", Param("a")).stage == "step"


# ---- smooth conditions, ramps and where_


def test_soft_condition_is_a_weight_not_an_expression():
    c = Time().gt(5.0, 1.0)
    assert isinstance(c, s4.SoftCond)
    assert isinstance(c.weight(), Expr)
    assert c.weight().stage == "step"
    assert repr(c.weight()).startswith("BinOp(op='mul'")
    with pytest.raises(TypeError):
        c + 1.0
    with pytest.raises(TypeError):
        c * 2.0


def test_ramp_equals_gt_weight_and_lt_is_its_complement():
    assert ramp(Time(), 5.0, 2.0) == Time().gt(5.0, 2.0).weight()
    assert ramp(Time(), 5.0, 2.0, order=1) == Time().gt(5.0, 2.0, order=1).weight()
    assert ramp(Time(), 5.0, 2.0, order=1) != ramp(Time(), 5.0, 2.0, order=2)
    assert Time().lt(5.0, 2.0).weight() == 1.0 - ramp(Time(), 5.0, 2.0)
    with pytest.raises(ValueError, match="order must be 1 or 2"):
        ramp(Time(), 5.0, 2.0, order=3)
    with pytest.raises(ValueError, match="order must be 1 or 2"):
        Time().gt(5.0, 2.0, order=0)


def test_soft_condition_algebra():
    a, b = Time().gt(5.0, 1.0), Time().lt(9.0, 1.0)
    assert (a & b).weight() == a.weight() * b.weight()
    assert (a | b).weight() == (a.weight() + b.weight()) - a.weight() * b.weight()
    assert (~a).weight() == 1.0 - a.weight()
    assert window(Time(), 5.0, 9.0, 1.0) == (a & b).weight()


def test_width_must_be_run_stage():
    with pytest.raises(TypeError, match="stage"):
        Time().gt(5.0, Time())
    with pytest.raises(TypeError, match="stage"):
        ramp(Time(), 5.0, Time())
    # A parameter is fine: widths can be calibrated.
    assert Time().gt(5.0, Param("w")).weight().stage == "step"


def test_where_blends_with_a_soft_condition_and_selects_with_a_hard_one():
    c = Time().gt(5.0, 1.0)
    w = c.weight()
    assert where_(c, 1.0, 2.0) == w * 1.0 + (1.0 - w) * 2.0
    h = hard.gt(Time(), 5.0)
    sel = where_(h, 1.0, 2.0)
    assert sel.stage == "step"
    assert repr(sel) == "Where(then=Const(value=1.0), else_=Const(value=2.0))"
    assert hard.where_(h, 1.0, 2.0) == sel
    with pytest.raises(TypeError, match="where_ needs a condition"):
        where_(1.0, 1.0, 2.0)


def test_hard_conditions_are_explicit_and_separate():
    t = Time()
    for f in (hard.gt, hard.ge, hard.lt, hard.le):
        c = f(t, 5.0)
        assert isinstance(c, hard.Cond)
        assert (c & c) is not None and (c | c) is not None and (~c) is not None
        assert c.as_weight().stage == "step"
        with pytest.raises(TypeError):
            c + 1.0
    with pytest.raises(TypeError, match="cannot be combined"):
        hard.gt(t, 1.0) & t.gt(1.0, 1.0)
    with pytest.raises(TypeError, match="cannot be combined"):
        t.gt(1.0, 1.0) | hard.gt(t, 1.0)
    # The one way hard and soft meet: the exact 0/1 weight.
    both = t.gt(1.0, 1.0).weight() * hard.lt(t, 9.0).as_weight()
    assert both.stage == "step"


def test_staircase():
    t = Time()
    e = staircase(t, [1.0, 2.0], [0.0, 1.0, 3.0], 0.5)
    assert e.stage == "step"
    with pytest.raises(ValueError, match="staircase needs at least one time"):
        staircase(t, [1.0], [0.0], 0.5)
    with pytest.raises(ValueError, match="staircase needs at least one time"):
        staircase(t, [], [0.0], 0.5)


# ---- Hermite


def test_hermite_construction_and_errors():
    h = s4.Hermite(2, "centred")
    assert h.order == 2 and h.derivs == "centred"
    assert "order=2" in repr(h)
    with pytest.raises(ValueError, match="Hermite order must be 0, 1 or 2"):
        s4.Hermite(3)
    with pytest.raises(ValueError, match="implemented for order=1"):
        s4.Hermite(2, "spline")
    with pytest.raises(ValueError, match="unknown derivative rule"):
        s4.Hermite(1, "nope")
    assert s4.Hermite(1, "monotone", eps_rel=1e-9).order == 1


def test_hermite_call_stages_and_errors():
    h = s4.Hermite(1, "spline")
    e = h(Time(), [0.0, 1.0, 2.0], [0.0, 1.0, 0.5])
    assert e.stage == "step"
    assert repr(e).startswith("HermiteInterp(order=1")
    assert h(Param("p"), [0.0, 1.0, 2.0], [0.0, 1.0, 0.5]).stage == "run"
    assert s4.Hermite(0)(Time(), [0.0, 1.0], [0.0, 2.0]) == timevarying.linear(
        Time(), [0.0, 1.0], [0.0, 2.0]
    )
    with pytest.raises(ValueError, match="at least two breakpoints"):
        h(Time(), [0.0], [1.0])
    with pytest.raises(ValueError, match="Hermite requires len"):
        h(Time(), [0.0, 1.0, 2.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        h(Time(), [0.0, 2.0, 1.0], [0.0, 1.0, 2.0])
    # A single array expression for the values
    assert h(Time(), [0.0, 1.0, 2.0], np.array([0.0, 1.0, 0.5])).stage == "step"


def test_hermite_table_and_explicit_derivatives():
    age = Property("age", ("a", "b"))
    h = s4.Hermite(1, "monotone")
    e = h.table([0.0, 1.0, 2.0], np.arange(6.0).reshape(3, 2), age)
    assert e.stage == "step"
    assert "over='age'" in repr(e)
    with pytest.raises(ValueError, match="has 3 columns but property 'age'"):
        h.table([0.0, 1.0], np.zeros((2, 3)), age)
    d = np.zeros((1, 3))
    assert h.with_derivs(Time(), [0.0, 1.0, 2.0], [0.0, 1.0, 0.5], d).stage == "step"


# ---- timevarying


def test_timevarying_stages_and_reprs():
    t = Time()
    lin = timevarying.linear(t, [0.0, 10.0], [1.0, 3.0])
    assert lin.stage == "step"
    assert timevarying.linear(Param("p"), [0.0, 10.0], [Param("a"), 3.0]).stage == "run"
    assert repr(lin).startswith("Interp(kind=<InterpKind.LINEAR: 'linear'>")
    assert timevarying.piecewise(t, [1.0], [0.0, 1.0]) == timevarying.step(t, [1.0], [0.0, 1.0])
    sig = timevarying.sigmoidal(t, [0.0, 1.0], [0.0, 1.0], sharpness=2.0)
    assert "sharpness=2.0" in repr(sig)
    g = timevarying.gaussian_pulse(t, 5.0, Param("w"), 2.0)
    assert repr(g).startswith("GaussianPulse(arg=Time()")


def test_timevarying_errors_are_summer4s():
    t = Time()
    with pytest.raises(ValueError, match=r"breakpoints must be non-empty\."):
        timevarying.linear(t, [], [])
    with pytest.raises(ValueError, match=r"values must be non-empty\."):
        timevarying.linear(t, [0.0], [])
    with pytest.raises(ValueError, match="strictly increasing"):
        timevarying.linear(t, [1.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        timevarying.step(t, [2.0, 1.0], [0.0, 1.0, 2.0])
    with pytest.raises(
        ValueError, match=r"linear requires len\(values\) == len\(breakpoints\); got 3 vs 2\."
    ):
        timevarying.linear(t, [0.0, 1.0], [0.0, 1.0, 2.0])
    with pytest.raises(
        ValueError,
        match=r"step requires len\(values\) == len\(breakpoints\) \+ 1; got 2 vs 2 \+ 1\.",
    ):
        timevarying.step(t, [0.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="sigmoidal requires at least two breakpoints"):
        timevarying.sigmoidal(t, [0.0], [1.0])
    # Expression breakpoints are not checked for order at build time.
    timevarying.linear(t, [Param("a"), Param("b")], [0.0, 1.0])


# ---- tables and lookups


def _table_args(n_cols=2):
    age = Property("age", tuple("abcdefg")[:n_cols])
    return age, [0.0, 1.0, 2.0], np.arange(3.0 * n_cols).reshape(3, n_cols)


def test_table_interp_builds_and_validates():
    age, times, values = _table_args()
    e = s4.TableInterp("linear", times, values, age)
    assert e.stage == "step"
    assert repr(e).startswith("TableInterp(kind=<InterpKind.LINEAR: 'linear'>")
    assert s4.TableInterp("linear", times, values, age, arg=Param("p")).stage == "run"
    step_vals = np.vstack([values[:1], values])
    assert s4.TableInterp("step", times, step_vals, age).stage == "step"
    assert s4.TableInterp("sigmoidal", times, values, age, sharpness=3.0).stage == "step"


def test_table_interp_errors_are_summer4s():
    age, times, values = _table_args()
    with pytest.raises(ValueError, match=r"TableInterp requires at least one time\."):
        s4.TableInterp("linear", [], values, age)
    with pytest.raises(ValueError, match="values must have shape"):
        s4.TableInterp("linear", times, np.zeros(3), age)
    with pytest.raises(ValueError, match="has 3 columns but property 'age' has traits"):
        s4.TableInterp("linear", times, np.zeros((3, 3)), age)
    with pytest.raises(ValueError, match=r"step TableInterp requires len\(values\) == len\(times\) \+ 1"):
        s4.TableInterp("step", times, values, age)
    with pytest.raises(ValueError, match="linear TableInterp requires at least two times"):
        s4.TableInterp("linear", [0.0], np.zeros((1, 2)), age)
    with pytest.raises(ValueError, match="requires one value row per time"):
        s4.TableInterp("linear", times, np.zeros((4, 2)), age)
    with pytest.raises(ValueError, match="times must be strictly increasing"):
        s4.TableInterp("linear", [0.0, 2.0, 1.0], values, age)
    with pytest.raises(ValueError, match="kind must be one of"):
        s4.TableInterp("cubic", times, values, age)


def test_lookup():
    e = s4.Lookup(Param("table"), floor(Time() - 1850.0))
    assert e.stage == "step"
    assert s4.Lookup(Param("table"), 3, clamp=False).stage == "run"
    assert repr(s4.Lookup(Param("table"), 3, clamp=False)).endswith("clamp=False)")
    with pytest.raises(TypeError, match="array-valued rate expression"):
        s4.Lookup(2.0, Time())


# ---- flow references, reductions and captures


def test_flow_ref_and_reduce():
    state = Property("state", ("S", "I"))
    age = Property("age", ("y", "o"))
    ref = s4.FlowRef("birth")
    assert isinstance(ref, s4.FlowRef) and ref.name == "birth"
    assert repr(ref) == "FlowRef(name='birth', reduce='identity')"
    assert repr(ref.sum_by()) == "FlowRef(name='birth', reduce='sum')"
    assert repr(ref.sum_by(age)) == "FlowRef(name='birth', reduce=('sum_by', 'age'))"
    assert ref.sum_by("age") == ref.sum_by(age)
    assert isinstance(ref.sum_by(), s4.FlowRef)
    with pytest.raises(ValueError, match="at most one property"):
        ref.sum_by(age, state)
    assert repr(Reduce(where=state["S"])) == (
        "Reduce(group_by=None, where=Trait(property='state', name='S', code=0))"
    )
    assert repr(Reduce(age)) == "Reduce(group_by='age', where=None)"
    assert Reduce(age) == Reduce("age")
    assert repr(s4.Capture("c", Param("a"))) == (
        "Capture(name='c', inner=FieldRef(path=('a',)))"
    )
