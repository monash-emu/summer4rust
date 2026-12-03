"""Expression and model errors reachable from Python (Y2): class and exact message.

The messages are summer4's (the Rust enums carry them); `test_vs_summer4.py` compares a subset
against summer4 itself.
"""

from __future__ import annotations

import pytest
import summer4rust as s4
from summer4rust import Everything, ExitFlow, FlowModel, Param, Property, PropertyMap, Time, timevarying

STATE = Property("state", ("S", "I"))
PM = PropertyMap.from_property(STATE)


def _model():
    m = FlowModel(PM)
    m.add_flow(ExitFlow("d", Everything(), 0.1))
    return m


CASES = [
    ("EmptyBreakpoints", ValueError, "breakpoints must be non-empty.",
     lambda: timevarying.linear(Time(), [], [])),
    ("EmptyValues", ValueError, "values must be non-empty.",
     lambda: timevarying.linear(Time(), [0.0], [])),
    ("BreakpointsNotIncreasing", ValueError, "breakpoints must be strictly increasing.",
     lambda: timevarying.linear(Time(), [1.0, 1.0], [0.0, 1.0])),
    ("InterpLengths", ValueError,
     "linear requires len(values) == len(breakpoints); got 3 vs 2.",
     lambda: timevarying.linear(Time(), [0.0, 1.0], [0.0, 1.0, 2.0])),
    ("StepLengths", ValueError,
     "step requires len(values) == len(breakpoints) + 1; got 2 vs 2 + 1.",
     lambda: timevarying.step(Time(), [0.0, 1.0], [0.0, 1.0])),
    ("SigmoidalNeedsTwo", ValueError, "sigmoidal requires at least two breakpoints.",
     lambda: timevarying.sigmoidal(Time(), [0.0], [1.0])),
    ("ClipNoBounds", ValueError, "clip requires a lower bound, an upper bound, or both.",
     lambda: s4.clip(Param("x"))),
    ("LookupScalarTable", TypeError,
     "Lookup table must be an array-valued rate expression (a Param, an array, or a value "
     "computed from the parameters), got the scalar 2.0.",
     lambda: s4.Lookup(2.0, Time())),
    ("HermiteOrder", ValueError, "Hermite order must be 0, 1 or 2, got 3.",
     lambda: s4.Hermite(3)),
    ("HermiteTooFewKnots", ValueError,
     "Hermite interpolation requires at least two breakpoints, got 1.",
     lambda: s4.Hermite(1)(Time(), [0.0], [1.0])),
    ("StaircaseLengths", ValueError,
     "staircase needs at least one time and exactly one more level than times, got 1 times and 1 levels.",
     lambda: s4.staircase(Time(), [1.0], [0.0], 0.5)),
    ("EmptyParamPath", ValueError, "A parameter path needs at least one component.",
     lambda: s4.FieldRef()),
    ("StageMismatchWidth", TypeError, None, lambda: Time().gt(1.0, Time())),
    ("FoiNeedsExponent", ValueError,
     "ForceOfInfection kind=FOIKind.GENERALISED requires exponent= "
     "(a float, Param, or other rate expression).",
     lambda: s4.epi.ForceOfInfection("f", infectious=STATE["I"], kind="generalised")),
    ("FoiMixingNeedsGroupBy", ValueError,
     "ForceOfInfection mixing= needs group_by=: with group_by=None the whole population is one "
     "group, so there is nothing to mix between.",
     lambda: s4.epi.ForceOfInfection(
         "f",
         infectious=STATE["I"],
         mixing=s4.epi.MixingMatrix(Property("age", ("a", "b")), [[1.0, 0.0], [0.0, 1.0]]),
     )),
    ("MixingZeroRow", ValueError,
     "MixingMatrix for 'age': cannot normalize rows with a zero sum.",
     lambda: s4.epi.MixingMatrix(Property("age", ("a", "b")), [[1.0, 1.0], [0.0, 0.0]])),
    ("DuplicateFlow", ValueError, "Duplicate flow name 'd'.",
     lambda: _model().add_flow(ExitFlow("d", Everything(), 0.2))),
    ("UnknownFlow", KeyError, "Unknown flow 'nope'. Known: {'d'}",
     lambda: _model().adjust_flow("nope", s4.Multiply(0.5))),
    ("NoFlows", ValueError, "FlowModel has no flows.",
     lambda: FlowModel(PM).compile()),
    ("MissingParam", KeyError, "Parameters have no field ('beta',).",
     lambda: _with_param().initial_state({})),
    ("NoInitialPopulation", ValueError,
     "No initial population is set on this model; pass y0 explicitly (prepare_with_y0).",
     lambda: _model().compile().initial_state({})),
    ("ComparisonRefused", TypeError,
     "use x.gt(at, width) for a smooth condition or summer4rust.hard.gt(x, at) for a hard one",
     lambda: Time() > 1.0),
]


def _with_param():
    m = FlowModel(PM)
    m.add_flow(ExitFlow("d", Everything(), Param("beta")))
    m.set_initial_population({STATE["S"]: 1.0})
    return m.compile()


@pytest.mark.parametrize(
    "exc,message,fn", [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_error_class_and_message(exc, message, fn):
    with pytest.raises(exc) as info:
        fn()
    if message is not None:
        assert info.value.args[0] == message
