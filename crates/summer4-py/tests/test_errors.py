"""One case per taxonomy error variant reachable from Python: class and exact message.

Expr, model and output errors get their cases when Y2-Y4 add their Python entry points
(the mapping itself, `summer4rust/src/errors.rs`, already covers all four error types).
"""

from __future__ import annotations

import numpy as np
import pytest

from summer4rust import (
    And,
    Dest,
    IsIn,
    Property,
    PropertyMap,
    Source,
    Stratification,
)

STATE = Property("state", ("S", "I", "R"))
AGE = Property("age", ("child", "adult"))
PM = PropertyMap.from_property(STATE)


def _raises(exc, message, fn):
    with pytest.raises(exc) as info:
        fn()
    # KeyError's str() quotes the message; compare the argument.
    assert info.value.args[0] == message


CASES = [
    # (id, exception class, exact message, callable)
    ("EmptyPropertyName", ValueError, "Property name must be a non-empty string.",
     lambda: Property("", ("a",))),
    ("NotIdentifier", ValueError,
     "Property name 'a-b' must be a Python identifier "
     "(cannot contain '@' or other non-identifier characters).",
     lambda: Property("a-b", ("x",))),
    ("NoTraits", ValueError, "Property 'a' must have at least one trait.",
     lambda: Property("a", ())),
    ("EmptyTraitName", ValueError, "Property 'a' has an empty trait name.",
     lambda: Property("a", ("x", ""))),
    ("DuplicateTraits", ValueError, "Property 'a' has duplicate traits.",
     lambda: Property("a", ("x", "x"))),
    ("UnknownTrait", KeyError,
     "Unknown trait 'Z' for property 'state'. Known: ['S', 'I', 'R']",
     lambda: STATE["Z"]),
    ("PropertyIsInEmpty", ValueError, "Property 'state'.isin() requires at least one trait.",
     lambda: STATE.isin(())),
    ("IsInEmpty", ValueError, "IsIn requires at least one trait name.",
     lambda: IsIn("state", ())),
    ("IsInDuplicate", ValueError, "IsIn has duplicate trait names: ('S', 'S').",
     lambda: IsIn("state", ("S", "S"))),
    ("FromPropertiesEmpty", ValueError, "from_properties requires at least one property.",
     lambda: PropertyMap.from_properties([])),
    ("UnknownProperty", KeyError, "Unknown property 'age'. Known: ['state']",
     lambda: PM.get_property("age")),
    ("PropertyTraitsMismatch", ValueError,
     "Property 'state' is registered with traits ('S', 'I', 'R'), not ('S', 'I').",
     lambda: PM.partition(Property("state", ("S", "I")))),
    ("AlreadyOnMap", ValueError, "Property 'state' is already on this map.",
     lambda: PM.stratify(STATE)),
    ("SelectOneCount", ValueError,
     "Expected exactly one compartment for "
     "Or(left=Trait(property='state', name='S', code=0), "
     "right=Trait(property='state', name='I', code=1)), found 2.",
     lambda: PM.select_one(STATE["S"] | STATE["I"])),
    ("UnknownTraits", KeyError,
     "Unknown trait(s) ['X'] for property 'state'. Known: ['S', 'I', 'R']",
     lambda: PM.select(IsIn("state", ("X",)))),
    ("TraitMismatch", ValueError,
     "Trait Trait(property='state', name='S', code=1) does not match registered property 'state'.",
     lambda: PM.select(Property("state", ("I", "S"))["S"])),
    ("GroupByEmpty", ValueError, "group_by requires at least one property.",
     lambda: PM.group_by()),
    ("SumByRepeats", ValueError, "sum_by() repeats a property: ['state', 'state'].",
     lambda: PM.group_ids(STATE, STATE)),
    ("EdgeSelectorOnCompartments", TypeError,
     "Source()/Dest() select flow edges, not compartments",
     lambda: PM.select(Source(STATE["S"]))),
    ("CompartmentSelectorOnEdges", TypeError,
     "Trait is a compartment selector; on a flow it must be wrapped in Source(...) or Dest(...).",
     lambda: STATE["S"] & Dest(STATE["I"])),
    ("NestedEdgeSelector", TypeError,
     "Source()/Dest() cannot be nested inside Source()/Dest().",
     lambda: Source(Dest(STATE["I"]))),
    ("IndexOutOfRange", IndexError, "index 5 is out of bounds for axis 0 with size 3",
     lambda: PM.take(np.array([5]))),
]


@pytest.mark.parametrize(
    ("exc", "message", "fn"), [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_error_class_and_message(exc, message, fn) -> None:
    _raises(exc, message, fn)


def test_and_constructor_checks_kinds() -> None:
    with pytest.raises(TypeError, match="compartment selector"):
        And(STATE["S"], Source(STATE["I"]))


def test_stratification_record_with_edge_selector_raises() -> None:
    with pytest.raises(TypeError, match="flow edges"):
        Stratification(AGE, Source(STATE["S"]))
