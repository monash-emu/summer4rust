"""The parity-ladder models, written once in summer4's spelling.

Every builder takes the package as an argument (``summer4rust``, or ``summer4`` in the live
comparison) and returns a ``FlowModel`` with an initial population. They are transcribed from the
summer4 notebook or test each case's ``meta.json["source"]`` names, and equal the Rust builders of
``summer4-parity/src/models.rs``.
"""

from __future__ import annotations

import importlib

PROPERTY_ARGS = ("state", ("S", "I", "R"))


def _epi(s4):
    return importlib.import_module(s4.__name__ + ".epi")


def _foi(s4, name, infectious, contact, group_by=None, mixing=None):
    kwargs = {"infectious": infectious, "contact_rate": s4.Param(contact)}
    if group_by is not None:
        kwargs["group_by"] = group_by
    if mixing is not None:
        kwargs["mixing"] = mixing
    return _epi(s4).ForceOfInfection(name, **kwargs)


def sir(s4):
    """The SIR property and its map."""
    state = s4.Property(*PROPERTY_ARGS)
    return state, s4.PropertyMap.from_property(state)


def p1(s4):
    """P1: ``tests/helpers/loss.py::analytic_sir_model`` (constant rates)."""
    state, pm = sir(s4)
    m = s4.FlowModel(pm)
    m.add_flow(s4.TransitionFlow("infection", state["S"], state["I"], 0.3))
    m.add_flow(s4.TransitionFlow("recovery", state["I"], state["R"], 0.1))
    m.set_initial_population({state["S"]: 999.0, state["I"]: 1.0})
    return m


def _basic_sir(s4, recovery, s, i):
    state, pm = sir(s4)
    m = s4.FlowModel(pm)
    m.add_flow(
        s4.TransitionFlow(
            "infection",
            state["S"],
            state["I"],
            _foi(s4, "infection", state["I"], "contact_rate"),
        )
    )
    m.add_flow(s4.TransitionFlow("recovery", state["I"], state["R"], recovery))
    m.set_initial_population({state["S"]: s, state["I"]: i})
    return m


def p2(s4):
    """P2: ``01-basic-model.ipynb``."""
    return _basic_sir(s4, s4.Param("recovery_rate"), 990.0, 10.0)


def p3(s4):
    """P3: ``09-predator-prey.ipynb``."""
    species = s4.Property("species", ("prey", "predator"))
    m = s4.FlowModel(s4.PropertyMap.from_property(species))
    prey, predator = species["prey"], species["predator"]
    m.add_flow(s4.EntryFlow("prey_birth", prey, s4.Param("alpha") * s4.Reduce(where=prey)))
    m.add_flow(s4.ExitFlow("prey_death", prey, s4.Param("mu")))
    m.add_flow(s4.ExitFlow("predation", prey, s4.Param("a") * s4.Reduce(where=predator)))
    m.add_flow(
        s4.EntryFlow(
            "predator_birth",
            predator,
            s4.Param("e") * s4.FlowRef("predation").sum_by(),
        )
    )
    m.add_flow(s4.ExitFlow("predator_death", predator, s4.Param("d")))
    return m


def p5a(s4):
    """P5a: ``05-stratification.ipynb``, SIR x age with ``Split(state, ...)``."""
    state, pm = sir(s4)
    age = s4.Property("age", ("young", "old"))
    m = s4.FlowModel(pm)
    m.add_flow(
        s4.TransitionFlow(
            "infection", state["S"], state["I"], _foi(s4, "foi", state["I"], "beta")
        )
    )
    m.add_flow(s4.TransitionFlow("recovery", state["I"], state["R"], s4.Param("gamma")))
    m.stratify(age)
    m.adjust_flow("infection", s4.Multiply(0.5, where=age["young"]))
    m.adjust_flow("recovery", s4.Multiply(0.5, where=age["old"]))
    m.set_initial_population(
        {age["young"]: 700.0, age["old"]: 300.0},
        splits=(s4.Split(state, {"S": 0.99, "I": 0.01, "R": 0.0}),),
    )
    return m


def tb(s4, adjusted):
    """P5b (``adjusted=False``, dynamic split) and P5b_adjust (``Dest`` adjustments)."""
    stage = s4.Property("stage", ("incipient", "active", "cleared"))
    focus = s4.Property("focus", ("low", "high"))
    pm = s4.PropertyMap.from_property(stage).stratify(focus, where=stage["active"])
    m = s4.FlowModel(pm)
    p = s4.Param("prop_infectious")
    kwargs = {}
    if adjusted:
        kwargs["adjust"] = [
            s4.Multiply(2.0 * (1.0 - p), where=s4.Dest(focus["low"])),
            s4.Multiply(2.0 * p, where=s4.Dest(focus["high"])),
        ]
    else:
        kwargs["split"] = {focus: {"low": 1.0 - p, "high": p}}
    m.add_flow(
        s4.TransitionFlow(
            "progression",
            stage["incipient"],
            stage["active"],
            s4.Param("progression_rate"),
            **kwargs,
        )
    )
    m.add_flow(
        s4.TransitionFlow(
            "clearance",
            stage["active"],
            stage["cleared"],
            s4.Param("clearance_rate"),
            adjust=[s4.Multiply(s4.Param("high_focus_clearance"), where=focus["high"])],
        )
    )
    m.set_initial_population({stage["incipient"]: 1000.0})
    return m


def p5b(s4):
    """P5b: ragged stratification with a dynamic split."""
    return tb(s4, False)


def p5b_adjust(s4):
    """P5b_adjust: the same model through ``Dest`` adjustments."""
    return tb(s4, True)


def mixing_model(s4, matrix):
    """P6: ``06-mixing.ipynb``, proportionate or assortative mixing."""
    state = s4.Property(*PROPERTY_ARGS)
    age = s4.Property("age", ("child", "adult", "elder"))
    pm = s4.PropertyMap.from_property(state).stratify(age)
    epi = _epi(s4)
    mixing = epi.MixingMatrix(age, matrix, normalize="rows", check_reciprocal=False)
    m = s4.FlowModel(pm)
    m.add_flow(
        s4.TransitionFlow(
            "infection",
            state["S"],
            state["I"],
            _foi(s4, "foi", state["I"], "contact_rate", group_by=age, mixing=mixing),
        )
    )
    m.add_flow(s4.TransitionFlow("recovery", state["I"], state["R"], 0.2))
    m.add_flow(
        s4.TransitionFlow(
            "ageing",
            age.present(),
            age.present(),
            1.0,
            pairing=s4.TraitChain(
                age,
                (("child", "adult"), ("adult", "elder")),
                rates=(1.0 / 15.0, 1.0 / 45.0),
            ),
        )
    )
    m.set_initial_population(
        {
            state["S"] & age["child"]: 2990.0,
            state["I"] & age["child"]: 10.0,
            state["S"] & age["adult"]: 5000.0,
            state["S"] & age["elder"]: 2000.0,
        }
    )
    return m


PROPORTIONATE = [[1.0] * 3 for _ in range(3)]
ASSORTATIVE = [[0.8, 0.15, 0.05], [0.1, 0.8, 0.1], [0.05, 0.15, 0.8]]


def p6_proportionate(s4):
    """P6 with proportionate mixing."""
    return mixing_model(s4, PROPORTIONATE)


def p6_assortative(s4):
    """P6 with assortative mixing."""
    return mixing_model(s4, ASSORTATIVE)


def p7(s4):
    """P7: ``08-calibration.ipynb``, recovery fixed at 0.2."""
    return _basic_sir(s4, 0.2, 9990.0, 10.0)


LADDER = {
    "P1": p1,
    "P2": p2,
    "P3": p3,
    "P5a": p5a,
    "P5b": p5b,
    "P5b_adjust": p5b_adjust,
    "P6_proportionate": p6_proportionate,
    "P6_assortative": p6_assortative,
    "P7": p7,
}
