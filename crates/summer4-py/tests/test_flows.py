"""Flows, adjustments, splits, pairings, the force of infection and ``FlowModel`` through the
Python API (spec 2.3).

Ported from summer4's ``tests/test_flows.py``, ``test_param_split.py`` and ``test_epi_foi.py``
where the case needs no run: summer4 tests call ``actualize``/``identity_join`` directly, here the
same structure is read from ``CompiledModel.flow_arrays`` and ``CompiledModel.edges``.
"""

from __future__ import annotations

import numpy as np
import pytest
import summer4rust as s4
from summer4rust import (
    EntryFlow,
    Everything,
    ExitFlow,
    FlowModel,
    FlowRef,
    Multiply,
    Overwrite,
    Param,
    Property,
    PropertyMap,
    TraitChain,
    TraitMatrix,
    TransitionFlow,
)
from summer4rust.epi import FOIKind, ForceOfInfection, MixingMatrix


def _sir_age():
    state = Property("state", ("S", "I", "R"))
    age = Property("age", ("0-4", "5-9", "10+"))
    return state, age, PropertyMap.from_property(state).stratify(age)


def _sir_age_sev():
    state, age, pm = _sir_age()
    sev = Property("severity", ("mild", "severe"))
    return state, age, sev, pm.stratify(sev, where=state["I"])


def _edge_pairs(cm, name):
    labels = cm.pmap.labels()
    e = cm.edges(name)
    return {(labels[s], labels[d]) for s, d in zip(e.src_idx, e.dest_idx, strict=True)}


# ---- FlowModel API


def test_add_flow_returns_flow_ref():
    state = Property("state", ("S", "I"))
    model = FlowModel(PropertyMap.from_property(state))
    ref = model.add_flow(ExitFlow("death", Everything(), 0.01))
    assert isinstance(ref, FlowRef)
    assert ref == FlowRef("death")
    assert ref.name == "death"
    assert [f.name for f in model.flows] == ["death"]
    assert isinstance(model.flows[0], ExitFlow)


def test_duplicate_flow_name_and_unknown_flow():
    state = Property("state", ("S", "I"))
    model = FlowModel(PropertyMap.from_property(state))
    model.add_flow(ExitFlow("death", Everything(), 0.01))
    with pytest.raises(ValueError, match="Duplicate flow name 'death'"):
        model.add_flow(ExitFlow("death", Everything(), 0.02))
    with pytest.raises(KeyError, match="Unknown flow 'nope'"):
        model.adjust_flow("nope", Multiply(0.5))
    with pytest.raises(ValueError, match="at least one adjustment"):
        model.adjust_flow("death")
    with pytest.raises(TypeError, match="Expected an Adjustment"):
        model.adjust_flow("death", 0.5)
    with pytest.raises(TypeError, match="Expected a TransitionFlow, ExitFlow or EntryFlow"):
        model.add_flow("death")


def test_copy_is_independent_and_stratify_updates_the_map():
    state, age, pm = _sir_age()
    model = FlowModel(PropertyMap.from_property(state))
    model.add_flow(TransitionFlow("inf", state["S"], state["I"], 0.1))
    other = model.copy()
    other.add_flow(ExitFlow("death", Everything(), 0.01))
    assert len(model.flows) == 1 and len(other.flows) == 2
    assert model.pmap.size == 3
    model.stratify(age)
    assert model.pmap.size == 9 and other.pmap.size == 3
    assert model.pmap == pm
    cm = model.compile()
    assert cm.n_states == 9


def test_flow_arguments_are_checked():
    state = Property("state", ("S", "I"))
    with pytest.raises(TypeError, match="Expected a Selector, got str"):
        TransitionFlow("f", "S", state["I"], 0.1)
    with pytest.raises(TypeError):
        TransitionFlow("f", s4.Source(state["S"]), state["I"], 0.1)
    with pytest.raises(TypeError, match="pairing must be"):
        TransitionFlow("f", state["S"], state["I"], 0.1, pairing="x")
    with pytest.raises(TypeError, match="cannot convert|Cannot convert"):
        ExitFlow("f", state["S"], "fast")


def test_flow_ref_cycle_raises():
    state = Property("state", ("S", "I"))
    model = FlowModel(PropertyMap.from_property(state))
    model.add_flow(ExitFlow("a", state["S"], FlowRef("b").sum_by()))
    model.add_flow(ExitFlow("b", state["I"], FlowRef("a").sum_by()))
    with pytest.raises(ValueError, match="Cyclic"):
        model.compile()


def test_unknown_flow_ref_raises_at_compile():
    state = Property("state", ("S", "I"))
    model = FlowModel(PropertyMap.from_property(state))
    model.add_flow(ExitFlow("a", state["S"], FlowRef("ghost").sum_by()))
    with pytest.raises(KeyError, match="ghost"):
        model.compile()


def test_transform_is_refused():
    with pytest.raises(TypeError, match="Transform is not supported by summer4rust"):
        s4.Transform(min, 1.0)


# ---- joins, pairings and strict pairing


def test_identity_join_present_source_raises_under_strict_pairing():
    state, age, pm = _sir_age()
    model = FlowModel(pm)
    model.add_flow(TransitionFlow("f", age.present() & state["S"], state["I"], 0.1))
    with pytest.raises(ValueError, match="strict_pairing"):
        model.compile()
    assert model.compile(strict_pairing=False).n_states == 9


def test_ageing_chain_has_no_top_band_edge():
    state, age, pm = _sir_age()
    model = FlowModel(pm)
    model.add_flow(
        TransitionFlow(
            "ageing",
            age.present(),
            age.present(),
            0.2,
            pairing=TraitChain(age, (("0-4", "5-9"), ("5-9", "10+"))),
        )
    )
    cm = model.compile()
    pairs = _edge_pairs(cm, "ageing")
    assert cm.edges("ageing").n_edges == 6  # 3 states x 2 steps
    assert ("state=S_age=0-4", "state=S_age=5-9") in pairs
    assert ("state=I_age=5-9", "state=I_age=10+") in pairs
    assert not any(src.endswith("age=10+") for src, _ in pairs)


def test_ageing_chain_pair_rates_are_edge_scales():
    state, age, pm = _sir_age()
    model = FlowModel(pm)
    model.add_flow(
        TransitionFlow(
            "ageing",
            age.present(),
            age.present(),
            1.0,
            pairing=TraitChain(age, (("0-4", "5-9"), ("5-9", "10+")), rates=(0.2, 0.1)),
        )
    )
    cm = model.compile()
    labels = cm.pmap.labels()
    fa = cm.flow_arrays("ageing")
    scale = fa["scale"]
    src = [labels[i] for i in fa["src_idx"]]
    np.testing.assert_allclose([s for s, lab in zip(scale, src) if "age=0-4" in lab], 0.2)
    np.testing.assert_allclose([s for s, lab in zip(scale, src) if "age=5-9" in lab], 0.1)
    assert fa["pair_src_codes"] is None  # a chain has no pair codes
    assert fa["adjust_masks"] == []


def test_chain_rate_expression_becomes_an_adjustment_mask():
    state, age, pm = _sir_age()
    model = FlowModel(pm)
    model.add_flow(
        TransitionFlow(
            "ageing",
            age.present(),
            age.present(),
            1.0,
            pairing=TraitChain(age, (("0-4", "5-9"), ("5-9", "10+")), rates=(Param("a"), 0.1)),
        )
    )
    cm = model.compile()
    fa = cm.flow_arrays("ageing")
    assert len(fa["adjust_masks"]) == 1
    assert fa["adjust_masks"][0].sum() == 3  # the 0-4 -> 5-9 edges of three states
    assert cm.param_names() == [("a",)]


def test_trait_chain_errors():
    _state, age, _pm = _sir_age()
    with pytest.raises(ValueError, match="at least one trait pair"):
        TraitChain(age, ())
    with pytest.raises(KeyError, match="Unknown trait in chain"):
        TraitChain(age, (("0-4", "nope"),))
    with pytest.raises(ValueError, match="does not match"):
        TraitChain(age, (("0-4", "5-9"),), rates=(0.1, 0.2))
    with pytest.raises(TypeError, match="TraitChain rate must be"):
        TraitChain(age, (("0-4", "5-9"),), rates=("fast",))
    assert TraitChain(age, (("0-4", "5-9"),)).pairs == [("0-4", "5-9")]
    assert TraitChain(age, (("0-4", "5-9"),)).property == age


def test_from_breakpoints():
    age = Property("age", ("0", "5", "15"))
    chain = TraitChain.from_breakpoints(age)
    assert chain.pairs == [("0", "5"), ("5", "15")]
    with pytest.raises(ValueError, match="numeric lower bound"):
        TraitChain.from_breakpoints(Property("age", ("0-4", "5-9", "10+")))
    with pytest.raises(ValueError, match="strictly increasing"):
        TraitChain.from_breakpoints(Property("age", ("0", "10", "5")))
    with pytest.raises(ValueError, match="at least two traits"):
        TraitChain.from_breakpoints(Property("age", ("0",)))
    with pytest.raises(ValueError, match="unit must be positive"):
        TraitChain.from_breakpoints(Property("age", ("0", "5")), unit=0.0)


def test_sparse_matrix_emits_nonzero_location_edges():
    state = Property("state", ("S", "I"))
    loc = Property("location", ("north", "south"))
    pm = PropertyMap.from_property(state).stratify(loc)
    matrix = np.array([[0.0, 0.1], [0.2, 0.0]])
    model = FlowModel(pm)
    model.add_flow(
        TransitionFlow(
            "migration", loc.present(), loc.present(), 1.0, pairing=TraitMatrix(loc, matrix)
        )
    )
    cm = model.compile()
    fa = cm.flow_arrays("migration")
    assert fa["n_edges"] == 4  # 2 states x 2 directed location edges
    np.testing.assert_allclose(sorted(fa["scale"].tolist()), [0.1, 0.1, 0.2, 0.2])
    assert fa["pair_src_codes"] is not None and fa["pair_dest_codes"] is not None


def test_trait_matrix_wrong_shape():
    loc = Property("location", ("north", "south"))
    with pytest.raises(ValueError, match="location"):
        TraitMatrix(loc, np.zeros((3, 3)))


# ---- destination splits


def test_ragged_dest_defaults_to_equal_split():
    state, _age, _sev, pm = _sir_age_sev()
    model = FlowModel(pm)
    model.add_flow(TransitionFlow("inf", state["S"], state["I"], 0.1))
    fa = model.compile().flow_arrays("inf")
    assert fa["n_edges"] == 6
    np.testing.assert_allclose(fa["weight"], 0.5)


def test_explicit_split_ratios():
    state, _age, sev, pm = _sir_age_sev()
    model = FlowModel(pm)
    model.add_flow(
        TransitionFlow(
            "inf", state["S"], state["I"], 0.1, split={sev: {"mild": 0.8, "severe": 0.2}}
        )
    )
    cm = model.compile()
    labels = cm.pmap.labels()
    fa = cm.flow_arrays("inf")
    for lab, w in zip((labels[d] for d in fa["dest_idx"]), fa["weight"], strict=True):
        np.testing.assert_allclose(w, 0.8 if "mild" in lab else 0.2)
    assert fa["dynsplit_codes"] is None


def test_split_by_name_and_dynamic_split():
    state, _age, sev, pm = _sir_age_sev()
    model = FlowModel(pm)
    model.add_flow(
        TransitionFlow(
            "inf",
            state["S"],
            state["I"],
            0.1,
            split={"severity": {"mild": 1.0 - Param("p"), "severe": Param("p")}},
        )
    )
    cm = model.compile()
    fa = cm.flow_arrays("inf")
    assert fa["dynsplit_codes"] is not None
    assert fa["dynsplit_codes"].shape == (1, 6)
    assert cm.param_names() == [("p",)]


def test_split_product_and_renorm_with_two_dest_properties():
    state, age, pm = _sir_age()
    sev = Property("severity", ("mild", "severe"))
    strain = Property("strain", ("a", "b"))
    pm = pm.stratify(sev, where=state["I"]).stratify(strain, where=sev["severe"])
    model = FlowModel(pm)
    model.add_flow(
        TransitionFlow(
            "inf", state["S"], state["I"], 0.1, split={sev: {"mild": 0.8, "severe": 0.2}}
        )
    )
    cm = model.compile()
    labels = cm.pmap.labels()
    fa = cm.flow_arrays("inf")
    src = int(pm.select(state["S"] & age["0-4"])[0])
    sel = fa["src_idx"] == src
    by_label = {labels[d]: w for d, w in zip(fa["dest_idx"][sel], fa["weight"][sel], strict=True)}
    assert len(by_label) == 3
    np.testing.assert_allclose(sum(by_label.values()), 1.0)
    np.testing.assert_allclose([w for k, w in by_label.items() if "mild" in k], [0.8 / 1.2])
    np.testing.assert_allclose([w for k, w in by_label.items() if "severe" in k], [0.2 / 1.2] * 2)


def test_split_errors():
    state, age, sev, pm = _sir_age_sev()

    def compile_with(split):
        model = FlowModel(pm)
        model.add_flow(TransitionFlow("inf", state["S"], state["I"], 0.1, split=split))
        return model.compile()

    with pytest.raises(ValueError, match="must name every trait"):
        compile_with({sev: {"mild": 1.0}})
    with pytest.raises(ValueError, match="must sum to 1"):
        compile_with({sev: {"mild": 0.5, "severe": 0.6}})
    with pytest.raises(ValueError, match="not a dest-only property"):
        compile_with({age: {"0-4": 1.0, "5-9": 0.0, "10+": 0.0}})
    with pytest.raises(TypeError, match="split proportions must be"):
        compile_with({sev: {"mild": "a", "severe": 0.5}})
    with pytest.raises(TypeError, match="split keys must be"):
        compile_with({3: {"mild": 0.5, "severe": 0.5}})


def test_entry_flow_split_and_exit_flow_absolute():
    state, _age, sev, pm = _sir_age_sev()
    model = FlowModel(pm)
    model.add_flow(EntryFlow("birth", state["I"], 2.0, split={sev: {"mild": 0.5, "severe": 0.5}}))
    model.add_flow(ExitFlow("leave", state["S"], 3.0, absolute=True))
    cm = model.compile()
    assert cm.flow_arrays("birth")["kind"] == "entry"
    assert cm.flow_arrays("birth")["src_idx"] is None
    assert cm.flow_arrays("leave")["absolute"] is True
    assert cm.flow_arrays("leave")["dest_idx"] is None
    assert cm.edges("leave").dest_idx is None
    assert cm.edges("birth").labels()[0].startswith("-> ")
    assert cm.edges("leave").labels()[0].endswith(" ->")


# ---- adjustments


def test_adjustment_objects():
    _state, age, _pm = _sir_age()
    m = Multiply(0.5, where=age["0-4"], precedence=3)
    assert isinstance(m, s4.Adjustment) and isinstance(m, Multiply)
    assert m.precedence == 3 and m.where == age["0-4"]
    assert repr(m.value) == "Const(value=0.5)"
    o = Overwrite(0.0, where=s4.Dest(age["5-9"]))
    assert isinstance(o, Overwrite) and o.precedence is None
    assert isinstance(o.where, s4.Dest)
    assert Multiply(Param("a")).where is None
    with pytest.raises(TypeError):
        Multiply(0.5, where="young")


def test_adjust_where_masks():
    state, age, pm = _sir_age()
    model = FlowModel(pm)
    model.add_flow(
        TransitionFlow(
            "inf",
            state["S"],
            state["I"],
            0.2,
            adjust=[Overwrite(0.0, where=age["0-4"]), Multiply(0.5, where=s4.Dest(age["10+"]))],
        )
    )
    model.add_flow(ExitFlow("death", Everything(), 0.01, adjust=Multiply(2.0)))
    cm = model.compile()
    masks = cm.flow_arrays("inf")["adjust_masks"]
    assert len(masks) == 2
    labels = cm.pmap.labels()
    src = [labels[i] for i in cm.flow_arrays("inf")["src_idx"]]
    # Canonical order: the Overwrite (level 0) first, then the Multiply (level 1).
    assert [bool(v) for v in masks[0]] == ["age=0-4" in lab for lab in src]
    dst = [labels[i] for i in cm.flow_arrays("inf")["dest_idx"]]
    assert [bool(v) for v in masks[1]] == ["age=10+" in lab for lab in dst]
    assert cm.flow_arrays("death")["adjust_masks"] == [None]


def test_adjust_flow_appends_and_returns_flow_ref():
    state, age, pm = _sir_age()
    model = FlowModel(pm)
    model.add_flow(TransitionFlow("inf", state["S"], state["I"], 0.2))
    ref = model.adjust_flow("inf", Multiply(0.5, where=age["0-4"]), Overwrite(1.0, precedence=-1))
    assert ref == FlowRef("inf")
    assert len(model.flows[0].adjust) == 2
    assert isinstance(model.flows[0].adjust[1], Overwrite)
    assert model.flows[0].adjust[1].precedence == -1


# ---- force of infection and mixing


def _sir_with(rate):
    state = Property("state", ("S", "I", "R"))
    age = Property("age", ("child", "adult"))
    pm = PropertyMap.from_property(state).stratify(age)
    model = FlowModel(pm)
    model.add_flow(TransitionFlow("infection", state["S"], state["I"], rate(state, age)))
    return model, state, age


def test_foi_kinds_compile():
    for kind, extra in (
        (FOIKind.FREQUENCY, {}),
        ("density", {}),
        ("generalised", {"exponent": Param("e")}),
    ):
        model, *_ = _sir_with(
            lambda state, age: ForceOfInfection(
                "foi", infectious=state["I"], kind=kind, contact_rate=Param("beta"), **extra
            )
        )
        cm = model.compile()
        assert ("beta",) in cm.param_names()


def test_foi_grouped_with_weights_denominator_and_normalisation():
    model, *_ = _sir_with(
        lambda state, age: ForceOfInfection(
            "foi",
            infectious=state["I"],
            group_by=age,
            contact_rate=Param("beta"),
            denominator=state["S"] | state["I"],
            infectiousness={"child": 0.5, "adult": Param("w")},
            normalize_infectiousness="population",
        )
    )
    assert sorted(model.compile().param_names()) == [("beta",), ("w",)]
    model, state, age = _sir_with(
        lambda state, age: ForceOfInfection(
            "foi",
            infectious=state["I"],
            infectiousness=[(age["child"], 0.5)],
            normalize_infectiousness=s4.epi.InfectiousnessNormalize.MEAN,
        )
    )
    assert model.compile().n_states == 6


def test_foi_error_messages_are_summer4s():
    state = Property("state", ("S", "I"))
    age = Property("age", ("a", "b"))
    other = Property("other", ("x", "y"))
    mix = MixingMatrix(age, np.ones((2, 2)))
    with pytest.raises(ValueError, match="kind=FOIKind.GENERALISED requires exponent="):
        ForceOfInfection("f", infectious=state["I"], kind="generalised")
    with pytest.raises(ValueError, match="exponent= is only valid with kind=FOIKind.GENERALISED"):
        ForceOfInfection("f", infectious=state["I"], exponent=2.0)
    with pytest.raises(ValueError, match="mixing= needs group_by="):
        ForceOfInfection("f", infectious=state["I"], mixing=mix)
    with pytest.raises(ValueError, match="does not match ForceOfInfection group_by"):
        ForceOfInfection("f", infectious=state["I"], group_by=other, mixing=mix)
    with pytest.raises(ValueError, match="kind must be"):
        ForceOfInfection("f", infectious=state["I"], kind="weird")
    with pytest.raises(TypeError, match="callable"):
        ForceOfInfection("f", infectious=state["I"], kind=lambda i, n: i / n)
    with pytest.raises(TypeError, match="trait mapping when group_by is None"):
        ForceOfInfection("f", infectious=state["I"], infectiousness={"a": 1.0})
    with pytest.raises(ValueError, match="normalize_infectiousness"):
        ForceOfInfection("f", infectious=state["I"], normalize_infectiousness="sum")
    with pytest.raises(TypeError, match="Expected a Selector"):
        ForceOfInfection("f", infectious="I")


def test_mixing_matrix_validation_and_normalisation():
    age = Property("age", ("a", "b"))
    with pytest.raises(ValueError, match=r"MixingMatrix for 'age' expects shape \(2, 2\), got \(3, 3\)"):
        MixingMatrix(age, np.ones((3, 3)))
    with pytest.raises(ValueError, match="cannot normalize rows with a zero sum"):
        MixingMatrix(age, [[1.0, 1.0], [0.0, 0.0]])
    with pytest.raises(TypeError, match="MixingMatrix matrix must be"):
        MixingMatrix(age, "dense")
    with pytest.raises(ValueError, match="normalize must be"):
        MixingMatrix(age, np.ones((2, 2)), normalize="cols")
    assert MixingMatrix(age, [[1.0, 0.0], [0.0, 0.0]], normalize="none").prop == age
    assert MixingMatrix(age, Param("contacts"), check_reciprocal=True).prop == age
