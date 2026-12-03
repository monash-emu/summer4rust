"""InitialPopulation through the Python API: host validation and the evaluated ``y0``.

Ported from summer4's ``tests/test_initial_population.py``. summer4 validates in
``InitialPopulation.compile(pmap)``; here the population is attached to a model and validated by
``FlowModel.compile()``, so the same messages surface there. Evaluation goes through
``CompiledModel.initial_state``.
"""

from __future__ import annotations

import numpy as np
import pytest
import summer4rust as s4
from summer4rust import REMAINDER, Everything, InitialPopulation, Param, Property, PropertyMap, Split


def _compile(pmap, base, splits=(), params=None, shapes=None):
    m = s4.FlowModel(pmap)
    m.add_flow(s4.ExitFlow("idle", Everything(), 0.0))
    pop = InitialPopulation(base, splits=splits)
    m.set_initial_population(pop)
    return m.compile(params=shapes), params or {}


def _y0(pmap, base, splits=(), params=None, shapes=None):
    cm, p = _compile(pmap, base, splits, params, shapes)
    return cm.initial_state(p)


def _age_state_infect_map():
    age = Property("age", ("0", "5", "15"))
    state = Property("state", ("naive", "incipient", "active"))
    infect = Property("infect", ("low", "high"))
    pmap = PropertyMap.from_property(age).stratify(state).stratify(infect, where=state["active"])
    return age, state, infect, pmap


def test_unknown_property_raises():
    age = Property("age", ("0", "5"))
    other = Property("other", ("a", "b"))
    pmap = PropertyMap.from_property(age)
    with pytest.raises(ValueError, match="Unknown property"):
        _compile(pmap, {age["0"]: 1.0}, (Split(other, {"a": 0.5, "b": 0.5}),))


def test_by_equals_prop_raises():
    age = Property("age", ("0", "5"))
    pmap = PropertyMap.from_property(age)
    with pytest.raises(ValueError, match="must not equal"):
        _compile(pmap, {Everything(): 1.0}, (Split(age, Param("x"), by=(age,)),))


def test_where_mentions_prop_raises():
    age = Property("age", ("0", "5"))
    pmap = PropertyMap.from_property(age)
    with pytest.raises(ValueError, match="where must not mention"):
        _compile(pmap, {Everything(): 1.0}, (Split(age, {"0": 0.5, "5": 0.5}, where=age["0"]),))


def test_missing_mapping_keys_raises():
    age = Property("age", ("0", "5"))
    pmap = PropertyMap.from_property(age)
    with pytest.raises(ValueError, match="missing"):
        _compile(pmap, {Everything(): 1.0}, (Split(age, {"0": 1.0}),))


def test_two_remainders_raises():
    age = Property("age", ("0", "5", "15"))
    pmap = PropertyMap.from_property(age)
    with pytest.raises(ValueError, match="REMAINDER"):
        _compile(
            pmap, {Everything(): 1.0}, (Split(age, {"0": REMAINDER, "5": REMAINDER, "15": 0.1}),)
        )


def test_negative_weight_raises():
    age = Property("age", ("0", "5"))
    pmap = PropertyMap.from_property(age)
    with pytest.raises(ValueError, match="negative"):
        _compile(pmap, {Everything(): 1.0}, (Split(age, {"0": -0.1, "5": 1.1}),))


def test_weights_not_sum_one_raises():
    age = Property("age", ("0", "5"))
    pmap = PropertyMap.from_property(age)
    with pytest.raises(ValueError, match="sum to"):
        _compile(pmap, {Everything(): 1.0}, (Split(age, {"0": 0.2, "5": 0.2}),))


def test_remainder_over_one_raises():
    age = Property("age", ("0", "5"))
    pmap = PropertyMap.from_property(age)
    with pytest.raises(ValueError, match="more than 1"):
        _compile(pmap, {Everything(): 1.0}, (Split(age, {"0": 1.5, "5": REMAINDER}),))


def test_step_stage_base_raises():
    age = Property("age", ("0",))
    pmap = PropertyMap.from_property(age)
    with pytest.raises(ValueError, match="run-stage"):
        _compile(pmap, {age["0"]: s4.Time()})


def test_empty_base_selector_raises():
    age = Property("age", ("0", "5"))
    pmap = PropertyMap.from_property(age)
    with pytest.raises(ValueError, match="no compartments"):
        _compile(pmap, {s4.Nothing(): 1.0})


def test_empty_base_raises():
    age = Property("age", ("0", "5"))
    pmap = PropertyMap.from_property(age)
    with pytest.raises(ValueError, match="at least one entry"):
        _compile(pmap, {})


def test_ragged_even_default_tm6():
    age, state, infect, pmap = _age_state_infect_map()
    y = _y0(pmap, {age[a]: 1000.0 for a in age.traits})
    for a in age.traits:
        np.testing.assert_allclose(y[pmap.select(age[a])].sum(), 1000.0)
        np.testing.assert_allclose(y[pmap.select(age[a] & state["naive"])][0], 1000.0 / 3.0)
        np.testing.assert_allclose(y[pmap.select(age[a] & state["incipient"])][0], 1000.0 / 3.0)
        low = y[pmap.select(age[a] & state["active"] & infect["low"])][0]
        high = y[pmap.select(age[a] & state["active"] & infect["high"])][0]
        np.testing.assert_allclose(low, 1000.0 / 6.0)
        np.testing.assert_allclose(high, 1000.0 / 6.0)


def test_absolute_by_age_tm6():
    age, state, _infect, pmap = _age_state_infect_map()
    y = _y0(pmap, {state["naive"] & age[a]: 1000.0 for a in age.traits})
    for a in age.traits:
        np.testing.assert_allclose(y[pmap.select(state["naive"] & age[a])][0], 1000.0)
    np.testing.assert_allclose(y[pmap.select(state["incipient"])].sum(), 0.0)
    np.testing.assert_allclose(y[pmap.select(state["active"])].sum(), 0.0)


def _summer2_adjust_map():
    state = Property("state", ("S", "I", "R"))
    age = Property("age", ("young", "old"))
    loc = Property("loc", ("urban", "rural"))
    vacc = Property("vacc", ("one_dose", "two_dose", "unvacc"))
    pmap = PropertyMap.from_property(state).stratify(age).stratify(loc).stratify(vacc)
    return state, age, loc, vacc, pmap


def test_summer2_adjust_fixture():
    state, age, loc, vacc, pmap = _summer2_adjust_map()
    y = _y0(
        pmap,
        {state["S"]: 990.0, state["I"]: 10.0},
        (
            Split(age, {"young": 0.6, "old": 0.4}),
            Split(loc, {"urban": 0.8, "rural": 0.2}),
            Split(vacc, {"one_dose": 0.7, "two_dose": 0.2, "unvacc": 0.1}, where=age["old"]),
        ),
    )
    np.testing.assert_allclose(y.sum(), 1000.0)
    expected_old_urban = 990.0 * 0.4 * 0.8 * np.array([0.7, 0.2, 0.1])
    got = y[pmap.select(state["S"] & age["old"] & loc["urban"])]
    np.testing.assert_allclose(got, expected_old_urban)
    for loc_t, loc_w in (("urban", 0.8), ("rural", 0.2)):
        got_y = y[pmap.select(state["S"] & age["young"] & loc[loc_t])]
        np.testing.assert_allclose(got_y, 990.0 * 0.6 * loc_w * (1.0 / 3.0))


def test_summer2_adjust_multi_filter():
    state, age, loc, vacc, pmap = _summer2_adjust_map()
    y = _y0(
        pmap,
        {state["S"]: 990.0, state["I"]: 10.0},
        (
            Split(age, {"young": 0.6, "old": 0.4}),
            Split(loc, {"urban": 0.8, "rural": 0.2}),
            Split(
                vacc,
                {"one_dose": 0.7, "two_dose": 0.2, "unvacc": 0.1},
                where=age["old"] & loc["urban"],
            ),
        ),
    )
    np.testing.assert_allclose(y.sum(), 1000.0)
    expected = 990.0 * 0.4 * 0.8 * np.array([0.7, 0.2, 0.1])
    np.testing.assert_allclose(y[pmap.select(state["S"] & age["old"] & loc["urban"])], expected)
    rural = y[pmap.select(state["S"] & age["old"] & loc["rural"])]
    np.testing.assert_allclose(rural, 990.0 * 0.4 * 0.2 / 3.0)


def test_kiribati_shape_ki3():
    state = Property("state", ("mtb_naive", "clin_inf", "other"))
    age = Property("age", tuple(str(i) for i in range(8)))
    reach = Property("reach", ("reachable", "unreachable"))
    pmap = PropertyMap.from_property(state).stratify(age).stratify(reach)
    params = {"pop": 8000.0, "seed": 16.0, "frac": 0.25}
    y = _y0(
        pmap,
        {
            state["mtb_naive"]: Param("pop") - Param("seed"),
            state["clin_inf"]: Param("seed"),
        },
        (Split(reach, {"reachable": Param("frac"), "unreachable": REMAINDER}),),
        params,
    )
    expected = (8000.0 - 16.0) / 8.0 * 0.25
    for a in age.traits:
        row = y[pmap.select(state["mtb_naive"] & age[a] & reach["reachable"])]
        np.testing.assert_allclose(row[0], expected)


def test_by_table_from_an_array_parameter():
    age = Property("age", ("young", "old"))
    imm = Property("imm", ("yes", "no"))
    pmap = PropertyMap.from_property(age).stratify(imm)
    table = np.array([[0.8, 0.2], [0.3, 0.7]])
    y = _y0(
        pmap,
        {Everything(): 100.0},
        (Split(imm, Param("tbl"), by=(age,)),),
        {"tbl": table},
        shapes={"tbl": table},
    )
    np.testing.assert_allclose(y[pmap.select(age["young"] & imm["yes"])][0], 40.0)
    np.testing.assert_allclose(y[pmap.select(age["old"] & imm["yes"])][0], 15.0)


def test_selector_pinning_ignores_zero_weight():
    age = Property("age", ("0", "5"))
    state = Property("state", ("S", "I"))
    pmap = PropertyMap.from_property(age).stratify(state)
    y = _y0(
        pmap,
        {age["0"] & state["S"]: 100.0},
        (Split(age, {"0": 0.0, "5": 1.0}, normalize=True),),
    )
    np.testing.assert_allclose(y[pmap.select(age["0"] & state["S"])][0], 100.0)


def test_overlap_adds():
    state = Property("state", ("S", "I"))
    pmap = PropertyMap.from_property(state)
    y = _y0(pmap, {state["S"]: 10.0, Everything(): 30.0})
    np.testing.assert_allclose(y[pmap.select(state["S"])][0], 25.0)
    np.testing.assert_allclose(y[pmap.select(state["I"])][0], 15.0)


def test_normalize_true():
    age = Property("age", ("a", "b"))
    pmap = PropertyMap.from_property(age)
    y = _y0(pmap, {Everything(): 100.0}, (Split(age, {"a": 2.0, "b": 6.0}, normalize=True),))
    np.testing.assert_allclose(y[pmap.select(age["a"])][0], 25.0)
    np.testing.assert_allclose(y[pmap.select(age["b"])][0], 75.0)


def test_base_as_sequence_of_pairs_and_population_object():
    state = Property("state", ("S", "I"))
    pmap = PropertyMap.from_property(state)
    m = s4.FlowModel(pmap)
    m.add_flow(s4.ExitFlow("idle", Everything(), 0.0))
    pop = m.set_initial_population([(state["S"], 3.0), (state["I"], 4.0)])
    assert isinstance(pop, InitialPopulation)
    np.testing.assert_allclose(m.compile().initial_state({}), [3.0, 4.0])
    m.set_initial_population(InitialPopulation({state["S"]: 9.0, state["I"]: 1.0}))
    np.testing.assert_allclose(m.compile().initial_state({}), [9.0, 1.0])
    with pytest.raises(ValueError, match="only when base is a mapping"):
        m.set_initial_population(pop, splits=(Split(state, {"S": 0.5, "I": 0.5}),))
