"""Ports of summer4's test_properties.py, test_selectors.py and test_propertymap.py.

Tests that need JAX, polars or summer4 internals (query cache, ``Property._mangled``) are left
out; reprs are hard-coded from summer4's output.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from summer4rust import (
    Absent,
    And,
    Dest,
    Everything,
    IsIn,
    Not,
    Nothing,
    Or,
    Present,
    Property,
    PropertyMap,
    Selector,
    Source,
    Stratification,
    Trait,
)

# ---------------------------------------------------------------- test_properties.py


def test_property_assigns_codes_in_order() -> None:
    age = Property("age", ("0-4", "5-9", "10+"))
    assert age.trait("0-4") == Trait(property="age", name="0-4", code=0)
    assert age.trait("10+").code == 2


def test_getitem_single_and_multi() -> None:
    age = Property("age", ("0-4", "5-9", "10+"))
    assert age["0-4"] == Trait(property="age", name="0-4", code=0)
    assert age["0-4", "10+"] == IsIn(property="age", names=("0-4", "10+"))
    assert age[("0-4", "5-9")] == age.isin(("0-4", "5-9"))


def test_present_and_absent() -> None:
    age = Property("age", ("0-4", "5-9"))
    assert age.present() == Present(property="age")
    assert age.absent() == Absent(property="age")


def test_empty_name_raises() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        Property("", ("a",))


def test_non_identifier_name_raises() -> None:
    with pytest.raises(ValueError, match="identifier"):
        Property("age@dest", ("young", "old"))
    with pytest.raises(ValueError, match="identifier"):
        Property("age-band", ("young", "old"))


def test_empty_traits_raises() -> None:
    with pytest.raises(ValueError, match="at least one trait"):
        Property("age", ())


def test_duplicate_traits_raise() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        Property("age", ("young", "young"))


def test_empty_trait_name_raises() -> None:
    with pytest.raises(ValueError, match="empty trait"):
        Property("age", ("young", ""))


def test_unknown_trait_raises() -> None:
    age = Property("age", ("0-4", "5-9"))
    with pytest.raises(KeyError, match="old"):
        age["old"]
    with pytest.raises(KeyError, match="old"):
        age.isin(("0-4", "old"))


def test_empty_isin_raises() -> None:
    age = Property("age", ("0-4",))
    with pytest.raises(ValueError, match="at least one"):
        age.isin(())


def test_equal_properties_are_equal() -> None:
    a = Property("age", ("0-4", "5-9"))
    b = Property("age", ("0-4", "5-9"))
    assert a == b
    assert hash(a) == hash(b)
    assert hash(a.trait("0-4")) == hash(b.trait("0-4"))


def test_traits_may_be_a_list_and_read_back_as_a_tuple() -> None:
    age = Property("age", ["a", "b"])
    assert age.traits == ("a", "b")
    assert age.name == "age"
    assert age == Property("age", ("a", "b"))


def test_bare_string_traits_raise_type_error() -> None:
    with pytest.raises(TypeError, match="not a string"):
        Property("age", "abc")


# ---------------------------------------------------------------- test_selectors.py


def _sir_age_severity():
    state = Property("state", ("S", "I", "R"))
    age = Property("age", ("child", "adult"))
    sev = Property("severity", ("mild", "severe"))
    pm = PropertyMap.from_property(state).stratify(age).stratify(sev, where=state["I"])
    return state, age, sev, pm


def test_operators_build_and_or_not() -> None:
    state = Property("state", ("S", "I", "R"))
    age = Property("age", ("child", "adult"))
    assert (state["I"] & age["child"]) == And(state["I"], age["child"])
    assert (state["I"] | age["child"]) == Or(state["I"], age["child"])
    assert ~state["I"] == Not(state["I"])


def test_selector_bool_raises() -> None:
    state = Property("state", ("S", "I"))
    with pytest.raises(TypeError, match="cannot be used as booleans"):
        bool(state["I"])
    with pytest.raises(TypeError, match="cannot be used as booleans"):
        if state["I"]:  # noqa: SIM102
            pass


def test_and_with_non_selector_is_notimplemented() -> None:
    state = Property("state", ("S", "I"))
    with pytest.raises(TypeError):
        _ = state["I"] & 1  # type: ignore[operator]


def test_everything_and_nothing() -> None:
    state, _age, _sev, pm = _sir_age_severity()
    assert pm.select(Everything()).tolist() == list(range(pm.size))
    assert pm.select(Nothing()).tolist() == []
    assert pm.select(Everything() & state["S"]).tolist() == pm.select(state["S"]).tolist()
    assert pm.select(Nothing() | state["S"]).tolist() == pm.select(state["S"]).tolist()


def test_selectors_are_hashable() -> None:
    state = Property("state", ("S", "I"))
    sel = state["S"] & ~state["I"]
    assert isinstance(sel, Selector)
    cache = {sel: "ok"}
    assert cache[state["S"] & ~state["I"]] == "ok"


def test_source_and_dest_compose() -> None:
    state = Property("state", ("S", "I", "R"))
    edge = Source(state["S"]) & Dest(state["I"])
    assert isinstance(edge, And)
    assert edge == And(Source(state["S"]), Dest(state["I"]))
    assert ~Source(state["I"]) == Not(Source(state["I"]))
    assert edge.left == Source(state["S"])
    assert edge.right.inner == state["I"]


def test_mixing_compartment_and_edge_selectors_raises_type_error() -> None:
    """B7 / N28: raised at construction, not at use."""
    state = Property("state", ("S", "I", "R"))
    with pytest.raises(TypeError, match="compartment selector; on a flow it must be wrapped"):
        _ = state["S"] & Source(state["I"])
    with pytest.raises(TypeError, match="Trait is a compartment selector"):
        _ = Dest(state["I"]) | state["S"]
    with pytest.raises(TypeError, match="Everything is a compartment selector"):
        And(Everything(), Source(state["I"]))
    with pytest.raises(TypeError, match="cannot be nested"):
        Source(Dest(state["I"]))


def test_node_accessors() -> None:
    state = Property("state", ("S", "I", "R"))
    sel = state["S"] & ~state["I"]
    assert sel.left == state["S"]
    assert sel.right.inner == state["I"]
    assert state["S", "R"].names == ("S", "R")
    assert state["S", "R"].property == "state"
    assert state["S"].property == "state"
    assert state["S"].name == "S"
    assert state.present().property == "state"


def test_isin_validation() -> None:
    with pytest.raises(ValueError, match="at least one trait name"):
        IsIn("state", ())
    with pytest.raises(ValueError, match="duplicate trait names"):
        IsIn("state", ("S", "S"))


# ---------------------------------------------------------------- test_propertymap.py


def _sir():
    state = Property("state", ("S", "I", "R"))
    return state, PropertyMap.from_property(state)


def test_from_property_one_row_per_trait() -> None:
    state, pm = _sir()
    assert pm.size == 3
    assert pm.n_properties == 1
    assert pm.select(state["S"]).tolist() == [0]
    assert pm.select(state["I"]).tolist() == [1]
    assert pm.select(state["R"]).tolist() == [2]
    assert pm.labels() == ("state=S", "state=I", "state=R")


def test_full_stratification_is_cartesian() -> None:
    state, pm = _sir()
    age = Property("age", ("child", "adult"))
    pm = pm.stratify(age)
    assert pm.size == 6
    assert pm.select(state["S"]).tolist() == [0, 1]
    assert pm.select(age["child"]).tolist() == [0, 2, 4]
    np.testing.assert_array_equal(pm.parent_row, np.array([0, 0, 1, 1, 2, 2], dtype=np.int32))


def test_partial_stratification_is_ragged() -> None:
    state, pm = _sir()
    age = Property("age", ("child", "adult"))
    sev = Property("severity", ("mild", "severe"))
    pm = pm.stratify(age).stratify(sev, where=state["I"])
    assert pm.size == 8  # S x 2 + I x 2 x 2 + R x 2
    assert pm.select(sev.present()).tolist() == pm.select(state["I"]).tolist()
    assert pm.select(sev.absent()).tolist() == pm.select(state["S"] | state["R"]).tolist()


def test_stratification_expands_in_place() -> None:
    """New strata of a matched compartment are contiguous."""
    state, pm = _sir()
    sev = Property("severity", ("mild", "severe"))
    pm = pm.stratify(sev, where=state["I"])
    infected = pm.select(state["I"])
    assert infected.tolist() == [1, 2]
    assert np.array_equal(infected, np.arange(infected[0], infected[-1] + 1))
    assert pm.select(state["S"]).tolist() == [0]
    assert pm.select(state["R"]).tolist() == [3]


def test_stratification_record_apply() -> None:
    _state, pm = _sir()
    age = Property("age", ("child", "adult"))
    out = Stratification(age).apply(pm)
    assert out == pm.stratify(age)
    assert len(out.history) == 1
    assert out.history[0].property == age
    assert out.history[0].where is None


def test_duplicate_property_raises() -> None:
    state, pm = _sir()
    with pytest.raises(ValueError, match="already on this map"):
        pm.stratify(state)


def test_unknown_property_in_query_raises() -> None:
    _state, pm = _sir()
    age = Property("age", ("child", "adult"))
    with pytest.raises(KeyError, match="age"):
        pm.select(age["child"])


def test_unknown_trait_in_isin_raises() -> None:
    _state, pm = _sir()
    with pytest.raises(KeyError, match="X"):
        pm.select(IsIn(property="state", names=("X",)))


def test_select_one() -> None:
    state, pm = _sir()
    assert pm.select_one(state["I"]) == 1
    with pytest.raises(ValueError, match="exactly one"):
        pm.select_one(state["S"] | state["I"])


def test_three_valued_ragged_partition() -> None:
    """mild, ~mild, and absent(severity) partition the map."""
    state = Property("state", ("S", "I", "R"))
    sev = Property("severity", ("mild", "severe"))
    pm = PropertyMap.from_property(state).stratify(sev, where=state["I"])
    mild = set(pm.select(sev["mild"]).tolist())
    not_mild = set(pm.select(~sev["mild"]).tolist())
    absent = set(pm.select(sev.absent()).tolist())
    assert mild.isdisjoint(not_mild)
    assert mild.isdisjoint(absent)
    assert not_mild.isdisjoint(absent)
    assert mild | not_mild | absent == set(range(pm.size))
    assert mild == set(pm.select(state["I"] & sev["mild"]).tolist())
    assert not_mild == set(pm.select(sev["severe"]).tolist())
    assert absent == set(pm.select(state["S"] | state["R"]).tolist())
    assert 0 not in mild and 0 not in not_mild


def test_present_is_two_valued() -> None:
    state = Property("state", ("S", "I"))
    sev = Property("severity", ("mild", "severe"))
    pm = PropertyMap.from_property(state).stratify(sev, where=state["I"])
    assert set(pm.select(sev.present()).tolist()) | set(pm.select(sev.absent()).tolist()) == set(
        range(pm.size)
    )
    assert pm.select(~sev.present()).tolist() == pm.select(sev.absent()).tolist()


def test_partition_covers_present() -> None:
    _state, pm = _sir()
    age = Property("age", ("child", "adult"))
    pm = pm.stratify(age)
    parts = pm.partition(age)
    stacked = np.concatenate(list(parts.values()))
    assert len(stacked) == len(np.unique(stacked))
    np.testing.assert_array_equal(np.sort(stacked), pm.select(age.present()))


def test_group_by_combinations() -> None:
    state, pm = _sir()
    age = Property("age", ("child", "adult"))
    pm = pm.stratify(age)
    groups = pm.group_by(state, age)
    assert len(groups) == 6
    seen: set[int] = set()
    for _key, idx in groups.items():
        seen.update(int(i) for i in idx)
    assert seen == set(range(pm.size))


def test_group_by_skips_absent() -> None:
    state, pm = _sir()
    sev = Property("severity", ("mild", "severe"))
    pm = pm.stratify(sev, where=state["I"])
    groups = pm.group_by(sev)
    assert len(groups) == 2
    covered = {int(i) for _key, idx in groups.items() for i in idx}
    assert covered == set(pm.select(sev.present()).tolist())


def test_group_by_empty_raises() -> None:
    _state, pm = _sir()
    with pytest.raises(ValueError, match="at least one"):
        pm.group_by()


def test_group_ids_are_product_map_rows() -> None:
    state, pm = _sir()
    sev = Property("severity", ("mild", "severe"))
    pm = pm.stratify(sev, where=state["I"])
    ids, n_groups = pm.group_ids(state, sev)
    assert n_groups == 6
    assert ids.dtype == np.int32
    # S and R lack severity: -1; I rows are state code 1 -> 1 * 2 + severity code.
    assert ids.tolist() == [-1, 2, 3, -1]


def test_to_dicts_omits_absent() -> None:
    state, pm = _sir()
    sev = Property("severity", ("mild", "severe"))
    pm = pm.stratify(sev, where=state["I"])
    rows = pm.to_dicts()
    assert rows[0] == {"state": "S"}
    assert rows[1] == {"state": "I", "severity": "mild"}
    assert "severity" not in rows[0]


def test_mask_matches_select() -> None:
    state, pm = _sir()
    mask = pm.mask(state["I"] | state["R"])
    assert np.flatnonzero(mask).tolist() == pm.select(state["I"] | state["R"]).tolist()


def test_kleene_values() -> None:
    state = Property("state", ("S", "I"))
    sev = Property("severity", ("mild", "severe"))
    pm = PropertyMap.from_property(state).stratify(sev, where=state["I"])
    assert pm.kleene(sev["mild"]).tolist() == [0, 1, -1]
    assert pm.kleene(~sev["mild"]).tolist() == [0, -1, 1]


def test_copy_equals_original() -> None:
    state, pm = _sir()
    pm.select(state["I"])
    clone = pm.copy()
    assert clone == pm
    assert clone is not pm


def test_repr_contains_size_and_labels() -> None:
    _state, pm = _sir()
    text = repr(pm)
    assert "n=3" in text
    assert "state=S" in text


def test_mismatched_property_traits_raise() -> None:
    _state, pm = _sir()
    other = Property("state", ("S", "I"))
    with pytest.raises(ValueError, match="registered with traits"):
        pm.partition(other)


def test_importing_summer4rust_does_not_import_jax() -> None:
    code = "import sys, summer4rust; sys.exit(any(m.split('.')[0] == 'jax' for m in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_len_matches_size() -> None:
    _state, pm = _sir()
    assert len(pm) == pm.size == 3


def test_from_properties_is_fully_crossed() -> None:
    state = Property("state", ("S", "I"))
    age = Property("age", ("child", "adult"))
    pm = PropertyMap.from_properties([state, age])
    assert pm == PropertyMap.from_property(state).stratify(age)
    assert pm.size == 4


def test_from_properties_empty_raises() -> None:
    with pytest.raises(ValueError, match="at least one"):
        PropertyMap.from_properties([])


def test_public_column_accessors() -> None:
    _state, pm = _sir()
    age = Property("age", ("child", "adult"))
    pm = pm.stratify(age)
    assert pm.column_index(age) == 1
    assert pm.column_index("age") == 1
    np.testing.assert_array_equal(pm.column(age), pm.codes[:, 1])
    assert pm.label(0) == "state=S_age=child"
    with pytest.raises(IndexError, match="out of bounds"):
        pm.label(99)


def test_codes_and_selects_are_read_only_typed_arrays() -> None:
    state, pm = _sir()
    assert pm.codes.dtype == np.int16
    assert pm.codes.shape == (3, 1)
    assert not pm.codes.flags.writeable
    sel = pm.select(state["S"])
    assert sel.dtype == np.int32
    assert not sel.flags.writeable
    with pytest.raises(ValueError):
        sel[0] = 5


def test_equal_maps_share_hash() -> None:
    _state, pm = _sir()
    age = Property("age", ("child", "adult"))
    a = pm.stratify(age)
    b = pm.stratify(age)
    assert a == b
    assert a is not b
    assert hash(a) == hash(b)
    assert {a: "ok"}[b] == "ok"


def test_take_gathers_rows_and_sets_parent_row() -> None:
    state, pm = _sir()
    age = Property("age", ("child", "adult"))
    pm = pm.stratify(age)
    idx = pm.select(state["I"])
    sub = pm.take(idx)
    assert sub.size == idx.size
    assert sub.properties == pm.properties
    assert sub.history == pm.history
    np.testing.assert_array_equal(sub.parent_row, idx)
    np.testing.assert_array_equal(sub.codes, pm.codes[idx])
    assert sub.labels() == tuple(pm.labels()[i] for i in idx.tolist())
    assert set(sub.select(state["I"]).tolist()) == set(range(sub.size))
    assert sub.select(state["S"]).size == 0


def test_take_hash_differs_by_subset() -> None:
    state, pm = _sir()
    age = Property("age", ("child", "adult"))
    pm = pm.stratify(age)
    i_only = pm.take(pm.select(state["I"]))
    s_only = pm.take(pm.select(state["S"]))
    assert i_only != s_only
    assert hash(i_only) != hash(s_only)
    assert i_only != pm


def test_take_composes_with_partition() -> None:
    state, pm = _sir()
    age = Property("age", ("child", "adult"))
    pm = pm.stratify(age)
    sub = pm.take(pm.select(state["I"]))
    parts = sub.partition(age)
    assert set(parts) == {age[t] for t in age.traits}
    for trait, idx in parts.items():
        assert set(idx.tolist()) == set(sub.select(age[trait.name]).tolist())


def test_take_out_of_range_raises_index_error() -> None:
    _state, pm = _sir()
    with pytest.raises(IndexError, match="out of bounds for axis 0 with size 3"):
        pm.take(np.array([0, 7]))


def test_source_dest_rejected_on_compartment_map() -> None:
    state, pm = _sir()
    with pytest.raises(TypeError, match="flow edges"):
        pm.select(Source(state["I"]))
    with pytest.raises(TypeError, match="flow edges"):
        pm.mask(Dest(state["R"]))
    with pytest.raises(TypeError, match="flow edges"):
        pm.select(Source(state["S"]) & Dest(state["I"]))
    with pytest.raises(TypeError, match="flow edges"):
        pm.stratify(Property("age", ("a", "b")), where=Source(state["I"]))


# ---------------------------------------------------------------- reprs (summer4's strings)


def test_reprs_equal_summer4() -> None:
    state = Property("state", ("S", "I"))
    age = Property("age", ("a",))
    assert repr(state) == "Property(name='state', traits=('S', 'I'))"
    assert repr(age) == "Property(name='age', traits=('a',))"
    assert repr(state["S"]) == "Trait(property='state', name='S', code=0)"
    assert repr(state["S", "I"]) == "IsIn(property='state', names=('S', 'I'))"
    assert repr(state.present()) == "Present(property='state')"
    assert repr(state.absent()) == "Absent(property='state')"
    assert repr(Everything()) == "Everything()"
    assert repr(Nothing()) == "Nothing()"
    assert repr(~state["S"]) == (
        "Not(inner=Trait(property='state', name='S', code=0))"
    )
    assert repr(state["S"] & state["I"]) == (
        "And(left=Trait(property='state', name='S', code=0), "
        "right=Trait(property='state', name='I', code=1))"
    )
    assert repr(Source(state["S"]) | Dest(state["I"])) == (
        "Or(left=Source(inner=Trait(property='state', name='S', code=0)), "
        "right=Dest(inner=Trait(property='state', name='I', code=1)))"
    )
    pm = PropertyMap.from_property(state)
    assert repr(pm) == "PropertyMap(n=2, properties=('state',))\n     0  state=S\n     1  state=I"
