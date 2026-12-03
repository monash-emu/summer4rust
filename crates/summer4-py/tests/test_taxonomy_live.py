"""Live comparison of the taxonomy classes with summer4 itself (pyparity environment)."""

from __future__ import annotations

import numpy as np
import pytest

s4 = pytest.importorskip("summer4")
import summer4rust as s4r  # noqa: E402

pytestmark = pytest.mark.summer4


def _build(m):
    state = m.Property("state", ("S", "I", "R"))
    age = m.Property("age", ("child", "adult"))
    sev = m.Property("severity", ("mild", "severe"))
    pm = m.PropertyMap.from_property(state).stratify(age).stratify(sev, where=state["I"])
    return state, age, sev, pm


def _selectors(m, state, age, sev):
    return [
        state["I"],
        state["S", "R"],
        sev.present(),
        sev.absent(),
        m.Everything(),
        m.Nothing(),
        ~state["I"],
        (state["I"] & sev["mild"]) | age["child"],
        m.Source(state["S"]) & m.Dest(state["I"]),
    ]


def test_reprs_and_selects_agree() -> None:
    a = _build(s4)
    b = _build(s4r)
    assert repr(a[3]) == repr(b[3])
    assert [repr(p) for p in a[:3]] == [repr(p) for p in b[:3]]
    assert a[3].labels() == b[3].labels()
    np.testing.assert_array_equal(a[3].codes, b[3].codes)
    np.testing.assert_array_equal(a[3].parent_row, b[3].parent_row)
    sa = _selectors(s4, *a[:3])
    sb = _selectors(s4r, *b[:3])
    for x, y in zip(sa, sb, strict=True):
        assert repr(x) == repr(y)
    for x, y in zip(sa[:-1], sb[:-1], strict=True):
        np.testing.assert_array_equal(a[3].select(x), b[3].select(y))
        np.testing.assert_array_equal(a[3].mask(x), b[3].mask(y))


def test_partition_and_group_by_agree() -> None:
    a = _build(s4)
    b = _build(s4r)
    pa = a[3].partition(a[1])
    pb = b[3].partition(b[1])
    assert [repr(k) for k in pa] == [repr(k) for k in pb]
    for x, y in zip(pa.values(), pb.values(), strict=True):
        np.testing.assert_array_equal(x, y)
    ga = a[3].group_by(a[0], a[2])
    gb = b[3].group_by(b[0], b[2])
    assert [tuple(map(repr, k)) for k in ga] == [tuple(map(repr, k)) for k in gb]
    for x, y in zip(ga.values(), gb.values(), strict=True):
        np.testing.assert_array_equal(x, y)


def _error_cases(m):
    state = m.Property("state", ("S", "I", "R"))
    age = m.Property("age", ("child", "adult"))
    pm = m.PropertyMap.from_property(state)
    return [
        lambda: m.Property("", ("a",)),
        lambda: m.Property("a-b", ("a",)),
        lambda: m.Property("a", ()),
        lambda: m.Property("a", ("x", "x")),
        lambda: state["Z"],
        lambda: state.isin(()),
        lambda: m.IsIn("state", ("S", "S")),
        lambda: pm.stratify(state),
        lambda: pm.select(age["child"]),
        lambda: pm.select(m.IsIn("state", ("X",))),
        lambda: pm.select_one(state["S"] | state["I"]),
        lambda: pm.group_by(),
        lambda: pm.partition(m.Property("state", ("S", "I"))),
        lambda: pm.select(m.Source(state["I"])),
    ]


def test_errors_agree() -> None:
    for fa, fb in zip(_error_cases(s4), _error_cases(s4r), strict=True):
        with pytest.raises(Exception) as ea:
            fa()
        with pytest.raises(Exception) as eb:
            fb()
        assert type(ea.value) is type(eb.value)
        assert str(ea.value) == str(eb.value)
