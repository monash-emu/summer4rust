//! Ports of summer4 `test_selectors.py` and the selector parts of `test_flows.py`.
mod common;

use common::{prop, sel};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;
use summer4_taxonomy::{EdgeSelector, Kleene, PropertyMap, Selector};

use Kleene::{False, True, Unknown};

#[test]
fn test_kleene_not_truth_table() {
    assert_eq!(True.not(), False);
    assert_eq!(Unknown.not(), Unknown);
    assert_eq!(False.not(), True);
    assert_eq!([True, Unknown, False].map(|k| k.not().as_i8()), [-1, 0, 1]);
}

#[test]
fn test_kleene_and_or_truth_tables() {
    let a = [
        True, True, True, Unknown, Unknown, Unknown, False, False, False,
    ];
    let b = [
        True, Unknown, False, True, Unknown, False, True, Unknown, False,
    ];
    let and = [
        True, Unknown, False, Unknown, Unknown, False, False, False, False,
    ];
    let or = [
        True, True, True, True, Unknown, Unknown, True, Unknown, False,
    ];
    for i in 0..9 {
        assert_eq!(a[i].and(b[i]), and[i], "and {i}");
        assert_eq!(a[i].or(b[i]), or[i], "or {i}");
    }
}

#[test]
fn test_operators_build_and_or_not() {
    let state = prop("state", &["S", "I", "R"]);
    let age = prop("age", &["child", "adult"]);
    assert_eq!(
        sel(&state, "I") & sel(&age, "child"),
        Selector::And(Box::new(sel(&state, "I")), Box::new(sel(&age, "child")))
    );
    assert_eq!(
        sel(&state, "I") | sel(&age, "child"),
        Selector::Or(Box::new(sel(&state, "I")), Box::new(sel(&age, "child")))
    );
    assert_eq!(!sel(&state, "I"), Selector::Not(Box::new(sel(&state, "I"))));
    // Trait operators build the same nodes.
    let t = state.trait_named("I").unwrap();
    assert_eq!(!t.clone(), !sel(&state, "I"));
    assert_eq!(
        t.clone() & age.trait_named("child").unwrap(),
        sel(&state, "I") & sel(&age, "child")
    );
}

#[test]
fn test_everything_and_nothing() {
    let state = prop("state", &["S", "I", "R"]);
    let age = prop("age", &["child", "adult"]);
    let sev = prop("severity", &["mild", "severe"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap()
        .stratify(&sev, Some(&sel(&state, "I")))
        .unwrap();
    let all: Vec<u32> = (0..pm.size() as u32).collect();
    assert_eq!(pm.select(&Selector::everything()).unwrap(), all);
    assert!(pm.select(&Selector::nothing()).unwrap().is_empty());
    let s = pm.select(&sel(&state, "S")).unwrap();
    assert_eq!(
        pm.select(&(Selector::Everything & sel(&state, "S")))
            .unwrap(),
        s
    );
    assert_eq!(
        pm.select(&(Selector::Nothing | sel(&state, "S"))).unwrap(),
        s
    );
}

#[test]
fn test_selectors_are_hashable() {
    let state = prop("state", &["S", "I"]);
    let key = sel(&state, "S") & !sel(&state, "I");
    let mut cache = HashMap::new();
    cache.insert(key, "ok");
    assert_eq!(cache[&(sel(&state, "S") & !sel(&state, "I"))], "ok");
}

#[test]
fn test_source_and_dest_compose() {
    let state = prop("state", &["S", "I", "R"]);
    let edge = EdgeSelector::Source(sel(&state, "S")) & EdgeSelector::Dest(sel(&state, "I"));
    assert_eq!(
        edge,
        EdgeSelector::And(
            Box::new(EdgeSelector::Source(sel(&state, "S"))),
            Box::new(EdgeSelector::Dest(sel(&state, "I")))
        )
    );
    assert_eq!(
        !EdgeSelector::Source(sel(&state, "I")),
        EdgeSelector::Not(Box::new(EdgeSelector::Source(sel(&state, "I"))))
    );
}

#[test]
fn test_selector_properties_and_values() {
    let state = prop("state", &["S", "I", "R"]);
    let age = prop("age", &["0-4", "5-9", "10+"]);
    let set =
        |names: &[&str]| -> BTreeSet<Arc<str>> { names.iter().map(|n| Arc::from(*n)).collect() };
    assert_eq!(sel(&state, "S").properties(), set(&["state"]));
    assert_eq!(sel(&state, "S").values(), set(&["state"]));
    let both = sel(&state, "I") & sel(&age, "0-4");
    assert_eq!(both.properties(), set(&["state", "age"]));
    assert_eq!(both.values(), set(&["state", "age"]));
    assert_eq!(Selector::Everything.properties(), set(&[]));
    assert_eq!(Selector::Everything.values(), set(&[]));
    assert_eq!(age.present().properties(), set(&["age"]));
    assert_eq!(age.present().values(), set(&[]));
    assert_eq!(age.absent().properties(), set(&["age"]));
    assert_eq!(age.absent().values(), set(&[]));
}

#[test]
fn selector_py_repr() {
    let state = prop("state", &["S", "I"]);
    let s = sel(&state, "S") & !state.isin(&["S", "I"]).unwrap();
    assert_eq!(
        s.py_repr(),
        "And(left=Trait(property='state', name='S', code=0), right=Not(inner=IsIn(property='state', names=('S', 'I'))))"
    );
    assert_eq!(
        EdgeSelector::Source(Selector::Everything).py_repr(),
        "Source(inner=Everything())"
    );
}

#[cfg(feature = "serde")]
#[test]
fn selector_serde_format() {
    let state = prop("state", &["S", "I"]);
    let s = sel(&state, "S") & Selector::Everything;
    let json = serde_json::to_string(&s).unwrap();
    assert_eq!(
        json,
        r#"{"kind":"And","left":{"kind":"Trait","property":"state","name":"S","code":0},"right":{"kind":"Everything"}}"#
    );
    assert_eq!(serde_json::from_str::<Selector>(&json).unwrap(), s);
    let e = EdgeSelector::Dest(s);
    let json = serde_json::to_string(&e).unwrap();
    assert_eq!(serde_json::from_str::<EdgeSelector>(&json).unwrap(), e);
}
