//! Rust-only tests from the spec section 3.2.
mod common;

use common::{prop, sel, sir, sir_age};
use std::sync::Arc;
use summer4_taxonomy::{
    EdgeMap, EdgeRoles, EdgeSelector, Kleene, PropRef, PropertyMap, PyExc, Selector, Side,
    TaxonomyError, str_repr, tuple_repr,
};

#[test]
fn stratify_row_order_matches_np_repeat() {
    let (state, pm) = sir();
    let sev = prop("severity", &["mild", "severe"]);
    let age = prop("age", &["a", "b", "c"]);
    let pm = pm.stratify(&sev, Some(&sel(&state, "I"))).unwrap();
    let pm = pm.stratify(&age, None).unwrap();
    // rows: S, I-mild, I-severe, R; each expanded by 3 ages
    let n = -1i16;
    let mut expect: Vec<i16> = Vec::new();
    for (s, v) in [(0, n), (1, 0), (1, 1), (2, n)] {
        for a in 0..3 {
            expect.extend([s, v, a]);
        }
    }
    assert_eq!(pm.size(), 12);
    assert_eq!(pm.codes(), &expect[..]);
    assert_eq!(
        pm.parent_row().unwrap(),
        [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    );
}

#[test]
fn group_by_order_lexicographic() {
    let (state, age, pm) = sir_age();
    let sev = prop("sev", &["lo", "hi"]);
    let pm = pm.stratify(&sev, Some(&sel(&state, "I"))).unwrap();
    let g = pm
        .group_by(&[PropRef::Prop(&age), PropRef::Prop(&state)])
        .unwrap();
    let keys: Vec<(u16, u16)> = g.0.iter().map(|(k, _)| (k[0].code, k[1].code)).collect();
    let mut sorted = keys.clone();
    sorted.sort();
    assert_eq!(keys, sorted);
    assert_eq!(keys.len(), 9);
    for (_, rows) in &g.0 {
        assert!(rows.windows(2).all(|w| w[0] < w[1]));
    }
}

#[test]
fn group_ids_ravel() {
    let (_state, _age, pm) = sir_age();
    let gi = pm
        .group_ids(&[PropRef::Name("state"), PropRef::Name("age")])
        .unwrap();
    assert_eq!(gi.ids, (0..9).collect::<Vec<i32>>());
    assert_eq!(gi.n_groups, 9);

    let (state, age, pm) = sir_age();
    let sev = prop("sev", &["lo", "hi"]);
    let pm = pm.stratify(&sev, Some(&sel(&state, "I"))).unwrap();
    let gi = pm
        .group_ids(&[
            PropRef::Prop(&state),
            PropRef::Prop(&age),
            PropRef::Prop(&sev),
        ])
        .unwrap();
    assert_eq!(gi.n_groups, 18);
    let absent = pm.select(&sev.absent()).unwrap();
    assert_eq!(gi.ids.len(), pm.size());
    for (r, id) in gi.ids.iter().enumerate() {
        assert_eq!(*id == -1, absent.contains(&(r as u32)));
    }
    assert!(matches!(
        pm.group_ids(&[PropRef::Name("age"), PropRef::Prop(&age)]),
        Err(TaxonomyError::SumByRepeats { .. })
    ));
    assert_eq!(pm.group_ids(&[]).unwrap_err(), TaxonomyError::GroupByEmpty);
}

fn k_absent_ref(s: &Selector) -> Kleene {
    match s {
        Selector::Trait(_) | Selector::IsIn { .. } => Kleene::Unknown,
        Selector::Present(_) | Selector::Nothing => Kleene::False,
        Selector::Absent(_) | Selector::Everything => Kleene::True,
        Selector::And(a, b) => k_absent_ref(a).and(k_absent_ref(b)),
        Selector::Or(a, b) => k_absent_ref(a).or(k_absent_ref(b)),
        Selector::Not(a) => k_absent_ref(a).not(),
    }
}

#[test]
fn edge_absent_side_semantics() {
    let (state, age, pm) = sir_age();
    let leaves = vec![
        sel(&state, "S"),
        state.isin(&["S", "I"]).unwrap(),
        state.present(),
        age.absent(),
        Selector::Everything,
        Selector::Nothing,
        !sel(&state, "S"),
        sel(&state, "S") | state.absent(),
        sel(&state, "S") & age.present(),
    ];
    let rows = pm.select(&sel(&state, "S")).unwrap();
    let pm = Arc::new(pm);
    let entry =
        EdgeMap::from_indices(pm.clone(), None, Some(rows.clone()), EdgeRoles::default()).unwrap();
    let exit = EdgeMap::from_indices(pm, Some(rows), None, EdgeRoles::default()).unwrap();
    for s in leaves {
        let want = Kleene::Unknown.and(k_absent_ref(&s));
        let a = entry.kleene(&EdgeSelector::Source(s.clone())).unwrap();
        let b = exit.kleene(&EdgeSelector::Dest(s)).unwrap();
        assert!(a.iter().all(|k| *k == want));
        assert!(b.iter().all(|k| *k == want));
    }
    // side codes and group ids for an absent side
    assert!(
        entry
            .side_codes(PropRef::Name("state"), Side::Source)
            .unwrap()
            .iter()
            .all(|c| *c == -1)
    );
    let gi = entry
        .group_ids(&[PropRef::Name("state")], Side::Source)
        .unwrap();
    assert!(gi.ids.iter().all(|i| *i == -1));
    assert_eq!(
        entry
            .group_ids(&[PropRef::Name("nope")], Side::Dest)
            .unwrap_err()
            .to_string(),
        "Unknown property 'nope@dest'. Known: ['state@source', 'state@dest', 'age@source', 'age@dest', '@source', '@dest']"
    );
    assert_eq!(
        entry.mask_from_bools(vec![true]).unwrap_err().to_string(),
        "Boolean mask shape (1,) does not match n_edges 3."
    );
    assert_eq!(
        EdgeMap::from_indices(
            Arc::new(PropertyMap::from_property(&state)),
            None,
            None,
            EdgeRoles::default()
        )
        .unwrap_err(),
        TaxonomyError::EdgeMapNoIndices
    );
    assert_eq!(entry.labels()[0], "-> state=S_age=0-4");
    assert_eq!(exit.labels()[0], "state=S_age=0-4 ->");
    assert!("source".parse::<Side>().is_ok());
    assert_eq!(
        "x".parse::<Side>().unwrap_err().to_string(),
        "side must be 'source' or 'dest', got 'x'."
    );
}

#[test]
fn error_messages_exact() {
    use PyExc::*;
    use TaxonomyError as E;
    let s = |x: &str| x.to_string();
    let v = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let cases: Vec<(E, PyExc, &str)> = vec![
        (
            E::EmptyPropertyName,
            ValueError,
            "Property name must be a non-empty string.",
        ),
        (
            E::NotIdentifier { name: s("a-b") },
            ValueError,
            "Property name 'a-b' must be a Python identifier (cannot contain '@' or other non-identifier characters).",
        ),
        (
            E::NoTraits { name: s("a") },
            ValueError,
            "Property 'a' must have at least one trait.",
        ),
        (
            E::EmptyTraitName { name: s("a") },
            ValueError,
            "Property 'a' has an empty trait name.",
        ),
        (
            E::DuplicateTraits { name: s("a") },
            ValueError,
            "Property 'a' has duplicate traits.",
        ),
        (
            E::TooManyTraits {
                name: s("a"),
                n: 40000,
            },
            ValueError,
            "Property 'a' has 40000 traits; at most 32767 are supported.",
        ),
        (
            E::UnknownTrait {
                property: s("age"),
                trait_name: s("x"),
                known: v(&["a", "b"]),
            },
            KeyError,
            "Unknown trait 'x' for property 'age'. Known: ['a', 'b']",
        ),
        (
            E::PropertyIsInEmpty { property: s("age") },
            ValueError,
            "Property 'age'.isin() requires at least one trait.",
        ),
        (
            E::IsInEmpty,
            ValueError,
            "IsIn requires at least one trait name.",
        ),
        (
            E::IsInDuplicate {
                names: v(&["a", "a"]),
            },
            ValueError,
            "IsIn has duplicate trait names: ('a', 'a').",
        ),
        (
            E::DuplicatePropertyNames {
                names: v(&["a", "a"]),
            },
            ValueError,
            "Property names must be unique, got ['a', 'a'].",
        ),
        (
            E::CodesColumns { cols: 2, props: 3 },
            ValueError,
            "codes has 2 columns but 3 properties.",
        ),
        (
            E::ParentRowLength { len: 2, n: 3 },
            ValueError,
            "parent_row length 2 does not match 3 compartments.",
        ),
        (
            E::InvalidCode {
                row: 1,
                property: s("a"),
                code: 7,
            },
            ValueError,
            "code 7 in row 1 is out of range for property 'a'.",
        ),
        (
            E::FromPropertiesEmpty,
            ValueError,
            "from_properties requires at least one property.",
        ),
        (
            E::UnknownProperty {
                name: s("age"),
                known: v(&["state"]),
            },
            KeyError,
            "Unknown property 'age'. Known: ['state']",
        ),
        (
            E::PropertyTraitsMismatch {
                name: s("p"),
                registered: v(&["a", "b"]),
                given: v(&["a"]),
            },
            ValueError,
            "Property 'p' is registered with traits ('a', 'b'), not ('a',).",
        ),
        (
            E::AlreadyOnMap { name: s("p") },
            ValueError,
            "Property 'p' is already on this map.",
        ),
        (
            E::SelectOneCount {
                sel: s("Everything()"),
                found: 3,
            },
            ValueError,
            "Expected exactly one compartment for Everything(), found 3.",
        ),
        (
            E::UnknownTraits {
                unknown: v(&["x"]),
                property: s("p"),
                known: v(&["a"]),
            },
            KeyError,
            "Unknown trait(s) ['x'] for property 'p'. Known: ['a']",
        ),
        (
            E::TraitMismatch {
                trait_repr: s("Trait(property='p', name='a', code=1)"),
                property: s("p"),
            },
            ValueError,
            "Trait Trait(property='p', name='a', code=1) does not match registered property 'p'.",
        ),
        (
            E::GroupByEmpty,
            ValueError,
            "group_by requires at least one property.",
        ),
        (
            E::SumByRepeats {
                names: v(&["a", "a"]),
            },
            ValueError,
            "sum_by() repeats a property: ['a', 'a'].",
        ),
        (
            E::EdgeSelectorOnCompartments,
            TypeError,
            "Source()/Dest() select flow edges, not compartments",
        ),
        (
            E::CompartmentSelectorOnEdges {
                type_name: s("Trait"),
            },
            TypeError,
            "Trait is a compartment selector; on a flow it must be wrapped in Source(...) or Dest(...).",
        ),
        (
            E::NestedEdgeSelector,
            TypeError,
            "Source()/Dest() cannot be nested inside Source()/Dest().",
        ),
        (
            E::InvalidSide { side: s("left") },
            ValueError,
            "side must be 'source' or 'dest', got 'left'.",
        ),
        (
            E::EdgeMapNoIndices,
            ValueError,
            "EdgeMap requires at least one of src_idx or dest_idx.",
        ),
        (
            E::EdgeMapLengthMismatch { src: 1, dest: 2 },
            ValueError,
            "src_idx length 1 does not match dest_idx length 2.",
        ),
        (
            E::MaskShape {
                shape: s("(2,)"),
                n_edges: 3,
            },
            ValueError,
            "Boolean mask shape (2,) does not match n_edges 3.",
        ),
        (
            E::IndexOutOfRange { index: 9, size: 3 },
            IndexError,
            "index 9 is out of bounds for axis 0 with size 3",
        ),
    ];
    for (e, exc, msg) in cases {
        assert_eq!(e.to_string(), msg);
        assert_eq!(e.py_exc(), exc, "{msg}");
    }
}

#[test]
fn pyrepr_str() {
    assert_eq!(str_repr("a'b"), "\"a'b\"");
    assert_eq!(str_repr("a\"b'"), "'a\"b\\''");
    assert_eq!(str_repr("a\nb\\"), "'a\\nb\\\\'");
    assert_eq!(str_repr("\u{1}"), "'\\x01'");
    assert_eq!(tuple_repr(&["a"]), "('a',)");
    assert_eq!(tuple_repr::<&str>(&[]), "()");
}

#[test]
fn send_sync() {
    fn assert<T: Send + Sync>() {}
    assert::<PropertyMap>();
    assert::<EdgeMap>();
    assert::<Selector>();
    assert::<EdgeSelector>();
}
