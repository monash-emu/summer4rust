//! Ports of summer4 `test_propertymap.py` and `test_taxonomy_properties.py`.
mod common;

use common::{prop, sel, sir};
use proptest::prelude::*;
use std::collections::BTreeSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use summer4_taxonomy::{
    GroupIds, PropRef, Property, PropertyMap, PyExc, Selector, Stratification, TaxonomyError,
};

fn hash_of<T: Hash>(t: &T) -> u64 {
    let mut h = DefaultHasher::new();
    t.hash(&mut h);
    h.finish()
}

fn sel_idx(pm: &PropertyMap, s: &Selector) -> Vec<u32> {
    pm.select(s).unwrap()
}

fn set(v: Vec<u32>) -> BTreeSet<u32> {
    v.into_iter().collect()
}

#[test]
fn test_from_property_one_row_per_trait() {
    let (state, pm) = sir();
    assert_eq!(pm.size(), 3);
    assert_eq!(pm.n_properties(), 1);
    assert_eq!(sel_idx(&pm, &sel(&state, "S")), [0]);
    assert_eq!(sel_idx(&pm, &sel(&state, "I")), [1]);
    assert_eq!(sel_idx(&pm, &sel(&state, "R")), [2]);
    assert_eq!(pm.labels(), ["state=S", "state=I", "state=R"]);
}

#[test]
fn test_full_stratification_is_cartesian() {
    let (state, pm) = sir();
    let age = prop("age", &["child", "adult"]);
    let pm = pm.stratify(&age, None).unwrap();
    assert_eq!(pm.size(), 6);
    assert_eq!(sel_idx(&pm, &sel(&state, "S")), [0, 1]);
    assert_eq!(sel_idx(&pm, &sel(&age, "child")), [0, 2, 4]);
    assert_eq!(pm.parent_row().unwrap(), [0, 0, 1, 1, 2, 2]);
}

#[test]
fn test_partial_stratification_is_ragged() {
    let (state, pm) = sir();
    let age = prop("age", &["child", "adult"]);
    let sev = prop("severity", &["mild", "severe"]);
    let pm = pm
        .stratify(&age, None)
        .unwrap()
        .stratify(&sev, Some(&sel(&state, "I")))
        .unwrap();
    assert_eq!(pm.size(), 8);
    assert_eq!(
        sel_idx(&pm, &sev.present()),
        sel_idx(&pm, &sel(&state, "I"))
    );
    assert_eq!(
        sel_idx(&pm, &sev.absent()),
        sel_idx(&pm, &(sel(&state, "S") | sel(&state, "R")))
    );
}

#[test]
fn test_stratification_expands_in_place() {
    let (state, pm) = sir();
    let sev = prop("severity", &["mild", "severe"]);
    let pm = pm.stratify(&sev, Some(&sel(&state, "I"))).unwrap();
    assert_eq!(sel_idx(&pm, &sel(&state, "I")), [1, 2]);
    assert_eq!(sel_idx(&pm, &sel(&state, "S")), [0]);
    assert_eq!(sel_idx(&pm, &sel(&state, "R")), [3]);
}

#[test]
fn test_stratification_record_apply() {
    let (_state, pm) = sir();
    let age = prop("age", &["child", "adult"]);
    let strat = Stratification {
        property: age.clone(),
        where_: None,
    };
    let out = strat.apply(&pm).unwrap();
    assert!(out == pm.stratify(&age, None).unwrap());
    assert_eq!(out.history().len(), 1);
    assert_eq!(out.history()[0].property, age);
    assert!(out.history()[0].where_.is_none());
}

#[test]
fn test_duplicate_property_raises() {
    let (state, pm) = sir();
    let e = pm.stratify(&state, None).unwrap_err();
    assert!(e.to_string().contains("already on this map"));
    assert_eq!(e.py_exc(), PyExc::ValueError);
}

#[test]
fn test_unknown_property_in_query_raises() {
    let (_s, pm) = sir();
    let age = prop("age", &["child", "adult"]);
    let e = pm.select(&sel(&age, "child")).unwrap_err();
    assert_eq!(e.py_exc(), PyExc::KeyError);
    assert_eq!(e.to_string(), "Unknown property 'age'. Known: ['state']");
}

#[test]
fn test_unknown_trait_in_isin_raises() {
    let (_s, pm) = sir();
    let bad = Selector::is_in("state", &["X"]).unwrap();
    let e = pm.select(&bad).unwrap_err();
    assert_eq!(e.py_exc(), PyExc::KeyError);
    assert_eq!(
        e.to_string(),
        "Unknown trait(s) ['X'] for property 'state'. Known: ['S', 'I', 'R']"
    );
}

#[test]
fn test_select_one() {
    let (state, pm) = sir();
    assert_eq!(pm.select_one(&sel(&state, "I")).unwrap(), 1);
    let e = pm
        .select_one(&(sel(&state, "S") | sel(&state, "I")))
        .unwrap_err();
    assert!(e.to_string().contains("exactly one"));
    assert!(matches!(e, TaxonomyError::SelectOneCount { found: 2, .. }));
}

#[test]
fn test_three_valued_ragged_partition() {
    let state = prop("state", &["S", "I", "R"]);
    let sev = prop("severity", &["mild", "severe"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&sev, Some(&sel(&state, "I")))
        .unwrap();
    let mild = set(sel_idx(&pm, &sel(&sev, "mild")));
    let not_mild = set(sel_idx(&pm, &!sel(&sev, "mild")));
    let absent = set(sel_idx(&pm, &sev.absent()));
    assert!(mild.is_disjoint(&not_mild));
    assert!(mild.is_disjoint(&absent));
    assert!(not_mild.is_disjoint(&absent));
    let all: BTreeSet<u32> = (0..pm.size() as u32).collect();
    assert_eq!(
        mild.union(&not_mild)
            .chain(absent.iter())
            .copied()
            .collect::<BTreeSet<_>>(),
        all
    );
    assert_eq!(
        mild,
        set(sel_idx(&pm, &(sel(&state, "I") & sel(&sev, "mild"))))
    );
    assert_eq!(not_mild, set(sel_idx(&pm, &sel(&sev, "severe"))));
    assert_eq!(
        absent,
        set(sel_idx(&pm, &(sel(&state, "S") | sel(&state, "R"))))
    );
    assert!(!mild.contains(&0) && !not_mild.contains(&0));
}

#[test]
fn test_present_is_two_valued() {
    let state = prop("state", &["S", "I"]);
    let sev = prop("severity", &["mild", "severe"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&sev, Some(&sel(&state, "I")))
        .unwrap();
    let union: BTreeSet<u32> = set(sel_idx(&pm, &sev.present()))
        .union(&set(sel_idx(&pm, &sev.absent())))
        .copied()
        .collect();
    assert_eq!(union, (0..pm.size() as u32).collect());
    assert_eq!(sel_idx(&pm, &!sev.present()), sel_idx(&pm, &sev.absent()));
}

#[test]
fn test_partition_covers_present() {
    let (_state, pm) = sir();
    let age = prop("age", &["child", "adult"]);
    let pm = pm.stratify(&age, None).unwrap();
    let parts = pm.partition(PropRef::Prop(&age)).unwrap();
    assert_eq!(parts.len(), 2);
    let mut stacked: Vec<u32> = parts.iter().flat_map(|(_, v)| v.iter().copied()).collect();
    stacked.sort();
    assert_eq!(stacked, sel_idx(&pm, &age.present()));
}

#[test]
fn test_group_by_combinations() {
    let (state, pm) = sir();
    let age = prop("age", &["child", "adult"]);
    let pm = pm.stratify(&age, None).unwrap();
    let groups = pm
        .group_by(&[PropRef::Prop(&state), PropRef::Prop(&age)])
        .unwrap();
    assert_eq!(groups.0.len(), 6);
    let seen: BTreeSet<u32> = groups
        .0
        .iter()
        .flat_map(|(_, v)| v.iter().copied())
        .collect();
    assert_eq!(seen, (0..pm.size() as u32).collect());
}

#[test]
fn test_group_by_skips_absent() {
    let (state, pm) = sir();
    let sev = prop("severity", &["mild", "severe"]);
    let pm = pm.stratify(&sev, Some(&sel(&state, "I"))).unwrap();
    let groups = pm.group_by(&[PropRef::Name("severity")]).unwrap();
    assert_eq!(groups.0.len(), 2);
    let covered: BTreeSet<u32> = groups
        .0
        .iter()
        .flat_map(|(_, v)| v.iter().copied())
        .collect();
    assert_eq!(covered, set(sel_idx(&pm, &sev.present())));
}

#[test]
fn test_group_by_empty_raises() {
    let (_s, pm) = sir();
    let e = pm.group_by(&[]).unwrap_err();
    assert!(e.to_string().contains("at least one"));
}

#[test]
fn test_to_dicts_omits_absent() {
    let (state, pm) = sir();
    let sev = prop("severity", &["mild", "severe"]);
    let pm = pm.stratify(&sev, Some(&sel(&state, "I"))).unwrap();
    let rows = pm.to_dicts();
    let s = |a: &str, b: &str| (Arc::<str>::from(a), Arc::<str>::from(b));
    assert_eq!(rows[0], vec![s("state", "S")]);
    assert_eq!(rows[1], vec![s("state", "I"), s("severity", "mild")]);
}

#[test]
fn test_mask_matches_select() {
    let (state, pm) = sir();
    let s = sel(&state, "I") | sel(&state, "R");
    let mask = pm.mask(&s).unwrap();
    let from_mask: Vec<u32> = mask
        .iter()
        .enumerate()
        .filter(|(_, m)| **m)
        .map(|(i, _)| i as u32)
        .collect();
    assert_eq!(from_mask, sel_idx(&pm, &s));
}

#[test]
fn test_query_cache_reuses_result() {
    let (state, pm) = sir();
    let s = sel(&state, "I");
    let a = pm.kleene(&s).unwrap();
    let b = pm.kleene(&s).unwrap();
    assert!(Arc::ptr_eq(&a, &b));
}

#[test]
fn test_repr_contains_size_and_labels() {
    let (_s, pm) = sir();
    let text = pm.to_string();
    assert!(text.contains("n=3"));
    assert!(text.contains("state=S"));
    assert!(text.starts_with("PropertyMap(n=3, properties=('state',))"));
}

#[test]
fn test_mismatched_property_traits_raise() {
    let (_s, pm) = sir();
    let other = prop("state", &["S", "I"]);
    let e = pm.partition(PropRef::Prop(&other)).unwrap_err();
    assert!(e.to_string().contains("registered with traits"));
    assert_eq!(
        e.to_string(),
        "Property 'state' is registered with traits ('S', 'I', 'R'), not ('S', 'I')."
    );
}

#[test]
fn test_len_matches_size() {
    let (_s, pm) = sir();
    assert_eq!(pm.len(), pm.size());
    assert_eq!(pm.len(), 3);
}

#[test]
fn test_from_properties_is_fully_crossed() {
    let state = prop("state", &["S", "I"]);
    let age = prop("age", &["child", "adult"]);
    let pm = PropertyMap::from_properties(&[state.clone(), age.clone()]).unwrap();
    assert!(
        pm == PropertyMap::from_property(&state)
            .stratify(&age, None)
            .unwrap()
    );
    assert_eq!(pm.size(), 4);
}

#[test]
fn test_from_properties_empty_raises() {
    let e = PropertyMap::from_properties(&[]).unwrap_err();
    assert!(e.to_string().contains("at least one"));
}

#[test]
fn test_public_column_accessors() {
    let (_s, pm) = sir();
    let age = prop("age", &["child", "adult"]);
    let pm = pm.stratify(&age, None).unwrap();
    assert_eq!(pm.column_index(PropRef::Prop(&age)).unwrap(), 1);
    assert_eq!(pm.column_index(PropRef::Name("age")).unwrap(), 1);
    let col = pm.column(PropRef::Prop(&age)).unwrap();
    let expect: Vec<i16> = (0..pm.size()).map(|r| pm.code(r, 1)).collect();
    assert_eq!(col, expect);
    assert_eq!(pm.label(0), "state=S_age=child");
}

#[test]
#[allow(clippy::mutable_key_type)]
fn test_equal_maps_share_hash() {
    let (_s, pm) = sir();
    let age = prop("age", &["child", "adult"]);
    let a = pm.stratify(&age, None).unwrap();
    let b = pm.stratify(&age, None).unwrap();
    assert!(a == b);
    assert_eq!(hash_of(&a), hash_of(&b));
    let mut m = std::collections::HashMap::new();
    m.insert(a, "ok");
    assert_eq!(m[&b], "ok");
}

#[test]
fn test_take_gathers_rows_and_sets_parent_row() {
    let (state, pm) = sir();
    let age = prop("age", &["child", "adult"]);
    let pm = pm.stratify(&age, None).unwrap();
    let idx = sel_idx(&pm, &sel(&state, "I"));
    let sub = pm.take(&idx).unwrap();
    assert_eq!(sub.size(), idx.len());
    assert_eq!(sub.properties(), pm.properties());
    assert_eq!(sub.history(), pm.history());
    assert_eq!(sub.parent_row().unwrap(), &idx[..]);
    let labels = pm.labels();
    let expect: Vec<String> = idx.iter().map(|&i| labels[i as usize].clone()).collect();
    assert_eq!(sub.labels(), expect);
    assert_eq!(
        set(sel_idx(&sub, &sel(&state, "I"))),
        (0..sub.size() as u32).collect()
    );
    assert!(sel_idx(&sub, &sel(&state, "S")).is_empty());
    assert_eq!(
        pm.take(&[99]).unwrap_err().to_string(),
        "index 99 is out of bounds for axis 0 with size 6"
    );
}

#[test]
fn test_take_hash_differs_by_subset() {
    let (state, pm) = sir();
    let age = prop("age", &["child", "adult"]);
    let pm = pm.stratify(&age, None).unwrap();
    let i_only = pm.take(&sel_idx(&pm, &sel(&state, "I"))).unwrap();
    let s_only = pm.take(&sel_idx(&pm, &sel(&state, "S"))).unwrap();
    assert!(i_only != s_only);
    assert_ne!(hash_of(&i_only), hash_of(&s_only));
    assert!(i_only != pm);
}

#[test]
fn test_take_composes_with_partition() {
    let (state, pm) = sir();
    let age = prop("age", &["child", "adult"]);
    let pm = pm.stratify(&age, None).unwrap();
    let sub = pm.take(&sel_idx(&pm, &sel(&state, "I"))).unwrap();
    let parts = sub.partition(PropRef::Prop(&age)).unwrap();
    assert_eq!(parts.len(), 2);
    for (t, idx) in &parts {
        assert_eq!(idx, &sel_idx(&sub, &sel(&age, &t.name)));
    }
    assert!(sub.to_dicts().iter().all(|r| &*r[0].1 == "I"));
}

#[test]
fn test_trait_mismatch_raises() {
    let (_s, pm) = sir();
    let other = prop("state", &["I", "S"]);
    let e = pm.select(&sel(&other, "I")).unwrap_err();
    assert_eq!(
        e.to_string(),
        "Trait Trait(property='state', name='I', code=0) does not match registered property 'state'."
    );
}

// ---- hypothesis ports (60 cases) ----

fn build(props: &[Property], flags: &[bool]) -> PropertyMap {
    let mut pm = PropertyMap::from_property(&props[0]);
    for i in 1..props.len() {
        let w = flags[i].then(|| {
            let parent = &props[i - 1];
            parent.sel(&parent.traits()[0]).unwrap()
        });
        pm = pm.stratify(&props[i], w.as_ref()).unwrap();
    }
    pm
}

fn maps() -> impl Strategy<Value = (Vec<Property>, Vec<bool>, PropertyMap)> {
    (2usize..=4)
        .prop_flat_map(|n| {
            (
                prop::collection::vec(2usize..=4, n),
                prop::collection::vec(any::<bool>(), n),
            )
        })
        .prop_map(|(sizes, mut flags)| {
            flags[0] = false;
            let letters = b"abcdefghijklmnopqrstuvwxyz";
            let props: Vec<Property> = sizes
                .iter()
                .enumerate()
                .map(|(i, &k)| {
                    Property::new(
                        format!("p{i}"),
                        (0..k).map(|j| format!("{}{j}", letters[i] as char)),
                    )
                    .unwrap()
                })
                .collect();
            let pm = build(&props, &flags);
            (props, flags, pm)
        })
}

fn first(p: &Property) -> Selector {
    p.sel(&p.traits()[0]).unwrap()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(60))]

    #[test]
    fn no_duplicate_compartments((_p, _f, pm) in maps()) {
        let rows: BTreeSet<&[i16]> = pm.codes().chunks(pm.n_properties()).collect();
        prop_assert_eq!(rows.len(), pm.size());
    }

    #[test]
    fn rebuild_is_deterministic((props, flags, pm) in maps()) {
        let again = build(&props, &flags);
        prop_assert!(pm == again);
        prop_assert_eq!(pm.codes(), again.codes());
        prop_assert_eq!(hash_of(&pm), hash_of(&again));
    }

    #[test]
    fn select_and_is_intersection_or_is_union((props, _f, pm) in maps()) {
        let a = first(&props[0]);
        let b = first(&props[1]);
        let l = set(sel_idx(&pm, &a));
        let r = set(sel_idx(&pm, &b));
        prop_assert_eq!(set(sel_idx(&pm, &(a.clone() & b.clone()))), l.intersection(&r).copied().collect::<BTreeSet<_>>());
        prop_assert_eq!(set(sel_idx(&pm, &(a | b))), l.union(&r).copied().collect::<BTreeSet<_>>());
    }

    #[test]
    fn partition_is_disjoint_cover_of_present((props, _f, pm) in maps()) {
        for p in &props {
            let parts = pm.partition(PropRef::Prop(p)).unwrap();
            let all: Vec<u32> = parts.iter().flat_map(|(_, v)| v.iter().copied()).collect();
            prop_assert_eq!(all.len(), set(all.clone()).len());
            prop_assert_eq!(set(all), set(sel_idx(&pm, &p.present())));
        }
    }

    #[test]
    fn not_excludes_unknown((props, _f, pm) in maps()) {
        for p in &props {
            let t = first(p);
            let tr = set(sel_idx(&pm, &t));
            let fa = set(sel_idx(&pm, &!t));
            let un = set(sel_idx(&pm, &p.absent()));
            prop_assert!(tr.is_disjoint(&fa) && tr.is_disjoint(&un) && fa.is_disjoint(&un));
            let all: BTreeSet<u32> = tr.iter().chain(&fa).chain(&un).copied().collect();
            prop_assert_eq!(all, (0..pm.size() as u32).collect::<BTreeSet<_>>());
        }
    }
}

#[allow(dead_code)]
fn _types(_: GroupIds) {}
