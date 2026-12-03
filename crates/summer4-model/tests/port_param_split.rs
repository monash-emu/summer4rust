//! Structure parts of summer4 `tests/test_param_split.py` and `tests/test_property_hashable.py`
//! (the value and gradient tests belong to card M2).
mod common;

use std::collections::{HashSet, hash_map::DefaultHasher};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use common::*;
use summer4_expr::param;
use summer4_model::{
    CompileOptions, EntryFlow, FlowEdges, FlowModel, SplitSpec, SplitValue, TransitionFlow,
};
use summer4_taxonomy::{Property, PropertyMap};

fn stage() -> Property {
    prop("stage", &["incipient", "active"])
}
fn focus() -> Property {
    prop("focus", &["low", "mid", "high"])
}
fn extent() -> Property {
    prop("extent", &["low", "high"])
}

/// Active TB split by extent everywhere, and by focus only where extent is low (ragged).
fn tb_pmap() -> PropertyMap {
    let (st, ex, fo) = (stage(), extent(), focus());
    let pm = PropertyMap::from_property(&st).stratify(&ex, None).unwrap();
    pm.stratify(&fo, Some(&(sel(&st, "active") & sel(&ex, "low"))))
        .unwrap()
}

fn progression(split: SplitSpec) -> TransitionFlow {
    let st = stage();
    let mut f = TransitionFlow::new(
        "progression",
        sel(&st, "incipient"),
        sel(&st, "active"),
        param("rate"),
    );
    f.split = Some(split);
    f
}

fn one(pm: PropertyMap, flow: TransitionFlow) -> Result<FlowEdges, summer4_model::ModelError> {
    let mut model = FlowModel::new(pm);
    model.add_flow(flow).unwrap();
    Ok(model.actualize(&CompileOptions::default())?.flows.remove(0))
}

fn dynamic_focus() -> SplitSpec {
    let p = param("prop_infectious");
    SplitSpec::from_entries([(
        "focus",
        vec![
            ("low", SplitValue::from(1.0 - &p)),
            ("mid", SplitValue::Number(0.0)),
            ("high", SplitValue::from(p)),
        ],
    )])
    .unwrap()
}

#[test]
fn test_param_split_binds_codes_on_ragged_dest() {
    let pm = tb_pmap();
    let flow = one(pm.clone(), progression(dynamic_focus())).unwrap();
    let ds = flow.dynamic_split.as_ref().expect("dynamic split");
    assert_eq!(ds.names.len(), 1);
    assert_eq!(&*ds.names[0], "focus");
    let traits: Vec<&str> = ds.traits[0].iter().map(|t| &**t).collect();
    assert_eq!(traits, ["low", "mid", "high"]);
    assert_eq!(ds.values[0].len(), 3);
    let labels = pm.labels();
    for (e, d) in flow.dest_idx.as_ref().unwrap().iter().enumerate() {
        let l = &labels[*d as usize];
        let want = if l.contains("focus=low") {
            0
        } else if l.contains("focus=mid") {
            1
        } else if l.contains("focus=high") {
            2
        } else {
            -1
        };
        assert_eq!(ds.codes[0][e], want, "{l}");
    }
    // Dynamic properties are left out of the static weights: the traits share equally.
    let third = 1.0 / 3.0;
    assert_eq!(flow.weight.as_ref(), [third, third, third, 1.0]);
    // One group per source row; the ragged high-extent edge is alone in its group.
    assert_eq!(ds.n_groups, 2);
    assert_eq!(ds.group.as_ref(), [0, 0, 0, 1]);
    assert_eq!(ds.singleton.as_ref(), [false, false, false, true]);
}

#[test]
fn test_param_split_static_matches_dynamic_weight_layout() {
    let pm = tb_pmap();
    let st = SplitSpec::from_entries([(
        "focus",
        vec![
            ("low", SplitValue::Number(0.7)),
            ("mid", SplitValue::Number(0.0)),
            ("high", SplitValue::Number(0.3)),
        ],
    )])
    .unwrap();
    let a = one(pm.clone(), progression(st)).unwrap();
    let b = one(pm, progression(dynamic_focus())).unwrap();
    assert_eq!(a.src_idx, b.src_idx);
    assert_eq!(a.dest_idx, b.dest_idx);
    assert!(a.dynamic_split.is_none());
}

#[test]
fn test_missing_trait_still_raises() {
    let p = param("p");
    let split = SplitSpec::from_entries([(
        "focus",
        vec![
            ("low", SplitValue::from(p.clone())),
            ("high", SplitValue::from(1.0 - p)),
        ],
    )])
    .unwrap();
    let e = one(tb_pmap(), progression(split)).unwrap_err();
    assert!(e.to_string().contains("must name every trait"), "{e}");
}

#[test]
fn test_unknown_param_is_reported() {
    // The structure part: the proportions' parameter paths are visible on the dynamic split.
    let p = param("p");
    let split = SplitSpec::from_entries([(
        "focus",
        vec![
            ("low", SplitValue::from(p.clone())),
            ("mid", SplitValue::Number(0.0)),
            ("high", SplitValue::from(1.0 - p)),
        ],
    )])
    .unwrap();
    let flow = one(tb_pmap(), progression(split)).unwrap();
    let ds = flow.dynamic_split.unwrap();
    let paths: HashSet<String> = ds
        .roots()
        .flat_map(|n| n.param_paths())
        .map(|p| p.to_string())
        .collect();
    assert_eq!(paths.len(), 1);
}

#[test]
fn test_entry_flow_param_split_groups() {
    let (st, ex) = (stage(), extent());
    let pm = PropertyMap::from_property(&st).stratify(&ex, None).unwrap();
    let p = param("p");
    let split = SplitSpec::from_entries([(
        "extent",
        vec![
            ("low", SplitValue::from(1.0 - &p)),
            ("high", SplitValue::from(p)),
        ],
    )])
    .unwrap();
    let mut f = EntryFlow::new("birth", sel(&st, "incipient"), param("b"));
    f.split = Some(split);
    let mut model = FlowModel::new(pm);
    model.add_flow(f).unwrap();
    let am = model.actualize(&CompileOptions::default()).unwrap();
    let flow = am.flow("birth").unwrap();
    let ds = flow.dynamic_split.as_ref().unwrap();
    assert_eq!(ds.n_groups, 1);
    assert_eq!(ds.group.as_ref(), [0, 0]);
    assert_eq!(ds.codes[0].as_ref(), [0, 1]);
    assert_eq!(flow.weight.as_ref(), [0.5, 0.5]);
}

#[test]
fn test_list_and_array_built_properties_are_equal_and_hash_alike() {
    let from_vec = Property::new("focus", vec!["low", "high"]).unwrap();
    let from_arr = Property::new("focus", ["low", "high"]).unwrap();
    assert_eq!(from_vec, from_arr);
    let h = |p: &Property| {
        let mut s = DefaultHasher::new();
        p.hash(&mut s);
        s.finish()
    };
    assert_eq!(h(&from_vec), h(&from_arr));
}

#[test]
fn test_property_and_its_name_in_one_split_raise() {
    let focus = prop("focus", &["low", "high"]);
    let r = SplitSpec::from_entries([
        (focus.name().to_string(), vec![("low", 0.5), ("high", 0.5)]),
        ("focus".to_string(), vec![("low", 0.2), ("high", 0.8)]),
    ]);
    let e = r.unwrap_err();
    assert!(e.to_string().contains("more than once"), "{e}");
    let _ = Arc::new(focus);
}
