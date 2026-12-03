//! Ports of the join tests of summer4 `tests/test_flows.py` (structure only; value tests are M2).
mod common;

use std::collections::BTreeSet;
use std::sync::Arc;

use common::*;
use summer4_expr::{FlowReduce, NdArray, flow_ref};
use summer4_model::{
    ActualizedModel, ChainRate, CompileOptions, ExitFlow, Flow, FlowModel, Pairing, TraitChain,
    TraitMatrix, TransitionFlow, actualize, check_strict_pairing, identity_join,
};
use summer4_taxonomy::{EdgeMap, EdgeRoles, PropRef, PropertyMap, Selector};

fn join(
    pm: &Arc<PropertyMap>,
    s: &Selector,
    d: &Selector,
    split: Option<&summer4_model::SplitSpec>,
) -> Result<summer4_model::EdgeArrays, summer4_model::ModelError> {
    identity_join(pm, s, d, &none(), split, 1.0, true)
}

#[test]
fn test_selector_properties_and_values() {
    let (state, age, _pm) = sir_age();
    let names = |xs: &[&str]| -> BTreeSet<Arc<str>> { xs.iter().map(|x| Arc::from(*x)).collect() };
    assert_eq!(sel(&state, "S").properties(), names(&["state"]));
    assert_eq!(sel(&state, "S").values(), names(&["state"]));
    let both = sel(&state, "I") & sel(&age, "0-4");
    assert_eq!(both.properties(), names(&["state", "age"]));
    assert_eq!(both.values(), names(&["state", "age"]));
    assert_eq!(Selector::Everything.properties(), names(&[]));
    assert_eq!(Selector::Everything.values(), names(&[]));
    assert_eq!(age.present().properties(), names(&["age"]));
    assert_eq!(age.present().values(), names(&[]));
    assert_eq!(age.absent().properties(), names(&["age"]));
    assert_eq!(age.absent().values(), names(&[]));
}

#[test]
fn test_identity_join_present_source_raises_under_strict_pairing() {
    let (state, age, pm) = sir_age();
    let err = join(
        &arc(pm),
        &(age.present() & sel(&state, "S")),
        &sel(&state, "I"),
        None,
    )
    .unwrap_err();
    assert!(err.to_string().contains("strict_pairing"), "{err}");
}

#[test]
fn test_identity_join_pairs_leftover_age() {
    let (state, age, pm) = sir_age();
    let pm = arc(pm);
    let edges = join(&pm, &sel(&state, "S"), &sel(&state, "I"), None).unwrap();
    assert_eq!(edges.n_edges(), 3);
    assert_eq!(edges.src_idx, pm.select(&sel(&state, "S")).unwrap());
    assert_eq!(edges.dest_idx, pm.select(&sel(&state, "I")).unwrap());
    assert!(edges.weight.iter().all(|&w| w == 1.0));
    assert!(edges.roles.free.contains("age"));
    for (s, d) in edges.src_idx.iter().zip(&edges.dest_idx) {
        let labels = pm.labels();
        let src_age = labels[*s as usize].split('_').nth(1).unwrap().to_string();
        let dest_age = labels[*d as usize].split('_').nth(1).unwrap().to_string();
        assert_eq!(src_age, dest_age);
    }
    assert!(
        !edges
            .edge_map
            .moves_mask(PropRef::Prop(&age))
            .unwrap()
            .iter()
            .any(|&m| m)
    );
    assert!(
        edges
            .edge_map
            .moves_mask(PropRef::Prop(&state))
            .unwrap()
            .iter()
            .all(|&m| m)
    );
}

fn ageing(age: &summer4_taxonomy::Property, rates: Option<Vec<ChainRate>>, rate: f64) -> Flow {
    let chain = TraitChain::new(age.clone(), [("0-4", "5-9"), ("5-9", "10+")], rates).unwrap();
    let mut f = TransitionFlow::new("ageing", age.present(), age.present(), rate);
    f.pairing = Some(Pairing::Chain(chain));
    f.into()
}

#[test]
fn test_ageing_chain_has_no_top_band_edge() {
    let (_state, age, pm) = sir_age();
    let pm = arc(pm);
    let resolved = actualize(&ageing(&age, None, 0.2), &pm, true).unwrap();
    assert_eq!(resolved.n_edges(), 6); // 3 states x 2 steps
    let labels = pm.labels();
    let prs: BTreeSet<(String, String)> = pairs(&resolved)
        .into_iter()
        .map(|(s, d)| (labels[s as usize].clone(), labels[d as usize].clone()))
        .collect();
    assert!(prs.contains(&("state=S_age=0-4".into(), "state=S_age=5-9".into())));
    assert!(prs.contains(&("state=I_age=5-9".into(), "state=I_age=10+".into())));
    assert!(!prs.iter().any(|(l, _)| l.ends_with("age=10+")));
}

#[test]
fn test_from_breakpoints_matches_hand_written_chain() {
    let state = prop("state", &["S", "I", "R"]);
    let age = prop("age", &["0", "5", "15"]);
    let pm = arc(PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap());
    let hand = TraitChain::new(
        age.clone(),
        [("0", "5"), ("5", "15")],
        Some(vec![
            ChainRate::Number(1.0 / 5.0),
            ChainRate::Number(1.0 / 10.0),
        ]),
    )
    .unwrap();
    let sugar = TraitChain::from_breakpoints(&age, 1.0).unwrap();
    assert_eq!(sugar.pairs, hand.pairs);
    let nums = |c: &TraitChain| -> Vec<u64> {
        c.rates
            .as_ref()
            .unwrap()
            .iter()
            .map(|r| match r {
                ChainRate::Number(x) => x.to_bits(),
                ChainRate::Expr(_) => panic!("expected numbers"),
            })
            .collect()
    };
    assert_eq!(nums(&sugar), nums(&hand));
    let mk = |c: TraitChain| {
        let mut f = TransitionFlow::new("ageing", age.present(), age.present(), 1.0);
        f.pairing = Some(Pairing::Chain(c));
        actualize(&f.into(), &pm, true).unwrap()
    };
    let (a, b) = (mk(sugar), mk(hand));
    assert_eq!(a.src_idx, b.src_idx);
    assert_eq!(a.dest_idx, b.dest_idx);
    assert_eq!(a.scale, b.scale);
    assert_eq!(a.weight, b.weight);
}

#[test]
fn test_from_breakpoints_unit_scales_rates() {
    let age = prop("age", &["0", "5", "15"]);
    let chain = TraitChain::from_breakpoints(&age, 365.0).unwrap();
    let got: Vec<f64> = chain
        .rates
        .unwrap()
        .iter()
        .map(|r| match r {
            ChainRate::Number(x) => *x,
            ChainRate::Expr(_) => panic!("expected numbers"),
        })
        .collect();
    assert_eq!(got, vec![1.0 / (5.0 * 365.0), 1.0 / (10.0 * 365.0)]);
}

#[test]
fn test_from_breakpoints_rejects_non_numeric_and_non_increasing() {
    let err = |p: &summer4_taxonomy::Property, unit: f64| {
        TraitChain::from_breakpoints(p, unit)
            .unwrap_err()
            .to_string()
    };
    assert!(err(&prop("age", &["0-4", "5-9", "10+"]), 1.0).contains("numeric lower bound"));
    assert!(err(&prop("age", &["0", "10", "5"]), 1.0).contains("strictly increasing"));
    assert!(err(&prop("age", &["0"]), 1.0).contains("at least two traits"));
    assert!(err(&prop("age", &["0", "5"]), 0.0).contains("unit must be positive"));
}

#[test]
fn test_ageing_chain_pair_rates_are_edge_scales() {
    let (_state, age, pm) = sir_age();
    let pm = arc(pm);
    let rates = Some(vec![ChainRate::Number(0.2), ChainRate::Number(0.1)]);
    let resolved = actualize(&ageing(&age, rates, 1.0), &pm, true).unwrap();
    let labels = pm.labels();
    let scales = |needle: &str| -> Vec<f64> {
        pairs(&resolved)
            .iter()
            .zip(resolved.scale.iter())
            .filter(|((s, _), _)| labels[*s as usize].contains(needle))
            .map(|(_, &x)| x)
            .collect()
    };
    assert_eq!(scales("age=0-4"), vec![0.2; 3]);
    assert_eq!(scales("age=5-9"), vec![0.1; 3]);
}

#[test]
fn test_sparse_matrix_emits_nonzero_location_edges() {
    let state = prop("state", &["S", "I"]);
    let loc = prop("location", &["north", "south"]);
    let pm = arc(PropertyMap::from_property(&state)
        .stratify(&loc, None)
        .unwrap());
    let matrix = NdArray::new(&[2, 2], vec![0.0, 0.1, 0.2, 0.0]).unwrap();
    let mut f = TransitionFlow::new("migration", loc.present(), loc.present(), 1.0);
    f.pairing = Some(Pairing::Matrix(
        TraitMatrix::new(loc.clone(), matrix).unwrap(),
    ));
    let resolved = actualize(&f.into(), &pm, true).unwrap();
    assert_eq!(resolved.n_edges(), 4); // 2 states x 2 directed location edges
    let mut scales = resolved.scale.to_vec();
    scales.sort_by(f64::total_cmp);
    assert_eq!(scales, vec![0.1, 0.1, 0.2, 0.2]);
    let pc = resolved.pair.as_ref().unwrap();
    assert_eq!(pc.k, 2);
    assert_eq!(pc.src.len(), 4);
}

#[test]
fn test_ragged_dest_defaults_to_equal_split() {
    let (state, _age, _sev, pm) = sir_age_sev();
    let pm = arc(pm);
    let edges = join(&pm, &sel(&state, "S"), &sel(&state, "I"), None).unwrap();
    assert_eq!(edges.n_edges(), 6);
    for src in pm.select(&sel(&state, "S")).unwrap() {
        let w: Vec<f64> = edges
            .src_idx
            .iter()
            .zip(&edges.weight)
            .filter(|(s, _)| **s == src)
            .map(|(_, w)| *w)
            .collect();
        assert_eq!(w, vec![0.5, 0.5]);
    }
}

#[test]
fn test_explicit_split_ratios() {
    let (state, _age, sev, pm) = sir_age_sev();
    let pm = arc(pm);
    let split = split_num(&sev, &[("mild", 0.8), ("severe", 0.2)]);
    let edges = join(&pm, &sel(&state, "S"), &sel(&state, "I"), Some(&split)).unwrap();
    let labels = pm.labels();
    for (d, w) in edges.dest_idx.iter().zip(&edges.weight) {
        if labels[*d as usize].contains("mild") {
            assert!((w - 0.8).abs() < 1e-15);
        } else {
            assert!((w - 0.2).abs() < 1e-15);
        }
    }
}

#[test]
fn test_split_product_and_renorm_with_two_dest_properties() {
    let (state, age, pm) = sir_age();
    let sev = prop("severity", &["mild", "severe"]);
    let strain = prop("strain", &["a", "b"]);
    let pm = pm.stratify(&sev, Some(&sel(&state, "I"))).unwrap();
    let pm = arc(pm.stratify(&strain, Some(&sel(&sev, "severe"))).unwrap());
    let split = split_num(&sev, &[("mild", 0.8), ("severe", 0.2)]);
    let edges = join(&pm, &sel(&state, "S"), &sel(&state, "I"), Some(&split)).unwrap();
    let labels = pm.labels();
    let src = pm
        .select_one(&(sel(&state, "S") & sel(&age, "0-4")))
        .unwrap();
    let w: Vec<(String, f64)> = edges
        .src_idx
        .iter()
        .zip(edges.dest_idx.iter().zip(&edges.weight))
        .filter(|(s, _)| **s == src)
        .map(|(_, (d, w))| (labels[*d as usize].clone(), *w))
        .collect();
    assert_eq!(w.len(), 3);
    let total: f64 = w.iter().map(|(_, x)| x).sum();
    assert!((total - 1.0).abs() < 1e-12);
    for (l, x) in &w {
        if l.contains("mild") {
            assert!((x - 0.8 / 1.2).abs() < 1e-12);
        } else {
            assert!((x - 0.2 / 1.2).abs() < 1e-12);
        }
    }
}

#[test]
fn test_split_rejects_missing_trait_and_bad_sum() {
    let (state, _age, sev, pm) = sir_age_sev();
    let pm = arc(pm);
    let (s, i) = (sel(&state, "S"), sel(&state, "I"));
    let e = join(&pm, &s, &i, Some(&split_num(&sev, &[("mild", 1.0)]))).unwrap_err();
    assert!(e.to_string().contains("must name every trait"), "{e}");
    let bad = split_num(&sev, &[("mild", 0.5), ("severe", 0.6)]);
    let e = join(&pm, &s, &i, Some(&bad)).unwrap_err();
    assert!(e.to_string().contains("must sum to 1"), "{e}");
    assert_eq!(
        e.to_string(),
        "split['severity'] proportions must sum to 1, got 1.1."
    );
}

#[test]
fn test_split_rejects_matched_property_key() {
    let (state, age, pm) = sir_age();
    let split = split_num(&age, &[("0-4", 1.0), ("5-9", 0.0), ("10+", 0.0)]);
    let e = join(&arc(pm), &sel(&state, "S"), &sel(&state, "I"), Some(&split)).unwrap_err();
    assert!(e.to_string().contains("not a dest-only property"), "{e}");
}

#[test]
fn test_unmatched_free_key_raises() {
    let state = prop("state", &["S", "I", "R"]);
    let loc = prop("location", &["north", "south"]);
    let codes = vec![0, 0, 0, 1, 1, 0, 2, 0, 2, 1];
    let pm = PropertyMap::new(vec![state.clone(), loc], codes, vec![], None).unwrap();
    let e = join(&arc(pm), &sel(&state, "S"), &sel(&state, "I"), None).unwrap_err();
    assert!(e.to_string().contains("No destination match"), "{e}");
}

#[test]
fn test_four_free_properties_match_brute_force() {
    let state = prop("state", &["S", "I"]);
    let mut props = vec![state.clone()];
    for i in 0..4 {
        props.push(prop(&format!("p{i}"), &["a", "b"]));
    }
    let pm = arc(PropertyMap::from_properties(&props).unwrap());
    let edges = join(&pm, &sel(&state, "S"), &sel(&state, "I"), None).unwrap();
    let src = pm.select(&sel(&state, "S")).unwrap();
    let dest = pm.select(&sel(&state, "I")).unwrap();
    let mut expected = Vec::new();
    for &s in &src {
        for &d in &dest {
            if (1..5).all(|c| pm.code(s as usize, c) == pm.code(d as usize, c)) {
                expected.push((s, d));
            }
        }
    }
    let mut got: Vec<(u32, u32)> = edges
        .src_idx
        .iter()
        .copied()
        .zip(edges.dest_idx.iter().copied())
        .collect();
    got.sort();
    expected.sort();
    assert_eq!(got, expected);
    assert_eq!(edges.n_edges(), 16);
}

#[test]
fn test_flow_ref_cycle_raises() {
    let state = prop("state", &["S", "I"]);
    let mut model = FlowModel::new(PropertyMap::from_property(&state));
    let a = flow_ref("a", FlowReduce::Sum);
    let b = flow_ref("b", FlowReduce::Sum);
    model
        .add_flow(ExitFlow::new("a", sel(&state, "S"), b))
        .unwrap();
    model
        .add_flow(ExitFlow::new("b", sel(&state, "I"), a))
        .unwrap();
    let e = model.actualize(&CompileOptions::default()).unwrap_err();
    assert!(e.to_string().contains("Cyclic"), "{e}");
}

#[test]
fn test_strict_pairing_cartesian_age_raises() {
    let (state, age, pm) = sir_age();
    let pm = arc(pm);
    let src = pm.select(&sel(&state, "S")).unwrap();
    let dest = pm.select(&sel(&state, "I")).unwrap();
    let src_idx: Vec<u32> = src
        .iter()
        .flat_map(|&s| dest.iter().map(move |_| s))
        .collect();
    let dest_idx: Vec<u32> = src.iter().flat_map(|_| dest.iter().copied()).collect();
    let roles = EdgeRoles::default();
    let emap = EdgeMap::from_indices(pm, Some(src_idx), Some(dest_idx), roles).unwrap();
    assert!(
        emap.moves_mask(PropRef::Prop(&age))
            .unwrap()
            .iter()
            .any(|&m| m)
    );
    let bound: BTreeSet<Arc<str>> = [Arc::from("state")].into_iter().collect();
    let e = check_strict_pairing(&emap, &bound).unwrap_err();
    assert!(e.to_string().contains("strict_pairing"), "{e}");
}

#[test]
fn test_actualized_model_is_topologically_ordered() {
    let state = prop("state", &["S", "I", "R"]);
    let mut model = FlowModel::new(PropertyMap::from_property(&state));
    let death = model
        .add_flow(ExitFlow::new(
            "death",
            summer4_taxonomy::Selector::Everything,
            0.01,
        ))
        .unwrap();
    model
        .add_flow(summer4_model::EntryFlow::new(
            "birth",
            sel(&state, "S"),
            death.sum(),
        ))
        .unwrap();
    let m: ActualizedModel = model.actualize(&CompileOptions::default()).unwrap();
    let order: Vec<&str> = m.order.iter().map(|n| &**n).collect();
    assert_eq!(order, ["death", "birth"]);
    assert_eq!(m.flow("birth").unwrap().weight.as_ref(), [1.0]);
}
