//! Ports of summer4 `tests/test_adjust_precedence.py` (structure: order, masks, errors; the
//! vector-field value checks belong to card M2).
mod common;

use std::sync::Arc;

use common::*;
use summer4_expr::registry::{DynFn, FnRef};
use summer4_expr::scalar::Dual64;
use summer4_expr::{ExprError, Kind, Node};
use summer4_model::{
    Adjustment, CompileOptions, EntryFlow, ExitFlow, FlowModel, Pairing, SplitSpec, TraitMatrix,
    TransitionFlow, actualize, canonical_adjustments,
};
use summer4_taxonomy::{EdgeSelector, PropertyMap, Selector};

/// A stand-in registry function, identity on its first argument.
struct Ident(&'static str);

impl DynFn for Ident {
    fn name(&self) -> &str {
        self.0
    }
    fn out_kind(&self, args: &[Kind]) -> Result<Kind, ExprError> {
        Ok(args[0].clone())
    }
    fn eval_f64(&self, args: &[&[f64]], out: &mut [&mut [f64]]) {
        out[0].copy_from_slice(args[0]);
    }
    fn eval_dual(&self, args: &[&[Dual64]], out: &mut [&mut [Dual64]]) {
        out[0].copy_from_slice(args[0]);
    }
    fn vjp(&self, _a: &[&[f64]], out_bar: &[&[f64]], args_bar: &mut [&mut [f64]]) {
        for (a, b) in args_bar[0].iter_mut().zip(out_bar[0]) {
            *a += b;
        }
    }
}

fn ident(name: &'static str) -> FnRef {
    Arc::new(Ident(name))
}

fn const_of(a: &Adjustment) -> f64 {
    match a {
        Adjustment::Multiply { value, .. } | Adjustment::Overwrite { value, .. } => {
            match &**value.node() {
                Node::Const(x) => *x,
                other => panic!("not a constant: {}", other.py_repr()),
            }
        }
        Adjustment::Transform { .. } => panic!("transform"),
    }
}

fn kind_of(a: &Adjustment) -> &'static str {
    match a {
        Adjustment::Multiply { .. } => "Multiply",
        Adjustment::Overwrite { .. } => "Overwrite",
        Adjustment::Transform { .. } => "Transform",
    }
}

fn single(model: &FlowModel) -> summer4_model::FlowEdges {
    let am = model.actualize(&CompileOptions::default()).unwrap();
    am.flows.into_iter().next().unwrap()
}

fn mask_of(f: &summer4_model::FlowEdges, k: usize) -> Vec<bool> {
    f.adjust_masks[k].as_ref().unwrap().to_vec()
}

#[test]
fn test_default_levels_sort() {
    let chain = vec![
        Adjustment::transform(ident("t"), vec![]),
        Adjustment::multiply(2.0),
        Adjustment::overwrite(1.0),
        Adjustment::multiply(3.0),
    ];
    let ordered = canonical_adjustments(chain);
    let kinds: Vec<&str> = ordered.iter().map(kind_of).collect();
    assert_eq!(kinds, ["Overwrite", "Multiply", "Multiply", "Transform"]);
    assert_eq!(const_of(&ordered[1]), 2.0);
    assert_eq!(const_of(&ordered[2]), 3.0);
}

#[test]
fn test_case3_overwrite_before_multiply() {
    let (state, age, pm) = sir_age();
    let strain = prop("strain", &["a", "b"]);
    let pm = pm.stratify(&strain, None).unwrap();
    let build = |prec: Option<i32>| {
        let mut model = FlowModel::new(pm.clone());
        let mut over = Adjustment::overwrite(0.5).where_compartment(sel(&strain, "b"));
        if let Some(p) = prec {
            over = over.with_precedence(p);
        }
        let mut f = TransitionFlow::new("inf", sel(&state, "S"), sel(&state, "I"), 1.0);
        f.adjust = vec![
            Adjustment::multiply(2.0).where_compartment(sel(&age, "10+")),
            over,
        ];
        model.add_flow(f).unwrap();
        single(&model)
    };
    let flow = build(None);
    let kinds: Vec<&str> = flow.adjust.iter().map(kind_of).collect();
    assert_eq!(kinds, ["Overwrite", "Multiply"]);
    let strain_b = flow
        .edge_map
        .mask(&EdgeSelector::Source(sel(&strain, "b")))
        .unwrap();
    let age_old = flow
        .edge_map
        .mask(&EdgeSelector::Source(sel(&age, "10+")))
        .unwrap();
    assert_eq!(mask_of(&flow, 0), strain_b);
    assert_eq!(mask_of(&flow, 1), age_old);

    let flow2 = build(Some(2));
    let kinds: Vec<&str> = flow2.adjust.iter().map(kind_of).collect();
    assert_eq!(kinds, ["Multiply", "Overwrite"]);
}

#[test]
fn test_case4_same_level_overwrite_overlap_raises() {
    let (state, age, pm) = sir_age();
    let make = |wheres: &[(&str, f64)]| {
        let mut model = FlowModel::new(pm.clone());
        let mut f = TransitionFlow::new("inf", sel(&state, "S"), sel(&state, "I"), 0.2);
        f.adjust = wheres
            .iter()
            .map(|(t, v)| Adjustment::overwrite(*v).where_compartment(sel(&age, t)))
            .collect();
        model.add_flow(f).unwrap();
        model.actualize(&CompileOptions::default())
    };
    let e = make(&[("0-4", 0.0), ("0-4", 0.5)]).unwrap_err();
    let msg = e.to_string();
    assert!(msg.starts_with("Overlapping Overwrite"), "{msg}");
    assert!(msg.contains("->") || msg.contains('='));
    make(&[("0-4", 0.0), ("5-9", 0.1), ("10+", 0.2)]).unwrap();
}

#[test]
fn test_multiply_order_irrelevant() {
    let (state, age, pm) = sir_age();
    let factors = [2.0, 3.0, 5.0];
    let traits = ["0-4", "5-9", "10+"];
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let mut model = FlowModel::new(pm.clone());
        let mut f = TransitionFlow::new("inf", sel(&state, "S"), sel(&state, "I"), 1.0);
        f.adjust = order
            .iter()
            .map(|&i| Adjustment::multiply(factors[i]).where_compartment(sel(&age, traits[i])))
            .collect();
        model.add_flow(f).unwrap();
        let flow = single(&model);
        // Same level: declaration order is kept, and every edge is covered exactly once.
        let got: Vec<f64> = flow.adjust.iter().map(const_of).collect();
        let want: Vec<f64> = order.iter().map(|&i| factors[i]).collect();
        assert_eq!(got, want);
        for e in 0..flow.n_edges() {
            let hits = (0..3).filter(|&k| mask_of(&flow, k)[e]).count();
            assert_eq!(hits, 1);
        }
    }
}

#[test]
fn test_transforms_keep_declaration_order() {
    let state = prop("state", &["S", "I"]);
    let mut model = FlowModel::new(PropertyMap::from_property(&state));
    let mut f = TransitionFlow::new("inf", sel(&state, "S"), sel(&state, "I"), 1.0);
    f.adjust = vec![
        Adjustment::transform(ident("first"), vec![]),
        Adjustment::multiply(2.0),
        Adjustment::transform(ident("second"), vec![]),
    ];
    model.add_flow(f).unwrap();
    let flow = single(&model);
    let names: Vec<String> = flow
        .adjust
        .iter()
        .map(|a| match a {
            Adjustment::Transform { f, .. } => f.name().to_string(),
            other => kind_of(other).to_string(),
        })
        .collect();
    assert_eq!(names, ["Multiply", "first", "second"]);
}

#[test]
fn test_bare_where_mask_identical_to_legacy() {
    let (state, age, pm) = sir_age();
    let pm = Arc::new(pm);
    let where_ = sel(&age, "0-4");
    let in_where = pm.select(&where_).unwrap();
    let adj = || Adjustment::multiply(2.0).where_compartment(where_.clone());
    let mut inf = TransitionFlow::new("inf", sel(&state, "S"), sel(&state, "I"), 0.2);
    inf.adjust = vec![adj()];
    let mut death = ExitFlow::new("death", Selector::Everything, 0.1);
    death.adjust = vec![adj()];
    let mut birth = EntryFlow::new("birth", sel(&state, "S"), 1.0);
    birth.adjust = vec![adj()];
    for (flow, gather) in [
        (actualize(&inf.into(), &pm, true).unwrap(), 's'),
        (actualize(&death.into(), &pm, true).unwrap(), 's'),
        (actualize(&birth.into(), &pm, true).unwrap(), 'd'),
    ] {
        assert_eq!(flow.adjust_masks.len(), 1);
        let idx = if gather == 's' {
            &flow.src_idx
        } else {
            &flow.dest_idx
        };
        let legacy: Vec<bool> = idx
            .as_ref()
            .unwrap()
            .iter()
            .map(|g| in_where.contains(g))
            .collect();
        assert_eq!(mask_of(&flow, 0), legacy, "{}", flow.name);
    }
}

#[test]
fn test_dest_where_fires_on_dest_only_property() {
    let (state, sev, pm) = sir_severity();
    let mut model = FlowModel::new(pm.clone());
    let mut f = TransitionFlow::new("inf", sel(&state, "S"), sel(&state, "I"), 1.0);
    f.adjust = vec![Adjustment::multiply(2.0).where_edges(EdgeSelector::Dest(sel(&sev, "severe")))];
    model.add_flow(f).unwrap();
    let flow = single(&model);
    let severe: Vec<u32> = pm
        .select(&(sel(&state, "I") & sel(&sev, "severe")))
        .unwrap();
    let want: Vec<bool> = flow
        .dest_idx
        .as_ref()
        .unwrap()
        .iter()
        .map(|d| severe.contains(d))
        .collect();
    assert_eq!(mask_of(&flow, 0), want);
    assert!(want.iter().any(|&m| m) && want.iter().any(|&m| !m));
}

#[test]
fn test_dead_where_raises() {
    let (state, sev, pm) = sir_severity();
    let mut model = FlowModel::new(pm.clone());
    let mut f = TransitionFlow::new("inf", sel(&state, "S"), sel(&state, "I"), 1.0);
    f.adjust = vec![Adjustment::multiply(2.0).where_compartment(sel(&sev, "severe"))];
    model.add_flow(f).unwrap();
    let e = model.actualize(&CompileOptions::default()).unwrap_err();
    assert!(e.to_string().contains("Dest("), "{e}");

    let mut exit_model = FlowModel::new(pm.clone());
    let mut x = ExitFlow::new("death", sel(&state, "S"), 0.1);
    x.adjust = vec![Adjustment::multiply(2.0).where_edges(EdgeSelector::Dest(sel(&sev, "severe")))];
    exit_model.add_flow(x).unwrap();
    let e = exit_model
        .actualize(&CompileOptions::default())
        .unwrap_err();
    assert!(e.to_string().contains("without a destination"), "{e}");

    let mut entry_model = FlowModel::new(pm);
    let mut b = EntryFlow::new("birth", sel(&state, "S"), 1.0);
    b.adjust = vec![Adjustment::multiply(2.0).where_edges(EdgeSelector::Source(sel(&state, "S")))];
    entry_model.add_flow(b).unwrap();
    let e = entry_model
        .actualize(&CompileOptions::default())
        .unwrap_err();
    assert!(e.to_string().contains("without a source"), "{e}");
}

#[test]
fn test_absent_selector_is_not_dead() {
    let (state, sev, pm) = sir_severity();
    let mut model = FlowModel::new(pm);
    let mut f = TransitionFlow::new("inf", sel(&state, "S"), sel(&state, "I"), 1.0);
    f.adjust = vec![Adjustment::multiply(2.0).where_compartment(sev.absent())];
    model.add_flow(f).unwrap();
    let flow = single(&model);
    assert!(mask_of(&flow, 0).iter().all(|&m| m));
}

fn severity_split(sev: &summer4_taxonomy::Property) -> SplitSpec {
    split_num(sev, &[("mild", 0.25), ("severe", 0.75)])
}

#[test]
fn test_bare_split_trait_matches_dest() {
    let (state, sev, pm) = sir_severity();
    let compiled = |w: Adjustment| {
        let mut model = FlowModel::new(pm.clone());
        let mut f = TransitionFlow::new("inf", sel(&state, "S"), sel(&state, "I"), 1.0);
        f.split = Some(severity_split(&sev));
        f.adjust = vec![w];
        model.add_flow(f).unwrap();
        single(&model)
    };
    let bare = compiled(Adjustment::multiply(3.0).where_compartment(sel(&sev, "severe")));
    let dest =
        compiled(Adjustment::multiply(3.0).where_edges(EdgeSelector::Dest(sel(&sev, "severe"))));
    assert_eq!(mask_of(&bare, 0), mask_of(&dest, 0));
    assert!(mask_of(&bare, 0).iter().any(|&m| m));
}

#[test]
fn test_bare_split_trait_keeps_other_properties_on_the_source() {
    let state = prop("state", &["S", "I"]);
    let loc = prop("loc", &["north", "south"]);
    let clinical = prop("clinical", &["mild", "severe"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&loc, None)
        .unwrap()
        .stratify(&clinical, Some(&sel(&state, "I")))
        .unwrap();
    // dest x source: north sources land in the south, and the reverse.
    let matrix = summer4_expr::NdArray::new(&[2, 2], vec![0.0, 1.0, 1.0, 0.0]).unwrap();
    let build = |w: Adjustment| {
        let mut model = FlowModel::new(pm.clone());
        let mut f = TransitionFlow::new("inf", sel(&state, "S"), sel(&state, "I"), 1.0);
        f.pairing = Some(Pairing::Matrix(
            TraitMatrix::new(loc.clone(), matrix.clone()).unwrap(),
        ));
        f.split = Some(split_num(&clinical, &[("mild", 0.25), ("severe", 0.75)]));
        f.adjust = vec![w];
        model.add_flow(f).unwrap();
        single(&model)
    };
    let bare = build(
        Adjustment::multiply(3.0).where_compartment(sel(&loc, "north") & sel(&clinical, "severe")),
    );
    let explicit = build(Adjustment::multiply(3.0).where_edges(
        EdgeSelector::Source(sel(&loc, "north")) & EdgeSelector::Dest(sel(&clinical, "severe")),
    ));
    assert_eq!(mask_of(&bare, 0), mask_of(&explicit, 0));
    assert!(mask_of(&bare, 0).iter().any(|&m| m));
}

#[test]
fn test_explicit_source_of_split_property_still_raises() {
    let (state, sev, pm) = sir_severity();
    let mut model = FlowModel::new(pm);
    let mut f = TransitionFlow::new("inf", sel(&state, "S"), sel(&state, "I"), 1.0);
    f.split = Some(split_num(&sev, &[("mild", 0.5), ("severe", 0.5)]));
    f.adjust =
        vec![Adjustment::multiply(2.0).where_edges(EdgeSelector::Source(sel(&sev, "severe")))];
    model.add_flow(f).unwrap();
    let e = model.actualize(&CompileOptions::default()).unwrap_err();
    assert!(e.to_string().contains("absent on the source"), "{e}");
}
