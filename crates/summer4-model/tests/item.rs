//! Card G1: `Item(arg, k)`, one element of an array-valued expression along its first axis.
//!
//! Kind and stage rules, the out-of-range error, the VJP against dual numbers (and finite
//! differences), and a 2-knot toy model in the array spelling (`Param("rw")` of shape 2) against
//! the same model with scalar parameters (bitwise-equal `y0`, `dy`, `H` and gradients).
//! Card R9a adds the full P9 array check.
mod common;

use std::collections::BTreeMap;

use common::grad::*;
use common::*;
use summer4_expr::{
    Expr, ExprError, ExtraParams, FlowInfo, Kind, KindCtx, KindMemo, NdArray, ParamLayout,
    ParamPath, ParamValues, Run, StageKind, Step, array, infer, param, stage, time,
};
use summer4_model::{CompileOptions, FlowModel, InitialPopulation, TransitionFlow};
use summer4_solve::{OdeSystem, OdeVjp};
use summer4_taxonomy::{Property, PropertyMap};

fn kind_of(e: &Expr<Run>, shapes: &[(&str, Vec<usize>)]) -> Result<Kind, ExprError> {
    let state = prop("state", &["S", "I"]);
    let pmap = PropertyMap::from_property(&state);
    let mut sh: BTreeMap<ParamPath, Vec<usize>> = BTreeMap::new();
    let mut names = vec![ParamPath::from_name("x")];
    for (n, s) in shapes {
        sh.insert(ParamPath::from_name(n), s.clone());
        names.push(ParamPath::from_name(n));
    }
    let layout = ParamLayout::new(names, &sh).unwrap();
    let flows = |_: &str| -> Option<FlowInfo> { None };
    let cx = KindCtx {
        pmap: &pmap,
        params: &layout,
        flows: &flows,
    };
    infer(e.node(), &cx, &mut KindMemo::new())
}

#[test]
fn kind_drops_the_first_axis() {
    let shapes = [("v", vec![4]), ("m", vec![3, 5]), ("t", vec![2, 3, 4])];
    assert_eq!(kind_of(&param("v").item(2), &shapes), Ok(Kind::Scalar));
    assert_eq!(
        kind_of(&param("m").item(1), &shapes),
        Ok(Kind::array(&[5]))
    );
    assert_eq!(
        kind_of(&param("t").item(1), &shapes),
        Ok(Kind::array(&[3, 4]))
    );
    // Items nest: row, then element.
    assert_eq!(
        kind_of(&param("m").item(2).item(4), &shapes),
        Ok(Kind::Scalar)
    );
    // A literal array.
    let a = array(NdArray::new(&[3], vec![1.0, 2.0, 3.0]).unwrap());
    assert_eq!(kind_of(&a.item(0), &[]), Ok(Kind::Scalar));
}

#[test]
fn out_of_range_and_non_array_are_errors() {
    let shapes = [("v", vec![4]), ("m", vec![3, 5])];
    let err = kind_of(&param("v").item(4), &shapes).unwrap_err();
    assert_eq!(err, ExprError::ItemIndex { index: 4, len: 4 });
    assert_eq!(
        err.to_string(),
        "Item index 4 is out of range for an array whose first axis has length 4."
    );
    assert_eq!(
        kind_of(&param("m").item(3), &shapes).unwrap_err(),
        ExprError::ItemIndex { index: 3, len: 3 }
    );
    // The inner axis is checked on the nested item.
    assert_eq!(
        kind_of(&param("m").item(0).item(5), &shapes).unwrap_err(),
        ExprError::ItemIndex { index: 5, len: 5 }
    );
    assert!(matches!(
        kind_of(&param("x").item(0), &shapes).unwrap_err(),
        ExprError::ItemOnNonArray { .. }
    ));
}

#[test]
fn stage_is_the_stage_of_arg() {
    assert_eq!(stage(param("v").item(0).node()), StageKind::Run);
    let step: Expr<Step> = (param("v") * time()).item(0);
    assert_eq!(stage(step.node()), StageKind::Step);
}

#[test]
fn identity_and_repr() {
    let a = param("v").item(1);
    assert_eq!(a.node(), param("v").item(1).node());
    assert_ne!(a.node(), param("v").item(0).node());
    assert_eq!(
        a.node().py_repr(),
        "Item(arg=FieldRef(path=('v',)), key=1)"
    );
}

// ---- the toy model

const GAMMA: f64 = 0.2;
const POP: f64 = 1000.0;

/// SIR with a time-varying infection rate between two knots, and a seed that depends on the
/// first knot. `rw0` and `rw1` come either from `Item(Param("rw"), k)` or from two scalar params.
fn toy(array_spelling: bool) -> FlowModel {
    let state: Property = prop("state", &["S", "I", "R"]);
    let pm = PropertyMap::from_property(&state);
    let (k0, k1): (Expr<Run>, Expr<Run>) = if array_spelling {
        (param("rw").item(0), param("rw").item(1))
    } else {
        (param("rw0"), param("rw1"))
    };
    let w = time() / 10.0;
    let rate: Expr<Step> = &k0 * (1.0 - &w) + &k1 * &w;
    let mut m = FlowModel::new(pm);
    m.add_flow(TransitionFlow::new(
        "infection",
        sel(&state, "S"),
        sel(&state, "I"),
        rate,
    ))
    .unwrap();
    m.add_flow(TransitionFlow::new(
        "recovery",
        sel(&state, "I"),
        sel(&state, "R"),
        param("gamma"),
    ))
    .unwrap();
    let seed = &k0 * 100.0;
    m.set_initial_population(InitialPopulation::new([
        (sel(&state, "S"), param("pop") - &seed),
        (sel(&state, "I"), seed),
    ]));
    m
}

struct Built {
    cm: summer4_model::CompiledModel,
    p: Vec<f64>,
}

fn build(array_spelling: bool, knots: [f64; 2]) -> Built {
    let mut opts = CompileOptions::default();
    let mut v = ParamValues::new();
    if array_spelling {
        opts.param_shapes
            .insert(ParamPath::from_name("rw"), vec![2]);
        v.insert(
            ParamPath::from_name("rw"),
            NdArray::new(&[2], knots.to_vec()).unwrap(),
        );
    } else {
        v.insert(ParamPath::from_name("rw0"), NdArray::scalar(knots[0]));
        v.insert(ParamPath::from_name("rw1"), NdArray::scalar(knots[1]));
    }
    v.insert(ParamPath::from_name("gamma"), NdArray::scalar(GAMMA));
    v.insert(ParamPath::from_name("pop"), NdArray::scalar(POP));
    let cm = toy(array_spelling).compile(&opts).unwrap();
    let p = cm.params().flatten(&v, ExtraParams::Error).unwrap();
    Built { cm, p }
}

/// The gradient of a flat vector by name: array params read as `name[i]`.
fn named(b: &Built, g: &[f64]) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for (path, e) in b.cm.params().entries() {
        for i in 0..e.len {
            let name = path.parts().join(".");
            let key = if e.shape.is_empty() {
                name
            } else {
                format!("{name}[{i}]")
            };
            out.insert(key, g[e.offset + i]);
        }
    }
    out
}

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn array_spelling_equals_scalar_spelling_bitwise() {
    let knots = [0.35, 0.8];
    let (a, s) = (build(true, knots), build(false, knots));
    let (pa, ps) = (a.cm.prepare(&a.p).unwrap(), s.cm.prepare(&s.p).unwrap());
    assert_eq!(bits(pa.y0()), bits(ps.y0()));
    assert_eq!(pa.y0()[1], 35.0);
    assert_eq!(bits(pa.h()), bits(ps.h()));

    let mut rng = Rng(0xABCD);
    let y = rng.vec(a.cm.n_states(), 1.0, 50.0);
    let (mut wa, mut ws) = (pa.workspace(), ps.workspace());
    for t in [0.0, 2.5, 7.0, 10.0] {
        let (mut da, mut ds) = (vec![0.0; 3], vec![0.0; 3]);
        pa.rhs(&mut wa, t, &y, &mut da);
        ps.rhs(&mut ws, t, &y, &mut ds);
        assert_eq!(bits(&da), bits(&ds), "dy at t = {t}");
    }

    // A loss L = w.y0 + u.H + v.dy(t, y) and its gradient through run_vjp and rhs_vjp.
    let (n, n_h) = (a.cm.n_states(), a.cm.n_h());
    let (w, u, v) = (
        rng.vec(n, -1.0, 1.0),
        rng.vec(n_h, -1.0, 1.0),
        rng.vec(n, -1.0, 1.0),
    );
    let grad = |b: &Built, prep: &summer4_model::Prepared<'_>, ws: &mut summer4_model::StepWs| {
        let (mut y_bar, mut h_bar) = (vec![0.0; n], vec![0.0; n_h]);
        prep.rhs_vjp(ws, 3.3, &y, &v, &mut y_bar, &mut h_bar);
        for (hb, ub) in h_bar.iter_mut().zip(&u) {
            *hb += ub;
        }
        named(b, &prep.run_vjp(&h_bar, &w))
    };
    let (ga, gs) = (grad(&a, &pa, &mut wa), grad(&s, &ps, &mut ws));
    assert_eq!(bits(&[ga["rw[0]"], ga["rw[1]"]]), bits(&[gs["rw0"], gs["rw1"]]));
    assert_eq!(ga["gamma"].to_bits(), gs["gamma"].to_bits());
    assert_eq!(ga["pop"].to_bits(), gs["pop"].to_bits());
    assert!(ga["rw[0]"] != 0.0 && ga["rw[1]"] != 0.0);
}

#[test]
fn item_vjp_against_dual_numbers_and_finite_differences() {
    let m = toy(true);
    let mut opts = CompileOptions::default();
    opts.param_shapes
        .insert(ParamPath::from_name("rw"), vec![2]);
    let mut v = ParamValues::new();
    v.insert(
        ParamPath::from_name("rw"),
        NdArray::new(&[2], vec![0.4, 0.9]).unwrap(),
    );
    v.insert(ParamPath::from_name("gamma"), NdArray::scalar(GAMMA));
    v.insert(ParamPath::from_name("pop"), NdArray::scalar(POP));
    let cm = m.compile(&opts).unwrap();
    let p = cm.params().flatten(&v, ExtraParams::Error).unwrap();
    let y = Rng(5).vec(cm.n_states(), 0.5, 2.0);
    let c = Case { cm, p, y, t: 3.7 };
    check_rhs_vjp(&c, "item");
    check_run_vjp(&c, "item");
}

#[test]
fn item_of_a_row_and_of_a_literal() {
    // Rows of a matrix parameter, and an element of a literal array, on both tapes.
    let state: Property = prop("state", &["S", "I"]);
    let pm = PropertyMap::from_property(&state);
    let lit = array(NdArray::new(&[3], vec![0.1, 0.2, 0.3]).unwrap());
    let rate: Expr<Step> = param("m").item(1).item(2) * time() + lit.item(1);
    let mut m = FlowModel::new(pm);
    m.add_flow(TransitionFlow::new(
        "f",
        sel(&state, "S"),
        sel(&state, "I"),
        rate,
    ))
    .unwrap();
    let mut opts = CompileOptions::default();
    opts.param_shapes
        .insert(ParamPath::from_name("m"), vec![2, 3]);
    let cm = m.compile(&opts).unwrap();
    let mut v = ParamValues::new();
    v.insert(
        ParamPath::from_name("m"),
        NdArray::new(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
    );
    let p = cm.params().flatten(&v, ExtraParams::Error).unwrap();
    let prep = cm.prepare_with_y0(&p, &[10.0, 0.0]).unwrap();
    let mut ws = prep.workspace();
    let mut dy = [0.0_f64; 2];
    prep.rhs(&mut ws, 2.0, &[10.0, 0.0], &mut dy);
    // rate = 6 * 2 + 0.2 = 12.2, flow = 122.
    assert!((dy[1] - 122.0).abs() < 1e-12, "{dy:?}");
    assert!((dy[0] + 122.0).abs() < 1e-12);
    let y = Rng(9).vec(2, 0.5, 2.0);
    check_rhs_vjp(&Case { cm, p, y, t: 1.3 }, "item row");
}
