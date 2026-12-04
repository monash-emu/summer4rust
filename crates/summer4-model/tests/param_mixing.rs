//! Card G2: parameter-valued mixing (`MixingSource::Expr`, `lower_epi.rs`) on SIR x age(3).
//!
//! * `dy` with the matrix as a `Param` equals `dy` with the same matrix as a static array,
//!   bit for bit, for `normalize = None` and `Rows`.
//! * The gradient of `v . dy` with respect to matrix entries (`rhs_vjp` then `run_vjp`) matches
//!   central finite differences, relative 1e-6.
mod common;

use common::grad::*;
use common::*;
use summer4_expr::foi::{FoiKind, ForceOfInfection, MixingMatrix, MixingNormalize};
use summer4_expr::{ExtraParams, NdArray, NodeRef, ParamPath, ParamValues, constant, foi, param};
use summer4_model::{CompileOptions, CompiledModel, FlowModel, TransitionFlow};
use summer4_solve::{OdeSystem, OdeVjp};

/// A non-symmetric, non-normalised 3 x 3 contact matrix (row-major).
const K: [f64; 9] = [2.0, 0.5, 0.3, 0.4, 1.5, 0.6, 0.2, 0.7, 1.1];

fn model(mixing: MixingMatrix) -> FlowModel {
    let (state, age, pm) = sir_age();
    let contact: NodeRef = constant(0.4).node().clone();
    let mut f = ForceOfInfection::new("infection", sel(&state, "I"), FoiKind::Frequency, contact);
    f.group_by = Some(age);
    f.mixing = Some(mixing);
    let mut m = FlowModel::new(pm);
    m.add_flow(TransitionFlow::new(
        "inf",
        sel(&state, "S"),
        sel(&state, "I"),
        foi(f).unwrap(),
    ))
    .unwrap();
    m.add_flow(TransitionFlow::new(
        "rec",
        sel(&state, "I"),
        sel(&state, "R"),
        0.1,
    ))
    .unwrap();
    m
}

fn static_model(k: &[f64], norm: MixingNormalize) -> FlowModel {
    let (_, age, _) = sir_age();
    model(
        MixingMatrix::from_array(age, NdArray::new(&[3, 3], k.to_vec()).unwrap(), norm, false)
            .unwrap(),
    )
}

fn param_model(norm: MixingNormalize) -> FlowModel {
    let (_, age, _) = sir_age();
    let node: NodeRef = param("mixing").node().clone();
    model(MixingMatrix::from_expr(age, node, norm, false))
}

fn compile_param(m: &FlowModel) -> CompiledModel {
    let mut opts = CompileOptions::default();
    opts.param_shapes
        .insert(ParamPath::from_name("mixing"), vec![3, 3]);
    m.compile(&opts).unwrap_or_else(|e| panic!("{e}"))
}

fn flat_k(cm: &CompiledModel, k: &[f64]) -> Vec<f64> {
    let mut v: ParamValues = ParamValues::default();
    v.insert(
        ParamPath::from_name("mixing"),
        NdArray::new(&[3, 3], k.to_vec()).unwrap(),
    );
    cm.params().flatten(&v, ExtraParams::Error).unwrap()
}

fn dy_of(cm: &CompiledModel, p: &[f64], y: &[f64]) -> Vec<f64> {
    let prep = cm.prepare_with_y0(p, y).unwrap();
    let mut ws = prep.workspace();
    let mut dy = vec![0.0; cm.n_states()];
    prep.rhs(&mut ws, 1.3, y, &mut dy);
    dy
}

fn state() -> Vec<f64> {
    Rng(0xA11CE).vec(9, 0.5, 2.0)
}

fn check_bitwise(norm: MixingNormalize, what: &str) {
    let y = state();
    let stat = static_model(&K, norm)
        .compile(&CompileOptions::default())
        .unwrap();
    let dy_static = dy_of(&stat, &[], &y);
    let cm = compile_param(&param_model(norm));
    let dy_param = dy_of(&cm, &flat_k(&cm, &K), &y);
    assert!(dy_static.iter().any(|x| *x != 0.0), "{what}: dy is trivial");
    for (i, (a, b)) in dy_param.iter().zip(&dy_static).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{what}: dy[{i}] {a} vs {b}");
    }
    // The parameter is live: another matrix changes dy.
    let mut k2 = K;
    k2[1] += 0.25;
    assert_ne!(
        dy_of(&cm, &flat_k(&cm, &k2), &y),
        dy_param,
        "{what}: param is inert"
    );
}

#[test]
fn param_matrix_equals_static_bitwise_none() {
    check_bitwise(MixingNormalize::None, "none");
}

#[test]
fn param_matrix_equals_static_bitwise_rows() {
    check_bitwise(MixingNormalize::Rows, "rows");
}

/// Gradient of `v . dy` with respect to three matrix entries against central differences.
fn check_entry_gradient(norm: MixingNormalize, what: &str) {
    let cm = compile_param(&param_model(norm));
    let p = flat_k(&cm, &K);
    let y = state();
    let c = Case { cm, p, y, t: 3.7 };
    // The generic checks cover every entry (and y, H) against FD and the dual numbers.
    check_rhs_vjp(&c, what);
    check_run_vjp(&c, what);

    // And explicitly: entries 0, 5 and 7 of the matrix.
    let prep = c.cm.prepare_with_y0(&c.p, &c.y).unwrap();
    let (n, n_h) = (c.cm.n_states(), c.cm.n_h());
    let v = Rng(0xBEEF).vec(n, -1.0, 1.0);
    let mut ws = prep.workspace();
    let (mut y_bar, mut h_bar) = (vec![0.0; n], vec![0.0; n_h]);
    prep.rhs_vjp(&mut ws, c.t, &c.y, &v, &mut y_bar, &mut h_bar);
    let g = prep.run_vjp(&h_bar, &[]);
    let loss = |p: &[f64]| {
        let pr = c.cm.prepare_with_y0(p, &c.y).unwrap();
        dot(&v, &dy_at(&c.cm, c.t, &c.y, pr.h()))
    };
    for i in [0usize, 5, 7] {
        let d = 1e-6 * c.p[i].abs().max(1.0);
        let (mut pp, mut pm) = (c.p.clone(), c.p.clone());
        pp[i] += d;
        pm[i] -= d;
        let fd = (loss(&pp) - loss(&pm)) / (2.0 * d);
        assert!(g[i] != 0.0, "{what}: entry {i} has zero gradient");
        assert!(
            (fd - g[i]).abs() <= 1e-6 * fd.abs().max(g[i].abs()),
            "{what}: entry {i}: FD {fd} vs adjoint {}",
            g[i]
        );
    }
}

#[test]
fn gradient_wrt_matrix_entries_none() {
    check_entry_gradient(MixingNormalize::None, "none");
}

#[test]
fn gradient_wrt_matrix_entries_rows() {
    check_entry_gradient(MixingNormalize::Rows, "rows");
}
