//! Ports of summer4's `tests/test_epi_foi.py` and `tests/test_epi_generalised.py` (card M4):
//! force of infection, mixing matrices, infectiousness weights and the generalised kind.
//!
//! Forward values only. The captured FOI is read from the step workspace after one `eval_step`;
//! the Python tests that solve with `cm.run(..., solver="euler")` use a small Euler loop here.
//!
//! Skipped (no Rust counterpart): `test_string_kind_coerces_to_enum`,
//! `test_reciprocal_check_default_off` and `test_reciprocal_check_under_vmap` (Python API and
//! JAX), `test_generalised_digest_covers_exponent`, `test_trait_map_digests_equal_selector_pairs`
//! (digests), `test_infectiousness_wrong_property_raises`, `test_param_is_field_ref` and
//! `test_infectiousness_rejects_a_bare_pair_and_a_foreign_selector_key` (Python argument
//! coercion). `test_infectiousness_selector_matching_nothing_raises` raises at compile time here
//! (summer4 raises at evaluation).
//!
//! The gradient tests (`test_grad_*`, `test_generalised_gradient_wrt_exponent`,
//! `test_selector_weight_param_is_differentiable`) run `rhs_vjp` and `run_vjp` against central
//! finite differences and the dual-number dot-product identity.
#![allow(clippy::too_many_arguments)]
mod common;

use common::grad::*;
use common::*;
use summer4_expr::foi::{
    FoiKind, ForceOfInfection, InfectiousnessNormalize, MixingMatrix, MixingNormalize,
};
use summer4_expr::registry::{ElementwiseFn, elementwise};
use summer4_expr::{
    ExtraParams, NdArray, NodeRef, ParamPath, ParamValues, Scalar, constant, foi, lookup, param,
    time,
};
use summer4_model::{CompileOptions, CompiledModel, FlowModel, ModelError, TransitionFlow};
use summer4_solve::OdeSystem;
use summer4_taxonomy::{Property, PropertyMap, Selector};

fn c(x: f64) -> NodeRef {
    constant(x).node().clone()
}

fn pn(n: &str) -> NodeRef {
    param(n).node().clone()
}

fn sir_age(ages: &[&str]) -> (Property, Property, PropertyMap) {
    let state = prop("state", &["S", "I", "R"]);
    let age = prop("age", ages);
    let pm = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap();
    (state, age, pm)
}

fn mat(age: &Property, rows: &[f64], norm: MixingNormalize, check: bool) -> MixingMatrix {
    let k = age.n_traits();
    MixingMatrix::from_array(
        age.clone(),
        NdArray::new(&[k, k], rows.to_vec()).unwrap(),
        norm,
        check,
    )
    .unwrap()
}

fn ident(age: &Property) -> MixingMatrix {
    let k = age.n_traits();
    let mut m = vec![0.0; k * k];
    for i in 0..k {
        m[i * k + i] = 1.0;
    }
    mat(age, &m, MixingNormalize::Rows, false)
}

/// A force of infection named `infection` from `infectious`, grouped by `age`.
fn base_foi(
    infectious: Selector,
    age: &Property,
    kind: FoiKind,
    contact: NodeRef,
) -> ForceOfInfection {
    let mut f = ForceOfInfection::new("infection", infectious, kind, contact);
    f.group_by = Some(age.clone());
    f
}

/// `source -> dest` driven by `f`, plus (optionally) `I -> R` at 0.1 (state property only).
fn model(pm: PropertyMap, source: Selector, dest: Selector, f: ForceOfInfection) -> FlowModel {
    let mut m = FlowModel::new(pm);
    m.add_flow(TransitionFlow::new("inf", source, dest, foi(f).unwrap()))
        .unwrap();
    m
}

fn with_recovery(mut m: FlowModel, state: &Property) -> FlowModel {
    m.add_flow(TransitionFlow::new(
        "rec",
        sel(state, "I"),
        sel(state, "R"),
        0.1,
    ))
    .unwrap();
    m
}

fn compile(m: &FlowModel, shapes: &[(&str, Vec<usize>)]) -> CompiledModel {
    let mut opts = CompileOptions::default();
    for (n, s) in shapes {
        opts.param_shapes.insert(ParamPath::from_name(n), s.clone());
    }
    m.compile(&opts).unwrap_or_else(|e| panic!("{e}"))
}

fn flatp(cm: &CompiledModel, scalars: &[(&str, f64)], arrays: &[(&str, NdArray)]) -> Vec<f64> {
    let mut v: ParamValues = values(scalars);
    for (n, a) in arrays {
        v.insert(ParamPath::from_name(n), a.clone());
    }
    cm.params().flatten(&v, ExtraParams::Error).unwrap()
}

/// The captured value `name` at `(t, y)`.
fn cap(cm: &CompiledModel, p: &[f64], t: f64, y: &[f64], name: &str) -> Vec<f64> {
    let prep = cm.prepare_with_y0(p, y).unwrap();
    let mut ws = prep.workspace();
    prep.eval_step(&mut ws, t, y);
    let slot = cm.step_layout().captures[name].1;
    ws.vals[slot.range()].to_vec()
}

/// Explicit Euler with step `dt` for `steps` steps; the final state and the capture `name` at
/// the start of every step.
fn euler(
    cm: &CompiledModel,
    p: &[f64],
    y0: &[f64],
    steps: usize,
    dt: f64,
    name: &str,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let prep = cm.prepare_with_y0(p, y0).unwrap();
    let mut ws = prep.workspace();
    let slot = cm.step_layout().captures[name].1;
    let (mut y, mut dy) = (y0.to_vec(), vec![0.0; y0.len()]);
    let mut caps = Vec::new();
    for k in 0..steps {
        prep.rhs(&mut ws, k as f64 * dt, &y, &mut dy);
        caps.push(ws.vals[slot.range()].to_vec());
        for i in 0..y.len() {
            y[i] += dt * dy[i];
        }
    }
    (y, caps)
}

fn close(a: &[f64], b: &[f64], rtol: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= rtol * y.abs().max(1e-300) + 1e-300 || x == y,
            "{what}[{i}]: {x} vs {y}"
        );
    }
}

// ---- test_epi_foi.py ------------------------------------------------------------------------

const Y6: [f64; 6] = [900.0, 800.0, 50.0, 40.0, 50.0, 60.0];

fn per_age_n(y: &[f64]) -> [f64; 2] {
    [y[0] + y[2] + y[4], y[1] + y[3] + y[5]]
}

#[test]
fn frequency_vs_density_differ_by_denominator() {
    let (state, age, pm) = sir_age(&["young", "old"]);
    let build = |kind: FoiKind| {
        let mut f = base_foi(sel(&state, "I"), &age, kind, pn("contact_rate"));
        f.mixing = Some(ident(&age));
        let m = with_recovery(
            model(pm.clone(), sel(&state, "S"), sel(&state, "I"), f),
            &state,
        );
        compile(&m, &[])
    };
    let y = [100.0, 400.0, 10.0, 40.0, 0.0, 0.0];
    let (cf, cd) = (build(FoiKind::Frequency), build(FoiKind::Density));
    let p = flatp(&cf, &[("contact_rate", 0.5)], &[]);
    let freq = cap(&cf, &p, 0.0, &y, "infection");
    let dens = cap(&cd, &p, 0.0, &y, "infection");
    let n = per_age_n(&y);
    close(
        &[freq[0] * n[0], freq[1] * n[1]],
        &dens,
        1e-14,
        "freq * N = dens",
    );
}

struct DivFn;
impl ElementwiseFn for DivFn {
    fn name(&self) -> &str {
        "test_epi_foi::div"
    }
    fn arity(&self) -> usize {
        2
    }
    fn eval<S: Scalar>(&self, a: &[S]) -> S {
        a[0] / a[1]
    }
}

#[test]
fn custom_kind_reimplements_frequency() {
    let (state, age, pm) = sir_age(&["young", "old"]);
    let build = |kind: FoiKind| {
        let mut f = base_foi(sel(&state, "I"), &age, kind, c(1.0));
        f.mixing = Some(ident(&age));
        compile(
            &model(pm.clone(), sel(&state, "S"), sel(&state, "I"), f),
            &[],
        )
    };
    let y = [100.0, 200.0, 10.0, 20.0, 0.0, 0.0];
    let a = cap(&build(FoiKind::Frequency), &[], 0.0, &y, "infection");
    let b = cap(
        &build(FoiKind::Custom(elementwise(DivFn))),
        &[],
        0.0,
        &y,
        "infection",
    );
    assert_eq!(
        a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}

fn mixing_run(matrix: &[f64], norm: MixingNormalize, y0: &[f64]) -> Vec<Vec<f64>> {
    let (state, age, pm) = sir_age(&["young", "old"]);
    let mut f = base_foi(
        sel(&state, "I"),
        &age,
        FoiKind::Frequency,
        pn("contact_rate"),
    );
    f.mixing = Some(mat(&age, matrix, norm, false));
    let m = with_recovery(model(pm, sel(&state, "S"), sel(&state, "I"), f), &state);
    let cm = compile(&m, &[]);
    let p = flatp(&cm, &[("contact_rate", 0.4)], &[]);
    euler(&cm, &p, y0, 300, 0.1, "infection").1
}

#[test]
fn homogeneous_lambda_identical_across_ages() {
    let caps = mixing_run(
        &[0.5; 4],
        MixingNormalize::None,
        &[900.0, 800.0, 50.0, 40.0, 0.0, 0.0],
    );
    let worst = caps.iter().map(|v| (v[0] - v[1]).abs()).fold(0.0, f64::max);
    assert_eq!(worst, 0.0);
    assert!(caps.iter().all(|v| v[0] > 0.0));
}

#[test]
fn assortative_lambda_differs_across_ages() {
    let caps = mixing_run(
        &[0.9, 0.1, 0.1, 0.9],
        MixingNormalize::Rows,
        &[900.0, 800.0, 80.0, 10.0, 0.0, 0.0],
    );
    let worst = caps.iter().map(|v| (v[0] - v[1]).abs()).fold(0.0, f64::max);
    assert!(worst > 0.0);
}

#[test]
fn nonsquare_matrix_raises_naming_sizes() {
    let age = prop("age", &["young", "old"]);
    let err = MixingMatrix::from_array(
        age,
        NdArray::new(&[2, 3], vec![1.0; 6]).unwrap(),
        MixingNormalize::Rows,
        false,
    )
    .unwrap_err()
    .to_string();
    assert_eq!(
        err,
        "MixingMatrix for 'age' expects shape (2, 2), got (2, 3)."
    );
}

#[test]
fn reciprocal_check_is_a_host_method() {
    let (state, age, pm) = sir_age(&["young", "old"]);
    let build = |k: &[f64]| {
        let mut f = base_foi(sel(&state, "I"), &age, FoiKind::Frequency, c(0.4));
        f.mixing = Some(mat(&age, k, MixingNormalize::None, true));
        compile(
            &model(pm.clone(), sel(&state, "S"), sel(&state, "I"), f),
            &[],
        )
    };
    // Equal populations: N = [110, 110].
    let y = [100.0, 100.0, 10.0, 10.0, 0.0, 0.0];
    let ok = build(&[0.5, 0.5, 0.5, 0.5]);
    ok.check_reciprocity(&[], 0.0, &y).unwrap();
    let bad = build(&[0.5, 0.25, 0.75, 0.5]);
    let err = bad.check_reciprocity(&[], 0.0, &y).unwrap_err();
    assert_eq!(
        err.to_string(),
        "MixingMatrix for 'age' is not reciprocal: max |K_ab N_a - K_ba N_b| = 55.0."
    );
    assert!(matches!(err, ModelError::NotReciprocal { .. }));
    // A model without a checked matrix always passes, and solving never raises.
    let prep = bad.prepare_with_y0(&[], &y).unwrap();
    let mut ws = prep.workspace();
    let mut dy = vec![0.0; 6];
    prep.rhs(&mut ws, 0.0, &y, &mut dy);
    assert!(dy.iter().all(|x| x.is_finite()));
}

#[test]
fn foi_matches_the_hand_formula() {
    let (state, age, pm) = sir_age(&["young", "old"]);
    let mut f = base_foi(
        sel(&state, "I"),
        &age,
        FoiKind::Frequency,
        pn("contact_rate"),
    );
    f.mixing = Some(mat(
        &age,
        &[0.7, 0.3, 0.3, 0.7],
        MixingNormalize::None,
        false,
    ));
    let m = with_recovery(model(pm, sel(&state, "S"), sel(&state, "I"), f), &state);
    let cm = compile(&m, &[]);
    let p = flatp(&cm, &[("contact_rate", 0.35)], &[]);
    let y = Y6;
    let prep = cm.prepare_with_y0(&p, &y).unwrap();
    let mut ws = prep.workspace();
    let mut dy = vec![0.0; 6];
    prep.rhs(&mut ws, 0.0, &y, &mut dy);
    let n = per_age_n(&y);
    let s = [y[2] / n[0], y[3] / n[1]];
    let lam = [
        0.35 * (0.7 * s[0] + 0.3 * s[1]),
        0.35 * (0.3 * s[0] + 0.7 * s[1]),
    ];
    let inf = [lam[0] * y[0], lam[1] * y[1]];
    let want = [
        -inf[0],
        -inf[1],
        inf[0] - 0.1 * y[2],
        inf[1] - 0.1 * y[3],
        0.1 * y[2],
        0.1 * y[3],
    ];
    close(&dy, &want, 1e-12, "dy");
}

/// An age-stratified SIR whose infection FOI carries `weights` (by age trait) and `normalize`.
fn weighted(
    weights: &[(&str, NodeRef)],
    normalize: Option<InfectiousnessNormalize>,
    contact: NodeRef,
) -> CompiledModel {
    let (state, age, pm) = sir_age(&["young", "old"]);
    let mut f = base_foi(sel(&state, "I"), &age, FoiKind::Frequency, contact);
    f.mixing = Some(ident(&age));
    f.infectiousness = weights
        .iter()
        .map(|(t, v)| (sel(&age, t), v.clone()))
        .collect();
    f.normalize = normalize;
    let m = with_recovery(model(pm, sel(&state, "S"), sel(&state, "I"), f), &state);
    compile(&m, &[])
}

#[test]
fn infectiousness_normalize_population_is_scale_invariant() {
    let run = |w: [f64; 2], norm| {
        let cm = weighted(&[("young", c(w[0])), ("old", c(w[1]))], norm, c(0.4));
        euler(&cm, &[], &Y6, 200, 0.1, "infection").0
    };
    let pop = Some(InfectiousnessNormalize::Population);
    let (r1, r2) = (run([0.7, 1.4], pop), run([1.4, 2.8], pop));
    for (a, b) in r1.iter().zip(&r2) {
        assert!((a - b).abs() <= 1e-10, "{a} vs {b}");
    }
    let (r3, r4) = (run([0.7, 1.4], None), run([1.4, 2.8], None));
    assert!(r3.iter().zip(&r4).any(|(a, b)| (a - b).abs() > 1e-6));
}

#[test]
fn infectiousness_param_matches_literal() {
    let y = [900.0, 800.0, 50.0, 40.0, 0.0, 0.0];
    let literal = weighted(&[("young", c(0.7)), ("old", c(1.4))], None, c(0.4));
    let via_param = weighted(
        &[("young", pn("nu_young")), ("old", pn("nu_old"))],
        None,
        c(0.4),
    );
    let want = cap(&literal, &[], 0.0, &y, "infection");
    // Layout order: nu_old, nu_young.
    let p = flatp(&via_param, &[("nu_young", 0.7), ("nu_old", 1.4)], &[]);
    let got = cap(&via_param, &p, 0.0, &y, "infection");
    close(&got, &want, 1e-14, "param vs literal");
}

#[test]
fn infectiousness_param_omitted_trait_defaults_to_one() {
    let y = [900.0, 800.0, 50.0, 40.0, 0.0, 0.0];
    let parameterised = weighted(&[("young", pn("nu_young"))], None, c(0.4));
    let literal = weighted(&[("young", c(0.7))], None, c(0.4));
    let p = flatp(&parameterised, &[("nu_young", 0.7)], &[]);
    close(
        &cap(&parameterised, &p, 0.0, &y, "infection"),
        &cap(&literal, &[], 0.0, &y, "infection"),
        1e-14,
        "omitted trait",
    );
}

#[test]
fn infectiousness_params_scale_invariant_under_population_norm() {
    let cm = weighted(
        &[("young", pn("nu_young")), ("old", pn("nu_old"))],
        Some(InfectiousnessNormalize::Population),
        c(0.4),
    );
    let run = |a: f64, b: f64| {
        let p = flatp(&cm, &[("nu_young", a), ("nu_old", b)], &[]);
        euler(&cm, &p, &Y6, 200, 0.1, "infection").0
    };
    let (r1, r2) = (run(0.7, 1.4), run(1.4, 2.8));
    for (a, b) in r1.iter().zip(&r2) {
        assert!((a - b).abs() <= 1e-10, "{a} vs {b}");
    }
}

#[test]
fn grad_infectiousness_param_is_finite_and_correct() {
    let cm = weighted(
        &[("young", pn("nu_young")), ("old", pn("nu_old"))],
        None,
        c(0.4),
    );
    let base = [("nu_old", 1.4)];
    let at = |nu: f64| {
        let p = flatp(&cm, &[base[0], ("nu_young", nu)], &[]);
        cap(&cm, &p, 0.0, &Y6, "infection")
    };
    let (lo, hi) = (at(0.7), at(1.4));
    assert!((hi[0] - 2.0 * lo[0]).abs() <= 1e-14 * hi[0].abs());
    assert_eq!(hi[1], lo[1]);
    // Gradient of sum(dy^2) in nu_young is finite and nonzero; the tape reverse mode agrees with
    // finite differences and the dual-number identity.
    let m = {
        let (state, age, pm) = sir_age(&["young", "old"]);
        let mut f = base_foi(sel(&state, "I"), &age, FoiKind::Frequency, c(0.4));
        f.mixing = Some(ident(&age));
        f.infectiousness = vec![
            (sel(&age, "young"), pn("nu_young")),
            (sel(&age, "old"), pn("nu_old")),
        ];
        with_recovery(model(pm, sel(&state, "S"), sel(&state, "I"), f), &state)
    };
    let cs = case(&m, &[("nu_young", 0.7), ("nu_old", 1.4)], 31);
    check_rhs_vjp(&cs, "weights");
    check_run_vjp(&cs, "weights");
    let loss = |nu: f64| {
        let p = flatp(&cm, &[("nu_old", 1.4), ("nu_young", nu)], &[]);
        let prep = cm.prepare_with_y0(&p, &Y6).unwrap();
        let mut ws = prep.workspace();
        let mut dy = vec![0.0; 6];
        prep.rhs(&mut ws, 0.0, &Y6, &mut dy);
        dy.iter().map(|x| x * x).sum::<f64>()
    };
    let fd = (loss(0.7 + 1e-6) - loss(0.7 - 1e-6)) / 2e-6;
    assert!(fd.is_finite() && fd != 0.0);
}

#[test]
fn mixing_matrix_param_swaps_without_recompile() {
    let (state, age, pm) = sir_age(&["young", "old"]);
    let mut f = base_foi(sel(&state, "I"), &age, FoiKind::Frequency, c(0.4));
    f.mixing = Some(MixingMatrix::from_expr(
        age.clone(),
        pn("K"),
        MixingNormalize::None,
        false,
    ));
    let cm = compile(
        &model(pm, sel(&state, "S"), sel(&state, "I"), f),
        &[("K", vec![2, 2])],
    );
    let y = [900.0, 800.0, 80.0, 10.0, 0.0, 0.0];
    let k = |m: [f64; 4]| NdArray::new(&[2, 2], m.to_vec()).unwrap();
    let hom = cap(
        &cm,
        &flatp(&cm, &[], &[("K", k([0.5; 4]))]),
        0.0,
        &y,
        "infection",
    );
    let ass = cap(
        &cm,
        &flatp(&cm, &[], &[("K", k([0.9, 0.1, 0.1, 0.9]))]),
        0.0,
        &y,
        "infection",
    );
    assert_eq!(hom[0], hom[1]);
    assert!((ass[0] - ass[1]).abs() > 0.0);
}

// ---- test_epi_generalised.py ----------------------------------------------------------------

fn gen_model(
    kind: FoiKind,
    exponent: Option<NodeRef>,
    mixing: &[f64],
    contact: NodeRef,
) -> CompiledModel {
    let (state, age, pm) = sir_age(&["young", "old", "elder"]);
    let mut f = base_foi(sel(&state, "I"), &age, kind, contact);
    f.exponent = exponent;
    f.mixing = Some(mat(&age, mixing, MixingNormalize::None, false));
    compile(&model(pm, sel(&state, "S"), sel(&state, "I"), f), &[])
}

const EYE3: [f64; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
const Y9: [f64; 9] = [100.0, 200.0, 50.0, 10.0, 20.0, 5.0, 0.0, 0.0, 0.0];
const MIX3: [f64; 9] = [0.7, 0.2, 0.1, 0.1, 0.6, 0.3, 0.2, 0.3, 0.5];

#[test]
fn generalised_requires_exponent_and_rejects_it_elsewhere() {
    let (state, age, _) = sir_age(&["young", "old"]);
    let f = base_foi(sel(&state, "I"), &age, FoiKind::Generalised, c(1.0));
    let err = foi(f).unwrap_err().to_string();
    assert!(
        err.contains("kind=FOIKind.GENERALISED requires exponent"),
        "{err}"
    );
    let mut f = base_foi(sel(&state, "I"), &age, FoiKind::Frequency, c(1.0));
    f.exponent = Some(c(1.0));
    let err = foi(f).unwrap_err().to_string();
    assert!(
        err.contains("exponent= is only valid with kind=FOIKind.GENERALISED"),
        "{err}"
    );
    let mut f = base_foi(
        sel(&state, "I"),
        &age,
        FoiKind::Custom(elementwise(DivFn)),
        c(1.0),
    );
    f.exponent = Some(c(1.0));
    assert!(foi(f).is_err());
}

#[test]
fn frequency_is_bit_identical_to_generalised_exponent_one() {
    let freq = gen_model(FoiKind::Frequency, None, &EYE3, pn("contact_rate"));
    let gen_ = gen_model(
        FoiKind::Generalised,
        Some(c(1.0)),
        &EYE3,
        pn("contact_rate"),
    );
    let p = flatp(&freq, &[("contact_rate", 0.4)], &[]);
    let a = cap(&freq, &p, 0.0, &Y9, "infection");
    let b = cap(&gen_, &p, 0.0, &Y9, "infection");
    assert_eq!(
        a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn density_is_bit_identical_to_generalised_exponent_zero() {
    let dens = gen_model(FoiKind::Density, None, &EYE3, pn("contact_rate"));
    let gen_ = gen_model(
        FoiKind::Generalised,
        Some(c(0.0)),
        &EYE3,
        pn("contact_rate"),
    );
    let p = flatp(&dens, &[("contact_rate", 0.4)], &[]);
    let a = cap(&dens, &p, 0.0, &Y9, "infection");
    let b = cap(&gen_, &p, 0.0, &Y9, "infection");
    assert_eq!(
        a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn generalised_matches_hand_formula_with_mixing() {
    let (contact, exp) = (0.35, 0.6);
    let y = [900.0, 800.0, 700.0, 30.0, 20.0, 10.0, 0.0, 0.0, 0.0];
    let cm = gen_model(
        FoiKind::Generalised,
        Some(pn("infection_pop_scale")),
        &MIX3,
        pn("contact_rate"),
    );
    let p = flatp(
        &cm,
        &[("contact_rate", contact), ("infection_pop_scale", exp)],
        &[],
    );
    let got = cap(&cm, &p, 0.0, &y, "infection");
    let shed: Vec<f64> = (0..3)
        .map(|a| y[3 + a] / (y[a] + y[3 + a] + y[6 + a]).powf(exp))
        .collect();
    let want: Vec<f64> = (0..3)
        .map(|a| contact * (0..3).map(|b| MIX3[a * 3 + b] * shed[b]).sum::<f64>())
        .collect();
    close(&got, &want, 1e-12, "generalised");
}

#[test]
fn generalised_gradient_wrt_exponent() {
    let (state, age, pm) = sir_age(&["young", "old", "elder"]);
    let mut f = base_foi(sel(&state, "I"), &age, FoiKind::Generalised, c(0.4));
    f.exponent = Some(pn("infection_pop_scale"));
    f.mixing = Some(mat(
        &age,
        &[0.5, 0.3, 0.2, 0.2, 0.5, 0.3, 0.25, 0.25, 0.5],
        MixingNormalize::None,
        false,
    ));
    let m = model(pm, sel(&state, "S"), sel(&state, "I"), f);
    let cs = case(&m, &[("infection_pop_scale", 0.7)], 33);
    check_rhs_vjp(&cs, "exponent");
    check_run_vjp(&cs, "exponent");
}

/// `weights` by age trait or as selector pairs.
fn weighted3(
    pm: &PropertyMap,
    state: &Property,
    age: &Property,
    kind: FoiKind,
    exponent: Option<NodeRef>,
    pairs: Vec<(Selector, NodeRef)>,
    norm: Option<InfectiousnessNormalize>,
    mixing: Option<&[f64]>,
    contact: f64,
    dest: &str,
    infectious: Selector,
) -> CompiledModel {
    let mut f = base_foi(infectious, age, kind, c(contact));
    f.exponent = exponent;
    f.mixing = mixing.map(|m| mat(age, m, MixingNormalize::None, false));
    f.infectiousness = pairs;
    f.normalize = norm;
    compile(
        &model(pm.clone(), sel(state, "S"), sel(state, dest), f),
        &[],
    )
}

#[test]
fn generalised_matches_hand_formula_with_weights() {
    let (state, age, pm) = sir_age(&["young", "old", "elder"]);
    let (contact, exp) = (0.35, 0.6);
    let y = [900.0, 800.0, 700.0, 30.0, 20.0, 10.0, 0.0, 0.0, 0.0];
    let w = [0.5, 2.0, 1.0];
    let pairs: Vec<(Selector, NodeRef)> = ["young", "old", "elder"]
        .iter()
        .zip(w)
        .map(|(t, v)| (sel(&age, t), c(v)))
        .collect();
    let cm = weighted3(
        &pm,
        &state,
        &age,
        FoiKind::Generalised,
        Some(c(exp)),
        pairs,
        None,
        Some(&MIX3),
        contact,
        "I",
        sel(&state, "I"),
    );
    let got = cap(&cm, &[], 0.0, &y, "infection");
    let shed: Vec<f64> = (0..3)
        .map(|a| w[a] * y[3 + a] / (y[a] + y[3 + a] + y[6 + a]).powf(exp))
        .collect();
    let want: Vec<f64> = (0..3)
        .map(|a| contact * (0..3).map(|b| MIX3[a * 3 + b] * shed[b]).sum::<f64>())
        .collect();
    close(&got, &want, 1e-12, "weights");
}

#[test]
fn mixing_over_age_while_reachability_is_present() {
    let state = prop("state", &["S", "I"]);
    let age = prop("age", &["child", "adult"]);
    let reach = prop("reach", &["local", "remote"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap()
        .stratify(&reach, None)
        .unwrap();
    let mut y = vec![0.0; pm.size()];
    let mut set = |s: &str, a: &str, r: &str, v: f64| {
        let rows = pm
            .select(&(sel(&state, s) & sel(&age, a) & sel(&reach, r)))
            .unwrap();
        y[rows[0] as usize] = v;
    };
    set("S", "child", "local", 80.0);
    set("S", "child", "remote", 20.0);
    set("S", "adult", "local", 50.0);
    set("S", "adult", "remote", 50.0);
    set("I", "child", "local", 4.0);
    set("I", "child", "remote", 6.0);
    set("I", "adult", "local", 1.0);
    set("I", "adult", "remote", 3.0);
    let m = [0.6, 0.4, 0.2, 0.8];
    let cm = weighted3(
        &pm,
        &state,
        &age,
        FoiKind::Frequency,
        None,
        vec![],
        None,
        Some(&m),
        0.3,
        "I",
        sel(&state, "I"),
    );
    let got = cap(&cm, &[], 0.0, &y, "infection");
    let (inf, pop) = ([10.0, 4.0], [110.0, 104.0]);
    let want: Vec<f64> = (0..2)
        .map(|a| 0.3 * (0..2).map(|b| m[a * 2 + b] * inf[b] / pop[b]).sum::<f64>())
        .collect();
    close(&got, &want, 1e-12, "reachability");
}

/// Subclinical and clinical infectious; age 0 and 15.
fn tb_weights_state() -> (Property, Property, PropertyMap, Vec<f64>) {
    let state = prop("state", &["S", "sub", "clin"]);
    let age = prop("age", &["0", "15"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap();
    // Order S-0, S-15, sub-0, sub-15, clin-0, clin-15.
    let y = vec![100.0, 200.0, 10.0, 20.0, 8.0, 40.0];
    (state, age, pm, y)
}

#[test]
fn compartment_by_age_infectiousness_zeros_children() {
    let (state, age, pm, y) = tb_weights_state();
    let (contact, exp) = (0.25, 0.5);
    let pairs = vec![(sel(&state, "sub"), c(0.4)), (sel(&age, "0"), c(0.0))];
    let infectious = sel(&state, "sub") | sel(&state, "clin");
    let cm = weighted3(
        &pm,
        &state,
        &age,
        FoiKind::Generalised,
        Some(c(exp)),
        pairs,
        None,
        None,
        contact,
        "sub",
        infectious.clone(),
    );
    let got = cap(&cm, &[], 0.0, &y, "infection");
    let want = [0.0, contact * 48.0 / 260.0_f64.powf(exp)];
    close(&got, &want, 1e-12, "zeros children");
    assert_eq!(got[0], 0.0);
    let plain = weighted3(
        &pm,
        &state,
        &age,
        FoiKind::Generalised,
        Some(c(exp)),
        vec![],
        None,
        None,
        contact,
        "sub",
        infectious,
    );
    let plain = cap(&plain, &[], 0.0, &y, "infection");
    assert!(plain[0] > 0.0 && got[1] < plain[1]);
}

#[test]
fn normalize_population_and_mean_on_compartment_weights() {
    let (state, age, pm, y) = tb_weights_state();
    let contact = 0.2;
    let n = [118.0, 260.0];
    let mean_pop = 248.0 / 378.0;
    let expect_pop: Vec<f64> = (0..2)
        .map(|a| contact * ([0.0, 48.0][a] / mean_pop) / n[a])
        .collect();
    let expect_mean: Vec<f64> = (0..2)
        .map(|a| contact * ([0.0, 48.0][a] / 0.4) / n[a])
        .collect();
    for (norm, want) in [
        (InfectiousnessNormalize::Population, expect_pop),
        (InfectiousnessNormalize::Mean, expect_mean),
    ] {
        let pairs = vec![(sel(&state, "sub"), c(0.4)), (sel(&age, "0"), c(0.0))];
        let cm = weighted3(
            &pm,
            &state,
            &age,
            FoiKind::Frequency,
            None,
            pairs,
            Some(norm),
            None,
            contact,
            "sub",
            sel(&state, "sub") | sel(&state, "clin"),
        );
        close(
            &cap(&cm, &[], 0.0, &y, "infection"),
            &want,
            1e-12,
            &format!("{norm:?}"),
        );
    }
}

#[test]
fn lookup_mixing_changes_force_over_time() {
    let (state, age, pm) = sir_age(&["young", "old", "elder"]);
    let mut y = vec![0.0; 9];
    y[..3].copy_from_slice(&[100.0, 80.0, 60.0]);
    y[3..6].copy_from_slice(&[10.0, 20.0, 30.0]);
    let mut f = base_foi(sel(&state, "I"), &age, FoiKind::Frequency, c(0.4));
    let table = lookup(param("mixing"), time().floor(), true).unwrap();
    f.mixing = Some(MixingMatrix::from_expr(
        age.clone(),
        table.node().clone(),
        MixingNormalize::None,
        false,
    ));
    f.infectiousness = vec![(sel(&age, "young"), c(0.5))];
    let cm = compile(
        &model(pm, sel(&state, "S"), sel(&state, "I"), f),
        &[("mixing", vec![2, 3, 3])],
    );
    let mut stack = EYE3.to_vec();
    stack.extend([0.2, 0.5, 0.3, 0.1, 0.2, 0.7, 0.4, 0.4, 0.2]);
    let p = flatp(
        &cm,
        &[],
        &[("mixing", NdArray::new(&[2, 3, 3], stack).unwrap())],
    );
    let at0 = cap(&cm, &p, 0.0, &y, "infection");
    let at1 = cap(&cm, &p, 1.0, &y, "infection");
    let at_half = cap(&cm, &p, 0.5, &y, "infection");
    assert_ne!(at0, at1);
    assert_eq!(at0, at_half);
    // At t = 0 the matrix is the identity: lambda_a = 0.4 * w_a I_a / N_a.
    let n = [110.0, 100.0, 90.0];
    let want = [
        0.4 * 0.5 * 10.0 / n[0],
        0.4 * 20.0 / n[1],
        0.4 * 30.0 / n[2],
    ];
    close(&at0, &want, 1e-12, "identity at t=0");
}

#[test]
fn selector_weight_param_is_differentiable() {
    let (state, age, pm, y) = tb_weights_state();
    let mut f = base_foi(
        sel(&state, "sub") | sel(&state, "clin"),
        &age,
        FoiKind::Density,
        c(1.0),
    );
    f.infectiousness = vec![
        (sel(&state, "sub"), pn("rel_sub")),
        (sel(&age, "0"), c(0.0)),
    ];
    let m = model(pm, sel(&state, "S"), sel(&state, "sub"), f);
    let mut cs = case(&m, &[("rel_sub", 0.4)], 35);
    cs.y = y.clone();
    check_rhs_vjp(&cs, "rel_sub");
    check_run_vjp(&cs, "rel_sub");
    let loss = |r: f64| {
        let p = flatp(&cs.cm, &[("rel_sub", r)], &[]);
        cap(&cs.cm, &p, 0.0, &y, "infection")
            .iter()
            .map(|x| x * x)
            .sum::<f64>()
    };
    let fd = (loss(0.4 + 1e-6) - loss(0.4 - 1e-6)) / 2e-6;
    assert!(fd.is_finite() && fd != 0.0);
}

#[test]
fn infectiousness_selector_matching_nothing_raises_at_compile() {
    let (state, age, pm) = sir_age(&["young", "old"]);
    let mut f = base_foi(sel(&state, "I"), &age, FoiKind::Frequency, c(1.0));
    let nothing = sel(&state, "S") & sel(&state, "I");
    let repr = nothing.py_repr();
    f.infectiousness = vec![(nothing, c(0.2))];
    let err = model(pm, sel(&state, "S"), sel(&state, "I"), f)
        .compile(&CompileOptions::default())
        .unwrap_err();
    assert_eq!(
        err.to_string(),
        format!("infectiousness selector {repr} matches no compartment on this map.")
    );
}
