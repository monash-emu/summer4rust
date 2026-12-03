//! Ports of summer4's `tests/test_time_varying.py` and `tests/test_table_interp.py` (card M4):
//! `Time`, `Interp` (linear, step, sigmoidal), `GaussianPulse`, `TableInterp` and `Lookup`, plus
//! the card's Hermite model-level test (card H1's nodes lowered).
//!
//! Forward values; the gradient tests use `rhs_vjp` and `run_vjp` against central finite
//! differences and the dual-number dot-product identity.
//!
//! Skipped: `test_time_equality_and_hash`, `test_time_jit_cache_hit_across_rebuilds`,
//! `test_time_jaxpr_independent_of_save_count`, `test_interp_digest_covers_breakpoints`,
//! `test_interp_jaxpr_independent_of_breakpoints_times_trajectory`,
//! `test_parametric_breakpoint_digest_and_equality`, `test_table_digest_covers_values`,
//! `test_lookup_paths_refs_and_bytes`, `test_table_jaxpr_independent_of_knots_and_columns`,
//! `test_jit_*` (digests, jaxprs, jit); `test_data_*`, `test_table_from_frame_*` (Python `Data`
//! and pandas); `test_time_ramp_matches_analytic` runs here with a hand-written RK4 loop instead
//! of the solver (card M5).
mod common;

use common::grad::*;
use common::*;
use summer4_expr::hermite::{Hermite, rules};
use summer4_expr::ops::{log, maximum};
use summer4_expr::registry::{ElementwiseFn, elementwise};
use summer4_expr::{
    Expr, ExtraParams, InterpKind, NdArray, ParamPath, ParamValues, Scalar, Step, constant,
    gaussian_pulse, linear, lookup, param, sigmoidal, step, table_interp, time,
};
use summer4_model::{Adjustment, CompileOptions, CompiledModel, EntryFlow, ExitFlow, FlowModel};
use summer4_solve::{OdeSystem, OdeVjp};
use summer4_taxonomy::PropertyMap;

fn k(x: f64) -> Expr<summer4_expr::Run> {
    constant(x)
}

fn one_state() -> (summer4_taxonomy::Property, PropertyMap) {
    let state = prop("state", &["Y"]);
    let pm = PropertyMap::from_property(&state);
    (state, pm)
}

fn compile(m: &FlowModel, shapes: &[(&str, Vec<usize>)]) -> CompiledModel {
    let mut opts = CompileOptions::default();
    for (n, s) in shapes {
        opts.param_shapes.insert(ParamPath::from_name(n), s.clone());
    }
    m.compile(&opts).unwrap_or_else(|e| panic!("{e}"))
}

/// `dy` at `(t, y)`.
fn dy_of(cm: &CompiledModel, p: &[f64], t: f64, y: &[f64]) -> Vec<f64> {
    let prep = cm.prepare_with_y0(p, y).unwrap();
    let mut ws = prep.workspace();
    let mut dy = vec![0.0; y.len()];
    prep.rhs(&mut ws, t, y, &mut dy);
    dy
}

/// A rate expression as an absolute entry flow into one compartment, read at time `t`.
fn rate_at(expr: Expr<Step>, scalars: &[(&str, f64)], t: f64) -> f64 {
    let (state, pm) = one_state();
    let mut m = FlowModel::new(pm);
    m.add_flow(EntryFlow::new("in", sel(&state, "Y"), expr))
        .unwrap();
    let cm = compile(&m, &[]);
    let p = flat(&cm, &values(scalars));
    dy_of(&cm, &p, t, &[1.0])[0]
}

fn near(a: f64, b: f64, rtol: f64, atol: f64) {
    assert!((a - b).abs() <= atol + rtol * b.abs(), "{a} vs {b}");
}

// ---- time ---------------------------------------------------------------------------------

struct MulFn;
impl ElementwiseFn for MulFn {
    fn name(&self) -> &str {
        "test_time_varying::scale_by_t"
    }
    fn arity(&self) -> usize {
        2
    }
    fn eval<S: Scalar>(&self, a: &[S]) -> S {
        a[0] * a[1]
    }
}

#[test]
fn time_inside_transform_and_multiply() {
    let (state, pm) = one_state();
    let mut m = FlowModel::new(pm.clone());
    let mut out = ExitFlow::new("out", sel(&state, "Y"), 0.1);
    out.adjust = vec![Adjustment::transform(elementwise(MulFn), vec![time()])];
    m.add_flow(out).unwrap();
    let cm = compile(&m, &[]);
    // rate = 0.1 * t = 0.2, so dy = -0.2.
    near(dy_of(&cm, &[], 2.0, &[1.0])[0], -0.2, 1e-12, 0.0);

    let mut m2 = FlowModel::new(pm);
    let mut out = ExitFlow::new("out", sel(&state, "Y"), 0.1);
    out.adjust = vec![Adjustment::multiply(time())];
    m2.add_flow(out).unwrap();
    near(
        dy_of(&compile(&m2, &[]), &[], 3.0, &[1.0])[0],
        -0.3,
        1e-12,
        0.0,
    );
}

#[test]
fn time_ramp_matches_analytic() {
    // Exit rate 0.1 t integrates to y(t) = y0 exp(-0.05 t^2); RK4 with dt = 0.01.
    let (state, pm) = one_state();
    let mut m = FlowModel::new(pm);
    m.add_flow(ExitFlow::new("out", sel(&state, "Y"), time() * 0.1))
        .unwrap();
    let cm = compile(&m, &[]);
    let f = |t: f64, y: f64| dy_of(&cm, &[], t, &[y])[0];
    let (mut y, dt) = (1.0, 0.01);
    for i in 0..500 {
        let t = i as f64 * dt;
        let k1 = f(t, y);
        let k2 = f(t + dt / 2.0, y + dt / 2.0 * k1);
        let k3 = f(t + dt / 2.0, y + dt / 2.0 * k2);
        let k4 = f(t + dt, y + dt * k3);
        y += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    near(y, (-0.05_f64 * 25.0).exp(), 1e-6, 0.0);
}

// ---- Interp -------------------------------------------------------------------------------

fn ks(xs: &[f64]) -> Vec<Expr<summer4_expr::Run>> {
    xs.iter().map(|&x| k(x)).collect()
}

#[test]
fn linear_matches_knots_and_midpoints() {
    let e = || linear(time(), ks(&[0.0, 2.0, 4.0]), ks(&[1.0, 3.0, 5.0])).unwrap();
    for (t, want) in [
        (0.0, 1.0),
        (2.0, 3.0),
        (4.0, 5.0),
        (1.0, 2.0),
        (3.0, 4.0),
        (-1.0, 1.0),
        (10.0, 5.0),
    ] {
        near(rate_at(e(), &[], t), want, 1e-14, 0.0);
    }
}

#[test]
fn step_is_right_continuous_at_a_breakpoint() {
    let e = || step(time(), ks(&[1.0, 3.0]), ks(&[10.0, 20.0, 30.0])).unwrap();
    for (t, want) in [
        (0.5, 10.0),
        (1.0, 20.0),
        (2.0, 20.0),
        (3.0, 30.0),
        (4.0, 30.0),
    ] {
        assert_eq!(rate_at(e(), &[], t), want, "t = {t}");
    }
}

#[test]
fn sigmoidal_at_knots_and_linear_sharpness() {
    let e = || sigmoidal(time(), ks(&[0.0, 1.0]), ks(&[0.0, 1.0]), 1.0).unwrap();
    near(rate_at(e(), &[], 0.0), 0.0, 0.0, 1e-6);
    near(rate_at(e(), &[], 1.0), 1.0, 0.0, 1e-6);
    near(rate_at(e(), &[], 0.5), 0.5, 0.0, 1e-5);
}

#[test]
fn gaussian_pulse_peak_and_width_param() {
    let lit = || gaussian_pulse(time(), k(10.0), k(2.0), k(5.0));
    assert_eq!(rate_at(lit(), &[], 10.0), 5.0);
    let half = 5.0 * (-0.5_f64 * ((12.0 - 10.0) / 2.0_f64).powi(2)).exp();
    near(rate_at(lit(), &[], 12.0), half, 1e-14, 0.0);
    let via = || gaussian_pulse(time(), k(10.0), param("width"), k(5.0));
    for t in [8.0, 10.0, 12.0] {
        near(
            rate_at(via(), &[("width", 2.0)], t),
            rate_at(lit(), &[], t),
            1e-14,
            0.0,
        );
    }
    // A wider pulse decays less far from the centre.
    let narrow = rate_at(via(), &[("width", 2.0)], 12.0);
    let wide = rate_at(via(), &[("width", 4.0)], 12.0);
    assert!(wide > narrow);
}

#[test]
fn parametric_breakpoints() {
    let e = || linear(time(), vec![param("t0"), param("t1")], ks(&[0.0, 1.0])).unwrap();
    let ps = [("t0", 0.0), ("t1", 2.0)];
    near(rate_at(e(), &ps, 0.0), 0.0, 0.0, 1e-15);
    near(rate_at(e(), &ps, 1.0), 0.5, 1e-14, 0.0);
    near(rate_at(e(), &ps, 2.0), 1.0, 1e-14, 0.0);

    // Mixed constant and parametric breakpoints.
    let mixed = || {
        linear(
            time(),
            vec![k(0.0), param("t1"), k(4.0)],
            ks(&[1.0, 3.0, 5.0]),
        )
        .unwrap()
    };
    near(rate_at(mixed(), &[("t1", 2.0)], 1.0), 2.0, 1e-14, 0.0);
    near(rate_at(mixed(), &[("t1", 2.0)], 3.0), 4.0, 1e-14, 0.0);

    // A step at a parametric breakpoint.
    let st = || step(time(), vec![param("t_cut")], ks(&[0.0, 1.0])).unwrap();
    assert_eq!(rate_at(st(), &[("t_cut", 5.0)], 4.0), 0.0);
    assert_eq!(rate_at(st(), &[("t_cut", 5.0)], 5.0), 1.0);
}

#[test]
fn all_const_breakpoints_must_increase() {
    let err = linear(time(), ks(&[0.0, 1.0, 1.0]), ks(&[0.0, 1.0, 2.0])).unwrap_err();
    assert!(err.to_string().contains("strictly increasing"), "{err}");
    let err = step(time(), ks(&[2.0, 1.0]), ks(&[0.0, 1.0, 2.0])).unwrap_err();
    assert!(err.to_string().contains("strictly increasing"), "{err}");
    // Parametric breakpoints skip the host-side order check.
    assert!(linear(time(), vec![param("t0"), param("t1")], ks(&[0.0, 1.0])).is_ok());
}

/// `rate` as an entry flow into one compartment: a model for the gradient checks.
fn entry_model(rate: Expr<Step>) -> FlowModel {
    let (state, pm) = one_state();
    let mut m = FlowModel::new(pm);
    m.add_flow(EntryFlow::new("in", sel(&state, "Y"), rate))
        .unwrap();
    m
}

#[test]
fn interp_with_parametric_knots_is_differentiable() {
    // Knot value, knot position, sigmoidal and step knots all calibrate.
    let lin = linear(time(), ks(&[0.0, 1.0]), vec![param("lo"), param("hi")]).unwrap();
    let mut c = case(&entry_model(lin), &[("lo", 0.0), ("hi", 2.0)], 41);
    c.t = 0.4;
    check_rhs_vjp(&c, "linear value knots");
    check_run_vjp(&c, "linear value knots");

    let pos = linear(
        time(),
        vec![k(0.0), param("t_mid"), k(2.0)],
        ks(&[0.0, 1.0, 0.0]),
    )
    .unwrap();
    let mut c = case(&entry_model(pos), &[("t_mid", 1.0)], 43);
    c.t = 0.6;
    check_rhs_vjp(&c, "linear position knot");
    check_run_vjp(&c, "linear position knot");

    let sg = sigmoidal(
        time(),
        vec![param("a"), param("b")],
        vec![param("u"), param("v")],
        3.0,
    )
    .unwrap();
    let mut c = case(
        &entry_model(sg),
        &[("a", 0.0), ("b", 2.0), ("u", 1.0), ("v", 4.0)],
        45,
    );
    c.t = 0.7;
    check_rhs_vjp(&c, "sigmoidal");
    check_run_vjp(&c, "sigmoidal");

    // The knot-value gradient is the analytic d rate / d hi = t (rate = lo + (hi - lo) t).
    let lin = linear(time(), ks(&[0.0, 1.0]), vec![param("lo"), param("hi")]).unwrap();
    let cm = compile(&entry_model(lin), &[]);
    let p = flat(&cm, &values(&[("lo", 0.0), ("hi", 2.0)]));
    let prep = cm.prepare_with_y0(&p, &[1.0]).unwrap();
    let mut ws = prep.workspace();
    let (mut y_bar, mut h_bar) = ([0.0], vec![0.0; cm.n_h()]);
    prep.rhs_vjp(&mut ws, 0.4, &[1.0], &[1.0], &mut y_bar, &mut h_bar);
    let g = prep.run_vjp(&h_bar, &[]);
    near(g[0], 0.4, 1e-12, 0.0); // d/d hi (layout order: hi, lo)
    near(g[1], 0.6, 1e-12, 0.0); // d/d lo = 1 - t
}

// ---- TableInterp --------------------------------------------------------------------------

fn age3() -> (
    summer4_taxonomy::Property,
    summer4_taxonomy::Property,
    PropertyMap,
) {
    let state = prop("state", &["Y"]);
    let age = prop("age", &["0", "1", "2"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap();
    (state, age, pm)
}

fn table_rates(
    kind: InterpKind,
    times: &[f64],
    vals: &NdArray,
    sharpness: f64,
    t: f64,
    wrap: impl Fn(Expr<Step>) -> Expr<Step>,
) -> Vec<f64> {
    let (state, age, pm) = age3();
    let rate = table_interp(kind, times.to_vec(), vals.clone(), &age, time(), sharpness).unwrap();
    let mut m = FlowModel::new(pm);
    m.add_flow(ExitFlow::new("die", sel(&state, "Y"), wrap(rate)))
        .unwrap();
    let cm = compile(&m, &[]);
    dy_of(&cm, &[], t, &[1.0; 3]).iter().map(|x| -x).collect()
}

fn scalar_rate(kind: InterpKind, times: &[f64], column: &[f64], sharpness: f64, t: f64) -> f64 {
    let bps = ks(times);
    let e = match kind {
        InterpKind::Linear => linear(time(), bps, ks(column)).unwrap(),
        InterpKind::Sigmoidal => sigmoidal(time(), bps, ks(column), sharpness).unwrap(),
        InterpKind::Step => {
            // `Data.interp` prepends the first row as the value before the first time.
            let mut v = vec![column[0]];
            v.extend_from_slice(column);
            step(time(), bps, ks(&v)).unwrap()
        }
    };
    rate_at(e, &[], t)
}

#[test]
fn table_interp_matches_scalar_interps() {
    let times = [0.0, 2.0, 6.0, 10.0];
    let rows = [
        [1.0, 4.0, 0.5],
        [3.0, 4.0, 1.5],
        [3.0, 8.0, 1.5],
        [9.0, 0.0, 2.5],
    ];
    for kind in [InterpKind::Linear, InterpKind::Sigmoidal, InterpKind::Step] {
        let sharp = if kind == InterpKind::Sigmoidal {
            4.0
        } else {
            1.0
        };
        let mut data: Vec<f64> = Vec::new();
        if kind == InterpKind::Step {
            data.extend(rows[0]);
        }
        for r in rows {
            data.extend(r);
        }
        let n_rows = data.len() / 3;
        let vals = NdArray::new(&[n_rows, 3], data).unwrap();
        for t in [-1.0, 0.0, 1.0, 2.0, 4.0, 6.0, 10.0, 12.0] {
            let got = table_rates(kind, &times, &vals, sharp, t, |r| r);
            for c in 0..3 {
                let col: Vec<f64> = rows.iter().map(|r| r[c]).collect();
                let want = scalar_rate(kind, &times, &col, sharp, t);
                near(got[c], want, 1e-13, 1e-13);
            }
        }
    }
}

#[test]
fn table_interp_clamps_outside_range() {
    let vals = NdArray::new(&[2, 3], vec![1.0, 10.0, 0.0, 5.0, 20.0, 0.0]).unwrap();
    let lin = InterpKind::Linear;
    assert_eq!(
        table_rates(lin, &[0.0, 2.0], &vals, 1.0, -5.0, |r| r),
        [1.0, 10.0, 0.0]
    );
    assert_eq!(
        table_rates(lin, &[0.0, 2.0], &vals, 1.0, 10.0, |r| r),
        [5.0, 20.0, 0.0]
    );
}

#[test]
fn grouped_rate_aligns_onto_age_flow() {
    // Deaths leave only S; each age band gets its own column.
    let state = prop("state", &["S", "I"]);
    let age = prop("age", &["0", "15"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap();
    let rate = table_interp(
        InterpKind::Linear,
        vec![0.0, 2.0],
        NdArray::new(&[2, 2], vec![1.0, 3.0, 5.0, 7.0]).unwrap(),
        &age,
        time(),
        1.0,
    )
    .unwrap();
    let mut m = FlowModel::new(pm);
    m.add_flow(ExitFlow::new("die", sel(&state, "S"), rate))
        .unwrap();
    let cm = compile(&m, &[]);
    let dy = dy_of(&cm, &[], 1.0, &[1.0; 4]);
    for (g, w) in dy.iter().zip([-3.0, -5.0, 0.0, 0.0]) {
        near(*g, w, 1e-14, 1e-14);
    }
}

#[test]
fn log_and_maximum_apply_to_the_table() {
    let vals = NdArray::new(
        &[2, 3],
        vec![1.0, 0.01, 1.0, std::f64::consts::E, 0.01, 1.0],
    )
    .unwrap();
    let times = [0.0, 2.0];
    let logged = table_rates(InterpKind::Linear, &times, &vals, 1.0, 0.0, log);
    near(logged[0], 0.0, 0.0, 1e-14);
    near(logged[1], 0.01_f64.ln(), 1e-14, 0.0);
    let floored = table_rates(InterpKind::Linear, &times, &vals, 1.0, 0.0, |r| {
        maximum(r, k(0.5))
    });
    assert_eq!(floored, [1.0, 0.5, 1.0]);
}

#[test]
fn table_columns_must_match_traits() {
    let age = prop("age", &["0", "15"]);
    let err = table_interp(
        InterpKind::Linear,
        vec![0.0, 1.0],
        NdArray::new(&[2, 3], vec![1.0; 6]).unwrap(),
        &age,
        time(),
        1.0,
    )
    .unwrap_err();
    assert!(err.to_string().contains("traits"), "{err}");
}

// ---- Lookup -------------------------------------------------------------------------------

/// A per-compartment `(rows, 2)` table parameter, looked up at `index`, as an exit-flow rate.
fn lookup_rates(index: Expr<Step>, clamp: bool, t: f64) -> Vec<f64> {
    let state = prop("state", &["Y"]);
    let age = prop("age", &["0", "1"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap();
    let mut m = FlowModel::new(pm);
    m.add_flow(ExitFlow::new(
        "out",
        sel(&state, "Y"),
        lookup(param("stack"), index, clamp).unwrap(),
    ))
    .unwrap();
    let cm = compile(&m, &[("stack", vec![3, 2])]);
    let stack = NdArray::new(&[3, 2], (0..6).map(f64::from).collect()).unwrap();
    let mut v = ParamValues::new();
    v.insert(ParamPath::from_name("stack"), stack);
    let p = cm.params().flatten(&v, ExtraParams::Error).unwrap();
    dy_of(&cm, &p, t, &[1.0, 1.0]).iter().map(|x| -x).collect()
}

#[test]
fn lookup_indexes_and_clamps() {
    // stack = [[0, 1], [2, 3], [4, 5]]
    assert_eq!(lookup_rates(k(1.0).up(), true, 0.0), [2.0, 3.0]);
    assert_eq!(lookup_rates(k(-4.0).up(), true, 0.0), [0.0, 1.0]);
    assert_eq!(lookup_rates(k(9.0).up(), true, 0.0), [4.0, 5.0]);
    let unclamped = lookup_rates(k(9.0).up(), false, 0.0);
    assert!(unclamped.iter().all(|x| x.is_nan()), "{unclamped:?}");
    // The index may read time: floor(t).
    assert_eq!(lookup_rates(time().floor(), true, 1.7), [2.0, 3.0]);
}

#[test]
fn lookup_matches_hand_selection_and_is_differentiable() {
    let state = prop("state", &["S", "I", "R"]);
    let age = prop("age", &["young", "old"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap();
    let mut f = summer4_expr::ForceOfInfection::new(
        "infection",
        sel(&state, "I"),
        summer4_expr::FoiKind::Frequency,
        constant(0.4).node().clone(),
    );
    f.group_by = Some(age.clone());
    let idx = (time() - 1850.0).floor();
    f.mixing = Some(summer4_expr::MixingMatrix::from_expr(
        age.clone(),
        lookup(param("stack"), idx, true).unwrap().node().clone(),
        summer4_expr::MixingNormalize::None,
        false,
    ));
    let mut m = FlowModel::new(pm);
    m.add_flow(summer4_model::TransitionFlow::new(
        "inf",
        sel(&state, "S"),
        sel(&state, "I"),
        summer4_expr::foi(f).unwrap(),
    ))
    .unwrap();
    let cm = compile(&m, &[("stack", vec![3, 2, 2])]);
    let stack = [
        0.8, 0.2, 0.3, 0.7, //
        0.5, 0.5, 0.5, 0.5, //
        0.1, 0.9, 0.4, 0.6,
    ];
    let mut v = ParamValues::new();
    v.insert(
        ParamPath::from_name("stack"),
        NdArray::new(&[3, 2, 2], stack.to_vec()).unwrap(),
    );
    let p = cm.params().flatten(&v, ExtraParams::Error).unwrap();
    let y = [900.0, 800.0, 80.0, 10.0, 0.0, 0.0];
    for t in [1840.0, 1850.0, 1851.7, 1852.0, 1900.0] {
        let i = ((t - 1850.0_f64).floor().clamp(0.0, 2.0)) as usize;
        let km = &stack[i * 4..i * 4 + 4];
        let shed = [80.0 / 980.0, 10.0 / 810.0];
        let want: Vec<f64> = (0..2)
            .map(|a| 0.4 * (km[a * 2] * shed[0] + km[a * 2 + 1] * shed[1]))
            .collect();
        let prep = cm.prepare_with_y0(&p, &y).unwrap();
        let mut ws = prep.workspace();
        prep.eval_step(&mut ws, t, &y);
        let slot = cm.step_layout().captures["infection"].1;
        for a in 0..2 {
            near(ws.vals[slot.at(a)], want[a], 1e-12, 0.0);
        }
    }

    // Gradient wrt the table: v . dy against central finite differences (array parameter, so
    // the shared scalar-parameter helpers do not apply).
    let t = 1851.3;
    let w: Vec<f64> = (0..6).map(|i| 0.3 + 0.2 * i as f64).collect();
    let prep = cm.prepare_with_y0(&p, &y).unwrap();
    let mut ws = prep.workspace();
    let (mut y_bar, mut h_bar) = (vec![0.0; 6], vec![0.0; cm.n_h()]);
    prep.rhs_vjp(&mut ws, t, &y, &w, &mut y_bar, &mut h_bar);
    let g = prep.run_vjp(&h_bar, &[]);
    assert_eq!(g.len(), 12);
    let loss = |p: &[f64]| dot(&w, &dy_of(&cm, p, t, &y));
    let mut any = false;
    for i in 0..12 {
        let (mut a, mut b) = (p.clone(), p.clone());
        let d = 1e-6;
        a[i] += d;
        b[i] -= d;
        let fd = (loss(&a) - loss(&b)) / (2.0 * d);
        assert!(
            (fd - g[i]).abs() <= 1e-6 * (1.0 + fd.abs()),
            "stack[{i}]: {fd} vs {}",
            g[i]
        );
        any |= g[i] != 0.0;
    }
    assert!(any);
}

// ---- Hermite (card H1's nodes) ------------------------------------------------------------

#[test]
fn hermite_rate_lowers_and_differentiates() {
    let h = Hermite::new(2, rules::centred()).unwrap();
    let rate = h
        .call(
            time(),
            ks(&[0.0, 1.0, 2.0, 3.0]),
            vec![param("a"), param("b"), k(2.0), param("c")],
        )
        .unwrap();
    let m = entry_model(rate);
    let mut c = case(&m, &[("a", 0.5), ("b", 1.5), ("c", 0.8)], 51);
    c.t = 1.4;
    check_rhs_vjp(&c, "hermite");
    check_run_vjp(&c, "hermite");

    // The rate interpolates its knot values; the derivatives are hoisted (run stage).
    let (a, b, cc) = (0.5, 1.5, 0.8);
    let p = c.p.clone();
    near(dy_of(&c.cm, &p, 1.0, &[1.0])[0], b, 1e-13, 1e-13);
    near(dy_of(&c.cm, &p, 2.0, &[1.0])[0], 2.0, 1e-13, 1e-13);
    let prep = c.cm.prepare_with_y0(&p, &[1.0]).unwrap();
    let hh = prep.h();
    // Centred slopes at the interior knots 1 and 2 (uniform spacing), zero at the ends.
    for want in [(2.0 - a) / 2.0, (cc - b) / 2.0, 0.0] {
        assert!(
            hh.iter().any(|x| (x - want).abs() < 1e-12),
            "H = {hh:?} lacks {want}"
        );
    }
    // Stacked knot values and the derivative block (order 2 x 4 knots) are in H.
    assert!(hh.len() >= 4 + 8, "H has {} entries", hh.len());
}

#[test]
fn hermite_table_with_constant_knots_folds_at_compile_time() {
    let (state, age, pm) = age3();
    let h = Hermite::new(1, rules::centred()).unwrap();
    let vals = NdArray::new(&[3, 3], vec![1.0, 2.0, 3.0, 2.0, 1.0, 5.0, 4.0, 4.0, 4.0]).unwrap();
    let rate = h.table(&[0.0, 1.0, 2.0], vals, &age, time()).unwrap();
    let mut m = FlowModel::new(pm);
    m.add_flow(ExitFlow::new("die", sel(&state, "Y"), rate))
        .unwrap();
    let cm = compile(&m, &[]);
    // Constant knots: the derivatives are folded, so nothing is hoisted.
    assert_eq!(cm.n_h(), 0);
    let dy = dy_of(&cm, &[], 1.0, &[1.0; 3]);
    for (g, w) in dy.iter().zip([-2.0, -1.0, -5.0]) {
        near(*g, w, 1e-13, 1e-13);
    }
    // Between the knots the value stays between the neighbouring knot values (C1 Hermite).
    let mid = dy_of(&cm, &[], 0.5, &[1.0; 3]);
    assert!(mid[0] < -1.0 && mid[0] > -2.0 - 1e-9, "{mid:?}");
}
