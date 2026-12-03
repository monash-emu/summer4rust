//! Card C1: hard-site diagnostics, the calibration gate and jump-time candidates
//! (spec `conditions-and-hermite.md` sections 2.5 and 5.1).
mod common;

use common::grad::*;
use common::*;
use summer4_expr::cond::hard;
use summer4_expr::hermite::{Hermite, rules};
use summer4_expr::{
    Expr, NdArray, Run, Step, array, constant, linear, lookup, param, reduce, sigmoidal, step, time,
};
use summer4_model::{
    CompileOptions, CompiledModel, Diagnostic, DiscontinuityOn, EntryFlow, FlowModel, HardSource,
    ModelError, Severity,
};
use summer4_taxonomy::PropertyMap;

fn model_of(rate: Expr<Step>) -> CompiledModel {
    let state = prop("state", &["Y"]);
    let mut m = FlowModel::new(PropertyMap::from_property(&state));
    m.add_flow(EntryFlow::new("in", sel(&state, "Y"), rate))
        .unwrap();
    m.compile(&CompileOptions::default()).unwrap()
}

fn thresholds(cm: &CompiledModel) -> Vec<(HardSource, Severity)> {
    cm.diagnostics()
        .iter()
        .filter_map(|d| match d {
            Diagnostic::HardThreshold {
                source, severity, ..
            } => Some((*source, *severity)),
            _ => None,
        })
        .collect()
}

fn discs(cm: &CompiledModel) -> Vec<(HardSource, DiscontinuityOn, bool)> {
    cm.diagnostics()
        .iter()
        .filter_map(|d| match d {
            Diagnostic::Discontinuity {
                source, on, jump, ..
            } => Some((*source, *on, jump.is_some())),
            _ => None,
        })
        .collect()
}

fn jumps(rate: Expr<Step>, vals: &[(&str, f64)]) -> Vec<f64> {
    let cm = model_of(rate);
    let p = flat(&cm, &values(vals));
    let prep = cm.prepare_with_y0(&p, &[1.0]).unwrap();
    cm.jump_times(&prep)
}

fn tbl() -> Expr<Run> {
    array(NdArray::vector(vec![1.0, 2.0, 3.0]))
}

fn w(c: hard::Cond<Step>) -> Expr<Step> {
    summer4_expr::where_(c, 1.0, 0.0)
}

#[test]
fn hard_cond_on_time_and_param() {
    let cm = model_of(w(hard::gt(time(), param("t0"))));
    assert_eq!(thresholds(&cm), [(HardSource::Cond, Severity::Refusing)]);
    assert_eq!(
        discs(&cm),
        [(HardSource::Cond, DiscontinuityOn::Time, true)]
    );
    let err = cm.check_calibratable().unwrap_err();
    assert!(
        matches!(&err, ModelError::HardConditionsRefused { message }
            if message.starts_with("this model has hard conditions on parameters (1), whose gradient is zero: ")
            && message.contains(" at flow 'in' rate. Use a smooth condition")),
        "{err}"
    );
    let cm = cm.allow_hard_conditions();
    cm.check_calibratable().unwrap();
    assert_eq!(cm.diagnostics().len(), 2);
    assert_eq!(
        jumps(w(hard::gt(time(), param("t0"))), &[("t0", 7.5)]),
        [7.5]
    );
}

#[test]
fn hard_cond_on_state_has_no_threshold_and_no_jump() {
    let cm = model_of(w(hard::gt(reduce(None), 5.0)));
    assert!(thresholds(&cm).is_empty());
    assert_eq!(
        discs(&cm),
        [(HardSource::Cond, DiscontinuityOn::State, false)]
    );
    cm.check_calibratable().unwrap();
}

#[test]
fn soft_conditions_are_not_flagged() {
    let r = summer4_expr::gt(time(), param("t0"), 2.0).weight();
    assert!(model_of(r).diagnostics().is_empty());
}

#[test]
fn step_and_linear_breakpoints() {
    let s = step(time(), vec![param("b")], vec![constant(1.0), constant(2.0)]).unwrap();
    let cm = model_of(s);
    assert_eq!(
        thresholds(&cm),
        [(HardSource::StepInterp, Severity::Refusing)]
    );
    assert_eq!(
        discs(&cm),
        [(HardSource::StepInterp, DiscontinuityOn::Time, false)]
    );
    let l = linear(
        time(),
        vec![constant(0.0), param("b")],
        vec![constant(1.0), constant(2.0)],
    )
    .unwrap();
    let cm = model_of(l);
    assert_eq!(
        thresholds(&cm),
        [(HardSource::LinearInterp, Severity::Refusing)]
    );
    assert!(cm.check_calibratable().is_err());
}

#[test]
fn floor_and_lookup_sites() {
    let cm = model_of(lookup(tbl(), (time() - param("t0")).floor(), true).unwrap());
    let t = thresholds(&cm);
    assert!(t.contains(&(HardSource::Floor, Severity::Refusing)));
    assert!(t.contains(&(HardSource::LookupIndex, Severity::Refusing)));
    let cm = model_of(lookup(tbl(), param("i") + time(), true).unwrap());
    assert!(thresholds(&cm).contains(&(HardSource::LookupIndex, Severity::Refusing)));
}

#[test]
fn parameter_free_sites_and_parameter_values_are_not_refused() {
    // tb_scale's shape: Lookup(table, floor(time - 1850)).
    let cm = model_of(lookup(tbl(), (time() - 1850.0).floor(), true).unwrap());
    assert!(thresholds(&cm).is_empty());
    assert!(!discs(&cm).is_empty());
    cm.check_calibratable().unwrap();
    // Parameter *values* of a step function.
    let s = step(
        time(),
        vec![constant(10.0), constant(20.0)],
        vec![param("a"), param("b"), param("c")],
    )
    .unwrap();
    let cm = model_of(s);
    assert!(thresholds(&cm).is_empty());
    cm.check_calibratable().unwrap();
    // A parameter table is differentiable.
    let state = prop("state", &["Y"]);
    let mut m = FlowModel::new(PropertyMap::from_property(&state));
    let rate = lookup(param("tab"), (time() - 1850.0).floor(), true).unwrap();
    m.add_flow(EntryFlow::new("in", sel(&state, "Y"), rate))
        .unwrap();
    let mut opts = CompileOptions::default();
    opts.param_shapes
        .insert(summer4_expr::ParamPath::from_name("tab"), vec![3]);
    let cm = m.compile(&opts).unwrap();
    assert!(thresholds(&cm).is_empty());
}

#[test]
fn continuous_interpolators_give_nothing() {
    let ks = || vec![constant(0.0), param("b")];
    let vs = || vec![constant(1.0), constant(2.0)];
    let sg = sigmoidal(time(), ks(), vs(), 1.0).unwrap();
    assert!(model_of(sg).diagnostics().is_empty());
    let h1 = Hermite::new(1, rules::flat())
        .unwrap()
        .call(time(), ks(), vs())
        .unwrap();
    assert!(model_of(h1).diagnostics().is_empty());
    // Order 0 is linear interpolation: a hard site.
    let h0 = Hermite::new(0, rules::flat())
        .unwrap()
        .call(time(), ks(), vs())
        .unwrap();
    assert_eq!(
        thresholds(&model_of(h0)),
        [(HardSource::LinearInterp, Severity::Refusing)]
    );
}

#[test]
fn affine_jump_times() {
    let near = |a: Vec<f64>, b: f64| {
        assert_eq!(a.len(), 1, "{a:?}");
        assert!((a[0] - b).abs() < 1e-12, "{a:?} vs {b}");
    };
    // time - 2 > p  ->  p + 2
    near(
        jumps(w(hard::gt(time() - 2.0, param("p"))), &[("p", 3.0)]),
        5.0,
    );
    // (time - a)/b < c  ->  a + b c
    near(
        jumps(
            w(hard::lt((time() - param("a")) / param("b"), param("c"))),
            &[("a", 1.0), ("b", 2.0), ("c", 4.0)],
        ),
        9.0,
    );
    // a + b time >= c  ->  (c - a)/b
    near(
        jumps(
            w(hard::ge(param("a") + param("b") * time(), param("c"))),
            &[("a", 1.0), ("b", 2.0), ("c", 7.0)],
        ),
        3.0,
    );
    // threshold on the left, negated time
    near(
        jumps(w(hard::lt(param("c"), -time() + 10.0)), &[("c", 4.0)]),
        6.0,
    );
    // two comparisons with the same tau are deduplicated
    near(
        jumps(w(hard::gt(time(), 5.0)) + w(hard::lt(time(), 5.0)), &[]),
        5.0,
    );
}

#[test]
fn non_affine_forms_are_not_candidates() {
    for c in [
        hard::gt(time() * time(), param("c")),
        hard::gt(time().exp(), param("c")),
        hard::gt(time(), time() + 1.0),
    ] {
        let cm = model_of(w(c));
        assert!(discs(&cm).iter().all(|d| !d.2), "{:?}", cm.diagnostics());
        let p = vec![2.0; cm.params().len()];
        let prep = cm.prepare_with_y0(&p, &[1.0]).unwrap();
        assert!(cm.jump_times(&prep).is_empty());
    }
    // b = 0 at run time gives no jump time.
    assert!(jumps(w(hard::gt(param("b") * time(), 1.0)), &[("b", 0.0)]).is_empty());
}

#[test]
fn as_weight_is_a_hard_site_too() {
    let r: Expr<Step> = hard::gt(time(), param("t0")).as_weight();
    assert_eq!(thresholds(&model_of(r)).len(), 1);
}
