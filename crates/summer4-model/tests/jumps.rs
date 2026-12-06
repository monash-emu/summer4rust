//! Card SJ3: jump groups, the per-run jump plan and `Jumps` on `RunSpec`
//! (spec `docs/specs/jump-times.md` sections 3 and 4.1, tests of section 6.3).
mod common;

use common::grad::*;
use common::*;
use indexmap::IndexMap;
use summer4_expr::cond::hard;
use summer4_expr::hermite::{Hermite, rules};
use summer4_expr::post::Quantity;
use summer4_expr::{
    Expr, ExtraParams, InterpKind, NdArray, ParamPath, Run, Step, array, constant, linear, param,
    reduce, sigmoidal, step, table_interp, time,
};
use summer4_model::{
    CompileOptions, CompiledModel, Diagnostic, End, EntryFlow, ExitFlow, FlowModel, JumpOrigin,
    JumpPlan, Jumps, PlanOptions, RootLoc, RunSpec, SavePlan, SaveSchedule, SavedModel, Severity,
    SolverChoice,
};
use summer4_parity::plans::comp;
use summer4_solve::{OdeSystem, Status, solve};
use summer4_taxonomy::PropertyMap;

/// The values of the spec's forced test systems.
const V: [f64; 11] = [0.0, 1.0, 0.2, 1.5, 0.3, 1.2, 0.0, 0.8, 0.1, 1.0, 0.5];

fn knots() -> Vec<f64> {
    (0..=10).map(|j| 2.0 * j as f64).collect()
}

fn ks(xs: &[f64]) -> Vec<Expr<Run>> {
    xs.iter().map(|&x| constant(x)).collect()
}

fn interior() -> Vec<f64> {
    (1..=9).map(|j| 2.0 * j as f64).collect()
}

/// `dy/dt = -k y + rate(t)` with one compartment.
fn decay_model(rate: Expr<Step>) -> CompiledModel {
    let state = prop("state", &["Y"]);
    let mut m = FlowModel::new(PropertyMap::from_property(&state));
    m.add_flow(EntryFlow::new("in", sel(&state, "Y"), rate))
        .unwrap();
    m.add_flow(ExitFlow::new("out", sel(&state, "Y"), param("k")))
        .unwrap();
    m.compile(&CompileOptions::default()).unwrap()
}

fn plan_at(cm: &CompiledModel, extra: &[(&str, f64)], t0: f64, t1: f64) -> JumpPlan {
    let mut vals = vec![("k", 0.5)];
    vals.extend_from_slice(extra);
    let p = flat(cm, &values(&vals));
    let prep = cm.prepare_with_y0(&p, &[0.0]).unwrap();
    cm.jump_plan(&prep, t0, t1)
}

fn forced_linear() -> Expr<Step> {
    linear(time(), ks(&knots()), ks(&V)).unwrap()
}

#[test]
fn linear_knots_are_groups() {
    let cm = decay_model(forced_linear());
    let g = cm.jump_groups();
    assert_eq!(g.len(), 1);
    assert_eq!(g[0].origin, JumpOrigin::Interp(InterpKind::Linear));
    assert_eq!(g[0].taus.len(), 11);
    assert!(g[0].params.is_empty());
    assert!(matches!(&g[0].location, RootLoc::FlowRate(n) if &**n == "in"));
    let plan = plan_at(&cm, &[], 0.0, 20.0);
    assert_eq!(plan.times, interior());
    assert!(plan.skipped.is_empty());
    // jump_times has no window: the end knots are in.
    let p = flat(&cm, &values(&[("k", 0.5)]));
    let prep = cm.prepare_with_y0(&p, &[0.0]).unwrap();
    assert_eq!(cm.jump_times(&prep), knots());
}

#[test]
fn step_sigmoidal_table_hermite0() {
    let kn = knots();
    let mut sv = vec![0.5];
    sv.extend_from_slice(&V);
    let cases: Vec<(Expr<Step>, JumpOrigin)> = vec![
        (
            step(time(), ks(&kn), ks(&sv)).unwrap(),
            JumpOrigin::Interp(InterpKind::Step),
        ),
        (
            sigmoidal(time(), ks(&kn), ks(&V), 1.0).unwrap(),
            JumpOrigin::Interp(InterpKind::Sigmoidal),
        ),
        (
            Hermite::new(0, rules::flat())
                .unwrap()
                .call_array(time(), ks(&kn), array(NdArray::vector(V.to_vec())))
                .unwrap(),
            JumpOrigin::HermiteOrder0,
        ),
    ];
    for (rate, origin) in cases {
        let cm = decay_model(rate);
        assert_eq!(cm.jump_groups().len(), 1, "{origin:?}");
        assert_eq!(cm.jump_groups()[0].origin, origin);
        assert_eq!(plan_at(&cm, &[], 0.0, 20.0).times, interior(), "{origin:?}");
    }
    // Order 2 is C1: nothing.
    let h2 = Hermite::new(2, rules::centred())
        .unwrap()
        .call(time(), ks(&kn), ks(&V))
        .unwrap();
    assert!(decay_model(h2).jump_groups().is_empty());

    // A table of constant times.
    let state = prop("state", &["Y"]);
    let age = prop("age", &["0", "1", "2"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap();
    let data: Vec<f64> = (0..11 * 3).map(|i| i as f64 * 0.1).collect();
    let tab = NdArray::new(&[11, 3], data).unwrap();
    let rate = table_interp(InterpKind::Linear, kn.clone(), tab, &age, time(), 1.0).unwrap();
    let mut m = FlowModel::new(pm);
    m.add_flow(ExitFlow::new("die", sel(&state, "Y"), rate))
        .unwrap();
    let cm = m.compile(&CompileOptions::default()).unwrap();
    assert_eq!(cm.jump_groups().len(), 1);
    assert_eq!(
        cm.jump_groups()[0].origin,
        JumpOrigin::TableInterp(InterpKind::Linear)
    );
    let p = flat(&cm, &values(&[]));
    let prep = cm.prepare_with_y0(&p, &[1.0; 3]).unwrap();
    assert_eq!(cm.jump_plan(&prep, 0.0, 20.0).times, interior());
}

#[test]
fn affine_argument() {
    let two = || ks(&[0.0, 10.0]);
    let vals = || ks(&[1.0, 2.0]);
    let cm = decay_model(linear(time() - 3.0, two(), vals()).unwrap());
    assert_eq!(cm.jump_groups().len(), 1);
    assert_eq!(plan_at(&cm, &[], 0.0, 20.0).times, [3.0, 13.0]);
    let cm = decay_model(linear(2.0 * time(), two(), vals()).unwrap());
    assert_eq!(cm.jump_groups().len(), 1);
    assert_eq!(plan_at(&cm, &[], 0.0, 20.0).times, [5.0]);
    let cm = decay_model(linear(time().exp(), two(), vals()).unwrap());
    assert!(cm.jump_groups().is_empty());
    let cm = decay_model(linear(reduce(None), two(), vals()).unwrap());
    assert!(cm.jump_groups().is_empty());
}

#[test]
fn save_only_nodes_do_not_pin() {
    let e = forced_linear();
    let saved = Quantity::SavedExpr {
        expr: e.node().clone(),
        over: None,
    };
    // Used only by a save: no group.
    let cm = decay_model(constant(0.1).into());
    let sm = cm
        .plan_saves(
            &SavePlan::everything().with("beta", saved.clone()),
            &PlanOptions::default(),
        )
        .unwrap();
    assert!(sm.model().jump_groups().is_empty());
    // Shared by a rate and a save: one group, located at the flow rate.
    let cm = decay_model(e);
    let sm = cm
        .plan_saves(
            &SavePlan::everything().with("beta", saved),
            &PlanOptions::default(),
        )
        .unwrap();
    let g = sm.model().jump_groups();
    assert_eq!(g.len(), 1);
    assert!(matches!(&g[0].location, RootLoc::FlowRate(_)));
}

#[test]
fn parameter_knots() {
    let kn = vec![constant(0.0), param("t1"), constant(20.0)];
    let rate = linear(time(), kn, ks(&[0.0, 1.0, 0.5])).unwrap();
    let cm = decay_model(rate);
    let g = cm.jump_groups();
    assert_eq!(g.len(), 1);
    assert_eq!(g[0].params, [ParamPath::from_name("t1")]);
    let plan = plan_at(&cm, &[("t1", 7.5)], 0.0, 20.0);
    assert_eq!(plan.times, [7.5]);
    let refusing = cm.diagnostics().iter().any(|d| {
        matches!(
            d,
            Diagnostic::HardThreshold {
                severity: Severity::Refusing,
                ..
            }
        )
    });
    assert!(refusing);
    assert!(cm.check_calibratable().is_err());
}

#[test]
fn density_guard() {
    let table = |n: usize| -> Vec<f64> {
        let mut v = vec![0.0];
        v.extend((1..=n).map(|i| i as f64));
        v.push(100.0);
        v
    };
    let rate = |xs: &[f64]| linear(time(), ks(xs), ks(&vec![1.0; xs.len()])).unwrap();
    let cm = decay_model(rate(&table(65)));
    let plan = plan_at(&cm, &[], 0.0, 100.0);
    assert_eq!(plan.skipped, [0]);
    assert!(plan.times.is_empty());
    let cm = decay_model(rate(&table(64)));
    let plan = plan_at(&cm, &[], 0.0, 100.0);
    assert!(plan.skipped.is_empty());
    assert_eq!(plan.times.len(), 64);
    // 65 interior knots, one of them a parameter: never skipped.
    let mut kn: Vec<Expr<Run>> = vec![constant(0.0), param("tp")];
    kn.extend((1..=64).map(|i| constant(i as f64)));
    kn.push(constant(100.0));
    let n = kn.len();
    let cm = decay_model(linear(time(), kn, ks(&vec![1.0; n])).unwrap());
    let plan = plan_at(&cm, &[("tp", 0.5)], 0.0, 100.0);
    assert!(plan.skipped.is_empty());
    assert_eq!(plan.times.len(), 65);
}

#[test]
fn merge_and_window() {
    let xs = [0.0, 5.0, 5.0 + 1e-12, 5.0 + 1e-3, 20.0];
    let cm = decay_model(linear(time(), ks(&xs), ks(&[1.0; 5])).unwrap());
    let plan = plan_at(&cm, &[], 0.0, 20.0);
    assert_eq!(plan.times, [5.0, 5.0 + 1e-3]);
    // A hard switch at 5.0 and a knot at 5.0 give one 5.0.
    let rate: Expr<Step> = linear(time(), ks(&[0.0, 5.0, 20.0]), ks(&[1.0, 2.0, 1.0])).unwrap()
        + summer4_expr::where_(hard::gt(time(), 5.0), 1.0, 0.0);
    let cm = decay_model(rate);
    assert_eq!(cm.jump_groups().len(), 2);
    assert_eq!(plan_at(&cm, &[], 0.0, 20.0).times, [5.0]);
}

fn spec(solver: SolverChoice, jumps: Jumps) -> RunSpec {
    RunSpec {
        t0: 0.0,
        end: End::T1(20.0),
        dt: 0.1,
        solver,
        max_steps: None,
        jumps,
    }
}

fn saved(cm: &CompiledModel) -> SavedModel {
    cm.plan_saves(
        &SavePlan::everything().with("compartments", comp(None)),
        &PlanOptions::default(),
    )
    .unwrap()
}

fn default_solver() -> SolverChoice {
    SolverChoice::Default {
        rtol: None,
        atol: None,
    }
}

#[test]
fn run_uses_plan() {
    let sm = saved(&decay_model(forced_linear()));
    let p = sm
        .params()
        .flatten(&values(&[("k", 0.5)]), ExtraParams::Ignore)
        .unwrap();
    let prep = sm.prepare(&p, Some(&[0.0])).unwrap();

    let on = sm.run(&prep, &spec(default_solver(), Jumps::Auto)).unwrap();
    assert_eq!(on.status, Status::Success);
    assert_eq!(on.stats.jumps, 9);
    assert!(on.stats.rejected <= 10, "{:?}", on.stats);

    let off_spec = spec(default_solver(), Jumps::Off);
    let off = sm.run(&prep, &off_spec).unwrap();
    assert_eq!(off.stats.jumps, 0);
    let sched = SaveSchedule::new(sm.plan(), &off_spec).unwrap();
    assert!(sched.solve.jump_ts.is_empty());
    let mut ws = prep.workspace();
    let direct = solve(&prep, &mut ws, prep.y0(), &sched.solve);
    let got = &off.saves["compartments"].values;
    assert_eq!(got.len(), direct.ys.len());
    assert!(
        got.iter()
            .zip(&direct.ys)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );

    let eu = sm
        .run(&prep, &spec(SolverChoice::Euler, Jumps::Auto))
        .unwrap();
    assert_eq!(eu.stats.jumps, 0);
}

#[test]
fn run_with_tape_uses_plan() {
    let sm = saved(&decay_model(forced_linear()));
    let tight = SolverChoice::Default {
        rtol: Some(1e-10),
        atol: Some(1e-13),
    };
    let run_spec = spec(tight, Jumps::Auto);
    let at = |k: f64| {
        sm.params()
            .flatten(&values(&[("k", k)]), ExtraParams::Ignore)
            .unwrap()
    };
    let p = at(0.5);
    let want = sm
        .model()
        .jump_plan(&sm.prepare(&p, Some(&[0.0])).unwrap(), 0.0, 20.0)
        .times;
    assert_eq!(want, interior());
    let prep = sm.prepare(&p, Some(&[0.0])).unwrap();
    let (res, tape) = sm.run_with_tape(prep, &run_spec).unwrap();
    assert_eq!(tape.solve_spec().jump_ts, want);
    let mut s_bar = IndexMap::new();
    s_bar.insert(
        std::sync::Arc::<str>::from("compartments"),
        vec![1.0; res.saves["compartments"].values.len()],
    );
    let g = sm.vjp(&tape, &s_bar, &[]).unwrap();
    let loss = |k: f64| -> f64 {
        let prep = sm.prepare(&at(k), Some(&[0.0])).unwrap();
        sm.run(&prep, &run_spec).unwrap().saves["compartments"]
            .values
            .iter()
            .sum()
    };
    let h = 1e-3;
    let fd = (loss(0.5 + h) - loss(0.5 - h)) / (2.0 * h);
    let tol = 1e-4 * (fd.abs() + 1e-3 * fd.abs());
    assert!((g.p_bar[0] - fd).abs() <= tol, "{} vs {fd}", g.p_bar[0]);
}

#[test]
fn p9_linear_jump_list() {
    use summer4_parity::p9::{BetaShape, p9};
    let cm = p9(BetaShape::Linear, 16)
        .compile(&CompileOptions::default())
        .unwrap();
    let p = vec![0.1; cm.params().len()];
    let prep = cm.prepare(&p).unwrap();
    let plan = cm.jump_plan(&prep, 0.0, 210.0);
    let want: Vec<f64> = (1..=14).map(|k| 14.0 * k as f64).collect();
    assert_eq!(plan.times, want, "{:?}", plan.times);
    assert!(plan.skipped.is_empty());
}
