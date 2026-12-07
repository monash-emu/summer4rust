//! Card X3 (spec `docs/specs/cumulative-outputs.md` section 6.4): exact quadratures end to end on
//! the one-compartment decay model of the model tests (`EntryFlow "in"`, `ExitFlow "out"` at rate
//! `k`), through an `OutputSet`. Every set names `Observation::Exact` explicitly.

use summer4_expr::post::{IntegrateRule, RollingHow};
use summer4_expr::{
    ExtraParams, NdArray, ParamPath, ParamValues, Step, constant, flow_mass, param,
};
use summer4_model::{
    CompileOptions, CompiledModel, End, EntryFlow, ExitFlow, FlowModel, Jumps, PlanOptions,
    RawResult, RunSpec, SavePlan, SolverChoice,
};
use summer4_outputs::likelihood::{Aggregate, Likelihood};
use summer4_outputs::{Observation, Output, OutputSet, Problem, ProblemBuilder, Target, TargetSet};
use summer4_parity::prop;
use summer4_taxonomy::PropertyMap;

const RTOL: f64 = 1e-6;
const ATOL: f64 = 1e-9;

fn decay_model() -> CompiledModel {
    let state = prop("state", &["Y"]);
    let sel = summer4_parity::sel(&state, "Y");
    let mut m = FlowModel::new(PropertyMap::from_property(&state));
    m.add_flow(EntryFlow::new(
        "in",
        sel.clone(),
        constant(0.0).up::<Step>(),
    ))
    .unwrap();
    m.add_flow(ExitFlow::new("out", sel, param("k"))).unwrap();
    m.compile(&CompileOptions::default()).unwrap()
}

fn days(n: usize) -> Vec<f64> {
    (0..=n).map(|d| d as f64).collect()
}

/// Closed form of the cumulative `out` flow from `y0 = 1`, `k = 0.5`.
fn c(t: f64) -> f64 {
    1.0 - (-0.5 * t).exp()
}

/// Run `set` (daily saves on `0..=20`, default tolerances) and return the named outputs.
fn eval(set: &OutputSet, names: &[&str]) -> Vec<Output> {
    let cm = decay_model();
    let plan = set.plan(&SavePlan::default().grid(&days(20))).unwrap();
    let sm = cm.plan_saves(&plan, &PlanOptions::default()).unwrap();
    let values: ParamValues = [(ParamPath::from_name("k"), NdArray::scalar(0.5))]
        .into_iter()
        .collect();
    let p = sm.params().flatten(&values, ExtraParams::Ignore).unwrap();
    let prep = sm.prepare(&p, Some(&[1.0])).unwrap();
    let spec = RunSpec {
        t0: 0.0,
        end: End::T1(20.0),
        dt: 0.1,
        solver: SolverChoice::Default {
            rtol: Some(RTOL),
            atol: Some(ATOL),
        },
        max_steps: None,
        jumps: Jumps::Auto,
    };
    let raw: RawResult = sm.run(&prep, &spec).unwrap();
    let names: Vec<_> = names.iter().map(|n| (*n).into()).collect();
    let got = set.evaluate(&raw, sm.model(), Some(&names)).unwrap();
    names.iter().map(|n| got[n].clone()).collect()
}

fn exact_set(name: &str, e: summer4_expr::Expr<summer4_expr::Post>) -> OutputSet {
    let mut set = OutputSet::new().with_observation(Observation::Exact);
    set.set("out", flow_mass("out"), true).unwrap();
    set.set(name, e, true).unwrap();
    set
}

fn within(got: f64, truth: f64, what: &str) {
    let bound = 10.0 * (ATOL + RTOL * truth.abs());
    assert!(
        (got - truth).abs() <= bound,
        "{what}: got {got:e}, truth {truth:e}, bound {bound:e}"
    );
}

#[test]
fn integrate_intervals_exact() {
    // Trapezoid: C(t_k) - C(t_{k-1}) on the daily grid.
    let set = exact_set(
        "inc",
        flow_mass("out").integrate_intervals(IntegrateRule::Trapezoid),
    );
    let o = &eval(&set, &["inc"])[0];
    let t = &o.meta.times.values;
    assert_eq!(t.len(), 20);
    for (r, &tr) in t.iter().enumerate() {
        within(
            o.values[r],
            c(tr) - c(tr - 1.0),
            &format!("trapezoid t={tr}"),
        );
    }
    // Simpson on the odd grid 0..=20: panels of two days.
    let set = exact_set(
        "inc",
        flow_mass("out").integrate_intervals(IntegrateRule::Simpson),
    );
    let o = &eval(&set, &["inc"])[0];
    let t = &o.meta.times.values;
    assert_eq!(t.len(), 10);
    for (r, &tr) in t.iter().enumerate() {
        within(o.values[r], c(tr) - c(tr - 2.0), &format!("simpson t={tr}"));
    }
    // integrate: C(20) - C(0), time-free.
    for rule in [IntegrateRule::Trapezoid, IntegrateRule::Simpson] {
        let set = exact_set("tot", flow_mass("out").integrate(rule));
        let o = &eval(&set, &["tot"])[0];
        assert_eq!(o.values.len(), 1);
        within(
            o.values[0],
            c(20.0) - c(0.0),
            &format!("integrate {rule:?}"),
        );
    }
    // cumulative_integral(2, 15): C(t) - C(2) on [2, 15], zero outside.
    let set = exact_set(
        "cum",
        flow_mass("out").cumulative_integral(Some(2.0), Some(15.0)),
    );
    let o = &eval(&set, &["cum"])[0];
    let t = &o.meta.times.values;
    assert_eq!(t.len(), 21);
    for (r, &tr) in t.iter().enumerate() {
        let truth = if (2.0..=15.0).contains(&tr) {
            c(tr) - c(2.0)
        } else {
            0.0
        };
        within(o.values[r], truth, &format!("cumulative_integral t={tr}"));
    }
}

#[test]
fn telescoped_equals_summed() {
    let inc = flow_mass("out").integrate_intervals(IntegrateRule::Trapezoid);
    // Telescoped by E4 (rolling directly over the increments) ...
    let tele = inc.rolling(7, RollingHow::Sum, false, None);
    // ... versus a rolling sum over the exact daily increments (an `Add` is outside the spine).
    let summed = (inc + 0.0).rolling(7, RollingHow::Sum, false, None);
    let mut set = OutputSet::new().with_observation(Observation::Exact);
    set.set("tele", tele, true).unwrap();
    set.set("summed", summed, true).unwrap();
    let got = eval(&set, &["tele", "summed"]);
    let (a, b) = (&got[0].values, &got[1].values);
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), 20);
    for r in 0..a.len() {
        assert_eq!(a[r].is_nan(), b[r].is_nan(), "row {r}: NaN pattern");
        assert_eq!(a[r].is_nan(), r < 6, "row {r}: warm-up rows");
        if a[r].is_finite() {
            let rel = (a[r] - b[r]).abs() / b[r].abs().max(f64::MIN_POSITIVE);
            assert!(rel <= 1e-12, "row {r}: {} vs {} (rel {rel:e})", a[r], b[r]);
        }
    }
}

fn decay_spec() -> RunSpec {
    RunSpec {
        t0: 0.0,
        end: End::T1(20.0),
        dt: 1.0,
        solver: SolverChoice::Default {
            rtol: Some(RTOL),
            atol: Some(ATOL),
        },
        max_steps: None,
        jumps: Jumps::Auto,
    }
}

fn spine_set() -> OutputSet {
    let mut set = OutputSet::new().with_observation(Observation::Exact);
    set.set("out", flow_mass("out"), true).unwrap();
    set.set(
        "inc",
        (flow_mass("out").integrate_intervals(IntegrateRule::Trapezoid) * param("rho")).rolling(
            7,
            RollingHow::Sum,
            false,
            None,
        ),
        true,
    )
    .unwrap();
    set
}

fn problem(set: &OutputSet, targets: &TargetSet, narrow: bool) -> Problem {
    let fixed: ParamValues = [(ParamPath::from_name("rho"), NdArray::scalar(1.0))]
        .into_iter()
        .collect();
    ProblemBuilder::new(&decay_model(), decay_spec())
        .outputs(set)
        .targets(targets)
        .narrow_saves(narrow)
        .free(vec![ParamPath::from_name("k")])
        .fixed(fixed)
        .y0(vec![1.0])
        .build()
        .unwrap()
}

fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

#[test]
fn empty_target_times_no_observation_path() {
    let set = spine_set();
    let targets = TargetSet::new(vec![Target::new("inc", &[], &[]).unwrap().with_likelihood(
        Likelihood::Poisson {
            aggregate: Aggregate::Sum,
        },
    )]);
    let narrow = problem(&set, &targets, true);
    let wide = problem(&set, &targets, false);
    assert!(!narrow.has_observation_path());
    let theta = [0.5];
    let (a, b) = (
        narrow.log_likelihood(&theta).unwrap(),
        wide.log_likelihood(&theta).unwrap(),
    );
    assert!(same_bits(a.value, b.value), "{a:?} vs {b:?}");
}

#[test]
fn mixed_spine_and_non_spine_no_observation_path() {
    let mut set = spine_set();
    set.set("rate", flow_mass("out"), true).unwrap();
    let targets = TargetSet::new(vec![
        Target::new("inc", &[7.0, 14.0], &[0.1, 0.2])
            .unwrap()
            .with_likelihood(Likelihood::Poisson {
                aggregate: Aggregate::Sum,
            }),
        Target::new("rate", &[7.0, 14.0], &[0.1, 0.2])
            .unwrap()
            .with_likelihood(Likelihood::Poisson {
                aggregate: Aggregate::Sum,
            }),
    ]);
    let p = problem(&set, &targets, true);
    assert!(!p.has_observation_path());
}

#[test]
fn duplicate_target_keys_keep_observation_path() {
    let set = spine_set();
    let targets = TargetSet::new(vec![
        Target::new("inc", &[7.0, 14.0], &[0.1, 0.2])
            .unwrap()
            .with_likelihood(Likelihood::Poisson {
                aggregate: Aggregate::Sum,
            }),
        Target::new("inc", &[21.0], &[0.3])
            .unwrap()
            .with_likelihood(Likelihood::Poisson {
                aggregate: Aggregate::Sum,
            }),
    ]);
    let narrow = problem(&set, &targets, true);
    let wide = problem(&set, &targets, false);
    assert!(narrow.has_observation_path());
    let theta = [0.5];
    let (a, b) = (
        narrow.log_likelihood(&theta).unwrap(),
        wide.log_likelihood(&theta).unwrap(),
    );
    assert!(same_bits(a.value, b.value), "{a:?} vs {b:?}");
}

#[test]
fn observation_path_planning_failure_falls_back() {
    // A NaN observation time makes `weights_for` fail while building the observation path.
    // SaveSchedule::new(full.plan(), run) is unreachable as a failure after the full path
    // built (same plan and run); this is a real construction failure that maps to Ok(None).
    let set = spine_set();
    let targets = TargetSet::new(vec![
        Target::new("inc", &[f64::NAN], &[1.0])
            .unwrap()
            .with_likelihood(Likelihood::Poisson {
                aggregate: Aggregate::Sum,
            }),
    ]);
    let p = problem(&set, &targets, true);
    assert!(!p.has_observation_path());
    let ev = p.evaluate(&[0.5]).unwrap();
    assert!(ev.outputs.contains_key("inc"));
    assert!(!ev.outputs["inc"].values.is_empty());
}
