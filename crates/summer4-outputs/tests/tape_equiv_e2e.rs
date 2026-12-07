//! Card A1b (performance track, `docs/specs/perf-phase-a.md` section 10.3): end-to-end exactness
//! of the default tape options against `TapeOptions::reference()` at L3, L4 and L5.
//!
//! For every exported case, both compiles must give bitwise-equal results (NaN equal to NaN):
//!
//! * **L3:** every raw save and the final state of every export run, the step record
//!   (`RunTape::solve_tape().step_times()`, `accepted_steps()`), the solver statistics and the
//!   parameter gradient through `SavedModel::vjp`; identical right-hand-side values must give
//!   identical steps.
//! * **L4:** every named output of the case's `OutputSet`, and the output's step statistics.
//! * **L5:** `log_likelihood` and `log_likelihood_and_grad` at every L5 point of P7, P9_linear,
//!   P9_smooth and P9_linear_jumps.
//!
//! Cases skip with a message when `parity/refs` is absent.
mod common;
#[path = "common/p9.rs"]
mod p9;

use indexmap::IndexMap;
use summer4_expr::{compartments, flow_mass, output_ref};
use summer4_model::{
    CompileOptions, End, ModelError, PlanOptions, RunSpec, SavePlan, SolverChoice, TapeOptions,
    expand,
};
use summer4_outputs::{OutputSet, ProblemBuilder};
use summer4_parity::npz::{get1, open_case};
use summer4_parity::outputs::{l4_names, load_output_refs, run_jumps, run_params, tsit5_run};
use summer4_parity::plans::ladder_cases;
use summer4_parity::{prop, sel};
use summer4_taxonomy::Side;

fn fast() -> CompileOptions {
    CompileOptions::default()
}

fn reference() -> CompileOptions {
    CompileOptions {
        tape: TapeOptions::reference(),
        ..CompileOptions::default()
    }
}

fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn assert_same(label: &str, what: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}: {what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(same_bits(*x, *y), "{label}: {what}[{i}]: {x:e} vs {y:e}");
    }
}

fn assert_same_scalar(label: &str, what: &str, a: f64, b: f64) {
    assert!(same_bits(a, b), "{label}: {what}: {a:e} vs {b:e}");
}

// ---- L3 ----------------------------------------------------------------------------------------

/// Everything one run of `case` gives that the comparison reads.
struct L3Run {
    saves: Vec<(String, Vec<f64>, Vec<f64>)>,
    y_final: Vec<f64>,
    status: summer4_solve::Status,
    stats: summer4_solve::Stats,
    step_times: Vec<f64>,
    accepted: usize,
    sol_stats: summer4_solve::Stats,
    /// Parameter gradient of unit-ish save cotangents; `None` when hard conditions refuse.
    p_bar: Option<Vec<f64>>,
}

fn l3_runs(case: &str, opts: &CompileOptions) -> Vec<(String, L3Run)> {
    let Some((meta, mut npz)) = open_case(case) else {
        return vec![];
    };
    let ladder = ladder_cases().into_iter().find(|c| c.case == case).unwrap();
    let cm = ladder.model.compile(opts).unwrap();
    let full = expand(&cm, &ladder.plan).unwrap();
    let mut out = Vec::new();
    for run in meta["runs"].as_array().unwrap() {
        let name = run["name"].as_str().unwrap();
        let sv = &run["solver"];
        let (solver, end) = match sv["name"].as_str().unwrap() {
            "euler" => (
                SolverChoice::Euler,
                End::Steps(sv["steps"].as_u64().unwrap() as usize),
            ),
            "tsit5" => (
                SolverChoice::Default {
                    rtol: Some(sv["controller"]["rtol"].as_f64().unwrap()),
                    atol: Some(sv["controller"]["atol"].as_f64().unwrap()),
                },
                End::T1(sv["t1"].as_f64().unwrap()),
            ),
            other => {
                eprintln!("skipping {case}/{name}: solver {other} is not available");
                continue;
            }
        };
        let spec = RunSpec {
            t0: sv["t0"].as_f64().unwrap(),
            end,
            dt: sv["dt"].as_f64().unwrap(),
            solver,
            max_steps: None,
            // Exactly the jump times summer4 used for this reference (parity rule, D-sj-1).
            jumps: run_jumps(run),
        };
        let keys: Vec<String> = run["outputs"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|o| o["level"] == "L3")
            .map(|o| o["key"].as_str().unwrap().to_string())
            .collect();
        let mut plan = SavePlan::everything();
        for key in &keys {
            let ts = get1::<f64>(&mut npz, &format!("L3.{name}.{key}.times")).unwrap();
            plan = plan.with_ts(key, full.requests[key.as_str()].what.clone(), &ts);
        }
        let sm = cm.plan_saves(&plan, &PlanOptions::default()).unwrap();
        let p = sm
            .params()
            .flatten(&run_params(run), summer4_expr::ExtraParams::Ignore)
            .unwrap();
        let prep = match sm.prepare(&p, None) {
            Ok(prep) => prep,
            Err(ModelError::NoInitialPopulation) => {
                let y0 = get1::<f64>(&mut npz, &format!("L1.{name}.y0")).unwrap();
                sm.prepare(&p, Some(&y0)).unwrap()
            }
            Err(e) => panic!("{case}/{name}: {e}"),
        };
        let (res, tape) = sm
            .run_with_tape(prep, &spec)
            .unwrap_or_else(|e| panic!("{case}/{name}: {e}"));
        let mut s_bar: IndexMap<std::sync::Arc<str>, Vec<f64>> = IndexMap::new();
        for (k, s) in &res.saves {
            let mut sb = vec![0.0; s.values.len()];
            for (i, slot) in sb.iter_mut().enumerate() {
                *slot = 1.0 + 0.001 * (i % 97) as f64;
            }
            s_bar.insert(k.clone(), sb);
        }
        let p_bar = match sm.vjp(&tape, &s_bar, &[]) {
            Ok(g) => Some(g.p_bar),
            Err(ModelError::HardConditionsRefused { .. }) => None,
            Err(e) => panic!("{case}/{name}: vjp: {e}"),
        };
        let saves = res
            .saves
            .iter()
            .map(|(k, s)| (k.to_string(), s.ts.to_vec(), s.values.clone()))
            .collect();
        out.push((
            name.to_string(),
            L3Run {
                saves,
                y_final: res.y_final.clone(),
                status: res.status,
                stats: res.stats,
                step_times: tape.solve_tape().step_times().to_vec(),
                accepted: tape.solve_tape().accepted_steps(),
                sol_stats: tape.solution().stats,
                p_bar,
            },
        ));
    }
    out
}

fn check_l3(case: &str) {
    if open_case(case).is_none() {
        eprintln!("skipping {case}: parity/refs lacks the case");
        return;
    }
    let a = l3_runs(case, &fast());
    let b = l3_runs(case, &reference());
    assert_eq!(a.len(), b.len(), "{case}: run count");
    assert!(!a.is_empty(), "{case}: no runs compared");
    for ((name, x), (_, y)) in a.iter().zip(&b) {
        let label = format!("L3 {case}/{name}");
        assert_eq!(x.status, y.status, "{label}: status");
        assert_eq!(x.stats, y.stats, "{label}: stats");
        assert_eq!(x.sol_stats, y.sol_stats, "{label}: solution stats");
        assert_eq!(x.accepted, y.accepted, "{label}: accepted steps");
        assert_same(&label, "step times", &x.step_times, &y.step_times);
        assert_same(&label, "final state", &x.y_final, &y.y_final);
        assert_eq!(x.saves.len(), y.saves.len(), "{label}: save count");
        for ((k, ts_x, v_x), (k2, ts_y, v_y)) in x.saves.iter().zip(&y.saves) {
            assert_eq!(k, k2, "{label}: save keys");
            assert_same(&label, &format!("{k} times"), ts_x, ts_y);
            assert_same(&label, &format!("{k} values"), v_x, v_y);
        }
        match (&x.p_bar, &y.p_bar) {
            (None, None) => {}
            (Some(px), Some(py)) => assert_same(&label, "p_bar", px, py),
            _ => panic!("{label}: p_bar presence mismatch"),
        }
        if case == "P9_linear_jumps" {
            assert!(x.stats.jumps > 0, "{label}: expected jumps > 0");
        }
        println!(
            "{label}: {} saves, {} accepted steps: identical",
            x.saves.len(),
            x.accepted
        );
    }
}

macro_rules! l3_test {
    ($name:ident, $($case:literal),+) => {
        #[test]
        fn $name() {
            $(check_l3($case);)+
        }
    };
}

l3_test!(l3_p1, "P1");
l3_test!(l3_p2, "P2");
l3_test!(l3_p3, "P3");
l3_test!(l3_p5a, "P5a");
l3_test!(l3_p5b, "P5b", "P5b_adjust");
l3_test!(l3_p6, "P6_proportionate", "P6_assortative");
l3_test!(l3_p7, "P7");
l3_test!(l3_p9, "P9_linear", "P9_smooth");
l3_test!(l3_p9_jumps, "P9_linear_jumps");

// ---- L4 ----------------------------------------------------------------------------------------

/// The `OutputSet` of each case with L4 exports (as `parity_l4.rs`).
fn outputs_for(case: &str) -> OutputSet {
    let mut o = OutputSet::new();
    match case {
        "P3" => {
            for f in [
                "prey_birth",
                "prey_death",
                "predation",
                "predator_birth",
                "predator_death",
            ] {
                o.set(f, flow_mass(f).total(), true).unwrap();
            }
        }
        "P5a" => {
            let state = prop("state", &["S", "I", "R"]);
            o.set("infectious", compartments(Some(sel(&state, "I"))), true)
                .unwrap();
            o.set(
                "infectious_by_age",
                output_ref("infectious").sum_by(&["age"]),
                true,
            )
            .unwrap();
            o.set("infectious_total", output_ref("infectious").total(), true)
                .unwrap();
            o.set(
                "population_by_age",
                compartments(None).sum_by(&["age"]),
                true,
            )
            .unwrap();
            o.set(
                "prevalence_by_age",
                output_ref("infectious_by_age") / output_ref("population_by_age"),
                true,
            )
            .unwrap();
            o.set(
                "incidence_by_age",
                flow_mass("infection").sum_by_side(&["age"], Side::Dest),
                true,
            )
            .unwrap();
            o.set(
                "infected_so_far",
                output_ref("incidence_by_age").cumulative_integral(None, None),
                true,
            )
            .unwrap();
        }
        "P5b" | "P5b_adjust" => {
            let stage = prop("stage", &["incipient", "active", "cleared"]);
            o.set(
                "progression_by_focus",
                flow_mass("progression").sum_by_side(&["focus"], Side::Dest),
                true,
            )
            .unwrap();
            o.set(
                "active_by_focus",
                compartments(Some(sel(&stage, "active"))).sum_by(&["focus"]),
                true,
            )
            .unwrap();
        }
        "P6_proportionate" | "P6_assortative" => {
            o.set(
                "infection_by_age_source",
                flow_mass("infection").sum_by_side(&["age"], Side::Source),
                true,
            )
            .unwrap();
        }
        "P7" => {
            o.set("new_infections", flow_mass("infection").total(), true)
                .unwrap();
        }
        "P9_linear" | "P9_linear_jumps" | "P9_smooth" => return p9::output_set(16),
        _ => unreachable!(),
    }
    o
}

/// Every named output of the case's first run with L4 exports, plus the step statistics.
fn l4_eval(case: &str, opts: &CompileOptions) -> Vec<(String, Vec<f64>, Vec<f64>)> {
    let (meta, mut npz) = open_case(case).unwrap();
    let ladder = ladder_cases().into_iter().find(|c| c.case == case).unwrap();
    let cm = ladder.model.compile(opts).unwrap();
    let set = outputs_for(case);
    let mut rows = Vec::new();
    for run in meta["runs"].as_array().unwrap() {
        let name = run["name"].as_str().unwrap();
        let names = l4_names(run);
        if names.is_empty() {
            continue;
        }
        let (spec, _) = tsit5_run(run);
        let first = load_output_refs(&mut npz, name, &names[0]).unwrap();
        let mut b = ProblemBuilder::new(&cm, spec)
            .outputs(&set)
            .base(SavePlan::default().grid(&first.times))
            .fixed(run_params(run));
        if case == "P3" {
            b = b.y0(get1::<f64>(&mut npz, &format!("L1.{name}.y0")).unwrap());
        }
        let ev = b.build().unwrap().evaluate(&[]).unwrap();
        let st = ev.raw.stats;
        rows.push((
            format!("{name}/stats"),
            vec![st.accepted as f64, st.rejected as f64, st.rhs_evals as f64],
            vec![],
        ));
        for out_name in &names {
            let out = ev
                .outputs
                .get(out_name.as_str())
                .unwrap_or_else(|| panic!("{case}/{name}: no output {out_name}"));
            rows.push((
                format!("{name}/{out_name}"),
                out.array().to_vec(),
                out.meta.times.values.to_vec(),
            ));
        }
    }
    rows
}

fn check_l4(case: &str) {
    if open_case(case).is_none() {
        eprintln!("skipping {case}: parity/refs lacks the case");
        return;
    }
    let a = l4_eval(case, &fast());
    let b = l4_eval(case, &reference());
    assert_eq!(a.len(), b.len(), "{case}: output count");
    assert!(!a.is_empty(), "{case}: no outputs compared");
    for ((k, v_x, t_x), (_, v_y, t_y)) in a.iter().zip(&b) {
        let label = format!("L4 {case}/{k}");
        assert_same(&label, "values", v_x, v_y);
        assert_same(&label, "times", t_x, t_y);
    }
    println!("L4 {case}: {} entries identical", a.len());
}

macro_rules! l4_test {
    ($name:ident, $($case:literal),+) => {
        #[test]
        fn $name() {
            $(check_l4($case);)+
        }
    };
}

l4_test!(l4_p3, "P3");
l4_test!(l4_p5a, "P5a");
l4_test!(l4_p5b, "P5b", "P5b_adjust");
l4_test!(l4_p6, "P6_proportionate", "P6_assortative");
l4_test!(l4_p7, "P7");
l4_test!(l4_p9, "P9_linear", "P9_smooth");

// ---- L5 ----------------------------------------------------------------------------------------

#[test]
fn l5_p7() {
    let (Some(mut a), Some(b)) = (
        common::load_p7_with(&fast()),
        common::load_p7_with(&reference()),
    ) else {
        eprintln!("skipping P7 L5: parity/refs absent");
        return;
    };
    let theta = get1::<f64>(&mut a.npz, "L5.theta").unwrap();
    let (ta, tb) = (a.poisson_targets(), b.poisson_targets());
    let (pa, pb) = (
        a.problem(&ta, a.spec.clone()),
        b.problem(&tb, b.spec.clone()),
    );
    for i in 0..theta.len() {
        let th = &theta[i..=i];
        let label = format!("L5 P7 theta {}", th[0]);
        let (la, lb) = (
            pa.log_likelihood(th).unwrap(),
            pb.log_likelihood(th).unwrap(),
        );
        assert_same_scalar(&label, "log_likelihood", la.value, lb.value);
        assert_eq!(la.status, lb.status, "{label}: status");
        let (va, ga, sa) = pa.log_likelihood_and_grad(th).unwrap();
        let (vb, gb, sb) = pb.log_likelihood_and_grad(th).unwrap();
        assert_same_scalar(&label, "value of _and_grad", va, vb);
        assert_same(&label, "grad", &ga, &gb);
        assert_eq!(sa, sb, "{label}: grad status");
    }
}

fn l5_p9(case: &str) {
    let (Some(mut a), Some(b)) = (
        p9::load_with(case, &fast()),
        p9::load_with(case, &reference()),
    ) else {
        return;
    };
    let (pa, pb) = (a.problem(a.spec.clone()), b.problem(b.spec.clone()));
    for i in 0..a.points.len() {
        let theta = a.row("L5.theta", i);
        let label = format!("L5 {case}/{}", a.points[i]);
        let (la, lb) = (
            pa.log_likelihood(&theta).unwrap(),
            pb.log_likelihood(&theta).unwrap(),
        );
        assert_same_scalar(&label, "log_likelihood", la.value, lb.value);
        assert_eq!(la.status, lb.status, "{label}: status");
        let (va, ga, sa) = pa.log_likelihood_and_grad(&theta).unwrap();
        let (vb, gb, sb) = pb.log_likelihood_and_grad(&theta).unwrap();
        assert_same_scalar(&label, "value of _and_grad", va, vb);
        assert_same(&label, "grad", &ga, &gb);
        assert_eq!(sa, sb, "{label}: grad status");
    }
}

#[test]
fn l5_p9_linear() {
    l5_p9("P9_linear");
}

#[test]
fn l5_p9_smooth() {
    l5_p9("P9_smooth");
}

#[test]
fn l5_p9_linear_jumps() {
    l5_p9("P9_linear_jumps");
}

/// Exact-observation `P9_linear` (spec cumulative-outputs.md section 6.4): the default compile
/// and `TapeOptions::reference()` agree bitwise on the log-likelihood and its gradient, with the
/// mode set explicitly.
#[test]
fn l5_p9_linear_exact() {
    use summer4_expr::ParamPath;
    use summer4_outputs::Observation;
    let case = "P9_linear";
    let (Some(mut a), Some(b)) = (
        p9::load_with(case, &fast()),
        p9::load_with(case, &reference()),
    ) else {
        return;
    };
    let exact = |c: &p9::P9Case| {
        ProblemBuilder::new(&c.cm, c.spec.clone())
            .outputs(&c.set)
            .observation(Observation::Exact)
            .targets(&c.targets)
            .free(c.sites.iter().map(|s| ParamPath::from_name(s)).collect())
            .build()
            .unwrap()
    };
    let (pa, pb) = (exact(&a), exact(&b));
    assert!(pa.has_observation_path() && pb.has_observation_path());
    for i in 0..a.points.len() {
        let theta = a.row("L5.theta", i);
        let label = format!("L5 exact {case}/{}", a.points[i]);
        let (la, lb) = (
            pa.log_likelihood(&theta).unwrap(),
            pb.log_likelihood(&theta).unwrap(),
        );
        assert_same_scalar(&label, "log_likelihood", la.value, lb.value);
        assert_eq!(la.status, lb.status, "{label}: status");
        let (va, ga, sa) = pa.log_likelihood_and_grad(&theta).unwrap();
        let (vb, gb, sb) = pb.log_likelihood_and_grad(&theta).unwrap();
        assert_same_scalar(&label, "value of _and_grad", va, vb);
        assert_same(&label, "grad", &ga, &gb);
        assert_eq!(sa, sb, "{label}: grad status");
    }
}
