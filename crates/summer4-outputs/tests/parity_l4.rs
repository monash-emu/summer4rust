//! Card O3: L4 (named outputs) and the forward log-likelihood (P7), judged by decision 0005.
//!
//! For every exported `OutputSet` output of P3 (flows), P5a, P5b, P5b_adjust, P6 (both) and P7:
//! * accuracy against the high-accuracy truth is no worse than summer4's
//!   (`err_rust <= max(1.5 * err_summer4, floor)`);
//! * agreement with summer4 within `10 * (atol + rtol * |y|)`.
//!
//! Run with `-- --nocapture` for the per-output table. Cases skip with a message when
//! `parity/refs` is absent.

#[path = "common/p9.rs"]
mod p9;

use summer4_expr::ParamPath;
use summer4_expr::{compartments, constant, flow_mass, output_ref};
use summer4_model::{CompileOptions, RunSpec, SavePlan};
use summer4_outputs::likelihood::{Aggregate, FAILURE_LOGLIK, Likelihood, LogLikStatus};
use summer4_outputs::{Observation, OutputSet, ProblemBuilder, Target, TargetSet};
use summer4_parity::equivalence::assert_equivalent;
use summer4_parity::npz::{get1, open_case};
use summer4_parity::outputs::{l4_names, load_output_refs, run_params, tsit5_run};
use summer4_parity::plans::ladder_cases;
use summer4_parity::{prop, sel};
use summer4_taxonomy::Side;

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

/// The rows of `a` (`width` columns) whose entry in `keep_rows` is set.
fn take_rows(a: &[f64], width: usize, keep_rows: &[bool]) -> Vec<f64> {
    a.chunks(width)
        .zip(keep_rows)
        .filter(|(_, k)| **k)
        .flat_map(|(r, _)| r.iter().copied())
        .collect()
}

fn check_case(case: &str) -> Vec<String> {
    let Some((meta, mut npz)) = open_case(case) else {
        return vec![];
    };
    let ladder = ladder_cases().into_iter().find(|c| c.case == case).unwrap();
    let cm = ladder.model.compile(&CompileOptions::default()).unwrap();
    // The references are summer4's trapezoid: docs/specs/cumulative-outputs.md section 5.1.
    let set = outputs_for(case).with_observation(Observation::Trapezoid);
    let mut rows = Vec::new();
    for run in meta["runs"].as_array().unwrap() {
        let name = run["name"].as_str().unwrap();
        let names = l4_names(run);
        if names.is_empty() {
            continue;
        }
        let (spec, env) = tsit5_run(run);
        let first = load_output_refs(&mut npz, name, &names[0]).unwrap();
        let mut b = ProblemBuilder::new(&cm, spec)
            .outputs(&set)
            .base(SavePlan::default().grid(&first.times))
            .fixed(run_params(run));
        if case == "P3" {
            b = b.y0(get1::<f64>(&mut npz, &format!("L1.{name}.y0")).unwrap());
        }
        let problem = b.build().unwrap();
        let ev = problem.evaluate(&[]).unwrap();
        assert_eq!(
            ev.raw.status,
            summer4_solve::Status::Success,
            "{case}/{name}"
        );
        let with_jumps = summer4_parity::outputs::run_jump_ts(run);
        if let Some(want) = &with_jumps {
            assert_eq!(
                ev.raw.stats.jumps,
                want.len(),
                "{case}/{name}: jumps crossed"
            );
        }
        for out_name in &names {
            let refs = load_output_refs(&mut npz, name, out_name).unwrap();
            let out = ev
                .outputs
                .get(out_name.as_str())
                .unwrap_or_else(|| panic!("{case}/{name}: no output {out_name}"));
            assert_eq!(
                &*out.meta.times.values,
                &refs.times[..],
                "{case}/{name}/{out_name}: times"
            );
            let width = out.meta.cols();
            let label = format!("{case}/{name}/{out_name}");
            // Rolling outputs have NaN warm-up rows in summer4; skip them (P9 `cases_<g>`), and
            // require that summer4rust has the same NaN rows.
            let jax_nan: Vec<bool> = refs
                .jax
                .chunks(width)
                .map(|r| r.iter().any(|v| v.is_nan()))
                .collect();
            let rust_nan: Vec<bool> = out
                .array()
                .chunks(width)
                .map(|r| r.iter().any(|v| v.is_nan()))
                .collect();
            assert_eq!(jax_nan, rust_nan, "{label}: NaN warm-up rows");
            let (rust_v, jax_v, truth_v);
            let (rust, jax, truth, jax_err) = if jax_nan.iter().any(|b| *b) {
                let keep: Vec<bool> = jax_nan.iter().map(|b| !b).collect();
                rust_v = take_rows(out.array(), width, &keep);
                jax_v = take_rows(&refs.jax, width, &keep);
                truth_v = take_rows(&refs.truth, width, &keep);
                // The stored baseline may include NaN rows; recompute on the kept rows.
                let none: Option<&summer4_parity::equivalence::JaxError> = None;
                (&rust_v[..], &jax_v[..], &truth_v[..], none)
            } else {
                (
                    out.array(),
                    &refs.jax[..],
                    &refs.truth[..],
                    refs.jax_err.as_ref(),
                )
            };
            let r = assert_equivalent(&label, rust, jax, truth, width, jax_err, &env);
            if with_jumps.is_some() {
                // Spec jump-times 6.4: with jumps Rust is within 10 envelopes of the truth.
                assert!(
                    r.rust_env_ratio <= 10.0,
                    "{label}: error vs truth is {:.2} envelopes",
                    r.rust_env_ratio
                );
            }
            let steps = format!(
                "steps {}/{} vs {}/{}",
                ev.raw.stats.accepted,
                ev.raw.stats.rejected,
                run["stats"]["accepted"],
                run["stats"]["rejected"]
            );
            let labels = if width > 4 {
                format!("{} labels", out.labels().len())
            } else {
                format!("{:?}", out.labels())
            };
            rows.push(format!(
                "{label:<46} abs {:9.2e} / {:9.2e}  rel {:9.2e} / {:9.2e}  env {:6.2} / agree {:8.2e}  {steps}  labels {labels}",
                r.rust_max_abs,
                r.jax_max_abs,
                r.rust_max_rel,
                r.jax_max_rel,
                r.rust_env_ratio,
                r.agree_ratio,
            ));
        }
    }
    println!("L4 {case}: max error against truth (rust / summer4), envelope ratios");
    for r in &rows {
        println!("  {r}");
    }
    rows
}

#[test]
fn l4_p3_flows() {
    check_case("P3");
}

#[test]
fn l4_p5a() {
    check_case("P5a");
}

#[test]
fn l4_p5b() {
    check_case("P5b");
}

#[test]
fn l4_p5b_adjust() {
    check_case("P5b_adjust");
}

#[test]
fn l4_p6_proportionate() {
    check_case("P6_proportionate");
}

#[test]
fn l4_p6_assortative() {
    check_case("P6_assortative");
}

#[test]
fn l4_p9_linear() {
    check_case("P9_linear");
}

#[test]
fn l4_p9_linear_jumps() {
    check_case("P9_linear_jumps");
}

#[test]
fn l4_p9_smooth() {
    check_case("P9_smooth");
}

// ---- P7: the forward log-likelihood ------------------------------------------------------

fn p7_problem<'a>(
    cm: &'a summer4_model::CompiledModel,
    set: &'a OutputSet,
    targets: &'a TargetSet,
    spec: RunSpec,
) -> summer4_outputs::Problem {
    ProblemBuilder::new(cm, spec)
        .outputs(set)
        .targets(targets)
        .free(vec![ParamPath::from_name("contact_rate")])
        .build()
        .unwrap()
}

#[test]
fn l5_p7_forward_log_likelihood() {
    let Some((meta, mut npz)) = open_case("P7") else {
        return;
    };
    let ladder = ladder_cases().into_iter().find(|c| c.case == "P7").unwrap();
    let cm = ladder.model.compile(&CompileOptions::default()).unwrap();
    let set = outputs_for("P7");
    let obs_t = get1::<f64>(&mut npz, "L5.obs_times").unwrap();
    let obs_v = get1::<f64>(&mut npz, "L5.obs_values").unwrap();
    let targets = TargetSet::new(vec![
        Target::new("new_infections", &obs_t, &obs_v)
            .unwrap()
            .with_likelihood(Likelihood::Poisson {
                aggregate: Aggregate::Sum,
            }),
    ]);
    let run = &meta["runs"][0];
    let (spec, env) = tsit5_run(run);
    let problem = p7_problem(&cm, &set, &targets, spec.clone());
    assert_eq!(problem.n_free(), 1);
    let theta = get1::<f64>(&mut npz, "L5.theta").unwrap();
    let jax = get1::<f64>(&mut npz, "L5.log_likelihood").unwrap();
    let truth = get1::<f64>(&mut npz, "TRUTH.L5.log_likelihood").unwrap();
    let jax_err = get1::<f64>(&mut npz, "TRUTH.L5.err_log_likelihood").unwrap();
    assert_eq!(theta.len(), 3);
    println!(
        "P7 forward log-likelihood (theta, rust, summer4, truth, |rust-truth|, |summer4-truth|, agree ratio)"
    );
    for i in 0..3 {
        let ll = problem.log_likelihood(&theta[i..=i]).unwrap();
        assert_eq!(ll.status, LogLikStatus::Ok);
        let e_rust = (ll.value - truth[i]).abs();
        let floor = env.atol + env.rtol * truth[i].abs();
        let agree = (ll.value - jax[i]).abs() / (env.atol + env.rtol * jax[i].abs());
        println!(
            "  theta {:.1}: {:.10} {:.10} {:.10}  {:9.2e} {:9.2e}  agree {:.2}",
            theta[i], ll.value, jax[i], truth[i], e_rust, jax_err[i], agree
        );
        assert!(
            e_rust <= (1.5 * jax_err[i]).max(floor),
            "theta {}: error {e_rust:e} against the truth exceeds max(1.5 x summer4's {:e}, floor {floor:e})",
            theta[i],
            jax_err[i]
        );
        assert!(
            agree <= env.k,
            "theta {}: rust {} vs summer4 {} is {agree:.2} x the envelope",
            theta[i],
            ll.value,
            jax[i]
        );
    }
    // The export vectors agree with the direct value.
    let mut out = [0.0];
    let ok = problem.forward(&theta[1..=1], &mut out).unwrap();
    assert!(ok);
    assert_eq!(out[0], problem.log_likelihood(&theta[1..=1]).unwrap().value);
}

#[test]
fn failed_solve_gives_the_failure_value_and_status() {
    let Some((meta, mut npz)) = open_case("P7") else {
        return;
    };
    let ladder = ladder_cases().into_iter().find(|c| c.case == "P7").unwrap();
    let cm = ladder.model.compile(&CompileOptions::default()).unwrap();
    let set = outputs_for("P7");
    let obs_t = get1::<f64>(&mut npz, "L5.obs_times").unwrap();
    let obs_v = get1::<f64>(&mut npz, "L5.obs_values").unwrap();
    let targets = TargetSet::new(vec![
        Target::new("new_infections", &obs_t, &obs_v)
            .unwrap()
            .with_likelihood(Likelihood::Poisson {
                aggregate: Aggregate::Sum,
            }),
    ]);
    let (mut spec, _) = tsit5_run(&meta["runs"][0]);
    spec.max_steps = Some(5);
    let problem = p7_problem(&cm, &set, &targets, spec);
    let ll = problem.log_likelihood(&[0.5]).unwrap();
    assert_eq!(ll.value, FAILURE_LOGLIK);
    assert!(matches!(ll.status, LogLikStatus::SolverFailed(_)));
    let mut out = [0.0];
    assert!(!problem.forward(&[0.5], &mut out).unwrap());
    assert_eq!(out[0], FAILURE_LOGLIK);
}

// ---- OutputSet semantics that need no references -----------------------------------------

#[test]
fn bindings_plan_topo_and_errors() {
    let mut o = OutputSet::new();
    assert!(o.set("", flow_mass("f"), true).is_err());
    let e = o.set("c", constant(2.0), true).unwrap_err();
    assert!(e.to_string().contains("is a constant"), "{e}");
    o.set("a", flow_mass("f").total(), true).unwrap();
    o.set("b", output_ref("a") * 2.0, true).unwrap();
    o.set("a2", flow_mass("f").total(), false).unwrap();
    // a and a2 read the same quantity: one binding, keyed by the first name.
    let b = o.bindings();
    assert_eq!(b.len(), 1);
    assert_eq!(&*b[0].1, "a");
    assert_eq!(o.kept().len(), 2);
    let plan = o.plan(&SavePlan::default()).unwrap();
    assert_eq!(plan.requests.len(), 1);
    // A different quantity under a taken key is refused.
    let base = SavePlan::default().with("a", flow_mass("g").leaves()[0].clone());
    assert!(
        o.plan(&base)
            .unwrap_err()
            .to_string()
            .contains("OutputSet save key 'a' is already")
    );
    // Cycles and missing names.
    let mut c = OutputSet::new();
    c.set("x", output_ref("y"), true).unwrap();
    c.set("y", output_ref("x"), true).unwrap();
    assert_eq!(
        c.topo().unwrap_err().to_string(),
        "OutputSet cycle: x -> y -> x."
    );
    let mut m = OutputSet::new();
    m.set("x", output_ref("nope"), true).unwrap();
    assert_eq!(
        m.topo().unwrap_err().to_string(),
        "OutputSet has no output 'nope'. Known: ['x']."
    );
    assert_eq!(
        o.get("zzz").unwrap_err().to_string(),
        "OutputSet has no output 'zzz'. Known: ['a', 'b', 'a2']."
    );
}

#[test]
fn aggregate_and_fan_out_naming() {
    let mut o = OutputSet::new();
    let e = o.aggregate("s", &[], true).unwrap_err();
    assert!(e.to_string().contains("needs at least one source"));
    let age = prop("age", &["young", "old"]);
    let state = prop("state", &["S", "I"]);
    let names = o
        .fan_out(
            "n",
            &compartments(None),
            &[vec![age.clone()], vec![age.clone(), state.clone()]],
            None,
            false,
            None,
            true,
        )
        .unwrap();
    let names: Vec<&str> = names.iter().map(|n| &**n).collect();
    assert_eq!(
        names,
        [
            "nXage_young",
            "nXage_old",
            "nXage_youngXstate_S",
            "nXage_youngXstate_I",
            "nXage_oldXstate_S",
            "nXage_oldXstate_I"
        ]
    );
    // hidden groupings
    assert!(!o.kept().iter().any(|k| k.contains('[')));
    // a template that does not name the grouping property gives duplicate names
    let dup = OutputSet::new()
        .fan_out(
            "n",
            &compartments(None),
            &[vec![age]],
            None,
            false,
            Some(&summer4_outputs::Naming::Suffix("X".into())),
            true,
        )
        .unwrap_err();
    assert!(
        dup.to_string().contains("name every grouping property"),
        "{dup}"
    );
}

#[test]
fn target_contribute_and_errors() {
    let t = Target::new("k", &[3.0, 1.0], &[1.0, 2.0]).unwrap();
    assert!(Target::new("k", &[1.0], &[1.0, 2.0]).is_err());
    let plan = SavePlan::default().with("a", flow_mass("f").leaves()[0].clone());
    let e = t.contribute(&plan).unwrap_err();
    assert!(
        e.to_string()
            .contains("is not in the save plan and no quantity was given. Known keys: ['a']."),
        "{e}"
    );
    let q = flow_mass("f").leaves()[0].clone();
    let p1 = t
        .clone()
        .with_quantity(q.clone())
        .contribute(&plan)
        .unwrap();
    assert_eq!(&*p1.requests["k"].ts.clone().unwrap(), &[3.0, 1.0]);
    let t2 = Target::new("k", &[2.0, 3.0], &[0.0, 0.0]).unwrap();
    let p2 = t2.contribute(&p1).unwrap();
    assert_eq!(&*p2.requests["k"].ts.clone().unwrap(), &[1.0, 2.0, 3.0]);
    // time-free source
    let series = summer4_outputs::Output::series(&[0.0, 1.0], &[1.0, 2.0]).unwrap();
    let tf = series.at(0.0).unwrap();
    let e = Target::new("k", &[0.0], &[1.0])
        .unwrap()
        .aligned_prediction(&tf)
        .unwrap_err();
    assert!(e.to_string().contains("names a time-free output"), "{e}");
}
