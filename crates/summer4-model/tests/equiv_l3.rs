//! Card M5b: the solve adapter, and L3 trajectory equivalence with summer4 (decision 0005).
//!
//! For every exported run of P1 (Euler), P2, P3, P5a, P5b, P5b_adjust, P6 (both) and P7 the model
//! is solved through `SavedModel::run` at the export's settings and every raw save is checked:
//!
//! * accuracy: `err_rust <= max(1.5 * err_summer4, floor)` against the high-accuracy truth;
//! * agreement: `|rust - summer4| <= 10 * (atol + rtol * |y|)`.
//!
//! Step counts are reported, never asserted. Run with `-- --nocapture` to see the per-case
//! table. Cases skip with a message when `parity/refs` is absent.
use std::sync::Arc;

use summer4_expr::post::Quantity;
use summer4_expr::{ExtraParams, NdArray, ParamPath, ParamValues};
use summer4_model::{
    CompileOptions, End, Jumps, ModelError, PlanOptions, RunSpec, SavePlan, SaveSchedule,
    SolverChoice, expand,
};
use summer4_parity::equivalence::{Envelope, JaxError, assert_equivalent};
use summer4_parity::models::p2;
use summer4_parity::npz::*;
use summer4_parity::outputs::{run_jump_ts, run_jumps, tsit5_run};
use summer4_parity::p9::{BetaShape, beta, p9};
use summer4_parity::plans::{comp, ladder_cases};
use summer4_solve::{Method, Status, StepControl};

// ---- L3 equivalence against the exports ------------------------------------------------------

fn params_of(run: &serde_json::Value) -> ParamValues {
    run["params"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| {
            (
                ParamPath::from_name(k),
                NdArray::scalar(v.as_f64().unwrap()),
            )
        })
        .collect()
}

fn flat(npz: &mut Npz, key: &str) -> Vec<f64> {
    get1::<f64>(npz, key).unwrap_or_else(|| panic!("{key} missing"))
}

fn check_case(case: &str) {
    let Some((meta, mut npz)) = open_case(case) else {
        return;
    };
    let ladder = ladder_cases().into_iter().find(|c| c.case == case).unwrap();
    let cm = ladder.model.compile(&CompileOptions::default()).unwrap();
    let full = expand(&cm, &ladder.plan).unwrap();
    let mut rows = Vec::new();
    for run in meta["runs"].as_array().unwrap() {
        let name = run["name"].as_str().unwrap();
        let sv = &run["solver"];
        let (solver, end, env) = match sv["name"].as_str().unwrap() {
            "euler" => (
                SolverChoice::Euler,
                End::Steps(sv["steps"].as_u64().unwrap() as usize),
                // No controller: summer4 and summer4rust run the same fixed-step map, so they
                // agree far inside L3's Euler tolerance (rtol 1e-10, spec section 9.1).
                Envelope {
                    rtol: 1e-10,
                    atol: 1e-12,
                    k: 10.0,
                },
            ),
            "tsit5" => {
                let (rtol, atol) = (
                    sv["controller"]["rtol"].as_f64().unwrap(),
                    sv["controller"]["atol"].as_f64().unwrap(),
                );
                (
                    SolverChoice::Default {
                        rtol: Some(rtol),
                        atol: Some(atol),
                    },
                    End::T1(sv["t1"].as_f64().unwrap()),
                    Envelope::solver(rtol, atol),
                )
            }
            other => {
                eprintln!("skipping {case}/{name}: solver {other} is not available (D7/D20)");
                continue;
            }
        };
        let spec = RunSpec {
            t0: sv["t0"].as_f64().unwrap(),
            end,
            dt: sv["dt"].as_f64().unwrap(),
            solver,
            max_steps: None,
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
            let ts = flat(&mut npz, &format!("L3.{name}.{key}.times"));
            plan = plan.with_ts(key, full.requests[key.as_str()].what.clone(), &ts);
        }
        let sm = cm.plan_saves(&plan, &PlanOptions::default()).unwrap();
        // summer4's own `max_steps` rule is the schedule's default.
        if let Some(m) = sv["max_steps"].as_u64() {
            let sched = SaveSchedule::new(sm.plan(), &spec).unwrap();
            assert_eq!(sched.solve.max_steps as u64, m, "{case}/{name}: max_steps");
        }
        let p = sm
            .params()
            .flatten(&params_of(run), ExtraParams::Ignore)
            .unwrap();
        // The model's own initial population when it has one (P3 is exported from an explicit y0).
        let prep = match sm.prepare(&p, None) {
            Ok(prep) => prep,
            Err(ModelError::NoInitialPopulation) => {
                let y0 = flat(&mut npz, &format!("L1.{name}.y0"));
                sm.prepare(&p, Some(&y0)).unwrap()
            }
            Err(e) => panic!("{case}/{name}: {e}"),
        };
        let res = sm.run(&prep, &spec).unwrap();
        assert_eq!(res.status, Status::Success, "{case}/{name}");
        assert_eq!(res.saves.len(), keys.len());
        // Spec jump-times 4.4 / 6.4: a run with jumps uses exactly the times summer4 used.
        let jump_ts = run_jump_ts(run);
        if let Some(want) = &jump_ts {
            let got = cm
                .jump_plan(&prep, spec.t0, sv["t1"].as_f64().unwrap())
                .times;
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(want), "{case}/{name}: jump plan");
            assert_eq!(want.len(), 14, "{case}/{name}: summer4's jump count");
            assert_eq!(res.stats.jumps, 14, "{case}/{name}: jumps crossed");
        }
        let jax_steps = format!(
            "{}/{}",
            run["stats"]["accepted"]
                .as_u64()
                .map_or("-".into(), |v| v.to_string()),
            run["stats"]["rejected"]
                .as_u64()
                .map_or("-".into(), |v| v.to_string()),
        );
        let rust_steps = format!("{}/{}", res.stats.accepted, res.stats.rejected);

        let mut checks: Vec<(String, Vec<f64>, usize, Option<JaxError>)> = Vec::new();
        for key in &keys {
            let save = &res.saves[key.as_str()];
            let ts = flat(&mut npz, &format!("L3.{name}.{key}.times"));
            assert_eq!(&*save.ts, &ts[..], "{case}/{name}/{key}: save times");
            let jax_err = get1::<f64>(&mut npz, &format!("TRUTH.{name}.err.saves.{key}.max_abs"))
                .zip(get1::<f64>(
                    &mut npz,
                    &format!("TRUTH.{name}.err.saves.{key}.max_rel"),
                ))
                .map(|(max_abs, max_rel)| JaxError { max_abs, max_rel });
            checks.push((key.clone(), save.values.clone(), save.width, jax_err));
        }
        checks.push((
            "final_state".into(),
            res.y_final.clone(),
            res.y_final.len(),
            None,
        ));
        for (key, rust, width, jax_err) in checks {
            let (jk, tk) = if key == "final_state" {
                (
                    format!("L3.{name}.final_state"),
                    format!("TRUTH.{name}.final_state"),
                )
            } else {
                (
                    format!("L3.{name}.{key}"),
                    format!("TRUTH.{name}.saves.{key}"),
                )
            };
            let (jax, truth) = (flat(&mut npz, &jk), flat(&mut npz, &tk));
            let label = format!("{case}/{name}/{key}");
            let r = assert_equivalent(&label, &rust, &jax, &truth, width, jax_err.as_ref(), &env);
            if jump_ts.is_some() && (key == "compartments" || key == "onset") {
                // Spec 6.4: with jumps Rust is as accurate as the smooth case (about 2 envelopes).
                assert!(
                    r.rust_env_ratio <= 10.0,
                    "{label}: error vs truth is {:.2} envelopes",
                    r.rust_env_ratio
                );
            }
            if jump_ts.is_some() {
                // Spec 6.4 (D-sj-1 c): Rust with jumps against summer4's jumps-off run of
                // `P9_linear`; reported only.
                if let Some((_, mut off)) = open_case("P9_linear")
                    && let Some(off_vals) = get1::<f64>(&mut off, &jk)
                {
                    let agree_off = rust
                        .iter()
                        .zip(&off_vals)
                        .map(|(a, b)| (a - b).abs() / (env.atol + env.rtol * b.abs()))
                        .fold(0.0_f64, f64::max);
                    println!(
                        "  REPORT {label}: agreement with summer4 jumps-off (P9_linear): {agree_off:.1} envelopes"
                    );
                }
            }
            rows.push(format!(
                "{label:<46} abs {:9.2e} / {:9.2e}  rel {:9.2e} / {:9.2e}  env {:6.2} / agree {:8.2e}  steps {rust_steps} vs {jax_steps}",
                r.rust_max_abs, r.jax_max_abs, r.rust_max_rel, r.jax_max_rel, r.rust_env_ratio, r.agree_ratio
            ));
        }
    }
    println!(
        "L3 {case}: max error against truth (rust / summer4), envelope ratios, accepted/rejected steps (rust vs summer4)"
    );
    for r in rows {
        println!("  {r}");
    }
}

#[test]
fn l3_p1() {
    check_case("P1");
}

#[test]
fn l3_p2() {
    check_case("P2");
}

#[test]
fn l3_p3() {
    check_case("P3");
}

#[test]
fn l3_p5a() {
    check_case("P5a");
}

#[test]
fn l3_p5b() {
    check_case("P5b");
    check_case("P5b_adjust");
}

#[test]
fn l3_p6() {
    check_case("P6_proportionate");
    check_case("P6_assortative");
}

#[test]
fn l3_p7() {
    check_case("P7");
}

#[test]
fn l3_p9() {
    check_case("P9_linear");
    check_case("P9_linear_jumps");
    check_case("P9_smooth");
}

/// `BETA.<point>.{t,values}`: the transmission rate against plain JAX on `t = 0, 0.25, ..., 210`
/// at each L5 point, rtol 1e-13. Only `beta_t` is saved, so the check depends on time and the
/// parameters alone and no solver error enters.
#[test]
fn p9_beta_matches_plain_jax() {
    for shape in [BetaShape::Linear, BetaShape::Smooth] {
        let case = shape.case();
        let Some((meta, mut npz)) = open_case(case) else {
            continue;
        };
        let sites: Vec<String> = meta["p9"]["sites"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let points: Vec<String> = meta["p9"]["L5_points"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let theta = flat(&mut npz, "L5.theta");
        assert_eq!(theta.len(), points.len() * sites.len());
        let cm = p9(shape, 16).compile(&CompileOptions::default()).unwrap();
        let (spec, _) = tsit5_run(&meta["runs"][0]);
        let quantity = Quantity::SavedExpr {
            expr: beta(shape).node().clone(),
            over: None,
        };
        for (i, point) in points.iter().enumerate() {
            let ts = flat(&mut npz, &format!("BETA.{point}.t"));
            let want = flat(&mut npz, &format!("BETA.{point}.values"));
            let vals: ParamValues = sites
                .iter()
                .zip(&theta[i * sites.len()..(i + 1) * sites.len()])
                .map(|(k, v)| (ParamPath::from_name(k), NdArray::scalar(*v)))
                .collect();
            let plan = SavePlan::everything().with_ts("beta_t", quantity.clone(), &ts);
            let sm = cm.plan_saves(&plan, &PlanOptions::default()).unwrap();
            let p = sm.params().flatten(&vals, ExtraParams::Ignore).unwrap();
            let prep = sm.prepare(&p, None).unwrap();
            let res = sm.run(&prep, &spec).unwrap();
            assert_eq!(res.status, Status::Success, "{case}/{point}");
            let got = &res.saves["beta_t"];
            assert_eq!(got.values.len(), want.len());
            let mut worst = 0.0_f64;
            for (k, (g, w)) in got.values.iter().zip(&want).enumerate() {
                let rel = (g - w).abs() / w.abs();
                assert!(
                    rel <= 1e-13,
                    "{case}/{point}: beta(t = {}) = {g:e} vs {w:e} (rel {rel:e})",
                    ts[k]
                );
                worst = worst.max(rel);
            }
            println!(
                "BETA {case}/{point}: {} points, max rel {worst:.2e}",
                want.len()
            );
        }
    }
}

// ---- the save schedule -----------------------------------------------------------------------

fn spec(end: End, dt: f64) -> RunSpec {
    RunSpec {
        t0: 0.0,
        end,
        dt,
        solver: SolverChoice::Default {
            rtol: None,
            atol: None,
        },
        max_steps: None,
        jumps: Jumps::Off,
    }
}

fn plan_of(items: &[(&str, Option<&[f64]>)]) -> SavePlan {
    let mut plan = SavePlan::everything();
    for (k, ts) in items {
        plan = match ts {
            Some(ts) => plan.with_ts(k, comp(None), ts),
            None => plan.with(k, comp(None)),
        };
    }
    plan
}

#[test]
fn default_grid_is_t0_plus_dt_k() {
    let s = SaveSchedule::new(&plan_of(&[("a", None)]), &spec(End::T1(1.0), 0.1)).unwrap();
    assert_eq!(s.steps, 10);
    assert_eq!(s.default_ts.len(), 11);
    for (k, t) in s.default_ts.iter().enumerate() {
        assert_eq!(t.to_bits(), (0.0 + 0.1 * (k as f64)).to_bits());
    }
    assert_eq!(s.end, 1.0);
    assert_eq!(s.solve.max_steps, 4096);
    assert_eq!(s.solve.dt0, 0.1);
    assert!(matches!(s.solve.method, Method::Tsit5));
    assert!(matches!(s.solve.control, StepControl::Pid(_)));
    // Steps(n): the end is t0 + dt * n.
    let s = SaveSchedule::new(&plan_of(&[("a", None)]), &spec(End::Steps(30), 0.1)).unwrap();
    assert_eq!((s.steps, s.end), (30, 0.0 + 0.1 * 30.0));
}

#[test]
fn steps_round_half_to_even() {
    let n = |t1: f64| {
        SaveSchedule::new(&plan_of(&[("a", None)]), &spec(End::T1(t1), 1.0))
            .unwrap()
            .steps
    };
    // Python's round(): 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, 3.5 -> 4.
    assert_eq!([n(0.5), n(1.5), n(2.5), n(3.5)], [0, 2, 2, 4]);
}

#[test]
fn groups_are_bitwise_equal_times_in_first_appearance_order() {
    let a: &[f64] = &[0.0, 5.0, 10.0];
    let b: &[f64] = &[5.0, 10.0, 20.0];
    let plan = plan_of(&[("x", Some(a)), ("y", Some(b)), ("z", Some(a)), ("w", None)]);
    let s = SaveSchedule::new(&plan, &spec(End::T1(12.0), 4.0)).unwrap();
    let keys: Vec<Vec<&str>> = s
        .groups
        .iter()
        .map(|g| g.keys.iter().map(|k| &**k).collect())
        .collect();
    assert_eq!(keys, [vec!["x", "z"], vec!["y"], vec!["w"]]);
    // default grid 0, 4, 8, 12.
    assert_eq!(&*s.groups[2].ts, &[0.0, 4.0, 8.0, 12.0]);
    assert_eq!(
        s.unique,
        [0.0, 4.0, 5.0, 8.0, 10.0, 12.0, 20.0],
        "sorted, deduplicated union"
    );
    assert_eq!(s.groups[0].rows, [0, 2, 4]);
    assert_eq!(s.groups[1].rows, [2, 4, 6]);
    assert_eq!(s.groups[2].rows, [0, 1, 3, 5]);
    // The solve runs on to the latest save time and saves at the union.
    assert_eq!(s.t_end, 20.0);
    assert_eq!(s.solve.t1, 20.0);
    assert_eq!(s.solve.save_ts, s.unique);
    // max_steps follows the extended window: ceil(20 / 4) * 64 < 4096.
    assert_eq!(s.solve.max_steps, 4096);
}

#[test]
fn plan_grid_replaces_the_default_grid() {
    let plan = SavePlan::everything()
        .with("a", comp(None))
        .grid(&[0.0, 2.5]);
    let s = SaveSchedule::new(&plan, &spec(End::T1(10.0), 1.0)).unwrap();
    assert_eq!(&*s.default_ts, &[0.0, 2.5]);
    assert_eq!(s.t_end, 10.0);
}

#[test]
fn solver_choices_resolve_as_the_spec_table_says() {
    let named = |n: &str, rtol, atol| SolverChoice::Named {
        name: Arc::from(n),
        rtol,
        atol,
    };
    let pid = |c: StepControl| match c {
        StepControl::Pid(p) => (p.rtol, p.atol),
        StepControl::Constant => panic!("constant"),
        _ => panic!("unexpected control"),
    };
    let (m, c) = SolverChoice::Default {
        rtol: None,
        atol: None,
    }
    .resolve()
    .unwrap();
    assert_eq!((m, pid(c)), (Method::Tsit5, (1e-6, 1e-9)));
    let (m, c) = SolverChoice::Default {
        rtol: Some(1e-8),
        atol: None,
    }
    .resolve()
    .unwrap();
    assert_eq!((m, pid(c)), (Method::Tsit5, (1e-8, 1e-9)));
    let (m, c) = SolverChoice::Euler.resolve().unwrap();
    assert_eq!((m, c), (Method::Euler, StepControl::Constant));
    let (m, c) = named("tsit5", None, None).resolve().unwrap();
    assert_eq!((m, c), (Method::Tsit5, StepControl::Constant));
    let (m, c) = named("tsit5", Some(1e-5), None).resolve().unwrap();
    assert_eq!((m, pid(c)), (Method::Tsit5, (1e-5, 1e-6)));
    let (m, c) = named("tsit5", None, Some(1e-7)).resolve().unwrap();
    assert_eq!((m, pid(c)), (Method::Tsit5, (1e-3, 1e-7)));
    assert!(matches!(
        named("dopri5", None, None).resolve(),
        Err(ModelError::SolverNotInMvp { .. })
    ));
    assert!(matches!(
        named("heun", None, None).resolve(),
        Err(ModelError::SolverNotInMvp { .. })
    ));
    let e = named("rk4", None, None).resolve().unwrap_err();
    assert_eq!(
        e.to_string(),
        "Unknown solver 'rk4'. Known names: 'euler', 'heun', 'tsit5', 'dopri5'."
    );
    assert!(matches!(
        named("euler", Some(1e-6), None).resolve(),
        Err(ModelError::EulerWithTolerances)
    ));
}

#[test]
fn bad_dt_and_window_are_rejected() {
    let plan = plan_of(&[("a", None)]);
    let e = SaveSchedule::new(&plan, &spec(End::T1(1.0), 0.0)).unwrap_err();
    assert_eq!(e.to_string(), "dt must be > 0, got 0.0.");
    assert!(matches!(
        SaveSchedule::new(&plan, &spec(End::T1(1.0), -0.5)),
        Err(ModelError::DtNotPositive { .. })
    ));
    assert!(matches!(
        SaveSchedule::new(&plan, &spec(End::T1(f64::NAN), 0.5)),
        Err(ModelError::T1BeforeT0)
    ));
    let e = SaveSchedule::new(&plan, &spec(End::T1(-1.0), 0.5)).unwrap_err();
    assert_eq!(e.to_string(), "t1 must be >= t0.");
}

#[test]
fn bad_save_times_are_rejected_with_the_key() {
    let bad: [(&[f64], &str); 4] = [
        (&[0.0, f64::NAN], "is not finite"),
        (&[0.0, f64::INFINITY], "is not finite"),
        (&[1.0, 0.5], "is less than"),
        (&[-1.0, 0.0], "is before t0"),
    ];
    for (ts, why) in bad {
        let plan = plan_of(&[("ok", Some(&[0.0, 1.0])), ("series", Some(ts))]);
        let e = SaveSchedule::new(&plan, &spec(End::T1(2.0), 1.0)).unwrap_err();
        assert!(matches!(&e, ModelError::BadSaveTimes { key, .. } if key == "series"));
        let msg = e.to_string();
        assert!(
            msg.starts_with("save times of 'series' must be finite, non-decreasing and >= t0 (")
                && msg.contains(why),
            "{msg}"
        );
    }
    // Equal neighbouring times are non-decreasing: allowed.
    let plan = plan_of(&[("series", Some(&[0.0, 1.0, 1.0]))]);
    assert!(SaveSchedule::new(&plan, &spec(End::T1(2.0), 1.0)).is_ok());
    // The plan-level grid is validated through the requests that use it.
    let plan = SavePlan::everything()
        .with("g", comp(None))
        .grid(&[0.0, f64::NAN]);
    assert!(matches!(
        SaveSchedule::new(&plan, &spec(End::T1(2.0), 1.0)),
        Err(ModelError::BadSaveTimes { .. })
    ));
}

// ---- runs on P2 ------------------------------------------------------------------------------

fn p2_values() -> ParamValues {
    [("contact_rate", 0.5), ("recovery_rate", 0.2)]
        .into_iter()
        .map(|(k, v)| (ParamPath::from_name(k), NdArray::scalar(v)))
        .collect()
}

fn p2_run(plan: &SavePlan, run: &RunSpec) -> Result<summer4_model::RawResult, ModelError> {
    let cm = p2().compile(&CompileOptions::default()).unwrap();
    cm.run(&p2_values(), None, plan, run)
}

#[test]
fn run_saves_on_the_default_grid_and_on_own_times() {
    let a: &[f64] = &[0.0, 5.0, 10.0];
    let b: &[f64] = &[5.0, 10.0, 20.0];
    let plan = plan_of(&[("a", Some(a)), ("b", Some(b)), ("d", None)]);
    let r = p2_run(&plan, &spec(End::T1(20.0), 1.0)).unwrap();
    assert_eq!(r.status, Status::Success);
    assert_eq!(r.t_final, 20.0);
    let keys: Vec<&str> = r.saves.keys().map(|k| &**k).collect();
    assert_eq!(keys, ["a", "b", "d"], "plan order");
    assert_eq!(&*r.saves["a"].ts, a);
    assert_eq!(r.saves["d"].ts.len(), 21);
    assert_eq!(r.saves["a"].width, 3);
    // The same state at the same time is saved once: bitwise equal across groups.
    assert_eq!(r.saves["a"].row(1), r.saves["b"].row(0));
    assert_eq!(r.saves["a"].row(2), r.saves["b"].row(1));
    assert_eq!(r.saves["a"].row(1), r.saves["d"].row(5));
    // Population is conserved and the last save is the final state.
    for row in 0..3 {
        let s: f64 = r.saves["a"].row(row).iter().sum();
        assert!((s - r.saves["a"].row(0).iter().sum::<f64>()).abs() < 1e-6);
    }
    for (a, b) in r.saves["d"].row(20).iter().zip(&r.y_final) {
        assert!((a - b).abs() <= 1e-9 * (1.0 + b.abs()), "{a} vs {b}");
    }
}

#[test]
fn a_bad_time_array_fails_the_run_before_solving() {
    let plan = plan_of(&[("c", Some(&[0.0, 2.0, 1.0]))]);
    let e = p2_run(&plan, &spec(End::T1(5.0), 1.0)).unwrap_err();
    assert!(matches!(e, ModelError::BadSaveTimes { ref key, .. } if key == "c"));
}

/// `max_steps` exceeded is a status, not an error; rows after the last reached time are `inf`,
/// as in diffrax with `throw=False`.
fn assert_failed_run(solver: SolverChoice, end: End, dt: f64, max_steps: usize) {
    let times: Vec<f64> = (0..=100).map(|k| k as f64 * 0.25).collect();
    let plan = SavePlan::everything().with_ts("compartments", comp(None), &times);
    let run = RunSpec {
        t0: 0.0,
        end,
        dt,
        solver,
        max_steps: Some(max_steps),
        jumps: Jumps::Off,
    };
    let r = p2_run(&plan, &run).unwrap();
    assert_eq!(r.status, Status::MaxStepsReached);
    assert!(r.t_final < 25.0 && r.t_final >= 0.0);
    assert!(r.y_final.iter().all(|v| v.is_finite()));
    let s = &r.saves["compartments"];
    assert_eq!(s.values.len(), times.len() * 3);
    assert!(
        times.iter().any(|&t| t > r.t_final + 1e-9),
        "the run must be cut short"
    );
    for (i, &t) in times.iter().enumerate() {
        let finite = s.row(i).iter().all(|v| v.is_finite());
        let inf = s.row(i).iter().all(|v| *v == f64::INFINITY);
        // Rows within rounding of `t_final` may go either way.
        if t < r.t_final - 1e-9 {
            assert!(finite, "row {i} (t = {t}) was reached");
        } else if t > r.t_final + 1e-9 {
            assert!(inf, "row {i} (t = {t}) was not reached");
        }
    }
    assert!(s.row(0).iter().all(|v| v.is_finite()), "t0 is always saved");
    assert!(r.stats.accepted + r.stats.rejected <= max_steps);
}

#[test]
fn max_steps_exceeded_gives_status_and_inf_rows_tsit5() {
    assert_failed_run(
        SolverChoice::Default {
            rtol: None,
            atol: None,
        },
        End::T1(25.0),
        0.1,
        2,
    );
}

#[test]
fn max_steps_exceeded_gives_status_and_inf_rows_euler() {
    assert_failed_run(SolverChoice::Euler, End::T1(25.0), 0.05, 100);
}

#[test]
fn constant_step_tsit5_by_name_runs() {
    let run = RunSpec {
        t0: 0.0,
        end: End::T1(10.0),
        dt: 0.25,
        solver: SolverChoice::Named {
            name: Arc::from("tsit5"),
            rtol: None,
            atol: None,
        },
        max_steps: None,
        jumps: Jumps::Off,
    };
    let plan = SavePlan::everything().with(
        "c",
        Quantity::Compartments {
            where_: None,
            group_by: None,
        },
    );
    let r = p2_run(&plan, &run).unwrap();
    assert_eq!(r.status, Status::Success);
    assert_eq!(r.stats.accepted, 40);
    assert_eq!(r.stats.rejected, 0);
}
