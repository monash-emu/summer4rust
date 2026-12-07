//! Card X3 (spec `docs/specs/cumulative-outputs.md` section 6.4): the exact observation mode on
//! P9. The observation path (section 3.5), the exact truth (section 5.2: a tight solve with each
//! weekly integral taken by composite Simpson on a 1/64-day save grid), accuracy against it, the
//! gradient against finite differences, and an informational report.
//!
//! Every problem names its observation mode explicitly. Cases skip with a message when
//! `parity/refs` lacks them. Run with `-- --nocapture` for the tables.

mod common;
#[path = "common/p9.rs"]
mod p9;

use summer4_expr::post::{IntegrateRule, Quantity, RollingHow};
use summer4_expr::{ParamPath, flow_mass, output_ref, param};
use summer4_model::{RunSpec, SavePlan};
use summer4_outputs::likelihood::LogLikStatus;
use summer4_outputs::{Observation, OutputSet, Problem, ProblemBuilder};
use summer4_parity::p9::{GROUP_NAMES, age_traits, groups};
use summer4_parity::prop;
use summer4_taxonomy::EdgeSelector;

use p9::P9Case;

const CASES: [&str; 3] = ["P9_linear", "P9_linear_jumps", "P9_smooth"];
const FD_RTOL: f64 = 1e-6;

/// P9-linear only (jumps off): 14 interior kinks, so the adjoint and finite differences differ
/// by up to ~8e-6 relative (as `p9_likelihood.rs`).
fn kinked(case: &str) -> bool {
    case == "P9_linear"
}

fn eff(x: f64, gmax: f64) -> f64 {
    x.abs().max(1e-3 * gmax)
}

fn problem(c: &P9Case, spec: RunSpec, mode: Observation, narrow: bool) -> Problem {
    ProblemBuilder::new(&c.cm, spec)
        .outputs(&c.set)
        .observation(mode)
        .narrow_saves(narrow)
        .targets(&c.targets)
        .free(c.sites.iter().map(|s| ParamPath::from_name(s)).collect())
        .build()
        .unwrap()
}

/// The 1/64-day save grid of the truth: 13441 points on `[0, 210]`.
fn fine_grid() -> Vec<f64> {
    (0..=13440).map(|k| k as f64 / 64.0).collect()
}

/// The truth outputs of section 5.2: per group, `integrate_intervals(Simpson)` of the onset flow
/// into the group times `rho`, rolled over 224 panels (one week), in `Trapezoid` mode.
fn truth_set() -> OutputSet {
    let traits = age_traits(16);
    let tr: Vec<&str> = traits.iter().map(String::as_str).collect();
    let age = prop("age", &tr);
    let mut o = OutputSet::new();
    o.set("onset", flow_mass("onset"), true).unwrap();
    for (name, bands) in groups(16) {
        let daily = output_ref("onset")
            .select_edges(EdgeSelector::Dest(age.isin(&bands).unwrap()))
            .total();
        let cases = (daily.integrate_intervals(IntegrateRule::Simpson) * param("rho")).rolling(
            224,
            RollingHow::Sum,
            false,
            None,
        );
        o.set(&format!("cases_{name}"), cases, true).unwrap();
    }
    o.with_observation(Observation::Trapezoid)
}

/// The truth problem: tight tolerances, the fine grid, the case's targets.
fn truth_problem(c: &P9Case) -> Problem {
    let set = truth_set();
    ProblemBuilder::new(&c.cm, c.tight())
        .outputs(&set)
        .observation(Observation::Trapezoid)
        .base(SavePlan::default().grid(&fine_grid()))
        .targets(&c.targets)
        .free(c.sites.iter().map(|s| ParamPath::from_name(s)).collect())
        .build()
        .unwrap()
}

fn obs_times(c: &P9Case) -> Vec<f64> {
    c.targets.targets[0].times.to_vec()
}

/// The `cases_*` values of `p` at `theta` on the observation times, per group.
fn cases(p: &Problem, theta: &[f64], obs_t: &[f64]) -> Vec<Vec<f64>> {
    let ev = p.evaluate(theta).unwrap();
    GROUP_NAMES
        .iter()
        .map(|g| {
            let o = &ev.outputs[format!("cases_{g}").as_str()];
            o.at_times(obs_t).unwrap().values.to_vec()
        })
        .collect()
}

/// Collected failures: every case is checked, and the test asserts once at the end.
#[derive(Default)]
struct Fails(Vec<String>);

impl Fails {
    fn check(&mut self, ok: bool, msg: impl FnOnce() -> String) {
        if !ok {
            let m = msg();
            println!("FAIL {m}");
            self.0.push(m);
        }
    }

    fn finish(self) {
        assert!(
            self.0.is_empty(),
            "{} failure(s):\n{}",
            self.0.len(),
            self.0.join("\n")
        );
    }
}

fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

#[test]
fn observation_path_present() {
    let mut f = Fails::default();
    for case in CASES {
        let Some(c) = p9::load(case) else { continue };
        let p = problem(&c, c.spec.clone(), Observation::Exact, true);
        f.check(p.observation() == Observation::Exact, || {
            format!("{case}: mode")
        });
        f.check(p.has_observation_path(), || format!("{case}: has path"));
        let Some(saved) = p.observation_saved() else {
            f.check(false, || format!("{case}: no observation path"));
            continue;
        };
        let want: Vec<f64> = (0..=30).map(|k| 7.0 * k as f64).collect();
        let cum: Vec<_> = saved
            .plan()
            .requests
            .iter()
            .filter(|(_, r)| matches!(r.what, Quantity::FlowCumulative { .. }))
            .collect();
        f.check(cum.len() == 3, || {
            format!("{case}: FlowCumulative requests {}", cum.len())
        });
        for (k, r) in &cum {
            f.check(r.ts.as_deref() == Some(want.as_slice()), || {
                format!("{case}: ts of {k}")
            });
        }
        f.check(saved.plan().requests.len() == 3, || {
            format!("{case}: all requests {}", saved.plan().requests.len())
        });
        let n = saved.model().save_tape().map(|t| t.tape.instrs.len());
        f.check(n == Some(0), || format!("{case}: save tape instrs {n:?}"));
        // The full path keeps its daily saves; the other modes have no observation path.
        f.check(p.saved().plan().requests.len() > 3, || {
            format!("{case}: full path saves")
        });
        let trap = problem(&c, c.spec.clone(), Observation::Trapezoid, true);
        f.check(!trap.has_observation_path(), || {
            format!("{case}: trapezoid has path")
        });
        f.check(trap.observation_saved().is_none(), || {
            format!("{case}: trapezoid observation_saved")
        });
        let wide = problem(&c, c.spec.clone(), Observation::Exact, false);
        f.check(!wide.has_observation_path(), || {
            format!("{case}: narrow_saves(false) has path")
        });
    }
    f.finish();
}

#[test]
fn observation_path_matches_full_path() {
    let mut f = Fails::default();
    for case in CASES {
        let Some(mut c) = p9::load(case) else {
            continue;
        };
        let narrow = problem(&c, c.spec.clone(), Observation::Exact, true);
        let wide = problem(&c, c.spec.clone(), Observation::Exact, false);
        f.check(
            narrow.has_observation_path() && !wide.has_observation_path(),
            || format!("{case}: path flags"),
        );
        for with_grid in [false, true] {
            if with_grid {
                let theta = c.row("L5.theta", 0);
                narrow.set_step_grid(Some(narrow.record_step_grid(&theta, 1.0).unwrap()));
                wide.set_step_grid(Some(wide.record_step_grid(&theta, 1.0).unwrap()));
            }
            for i in 0..c.points.len() {
                let theta = c.row("L5.theta", i);
                let label = format!("{case}/{} grid={with_grid}", c.points[i]);
                let (a, b) = (
                    narrow.log_likelihood(&theta).unwrap(),
                    wide.log_likelihood(&theta).unwrap(),
                );
                f.check(a.status == LogLikStatus::Ok, || {
                    format!("{label}: narrow status {:?}", a.status)
                });
                f.check(same_bits(a.value, b.value), || {
                    format!("{label}: {a:?} vs {b:?}")
                });
                let (va, ga, sa) = narrow.log_likelihood_and_grad(&theta).unwrap();
                let (vb, gb, sb) = wide.log_likelihood_and_grad(&theta).unwrap();
                f.check(sa == sb, || {
                    format!("{label}: grad status {sa:?} vs {sb:?}")
                });
                f.check(same_bits(va, vb), || {
                    format!("{label}: value {va:e} vs {vb:e}")
                });
                f.check(same_bits(va, a.value), || {
                    format!("{label}: value of _and_grad")
                });
                for (j, (x, y)) in ga.iter().zip(&gb).enumerate() {
                    f.check(same_bits(*x, *y), || {
                        format!("{label}: grad[{j}] {x:e} vs {y:e}")
                    });
                }
            }
        }
        narrow.set_step_grid(None);
        wide.set_step_grid(None);
    }
    f.finish();
}

#[test]
fn exact_truth_is_independent() {
    let mut f = Fails::default();
    for case in CASES {
        let Some(mut c) = p9::load(case) else {
            continue;
        };
        f.check(c.points[0] == "truth", || format!("{case}: first point"));
        let theta = c.row("L5.theta", 0);
        let obs_t = obs_times(&c);
        let truth = cases(&truth_problem(&c), &theta, &obs_t);
        let exact = cases(
            &problem(&c, c.tight(), Observation::Exact, true),
            &theta,
            &obs_t,
        );
        let mut worst = 0.0_f64;
        for (g, (e, t)) in exact.iter().zip(&truth).enumerate() {
            for (i, (x, y)) in e.iter().zip(t).enumerate() {
                let rel = (x - y).abs() / y.abs();
                worst = worst.max(rel);
                f.check(rel <= 1e-9, || {
                    format!("{case}: group {g} week {i}: exact {x:e} vs truth {y:e} (rel {rel:e})")
                });
            }
        }
        let ll_ref = c.at("TRUTH.L5.log_likelihood", 0);
        let ll_trap = problem(&c, c.tight(), Observation::Trapezoid, true)
            .log_likelihood(&theta)
            .unwrap();
        f.check(ll_trap.status == LogLikStatus::Ok, || {
            format!("{case}: trapezoid status")
        });
        let rel = (ll_trap.value - ll_ref).abs() / ll_ref.abs();
        println!(
            "{case}: worst exact-vs-Simpson-truth {worst:.2e}; tight trapezoid ll vs TRUTH.L5 {rel:.2e}"
        );
        // 1e-8: the reference L5 truth carries its own quadrature error (spec 6.4).
        f.check(rel <= 1e-8, || {
            format!(
                "{case}: tight trapezoid ll {} vs {ll_ref} (rel {rel:e})",
                ll_trap.value
            )
        });
    }
    f.finish();
}

#[test]
fn exact_accuracy() {
    let mut f = Fails::default();
    for case in CASES {
        let Some(mut c) = p9::load(case) else {
            continue;
        };
        // Spec 6.4: P9_linear is kinked with no jump times, so its errors are reported only.
        let asserted = !kinked(case);
        let env = c.env;
        let truth_p = truth_problem(&c);
        let exact_p = problem(&c, c.spec.clone(), Observation::Exact, true);
        let trap_p = problem(&c, c.spec.clone(), Observation::Trapezoid, true);
        let obs_t = obs_times(&c);
        println!("{case} (asserted: {asserted}): point, group, max errors, ratio");
        for i in 0..c.points.len() {
            let theta = c.row("L5.theta", i);
            let label = format!("{case}/{}", c.points[i]);
            let truth = cases(&truth_p, &theta, &obs_t);
            let exact = cases(&exact_p, &theta, &obs_t);
            let trap = cases(&trap_p, &theta, &obs_t);
            for g in 0..truth.len() {
                let (mut e_ex, mut e_tr) = (0.0_f64, 0.0_f64);
                for w in 0..truth[g].len() {
                    let t = truth[g][w];
                    let floor = env.atol + env.rtol * t.abs();
                    let ee = (exact[g][w] - t).abs();
                    let et = (trap[g][w] - t).abs();
                    e_ex = e_ex.max(ee);
                    e_tr = e_tr.max(et);
                    if asserted {
                        f.check(ee <= 10.0 * floor, || {
                            format!(
                                "{label}: {} week {w}: exact error {ee:e} exceeds 10 x {floor:e}",
                                GROUP_NAMES[g]
                            )
                        });
                        f.check(ee <= (1.5 * et).max(floor), || {
                            format!(
                                "{label}: {} week {w}: exact error {ee:e} vs trapezoid {et:e}",
                                GROUP_NAMES[g]
                            )
                        });
                    }
                }
                println!(
                    "  {:<13} {:<6} err_exact {e_ex:9.2e} err_trapezoid {e_tr:9.2e}  ratio {:.3e}",
                    c.points[i],
                    GROUP_NAMES[g],
                    e_ex / e_tr
                );
            }
            // The likelihood rule of section 5.2.
            let ll_truth = truth_p.log_likelihood(&theta).unwrap();
            let ll_ex = exact_p.log_likelihood(&theta).unwrap();
            let ll_tr = trap_p.log_likelihood(&theta).unwrap();
            f.check(ll_truth.status == LogLikStatus::Ok, || {
                format!("{label}: truth status")
            });
            f.check(ll_ex.status == LogLikStatus::Ok, || {
                format!("{label}: exact status")
            });
            let (err_ex, err_tr) = (
                (ll_ex.value - ll_truth.value).abs(),
                (ll_tr.value - ll_truth.value).abs(),
            );
            let floor = env.atol + env.rtol * ll_truth.value.abs();
            println!(
                "  {:<13} ll: err_exact {err_ex:.2e}, err_trapezoid {err_tr:.2e}, ratio {:.3e}",
                c.points[i],
                err_ex / err_tr
            );
            if asserted {
                f.check(err_ex <= (1.5 * err_tr).max(floor), || {
                    format!(
                        "{label}: ll exact error {err_ex:e} vs trapezoid {err_tr:e}, floor {floor:e}"
                    )
                });
            }
        }
    }
    f.finish();
}

fn fd(p: &Problem, x: &[f64], i: usize) -> f64 {
    let h = 1e-4 * x[i].abs().max(1.0);
    let f = |d: f64| {
        let mut t = x.to_vec();
        t[i] += d;
        p.log_likelihood(&t).unwrap().value
    };
    (8.0 * (f(h) - f(-h)) - (f(2.0 * h) - f(-2.0 * h))) / (12.0 * h)
}

#[test]
fn exact_gradient_matches_fd() {
    let mut f = Fails::default();
    for case in CASES {
        let Some(mut c) = p9::load(case) else {
            continue;
        };
        let p = problem(&c, c.tight(), Observation::Exact, true);
        let bound = if kinked(case) { 1e-5 } else { FD_RTOL };
        for pt in 0..2 {
            let label = format!("{case}/{}", c.points[pt]);
            let theta = c.row("L5.theta", pt);
            let (_, g, st) = p.log_likelihood_and_grad(&theta).unwrap();
            f.check(st == LogLikStatus::Ok, || format!("{label}: status {st:?}"));
            let gmax = g.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let mut worst = 0.0_f64;
            for i in 0..theta.len() {
                let fdv = fd(&p, &theta, i);
                let rel = (g[i] - fdv).abs() / eff(g[i], gmax);
                worst = worst.max(rel);
                f.check(rel < bound, || {
                    format!(
                        "{label}: d/d {}: grad {} vs fd {fdv} (rel {rel:e})",
                        c.sites[i], g[i]
                    )
                });
            }
            println!("{label}: exact FD worst relative error {worst:.2e}");
        }
    }
    f.finish();
}

/// Informational: how far exact moves the likelihood and the case counts at the L5 points.
#[test]
fn p9_exact_report() {
    for case in CASES {
        let Some(mut c) = p9::load(case) else {
            continue;
        };
        let exact_p = problem(&c, c.spec.clone(), Observation::Exact, true);
        let trap_p = problem(&c, c.spec.clone(), Observation::Trapezoid, true);
        let obs_t = obs_times(&c);
        for i in 0..c.points.len() {
            let theta = c.row("L5.theta", i);
            let ll_e = exact_p.log_likelihood(&theta).unwrap().value;
            let ll_t = trap_p.log_likelihood(&theta).unwrap().value;
            let (e, t) = (
                cases(&exact_p, &theta, &obs_t),
                cases(&trap_p, &theta, &obs_t),
            );
            let mut worst = 0.0_f64;
            for (ge, gt) in e.iter().zip(&t) {
                for (x, y) in ge.iter().zip(gt) {
                    worst = worst.max((x - y).abs() / y.abs());
                }
            }
            println!(
                "{case}/{:<13} ll_exact - ll_trapezoid = {:+.6e}; largest relative change of any cases value {worst:.3e}",
                c.points[i],
                ll_e - ll_t
            );
        }
    }
}
