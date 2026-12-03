//! Card O4b: `Problem::log_likelihood_and_grad` on P7 (L5).
//!
//! * the gradient against central finite differences of `log_likelihood` at tight solver
//!   tolerances (rtol 1e-12, atol 1e-14, 4-point Richardson stencil);
//! * the gradient against summer4's `jax.grad` within the decision-0005 envelope
//!   `k (atol + rtol |g|)` at the run's own tolerances;
//! * accuracy of both against `TRUTH.L5.grad`, printed (run with `-- --nocapture`);
//! * the failure rule's exactly zero gradient.

mod common;

use common::load_p7;
use summer4_model::{RunSpec, SolverChoice};
use summer4_outputs::likelihood::{FAILURE_LOGLIK, LogLikStatus};
use summer4_parity::npz::get1;

fn tight(spec: &RunSpec) -> RunSpec {
    RunSpec {
        solver: SolverChoice::Default {
            rtol: Some(1e-12),
            atol: Some(1e-14),
        },
        ..spec.clone()
    }
}

fn fd(p: &summer4_outputs::Problem, x: f64, h: f64) -> f64 {
    let f = |t: f64| p.log_likelihood(&[t]).unwrap().value;
    (8.0 * (f(x + h) - f(x - h)) - (f(x + 2.0 * h) - f(x - 2.0 * h))) / (12.0 * h)
}

fn check_fd(p: &summer4_outputs::Problem, label: &str, thetas: &[f64]) {
    for &x in thetas {
        let (v, g, st) = p.log_likelihood_and_grad(&[x]).unwrap();
        assert_eq!(st, LogLikStatus::Ok);
        assert_eq!(v, p.log_likelihood(&[x]).unwrap().value);
        let f = fd(p, x, 1e-3);
        let rel = (g[0] - f).abs() / f.abs().max(1.0);
        println!(
            "{label} theta {x}: grad {:.9e}  fd {f:.9e}  rel {rel:.2e}",
            g[0]
        );
        assert!(rel < 1e-6, "{label} theta {x}: grad {} vs fd {f}", g[0]);
    }
}

#[test]
fn p7_gradient_matches_finite_differences() {
    let Some(p7) = load_p7() else { return };
    let t = p7.poisson_targets();
    let p = p7.problem(&t, tight(&p7.spec));
    check_fd(&p, "poisson", &[0.3, 0.5, 0.9]);
}

#[test]
fn p7_gradient_with_a_scale_expression_matches_finite_differences() {
    let Some(p7) = load_p7() else { return };
    let t = p7.normal_expr_targets();
    let p = p7.problem(&t, tight(&p7.spec));
    assert_eq!(p.closed_roots().len(), 1);
    check_fd(&p, "normal/expr", &[0.3, 0.5, 0.9]);
}

#[test]
fn p7_gradient_agrees_with_jax_and_truth() {
    let Some(mut p7) = load_p7() else { return };
    let t = p7.poisson_targets();
    let p = p7.problem(&t, p7.spec.clone());
    let theta = get1::<f64>(&mut p7.npz, "L5.theta").unwrap();
    let jax = get1::<f64>(&mut p7.npz, "L5.grad").unwrap();
    let truth = get1::<f64>(&mut p7.npz, "TRUTH.L5.grad").unwrap();
    let jax_err = get1::<f64>(&mut p7.npz, "TRUTH.L5.err_grad").unwrap();
    assert_eq!(jax.len(), theta.len());
    println!(
        "P7 gradient: theta, rust, summer4, truth, |rust-truth|, |summer4-truth|, agree ratio"
    );
    for i in 0..theta.len() {
        let (_, g, st) = p.log_likelihood_and_grad(&theta[i..=i]).unwrap();
        assert_eq!(st, LogLikStatus::Ok);
        let agree = (g[0] - jax[i]).abs() / (p7.atol + p7.rtol * jax[i].abs());
        println!(
            "  {:.1}: {:.10e} {:.10e} {:.10e}  {:9.2e} {:9.2e}  agree {agree:.2}",
            theta[i],
            g[0],
            jax[i],
            truth[i],
            (g[0] - truth[i]).abs(),
            jax_err[i]
        );
        assert!(
            agree <= p7.k,
            "theta {}: rust {} vs summer4 {} is {agree:.2} x the envelope",
            theta[i],
            g[0],
            jax[i]
        );
    }
}

#[test]
fn failed_solve_gives_zero_gradient() {
    let Some(p7) = load_p7() else { return };
    let t = p7.poisson_targets();
    let mut spec = p7.spec.clone();
    spec.max_steps = Some(5);
    let p = p7.problem(&t, spec);
    let (v, g, st) = p.log_likelihood_and_grad(&[0.5]).unwrap();
    assert_eq!(v, FAILURE_LOGLIK);
    assert!(matches!(st, LogLikStatus::SolverFailed(_)));
    assert_eq!(g, vec![0.0]);
}

/// Wall-clock of `log_likelihood_and_grad` on P7 (meaningful in release: run with
/// `--release timing`).
#[test]
fn timing_p7_log_likelihood_and_grad() {
    let Some(p7) = load_p7() else { return };
    let t = p7.poisson_targets();
    let p = p7.problem(&t, p7.spec.clone());
    let n = 200;
    for _ in 0..10 {
        std::hint::black_box(p.log_likelihood_and_grad(&[0.5]).unwrap());
    }
    let t0 = std::time::Instant::now();
    for i in 0..n {
        let th = 0.3 + 0.6 * (i as f64) / n as f64;
        std::hint::black_box(p.log_likelihood_and_grad(&[th]).unwrap());
    }
    let g_ns = t0.elapsed().as_nanos() as f64 / n as f64;
    let t0 = std::time::Instant::now();
    for i in 0..n {
        let th = 0.3 + 0.6 * (i as f64) / n as f64;
        std::hint::black_box(p.log_likelihood(&[th]).unwrap());
    }
    let f_ns = t0.elapsed().as_nanos() as f64 / n as f64;
    println!(
        "TIMING P7: log_likelihood_and_grad {g_ns:.0} ns/call; log_likelihood {f_ns:.0} ns/call"
    );
}
