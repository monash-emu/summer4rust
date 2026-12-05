//! Card D1b (spec perf-phase-d.md section 5.7): frozen step grid through `Problem`.
//!
//! Non-ignored tests: bitwise replay at the recording point, evaluation near it, and refusal of
//! a non-adaptive solver. The ignored `roughness_p9` belongs to card D1c.

mod common;
#[path = "common/p9.rs"]
mod p9;

use summer4_model::{Jumps, SolverChoice};
use summer4_outputs::likelihood::LogLikStatus;
use summer4_parity::npz::get1;

fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn same_bits_slice(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same_bits(*x, *y))
}

fn point_index(points: &[String], name: &str) -> usize {
    points
        .iter()
        .position(|p| p == name)
        .unwrap_or_else(|| panic!("L5 point '{name}' missing from {points:?}"))
}

#[test]
fn p9_grid_replay_is_exact() {
    for case in ["P9_linear", "P9_smooth", "P9_linear_jumps"] {
        let Some(mut c) = p9::load(case) else {
            continue;
        };
        let problem = c.problem(c.spec.clone());
        let i = point_index(&c.points, "truth");
        let theta = c.row("L5.theta", i);
        check_replay(case, &problem, &theta);
    }
    let Some(mut p7) = common::load_p7() else {
        return;
    };
    let targets = p7.poisson_targets();
    let problem = p7.problem(&targets, p7.spec.clone());
    // P7 export parameters: L5.theta rows are the calibration points; use the middle (true) one.
    let thetas = get1::<f64>(&mut p7.npz, "L5.theta").unwrap();
    let theta = vec![thetas[thetas.len() / 2]];
    check_replay("P7", &problem, &theta);
}

fn check_replay(label: &str, problem: &summer4_outputs::Problem, theta: &[f64]) {
    let (v0, g0, s0) = problem.log_likelihood_and_grad(theta).unwrap();
    assert_eq!(s0, LogLikStatus::Ok, "{label}");
    let grid = problem.record_step_grid(theta, 1.0).unwrap();
    assert!(!grid.is_empty(), "{label}: empty grid");
    problem.set_step_grid(Some(grid));
    let (v1, g1, s1) = problem.log_likelihood_and_grad(theta).unwrap();
    assert_eq!(s1, s0, "{label}: status");
    assert!(same_bits(v1, v0), "{label}: value {v1} vs {v0}");
    assert!(same_bits_slice(&g1, &g0), "{label}: gradient bits differ");
    let st = problem.grid_stats();
    assert!(st.calls >= 1, "{label}: calls={}", st.calls);
    assert_eq!(st.calls_over_tol, 0, "{label}: calls_over_tol");
    assert!(
        st.max_err_norm < 1.0,
        "{label}: max_err_norm={}",
        st.max_err_norm
    );
    problem.set_step_grid(None);
    let (v2, g2, s2) = problem.log_likelihood_and_grad(theta).unwrap();
    assert_eq!(s2, s0, "{label}: restored status");
    assert!(same_bits(v2, v0), "{label}: restored value");
    assert!(same_bits_slice(&g2, &g0), "{label}: restored gradient");
}

#[test]
fn p9_grid_near_point() {
    let Some(mut c) = p9::load("P9_linear") else {
        return;
    };
    let problem = c.problem(c.spec.clone());
    let i_truth = point_index(&c.points, "truth");
    let theta_truth = c.row("L5.theta", i_truth);
    let truth_ll = c.at("TRUTH.L5.log_likelihood", i_truth);
    let grid = problem.record_step_grid(&theta_truth, 1.0).unwrap();
    for name in ["near", "prior_median"] {
        let i = point_index(&c.points, name);
        let theta = c.row("L5.theta", i);
        problem.set_step_grid(None);
        let (v_ad, _, _) = problem.log_likelihood_and_grad(&theta).unwrap();
        problem.set_step_grid(Some(grid.clone()));
        let (v_grid, g_grid, st) = problem.log_likelihood_and_grad(&theta).unwrap();
        assert_eq!(st, LogLikStatus::Ok, "{name}");
        assert!(
            v_grid.is_finite() && g_grid.iter().all(|x| x.is_finite()),
            "{name}"
        );
        println!(
            "p9_grid_near_point {name}: |ll_grid - TRUTH|={} |ll_adaptive - TRUTH|={} stats={:?}",
            (v_grid - truth_ll).abs(),
            (v_ad - truth_ll).abs(),
            problem.grid_stats()
        );
    }
}

#[test]
fn grid_rejects_non_adaptive() {
    let Some(p7) = common::load_p7() else { return };
    let targets = p7.poisson_targets();
    let mut spec = p7.spec.clone();
    spec.solver = SolverChoice::Euler;
    spec.jumps = Jumps::Off;
    let problem = p7.problem(&targets, spec);
    let err = problem.record_step_grid(&[0.5], 1.0).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("step grids need the adaptive Tsit5 solver"),
        "got {msg}"
    );
}
