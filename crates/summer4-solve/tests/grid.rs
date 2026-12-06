//! Frozen step grid (card D1a, spec perf-phase-d.md section 5.7).

use std::sync::Arc;

use summer4_solve::testing::{ExpDecay, ForcedLinear, LotkaVolterra, Sir, forced_jumps};
use summer4_solve::*;

mod common;
use common::linspace;

fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn same_bits_slice(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| same_bits(x, y))
}

/// Tiny deterministic LCG for cotangent fills.
fn fill_bar(out: &mut [f64], seed: u64) {
    let mut s = seed;
    for v in out.iter_mut() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        *v = ((s >> 33) as f64) / (u32::MAX as f64) * 2.0 - 1.0;
    }
}

fn forced_spec(jumps: bool) -> SolveSpec {
    let mut spec = SolveSpec::new(0.0, 20.0, 0.1, linspace(0.0, 20.0, 41));
    spec.control = StepControl::Pid(PidController::with_tolerances(1e-6, 1e-9));
    if jumps {
        spec.jump_ts = forced_jumps();
    }
    spec
}

fn assert_replay_bitwise<S: OdeVjp<Workspace = ()>>(sys: &S, y0: &[f64], spec: SolveSpec) {
    let (sol_a, tape_a) = solve_with_tape(sys, &mut (), y0, &spec);
    assert_eq!(sol_a.status, Status::Success);
    let grid = tape_a.step_grid(&spec, &sol_a).expect("step_grid");
    let mut spec_g = spec.clone();
    spec_g.control = StepControl::Grid(Arc::new(grid));
    let (sol_g, tape_g) = solve_with_tape(sys, &mut (), y0, &spec_g);

    assert!(same_bits_slice(&sol_a.ys, &sol_g.ys), "ys");
    assert!(same_bits_slice(&sol_a.ts, &sol_g.ts), "ts");
    assert!(same_bits_slice(&sol_a.y_final, &sol_g.y_final), "y_final");
    assert!(same_bits(sol_a.t_final, sol_g.t_final), "t_final");
    assert!(
        same_bits(sol_a.max_err_norm, sol_g.max_err_norm),
        "max_err_norm"
    );
    assert!(
        same_bits_slice(tape_a.step_times(), tape_g.step_times()),
        "step_times"
    );
    assert!(
        same_bits_slice(tape_a.step_ends(), tape_g.step_ends()),
        "step_ends"
    );
    assert_eq!(
        format!("{:?}", tape_a),
        format!("{:?}", tape_g),
        "tape (y_starts, saves, …)"
    );
    assert_eq!(sol_a.stats.accepted, sol_g.stats.accepted);
    assert_eq!(sol_a.stats.jumps, sol_g.stats.jumps);
    assert_eq!(sol_g.stats.rejected, 0);
    assert_eq!(sol_g.stats.over_tol, 0);
    let a = sol_g.stats.accepted;
    let j = sol_g.stats.jumps;
    assert_eq!(sol_g.stats.rhs_evals, 7 + 6 * (a - 1) + j, "rhs_evals");

    let mut ys_bar = vec![0.0; spec.save_ts.len() * y0.len()];
    fill_bar(&mut ys_bar, 0x0D1A_5EED);
    for kernels in [SolverKernels::default(), SolverKernels::reference()] {
        let (y0_a, p_a) =
            adjoint_with_kernels(sys, &mut (), &tape_a, &spec, &ys_bar, None, kernels);
        let (y0_g, p_g) =
            adjoint_with_kernels(sys, &mut (), &tape_g, &spec, &ys_bar, None, kernels);
        assert!(
            same_bits_slice(&y0_a, &y0_g) && same_bits_slice(&p_a, &p_g),
            "adjoint kernels={kernels:?}"
        );
    }
}

#[test]
fn grid_replays_adaptive_bitwise() {
    assert_replay_bitwise(
        &ExpDecay { k: 0.7 },
        &[1.0],
        SolveSpec::new(0.0, 10.0, 0.1, linspace(0.0, 10.0, 101)),
    );
    assert_replay_bitwise(
        &Sir {
            beta: 0.4,
            gamma: 0.1,
            n: 1000.0,
        },
        &[990.0, 10.0, 0.0],
        SolveSpec::new(0.0, 100.0, 0.1, linspace(0.0, 100.0, 101)),
    );
    assert_replay_bitwise(
        &LotkaVolterra {
            a: 1.1,
            b: 0.4,
            c: 0.1,
            d: 0.4,
        },
        &[10.0, 10.0],
        SolveSpec::new(0.0, 50.0, 0.1, linspace(0.0, 50.0, 101)),
    );
    assert_replay_bitwise(&ForcedLinear { k: 0.5 }, &[0.0], forced_spec(true));
}

#[test]
fn grid_counts_rejections_away() {
    let mut saw_reject = false;
    for (label, sol) in [
        (
            "exp_decay",
            solve(
                &ExpDecay { k: 0.7 },
                &mut (),
                &[1.0],
                &SolveSpec::new(0.0, 10.0, 0.1, linspace(0.0, 10.0, 101)),
            ),
        ),
        (
            "sir",
            solve(
                &Sir {
                    beta: 0.4,
                    gamma: 0.1,
                    n: 1000.0,
                },
                &mut (),
                &[990.0, 10.0, 0.0],
                &SolveSpec::new(0.0, 100.0, 0.1, linspace(0.0, 100.0, 101)),
            ),
        ),
        (
            "lotka",
            solve(
                &LotkaVolterra {
                    a: 1.1,
                    b: 0.4,
                    c: 0.1,
                    d: 0.4,
                },
                &mut (),
                &[10.0, 10.0],
                &SolveSpec::new(0.0, 50.0, 0.1, linspace(0.0, 50.0, 101)),
            ),
        ),
        (
            "forced_linear_jumps",
            solve(
                &ForcedLinear { k: 0.5 },
                &mut (),
                &[0.0],
                &forced_spec(true),
            ),
        ),
    ] {
        println!(
            "{label}: accepted={} rejected={}",
            sol.stats.accepted, sol.stats.rejected
        );
        if sol.stats.rejected > 0 {
            saw_reject = true;
        }
    }
    assert!(
        saw_reject,
        "expected at least one adaptive solve with rejections"
    );
}

#[test]
fn grid_at_other_parameters() {
    let y0 = [1.0];
    let saves = linspace(0.0, 10.0, 101);
    let spec_rec = SolveSpec::new(0.0, 10.0, 0.1, saves.clone());
    let (sol_rec, tape) = solve_with_tape(&ExpDecay { k: 1.0 }, &mut (), &y0, &spec_rec);
    assert_eq!(sol_rec.status, Status::Success);
    let grid = tape.step_grid(&spec_rec, &sol_rec).unwrap();
    let n = grid.len();
    let (rtol, atol) = (grid.rtol, grid.atol);
    let mut spec = spec_rec;
    spec.control = StepControl::Grid(Arc::new(grid));
    let sol = solve(&ExpDecay { k: 1.05 }, &mut (), &y0, &spec);
    assert_eq!(sol.status, Status::Success);
    assert_eq!(sol.stats.rejected, 0);
    assert_eq!(sol.stats.accepted, n);
    assert!(sol.max_err_norm.is_finite());
    for (i, &t) in saves.iter().enumerate() {
        let exact = (-1.05 * t).exp();
        let y = sol.y(i)[0];
        let bound = 10.0 * (atol + rtol * y.abs());
        assert!(
            (y - exact).abs() <= bound,
            "t={t}: {y} vs {exact}, bound {bound}"
        );
    }
}

#[test]
fn grid_validation() {
    assert_eq!(
        StepGrid::new(vec![], vec![], vec![], 1e-6, 1e-9).unwrap_err(),
        "step grid is empty"
    );
    assert_eq!(
        StepGrid::new(vec![0.0], vec![1.0, 2.0], vec![], 1e-6, 1e-9).unwrap_err(),
        "step grid starts and ends differ in length"
    );
    assert_eq!(
        StepGrid::new(vec![0.0], vec![f64::NAN], vec![], 1e-6, 1e-9).unwrap_err(),
        "step grid times must be finite"
    );
    assert_eq!(
        StepGrid::new(vec![1.0], vec![1.0], vec![], 1e-6, 1e-9).unwrap_err(),
        "step grid step must have start < end"
    );
    assert_eq!(
        StepGrid::new(vec![0.0, 1.0], vec![1.5, 2.0], vec![], 1e-6, 1e-9).unwrap_err(),
        "step grid steps must not overlap or go backwards"
    );
    assert_eq!(
        StepGrid::new(vec![0.0], vec![1.0], vec![f64::INFINITY], 1e-6, 1e-9).unwrap_err(),
        "step grid jump times must be finite and non-decreasing"
    );
    assert_eq!(
        StepGrid::new(vec![0.0], vec![1.0], vec![2.0, 1.0], 1e-6, 1e-9).unwrap_err(),
        "step grid jump times must be finite and non-decreasing"
    );
    assert_eq!(
        StepGrid::new(vec![0.0], vec![1.0], vec![], 0.0, 1e-9).unwrap_err(),
        "step grid tolerances must be finite with rtol > 0 and atol >= 0"
    );
    assert_eq!(
        StepGrid::new(vec![0.0], vec![1.0], vec![], 1e-6, -1.0).unwrap_err(),
        "step grid tolerances must be finite with rtol > 0 and atol >= 0"
    );

    let sys = ExpDecay { k: 1.0 };
    let y0 = [1.0];
    let grid = StepGrid::new(vec![0.0, 0.5], vec![0.5, 1.0], vec![], 1e-6, 1e-9).unwrap();

    let mut spec = SolveSpec::new(0.0, 2.0, 0.1, vec![1.0]);
    spec.control = StepControl::Grid(Arc::new(grid.clone()));
    match solve(&sys, &mut (), &y0, &spec).status {
        Status::InvalidSpec(m) => assert_eq!(m, "step grid does not span [t0, t1]"),
        other => panic!("expected InvalidSpec, got {other:?}"),
    }

    let mut spec = SolveSpec::new(0.0, 1.0, 0.1, vec![1.0]);
    spec.jump_ts = vec![0.5];
    spec.control = StepControl::Grid(Arc::new(grid.clone()));
    match solve(&sys, &mut (), &y0, &spec).status {
        Status::InvalidSpec(m) => assert_eq!(m, "step grid was recorded with other jump times"),
        other => panic!("expected InvalidSpec, got {other:?}"),
    }

    let mut spec = SolveSpec::new(0.0, 1.0, 0.1, vec![1.0]);
    spec.method = Method::Euler;
    spec.control = StepControl::Grid(Arc::new(grid));
    match solve(&sys, &mut (), &y0, &spec).status {
        Status::InvalidSpec(m) => assert_eq!(m, "a step grid needs Tsit5"),
        other => panic!("expected InvalidSpec, got {other:?}"),
    }
}

#[test]
fn grid_pid_max_err_below_one() {
    let sol = solve(
        &ExpDecay { k: 0.7 },
        &mut (),
        &[1.0],
        &SolveSpec::new(0.0, 10.0, 0.1, linspace(0.0, 10.0, 11)),
    );
    assert_eq!(sol.status, Status::Success);
    assert!(
        sol.max_err_norm > 0.0 && sol.max_err_norm < 1.0,
        "max_err_norm={}",
        sol.max_err_norm
    );
    assert_eq!(sol.stats.over_tol, 0);
}
