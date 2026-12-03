//! Analytic checks, save/step semantics and adjoint-vs-finite-difference checks.

use summer4_solve::testing::{ExpDecay, Logistic, LotkaVolterra, Sir, TestSystem};
use summer4_solve::*;

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Analytic solutions
// ---------------------------------------------------------------------------------------------

#[test]
fn exp_decay_tsit5_pid_matches_closed_form() {
    let sys = ExpDecay { k: 0.7 };
    let ts = linspace(0.0, 10.0, 101);
    let spec = SolveSpec::new(0.0, 10.0, 0.1, ts.clone());
    let sol = solve(&sys, &mut (), &[1.0], &spec);
    assert_eq!(sol.status, Status::Success);
    assert_eq!(sol.t_final, 10.0);
    for (i, &t) in ts.iter().enumerate() {
        let exact = (-0.7 * t).exp();
        // Tolerance: the controller keeps the per-step error near rtol = 1e-6 (+ atol 1e-9);
        // 1e-5 absolute leaves a factor ~10 for accumulation over ~30 steps.
        assert!(
            (sol.y(i)[0] - exact).abs() < 1e-5,
            "t={t}: {} vs {exact}",
            sol.y(i)[0]
        );
    }
    assert_eq!(sol.y(0)[0], 1.0, "save at t0 is y0 exactly");
}

/// y' = A y with A = [[-0.1, 1], [-1, -0.1]]; y(t) = e^{-0.1 t} [cos t, -sin t] for y0 = [1, 0].
struct Damped;
impl OdeSystem for Damped {
    type Workspace = ();
    fn dim(&self) -> usize {
        2
    }
    fn workspace(&self) {}
    fn rhs(&self, _: &mut (), _t: f64, y: &[f64], dy: &mut [f64]) {
        dy[0] = -0.1 * y[0] + y[1];
        dy[1] = -y[0] - 0.1 * y[1];
    }
}

#[test]
fn linear_2x2_tsit5_pid_matches_closed_form() {
    let ts = linspace(0.0, 20.0, 81);
    let spec = SolveSpec::new(0.0, 20.0, 0.1, ts.clone());
    let sol = solve(&Damped, &mut (), &[1.0, 0.0], &spec);
    assert_eq!(sol.status, Status::Success);
    for (i, &t) in ts.iter().enumerate() {
        let d = (-0.1 * t).exp();
        let exact = [d * t.cos(), -d * t.sin()];
        for (m, e) in exact.iter().enumerate() {
            // Same reasoning as above: 1e-5 absolute (rtol 1e-6, ~40 steps).
            assert!((sol.y(i)[m] - e).abs() < 1e-5, "t={t} m={m}");
        }
    }
}

#[test]
fn euler_constant_matches_closed_form_to_first_order() {
    let sys = ExpDecay { k: 0.7 };
    let h = 1e-3;
    let ts = linspace(0.0, 10.0, 11);
    let mut spec = SolveSpec::new(0.0, 10.0, h, ts.clone());
    spec.method = Method::Euler;
    spec.control = StepControl::Constant;
    let sol = solve(&sys, &mut (), &[1.0], &spec);
    assert_eq!(sol.status, Status::Success);
    assert_eq!(sol.stats.accepted, 10_000);
    assert_eq!(sol.stats.rejected, 0);
    for (i, &t) in ts.iter().enumerate() {
        let exact = (-0.7 * t).exp();
        // Euler global error ~ (h/2) k^2 t exp(-k t); allow 20% slack plus roundoff.
        let bound = 1.2 * 0.5 * h * 0.49 * t * exact + 1e-9;
        assert!((sol.y(i)[0] - exact).abs() < bound, "t={t}");
    }
}

#[test]
fn euler_linear_system_constant_step() {
    let ts = linspace(0.0, 5.0, 6);
    let mut spec = SolveSpec::new(0.0, 5.0, 1e-4, ts.clone());
    spec.method = Method::Euler;
    spec.control = StepControl::Constant;
    let sol = solve(&Damped, &mut (), &[1.0, 0.0], &spec);
    for (i, &t) in ts.iter().enumerate() {
        let d = (-0.1 * t).exp();
        // Euler error ~ O(h t) ~ 5e-4 at most; bound 2e-3 is a loose 4x margin.
        assert!((sol.y(i)[0] - d * t.cos()).abs() < 2e-3);
        assert!((sol.y(i)[1] + d * t.sin()).abs() < 2e-3);
    }
}

#[test]
fn tsit5_constant_step_is_fifth_order() {
    let sys = ExpDecay { k: 1.0 };
    let err = |h: f64| {
        let mut spec = SolveSpec::new(0.0, 2.0, h, vec![2.0]);
        spec.control = StepControl::Constant;
        let sol = solve(&sys, &mut (), &[1.0], &spec);
        (sol.y(0)[0] - (-2.0f64).exp()).abs()
    };
    let (e1, e2) = (err(0.2), err(0.1));
    let order = (e1 / e2).log2();
    // Global order 5; a loose window absorbs pre-asymptotic effects.
    assert!((4.5..5.6).contains(&order), "observed order {order}");
}

// ---------------------------------------------------------------------------------------------
// Semantics taken from the diffrax source
// ---------------------------------------------------------------------------------------------

#[test]
fn constant_step_grid_follows_diffrax() {
    // span 1.0, dt0 0.3: n = ceil(1/nextafter(0.3)) = 4; first step 0.3, then ends at k/4.
    let sys = ExpDecay { k: 1.0 };
    let mut spec = SolveSpec::new(0.0, 1.0, 0.3, vec![]);
    spec.control = StepControl::Constant;
    let (sol, tape) = solve_with_tape(&sys, &mut (), &[1.0], &spec);
    assert_eq!(sol.status, Status::Success);
    assert_eq!(tape.step_times(), &[0.0, 0.3, 0.5, 0.75, 1.0]);
}

#[test]
fn pid_ends_exactly_at_t1_and_counts_steps() {
    let sys = ExpDecay { k: 0.7 };
    let spec = SolveSpec::new(0.0, 10.0, 0.1, vec![]);
    let (sol, tape) = solve_with_tape(&sys, &mut (), &[1.0], &spec);
    assert_eq!(*tape.step_times().last().unwrap(), 10.0);
    assert_eq!(tape.accepted_steps(), sol.stats.accepted);
    // FSAL: one initial f plus six per attempt.
    assert_eq!(
        sol.stats.rhs_evals,
        1 + 6 * (sol.stats.accepted + sol.stats.rejected)
    );
    // A Tsit5 step of dt0 = 0.1 is accepted and the I-controller then grows the step.
    assert!(sol.stats.accepted < 100);
    // Steps never shrink after an accepted step (factormin = 1 when kept).
    let t = tape.step_times();
    let hs: Vec<f64> = t.windows(2).map(|w| w[1] - w[0]).collect();
    assert!(hs[1] >= hs[0]);
}

#[test]
fn max_steps_reached_leaves_inf_saves() {
    let sys = ExpDecay { k: 0.7 };
    let ts = linspace(0.0, 10.0, 11);
    let mut spec = SolveSpec::new(0.0, 10.0, 0.1, ts);
    spec.max_steps = 3;
    let sol = solve(&sys, &mut (), &[1.0], &spec);
    assert_eq!(sol.status, Status::MaxStepsReached);
    assert_eq!(sol.stats.accepted + sol.stats.rejected, 3);
    assert!(sol.t_final < 10.0);
    // Saves past the last accepted step are inf in both ts and ys.
    let last = sol.ts.len() - 1;
    assert!(sol.ts[last].is_infinite() && sol.y(last)[0].is_infinite());
    assert!(sol.ts[0] == 0.0 && sol.y(0)[0] == 1.0);
}

#[test]
fn invalid_specs_are_reported() {
    let sys = ExpDecay { k: 1.0 };
    let mut spec = SolveSpec::new(0.0, 1.0, 0.1, vec![0.5]);
    spec.method = Method::Euler;
    assert!(matches!(
        solve(&sys, &mut (), &[1.0], &spec).status,
        Status::InvalidSpec(_)
    ));
    let spec = SolveSpec::new(0.0, 1.0, 0.1, vec![1.5]);
    assert!(matches!(
        solve(&sys, &mut (), &[1.0], &spec).status,
        Status::InvalidSpec(_)
    ));
}

#[test]
fn zero_length_interval_saves_y0() {
    let sys = ExpDecay { k: 1.0 };
    let spec = SolveSpec::new(1.0, 1.0, 0.1, vec![1.0, 1.0]);
    let sol = solve(&sys, &mut (), &[2.0], &spec);
    assert_eq!(sol.status, Status::Success);
    assert_eq!(sol.ys, vec![2.0, 2.0]);
}

#[test]
fn rejected_step_then_recovery() {
    // A huge dt0 on a fast system forces rejections; the solve must still finish accurately.
    let sys = ExpDecay { k: 50.0 };
    let spec = SolveSpec::new(0.0, 1.0, 1.0, vec![1.0]);
    let sol = solve(&sys, &mut (), &[1.0], &spec);
    assert_eq!(sol.status, Status::Success);
    assert!(sol.stats.rejected > 0);
    // atol is 1e-9, so the end value is only known to about that scale.
    assert!(sol.y(0)[0].abs() < 1e-7);
}

// ---------------------------------------------------------------------------------------------
// Adjoint vs central finite differences
// ---------------------------------------------------------------------------------------------

fn weights(n_save: usize, dim: usize) -> Vec<f64> {
    (0..n_save * dim)
        .map(|f| {
            let (i, j) = (f / dim, f % dim);
            1.0 + 0.01 * i as f64 + 0.1 * j as f64
        })
        .collect()
}

fn loss<S: TestSystem>(sys: &S, y0: &[f64], spec: &SolveSpec, w: &[f64]) -> f64 {
    let sol = solve(sys, &mut (), y0, spec);
    assert_eq!(sol.status, Status::Success);
    sol.ys.iter().zip(w).map(|(a, b)| a * b).sum()
}

/// Compare `adjoint` to central differences of `sum(w * ys)`.
///
/// `eps_rel` is the relative perturbation. The check per component is
/// `|adj - fd| <= tol * (|fd| + 1e-3 * gmax)` with `gmax` the largest gradient component, so
/// near-zero components are compared on the scale of the vector.
fn check_adjoint<S: TestSystem>(sys: &S, y0: &[f64], spec: &SolveSpec, eps_rel: f64, tol: f64) {
    let n = y0.len();
    let w = weights(spec.save_ts.len(), n);
    let (sol, tape) = solve_with_tape(sys, &mut (), y0, spec);
    assert_eq!(sol.status, Status::Success);
    let (y0_bar, p_bar) = adjoint(sys, &mut (), &tape, spec, &w);
    let p = sys.params();
    let mut fd_y0 = vec![0.0; n];
    for m in 0..n {
        let e = eps_rel * y0[m].abs().max(1.0);
        let (mut a, mut b) = (y0.to_vec(), y0.to_vec());
        a[m] += e;
        b[m] -= e;
        fd_y0[m] = (loss(sys, &a, spec, &w) - loss(sys, &b, spec, &w)) / (2.0 * e);
    }
    let mut fd_p = vec![0.0; p.len()];
    for m in 0..p.len() {
        let e = eps_rel * p[m].abs().max(1e-3);
        let (mut a, mut b) = (p.clone(), p.clone());
        a[m] += e;
        b[m] -= e;
        fd_p[m] = (loss(&sys.with_params(&a), y0, spec, &w)
            - loss(&sys.with_params(&b), y0, spec, &w))
            / (2.0 * e);
    }
    let gmax = fd_y0
        .iter()
        .chain(&fd_p)
        .fold(0.0f64, |m, v| m.max(v.abs()));
    for (name, adj, fd) in [("y0", &y0_bar, &fd_y0), ("p", &p_bar, &fd_p)] {
        assert_eq!(adj.len(), fd.len());
        for m in 0..fd.len() {
            let err = (adj[m] - fd[m]).abs();
            assert!(
                err <= tol * (fd[m].abs() + 1e-3 * gmax),
                "{name}[{m}]: adjoint {} vs fd {} (err {err:e})",
                adj[m],
                fd[m]
            );
        }
    }
}

struct Case {
    name: &'static str,
    t1: f64,
}

/// For each case: constant-step Tsit5 (the numerical map is smooth, so the adjoint must match
/// central differences to FD accuracy, tol 1e-5; roundoff in the FD limits it), then PID Tsit5 with tight tolerances (the
/// frozen-step gradient differs from the true derivative of the adaptive map by about the
/// truncation error, ~1e-9 here, and an accept/reject flip under perturbation adds about
/// 1e-10 / eps = 1e-5; tol 1e-4 is a margin), then Euler.
fn run_case<S: TestSystem>(case: Case, sys: &S, y0: &[f64]) {
    let ts = linspace(0.0, case.t1, 101);
    let dt = case.t1 / 400.0;

    let mut spec = SolveSpec::new(0.0, case.t1, dt, ts.clone());
    spec.control = StepControl::Constant;
    println!("{}: tsit5 constant", case.name);
    check_adjoint(sys, y0, &spec, 1e-5, 1e-5);

    let mut spec = SolveSpec::new(0.0, case.t1, 0.1, ts.clone());
    spec.control = StepControl::Pid(PidController::with_tolerances(1e-10, 1e-13));
    println!("{}: tsit5 pid", case.name);
    check_adjoint(sys, y0, &spec, 1e-5, 1e-4);

    let mut spec = SolveSpec::new(0.0, case.t1, dt / 10.0, ts);
    spec.method = Method::Euler;
    spec.control = StepControl::Constant;
    println!("{}: euler", case.name);
    check_adjoint(sys, y0, &spec, 1e-5, 1e-5);
}

#[test]
fn adjoint_exp_decay() {
    run_case(
        Case {
            name: "exp_decay",
            t1: 10.0,
        },
        &ExpDecay { k: 0.7 },
        &[1.0],
    );
}

#[test]
fn adjoint_logistic() {
    run_case(
        Case {
            name: "logistic",
            t1: 20.0,
        },
        &Logistic { r: 1.3, k: 10.0 },
        &[0.1],
    );
}

#[test]
fn adjoint_sir() {
    run_case(
        Case {
            name: "sir",
            t1: 100.0,
        },
        &Sir {
            beta: 0.4,
            gamma: 0.1,
            n: 1000.0,
        },
        &[990.0, 10.0, 0.0],
    );
}

#[test]
fn adjoint_lotka_volterra() {
    run_case(
        Case {
            name: "lotka_volterra",
            t1: 50.0,
        },
        &LotkaVolterra {
            a: 1.1,
            b: 0.4,
            c: 0.1,
            d: 0.4,
        },
        &[10.0, 10.0],
    );
}

#[test]
fn adjoint_with_final_state_cotangent() {
    // loss = y_final[0] for exp decay: d/dy0 = exp(-k t1), d/dk = -t1 y0 exp(-k t1).
    let sys = ExpDecay { k: 0.7 };
    let mut spec = SolveSpec::new(0.0, 4.0, 0.1, vec![]);
    spec.control = StepControl::Constant;
    let (_, tape) = solve_with_tape(&sys, &mut (), &[1.0], &spec);
    let (y0_bar, p_bar) = adjoint_with_final(&sys, &mut (), &tape, &spec, &[], Some(&[1.0]));
    let e = (-0.7f64 * 4.0).exp();
    // Constant-step Tsit5 error with h = 0.1 on this problem is ~1e-9.
    assert!((y0_bar[0] - e).abs() < 1e-7);
    assert!((p_bar[0] + 4.0 * e).abs() < 1e-6);
}
