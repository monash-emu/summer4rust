//! Jump times (`SolveSpec::jump_ts`): diffrax's `ClipStepSizeController` semantics, the tape's step
//! ends and the adjoint over them. Spec: `docs/specs/jump-times.md` section 6.1.
//!
//! The step-count bounds come from diffrax 0.7.2 runs of the same toy problems (spec section 1.2):
//! linear forcing 81 accepted / 118 rejected without jumps and 51 / 7 with; step forcing
//! 124 / 258 without and 42 / 5 with. The bounds here leave room for last-bit differences.

use std::cell::RefCell;

use summer4_solve::testing::{
    ExpDecay, ForcedLinear, ForcedStep, LotkaVolterra, Sir, forced_jumps,
};
use summer4_solve::*;

mod common;
use common::{check_adjoint, linspace};

fn up(x: f64) -> f64 {
    x.next_up()
}

fn down(x: f64) -> f64 {
    x.next_down()
}

fn forced_spec(jumps: bool) -> SolveSpec {
    let mut spec = SolveSpec::new(0.0, 20.0, 0.1, linspace(0.0, 20.0, 41));
    spec.control = StepControl::Pid(PidController::with_tolerances(1e-6, 1e-9));
    if jumps {
        spec.jump_ts = forced_jumps();
    }
    spec
}

#[test]
fn jumps_cut_rejections_linear() {
    let sys = ForcedLinear { k: 0.5 };
    let off = solve(&sys, &mut (), &[0.0], &forced_spec(false));
    let on = solve(&sys, &mut (), &[0.0], &forced_spec(true));
    println!(
        "linear: off {}/{}, on {}/{}",
        off.stats.accepted, off.stats.rejected, on.stats.accepted, on.stats.rejected
    );
    assert_eq!(off.status, Status::Success);
    assert!(off.stats.rejected >= 100, "off: {:?}", off.stats);
    assert_eq!(on.status, Status::Success);
    assert!(on.stats.rejected <= 10, "on: {:?}", on.stats);
    assert!(on.stats.accepted <= 60, "on: {:?}", on.stats);
    assert_eq!(on.stats.jumps, 9);
    assert_eq!(off.stats.jumps, 0);
}

#[test]
fn jumps_cut_rejections_step() {
    let sys = ForcedStep { k: 0.5 };
    let off = solve(&sys, &mut (), &[0.0], &forced_spec(false));
    let on = solve(&sys, &mut (), &[0.0], &forced_spec(true));
    println!(
        "step: off {}/{}, on {}/{}",
        off.stats.accepted, off.stats.rejected, on.stats.accepted, on.stats.rejected
    );
    assert!(off.stats.rejected >= 200, "off: {:?}", off.stats);
    assert_eq!(on.status, Status::Success);
    assert!(on.stats.rejected <= 10, "on: {:?}", on.stats);
    assert!(on.stats.accepted <= 50, "on: {:?}", on.stats);
    assert_eq!(on.stats.jumps, 9);
}

#[test]
fn steps_land_on_jumps() {
    for sys_step in [false, true] {
        let spec = forced_spec(true);
        let tape = if sys_step {
            solve_with_tape(&ForcedStep { k: 0.5 }, &mut (), &[0.0], &spec).1
        } else {
            solve_with_tape(&ForcedLinear { k: 0.5 }, &mut (), &[0.0], &spec).1
        };
        let (ts, ends) = (tape.step_times(), tape.step_ends());
        for j in forced_jumps() {
            assert!(ends.contains(&down(j)), "no step ends at prev_float({j})");
            assert!(ts.contains(&up(j)), "no step starts at next_float({j})");
            for s in 0..ends.len() {
                assert!(
                    !(ts[s] <= j && j <= ends[s]),
                    "step {s} = [{}, {}] contains {j}",
                    ts[s],
                    ends[s]
                );
            }
        }
    }
}

/// Records every time `rhs` is evaluated at.
struct Recording<S> {
    inner: S,
    times: RefCell<Vec<f64>>,
}

impl<S: OdeSystem<Workspace = ()>> OdeSystem for Recording<S> {
    type Workspace = ();
    fn dim(&self) -> usize {
        self.inner.dim()
    }
    fn workspace(&self) {}
    fn rhs(&self, _: &mut (), t: f64, y: &[f64], dy: &mut [f64]) {
        self.times.borrow_mut().push(t);
        self.inner.rhs(&mut (), t, y, dy);
    }
}

#[test]
fn fsal_restarts_after_jump() {
    let sys = Recording {
        inner: ForcedStep { k: 0.5 },
        times: RefCell::new(Vec::new()),
    };
    let sol = solve(&sys, &mut (), &[0.0], &forced_spec(true));
    assert_eq!(sol.status, Status::Success);
    let times = sys.times.borrow();
    for j in forced_jumps() {
        assert!(
            !times.iter().any(|&t| t > down(j) && t < up(j)),
            "rhs evaluated at the jump {j}"
        );
        assert!(
            times.contains(&up(j)),
            "no first-stage evaluation at next_float({j})"
        );
    }
    let s = &sol.stats;
    let attempts = s.accepted + s.rejected;
    assert_eq!(times.len(), s.rhs_evals);
    assert!(s.rhs_evals >= 1 + 6 * attempts + s.jumps, "{s:?}");
    assert!(
        s.rhs_evals <= 1 + 6 * attempts + s.jumps + s.rejected,
        "{s:?}"
    );
}

#[test]
fn save_at_jump_uses_post_jump_step() {
    let sys = ForcedLinear { k: 0.5 };
    let mut spec = forced_spec(true);
    spec.save_ts = vec![4.0];
    let (sol_a, tape_a) = solve_with_tape(&sys, &mut (), &[0.0], &spec);
    assert!(tape_a.step_times().contains(&up(4.0)));
    spec.save_ts = vec![down(4.0)];
    let (sol_b, tape_b) = solve_with_tape(&sys, &mut (), &[0.0], &spec);
    assert_eq!(tape_a.step_times(), tape_b.step_times());
    assert!(
        (sol_a.y(0)[0] - sol_b.y(0)[0]).abs() < 1e-14,
        "{} vs {}",
        sol_a.y(0)[0],
        sol_b.y(0)[0]
    );
}

#[test]
fn empty_jumps_are_bitwise_unchanged() {
    fn same<S: summer4_solve::testing::TestSystem>(sys: &S, y0: &[f64], t1: f64) {
        let ts = linspace(0.0, t1, 51);
        let mut spec = SolveSpec::new(0.0, t1, 0.1, ts);
        let (a, ta) = solve_with_tape(sys, &mut (), y0, &spec);
        // All outside (t0, t1); `jump_ts` must be sorted.
        spec.jump_ts = vec![-1.0, t1, t1 + 1.0];
        let (b, tb) = solve_with_tape(sys, &mut (), y0, &spec);
        assert_eq!(a.status, Status::Success);
        assert_eq!(a.ys, b.ys);
        assert_eq!(a.ts, b.ts);
        assert_eq!(
            (
                a.stats.accepted,
                a.stats.rejected,
                a.stats.rhs_evals,
                a.stats.jumps
            ),
            (
                b.stats.accepted,
                b.stats.rejected,
                b.stats.rhs_evals,
                b.stats.jumps
            )
        );
        assert_eq!(ta.step_times(), tb.step_times());
        assert_eq!(ta.step_ends(), tb.step_ends());
    }
    same(&ExpDecay { k: 0.7 }, &[1.0], 10.0);
    same(
        &Sir {
            beta: 0.4,
            gamma: 0.1,
            n: 1000.0,
        },
        &[990.0, 10.0, 0.0],
        100.0,
    );
    same(
        &LotkaVolterra {
            a: 1.1,
            b: 0.4,
            c: 0.1,
            d: 0.4,
        },
        &[10.0, 10.0],
        50.0,
    );
}

#[test]
fn jump_within_50_ulp_of_t1_is_noop() {
    let sys = ExpDecay { k: 0.7 };
    let t1 = 10.0;
    let mut j = t1;
    for _ in 0..50 {
        j = down(j);
    }
    let ts = linspace(0.0, t1, 51);
    let mut spec = SolveSpec::new(0.0, t1, 0.1, ts);
    let (a, ta) = solve_with_tape(&sys, &mut (), &[1.0], &spec);
    spec.jump_ts = vec![j];
    let (b, tb) = solve_with_tape(&sys, &mut (), &[1.0], &spec);
    assert_eq!(a, b);
    assert_eq!(ta.step_times(), tb.step_times());
    assert_eq!(ta.step_ends(), tb.step_ends());
}

#[test]
fn invalid_jump_ts() {
    let sys = ExpDecay { k: 1.0 };
    let status = |jumps: Vec<f64>, constant: bool| {
        let mut spec = SolveSpec::new(0.0, 10.0, 0.1, vec![]);
        spec.jump_ts = jumps;
        if constant {
            spec.control = StepControl::Constant;
        }
        solve(&sys, &mut (), &[1.0], &spec).status
    };
    let msg = Status::InvalidSpec("jump_ts must be finite and non-decreasing");
    assert_eq!(status(vec![f64::NAN], false), msg);
    assert_eq!(status(vec![f64::INFINITY], false), msg);
    assert_eq!(status(vec![2.0, 1.0], false), msg);
    assert_eq!(
        status(vec![2.0], true),
        Status::InvalidSpec("jump_ts needs an adaptive (PID) controller")
    );
    assert_eq!(status(vec![], true), Status::Success);
}

#[test]
fn adjoint_with_jumps_matches_fd() {
    let mut spec = forced_spec(true);
    spec.control = StepControl::Pid(PidController::with_tolerances(1e-10, 1e-13));
    // Same justification as `run_case`'s PID row in solver.rs: eps 1e-5, tol 1e-4.
    check_adjoint(&ForcedLinear { k: 0.5 }, &[0.0], &spec, 1e-5, 1e-4);
    check_adjoint(&ForcedStep { k: 0.5 }, &[0.0], &spec, 1e-5, 1e-4);
}

#[test]
fn adjoint_tape_ends() {
    let spec = forced_spec(true);
    let (sol, tape) = solve_with_tape(&ForcedLinear { k: 0.5 }, &mut (), &[0.0], &spec);
    let (ts, ends) = (tape.step_times(), tape.step_ends());
    assert_eq!(ends.len(), sol.stats.accepted);
    assert_eq!(ts.len(), ends.len() + 1);
    let jumps = forced_jumps();
    let mut at_jump = 0;
    for s in 0..ends.len() {
        if jumps.iter().any(|&j| ends[s] == down(j)) {
            at_jump += 1;
            assert_eq!(ts[s + 1], up(up(ends[s])), "step {s}");
        } else {
            assert_eq!(ts[s + 1], ends[s], "step {s}");
        }
    }
    assert_eq!(at_jump, 9);
    assert_eq!(*ts.last().unwrap(), 20.0);
}
