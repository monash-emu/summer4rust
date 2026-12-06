//! No heap allocation per step: the allocation count of `solve` must not depend on the number of
//! steps. A counting global allocator tallies allocations made by the test thread only.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use summer4_solve::testing::{ForcedLinear, Sir, forced_jumps};
use summer4_solve::*;

struct Counting;

thread_local! {
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: forwards every call to the system allocator unchanged; the counter is a const-initialised
// thread-local `Cell` without a destructor, so touching it inside the allocator cannot allocate or
// recurse. The test below exercises this allocator on every allocation it makes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNT.with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn allocs_of(t1: f64, method: Method, control: StepControl) -> (usize, usize) {
    let sys = Sir {
        beta: 0.4,
        gamma: 0.1,
        n: 1000.0,
    };
    let save_ts: Vec<f64> = (0..11).map(|i| t1 * i as f64 / 10.0).collect();
    let mut spec = SolveSpec::new(0.0, t1, 0.1, save_ts);
    spec.method = method;
    spec.control = control;
    let mut ws = ();
    let y0 = [990.0, 10.0, 0.0];
    let before = COUNT.with(|c| c.get());
    let sol = solve(&sys, &mut ws, &y0, &spec);
    let after = COUNT.with(|c| c.get());
    assert_eq!(sol.status, Status::Success);
    (after - before, sol.stats.accepted + sol.stats.rejected)
}

#[test]
fn solve_allocation_count_is_independent_of_step_count() {
    for (method, control) in [
        (Method::Tsit5, StepControl::Pid(PidController::default())),
        (Method::Tsit5, StepControl::Constant),
        (Method::Euler, StepControl::Constant),
    ] {
        let (a_short, n_short) = allocs_of(10.0, method, control.clone());
        let (a_long, n_long) = allocs_of(1000.0, method, control);
        assert!(n_long > 5 * n_short, "steps {n_short} vs {n_long}");
        assert_eq!(
            a_short, a_long,
            "allocations changed with step count ({method:?})"
        );
        // Setup only: solution buffers, state, stage buffers.
        assert!(a_short < 40, "setup allocations: {a_short}");
    }
}

/// With jump times the count still does not depend on the number of steps: `t1 = 20` against
/// `t1 = 40`, with `forced_jumps()` shifted by 20 added for the longer run.
#[test]
fn solve_with_jumps_allocation_count_is_independent_of_step_count() {
    let run = |t1: f64| {
        let sys = ForcedLinear { k: 0.5 };
        let save_ts: Vec<f64> = (0..11).map(|i| t1 * i as f64 / 10.0).collect();
        let mut spec = SolveSpec::new(0.0, t1, 0.1, save_ts);
        let mut jumps = forced_jumps();
        if t1 > 20.0 {
            jumps.extend(forced_jumps().iter().map(|j| j + 20.0));
        }
        spec.jump_ts = jumps;
        let before = COUNT.with(|c| c.get());
        let sol = solve(&sys, &mut (), &[0.0], &spec);
        let after = COUNT.with(|c| c.get());
        assert_eq!(sol.status, Status::Success);
        (after - before, sol.stats.jumps)
    };
    let (a_short, j_short) = run(20.0);
    let (a_long, j_long) = run(40.0);
    assert_eq!((j_short, j_long), (9, 18));
    assert_eq!(
        a_short, a_long,
        "allocations changed with the number of steps"
    );
    assert!(a_short < 40, "setup allocations: {a_short}");
}

/// The adjoint allocates only before its step loop; the count does not depend on the step count
/// (perf-phase-b.md section 7.1).
#[test]
fn adjoint_allocation_count_is_independent_of_step_count() {
    let sys = Sir {
        beta: 0.4,
        gamma: 0.1,
        n: 1000.0,
    };
    let y0 = [990.0, 10.0, 0.0];
    let run = |t1: f64, kernels: SolverKernels| {
        let save_ts: Vec<f64> = (0..11).map(|i| t1 * i as f64 / 10.0).collect();
        let mut spec = SolveSpec::new(0.0, t1, 0.1, save_ts);
        spec.method = Method::Tsit5;
        spec.control = StepControl::Pid(PidController::default());
        let (sol, tape) = solve_with_tape(&sys, &mut (), &y0, &spec);
        assert_eq!(sol.status, Status::Success);
        let ys_bar = vec![1.0; spec.save_ts.len() * sys.dim()];
        let before = COUNT.with(|c| c.get());
        let _ = adjoint_with_kernels(&sys, &mut (), &tape, &spec, &ys_bar, None, kernels);
        let after = COUNT.with(|c| c.get());
        after - before
    };
    for kernels in [SolverKernels::default(), SolverKernels::reference()] {
        let a_short = run(10.0, kernels);
        let a_long = run(1000.0, kernels);
        assert_eq!(
            a_short, a_long,
            "adjoint allocations changed with step count ({kernels:?})"
        );
        assert!(a_short < 40, "adjoint setup allocations: {a_short}");
    }
}
