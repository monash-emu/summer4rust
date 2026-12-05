//! Solve configuration and results.

use std::sync::Arc;

/// The integration method. A closed set; Heun and Dopri5 come later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Explicit Euler (order 1, no error estimate, linear interpolation). Needs
    /// [`StepControl::Constant`].
    Euler,
    /// Tsitouras 5(4), 7 stages, FSAL, with its own 5th-order dense output.
    Tsit5,
}

/// diffrax's `PIDController` (v0.7.2): the coefficients, the factor limits and the optional step
/// bounds. With the defaults (`pcoeff = 0, icoeff = 1, dcoeff = 0`) it is an I-controller.
///
/// The error norm is fixed to the RMS norm (`optx.rms_norm`), as in summer4.
#[derive(Clone, Debug, PartialEq)]
pub struct PidController {
    /// Relative tolerance.
    pub rtol: f64,
    /// Absolute tolerance.
    pub atol: f64,
    /// Proportional coefficient.
    pub pcoeff: f64,
    /// Integral coefficient.
    pub icoeff: f64,
    /// Derivative coefficient.
    pub dcoeff: f64,
    /// Safety factor multiplying the proposed step-size factor.
    pub safety: f64,
    /// Smallest factor applied to a *rejected* step (accepted steps use a floor of 1).
    pub factormin: f64,
    /// Largest factor applied to an *accepted* step (rejected steps use `safety` as ceiling).
    pub factormax: f64,
    /// Minimum step size (diffrax's `force_dtmin = True` behaviour: steps at `dtmin` are accepted).
    pub dtmin: Option<f64>,
    /// Maximum step size.
    pub dtmax: Option<f64>,
}

impl Default for PidController {
    /// diffrax's defaults, with summer4's tolerances `rtol = 1e-6`, `atol = 1e-9`.
    fn default() -> Self {
        Self {
            rtol: 1e-6,
            atol: 1e-9,
            pcoeff: 0.0,
            icoeff: 1.0,
            dcoeff: 0.0,
            safety: 0.9,
            factormin: 0.2,
            factormax: 10.0,
            dtmin: None,
            dtmax: None,
        }
    }
}

impl PidController {
    /// Default coefficients with the given tolerances.
    pub fn with_tolerances(rtol: f64, atol: f64) -> Self {
        Self {
            rtol,
            atol,
            ..Self::default()
        }
    }
}

/// A fixed sequence of Tsit5 steps (spec perf-phase-d.md section 5): step `s` integrates
/// `[starts[s], ends[s]]`. Recorded from an accepted adaptive step sequence
/// ([`crate::Tape::step_grid`]); solving with [`StepControl::Grid`] replays it with no
/// controller and no rejected attempts, and reports the local error estimate of every step
/// against `rtol` / `atol` ([`Stats::over_tol`], [`Solution::max_err_norm`]).
///
/// Invariants (checked by [`StepGrid::new`]): `starts.len() == ends.len() >= 1`; every value
/// finite; `starts[s] < ends[s]`; `ends[s] <= starts[s + 1]` (equal, or `next_float(J)` after the
/// step that ended at `prev_float(J)` of a jump `J`); `jump_ts` finite and non-decreasing;
/// `rtol > 0`, `atol >= 0`, both finite.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct StepGrid {
    /// Start of each step (`starts[0]` is the solve's `t0`).
    pub starts: Arc<[f64]>,
    /// End of each step (the last is the solve's `t1`).
    pub ends: Arc<[f64]>,
    /// The jump times the grid was recorded with; a solve on the grid must pass the same list
    /// (bitwise) in [`SolveSpec::jump_ts`].
    pub jump_ts: Arc<[f64]>,
    /// Tolerances the error estimate is reported against (the adaptive solve's own, unscaled).
    pub rtol: f64,
    /// See `rtol`.
    pub atol: f64,
}

impl StepGrid {
    /// Check the invariants above. Errors (exact strings):
    /// `"step grid is empty"`, `"step grid starts and ends differ in length"`,
    /// `"step grid times must be finite"`, `"step grid step must have start < end"`,
    /// `"step grid steps must not overlap or go backwards"`,
    /// `"step grid jump times must be finite and non-decreasing"`,
    /// `"step grid tolerances must be finite with rtol > 0 and atol >= 0"`.
    pub fn new(
        starts: Vec<f64>,
        ends: Vec<f64>,
        jump_ts: Vec<f64>,
        rtol: f64,
        atol: f64,
    ) -> Result<StepGrid, &'static str> {
        if starts.is_empty() {
            return Err("step grid is empty");
        }
        if starts.len() != ends.len() {
            return Err("step grid starts and ends differ in length");
        }
        for (&s, &e) in starts.iter().zip(&ends) {
            if !s.is_finite() || !e.is_finite() {
                return Err("step grid times must be finite");
            }
            if s >= e {
                return Err("step grid step must have start < end");
            }
        }
        for i in 0..starts.len() - 1 {
            if ends[i] > starts[i + 1] {
                return Err("step grid steps must not overlap or go backwards");
            }
        }
        let mut prev = f64::NEG_INFINITY;
        for &j in &jump_ts {
            if !j.is_finite() || j < prev {
                return Err("step grid jump times must be finite and non-decreasing");
            }
            prev = j;
        }
        if !(rtol.is_finite() && atol.is_finite() && rtol > 0.0 && atol >= 0.0) {
            return Err("step grid tolerances must be finite with rtol > 0 and atol >= 0");
        }
        Ok(StepGrid {
            starts: starts.into(),
            ends: ends.into(),
            jump_ts: jump_ts.into(),
            rtol,
            atol,
        })
    }

    /// Number of steps.
    pub fn len(&self) -> usize {
        self.starts.len()
    }

    /// Always false for a valid grid (kept for clippy's `len_without_is_empty`).
    pub fn is_empty(&self) -> bool {
        false
    }
}

/// How the step size is chosen.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum StepControl {
    /// diffrax's `ConstantStepSize`. The first step is `dt0`; the following step ends lie on the
    /// uniform grid `t0 + (t1 - t0) * k / n` with `n = ceil((t1 - t0) / nextafter(dt0))`, so the
    /// step is only `dt0` when `dt0` divides the span.
    Constant,
    /// diffrax's `PIDController` (adaptive; the method must provide an error estimate).
    Pid(PidController),
    /// A recorded step sequence (Tsit5 only; spec perf-phase-d.md section 5). Every step is
    /// accepted; `max_steps` and `dt0` are ignored.
    Grid(Arc<StepGrid>),
}

/// Everything that defines a solve apart from the system and `y0`.
#[derive(Clone, Debug, PartialEq)]
pub struct SolveSpec {
    /// Start time.
    pub t0: f64,
    /// End time (`>= t0`; integration is forward only).
    pub t1: f64,
    /// First step size (`> 0`); for [`StepControl::Constant`] also fixes the grid (see there).
    pub dt0: f64,
    /// Times at which to save the state; non-decreasing and inside `[t0, t1]`.
    pub save_ts: Vec<f64>,
    /// Method.
    pub method: Method,
    /// Step-size control.
    pub control: StepControl,
    /// Maximum number of loop iterations (accepted plus rejected attempts).
    pub max_steps: usize,
    /// Times at which the vector field is not smooth (diffrax `PIDController(..., jump_ts=...)`, i.e.
    /// `ClipStepSizeController`). A step never crosses one: it ends at `prev_float(J)` and the next
    /// starts at `next_float(J)` with a fresh first stage. Finite and non-decreasing; values outside
    /// `(t0, t1)` have no effect. Only with [`StepControl::Pid`] or [`StepControl::Grid`]. Empty:
    /// none (the default).
    pub jump_ts: Vec<f64>,
}

impl SolveSpec {
    /// A spec with summer4's defaults: Tsit5, `PidController::default()` and
    /// [`SolveSpec::default_max_steps`].
    pub fn new(t0: f64, t1: f64, dt0: f64, save_ts: Vec<f64>) -> Self {
        Self {
            t0,
            t1,
            dt0,
            save_ts,
            method: Method::Tsit5,
            control: StepControl::Pid(PidController::default()),
            max_steps: Self::default_max_steps(t0, t1, dt0),
            jump_ts: Vec::new(),
        }
    }

    /// summer4's default `max_steps`: `max(4096, ceil((t1 - t0) / dt) * 64)`.
    pub fn default_max_steps(t0: f64, t1: f64, dt: f64) -> usize {
        let n = ((t1 - t0) / dt).ceil();
        let n = if n.is_finite() && n > 0.0 {
            n as usize
        } else {
            0
        };
        n.saturating_mul(64).max(4096)
    }
}

/// Outcome of a solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Reached `t1`.
    Success,
    /// `max_steps` iterations ran out before `t1` (diffrax `throw=False`: no error is raised; saves
    /// not reached hold `inf`, in both `ts` and `ys`).
    MaxStepsReached,
    /// The spec was rejected before integrating (reason attached); nothing was computed.
    InvalidSpec(&'static str),
}

/// Step counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Accepted steps.
    pub accepted: usize,
    /// Rejected steps.
    pub rejected: usize,
    /// Calls to [`crate::OdeSystem::rhs`].
    pub rhs_evals: usize,
    /// Accepted steps that ended at `prev_float` of a jump time (the next step restarted after it).
    pub jumps: usize,
    /// Accepted steps whose error norm was not below 1 (the adaptive controller would have rejected
    /// them). Always 0 under `StepControl::Pid` unless `dtmin` forces a step.
    pub over_tol: usize,
}

/// Result of a solve.
#[derive(Clone, Debug, PartialEq)]
pub struct Solution {
    /// Save times: `save_ts[i]` if reached, else `inf` (as in diffrax).
    pub ts: Vec<f64>,
    /// Saved states, `n_save x dim` row-major; rows not reached hold `inf`.
    pub ys: Vec<f64>,
    /// State dimension (row length of `ys`).
    pub dim: usize,
    /// Step counts.
    pub stats: Stats,
    /// Outcome.
    pub status: Status,
    /// Time reached (`t1` on success; the last accepted step end otherwise).
    pub t_final: f64,
    /// State at `t_final` (the solver's own `y1`, like diffrax's `SubSaveAt(t1=True)`).
    pub y_final: Vec<f64>,
    /// Largest RMS error norm (`err / (atol + rtol max(|y0|, |y1|))`, the controller's measure) over
    /// the accepted steps: below 1 under `StepControl::Pid`; any value on a grid (NaN counts as
    /// `+inf`). 0.0 for Euler, `StepControl::Constant`, an empty or invalid solve.
    pub max_err_norm: f64,
}

impl Solution {
    /// Row `i` of `ys`.
    pub fn y(&self, i: usize) -> &[f64] {
        &self.ys[i * self.dim..(i + 1) * self.dim]
    }
}

/// Implementation switches for the solver's inner loops (performance track, spec
/// `docs/specs/perf-phase-b.md`). Every combination gives bitwise-identical results (same
/// operations in the same order); the switches exist for equivalence tests, A/B timing and
/// bisecting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SolverKernels {
    /// Tsit5 adjoint: evaluate each stage once into its own workspace and reverse it with
    /// [`crate::OdeVjp::rhs_vjp_after_rhs`]; reuse the next step's first-stage evaluation for a
    /// step's last stage when both are the same point. `false`: the original adjoint, which
    /// recomputes every stage and calls [`crate::OdeVjp::rhs_vjp`].
    pub reuse_stages: bool,
    /// Stage combinations, error estimate, dense output and the adjoint's save loop as
    /// vectorisable loops (component order unchanged). `false`: the original loops.
    pub vector_loops: bool,
}

impl Default for SolverKernels {
    /// Every switch on.
    fn default() -> Self {
        Self {
            reuse_stages: true,
            vector_loops: true,
        }
    }
}

impl SolverKernels {
    /// The original solver loops and adjoint (every switch off).
    pub fn reference() -> Self {
        Self {
            reuse_stages: false,
            vector_loops: false,
        }
    }
}
