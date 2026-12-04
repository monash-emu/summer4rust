//! ODE solvers that reproduce diffrax's `Tsit5` with `PIDController` (and `Euler` with
//! `ConstantStepSize`), with a discrete adjoint over the accepted steps.
//!
//! The crate knows nothing about compartmental models: a model implements [`OdeSystem`] (and
//! [`OdeVjp`] for gradients). The reference is diffrax 0.7.2; where this crate makes a choice that
//! affects the step sequence it follows that source, not its documentation:
//!
//! * The step is carried as a pair `(t0, t1)` and `h = t1 - t0` (never a stored `h`).
//! * Error norm: RMS of `err / (atol + rtol * max(|y0|, |y1|))`; accept iff `< 1`.
//! * Step factor: `safety * inv^(1/5)` (I-controller, `error_order = 5`), clipped to
//!   `[1, factormax]` when accepted and `[factormin, safety]` when rejected.
//! * A kept step whose proposed end exceeds `t1 - 100 ulp` ends exactly at `t1`.
//! * Saves are made after each *accepted* step for every pending `ts[i] <= t1_step` by
//!   evaluating the step's interpolant (Tsit5: its 5th-order dense output; Euler: linear).
//! * `jump_ts` (diffrax's `ClipStepSizeController`): a step never crosses a jump `J`; it ends at
//!   `prev_float(J)`, the next starts at `next_float(J)` and re-evaluates its first stage (no FSAL
//!   reuse). [`Tape::step_times`] then holds `next_float(J)` and [`Tape::step_ends`] the end of
//!   each accepted step.
//! * `max_steps` counts accepted and rejected attempts; on exhaustion the solve returns
//!   [`Status::MaxStepsReached`] and saves not reached hold `inf` (diffrax `throw=False`).
//!
//! Gradients: [`adjoint`] differentiates the method with the realised step sequence frozen, which
//! is what `jax.grad` through `diffeqsolve` computes (diffrax stops gradients through the step-size
//! controller).

mod adjoint;
mod controller;
mod solve;
mod spec;
mod system;
mod tsit5;

#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use adjoint::{adjoint, adjoint_with_final};
pub use solve::{Tape, solve, solve_with_tape};
pub use spec::{Method, PidController, Solution, SolveSpec, Stats, Status, StepControl};
pub use system::{OdeSystem, OdeVjp};
