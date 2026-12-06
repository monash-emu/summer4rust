//! End-to-end gradients (card M6; `docs/specs/saves-outputs-likelihood.md` section 3).
//!
//! [`SavedModel::run_with_tape`] solves like [`SavedModel::run`] and keeps the step record;
//! [`SavedModel::vjp`] turns cotangents of the saved arrays into cotangents of the flat
//! parameters (and of `y0` when the caller supplied it):
//!
//! 1. save cotangents go through [`Prepared::save_vjp`] at every reached unique save time,
//!    giving `ys_bar` and a direct `H_bar`;
//! 2. [`summer4_solve::adjoint_with_kernels`] replays the accepted steps, giving `y0_bar` and
//!    the per-stage `H_bar` of `rhs_vjp`;
//! 3. [`Prepared::run_vjp_full`] carries `H_bar`, `y0_bar` and the closed-root cotangents back
//!    to `p`.
//!
//! The result is the exact gradient of "run the method on the realised accepted steps"
//! (diffrax's discretise-then-optimise, step-size controller under `stop_gradient`), so it
//! differs from the true derivative of the ODE solution by the solver's own error.

use std::sync::Arc;

use indexmap::IndexMap;
use summer4_solve::{
    OdeSystem, Solution, SolveSpec, SolverKernels, StepGrid, Tape, adjoint_with_kernels,
    solve_with_tape_kernels,
};

use crate::error::ModelError;
use crate::prepared::Prepared;
use crate::run::{RawResult, RunSpec, SaveSchedule};
use crate::save::SavedModel;

type Result<T> = std::result::Result<T, ModelError>;

/// A run recorded for the reverse pass: the prepared model, the solver's step record and the
/// save schedule.
#[derive(Debug)]
pub struct RunTape<'m> {
    prepared: Prepared<'m>,
    solve: Tape,
    sol: Solution,
    schedule: SaveSchedule,
}

impl<'m> RunTape<'m> {
    /// The prepared model the run used.
    pub fn prepared(&self) -> &Prepared<'m> {
        &self.prepared
    }

    /// The solver's step record (accepted step times, `Tape::step_times`).
    pub fn solve_tape(&self) -> &Tape {
        &self.solve
    }

    /// The save schedule the run used.
    pub fn schedule(&self) -> &SaveSchedule {
        &self.schedule
    }

    /// The raw solution at the unique save times.
    pub fn solution(&self) -> &Solution {
        &self.sol
    }
}

/// The gradient of a scalar loss with respect to a run's inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct Grad {
    /// Cotangent of the flat parameters (the saved model's own layout, `SavedModel::params`).
    pub p_bar: Vec<f64>,
    /// Cotangent of the initial state; `Some` when `y0` came from the caller, `None` when the
    /// model's own initial population produced it (its cotangent is already inside `p_bar`).
    pub y0_bar: Option<Vec<f64>>,
}

impl SavedModel {
    /// Like [`SavedModel::run`], keeping what [`SavedModel::vjp`] needs. Refuses first with
    /// `HardConditionsRefused` when the model has hard parameter thresholds and did not opt in
    /// with `allow_hard_conditions` (card C1).
    pub fn run_with_tape<'m>(
        &'m self,
        prepared: Prepared<'m>,
        spec: &RunSpec,
    ) -> Result<(RawResult, RunTape<'m>)> {
        self.run_with_tape_on(prepared, spec, None)
    }

    /// [`SavedModel::run_with_tape`] on a recorded step grid (`None`: the adaptive solve).
    pub fn run_with_tape_on<'m>(
        &'m self,
        prepared: Prepared<'m>,
        spec: &RunSpec,
        grid: Option<&Arc<StepGrid>>,
    ) -> Result<(RawResult, RunTape<'m>)> {
        self.model.check_calibratable()?;
        debug_assert!(std::ptr::eq(prepared.model(), &self.model));
        let mut schedule = SaveSchedule::new(&self.plan, spec)?;
        schedule.set_jumps(&self.model, &prepared, spec.jumps);
        if let Some(g) = grid {
            schedule.use_grid(g)?;
        }
        let mut ws = prepared.workspace();
        let kernels = self
            .model
            .src
            .as_ref()
            // A model compiled without a source (no TapeOptions recorded) uses the default kernels.
            .map_or_else(SolverKernels::default, |s| s.opts.tape.solver_kernels());
        let (sol, solve) = solve_with_tape_kernels(
            &prepared,
            &mut ws,
            &prepared.solve_y0(),
            &schedule.solve,
            kernels,
        );
        let raw = self.assemble(&prepared, &mut ws, &schedule, sol.clone());
        Ok((
            raw,
            RunTape {
                prepared,
                solve,
                sol,
                schedule,
            },
        ))
    }

    /// Back-propagate. `s_bar[key]` is the cotangent of that request's saved array
    /// (`n_times x width`, row-major, as in [`crate::RawSave::values`]); keys left out count as
    /// zero. `closed_bar` is the cotangent of [`Prepared::closed`] (empty for none).
    ///
    /// Rows the solver never reached contribute nothing. Refuses like
    /// [`SavedModel::run_with_tape`].
    pub fn vjp(
        &self,
        tape: &RunTape<'_>,
        s_bar: &IndexMap<Arc<str>, Vec<f64>>,
        closed_bar: &[f64],
    ) -> Result<Grad> {
        self.model.check_calibratable()?;
        let prepared = &tape.prepared;
        let sched = &tape.schedule;
        let layout = self.layout();
        let n = prepared.dim();
        let n_model = prepared.y0().len();
        let width = layout.width;
        let bad = |key: &str, reason: String| ModelError::BadSaveTimes {
            key: key.to_string(),
            reason,
        };

        let mut ys_bar = vec![0.0; sched.unique.len() * n];
        let mut h_bar = vec![0.0; prepared.h().len()];
        let mut ws = prepared.workspace();
        // S_bar[j]: the save cotangent at unique time j.
        let mut sj = vec![0.0; sched.unique.len() * width];
        let mut touched = vec![false; sched.unique.len()];
        for (key, sb) in s_bar {
            let slot = layout.requests.get(key).ok_or_else(|| {
                bad(
                    key,
                    "cotangent given for a key the plan does not save".into(),
                )
            })?;
            let group = sched
                .groups
                .iter()
                .find(|g| g.keys.contains(key))
                .expect("every planned key is in a group");
            if sb.len() != group.rows.len() * slot.width {
                return Err(bad(
                    key,
                    format!(
                        "cotangent has {} values, expected {} x {}",
                        sb.len(),
                        group.rows.len(),
                        slot.width
                    ),
                ));
            }
            for (i, &j) in group.rows.iter().enumerate() {
                let dst = &mut sj[j * width + slot.offset..j * width + slot.offset + slot.width];
                for (d, s) in dst
                    .iter_mut()
                    .zip(&sb[i * slot.width..(i + 1) * slot.width])
                {
                    *d += s;
                }
                touched[j] = true;
            }
        }
        for (j, &t) in sched.unique.iter().enumerate() {
            // Unreached rows are +inf and contribute nothing.
            if !touched[j] || !tape.sol.ts[j].is_finite() {
                continue;
            }
            let sbar = &sj[j * width..(j + 1) * width];
            if sbar.iter().all(|v| *v == 0.0) {
                continue;
            }
            prepared.save_vjp(
                &mut ws,
                t,
                tape.sol.y(j),
                sbar,
                &mut ys_bar[j * n..(j + 1) * n],
                &mut h_bar,
            );
        }
        let kernels = self
            .model
            .src
            .as_ref()
            // A model compiled without a source (no TapeOptions recorded) uses the default kernels.
            .map_or_else(SolverKernels::default, |s| s.opts.tape.solver_kernels());
        let (y0_bar, h_step) = adjoint_with_kernels(
            prepared,
            &mut ws,
            &tape.solve,
            &sched.solve,
            &ys_bar,
            None,
            kernels,
        );
        for (b, a) in h_bar.iter_mut().zip(&h_step) {
            *b += a;
        }
        let y0_bar = &y0_bar[..n_model];
        let p_bar = prepared.run_vjp_full(&h_bar, y0_bar, closed_bar);
        Ok(Grad {
            p_bar,
            y0_bar: prepared.y0_is_explicit().then(|| y0_bar.to_vec()),
        })
    }
}

impl RunTape<'_> {
    /// The solver specification (save times are the schedule's unique times).
    pub fn solve_spec(&self) -> &SolveSpec {
        &self.schedule.solve
    }
}
