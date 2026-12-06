//! The solve adapter (card M5b; `docs/specs/saves-outputs-likelihood.md` sections 2.6-2.8).
//!
//! [`RunSpec`] says how to integrate ([`SolverChoice`], step `dt`, window, `max_steps`);
//! [`SaveSchedule`] turns a plan's save times into one [`SolveSpec`] that saves at the union of
//! every request's times; [`SavedModel::run`] solves, evaluates the save tape at every reached
//! save time and hands each request its own rows ([`RawResult`]).
//!
//! A failed solve is **not** an error (diffrax `throw=False`): read [`RawResult::status`]; rows
//! the solver never reached are `+inf`.

use std::collections::HashMap;
use std::sync::Arc;

use indexmap::IndexMap;
use summer4_expr::{ExtraParams, ParamValues};
use summer4_solve::{
    Method, OdeSystem, PidController, Solution, SolveSpec, SolverKernels, Stats, Status,
    StepControl, StepGrid, solve_with_kernels, solve_with_tape_kernels,
};

use crate::compiled::CompiledModel;
use crate::error::ModelError;
use crate::prepared::{Prepared, StepWs};
use crate::save::{PlanOptions, SaveAxis, SavePlan, SavedModel};

type Result<T> = std::result::Result<T, ModelError>;

/// How long to integrate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum End {
    /// Up to this time. The default save grid has `round_ties_even((t1 - t0) / dt) + 1` points.
    T1(f64),
    /// This many steps of `dt`: the end is `t0 + dt * n`.
    Steps(usize),
}

/// Which solver and step control to use (summer4's `solver=` argument, section 2.6).
#[derive(Clone, Debug, PartialEq)]
pub enum SolverChoice {
    /// summer4's default: Tsit5 with `PIDController(rtol 1e-6, atol 1e-9)`; either tolerance can
    /// be overridden.
    Default {
        /// Relative tolerance (default 1e-6).
        rtol: Option<f64>,
        /// Absolute tolerance (default 1e-9).
        atol: Option<f64>,
    },
    /// summer4's own fixed-step Euler (no tolerances).
    Euler,
    /// A named diffrax solver (MVP: `"tsit5"` and `"euler"`). Without tolerances Tsit5 takes
    /// `ConstantStepSize`; with either, a PID controller whose other tolerance defaults to
    /// rtol 1e-3 / atol 1e-6 (`resolve.py:139-145`).
    Named {
        /// Solver name.
        name: Arc<str>,
        /// Relative tolerance.
        rtol: Option<f64>,
        /// Absolute tolerance.
        atol: Option<f64>,
    },
}

impl SolverChoice {
    /// The integration method and step control this choice stands for.
    pub fn resolve(&self) -> Result<(Method, StepControl)> {
        match self {
            SolverChoice::Default { rtol, atol } => Ok((
                Method::Tsit5,
                StepControl::Pid(PidController::with_tolerances(
                    rtol.unwrap_or(1e-6),
                    atol.unwrap_or(1e-9),
                )),
            )),
            SolverChoice::Euler => Ok((Method::Euler, StepControl::Constant)),
            SolverChoice::Named { name, rtol, atol } => match &**name {
                "euler" if rtol.is_some() || atol.is_some() => Err(ModelError::EulerWithTolerances),
                "euler" => Ok((Method::Euler, StepControl::Constant)),
                "tsit5" if rtol.is_none() && atol.is_none() => {
                    Ok((Method::Tsit5, StepControl::Constant))
                }
                "tsit5" => Ok((
                    Method::Tsit5,
                    StepControl::Pid(PidController::with_tolerances(
                        rtol.unwrap_or(1e-3),
                        atol.unwrap_or(1e-6),
                    )),
                )),
                "heun" | "dopri5" => Err(ModelError::SolverNotInMvp {
                    name: name.to_string(),
                }),
                _ => Err(ModelError::UnknownSolver {
                    name: name.to_string(),
                }),
            },
        }
    }
}

/// Whether the solver is told where the vector field has kinks and jumps (decision D14,
/// `docs/specs/jump-times.md`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Jumps {
    /// Pass the breakpoints of time interpolators and hard time switches to an adaptive
    /// controller as jump times (density guard applied, [`CompiledModel::jump_plan`]). No effect
    /// with a constant step.
    #[default]
    Auto,
    /// No jump times: the step sequence of summer4 (diffrax without `jump_ts`).
    Off,
}

/// Everything about a run that is not the model, the parameters or the save plan.
#[derive(Clone, Debug, PartialEq)]
pub struct RunSpec {
    /// Start time.
    pub t0: f64,
    /// End of the window.
    pub end: End,
    /// Step size (the constant step, or the first step of an adaptive solve; also the spacing
    /// of the default save grid).
    pub dt: f64,
    /// Solver and step control.
    pub solver: SolverChoice,
    /// Maximum number of solver iterations; `None` takes summer4's rule
    /// (`SolveSpec::default_max_steps`).
    pub max_steps: Option<usize>,
    /// Jump times; [`Jumps::Auto`] unless comparing with a run that had none.
    pub jumps: Jumps,
}

/// The requests that share one save-time array.
#[derive(Clone, Debug)]
pub struct SaveGroup {
    /// The requested times (bitwise the arrays of every request of the group).
    pub ts: Arc<[f64]>,
    /// The requests' keys, in plan order.
    pub keys: Vec<Arc<str>>,
    /// `rows[i]` is the index of `ts[i]` in [`SaveSchedule::unique`].
    pub rows: Vec<usize>,
}

/// The save schedule of one run (section 2.7): groups, the union of their times and the
/// [`SolveSpec`] that saves at that union.
#[derive(Clone, Debug)]
pub struct SaveSchedule {
    /// Number of steps of `dt` in the window (`End::Steps(n)` gives `n`).
    pub steps: usize,
    /// End of the window (`t1`, or `t0 + dt * steps`).
    pub end: f64,
    /// The plan's times, else the grid `t0 + dt * k` for `k = 0..=steps`.
    pub default_ts: Arc<[f64]>,
    /// Requests bucketed by bitwise-equal times, in order of first appearance.
    pub groups: Vec<SaveGroup>,
    /// Every group's times, sorted and deduplicated bitwise.
    pub unique: Vec<f64>,
    /// `max(end, latest save time)`: where the solve stops.
    pub t_end: f64,
    /// What the solver is run with.
    pub solve: SolveSpec,
}

impl SaveSchedule {
    /// Build the schedule of `plan` (already expanded) under `spec`. Fails with `DtNotPositive`,
    /// `T1BeforeT0`, the solver errors of [`SolverChoice::resolve`] and `BadSaveTimes`.
    pub fn new(plan: &SavePlan, spec: &RunSpec) -> Result<SaveSchedule> {
        let (t0, dt) = (spec.t0, spec.dt);
        if dt.is_nan() || dt <= 0.0 {
            return Err(ModelError::DtNotPositive {
                dt: format!("{dt:?}"),
            });
        }
        let (steps, end) = match spec.end {
            End::T1(t1) => {
                let n = ((t1 - t0) / dt).round_ties_even();
                if n.is_nan() || n < 0.0 {
                    return Err(ModelError::T1BeforeT0);
                }
                (n as usize, t1)
            }
            End::Steps(n) => (n, t0 + dt * (n as f64)),
        };
        let (method, control) = spec.solver.resolve()?;
        let default_ts: Arc<[f64]> = match &plan.ts {
            Some(ts) => ts.clone(),
            None => (0..=steps).map(|k| t0 + dt * (k as f64)).collect(),
        };

        let mut groups: Vec<SaveGroup> = Vec::new();
        let mut index: HashMap<Vec<u64>, usize> = HashMap::new();
        for (key, req) in &plan.requests {
            let ts = req.ts.clone().unwrap_or_else(|| default_ts.clone());
            let bits: Vec<u64> = ts.iter().map(|t| t.to_bits()).collect();
            if let Some(&g) = index.get(&bits) {
                groups[g].keys.push(key.clone());
                continue;
            }
            validate_times(key, &ts, t0)?;
            index.insert(bits, groups.len());
            groups.push(SaveGroup {
                ts,
                keys: vec![key.clone()],
                rows: Vec::new(),
            });
        }

        let mut t_end = end;
        for g in &groups {
            if let Some(&last) = g.ts.last() {
                t_end = t_end.max(last);
            }
        }
        let mut unique: Vec<f64> = groups.iter().flat_map(|g| g.ts.iter().copied()).collect();
        unique.sort_by(f64::total_cmp);
        unique.dedup_by(|a, b| a.to_bits() == b.to_bits());
        for g in &mut groups {
            g.rows =
                g.ts.iter()
                    .map(|t| {
                        unique
                            .binary_search_by(|u| u.total_cmp(t))
                            .expect("every group time is in the union")
                    })
                    .collect();
        }
        let max_steps = spec
            .max_steps
            .unwrap_or_else(|| SolveSpec::default_max_steps(t0, t_end, dt));
        let solve = SolveSpec {
            t0,
            t1: t_end,
            dt0: dt,
            save_ts: unique.clone(),
            method,
            control,
            max_steps,
            jump_ts: Vec::new(),
        };
        Ok(SaveSchedule {
            steps,
            end,
            default_ts,
            groups,
            unique,
            t_end,
            solve,
        })
    }
}

impl SaveSchedule {
    /// Set `solve.jump_ts` for `jumps` at `prepared`'s parameters: `Auto` with a PID controller
    /// takes `model.jump_plan(prepared, solve.t0, solve.t1).times`; otherwise it is emptied.
    pub fn set_jumps(&mut self, model: &CompiledModel, prepared: &Prepared<'_>, jumps: Jumps) {
        self.solve.jump_ts = match (jumps, &self.solve.control) {
            (Jumps::Auto, StepControl::Pid(_)) => {
                model
                    .jump_plan(prepared, self.solve.t0, self.solve.t1)
                    .times
            }
            _ => Vec::new(),
        };
    }

    /// Replace the adaptive controller with `grid` (call after [`SaveSchedule::set_jumps`]).
    /// Errors ([`ModelError::StepGrid`]) unless the solve is Tsit5 with a PID controller: "step
    /// grids need the adaptive Tsit5 solver (SolverChoice::Default, or a named tsit5 with
    /// tolerances)".
    pub fn use_grid(&mut self, grid: &Arc<StepGrid>) -> Result<()> {
        match (&self.solve.method, &self.solve.control) {
            (Method::Tsit5, StepControl::Pid(_)) => {
                self.solve.control = StepControl::Grid(Arc::clone(grid));
                Ok(())
            }
            _ => Err(ModelError::StepGrid {
                reason: "step grids need the adaptive Tsit5 solver (SolverChoice::Default, or a named tsit5 with tolerances)".into(),
            }),
        }
    }
}

fn validate_times(key: &str, ts: &[f64], t0: f64) -> Result<()> {
    let bad = |reason: String| ModelError::BadSaveTimes {
        key: key.to_string(),
        reason,
    };
    for (i, &t) in ts.iter().enumerate() {
        if !t.is_finite() {
            return Err(bad(format!("ts[{i}] = {t} is not finite")));
        }
        if t < t0 {
            return Err(bad(format!("ts[{i}] = {t} is before t0 = {t0}")));
        }
        if i > 0 && t < ts[i - 1] {
            return Err(bad(format!(
                "ts[{i}] = {t} is less than ts[{}] = {}",
                i - 1,
                ts[i - 1]
            )));
        }
    }
    Ok(())
}

/// One saved quantity of a run, on its own times.
#[derive(Clone, Debug)]
pub struct RawSave {
    /// The request's save times.
    pub ts: Arc<[f64]>,
    /// `ts.len() x width`, row-major; rows the solver did not reach are `+inf`.
    pub values: Vec<f64>,
    /// Values per save time.
    pub width: usize,
    /// The axis the values carry beyond time.
    pub axis: SaveAxis,
}

impl RawSave {
    /// The values at save time `i`.
    pub fn row(&self, i: usize) -> &[f64] {
        &self.values[i * self.width..(i + 1) * self.width]
    }
}

/// The result of one run (summer4's `RawResult`).
#[derive(Clone, Debug)]
pub struct RawResult {
    /// Every request, in plan order. This includes the hidden `FlowCumulative` requests
    /// (keyed `"{output}__cumulative"`); a front end that shows results skips them.
    pub saves: IndexMap<Arc<str>, RawSave>,
    /// The times of requests that gave none of their own.
    pub default_ts: Arc<[f64]>,
    /// Accepted and rejected steps and right-hand-side evaluations.
    pub stats: Stats,
    /// How the solve ended; not an error when it is not `Success`.
    pub status: Status,
    /// The time reached.
    pub t_final: f64,
    /// The model states at `t_final` (accumulators excluded).
    pub y_final: Vec<f64>,
    /// Largest RMS error norm over the accepted steps ([`Solution::max_err_norm`]).
    pub max_err_norm: f64,
}

impl SavedModel {
    /// Solve `prepared` (made by [`SavedModel::prepare`]) as `spec` says and evaluate the plan's
    /// saves at every save time the solver reached. A solve that fails (`max_steps`) returns
    /// `Ok` with `status != Success` and `+inf` in the rows it did not reach.
    pub fn run(&self, prepared: &Prepared<'_>, spec: &RunSpec) -> Result<RawResult> {
        self.run_on(prepared, spec, None)
    }

    /// [`SavedModel::run`] on a recorded step grid (`None`: the adaptive solve, i.e. `run`).
    pub fn run_on(
        &self,
        prepared: &Prepared<'_>,
        spec: &RunSpec,
        grid: Option<&Arc<StepGrid>>,
    ) -> Result<RawResult> {
        debug_assert!(std::ptr::eq(prepared.model(), &self.model));
        let mut sched = SaveSchedule::new(&self.plan, spec)?;
        sched.set_jumps(&self.model, prepared, spec.jumps);
        if let Some(g) = grid {
            sched.use_grid(g)?;
        }
        let mut ws = prepared.workspace();
        let kernels = self
            .model
            .src
            .as_ref()
            // A model compiled without a source (no TapeOptions recorded) uses the default kernels.
            .map_or_else(SolverKernels::default, |s| s.opts.tape.solver_kernels());
        let sol = solve_with_kernels(
            prepared,
            &mut ws,
            &prepared.solve_y0(),
            &sched.solve,
            kernels,
        );
        Ok(self.assemble(prepared, &mut ws, &sched, sol))
    }

    /// Record the accepted step sequence of the adaptive solve at `prepared` with both
    /// tolerances multiplied by `rtol_scale` (finite, > 0; 1.0 records the run's own sequence),
    /// as a grid whose reporting tolerances are the run's own (unscaled). Jump times as `spec`
    /// says. Errors: [`ModelError::StepGrid`] for a non-adaptive solver, a bad `rtol_scale`
    /// ("rtol_scale must be finite and > 0"), or an adaptive solve that did not succeed
    /// ("the adaptive solve did not succeed: {status:?}").
    pub fn record_step_grid(
        &self,
        prepared: &Prepared<'_>,
        spec: &RunSpec,
        rtol_scale: f64,
    ) -> Result<StepGrid> {
        debug_assert!(std::ptr::eq(prepared.model(), &self.model));
        if !(rtol_scale.is_finite() && rtol_scale > 0.0) {
            return Err(ModelError::StepGrid {
                reason: "rtol_scale must be finite and > 0".into(),
            });
        }
        let mut sched = SaveSchedule::new(&self.plan, spec)?;
        sched.set_jumps(&self.model, prepared, spec.jumps);
        let StepControl::Pid(pid) = &sched.solve.control else {
            return Err(ModelError::StepGrid {
                reason: "step grids need the adaptive Tsit5 solver (SolverChoice::Default, or a named tsit5 with tolerances)".into(),
            });
        };
        if sched.solve.method != Method::Tsit5 {
            return Err(ModelError::StepGrid {
                reason: "step grids need the adaptive Tsit5 solver (SolverChoice::Default, or a named tsit5 with tolerances)".into(),
            });
        }
        let (rtol, atol) = (pid.rtol, pid.atol);
        let mut scaled = pid.clone();
        scaled.rtol = rtol * rtol_scale;
        scaled.atol = atol * rtol_scale;
        sched.solve.control = StepControl::Pid(scaled);
        let mut ws = prepared.workspace();
        let kernels = self
            .model
            .src
            .as_ref()
            .map_or_else(SolverKernels::default, |s| s.opts.tape.solver_kernels());
        let (sol, tape) = solve_with_tape_kernels(
            prepared,
            &mut ws,
            &prepared.solve_y0(),
            &sched.solve,
            kernels,
        );
        if sol.status != Status::Success {
            return Err(ModelError::StepGrid {
                reason: format!("the adaptive solve did not succeed: {:?}", sol.status),
            });
        }
        let grid = tape
            .step_grid(&sched.solve, &sol)
            .map_err(|reason| ModelError::StepGrid {
                reason: reason.into(),
            })?;
        StepGrid::new(
            grid.starts.to_vec(),
            grid.ends.to_vec(),
            grid.jump_ts.to_vec(),
            rtol,
            atol,
        )
        .map_err(|reason| ModelError::StepGrid {
            reason: reason.into(),
        })
    }

    /// Evaluate the save tape at every reached unique time of `sol` and hand each request its
    /// rows (shared by `run` and `run_with_tape`).
    pub(crate) fn assemble(
        &self,
        prepared: &Prepared<'_>,
        ws: &mut StepWs,
        sched: &SaveSchedule,
        sol: Solution,
    ) -> RawResult {
        let layout = self.layout();
        // S[j] = the save vector at unique time j (+inf where the solver never got).
        let width = layout.width;
        let mut s = vec![f64::INFINITY; sched.unique.len() * width];
        for (j, &t) in sched.unique.iter().enumerate() {
            if sol.ts[j].is_finite() {
                prepared.save(ws, t, sol.y(j), &mut s[j * width..(j + 1) * width]);
            }
        }

        let mut saves: IndexMap<Arc<str>, RawSave> = IndexMap::new();
        for g in &sched.groups {
            for key in &g.keys {
                let slot = &layout.requests[key];
                let mut values = Vec::with_capacity(g.ts.len() * slot.width);
                for &row in &g.rows {
                    let at = row * width + slot.offset;
                    values.extend_from_slice(&s[at..at + slot.width]);
                }
                saves.insert(
                    key.clone(),
                    RawSave {
                        ts: g.ts.clone(),
                        values,
                        width: slot.width,
                        axis: slot.axis.clone(),
                    },
                );
            }
        }
        // Plan order, not group order.
        let ordered: IndexMap<Arc<str>, RawSave> = self
            .plan
            .requests
            .keys()
            .filter_map(|k| saves.shift_remove(k).map(|v| (k.clone(), v)))
            .collect();
        let mut y_final = sol.y_final;
        y_final.truncate(self.model.n_states());
        RawResult {
            saves: ordered,
            default_ts: sched.default_ts.clone(),
            stats: sol.stats,
            status: sol.status,
            t_final: sol.t_final,
            y_final,
            max_err_norm: sol.max_err_norm,
        }
    }
}

impl CompiledModel {
    /// Plan `plan`, bind `values` **by name** (the planned layout differs from this model's),
    /// prepare and run once. Allocates; meant for one-off runs.
    pub fn run(
        &self,
        values: &ParamValues,
        y0: Option<&[f64]>,
        plan: &SavePlan,
        spec: &RunSpec,
    ) -> Result<RawResult> {
        let sm = self.plan_saves(plan, &PlanOptions::default())?;
        let p = sm.params().flatten(values, ExtraParams::Ignore)?;
        let prepared = sm.prepare(&p, y0)?;
        sm.run(&prepared, spec)
    }
}
