//! [`Problem`]: the compiled calibration unit (spec §6.5; cards O3, O4 and Y4b).
//!
//! A problem composes a model, a save plan built from an [`OutputSet`] and a [`TargetSet`], a
//! run specification and a list of free parameters into functions of a flat `theta`: the named
//! outputs ([`Problem::evaluate`]), an export vector ([`Problem::forward`]) and the
//! log-likelihood with summer4's failure rule ([`Problem::log_likelihood`]).
//!
//! Gradients: [`Problem::log_likelihood_and_grad`] and [`Problem::vjp`] (the VJP of the export
//! vector, cards O4 and Y4b); [`Problem::run_taped`] keeps the solve's tapes so a forward value and
//! its reverse pass share one solve.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use indexmap::IndexMap;
use summer4_expr::{ExtraParams, NdArray, NodeRef, ParamPath, ParamValues};
use summer4_model::{
    CompiledModel, PlanOptions, RawResult, RunSpec, RunTape, SavePlan, SavedModel, StepGrid,
};
use summer4_solve::Status;

use crate::error::{OutputError, Result};
use crate::likelihood::{LogLikStatus, Scale, apply_failure_rule};
use crate::output::Output;
use crate::outputset::OutputSet;
use crate::post_tape::{PostTape, PostWs, closed_lens, dedup_closed};
use crate::targets::{Target, TargetSet};

/// What [`Problem::forward`] writes.
#[derive(Clone, Debug, PartialEq)]
pub enum Export {
    /// Each named output's values, flattened, in order.
    Outputs(Vec<Arc<str>>),
    /// Per target its predictions, then its scale if the likelihood has one.
    Targets,
    /// One value: the log-likelihood.
    LogLik,
}

/// A log-likelihood value and how it ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogLik {
    /// The value; `-1e30` when the solve failed or the density is not finite.
    pub value: f64,
    /// Why.
    pub status: LogLikStatus,
}

/// Named outputs and the raw result they came from.
#[derive(Clone, Debug)]
pub struct Evaluated {
    /// Every output of the set (hidden ones included), in assignment order.
    pub outputs: IndexMap<Arc<str>, Output>,
    /// The raw saves, status and step counts.
    pub raw: RawResult,
}

/// Builder of a [`Problem`].
pub struct ProblemBuilder<'a> {
    model: &'a CompiledModel,
    run: RunSpec,
    outputs: Option<&'a OutputSet>,
    targets: Option<&'a TargetSet>,
    base: SavePlan,
    free: Vec<ParamPath>,
    fixed: ParamValues,
    y0: Option<Vec<f64>>,
    export: Export,
    drop_unused: bool,
}

impl<'a> ProblemBuilder<'a> {
    /// A builder for `model` run as `run` says. Defaults: no outputs, no targets, no free
    /// parameters, export `LogLik`.
    pub fn new(model: &'a CompiledModel, run: RunSpec) -> Self {
        ProblemBuilder {
            model,
            run,
            outputs: None,
            targets: None,
            base: SavePlan::default(),
            free: Vec::new(),
            fixed: ParamValues::new(),
            y0: None,
            export: Export::LogLik,
            drop_unused: false,
        }
    }

    /// The output set whose saves are planned and whose names targets may score.
    pub fn outputs(mut self, o: &'a OutputSet) -> Self {
        self.outputs = Some(o);
        self
    }

    /// The targets.
    pub fn targets(mut self, t: &'a TargetSet) -> Self {
        self.targets = Some(t);
        self
    }

    /// Extra save requests merged first.
    pub fn base(mut self, base: SavePlan) -> Self {
        self.base = base;
        self
    }

    /// The free parameters, in the order `theta` lists them.
    pub fn free(mut self, free: Vec<ParamPath>) -> Self {
        self.free = free;
        self
    }

    /// When `true`, `free` entries that the model, outputs and targets never read are removed
    /// instead of raising `unknown parameter names`; the problem's free list
    /// ([`Problem::free_names`]) then holds only the read ones. Default `false`.
    pub fn drop_unused(mut self, on: bool) -> Self {
        self.drop_unused = on;
        self
    }

    /// Fixed parameter values.
    pub fn fixed(mut self, fixed: ParamValues) -> Self {
        self.fixed = fixed;
        self
    }

    /// An initial state overriding the model's initial population.
    pub fn y0(mut self, y0: Vec<f64>) -> Self {
        self.y0 = Some(y0);
        self
    }

    /// What [`Problem::forward`] writes.
    pub fn export(mut self, e: Export) -> Self {
        self.export = e;
        self
    }

    /// Plan the saves, bind the parameters and compile.
    pub fn build(self) -> Result<Problem> {
        let empty = TargetSet::default();
        let targets = self.targets.unwrap_or(&empty);
        let plan = match self.outputs {
            None => targets.plan(&self.base)?,
            Some(outs) => {
                let mut plan = outs.plan(&self.base)?;
                let names = outs.keys();
                let used: Vec<Arc<str>> = outs.bindings().into_iter().map(|(_, k)| k).collect();
                for t in &targets.targets {
                    if names.contains(&t.key) {
                        continue;
                    }
                    if used.contains(&t.key) {
                        return Err(OutputError::value(format!(
                            "Target key '{}' is a save key the OutputSet uses for one of its \
                             inputs. Rename the target, or name an output instead.",
                            t.key
                        )));
                    }
                    plan = t.contribute(&plan)?;
                }
                plan
            }
        };
        let mut roots: Vec<NodeRef> = match self.outputs {
            Some(outs) => outs.closed_roots(&outs.keys())?,
            None => Vec::new(),
        };
        for t in &targets.targets {
            if let Some(Scale::Expr(e)) = t.likelihood.as_ref().and_then(|l| l.scale()) {
                roots.push(e.node().clone());
            }
        }
        let closed = dedup_closed(&roots);
        let saved = self
            .model
            .plan_saves(
                &plan,
                &PlanOptions {
                    closed: closed.clone(),
                    ..PlanOptions::default()
                },
            )
            .map_err(|e| OutputError::Model(e.to_string()))?;
        let tape = match self.outputs {
            Some(outs) => Some(PostTape::compile(
                outs,
                &outs.keys(),
                &saved,
                &self.run,
                &closed,
            )?),
            None => None,
        };
        let layout = saved.params();
        let wanted: Vec<ParamPath> = if self.drop_unused {
            self.free
                .iter()
                .filter(|p| layout.get(p).is_ok())
                .cloned()
                .collect()
        } else {
            self.free.clone()
        };
        let unknown: Vec<String> = wanted
            .iter()
            .filter(|p| layout.get(p).is_err())
            .map(|p| format!("'{p}'"))
            .collect();
        if !unknown.is_empty() {
            return Err(OutputError::value(format!(
                "unknown parameter names: [{}] (not a prior site or a fixed_params name of this model)",
                unknown.join(", ")
            )));
        }
        let mut values = self.fixed.clone();
        let mut free = Vec::with_capacity(wanted.len());
        let mut at = 0;
        for p in &wanted {
            let e = layout.get(p).expect("checked above");
            values.insert(
                p.clone(),
                NdArray::new(&e.shape, vec![0.0; e.len])
                    .map_err(|e| OutputError::Model(e.to_string()))?,
            );
            free.push(FreeParam {
                path: p.clone(),
                theta_at: at,
                p_at: e.offset,
                len: e.len,
            });
            at += e.len;
        }
        let p_template = layout
            .flatten(&values, ExtraParams::Ignore)
            .map_err(|e| OutputError::Model(e.to_string()))?;
        Ok(Problem {
            saved,
            run: self.run,
            outputs: self.outputs.cloned(),
            closed,
            tape,
            targets: targets.clone(),
            free,
            n_theta: at,
            p_template,
            y0: self.y0,
            export: self.export,
            grid: RwLock::new(None),
            grid_counters: GridCounters::default(),
        })
    }
}

/// Counters of solves made on the current step grid (card D1b).
#[derive(Debug, Default)]
struct GridCounters {
    calls: AtomicU64,
    calls_over_tol: AtomicU64,
    max_err_bits: AtomicU64,
}

/// What the solves on the current step grid reported (see [`Problem::grid_stats`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct GridStats {
    /// Solves made on the grid.
    pub calls: u64,
    /// Of those, solves with at least one step over the tolerance (`Stats::over_tol > 0`).
    pub calls_over_tol: u64,
    /// Largest `RawResult::max_err_norm` over those solves (0.0 before any).
    pub max_err_norm: f64,
}

/// Total log density and each target's prediction and resolved scale.
type Scored = (f64, Vec<(Vec<f64>, f64)>);

#[derive(Clone, Debug)]
struct FreeParam {
    path: ParamPath,
    theta_at: usize,
    p_at: usize,
    len: usize,
}

/// A compiled calibration unit: forward evaluation of outputs, targets and the log-likelihood.
pub struct Problem {
    saved: SavedModel,
    run: RunSpec,
    outputs: Option<OutputSet>,
    closed: Vec<NodeRef>,
    tape: Option<PostTape>,
    targets: TargetSet,
    free: Vec<FreeParam>,
    n_theta: usize,
    p_template: Vec<f64>,
    y0: Option<Vec<f64>>,
    export: Export,
    /// Card D1b: the recorded step grid every solve of this problem uses, if any.
    grid: RwLock<Option<Arc<StepGrid>>>,
    /// Counters of solves made on the grid since it was set.
    grid_counters: GridCounters,
}

impl Problem {
    /// Number of free parameters (the length of `theta`).
    pub fn n_free(&self) -> usize {
        self.n_theta
    }

    /// The free parameters: path, offset in `theta`, number of values.
    pub fn free_names(&self) -> Vec<(ParamPath, usize, usize)> {
        self.free
            .iter()
            .map(|f| (f.path.clone(), f.theta_at, f.len))
            .collect()
    }

    /// The planned model.
    pub fn saved(&self) -> &SavedModel {
        &self.saved
    }

    /// Length of the export vector.
    pub fn export_len(&self) -> Result<usize> {
        Ok(match &self.export {
            Export::LogLik => 1,
            Export::Targets => self
                .targets
                .targets
                .iter()
                .map(|t| {
                    t.times.len()
                        + usize::from(t.likelihood.as_ref().is_some_and(|l| l.scale().is_some()))
                })
                .sum(),
            Export::Outputs(names) => {
                let ev = self.evaluate(&self.p_theta_zero())?;
                names
                    .iter()
                    .map(|n| {
                        ev.outputs
                            .get(n)
                            .map(|o| o.values.len())
                            .ok_or_else(|| unknown_output(n))
                    })
                    .sum::<Result<usize>>()?
            }
        })
    }

    fn p_theta_zero(&self) -> Vec<f64> {
        vec![0.0; self.n_theta]
    }

    fn bind(&self, theta: &[f64]) -> Result<Vec<f64>> {
        if theta.len() != self.n_theta {
            return Err(OutputError::value(format!(
                "theta has {} values, but the problem has {} free parameter values.",
                theta.len(),
                self.n_theta
            )));
        }
        let mut p = self.p_template.clone();
        for f in &self.free {
            p[f.p_at..f.p_at + f.len].copy_from_slice(&theta[f.theta_at..f.theta_at + f.len]);
        }
        Ok(p)
    }

    /// Solve at `theta` and return the raw saves (a failed solve is not an error: read
    /// `status`).
    pub fn run_raw(&self, theta: &[f64]) -> Result<RawResult> {
        Ok(self.run_full(theta)?.0)
    }

    /// [`Problem::run_raw`] and the closed roots' values (concatenated, in [`Problem::closed_roots`]
    /// order).
    pub fn run_full(&self, theta: &[f64]) -> Result<(RawResult, Vec<f64>)> {
        let grid = self.grid.read().expect("step grid lock").clone();
        let p = self.bind(theta)?;
        let prepared = self
            .saved
            .prepare(&p, self.y0.as_deref())
            .map_err(|e| OutputError::Model(e.to_string()))?;
        let raw = self
            .saved
            .run_on(&prepared, &self.run, grid.as_ref())
            .map_err(|e| OutputError::Model(e.to_string()))?;
        if grid.is_some() {
            self.note_grid_solve(&raw);
        }
        Ok((raw, prepared.closed().to_vec()))
    }

    /// Record a grid from the adaptive solve at `theta` (the current grid is ignored), with
    /// tolerances scaled by `rtol_scale` (see [`SavedModel::record_step_grid`]).
    pub fn record_step_grid(&self, theta: &[f64], rtol_scale: f64) -> Result<StepGrid> {
        let p = self.bind(theta)?;
        let prepared = self
            .saved
            .prepare(&p, self.y0.as_deref())
            .map_err(|e| OutputError::Model(e.to_string()))?;
        self.saved
            .record_step_grid(&prepared, &self.run, rtol_scale)
            .map_err(|e| OutputError::Model(e.to_string()))
    }

    /// Set (`Some`) or clear (`None`) the grid every later solve uses; resets the counters.
    /// Opt-in (spec perf-phase-d.md, D-perf-11): with a grid, every evaluation of this problem is
    /// a function of `theta` **and** the grid.
    pub fn set_step_grid(&self, grid: Option<StepGrid>) {
        *self.grid.write().expect("step grid lock") = grid.map(Arc::new);
        self.grid_counters.calls.store(0, Ordering::Relaxed);
        self.grid_counters
            .calls_over_tol
            .store(0, Ordering::Relaxed);
        self.grid_counters.max_err_bits.store(0, Ordering::Relaxed);
    }

    /// The current grid.
    pub fn step_grid(&self) -> Option<Arc<StepGrid>> {
        self.grid.read().expect("step grid lock").clone()
    }

    /// Counters since the grid was last set.
    pub fn grid_stats(&self) -> GridStats {
        let bits = self.grid_counters.max_err_bits.load(Ordering::Relaxed);
        GridStats {
            calls: self.grid_counters.calls.load(Ordering::Relaxed),
            calls_over_tol: self.grid_counters.calls_over_tol.load(Ordering::Relaxed),
            max_err_norm: f64::from_bits(bits),
        }
    }

    fn note_grid_solve(&self, raw: &RawResult) {
        self.grid_counters.calls.fetch_add(1, Ordering::Relaxed);
        if raw.stats.over_tol > 0 {
            self.grid_counters
                .calls_over_tol
                .fetch_add(1, Ordering::Relaxed);
        }
        let bits = if raw.max_err_norm.is_nan() {
            f64::INFINITY.to_bits()
        } else {
            raw.max_err_norm.to_bits()
        };
        self.grid_counters
            .max_err_bits
            .fetch_max(bits, Ordering::Relaxed);
    }

    /// The closed roots (run-stage expressions the outputs and likelihood scales read), in the
    /// order of the model's run layout.
    pub fn closed_roots(&self) -> &[NodeRef] {
        &self.closed
    }

    /// The compiled post tape of the output set, if the problem has one.
    pub fn post_tape(&self) -> Option<&PostTape> {
        self.tape.as_ref()
    }

    fn outputs_of(&self, raw: &RawResult, closed: &[f64]) -> Result<IndexMap<Arc<str>, Output>> {
        let (Some(o), Some(tape)) = (&self.outputs, &self.tape) else {
            return Ok(IndexMap::new());
        };
        let saves: Vec<&[f64]> = tape
            .save_keys()
            .iter()
            .map(|k| {
                raw.saves
                    .get(k)
                    .map(|s| s.values.as_slice())
                    .ok_or_else(|| OutputError::key(format!("the result has no save '{k}'.")))
            })
            .collect::<Result<_>>()?;
        let mut ws = tape.new_ws();
        tape.forward(&mut ws, &saves, closed)?;
        o.keys()
            .into_iter()
            .map(|n| Ok((n.clone(), tape.to_output(&ws, &n)?)))
            .collect()
    }

    /// The named outputs (all names, hidden included) and the raw result at `theta`.
    pub fn evaluate(&self, theta: &[f64]) -> Result<Evaluated> {
        let (raw, closed) = self.run_full(theta)?;
        let outputs = self.outputs_of(&raw, &closed)?;
        Ok(Evaluated { outputs, raw })
    }

    fn resolve_scale(&self, scale: Option<&Scale>, closed: &[f64]) -> Result<f64> {
        match scale {
            None => Ok(0.0),
            Some(Scale::Fixed(v)) => Ok(*v),
            Some(Scale::Expr(e)) => {
                let i = self
                    .closed
                    .iter()
                    .position(|c| **c == **e.node())
                    .ok_or_else(|| {
                        OutputError::Model("a likelihood scale is not a closed root.".into())
                    })?;
                let lens = closed_lens(self.saved.model());
                let at: usize = lens[..i].iter().sum();
                if lens[i] != 1 {
                    return Err(OutputError::value(format!(
                        "a likelihood scale must be a scalar, but its expression has {} values.",
                        lens[i]
                    )));
                }
                Ok(closed[at])
            }
        }
    }

    /// The source a target scores: an output name, else the raw save of its key.
    fn source_of(
        &self,
        key: &Arc<str>,
        outputs: &IndexMap<Arc<str>, Output>,
        raw: &RawResult,
    ) -> Result<Output> {
        if let Some(o) = outputs.get(key) {
            return Ok(o.clone());
        }
        if let Some(s) = raw.saves.get(key) {
            return Output::from_raw(s, self.saved.model());
        }
        let mut known: Vec<String> = outputs.keys().map(|k| format!("'{k}'")).collect();
        known.extend(raw.saves.keys().map(|k| format!("'{k}'")));
        Err(OutputError::key(format!(
            "Target '{key}' names no output or save key. Known: [{}].",
            known.join(", ")
        )))
    }

    fn score_with(
        &self,
        outputs: &IndexMap<Arc<str>, Output>,
        raw: &RawResult,
        closed: &[f64],
    ) -> Result<Scored> {
        let mut total = 0.0;
        let mut parts = Vec::with_capacity(self.targets.targets.len());
        for t in &self.targets.targets {
            let scale =
                self.resolve_scale(t.likelihood.as_ref().and_then(|l| l.scale()), closed)?;
            let src = self.source_of(&t.key, outputs, raw)?;
            let lp = t.log_prob(&src, scale)?;
            total += lp.ll;
            parts.push((lp.pred, scale));
        }
        Ok((total, parts))
    }

    /// The target log-likelihood at `theta` with summer4's failure rule: a failed solve or a
    /// non-finite density gives `-1e30` and a status saying why.
    pub fn log_likelihood(&self, theta: &[f64]) -> Result<LogLik> {
        let (raw, closed) = self.run_full(theta)?;
        self.log_likelihood_of(&raw, &closed)
    }

    fn log_likelihood_of(&self, raw: &RawResult, closed: &[f64]) -> Result<LogLik> {
        if raw.status != Status::Success {
            return Ok(Self::failed_loglik(raw.status));
        }
        let outputs = self.outputs_of(raw, closed)?;
        self.log_likelihood_with(&outputs, raw, closed)
    }

    fn failed_loglik(status: Status) -> LogLik {
        let (value, status) = apply_failure_rule(0.0, Some(status), &mut []);
        LogLik { value, status }
    }

    fn log_likelihood_with(
        &self,
        outputs: &IndexMap<Arc<str>, Output>,
        raw: &RawResult,
        closed: &[f64],
    ) -> Result<LogLik> {
        if raw.status != Status::Success {
            return Ok(Self::failed_loglik(raw.status));
        }
        let (ll, _) = self.score_with(outputs, raw, closed)?;
        let (value, status) = apply_failure_rule(ll, Some(raw.status), &mut []);
        Ok(LogLik { value, status })
    }

    /// The log-likelihood and its gradient with respect to `theta` (the free parameters),
    /// through the solve, the output set and the target alignment (spec §7).
    ///
    /// Refuses (`OutputError::Model`) when the model is not calibratable (hard conditions
    /// without `allow_hard_conditions`). A failed solve or a non-finite density gives
    /// `-1e30`, the status, and an exactly zero gradient.
    pub fn log_likelihood_and_grad(&self, theta: &[f64]) -> Result<(f64, Vec<f64>, LogLikStatus)> {
        self.run_taped(theta)?.log_likelihood_and_grad()
    }

    /// Solve at `theta` keeping everything the reverse pass needs: the solver's step record,
    /// the post tape's forward values and the named outputs. Refuses like
    /// [`Problem::log_likelihood_and_grad`] for a model that is not calibratable.
    ///
    /// The result serves the export vector ([`Taped::export`]), the log-likelihood and its
    /// gradient ([`Taped::log_likelihood_and_grad`]) and the VJP of the export
    /// ([`Taped::vjp`]) without a second solve. It is a pure function of `theta` and the current
    /// step grid, so it can be cached by `theta` while the grid is unchanged.
    pub fn run_taped(&self, theta: &[f64]) -> Result<Taped<'_>> {
        self.saved
            .model()
            .check_calibratable()
            .map_err(|e| OutputError::Model(e.to_string()))?;
        let grid = self.grid.read().expect("step grid lock").clone();
        let p = self.bind(theta)?;
        let prepared = self
            .saved
            .prepare(&p, self.y0.as_deref())
            .map_err(|e| OutputError::Model(e.to_string()))?;
        let closed: Vec<f64> = prepared.closed().to_vec();
        let (raw, rt) = self
            .saved
            .run_with_tape_on(prepared, &self.run, grid.as_ref())
            .map_err(|e| OutputError::Model(e.to_string()))?;
        if grid.is_some() {
            self.note_grid_solve(&raw);
        }
        let mut ws = None;
        let mut outputs = IndexMap::new();
        if raw.status == Status::Success
            && let (Some(o), Some(tape)) = (&self.outputs, &self.tape)
        {
            let mut w = tape.new_ws();
            let saves: Vec<&[f64]> = tape
                .save_keys()
                .iter()
                .map(|k| {
                    raw.saves
                        .get(k)
                        .map(|s| s.values.as_slice())
                        .ok_or_else(|| OutputError::key(format!("the result has no save '{k}'.")))
                })
                .collect::<Result<_>>()?;
            tape.forward(&mut w, &saves, &closed)?;
            for n in o.keys() {
                let out = tape.to_output(&w, &n)?;
                outputs.insert(n, out);
            }
            ws = Some(w);
        }
        Ok(Taped {
            problem: self,
            raw,
            closed,
            rt,
            ws,
            outputs,
        })
    }

    /// The VJP of the export vector: `theta_bar = J(theta)^T cot`, where `J` is the Jacobian of
    /// [`Problem::forward`]'s output with respect to `theta` (spec §7).
    ///
    /// `cot` has [`Problem::export_len`] values and `theta_bar` has [`Problem::n_free`]. Export
    /// kinds: `Outputs` (each named output's values), `Targets` (predictions, then the scale
    /// when the likelihood has one) and `LogLik` (`cot[0]` times the gradient; a zero gradient
    /// on a failed solve). A failed solve gives an exactly zero `theta_bar`. It is the gradient
    /// of the discretised solve (see `summer4_model::grad`), so it differs from a finite
    /// difference of `forward` by the solver's own error.
    pub fn vjp(&self, theta: &[f64], cot: &[f64], theta_bar: &mut [f64]) -> Result<()> {
        self.run_taped(theta)?.vjp(cot, theta_bar)
    }

    /// Fill `out` (length [`Problem::export_len`]) with the export vector at `theta`. Returns
    /// whether the solve succeeded; on failure the values are still written (`+inf` rows).
    pub fn forward(&self, theta: &[f64], out: &mut [f64]) -> Result<bool> {
        let (raw, closed) = self.run_full(theta)?;
        let ok = raw.status == Status::Success;
        let outputs = match &self.export {
            Export::LogLik => IndexMap::new(),
            _ => self.outputs_of(&raw, &closed)?,
        };
        self.write_export(&outputs, &raw, &closed, out)?;
        Ok(ok)
    }

    fn write_export(
        &self,
        outputs: &IndexMap<Arc<str>, Output>,
        raw: &RawResult,
        closed: &[f64],
        out: &mut [f64],
    ) -> Result<()> {
        let mut w = Vec::new();
        match &self.export {
            Export::LogLik => {
                let ll = if outputs.is_empty() {
                    self.log_likelihood_of(raw, closed)?
                } else {
                    self.log_likelihood_with(outputs, raw, closed)?
                };
                w.push(ll.value)
            }
            Export::Targets => {
                let (_, parts) = self.score_with(outputs, raw, closed)?;
                for (t, (pred, scale)) in self.targets.targets.iter().zip(parts) {
                    w.extend(pred);
                    if t.likelihood.as_ref().is_some_and(|l| l.scale().is_some()) {
                        w.push(scale);
                    }
                }
            }
            Export::Outputs(names) => {
                for n in names {
                    let o = outputs.get(n).ok_or_else(|| unknown_output(n))?;
                    w.extend_from_slice(&o.values);
                }
            }
        }
        if w.len() != out.len() {
            return Err(OutputError::value(format!(
                "export vector has {} values, but out has {}.",
                w.len(),
                out.len()
            )));
        }
        out.copy_from_slice(&w);
        Ok(())
    }

    /// Offset of a closed scale expression in the concatenated closed vector.
    fn closed_offset(&self, e: &summer4_expr::Expr<summer4_expr::Run>, lens: &[usize]) -> usize {
        let i = self
            .closed
            .iter()
            .position(|c| **c == **e.node())
            .expect("resolve_scale checked it");
        lens[..i].iter().sum()
    }
}

/// A solve at one `theta` with the tapes the reverse pass needs (see [`Problem::run_taped`]).
///
/// Read-only after construction, so one value serves several threads and can be cached by
/// `theta`.
pub struct Taped<'p> {
    problem: &'p Problem,
    raw: RawResult,
    closed: Vec<f64>,
    rt: RunTape<'p>,
    ws: Option<PostWs>,
    outputs: IndexMap<Arc<str>, Output>,
}

impl Taped<'_> {
    /// Whether the solve succeeded.
    pub fn ok(&self) -> bool {
        self.raw.status == Status::Success
    }

    /// The raw result of the solve.
    pub fn raw(&self) -> &RawResult {
        &self.raw
    }

    /// Fill `out` (length [`Problem::export_len`]) with the export vector, as
    /// [`Problem::forward`] would, without solving again.
    pub fn export(&self, out: &mut [f64]) -> Result<()> {
        if !self.ok() && !matches!(self.problem.export, Export::LogLik) {
            // The post tape did not run on a failed solve: evaluate the outputs the slow way.
            let outputs = self.problem.outputs_of(&self.raw, &self.closed)?;
            return self
                .problem
                .write_export(&outputs, &self.raw, &self.closed, out);
        }
        self.problem
            .write_export(&self.outputs, &self.raw, &self.closed, out)
    }

    /// The log-likelihood, its gradient and status (see [`Problem::log_likelihood_and_grad`]).
    pub fn log_likelihood_and_grad(&self) -> Result<(f64, Vec<f64>, LogLikStatus)> {
        let pb = self.problem;
        let mut zero = vec![0.0; pb.n_theta];
        if !self.ok() {
            let (v, st) = apply_failure_rule(0.0, Some(self.raw.status), &mut [&mut zero]);
            return Ok((v, zero, st));
        }
        let lens = closed_lens(pb.saved.model());
        let mut closed_bar = vec![0.0; lens.iter().sum()];
        let mut total = 0.0;
        // Cotangents on named outputs and on raw saves, summed over targets.
        let mut out_bars: IndexMap<Arc<str>, Vec<f64>> = IndexMap::new();
        let mut s_bar: IndexMap<Arc<str>, Vec<f64>> = IndexMap::new();
        for t in &pb.targets.targets {
            let scale_expr = t.likelihood.as_ref().and_then(|l| l.scale());
            let scale = pb.resolve_scale(scale_expr, &self.closed)?;
            let src = pb.source_of(&t.key, &self.outputs, &self.raw)?;
            let lp = t.log_prob(&src, scale)?;
            total += lp.ll;
            self.seed_prediction(t, &src, &lp.pred_bar, &mut out_bars, &mut s_bar)?;
            if let Some(Scale::Expr(e)) = scale_expr {
                closed_bar[pb.closed_offset(e, &lens)] += lp.scale_bar;
            }
        }
        let (value, status) = apply_failure_rule(total, Some(self.raw.status), &mut [&mut zero]);
        if status != LogLikStatus::Ok {
            return Ok((value, zero, status));
        }
        let grad = self.backprop(&out_bars, s_bar, closed_bar)?;
        if grad.iter().any(|g| !g.is_finite()) {
            let mut z = vec![0.0; pb.n_theta];
            let (v, st) = apply_failure_rule(f64::NAN, Some(self.raw.status), &mut [&mut z]);
            return Ok((v, z, st));
        }
        Ok((value, grad, status))
    }

    /// `theta_bar = J^T cot` for the export vector (see [`Problem::vjp`]).
    pub fn vjp(&self, cot: &[f64], theta_bar: &mut [f64]) -> Result<()> {
        let pb = self.problem;
        // `Problem::export_len` of an outputs export solves once, so read the length here.
        let m = match &pb.export {
            Export::Outputs(names) if self.ok() => names
                .iter()
                .map(|n| {
                    self.outputs
                        .get(n)
                        .map(|o| o.values.len())
                        .ok_or_else(|| unknown_output(n))
                })
                .sum::<Result<usize>>()?,
            // A failed solve has no outputs to measure; take the length the slow way.
            Export::Outputs(_) => pb.export_len().unwrap_or(cot.len()),
            _ => pb.export_len()?,
        };
        if cot.len() != m || theta_bar.len() != pb.n_theta {
            return Err(OutputError::value(format!(
                "vjp needs a cotangent of {m} values and a theta_bar of {} values, got {} and {}.",
                pb.n_theta,
                cot.len(),
                theta_bar.len()
            )));
        }
        if let Export::LogLik = pb.export {
            let (_, g, _) = self.log_likelihood_and_grad()?;
            for (o, g) in theta_bar.iter_mut().zip(g) {
                *o = g * cot[0];
            }
            return Ok(());
        }
        if !self.ok() {
            theta_bar.fill(0.0);
            return Ok(());
        }
        let lens = closed_lens(pb.saved.model());
        let mut closed_bar = vec![0.0; lens.iter().sum()];
        let mut out_bars: IndexMap<Arc<str>, Vec<f64>> = IndexMap::new();
        let mut s_bar: IndexMap<Arc<str>, Vec<f64>> = IndexMap::new();
        match &pb.export {
            Export::LogLik => unreachable!("handled above"),
            Export::Outputs(names) => {
                let mut at = 0;
                for n in names {
                    let o = self.outputs.get(n).ok_or_else(|| unknown_output(n))?;
                    let seg = &cot[at..at + o.values.len()];
                    at += o.values.len();
                    accumulate(&mut out_bars, n, seg.to_vec());
                }
            }
            Export::Targets => {
                let mut at = 0;
                for t in &pb.targets.targets {
                    let n = t.times.len();
                    let src = pb.source_of(&t.key, &self.outputs, &self.raw)?;
                    self.seed_prediction(t, &src, &cot[at..at + n], &mut out_bars, &mut s_bar)?;
                    at += n;
                    if let Some(sc) = t.likelihood.as_ref().and_then(|l| l.scale()) {
                        if let Scale::Expr(e) = sc {
                            closed_bar[pb.closed_offset(e, &lens)] += cot[at];
                        }
                        at += 1;
                    }
                }
            }
        }
        let g = self.backprop(&out_bars, s_bar, closed_bar)?;
        theta_bar.copy_from_slice(&g);
        Ok(())
    }

    /// Route a prediction cotangent to the output or raw save a target reads.
    fn seed_prediction(
        &self,
        t: &Target,
        src: &Output,
        pred_bar: &[f64],
        out_bars: &mut IndexMap<Arc<str>, Vec<f64>>,
        s_bar: &mut IndexMap<Arc<str>, Vec<f64>>,
    ) -> Result<()> {
        let bar = t.align_vjp(src, pred_bar)?;
        let dst = if self.outputs.contains_key(&t.key) {
            out_bars
        } else {
            s_bar
        };
        accumulate(dst, &t.key, bar);
        Ok(())
    }

    /// Post-tape reverse, then the model's `vjp`, then the free parameters' share of `p_bar`.
    fn backprop(
        &self,
        out_bars: &IndexMap<Arc<str>, Vec<f64>>,
        mut s_bar: IndexMap<Arc<str>, Vec<f64>>,
        mut closed_bar: Vec<f64>,
    ) -> Result<Vec<f64>> {
        let pb = self.problem;
        if let (Some(tape), Some(ws)) = (&pb.tape, &self.ws) {
            let mut ws = ws.clone();
            let bars: Vec<(&str, &[f64])> =
                out_bars.iter().map(|(k, v)| (&**k, v.as_slice())).collect();
            let post = tape.vjp(&mut ws, &bars)?;
            for (k, v) in tape.save_keys().iter().zip(post.saves) {
                accumulate(&mut s_bar, k, v);
            }
            // The tape's closed roots are `pb.closed` in order, as are the run layout's.
            closed_bar
                .iter_mut()
                .zip(&post.closed)
                .for_each(|(a, b)| *a += b);
        }
        let g = pb
            .saved
            .vjp(&self.rt, &s_bar, &closed_bar)
            .map_err(|e| OutputError::Model(e.to_string()))?;
        let mut grad = vec![0.0; pb.n_theta];
        for f in &pb.free {
            grad[f.theta_at..f.theta_at + f.len].copy_from_slice(&g.p_bar[f.p_at..f.p_at + f.len]);
        }
        Ok(grad)
    }
}

fn accumulate(map: &mut IndexMap<Arc<str>, Vec<f64>>, key: &Arc<str>, v: Vec<f64>) {
    match map.get_mut(key) {
        Some(acc) => acc.iter_mut().zip(&v).for_each(|(a, b)| *a += b),
        None => {
            map.insert(key.clone(), v);
        }
    }
}

fn unknown_output(n: &str) -> OutputError {
    OutputError::key(format!("OutputSet has no output '{n}'."))
}
