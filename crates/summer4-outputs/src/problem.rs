//! [`Problem`]: the compiled calibration unit, forward only (spec §6.5; card O3).
//!
//! A problem composes a model, a save plan built from an [`OutputSet`] and a [`TargetSet`], a
//! run specification and a list of free parameters into functions of a flat `theta`: the named
//! outputs ([`Problem::evaluate`]), an export vector ([`Problem::forward`]) and the
//! log-likelihood with summer4's failure rule ([`Problem::log_likelihood`]).
//!
//! Gradients (`vjp`, `log_likelihood_and_grad`) are card O4. Every quantity O4 needs is kept
//! available here: [`Target::log_prob`] returns the partials with respect to the prediction and
//! the scale, and the post expressions are plain trees over [`Output`] methods that have
//! forward and VJP kernels in [`crate::kernels`].

use std::sync::Arc;

use indexmap::IndexMap;
use summer4_expr::{ExtraParams, NdArray, NodeRef, ParamPath, ParamValues};
use summer4_model::{CompiledModel, PlanOptions, RawResult, RunSpec, SavePlan, SavedModel};
use summer4_solve::Status;

use crate::error::{OutputError, Result};
use crate::likelihood::{LogLikStatus, Scale, apply_failure_rule};
use crate::output::Output;
use crate::outputset::OutputSet;
use crate::post_tape::{PostTape, closed_lens, dedup_closed};
use crate::targets::TargetSet;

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
        let unknown: Vec<String> = self
            .free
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
        let mut free = Vec::with_capacity(self.free.len());
        let mut at = 0;
        for p in &self.free {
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
        })
    }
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
        let p = self.bind(theta)?;
        let prepared = self
            .saved
            .prepare(&p, self.y0.as_deref())
            .map_err(|e| OutputError::Model(e.to_string()))?;
        let raw = self
            .saved
            .run(&prepared, &self.run)
            .map_err(|e| OutputError::Model(e.to_string()))?;
        Ok((raw, prepared.closed().to_vec()))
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

    fn score(&self, raw: &RawResult, closed: &[f64]) -> Result<Scored> {
        let outputs = self.outputs_of(raw, closed)?;
        let mut total = 0.0;
        let mut parts = Vec::with_capacity(self.targets.targets.len());
        for t in &self.targets.targets {
            let scale =
                self.resolve_scale(t.likelihood.as_ref().and_then(|l| l.scale()), closed)?;
            let src = self.source_of(&t.key, &outputs, raw)?;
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
            let (value, status) = apply_failure_rule(0.0, Some(raw.status), &mut []);
            return Ok(LogLik { value, status });
        }
        let (ll, _) = self.score(raw, closed)?;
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
        self.saved
            .model()
            .check_calibratable()
            .map_err(|e| OutputError::Model(e.to_string()))?;
        let p = self.bind(theta)?;
        let prepared = self
            .saved
            .prepare(&p, self.y0.as_deref())
            .map_err(|e| OutputError::Model(e.to_string()))?;
        let closed: Vec<f64> = prepared.closed().to_vec();
        let (raw, rt) = self
            .saved
            .run_with_tape(prepared, &self.run)
            .map_err(|e| OutputError::Model(e.to_string()))?;
        let mut zero = vec![0.0; self.n_theta];
        if raw.status != Status::Success {
            let (v, st) = apply_failure_rule(0.0, Some(raw.status), &mut [&mut zero]);
            return Ok((v, zero, st));
        }
        // Forward through the post tape, keeping the workspace for the reverse sweep.
        let mut ws = self.tape.as_ref().map(|t| t.new_ws());
        if let (Some(tape), Some(ws)) = (&self.tape, ws.as_mut()) {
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
            tape.forward(ws, &saves, &closed)?;
        }
        let outputs = match (&self.outputs, &self.tape, &ws) {
            (Some(o), Some(tape), Some(ws)) => o
                .keys()
                .into_iter()
                .map(|n| Ok((n.clone(), tape.to_output(ws, &n)?)))
                .collect::<Result<IndexMap<_, _>>>()?,
            _ => IndexMap::new(),
        };
        let lens = closed_lens(self.saved.model());
        let mut closed_bar = vec![0.0; lens.iter().sum()];
        let mut total = 0.0;
        // Cotangents on named outputs and on raw saves, summed over targets.
        let mut out_bars: IndexMap<Arc<str>, Vec<f64>> = IndexMap::new();
        let mut s_bar: IndexMap<Arc<str>, Vec<f64>> = IndexMap::new();
        for t in &self.targets.targets {
            let scale_expr = t.likelihood.as_ref().and_then(|l| l.scale());
            let scale = self.resolve_scale(scale_expr, &closed)?;
            let src = self.source_of(&t.key, &outputs, &raw)?;
            let lp = t.log_prob(&src, scale)?;
            total += lp.ll;
            let bar = t.align_vjp(&src, &lp.pred_bar)?;
            let dst = if outputs.contains_key(&t.key) {
                &mut out_bars
            } else {
                &mut s_bar
            };
            match dst.get_mut(&t.key) {
                Some(acc) => acc.iter_mut().zip(&bar).for_each(|(a, b)| *a += b),
                None => {
                    dst.insert(t.key.clone(), bar);
                }
            }
            if let Some(Scale::Expr(e)) = scale_expr {
                let i = self
                    .closed
                    .iter()
                    .position(|c| **c == **e.node())
                    .expect("resolve_scale checked it");
                let at: usize = lens[..i].iter().sum();
                closed_bar[at] += lp.scale_bar;
            }
        }
        let (value, status) = apply_failure_rule(total, Some(raw.status), &mut [&mut zero]);
        if status != LogLikStatus::Ok {
            return Ok((value, zero, status));
        }
        if let (Some(tape), Some(ws)) = (&self.tape, ws.as_mut()) {
            let bars: Vec<(&str, &[f64])> =
                out_bars.iter().map(|(k, v)| (&**k, v.as_slice())).collect();
            let pb = tape.vjp(ws, &bars)?;
            for (k, v) in tape.save_keys().iter().zip(pb.saves) {
                match s_bar.get_mut(k) {
                    Some(acc) => acc.iter_mut().zip(&v).for_each(|(a, b)| *a += b),
                    None => {
                        s_bar.insert(k.clone(), v);
                    }
                }
            }
            // The tape's closed roots are `self.closed` in order, as are the run layout's.
            closed_bar
                .iter_mut()
                .zip(&pb.closed)
                .for_each(|(a, b)| *a += b);
        }
        let g = self
            .saved
            .vjp(&rt, &s_bar, &closed_bar)
            .map_err(|e| OutputError::Model(e.to_string()))?;
        let mut grad = vec![0.0; self.n_theta];
        for f in &self.free {
            grad[f.theta_at..f.theta_at + f.len].copy_from_slice(&g.p_bar[f.p_at..f.p_at + f.len]);
        }
        if grad.iter().any(|g| !g.is_finite()) {
            let mut z = vec![0.0; self.n_theta];
            let (v, st) = apply_failure_rule(f64::NAN, Some(raw.status), &mut [&mut z]);
            return Ok((v, z, st));
        }
        Ok((value, grad, status))
    }

    /// Fill `out` (length [`Problem::export_len`]) with the export vector at `theta`. Returns
    /// whether the solve succeeded; on failure the values are still written (`+inf` rows).
    pub fn forward(&self, theta: &[f64], out: &mut [f64]) -> Result<bool> {
        let (raw, closed) = self.run_full(theta)?;
        let ok = raw.status == Status::Success;
        let mut w = Vec::new();
        match &self.export {
            Export::LogLik => w.push(self.log_likelihood_of(&raw, &closed)?.value),
            Export::Targets => {
                let (_, parts) = self.score(&raw, &closed)?;
                for (t, (pred, scale)) in self.targets.targets.iter().zip(parts) {
                    w.extend(pred);
                    if t.likelihood.as_ref().is_some_and(|l| l.scale().is_some()) {
                        w.push(scale);
                    }
                }
            }
            Export::Outputs(names) => {
                let outputs = self.outputs_of(&raw, &closed)?;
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
        Ok(ok)
    }
}

fn unknown_output(n: &str) -> OutputError {
    OutputError::key(format!("OutputSet has no output '{n}'."))
}
