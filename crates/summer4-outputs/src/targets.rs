//! Targets: observations scored against a prediction on the save grid (spec §6.4; summer4
//! `results/targets.py`).

use std::collections::BTreeSet;
use std::sync::Arc;

use summer4_expr::post::Quantity;
use summer4_model::{SavePlan, SaveRequest};

use crate::error::{OutputError, Result};
use crate::likelihood::Likelihood;
use crate::output::Output;
use crate::repr::{dims_repr, shape_repr};

/// How a stratified prediction is reduced to one series before scoring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceHow {
    /// Sum over the strata.
    Sum,
    /// Mean over the strata.
    Mean,
}

/// Observations of one saved quantity or named output at some times.
#[derive(Clone, Debug)]
pub struct Target {
    /// Output name or save key the target is scored against.
    pub key: Arc<str>,
    /// Observation times.
    pub times: Arc<[f64]>,
    /// Observed values, one per time.
    pub values: Arc<[f64]>,
    /// What to save when `key` is not yet in the plan.
    pub quantity: Option<Quantity>,
    /// Reduction over strata before scoring.
    pub reduce: Option<ReduceHow>,
    /// The observation model.
    pub likelihood: Option<Likelihood>,
}

impl Target {
    /// A target with no quantity, reduction or likelihood. `times` and `values` must have
    /// the same length.
    pub fn new(key: &str, times: &[f64], values: &[f64]) -> Result<Target> {
        if times.len() != values.len() {
            return Err(OutputError::value(format!(
                "Target '{key}': times shape {} != values shape {}.",
                shape_repr(&[times.len()]),
                shape_repr(&[values.len()])
            )));
        }
        Ok(Target {
            key: key.into(),
            times: times.into(),
            values: values.into(),
            quantity: None,
            reduce: None,
            likelihood: None,
        })
    }

    /// With a likelihood.
    pub fn with_likelihood(mut self, l: Likelihood) -> Self {
        self.likelihood = Some(l);
        self
    }

    /// With a reduction.
    pub fn with_reduce(mut self, r: ReduceHow) -> Self {
        self.reduce = Some(r);
        self
    }

    /// With the quantity to save when the key is absent from the plan.
    pub fn with_quantity(mut self, q: Quantity) -> Self {
        self.quantity = Some(q);
        self
    }

    /// Merge this target's times into `plan` for its key (`contribute`): an absent key needs a
    /// quantity and is saved at the target times; a present key's times become the sorted union
    /// (an existing request with no times of its own is replaced by just the target times).
    pub fn contribute(&self, plan: &SavePlan) -> Result<SavePlan> {
        let mut out = plan.clone();
        match plan.requests.get(&self.key) {
            None => {
                let Some(q) = &self.quantity else {
                    let mut known: Vec<&str> = plan.requests.keys().map(|k| &**k).collect();
                    known.sort_unstable();
                    return Err(OutputError::key(format!(
                        "Target key '{}' is not in the save plan and no quantity was given. \
                         Known keys: [{}].",
                        self.key,
                        known
                            .iter()
                            .map(|k| format!("'{k}'"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )));
                };
                out.requests.insert(
                    self.key.clone(),
                    SaveRequest {
                        what: q.clone(),
                        ts: Some(self.times.clone()),
                    },
                );
            }
            Some(existing) => {
                let merged = match &existing.ts {
                    None => self.times.to_vec(),
                    Some(ts) => {
                        let mut all: Vec<f64> =
                            ts.iter().chain(self.times.iter()).copied().collect();
                        all.sort_by(f64::total_cmp);
                        all.dedup_by(|a, b| a.to_bits() == b.to_bits());
                        all
                    }
                };
                out.requests.insert(
                    self.key.clone(),
                    SaveRequest {
                        what: existing.what.clone(),
                        ts: Some(merged.into()),
                    },
                );
            }
        }
        Ok(out)
    }

    /// The prediction on this target's times: `source` read at `times`, reduced, one value per
    /// observation.
    pub fn aligned_prediction(&self, source: &Output) -> Result<Vec<f64>> {
        if !source.meta.timed {
            return Err(OutputError::value(format!(
                "Target '{}' names a time-free output (dims {}), reduced over time. Score a \
                 series instead: a whole-period total is cumsum() read at the last time, with \
                 Target(times=[t_end]).",
                self.key,
                dims_repr(&source.dims())
            )));
        }
        let at = source.at_times(&self.times)?;
        let n = self.times.len();
        let cols = at.meta.cols();
        let pred: Vec<f64> = match self.reduce {
            None => at.values.to_vec(),
            Some(ReduceHow::Sum) => at
                .values
                .chunks(cols)
                .map(|r| r.iter().sum::<f64>())
                .collect(),
            Some(ReduceHow::Mean) => at
                .values
                .chunks(cols)
                .map(|r| r.iter().sum::<f64>() / cols as f64)
                .collect(),
        };
        if pred.len() != n {
            let after = match self.reduce {
                None => String::new(),
                Some(r) => format!(" after reduce={r:?}"),
            };
            return Err(OutputError::value(format!(
                "Target '{}': prediction shape {} incompatible with values shape {}{after}.",
                self.key,
                shape_repr(&at.shape()),
                shape_repr(&[n])
            )));
        }
        Ok(pred)
    }

    /// Reverse of [`Target::aligned_prediction`]: the cotangent of `source`'s values (same
    /// shape as `source.values`) from the cotangent of the prediction (`pred_bar`, one value
    /// per observation).
    pub fn align_vjp(&self, source: &Output, pred_bar: &[f64]) -> Result<Vec<f64>> {
        let (meta, ins) = crate::plan::plan_at_times(&source.meta, &self.times)?;
        let cols = meta.cols();
        if pred_bar.len() != self.times.len() {
            return Err(OutputError::value(format!(
                "Target '{}': prediction cotangent has {} values, but the target has {}.",
                self.key,
                pred_bar.len(),
                self.times.len()
            )));
        }
        let mut v = Vec::with_capacity(ins.out_len());
        for &b in pred_bar {
            match self.reduce {
                None => v.push(b),
                Some(ReduceHow::Sum) => v.extend(std::iter::repeat_n(b, cols)),
                Some(ReduceHow::Mean) => v.extend(std::iter::repeat_n(b / cols as f64, cols)),
            }
        }
        if v.len() != ins.out_len() {
            return Err(OutputError::value(format!(
                "Target '{}': the prediction cotangent does not match the source's shape.",
                self.key
            )));
        }
        let mut x_bar = vec![0.0; source.values.len()];
        let mut scratch = vec![0.0; ins.scratch_len()];
        ins.vjp(&source.values, &v, &mut x_bar, &mut scratch);
        Ok(x_bar)
    }

    /// Log density of the observations given `source`: `(ll, pred, pred_bar, d ll / d scale)`.
    /// `scale` is the resolved likelihood scale (ignored when it has none).
    pub fn log_prob(&self, source: &Output, scale: f64) -> Result<TargetLogProb> {
        let Some(l) = &self.likelihood else {
            return Err(OutputError::value(format!(
                "Target '{}' has no likelihood; set Target(..., likelihood=...) before \
                 log_likelihood.",
                self.key
            )));
        };
        let pred = self.aligned_prediction(source)?;
        let mut pred_bar = vec![0.0; pred.len()];
        let (ll, scale_bar) = l.log_prob(&self.values, &pred, scale, &mut pred_bar);
        Ok(TargetLogProb {
            ll,
            pred,
            pred_bar,
            scale_bar,
        })
    }
}

/// One target's score and the partials the gradient pass (card O4) seeds the reverse sweep with.
#[derive(Clone, Debug)]
pub struct TargetLogProb {
    /// The aggregated log density.
    pub ll: f64,
    /// The aligned prediction.
    pub pred: Vec<f64>,
    /// `d ll / d pred[i]`.
    pub pred_bar: Vec<f64>,
    /// `d ll / d scale` (0 without a scale).
    pub scale_bar: f64,
}

/// A static collection of targets for one likelihood run.
#[derive(Clone, Debug, Default)]
pub struct TargetSet {
    /// The targets, in order.
    pub targets: Vec<Target>,
}

impl TargetSet {
    /// A set of targets.
    pub fn new(targets: Vec<Target>) -> Self {
        TargetSet { targets }
    }

    /// Fold every target's [`Target::contribute`] over `base`.
    pub fn plan(&self, base: &SavePlan) -> Result<SavePlan> {
        let mut plan = base.clone();
        for t in &self.targets {
            plan = t.contribute(&plan)?;
        }
        Ok(plan)
    }

    /// The keys, in order.
    pub fn keys(&self) -> Vec<Arc<str>> {
        self.targets.iter().map(|t| t.key.clone()).collect()
    }

    /// The distinct keys (sorted), for error messages.
    pub fn key_set(&self) -> BTreeSet<Arc<str>> {
        self.targets.iter().map(|t| t.key.clone()).collect()
    }
}
