//! Save plans and the save tape (card M5a; `docs/specs/saves-outputs-likelihood.md` section 2).
//!
//! A [`SavePlan`] names what a run saves ([`Quantity`] per key, optionally on its own times).
//! [`CompiledModel::plan_saves`] expands the plan ([`expand`]), re-lowers the model with the
//! save requests appended to the step tape and returns a [`SavedModel`]: the **save tape**
//! evaluates every request at a state `(t, y)` (the solver's interpolated state at a save time).
//! With [`TapeOptions::slice_save_tape`](crate::TapeOptions::slice_save_tape) (the default) it
//! keeps only the instructions the requests read; otherwise it is the step tape followed by the
//! save suffix. [`Prepared::save`](crate::Prepared::save) and
//! [`Prepared::save_vjp`](crate::Prepared::save_vjp) run it forward and in reverse.
//!
//! The solve adapter (`SaveSchedule`, `RunSpec`, `RawResult`, card M5b) is not here.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use indexmap::IndexMap;
use summer4_expr::node::FlowReduce;
use summer4_expr::post::Quantity;
use summer4_expr::{Kind, Node, NodeRef, ParamLayout, ParamPath};
use summer4_taxonomy::{Property, PropertyMap};

use crate::compiled::CompiledModel;
use crate::error::ModelError;
use crate::lower::{LowerExtras, lower_model};
use crate::model::model_param_paths;
use crate::prepared::Prepared;
use crate::tape::{Slot, Tape};

type Result<T> = std::result::Result<T, ModelError>;

/// One requested save: a quantity and, optionally, its own save times.
#[derive(Clone, Debug)]
pub struct SaveRequest {
    /// What to save.
    pub what: Quantity,
    /// Save times of this request; `None` takes the plan's (or the run's default grid).
    pub ts: Option<Arc<[f64]>>,
}

/// What to save, keyed by name, in order (summer4 `SavePlan`).
#[derive(Clone, Debug, Default)]
pub struct SavePlan {
    /// The requests, in order. Empty means [`SavePlan::everything`].
    pub requests: IndexMap<Arc<str>, SaveRequest>,
    /// Plan-level save times (a requests's own `ts` wins).
    pub ts: Option<Arc<[f64]>>,
}

impl SavePlan {
    /// The empty plan, which [`expand`] turns into summer4's `EVERYTHING`.
    pub fn everything() -> Self {
        Self::default()
    }

    /// Add (or replace, keeping position) a request on the default times.
    pub fn with(mut self, key: &str, what: Quantity) -> Self {
        self.requests
            .insert(key.into(), SaveRequest { what, ts: None });
        self
    }

    /// Add a request with its own save times.
    pub fn with_ts(mut self, key: &str, what: Quantity, ts: &[f64]) -> Self {
        self.requests.insert(
            key.into(),
            SaveRequest {
                what,
                ts: Some(ts.into()),
            },
        );
        self
    }

    /// Set the plan-level save times.
    pub fn grid(mut self, ts: &[f64]) -> Self {
        self.ts = Some(ts.into());
        self
    }

    /// Names of the flows the plan reads (`plan.py:285`): `FlowMass` flows and the `FlowRef`s of
    /// saved expressions.
    pub fn flow_reads(&self) -> BTreeSet<Arc<str>> {
        let mut out = BTreeSet::new();
        for r in self.requests.values() {
            match &r.what {
                Quantity::FlowMass { flows, .. } | Quantity::FlowCumulative { flows, .. } => {
                    out.extend(flows.iter().cloned())
                }
                Quantity::SavedExpr { expr, .. } => out.extend(expr.flow_refs()),
                _ => {}
            }
        }
        out
    }
}

/// The axis a saved array carries beyond time.
#[derive(Clone, Debug)]
pub enum SaveAxis {
    /// One value per save time (`dims ("time",)`).
    Scalar,
    /// One value per compartment (`("time", "compartment")`); the (possibly taken) map.
    Compartments(Arc<PropertyMap>),
    /// One value per edge (`("time", "edge")`): the first flow's edges, restricted to `rows`.
    Edges {
        /// The flow whose edge map labels the axis.
        flow: Arc<str>,
        /// Kept edges (`None` keeps all).
        rows: Option<Arc<[u32]>>,
    },
    /// One value per trait of a property after a group-by (`("time", "group")`).
    Group(Arc<PropertyMap>),
    /// One value per trait of a property (`("time", <property name>)`).
    Prop(Property),
}

/// Where one request lives in the save tape and in the save vector `s`.
#[derive(Clone, Debug)]
pub struct SaveSlot {
    /// Step-workspace slot of the request's value.
    pub slot: Slot,
    /// Number of values per save time.
    pub width: usize,
    /// Offset of the request in `s`.
    pub offset: usize,
    /// The axis of the saved array.
    pub axis: SaveAxis,
}

/// The layout of the save vector `s(t, y)`: the requests' slots concatenated in plan order.
#[derive(Clone, Debug, Default)]
pub struct SaveLayout {
    /// Per request key, in plan order.
    pub requests: IndexMap<Arc<str>, SaveSlot>,
    /// Length of `s`.
    pub width: usize,
}

/// The save tape: the instructions that compute the save requests, and their layout.
#[derive(Clone, Debug)]
pub struct SaveTape {
    /// The instructions that compute the save requests: with
    /// [`TapeOptions::slice_save_tape`](crate::TapeOptions::slice_save_tape) (the default) only
    /// those the requests read (spec perf-phase-d.md section 4), otherwise the step tape followed
    /// by the save suffix. Layout and pools are the step tape's, so one `StepWs` serves both.
    pub tape: Tape,
    /// Where each request lives.
    pub layout: SaveLayout,
}

/// Options of [`CompiledModel::plan_saves`].
#[derive(Clone, Debug, Default)]
pub struct PlanOptions {
    /// Run-stage expressions evaluated once per run and returned (post-tape parameters,
    /// likelihood scales). Deduplicated by structural equality, order kept.
    pub closed: Vec<NodeRef>,
    /// Array shapes for parameters the model itself does not use (break N6).
    pub param_shapes: BTreeMap<ParamPath, Vec<usize>>,
}

/// A model re-lowered with a save plan: its own parameter layout, hoisted vector and save tape.
#[derive(Debug)]
pub struct SavedModel {
    pub(crate) model: CompiledModel,
    pub(crate) plan: SavePlan,
}

impl SavedModel {
    /// The parameter layout: model paths, saved-expression paths and closed-root paths. Offsets
    /// can differ from the base model's (break N17); bind parameters by name.
    pub fn params(&self) -> &ParamLayout {
        self.model.params()
    }

    /// The layout of the save vector.
    pub fn layout(&self) -> &SaveLayout {
        &self.model.save.as_ref().expect("planned model").layout
    }

    /// The expanded plan.
    pub fn plan(&self) -> &SavePlan {
        &self.plan
    }

    /// The planned compiled model (step and save tapes share layout and pools).
    pub fn model(&self) -> &CompiledModel {
        &self.model
    }

    /// Run the run tape at `p`; `y0` overrides the model's initial population.
    pub fn prepare(&self, p: &[f64], y0: Option<&[f64]>) -> Result<Prepared<'_>> {
        Prepared::new(&self.model, p, y0)
    }
}

// ---- expand ----------------------------------------------------------------------------------

/// Expand a plan (`compiled.py:1238-1287`): an empty plan saves the compartments, every flow
/// mass (topological order) and every capture; otherwise each `SavedExpr` gets its `over`
/// inferred.
pub fn expand(model: &CompiledModel, plan: &SavePlan) -> Result<SavePlan> {
    let mut out = SavePlan {
        requests: IndexMap::new(),
        ts: plan.ts.clone(),
    };
    if plan.requests.is_empty() {
        let mut put = |k: &str, what: Quantity| {
            out.requests
                .insert(k.into(), SaveRequest { what, ts: None });
        };
        put(
            "compartments",
            Quantity::Compartments {
                where_: None,
                group_by: None,
            },
        );
        for f in model.order() {
            put(
                f,
                Quantity::FlowMass {
                    flows: [f.clone()].into_iter().collect(),
                    where_: None,
                    group_by: None,
                },
            );
        }
        for c in model.captures().keys() {
            put(c, Quantity::GroupedOutput(c.clone()));
        }
        return Ok(out);
    }
    for (k, r) in &plan.requests {
        let what = match &r.what {
            Quantity::SavedExpr { expr, over: None } => Quantity::SavedExpr {
                expr: expr.clone(),
                over: infer_over(model.pmap(), expr),
            },
            q => q.clone(),
        };
        out.requests.insert(
            k.clone(),
            SaveRequest {
                what,
                ts: r.ts.clone(),
            },
        );
    }
    Ok(out)
}

/// The property a saved expression is grouped over, when its shape says so.
pub(crate) fn infer_over(pmap: &PropertyMap, node: &NodeRef) -> Option<Property> {
    match &**node {
        Node::TableInterp { over, .. } => return Some(over.clone()),
        Node::Reduce {
            group_by: Some(p), ..
        } => return pmap.get_property(p).ok().cloned(),
        Node::FlowRef {
            reduce: FlowReduce::SumBy(p),
            ..
        } => return pmap.get_property(p).ok().cloned(),
        Node::Foi(f) => {
            if let Some(p) = &f.group_by {
                return Some(p.clone());
            }
        }
        // Deviation from the spec table (which only descends): a Hermite interpolant that
        // names its `over` answers it itself.
        Node::HermiteInterp { over: Some(p), .. } => return Some(p.clone()),
        _ => {}
    }
    match &**node {
        Node::Binary { .. }
        | Node::Unary { .. }
        | Node::Capture { .. }
        | Node::Call { .. }
        | Node::Field { .. }
        | Node::Item { .. }
        | Node::Lookup { .. }
        | Node::Interp { .. }
        | Node::HermiteInterp { .. }
        | Node::Where { .. } => node
            .children()
            .into_iter()
            .find_map(|c| infer_over(pmap, c)),
        _ => None,
    }
}

// ---- plan_saves ------------------------------------------------------------------------------

impl CompiledModel {
    /// Re-lower the model with `plan` (expanded first) and `opts.closed` roots appended to the
    /// step tape, giving a [`SavedModel`] (spec section 2.3).
    ///
    /// The parameter layout of the result is the union of the model's paths, the saved
    /// expressions' paths and the closed roots' paths (break N17): bind by name. The base model
    /// is unchanged. Fails with `ClosedNotRun` for a closed root that reads time, state or flows.
    pub fn plan_saves(&self, plan: &SavePlan, opts: &PlanOptions) -> Result<SavedModel> {
        let src = self.src.as_ref().ok_or(ModelError::NoSaveTape)?;
        let plan = expand(self, plan)?;
        let mut closed: Vec<NodeRef> = Vec::new();
        for c in &opts.closed {
            if !closed.iter().any(|d| **d == **c) {
                closed.push(c.clone());
            }
        }
        let mut paths: BTreeSet<ParamPath> = model_param_paths(&src.am, src.init.as_ref());
        for r in plan.requests.values() {
            if let Quantity::SavedExpr { expr, .. } = &r.what {
                paths.extend(expr.param_paths());
            }
        }
        for c in &closed {
            paths.extend(c.param_paths());
        }
        let mut shapes = src.opts.param_shapes.clone();
        shapes.extend(opts.param_shapes.clone());
        let params = ParamLayout::new(paths, &shapes)?;
        let extras = LowerExtras {
            saves: &plan,
            closed: &closed,
        };
        let lowered = lower_model(
            &src.am,
            &params,
            src.init.as_ref(),
            Some(&extras),
            src.opts.tape,
        )?;
        let save_roots: Vec<(Arc<str>, NodeRef)> = plan
            .requests
            .iter()
            .filter_map(|(k, r)| match &r.what {
                Quantity::SavedExpr { expr, .. } => Some((k.clone(), expr.clone())),
                _ => None,
            })
            .collect();
        let mut analysis =
            crate::diagnostics::analyze(&src.am.flows, src.init.as_ref(), &params, &save_roots);
        analysis.allow_hard = self.analysis.allow_hard;
        let mut cm = CompiledModel::new(
            src.am.pmap.clone(),
            params,
            src.am.order.clone(),
            src.am.flows.clone(),
            lowered,
        );
        cm.analysis = analysis;
        cm.src = self.src.clone();
        Ok(SavedModel { model: cm, plan })
    }
}

/// Kind of a captured value as a save axis (helper for lowering).
pub(crate) fn capture_axis(kind: &Kind) -> SaveAxis {
    match kind {
        Kind::Grouped(p) => SaveAxis::Prop(p.clone()),
        _ => SaveAxis::Scalar,
    }
}
