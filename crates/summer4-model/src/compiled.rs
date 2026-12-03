//! The compiled model (spec section 6.1): the run tape, the step tape and the metadata the
//! solver adapter, the saves (card M5) and the gradient path need.

use std::sync::Arc;

use indexmap::IndexMap;
use summer4_expr::{Kind, ParamLayout, Scalar};
use summer4_taxonomy::{EdgeMap, PropertyMap, str_repr};

use crate::error::ModelError;
use crate::flow::FlowEdges;
use crate::lower::{Lowered, RunLayout, StepLayout};
use crate::prepared::Prepared;
use crate::tape::{Slot, Tape};

type Result<T> = std::result::Result<T, ModelError>;

/// A model lowered to tapes. Immutable and `Send + Sync`; build with
/// [`FlowModel::compile`](crate::FlowModel::compile).
///
/// The two tapes (spec section 4.4): the **run tape** maps the flat parameters `p` to the
/// hoisted vector `H`; the **step tape** maps `(t, y, H)` to `dy`.
#[derive(Debug)]
pub struct CompiledModel {
    pmap: Arc<PropertyMap>,
    params: ParamLayout,
    order: Vec<Arc<str>>,
    flows: Vec<FlowEdges>,
    run: Tape,
    step: Tape,
    run_layout: RunLayout,
    step_layout: StepLayout,
    captures: IndexMap<Arc<str>, Kind>,
    n_h: usize,
    // Card M5: `save: Option<SaveTape>` goes here (the save tape shares the step prefix).
}

impl CompiledModel {
    pub(crate) fn new(
        pmap: Arc<PropertyMap>,
        params: ParamLayout,
        order: Vec<Arc<str>>,
        flows: Vec<FlowEdges>,
        lowered: Lowered,
    ) -> Self {
        let n_h = lowered.run_layout.h_slots.iter().map(|s| s.n()).sum();
        let captures = lowered
            .step_layout
            .captures
            .iter()
            .map(|(k, (kind, _))| (k.clone(), kind.clone()))
            .collect();
        CompiledModel {
            pmap,
            params,
            order,
            flows,
            run: lowered.run,
            step: lowered.step,
            run_layout: lowered.run_layout,
            step_layout: lowered.step_layout,
            captures,
            n_h,
        }
    }

    /// The compartment map.
    pub fn pmap(&self) -> &PropertyMap {
        &self.pmap
    }

    /// Number of compartments `N`.
    pub fn n_states(&self) -> usize {
        self.pmap.size()
    }

    /// The flat parameter layout.
    pub fn params(&self) -> &ParamLayout {
        &self.params
    }

    /// Flow names in topological order.
    pub fn order(&self) -> &[Arc<str>] {
        &self.order
    }

    /// The actualized flows, in topological order.
    pub fn flows(&self) -> &[FlowEdges] {
        &self.flows
    }

    /// The edge map of a flow (`CompiledModel.edges`).
    pub fn edges(&self, flow: &str) -> Result<&EdgeMap> {
        self.flows
            .iter()
            .find(|f| &*f.name == flow)
            .map(|f| &f.edge_map)
            .ok_or_else(|| ModelError::UnknownFlowKnown {
                name: str_repr(flow),
                known: format!(
                    "[{}]",
                    self.order
                        .iter()
                        .map(|n| str_repr(n))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            })
    }

    /// Captured grouped values by name, in capture-metadata order.
    pub fn captures(&self) -> &IndexMap<Arc<str>, Kind> {
        &self.captures
    }

    /// Number of hoisted values `n_h` (the length of `H`).
    pub fn n_h(&self) -> usize {
        self.n_h
    }

    /// The run tape (input `p`, outputs `H`).
    pub fn run_tape(&self) -> &Tape {
        &self.run
    }

    /// The step tape (inputs `t`, `y`, `H`; output `dy`).
    pub fn step_tape(&self) -> &Tape {
        &self.step
    }

    /// Where the run tape keeps `p`, the `H` entries and (later) `y0`.
    pub fn run_layout(&self) -> &RunLayout {
        &self.run_layout
    }

    /// Where the step tape keeps `t`, `y`, `H`, `dy`, the flow masses and the captures.
    pub fn step_layout(&self) -> &StepLayout {
        &self.step_layout
    }

    /// Step-workspace slot of the per-edge mass of `flow`.
    pub fn flow_mass_slot(&self, flow: &str) -> Option<Slot> {
        let i = self.order.iter().position(|n| &**n == flow)?;
        Some(self.step_layout.mass[i])
    }

    /// Run the run tape on `p` (prepared state for the solver). `y0` must come from the caller
    /// until an initial population is lowered (card M3's follow-up): use
    /// [`CompiledModel::prepare_with_y0`].
    ///
    /// Fails with [`ModelError::NoInitialPopulation`] when the model has none.
    pub fn prepare(&self, p: &[f64]) -> Result<Prepared<'_>> {
        Prepared::new(self, p, None)
    }

    /// Run the run tape on `p` with an explicit initial state. The cotangent of `y0` is then
    /// the caller's business.
    pub fn prepare_with_y0(&self, p: &[f64], y0: &[f64]) -> Result<Prepared<'_>> {
        Prepared::new(self, p, Some(y0))
    }

    /// The run tape in any number type (`f64` or duals): `p` in, `H` out. `y0` is written only
    /// when the run tape computes one (never, before card M3's follow-up). Allocates a workspace.
    pub fn run_forward<S: Scalar>(&self, p: &[S], h: &mut [S], y0: &mut [S]) {
        let mut ws = self.run.new_ws::<S>();
        for (i, v) in p.iter().enumerate() {
            ws[self.run_layout.p.at(i)] = *v;
        }
        self.run.forward(&mut ws);
        let mut o = 0;
        for s in &self.run_layout.h_slots {
            for i in 0..s.n() {
                h[o + i] = ws[s.at(i)];
            }
            o += s.n();
        }
        if let Some(s) = self.run_layout.y0 {
            for i in 0..s.n() {
                y0[i] = ws[s.at(i)];
            }
        }
    }

    /// A step workspace in any number type: constants filled, everything else zero.
    pub fn new_step_ws<S: Scalar>(&self) -> Vec<S> {
        self.step.new_ws::<S>()
    }

    /// The step tape in any number type: writes `t`, `y` and `h` into `ws` (from
    /// [`CompiledModel::new_step_ws`]), runs it and copies the `dy` slot out.
    pub fn step_forward<S: Scalar>(&self, ws: &mut [S], t: S, y: &[S], h: &[S], dy: &mut [S]) {
        let l = &self.step_layout;
        ws[l.t.at(0)] = t;
        for (i, v) in y.iter().enumerate() {
            ws[l.y.at(i)] = *v;
        }
        for (i, v) in h.iter().enumerate() {
            ws[l.h.at(i)] = *v;
        }
        self.step.forward(ws);
        for (i, d) in dy.iter_mut().enumerate() {
            *d = ws[l.dy.at(i)];
        }
    }
}
