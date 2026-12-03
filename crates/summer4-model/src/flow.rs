//! Flow declarations (`types.py`) and the actualized per-flow edge arrays (`actualize.py:60-140`).

use std::sync::Arc;

use summer4_expr::{Expr, NodeRef, Step};
use summer4_taxonomy::{EdgeMap, Selector};

use crate::adjust::Adjustment;
use crate::join::Pairing;
use crate::split::{DynamicSplit, SplitSpec};

/// Population moving from source compartments to destination compartments.
///
/// `split` maps each destination-only property to one proportion per trait that appears on the
/// destination. Without `split`, destinations share equally.
#[derive(Clone, Debug)]
pub struct TransitionFlow {
    /// Unique flow name.
    pub name: Arc<str>,
    /// Source compartments.
    pub source: Selector,
    /// Destination compartments.
    pub dest: Selector,
    /// Per-capita rate (or an absolute rate when `absolute`).
    pub rate: Expr<Step>,
    /// `TraitChain` or `TraitMatrix` pairing on one property.
    pub pairing: Option<Pairing>,
    /// Proportions over destination-only properties.
    pub split: Option<SplitSpec>,
    /// Rate is people per unit time rather than per capita.
    pub absolute: bool,
    /// Adjustments, in declaration order.
    pub adjust: Vec<Adjustment>,
}

impl TransitionFlow {
    /// A transition flow with no pairing, split or adjustments.
    pub fn new(
        name: impl Into<Arc<str>>,
        source: Selector,
        dest: Selector,
        rate: impl Into<Expr<Step>>,
    ) -> Self {
        TransitionFlow {
            name: name.into(),
            source,
            dest,
            rate: rate.into(),
            pairing: None,
            split: None,
            absolute: false,
            adjust: Vec::new(),
        }
    }
}

/// Population leaving source compartments to outside the system.
#[derive(Clone, Debug)]
pub struct ExitFlow {
    /// Unique flow name.
    pub name: Arc<str>,
    /// Source compartments.
    pub source: Selector,
    /// Per-capita rate (or absolute).
    pub rate: Expr<Step>,
    /// Rate is people per unit time rather than per capita.
    pub absolute: bool,
    /// Adjustments, in declaration order.
    pub adjust: Vec<Adjustment>,
}

impl ExitFlow {
    /// An exit flow with no adjustments.
    pub fn new(name: impl Into<Arc<str>>, source: Selector, rate: impl Into<Expr<Step>>) -> Self {
        ExitFlow {
            name: name.into(),
            source,
            rate: rate.into(),
            absolute: false,
            adjust: Vec::new(),
        }
    }
}

/// Population entering destination compartments from outside the system (always absolute).
#[derive(Clone, Debug)]
pub struct EntryFlow {
    /// Unique flow name.
    pub name: Arc<str>,
    /// Destination compartments.
    pub dest: Selector,
    /// People per unit time.
    pub rate: Expr<Step>,
    /// Proportions over destination-only properties.
    pub split: Option<SplitSpec>,
    /// Adjustments, in declaration order.
    pub adjust: Vec<Adjustment>,
}

impl EntryFlow {
    /// An entry flow with no split or adjustments.
    pub fn new(name: impl Into<Arc<str>>, dest: Selector, rate: impl Into<Expr<Step>>) -> Self {
        EntryFlow {
            name: name.into(),
            dest,
            rate: rate.into(),
            split: None,
            adjust: Vec::new(),
        }
    }
}

/// A declared flow of any kind.
#[derive(Clone, Debug)]
pub enum Flow {
    /// Source to destination.
    Transition(TransitionFlow),
    /// Source to outside.
    Exit(ExitFlow),
    /// Outside to destination.
    Entry(EntryFlow),
}

impl From<TransitionFlow> for Flow {
    fn from(f: TransitionFlow) -> Self {
        Flow::Transition(f)
    }
}
impl From<ExitFlow> for Flow {
    fn from(f: ExitFlow) -> Self {
        Flow::Exit(f)
    }
}
impl From<EntryFlow> for Flow {
    fn from(f: EntryFlow) -> Self {
        Flow::Entry(f)
    }
}

impl Flow {
    /// The flow name.
    pub fn name(&self) -> &Arc<str> {
        match self {
            Flow::Transition(f) => &f.name,
            Flow::Exit(f) => &f.name,
            Flow::Entry(f) => &f.name,
        }
    }

    /// The rate expression.
    pub fn rate(&self) -> &Expr<Step> {
        match self {
            Flow::Transition(f) => &f.rate,
            Flow::Exit(f) => &f.rate,
            Flow::Entry(f) => &f.rate,
        }
    }

    /// Declared adjustments.
    pub fn adjust(&self) -> &[Adjustment] {
        match self {
            Flow::Transition(f) => &f.adjust,
            Flow::Exit(f) => &f.adjust,
            Flow::Entry(f) => &f.adjust,
        }
    }

    /// Mutable declared adjustments.
    pub fn adjust_mut(&mut self) -> &mut Vec<Adjustment> {
        match self {
            Flow::Transition(f) => &mut f.adjust,
            Flow::Exit(f) => &mut f.adjust,
            Flow::Entry(f) => &mut f.adjust,
        }
    }

    /// Which kind of flow this is.
    pub fn kind(&self) -> FlowKind {
        match self {
            Flow::Transition(_) => FlowKind::Transition,
            Flow::Exit(_) => FlowKind::Exit,
            Flow::Entry(_) => FlowKind::Entry,
        }
    }
}

/// Which endpoints a flow has.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FlowKind {
    /// Source and destination.
    Transition,
    /// Source only.
    Exit,
    /// Destination only.
    Entry,
}

/// Source and destination trait codes of a `TraitMatrix` pairing, per edge (`actualize.py:143`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PairCodes {
    /// Trait code of the pairing property at each edge's source.
    pub src: Box<[u32]>,
    /// Trait code of the pairing property at each edge's destination.
    pub dest: Box<[u32]>,
    /// Number of traits of the pairing property.
    pub k: u32,
}

/// One flow resolved against a property map: edge arrays, weights, scales and adjustment masks.
#[derive(Clone, Debug)]
pub struct FlowEdges {
    /// Flow name.
    pub name: Arc<str>,
    /// Kind.
    pub kind: FlowKind,
    /// Source row per edge (transition and exit).
    pub src_idx: Option<Box<[u32]>>,
    /// Destination row per edge (transition and entry).
    pub dest_idx: Option<Box<[u32]>>,
    /// Static conservation weight per edge.
    pub weight: Box<[f64]>,
    /// Static per-edge rate scale.
    pub scale: Box<[f64]>,
    /// The rate expression.
    pub rate: NodeRef,
    /// Absolute (people per unit time) rate.
    pub absolute: bool,
    /// Adjustments in canonical order (`TraitChain` rate multipliers first).
    pub adjust: Vec<Adjustment>,
    /// Per adjustment, the edges it applies to (`None` = all).
    pub adjust_masks: Vec<Option<Box<[bool]>>>,
    /// The edges over the property map.
    pub edge_map: EdgeMap,
    /// Pairing codes of a `TraitMatrix`.
    pub pair: Option<PairCodes>,
    /// Run-time destination weights.
    pub dynamic_split: Option<DynamicSplit>,
}

impl FlowEdges {
    /// Number of edges.
    pub fn n_edges(&self) -> usize {
        self.weight.len()
    }

    /// The expression roots read by this flow: rate, adjustment values and transform arguments,
    /// dynamic split proportions.
    pub fn roots(&self) -> Vec<&NodeRef> {
        let mut out = vec![&self.rate];
        for a in &self.adjust {
            out.extend(a.roots());
        }
        if let Some(d) = &self.dynamic_split {
            out.extend(d.roots());
        }
        out
    }
}
