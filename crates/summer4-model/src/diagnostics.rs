//! Hard-condition diagnostics, the calibration gate and jump-time candidates (card C1,
//! `docs/specs/conditions-and-hermite.md` section 2.5).
//!
//! [`analyze`] runs once at `FlowModel::compile`. It walks every expression root (flow rates,
//! adjustments, dynamic splits, then the initial population) and reports each *hard site*:
//!
//! | Site ([`HardSource`]) | threshold operands | switching operand |
//! |---|---|---|
//! | `Where` with a `Cmp` ([`HardSource::Cond`]) | both sides | both sides |
//! | `Interp{Step}` ([`HardSource::StepInterp`]) | breakpoints | `arg` |
//! | `Interp{Linear}`, incl. Hermite order 0 ([`HardSource::LinearInterp`]) | breakpoints | `arg` |
//! | `Unary{Floor}` ([`HardSource::Floor`]) | the argument | the argument |
//! | `Lookup` ([`HardSource::LookupIndex`]) | `index` | `index` |
//!
//! A site is a [`Diagnostic::HardThreshold`] when a threshold operand reads a parameter (its
//! gradient is zero) and a [`Diagnostic::Discontinuity`] when a switching operand is step stage.
//! Soft conditions are plain arithmetic and are never flagged; sigmoidal interpolation and
//! Hermite order >= 1 are continuous and are not sites.
//!
//! The same walk collects the [`JumpGroup`]s (breakpoints of time interpolators and switch times of
//! hard time comparisons under flow rates, adjustments and splits) that
//! [`CompiledModel::jump_plan`] turns into the solver's jump times
//! (`docs/specs/jump-times.md`, decision D14).
//!
//! Forward runs never refuse; [`CompiledModel::check_calibratable`] is the gate the gradient
//! entry points call.

use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

use summer4_expr::cond::{CmpOp, CondNode};
use summer4_expr::stage::{StageMemo, stage_with};
use summer4_expr::{
    BinaryOp, InterpKind, Node, NodeRef, ParamLayout, ParamPath, StageKind, UnaryOp,
};

use crate::compiled::CompiledModel;
use crate::error::ModelError;
use crate::flow::FlowEdges;
use crate::init::{InitWeight, InitWeights, InitialPopulation};
use crate::prepared::Prepared;

/// What a jump group pins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JumpOrigin {
    /// A hard comparison on time (`Where`).
    Cond,
    /// `Interp` over scalar knots, by kind.
    Interp(InterpKind),
    /// `TableInterp` over constant times, by kind.
    TableInterp(InterpKind),
    /// `HermiteInterp` of order 0.
    HermiteOrder0,
}

/// One source of jump times: the switch time of one hard time comparison, or the breakpoints of
/// one interpolator in time (spec `jump-times.md` section 3). Collected at compile time,
/// evaluated per run.
#[derive(Clone, Debug)]
pub struct JumpGroup {
    /// The root holding the node (a flow rate, adjustment or split).
    pub location: RootLoc,
    /// What kind of node.
    pub origin: JumpOrigin,
    /// The node, as text (`py_repr`).
    pub node: String,
    /// One switch time per breakpoint (one for `Cond`).
    pub taus: Vec<JumpSource>,
    /// The parameters the switch times read (sorted; empty for constant knots).
    pub params: Vec<ParamPath>,
}

/// The jump times of one solve ([`CompiledModel::jump_plan`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JumpPlan {
    /// Sorted, merged, strictly inside the window.
    pub times: Vec<f64>,
    /// Indices into [`CompiledModel::jump_groups`] skipped by the density guard.
    pub skipped: Vec<usize>,
}

/// At most this many breakpoints of one parameter-free group are pinned (spec section 3.4).
pub const MAX_JUMPS_PER_GROUP: usize = 64;
/// Jumps closer than this times `max(1, t1 - t0)` are merged, and jumps this close to `t0` or
/// `t1` are dropped (spec section 3.4).
pub const JUMP_MERGE_REL: f64 = 1e-10;

/// Where in the model an expression root lives.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum RootLoc {
    /// The rate of a flow.
    FlowRate(Arc<str>),
    /// The `n`th adjustment (canonical order) of a flow.
    Adjustment(Arc<str>, usize),
    /// A dynamic split of a flow.
    Split(Arc<str>),
    /// A save (card M5).
    Save(Arc<str>),
    /// An output (card O1).
    Output(Arc<str>),
    /// The initial population.
    Init,
}

impl fmt::Display for RootLoc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RootLoc::FlowRate(n) => write!(f, "flow '{n}' rate"),
            RootLoc::Adjustment(n, i) => write!(f, "flow '{n}' adjustment {i}"),
            RootLoc::Split(n) => write!(f, "flow '{n}' split"),
            RootLoc::Save(n) => write!(f, "save '{n}'"),
            RootLoc::Output(n) => write!(f, "output '{n}'"),
            RootLoc::Init => write!(f, "initial population"),
        }
    }
}

/// The kind of hard site a diagnostic describes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HardSource {
    /// A hard comparison in a `Where`.
    Cond,
    /// Step interpolation.
    StepInterp,
    /// Linear interpolation (also `Hermite` order 0).
    LinearInterp,
    /// `floor`.
    Floor,
    /// A `Lookup` row index.
    LookupIndex,
}

/// Whether a [`Diagnostic::HardThreshold`] stops calibration.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Severity {
    /// Refuses calibration unless the model opted in.
    Refusing,
    /// Listed only (reserved for pinned jump times whose gradient is handled, card SJ-G).
    Informational,
}

/// What a discontinuity switches on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DiscontinuityOn {
    /// Only time (and run-stage values) below the switching operand.
    Time,
    /// State, flows, captures or a force of infection below it.
    State,
}

/// The switch time `tau` of a time-only hard comparison, as a run-stage scalar expression
/// `(c - a) / b` over parameters and constants (spec S3).
///
/// Deviation from the spec: `tau` is an expression, not a run-tape slot; [`JumpSource::eval`]
/// evaluates it. Card S-J may lower it onto the run tape as an `H` entry.
#[derive(Clone, Debug)]
pub struct JumpSource {
    /// The run-stage expression for the switch time.
    pub tau: NodeRef,
    layout: ParamLayout,
}

impl JumpSource {
    /// `tau` at flat parameters `p` (NaN or infinite when the form degenerates, e.g. `b = 0`).
    pub fn eval(&self, p: &[f64]) -> f64 {
        eval_scalar(&self.tau, &self.layout, p)
    }
}

/// One finding of the compile-time analysis.
#[derive(Clone, Debug)]
pub enum Diagnostic {
    /// A hard site whose threshold reads parameters: those parameters get zero gradient.
    HardThreshold {
        /// The root holding the site.
        location: RootLoc,
        /// The kind of site.
        source: HardSource,
        /// The site, as text.
        node: String,
        /// The parameters the threshold reads.
        params: Vec<ParamPath>,
        /// Refusing or informational.
        severity: Severity,
    },
    /// A hard site whose switching operand varies with time or state: the solver sees a jump.
    Discontinuity {
        /// The root holding the site.
        location: RootLoc,
        /// The kind of site.
        source: HardSource,
        /// The site, as text.
        node: String,
        /// Time or state.
        on: DiscontinuityOn,
        /// The switch time, for a time-only affine `Cmp`.
        jump: Option<JumpSource>,
    },
}

/// The result of [`analyze`], stored on the compiled model.
#[derive(Clone, Debug, Default)]
pub struct Analysis {
    pub(crate) diagnostics: Vec<Diagnostic>,
    pub(crate) jump_groups: Vec<JumpGroup>,
    pub(crate) allow_hard: bool,
}

impl CompiledModel {
    /// Every hard site found at compile time, in walk order (flows in topological order, each
    /// rate, adjustments, split; then the initial population).
    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.analysis.diagnostics
    }

    /// Opt in to calibrating through hard conditions (zero gradient on their thresholds).
    pub fn allow_hard_conditions(mut self) -> CompiledModel {
        self.analysis.allow_hard = true;
        self
    }

    /// The gate every gradient entry point calls. Fails with
    /// [`ModelError::HardConditionsRefused`] when the model has a refusing `HardThreshold` and
    /// did not opt in with [`CompiledModel::allow_hard_conditions`].
    pub fn check_calibratable(&self) -> Result<(), ModelError> {
        if self.analysis.allow_hard {
            return Ok(());
        }
        let refusing: Vec<(&str, &RootLoc)> = self
            .analysis
            .diagnostics
            .iter()
            .filter_map(|d| match d {
                Diagnostic::HardThreshold {
                    location,
                    node,
                    severity: Severity::Refusing,
                    ..
                } => Some((node.as_str(), location)),
                _ => None,
            })
            .collect();
        let Some((first, loc)) = refusing.first() else {
            return Ok(());
        };
        let more = if refusing.len() > 1 { ", …" } else { "" };
        Err(ModelError::HardConditionsRefused {
            message: format!(
                "this model has hard conditions on parameters ({}), whose gradient is zero: {first} at {loc}{more}. Use a smooth condition (x.gt(at, width)) or a Hermite interpolator, or call allow_hard_conditions() to calibrate anyway.",
                refusing.len()
            ),
        })
    }

    /// Every source of jump times found at compile time, in walk order.
    pub fn jump_groups(&self) -> &[JumpGroup] {
        &self.analysis.jump_groups
    }

    /// Every group's switch times evaluated at `prepared`'s parameters: finite, sorted and
    /// exactly deduplicated; no window, no density guard (see [`CompiledModel::jump_plan`]).
    pub fn jump_times(&self, prepared: &Prepared<'_>) -> Vec<f64> {
        let mut out: Vec<f64> = self
            .analysis
            .jump_groups
            .iter()
            .flat_map(|g| g.taus.iter())
            .map(|j| j.eval(prepared.p()))
            .filter(|t| t.is_finite())
            .collect();
        out.sort_by(f64::total_cmp);
        out.dedup();
        out
    }

    /// The jump times to hand the solver for the window `(t0, t1)` at `prepared`'s parameters
    /// (spec `jump-times.md` section 3.4): every group's finite switch times strictly inside
    /// the window (by more than `JUMP_MERGE_REL * max(1, t1 - t0)`), a parameter-free group with
    /// more than [`MAX_JUMPS_PER_GROUP`] of them skipped whole, then sorted and merged.
    pub fn jump_plan(&self, prepared: &Prepared<'_>, t0: f64, t1: f64) -> JumpPlan {
        let span = t1 - t0;
        let merge = JUMP_MERGE_REL * span.max(1.0);
        let (lo, hi) = (t0 + merge, t1 - merge);
        let mut all: Vec<f64> = Vec::new();
        let mut skipped = Vec::new();
        for (i, g) in self.analysis.jump_groups.iter().enumerate() {
            let kept: Vec<f64> = g
                .taus
                .iter()
                .map(|j| j.eval(prepared.p()))
                .filter(|&t| t.is_finite() && lo < t && t < hi)
                .collect();
            if g.params.is_empty() && kept.len() > MAX_JUMPS_PER_GROUP {
                skipped.push(i);
                continue;
            }
            all.extend(kept);
        }
        all.sort_by(f64::total_cmp);
        let mut times: Vec<f64> = Vec::with_capacity(all.len());
        for t in all {
            if times.last().is_none_or(|&last| t - last > merge) {
                times.push(t);
            }
        }
        JumpPlan { times, skipped }
    }
}

// ------------------------------------------------------------------ the analysis

/// Analyse every root of the model (called by `FlowModel::compile` and `plan_saves`), then the
/// saved-expression roots `saves` (key, expression).
pub(crate) fn analyze(
    flows: &[FlowEdges],
    init: Option<&InitialPopulation>,
    layout: &ParamLayout,
    saves: &[(Arc<str>, NodeRef)],
) -> Analysis {
    let mut cx = Cx {
        layout,
        memo: StageMemo::new(),
        seen: HashSet::new(),
        out: Vec::new(),
        groups: Vec::new(),
    };
    for f in flows {
        cx.root(&f.rate, &RootLoc::FlowRate(f.name.clone()));
        for (i, a) in f.adjust.iter().enumerate() {
            for r in a.roots() {
                cx.root(r, &RootLoc::Adjustment(f.name.clone(), i));
            }
        }
        if let Some(d) = &f.dynamic_split {
            for r in d.roots() {
                cx.root(r, &RootLoc::Split(f.name.clone()));
            }
        }
    }
    if let Some(pop) = init {
        for r in init_roots(pop) {
            cx.root(&r, &RootLoc::Init);
        }
    }
    // Card M5a: saved expressions are roots too (`RootLoc::Save`).
    for (key, root) in saves {
        cx.root(root, &RootLoc::Save(key.clone()));
    }
    Analysis {
        diagnostics: cx.out,
        jump_groups: cx.groups,
        allow_hard: false,
    }
}

fn init_roots(pop: &InitialPopulation) -> Vec<NodeRef> {
    let mut v: Vec<NodeRef> = pop.base.iter().map(|(_, e)| e.node().clone()).collect();
    for s in &pop.splits {
        match &s.weights {
            InitWeights::Expr(e) => v.push(e.node().clone()),
            InitWeights::Map(m) => {
                for w in m.values() {
                    if let InitWeight::Expr(e) = w {
                        v.push(e.node().clone());
                    }
                }
            }
        }
    }
    v
}

struct Cx<'a> {
    layout: &'a ParamLayout,
    memo: StageMemo,
    seen: HashSet<*const Node>,
    out: Vec<Diagnostic>,
    groups: Vec<JumpGroup>,
}

impl Cx<'_> {
    fn root(&mut self, node: &NodeRef, loc: &RootLoc) {
        if !self.seen.insert(Arc::as_ptr(node)) {
            return;
        }
        self.site(node, loc);
        for c in node.children() {
            self.root(c, loc);
        }
    }

    fn is_step(&mut self, n: &NodeRef) -> bool {
        stage_with(n, &mut self.memo) != StageKind::Run
    }

    fn site(&mut self, node: &NodeRef, loc: &RootLoc) {
        self.interp_site(node, loc);
        match &**node {
            Node::Where { cond, .. } => self.cond(cond, loc),
            Node::Interp {
                kind: InterpKind::Step,
                breakpoints,
                arg,
                ..
            } => self.report(
                loc,
                HardSource::StepInterp,
                node.py_repr(),
                breakpoints.iter().collect(),
                vec![arg],
                None,
            ),
            Node::Interp {
                kind: InterpKind::Linear,
                breakpoints,
                arg,
                ..
            } => self.report(
                loc,
                HardSource::LinearInterp,
                node.py_repr(),
                breakpoints.iter().collect(),
                vec![arg],
                None,
            ),
            Node::Unary {
                op: UnaryOp::Floor,
                arg,
            } => self.report(
                loc,
                HardSource::Floor,
                node.py_repr(),
                vec![arg],
                vec![arg],
                None,
            ),
            Node::Lookup { index, .. } => self.report(
                loc,
                HardSource::LookupIndex,
                node.py_repr(),
                vec![index],
                vec![index],
                None,
            ),
            _ => {}
        }
    }

    fn cond(&mut self, c: &CondNode, loc: &RootLoc) {
        match c {
            CondNode::Cmp { op, lhs, rhs } => {
                let text = format!("{} {} {}", lhs.py_repr(), cmp_sym(*op), rhs.py_repr());
                let jump = self.jump(lhs, rhs);
                if let Some(j) = &jump
                    && drives_flows(loc)
                {
                    self.push_group(loc, JumpOrigin::Cond, text.clone(), vec![j.clone()]);
                }
                self.report(
                    loc,
                    HardSource::Cond,
                    text,
                    vec![lhs, rhs],
                    vec![lhs, rhs],
                    jump,
                );
            }
            CondNode::And(a, b) | CondNode::Or(a, b) => {
                self.cond(a, loc);
                self.cond(b, loc);
            }
            CondNode::Not(a) => self.cond(a, loc),
        }
    }

    fn report(
        &mut self,
        loc: &RootLoc,
        source: HardSource,
        node: String,
        thresholds: Vec<&NodeRef>,
        switching: Vec<&NodeRef>,
        jump: Option<JumpSource>,
    ) {
        let mut params: Vec<ParamPath> = thresholds
            .iter()
            .flat_map(|n| n.param_paths())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        params.sort();
        if !params.is_empty() {
            self.out.push(Diagnostic::HardThreshold {
                location: loc.clone(),
                source,
                node: node.clone(),
                params,
                severity: Severity::Refusing,
            });
        }
        let mut any_step = false;
        let mut leaves = Leaves::default();
        for n in switching {
            if self.is_step(n) {
                any_step = true;
                leaves.scan(n);
            }
        }
        if any_step {
            let on = if leaves.state {
                DiscontinuityOn::State
            } else {
                DiscontinuityOn::Time
            };
            let jump = if on == DiscontinuityOn::Time {
                jump
            } else {
                None
            };
            self.out.push(Diagnostic::Discontinuity {
                location: loc.clone(),
                source,
                node,
                on,
                jump,
            });
        }
    }

    // ---- jump times (spec S3, and jump-times.md section 3)

    /// The jump group of a time interpolator under a flow rate, adjustment or split.
    fn interp_site(&mut self, node: &NodeRef, loc: &RootLoc) {
        if !drives_flows(loc) {
            return;
        }
        // Step pins at every breakpoint; the continuous kinds only with two or more.
        let pins = |kind: InterpKind, n: usize| match kind {
            InterpKind::Step => n >= 1,
            InterpKind::Linear | InterpKind::Sigmoidal => n >= 2,
        };
        let (origin, xs, arg): (JumpOrigin, Vec<NodeRef>, &NodeRef) = match &**node {
            Node::Interp {
                kind,
                breakpoints,
                arg,
                ..
            } if pins(*kind, breakpoints.len()) => {
                (JumpOrigin::Interp(*kind), breakpoints.to_vec(), arg)
            }
            Node::TableInterp {
                kind, times, arg, ..
            } if pins(*kind, times.len()) => (
                JumpOrigin::TableInterp(*kind),
                times.iter().map(|&t| Arc::new(Node::Const(t))).collect(),
                arg,
            ),
            Node::HermiteInterp {
                order: 0,
                arg,
                breakpoints,
                ..
            } if breakpoints.len() >= 2 => (JumpOrigin::HermiteOrder0, breakpoints.to_vec(), arg),
            _ => return,
        };
        let Some((a, b)) = self.affine(arg) else {
            return;
        };
        if !xs.iter().all(|x| self.run_scalar(x)) {
            return;
        }
        let taus: Vec<JumpSource> = xs
            .into_iter()
            .map(|x| {
                let tau = bin(BinaryOp::Div, bin(BinaryOp::Sub, x, a.clone()), b.clone());
                JumpSource {
                    tau,
                    layout: self.layout.clone(),
                }
            })
            .collect();
        self.push_group(loc, origin, node.py_repr(), taus);
    }

    fn push_group(
        &mut self,
        loc: &RootLoc,
        origin: JumpOrigin,
        node: String,
        taus: Vec<JumpSource>,
    ) {
        let params: Vec<ParamPath> = taus
            .iter()
            .flat_map(|j| j.tau.param_paths())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        self.groups.push(JumpGroup {
            location: loc.clone(),
            origin,
            node,
            taus,
            params,
        });
    }

    /// `tau` for `lhs op rhs` when one side is affine in time and the other a run-stage scalar.
    fn jump(&mut self, lhs: &NodeRef, rhs: &NodeRef) -> Option<JumpSource> {
        let (aff, c) = if let Some(ab) = self.affine(lhs) {
            (ab, rhs)
        } else {
            (self.affine(rhs)?, lhs)
        };
        if !self.run_scalar(c) {
            return None;
        }
        let (a, b) = aff;
        let tau = bin(BinaryOp::Div, bin(BinaryOp::Sub, c.clone(), a), b);
        Some(JumpSource {
            tau,
            layout: self.layout.clone(),
        })
    }

    /// `node = a + b * Time()` with run-stage scalars `a`, `b`, as `(a, b)`.
    fn affine(&mut self, node: &NodeRef) -> Option<(NodeRef, NodeRef)> {
        let k = |x: f64| Arc::new(Node::Const(x));
        match &**node {
            Node::Time => Some((k(0.0), k(1.0))),
            Node::Unary {
                op: UnaryOp::Neg,
                arg,
            } => {
                let (a, b) = self.affine(arg)?;
                Some((
                    Arc::new(Node::Unary {
                        op: UnaryOp::Neg,
                        arg: a,
                    }),
                    Arc::new(Node::Unary {
                        op: UnaryOp::Neg,
                        arg: b,
                    }),
                ))
            }
            Node::Binary { op, lhs, rhs } => match op {
                BinaryOp::Add | BinaryOp::Sub => {
                    if let (Some((a, b)), true) = (self.affine(lhs), self.run_scalar(rhs)) {
                        Some((bin(*op, a, rhs.clone()), b))
                    } else if *op == BinaryOp::Add
                        && self.run_scalar(lhs)
                        && let Some((a, b)) = self.affine(rhs)
                    {
                        Some((bin(BinaryOp::Add, lhs.clone(), a), b))
                    } else {
                        None
                    }
                }
                BinaryOp::Mul => {
                    if let (Some((a, b)), true) = (self.affine(lhs), self.run_scalar(rhs)) {
                        Some((bin(*op, a, rhs.clone()), bin(*op, b, rhs.clone())))
                    } else if self.run_scalar(lhs)
                        && let Some((a, b)) = self.affine(rhs)
                    {
                        Some((bin(*op, lhs.clone(), a), bin(*op, lhs.clone(), b)))
                    } else {
                        None
                    }
                }
                BinaryOp::Div => {
                    let (a, b) = self.affine(lhs)?;
                    if !self.run_scalar(rhs) {
                        return None;
                    }
                    Some((bin(*op, a, rhs.clone()), bin(*op, b, rhs.clone())))
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// A run-stage scalar this module can evaluate: constants, scalar parameters and `Unary` /
    /// `Binary` arithmetic over them.
    fn run_scalar(&self, n: &NodeRef) -> bool {
        match &**n {
            Node::Const(_) => true,
            Node::Param(p) => self.layout.get(p).is_ok_and(|e| e.len == 1),
            Node::Unary { arg, .. } => self.run_scalar(arg),
            Node::Binary { lhs, rhs, .. } => self.run_scalar(lhs) && self.run_scalar(rhs),
            _ => false,
        }
    }
}

/// Roots that shape the vector field: flow rates, adjustments and splits.
fn drives_flows(loc: &RootLoc) -> bool {
    matches!(
        loc,
        RootLoc::FlowRate(_) | RootLoc::Adjustment(..) | RootLoc::Split(_)
    )
}

fn bin(op: BinaryOp, lhs: NodeRef, rhs: NodeRef) -> NodeRef {
    Arc::new(Node::Binary { op, lhs, rhs })
}

fn cmp_sym(op: CmpOp) -> &'static str {
    match op {
        CmpOp::Lt => "<",
        CmpOp::Le => "<=",
        CmpOp::Gt => ">",
        CmpOp::Ge => ">=",
    }
}

/// Which step-stage leaves sit below an operand.
#[derive(Default)]
struct Leaves {
    state: bool,
    seen: HashSet<usize>,
}

impl Leaves {
    fn scan(&mut self, n: &NodeRef) {
        if !self.seen.insert(Arc::as_ptr(n) as usize) {
            return;
        }
        match &**n {
            Node::Time => {}
            Node::State
            | Node::FlowRef { .. }
            | Node::Reduce { .. }
            | Node::Capture { .. }
            | Node::Foi(_) => self.state = true,
            _ => {
                for c in n.children() {
                    self.scan(c);
                }
            }
        }
    }
}

// ------------------------------------------------------------------ evaluation of tau

fn eval_scalar(n: &Node, layout: &ParamLayout, p: &[f64]) -> f64 {
    let ev = |c: &Node| eval_scalar(c, layout, p);
    match n {
        Node::Const(x) => *x,
        Node::Param(path) => layout
            .get(path)
            .ok()
            .and_then(|e| p.get(e.offset).copied())
            .unwrap_or(f64::NAN),
        Node::Unary { op, arg } => {
            let x = ev(arg);
            match op {
                UnaryOp::Neg => -x,
                UnaryOp::Exp => x.exp(),
                UnaryOp::Log => x.ln(),
                UnaryOp::Abs => x.abs(),
                UnaryOp::Tanh => x.tanh(),
                UnaryOp::Sqrt => x.sqrt(),
                UnaryOp::Floor => x.floor(),
                UnaryOp::Sin => x.sin(),
                UnaryOp::Cos => x.cos(),
            }
        }
        Node::Binary { op, lhs, rhs } => {
            let (a, b) = (ev(lhs), ev(rhs));
            match op {
                BinaryOp::Add => a + b,
                BinaryOp::Sub => a - b,
                BinaryOp::Mul => a * b,
                BinaryOp::Div => a / b,
                BinaryOp::Pow => a.powf(b),
                BinaryOp::Maximum => {
                    if a.is_nan() || b.is_nan() {
                        f64::NAN
                    } else {
                        a.max(b)
                    }
                }
                BinaryOp::Minimum => {
                    if a.is_nan() || b.is_nan() {
                        f64::NAN
                    } else {
                        a.min(b)
                    }
                }
            }
        }
        _ => f64::NAN,
    }
}
