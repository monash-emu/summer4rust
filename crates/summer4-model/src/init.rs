//! Declarative initial population (card M3; summer4 `flows/initial.py`, spec sections 3.1 and
//! 5.13): base totals per selector, distributed over compartments through ordered, ragged-aware
//! [`InitSplit`]s.
//!
//! * [`InitialPopulation`] is the declaration (`InitialPopulation` plus `Split` in summer4).
//! * [`InitialPopulation::host_plan`] validates it against a property map and builds the host
//!   [`InitPlan`] that the `InitY0` tape instruction consumes (`InitPlan.from_population`), plus
//!   the operand sources (base expressions, weight tables) the lowering must supply.
//! * [`HostInit::emit`] appends the operand computation and the `InitY0` instruction to a
//!   [`TapeBuilder`]; the caller supplies the lowering of run-stage expressions. Card M2's
//!   `Prepared` passes its own lowering; [`InitialPopulation::compile`] passes the small one in
//!   this file (parameters, constants, arithmetic) and returns an [`InitProgram`], which
//!   evaluates y0 (and its vector-Jacobian product) from a flat parameter vector through T1's
//!   kernel, with no model run tape.
//!
//! Deviations from summer4 (also listed in the card report):
//!
//! * **N4:** mapping weights are stacked in trait-code order, not in mapping-key order.
//! * Splits whose governed rows are empty (every row taken by a later split on the same
//!   property) are validated like any other, then dropped from the plan, as summer4's
//!   `evaluate` skips them. `plan.splits` therefore lists only splits that govern rows.
//! * Weight-table shape checks (rank, shape) that summer4 makes at evaluate time happen when the
//!   operands are emitted, because shapes are known from the parameter layout.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use indexmap::IndexMap;
use summer4_expr::error::shape_repr;
use summer4_expr::node::py_float_repr;
use summer4_expr::{
    Expr, ExprError, Node, NodeRef, ParamLayout, ParamPath, Run, Scalar, StageKind, stage,
};
use summer4_taxonomy::{
    Property, PropertyMap, PyExc, Selector, TaxonomyError, list_repr, str_repr,
};

use crate::model::FlowModel;
use crate::tape::{InitPlan, InitSplitPlan, InputKind, Instr, Slot, Tape, TapeBuilder};

type Result<T> = std::result::Result<T, InitError>;

/// Errors of the initial population. `to_string()` equals summer4's message where one exists.
#[derive(thiserror::Error, Clone, PartialEq, Debug)]
pub enum InitError {
    /// A selector or property-map error.
    #[error(transparent)]
    Taxonomy(#[from] TaxonomyError),
    /// An expression or parameter-layout error.
    #[error(transparent)]
    Expr(#[from] ExprError),
    /// A `ValueError` of summer4's `initial.py`.
    #[error("{0}")]
    Value(String),
    /// An expression the evaluator in use cannot lower (no summer4 counterpart).
    #[error("{0}")]
    Unsupported(String),
}

impl InitError {
    /// The Python exception class summer4 raises for this error.
    pub fn py_exc(&self) -> PyExc {
        match self {
            InitError::Taxonomy(e) => e.py_exc(),
            InitError::Expr(e) => e.py_exc(),
            _ => PyExc::ValueError,
        }
    }
}

fn value_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(InitError::Value(msg.into()))
}

// ---------------------------------------------------------------- declarations

/// One weight of a mapping split.
#[derive(Clone, Debug)]
pub enum InitWeight {
    /// A literal weight.
    Number(f64),
    /// A run-stage expression (a `Const` expression counts as a literal, as in summer4).
    Expr(Expr<Run>),
    /// What remains after the other traits (`REMAINDER`; at most one per mapping).
    Remainder,
}

impl From<f64> for InitWeight {
    fn from(x: f64) -> Self {
        InitWeight::Number(x)
    }
}
impl From<Expr<Run>> for InitWeight {
    fn from(e: Expr<Run>) -> Self {
        InitWeight::Expr(e)
    }
}

/// The weights of a split.
#[derive(Clone, Debug)]
pub enum InitWeights {
    /// One weight per trait of the split property (no `by`).
    Map(IndexMap<Arc<str>, InitWeight>),
    /// An expression evaluating to an array of shape `by_K... x K`.
    Expr(Expr<Run>),
}

impl InitWeights {
    /// A mapping from trait names to weights.
    pub fn map<K, W>(items: impl IntoIterator<Item = (K, W)>) -> Self
    where
        K: Into<Arc<str>>,
        W: Into<InitWeight>,
    {
        InitWeights::Map(
            items
                .into_iter()
                .map(|(k, w)| (k.into(), w.into()))
                .collect(),
        )
    }
}

/// A population split along one property, optionally filtered or keyed by others
/// (summer4 `Split`).
#[derive(Clone, Debug)]
pub struct InitSplit {
    /// The split property.
    pub prop: Property,
    /// The weights.
    pub weights: InitWeights,
    /// Properties keying a table of weights.
    pub by: Vec<Property>,
    /// Compartments the split governs (`None` = all).
    pub where_: Option<Selector>,
    /// Allow concrete weights that do not sum to 1.
    pub normalize: bool,
}

impl InitSplit {
    /// A split of `prop` with `weights`, no `by`, no `where`, `normalize = false`.
    pub fn new(prop: &Property, weights: InitWeights) -> Self {
        InitSplit {
            prop: prop.clone(),
            weights,
            by: Vec::new(),
            where_: None,
            normalize: false,
        }
    }

    /// Key the weights by these properties.
    pub fn by(mut self, by: impl IntoIterator<Item = Property>) -> Self {
        self.by = by.into_iter().collect();
        self
    }

    /// Restrict the split to the compartments `sel` selects.
    pub fn where_(mut self, sel: Selector) -> Self {
        self.where_ = Some(sel);
        self
    }

    /// Allow concrete weights that do not sum to 1.
    pub fn normalize(mut self) -> Self {
        self.normalize = true;
        self
    }
}

/// Declarative base totals plus ordered splits (summer4 `InitialPopulation`).
#[derive(Clone, Debug)]
pub struct InitialPopulation {
    /// Base totals: a selector and a run-stage value, in declaration order.
    pub base: Vec<(Selector, Expr<Run>)>,
    /// Splits, in declaration order (a later split on the same property overrides an earlier
    /// one on the rows it governs).
    pub splits: Vec<InitSplit>,
}

impl InitialPopulation {
    /// A population with the given base entries and no splits.
    pub fn new<E: Into<Expr<Run>>>(base: impl IntoIterator<Item = (Selector, E)>) -> Self {
        InitialPopulation {
            base: base.into_iter().map(|(s, e)| (s, e.into())).collect(),
            splits: Vec::new(),
        }
    }

    /// Append a split.
    pub fn with_split(mut self, split: InitSplit) -> Self {
        self.splits.push(split);
        self
    }

    /// Every parameter path the population reads.
    pub fn param_paths(&self) -> BTreeSet<ParamPath> {
        let mut out = BTreeSet::new();
        let mut add = |e: &Expr<Run>| out.extend(e.node().param_paths());
        for (_, e) in &self.base {
            add(e);
        }
        for s in &self.splits {
            match &s.weights {
                InitWeights::Expr(e) => add(e),
                InitWeights::Map(m) => {
                    for w in m.values() {
                        if let InitWeight::Expr(e) = w {
                            add(e);
                        }
                    }
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------- host plan

/// Where the weight table operand of one split comes from.
#[derive(Clone, Debug)]
pub enum TableSource {
    /// A mapping: one scalar per trait in trait-code order; `None` is the `REMAINDER` entry
    /// (its table value is a placeholder the kernel overwrites).
    Entries(Vec<Option<NodeRef>>),
    /// An expression whose value must have shape `by_K... x K` (`shape`).
    Table {
        /// The expression.
        node: NodeRef,
        /// Expected shape.
        shape: Vec<usize>,
    },
}

/// The host side of an initial population compiled against a property map.
#[derive(Clone, Debug)]
pub struct HostInit {
    /// The plan `InitY0` consumes. `plan.splits[j]` is fed by `tables[j]`.
    pub plan: InitPlan,
    /// Property names in column order.
    pub prop_names: Vec<Arc<str>>,
    /// `repr` of each base selector.
    pub base_sel_repr: Vec<String>,
    /// Base value expressions, one per base entry.
    pub bases: Vec<NodeRef>,
    /// Weight table sources, one per entry of `plan.splits`.
    pub tables: Vec<TableSource>,
}

/// A lowered expression: where its value lives and its array shape (`[]` for a scalar).
#[derive(Clone, Debug)]
pub struct Lowered {
    /// The value's slot.
    pub slot: Slot,
    /// Array shape (row-major).
    pub shape: Vec<usize>,
}

/// Lowering callback of [`HostInit::emit`]: emit instructions computing a run-stage node.
pub type LowerFn<'a> = dyn FnMut(&mut TapeBuilder, &NodeRef) -> Result<Lowered> + 'a;

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

impl InitialPopulation {
    /// Validate against `pmap` and build the host plan (`InitPlan.from_population`).
    pub fn host_plan(&self, pmap: &PropertyMap) -> Result<HostInit> {
        if self.base.is_empty() {
            return value_err("InitialPopulation.base must have at least one entry.");
        }
        let n = pmap.size();
        let m = pmap.n_properties();
        let props = pmap.properties();
        let prop_index: HashMap<&str, usize> = props
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name(), i))
            .collect();
        let raw = pmap.codes();
        let mut codes = vec![0u32; m * n];
        let mut carries = vec![false; m * n];
        for p in 0..m {
            for r in 0..n {
                let c = raw[r * m + p];
                if c >= 0 {
                    carries[p * n + r] = true;
                    codes[p * n + r] = c as u32;
                }
            }
        }
        let k: Vec<usize> = props.iter().map(Property::n_traits).collect();

        let e = self.base.len();
        let mut member = vec![false; e * n];
        let mut free = vec![false; e * m];
        let mut bases = Vec::with_capacity(e);
        let mut base_sel_repr = Vec::with_capacity(e);
        for (ei, (sel, val)) in self.base.iter().enumerate() {
            let idx = pmap.select(sel)?;
            if idx.is_empty() {
                return value_err(format!(
                    "Base entry selector matches no compartments: {}.",
                    sel.py_repr()
                ));
            }
            for &r in &idx {
                member[ei * n + r as usize] = true;
            }
            if stage(val.node()) != StageKind::Run {
                return value_err(format!(
                    "Base value rate expression must be run-stage, got step-stage {}.",
                    val.node().py_repr()
                ));
            }
            bases.push(val.node().clone());
            base_sel_repr.push(sel.py_repr());
            for p in 0..m {
                let seen: BTreeSet<u32> = idx
                    .iter()
                    .filter(|&&r| carries[p * n + r as usize])
                    .map(|&r| codes[p * n + r as usize])
                    .collect();
                free[ei * m + p] = seen.len() >= 2;
            }
        }

        // Validate splits and group them by property.
        let mut by_prop: Vec<Vec<usize>> = vec![Vec::new(); m];
        for (si, sp) in self.splits.iter().enumerate() {
            let Some(&pi) = prop_index.get(sp.prop.name()) else {
                return value_err(format!(
                    "Unknown property {} in Split.",
                    str_repr(sp.prop.name())
                ));
            };
            for b in &sp.by {
                if !prop_index.contains_key(b.name()) {
                    return value_err(format!(
                        "Unknown by property {} in Split.",
                        str_repr(b.name())
                    ));
                }
                if b.name() == sp.prop.name() {
                    return value_err(format!(
                        "by property {} must not equal the split property.",
                        str_repr(b.name())
                    ));
                }
            }
            if let Some(w) = &sp.where_
                && w.properties().contains(sp.prop.name())
            {
                return value_err(format!(
                    "where must not mention split property {}.",
                    str_repr(sp.prop.name())
                ));
            }
            by_prop[pi].push(si);
        }

        struct Built {
            plan: Option<InitSplitPlan>,
            table: TableSource,
        }
        let mut built: Vec<Option<Built>> = (0..self.splits.len()).map(|_| None).collect();
        for (pi, ordered) in by_prop.iter().enumerate() {
            let pname = props[pi].name();
            for (j, &si) in ordered.iter().enumerate() {
                let sp = &self.splits[si];
                let where_sel = sp.where_.clone().unwrap_or_else(Selector::everything);
                let where_rows: BTreeSet<u32> = pmap.select(&where_sel)?.into_iter().collect();
                let mut later: BTreeSet<u32> = BTreeSet::new();
                for &sj in &ordered[j + 1..] {
                    let sel = self.splits[sj]
                        .where_
                        .clone()
                        .unwrap_or_else(Selector::everything);
                    later.extend(pmap.select(&sel)?);
                }
                let rows: Vec<u32> = where_rows.difference(&later).copied().collect();
                if !rows.is_empty() {
                    if !rows.iter().all(|&r| carries[pi * n + r as usize]) {
                        return value_err(format!(
                            "Split on {}: governed rows must carry the property.",
                            str_repr(pname)
                        ));
                    }
                    for b in &sp.by {
                        let bi = prop_index[b.name()];
                        if !rows.iter().all(|&r| carries[bi * n + r as usize]) {
                            return value_err(format!(
                                "Split on {}: governed rows must carry by property {}.",
                                str_repr(pname),
                                str_repr(b.name())
                            ));
                        }
                    }
                }
                let by_idx: Vec<usize> = sp.by.iter().map(|b| prop_index[b.name()]).collect();
                let by_kk: Vec<usize> = by_idx.iter().map(|&b| k[b]).collect();
                let (table, remainder) = validate_weights(sp, &props[pi], &by_kk)?;
                let by_k: usize = by_kk.iter().product();
                let plan = if rows.is_empty() {
                    None
                } else {
                    let by_flat: Vec<u32> = rows
                        .iter()
                        .map(|&r| {
                            by_idx.iter().zip(&by_kk).fold(0usize, |acc, (&b, &kb)| {
                                acc * kb + codes[b * n + r as usize] as usize
                            }) as u32
                        })
                        .collect();
                    Some(InitSplitPlan {
                        prop: pi,
                        rows: rows.into(),
                        by_flat: by_flat.into(),
                        by_k,
                        remainder,
                    })
                };
                built[si] = Some(Built { plan, table });
            }
        }
        let mut splits = Vec::new();
        let mut tables = Vec::new();
        for b in built.into_iter().flatten() {
            if let Some(p) = b.plan {
                splits.push(p);
                tables.push(b.table);
            }
        }
        Ok(HostInit {
            plan: InitPlan {
                n,
                n_props: m,
                n_base: e,
                member: member.into(),
                free: free.into(),
                carries: carries.into(),
                codes: codes.into(),
                k: k.into(),
                splits,
            },
            prop_names: props.iter().map(|p| p.name_arc().clone()).collect(),
            base_sel_repr,
            bases,
            tables,
        })
    }
}

fn concrete_float(node: &NodeRef) -> Option<f64> {
    match &**node {
        Node::Const(x) => Some(*x),
        _ => None,
    }
}

/// `_validate_weights`: returns the table source and the position of `REMAINDER` (trait-code
/// order).
fn validate_weights(
    sp: &InitSplit,
    prop: &Property,
    by_kk: &[usize],
) -> Result<(TableSource, Option<usize>)> {
    let pname = str_repr(prop.name());
    match &sp.weights {
        InitWeights::Map(weights) => {
            if !sp.by.is_empty() {
                return value_err("Mapping weights are not allowed with by=.");
            }
            let expected: BTreeSet<&str> = prop.traits().iter().map(|t| &**t).collect();
            let got: BTreeSet<&str> = weights.keys().map(|t| &**t).collect();
            if got != expected {
                let mut parts = Vec::new();
                let missing: Vec<&str> = expected.difference(&got).copied().collect();
                let extra: Vec<&str> = got.difference(&expected).copied().collect();
                if !missing.is_empty() {
                    parts.push(format!("missing {}", list_repr(&missing)));
                }
                if !extra.is_empty() {
                    parts.push(format!("extra {}", list_repr(&extra)));
                }
                return value_err(format!(
                    "Split on {pname}: mapping keys {}.",
                    parts.join("; ")
                ));
            }
            let n_rem = weights
                .values()
                .filter(|w| matches!(w, InitWeight::Remainder))
                .count();
            if n_rem > 1 {
                return value_err(format!("Split on {pname}: at most one REMAINDER allowed."));
            }
            let mut concrete: Vec<f64> = Vec::new();
            let mut has_dynamic = false;
            for (trait_, w) in weights {
                let c = match w {
                    InitWeight::Remainder => continue,
                    InitWeight::Number(x) => Some(*x),
                    InitWeight::Expr(e) => concrete_float(e.node()),
                };
                if let Some(c) = c {
                    if c < 0.0 {
                        return value_err(format!(
                            "Split on {pname}: negative weight for {}.",
                            str_repr(trait_)
                        ));
                    }
                    concrete.push(c);
                    continue;
                }
                if let InitWeight::Expr(e) = w {
                    if stage(e.node()) != StageKind::Run {
                        return value_err(format!(
                            "Split on {pname}: weight for {} must be run-stage.",
                            str_repr(trait_)
                        ));
                    }
                    has_dynamic = true;
                }
            }
            let total: f64 = concrete.iter().sum();
            if !has_dynamic && n_rem == 0 && (total - 1.0).abs() > 1e-9 && !sp.normalize {
                return value_err(format!(
                    "Split on {pname}: concrete weights sum to {}, not 1 (pass normalize=True to allow).",
                    py_float_repr(total)
                ));
            }
            if !has_dynamic && n_rem == 1 && total > 1.0 + 1e-9 {
                return value_err(format!(
                    "Split on {pname}: non-REMAINDER weights sum to more than 1."
                ));
            }
            // N4: trait-code order.
            let mut entries = Vec::with_capacity(prop.n_traits());
            let mut remainder = None;
            for (c, t) in prop.traits().iter().enumerate() {
                match &weights[t] {
                    InitWeight::Remainder => {
                        remainder = Some(c);
                        entries.push(None);
                    }
                    InitWeight::Number(x) => entries.push(Some(Arc::new(Node::Const(*x)))),
                    InitWeight::Expr(e) => entries.push(Some(e.node().clone())),
                }
            }
            Ok((TableSource::Entries(entries), remainder))
        }
        InitWeights::Expr(e) => {
            if stage(e.node()) != StageKind::Run {
                return value_err(format!(
                    "Split on {pname}: weights RateOps must be run-stage."
                ));
            }
            let mut shape = by_kk.to_vec();
            shape.push(prop.n_traits());
            Ok((
                TableSource::Table {
                    node: e.node().clone(),
                    shape,
                },
                None,
            ))
        }
    }
}

impl HostInit {
    /// Append the operands and the `InitY0` instruction to `b`; returns the slot of `y0` (`N`).
    ///
    /// `lower` emits the instructions that compute a run-stage node and returns its slot and
    /// shape. Base values must be scalars; a mapping's entries must be scalars (they are stacked,
    /// trait-code order, with a zero placeholder for `REMAINDER`); an expression table must have
    /// exactly the shape `by_K... x K` (summer4's evaluate-time rank and shape errors).
    pub fn emit(&self, b: &mut TapeBuilder, lower: &mut LowerFn<'_>) -> Result<Slot> {
        let mut bases = Vec::with_capacity(self.bases.len());
        for node in &self.bases {
            let l = lower(b, node)?;
            if numel(&l.shape) != 1 {
                return value_err(format!(
                    "Base value must be a scalar, got shape {}.",
                    shape_repr(&l.shape)
                ));
            }
            bases.push(l.slot);
        }
        let mut tables = Vec::with_capacity(self.tables.len());
        for (j, src) in self.tables.iter().enumerate() {
            let sp = &self.plan.splits[j];
            let kk = self.plan.k[sp.prop];
            match src {
                TableSource::Entries(entries) => {
                    let mut xs = Vec::with_capacity(entries.len());
                    for (c, e) in entries.iter().enumerate() {
                        match e {
                            None => xs.push(b.constant(&[0.0])),
                            Some(node) => {
                                let l = lower(b, node)?;
                                if numel(&l.shape) != 1 {
                                    return value_err(format!(
                                        "Split on {}: weight for trait {c} must be a scalar, got shape {}.",
                                        str_repr(&self.prop_names[sp.prop]),
                                        shape_repr(&l.shape)
                                    ));
                                }
                                xs.push(l.slot);
                            }
                        }
                    }
                    let out = b.alloc(kk);
                    b.push(Instr::Stack { xs: xs.into(), out });
                    tables.push(out);
                }
                TableSource::Table { node, shape } => {
                    let l = lower(b, node)?;
                    if l.shape.len() != shape.len() {
                        return value_err(format!(
                            "Split weight array rank {} does not match expected {} (by + trait).",
                            l.shape.len(),
                            shape.len()
                        ));
                    }
                    if &l.shape != shape {
                        return value_err(format!(
                            "Split weight shape {} does not match expected {}.",
                            shape_repr(&l.shape),
                            shape_repr(shape)
                        ));
                    }
                    tables.push(l.slot);
                }
            }
        }
        let out = b.alloc(self.plan.n);
        let aux = b.alloc(self.plan.aux_len());
        let plan = b.init(self.plan.clone());
        b.push(Instr::InitY0 {
            plan,
            bases: bases.into(),
            tables: tables.into(),
            out,
            aux,
        });
        Ok(out)
    }
}

// ---------------------------------------------------------------- standalone evaluation

/// Lower a run-stage node over the flat parameter vector at `params`: constants, arrays,
/// parameters and pointwise arithmetic (no registry functions, interpolation or conditions).
pub fn lower_basic(
    b: &mut TapeBuilder,
    node: &NodeRef,
    layout: &ParamLayout,
    params: Slot,
) -> Result<Lowered> {
    match &**node {
        Node::Const(x) => Ok(Lowered {
            slot: b.constant(&[*x]),
            shape: vec![],
        }),
        Node::ArrayConst(a) => Ok(Lowered {
            slot: b.constant(&a.data),
            shape: a.shape.to_vec(),
        }),
        Node::Param(p) => {
            let e = layout.get(p)?;
            Ok(Lowered {
                slot: Slot {
                    off: params.off + e.offset as u32,
                    len: e.len as u32,
                },
                shape: e.shape.to_vec(),
            })
        }
        Node::Unary { op, arg } => {
            let x = lower_basic(b, arg, layout, params)?;
            let out = b.alloc(x.slot.n());
            b.push(Instr::Unary {
                op: *op,
                x: x.slot,
                out,
            });
            Ok(Lowered {
                slot: out,
                shape: x.shape,
            })
        }
        Node::Binary { op, lhs, rhs } => {
            let l = lower_basic(b, lhs, layout, params)?;
            let r = lower_basic(b, rhs, layout, params)?;
            let (ln, rn) = (numel(&l.shape), numel(&r.shape));
            let shape = if ln == 1 && l.shape.len() <= 1 {
                r.shape.clone()
            } else if rn == 1 && r.shape.len() <= 1 || l.shape == r.shape {
                l.shape.clone()
            } else {
                return Err(InitError::Unsupported(format!(
                    "cannot broadcast shapes {} and {} in an initial-population expression.",
                    shape_repr(&l.shape),
                    shape_repr(&r.shape)
                )));
            };
            let out = b.alloc(l.slot.n().max(r.slot.n()));
            b.push(Instr::Binary {
                op: *op,
                a: l.slot,
                b: r.slot,
                out,
            });
            Ok(Lowered { slot: out, shape })
        }
        other => Err(InitError::Unsupported(format!(
            "the standalone initial-population evaluator lowers only constants, parameters and \
             arithmetic; found {}.",
            other.py_repr()
        ))),
    }
}

/// y0 as a function of the flat parameters: a small tape (parameters, operand expressions,
/// `InitY0`), built by [`InitialPopulation::compile`].
#[derive(Clone, Debug)]
pub struct InitProgram {
    /// The host plan and operand sources.
    pub host: HostInit,
    tape: Tape,
    params: Slot,
    out: Slot,
}

impl InitialPopulation {
    /// Compile to an [`InitProgram`] over `layout` (the parameter layout the flat vectors use;
    /// it must contain every path in [`InitialPopulation::param_paths`]).
    pub fn compile(&self, pmap: &PropertyMap, layout: &ParamLayout) -> Result<InitProgram> {
        let host = self.host_plan(pmap)?;
        let mut b = TapeBuilder::new();
        let params = b.input(InputKind::Params, layout.len());
        let out = host.emit(&mut b, &mut |b, node| lower_basic(b, node, layout, params))?;
        Ok(InitProgram {
            host,
            tape: b.finish(),
            params,
            out,
        })
    }
}

impl InitProgram {
    /// Number of flat parameters.
    pub fn n_params(&self) -> usize {
        self.params.n()
    }

    /// Number of compartments.
    pub fn n_states(&self) -> usize {
        self.out.n()
    }

    fn check_len(&self, p: usize) -> Result<()> {
        if p != self.n_params() {
            return value_err(format!(
                "expected {} flat parameters, got {p}.",
                self.n_params()
            ));
        }
        Ok(())
    }

    /// `y0(params)` in any [`Scalar`] (dual numbers give forward-mode derivatives).
    pub fn eval_scalar<S: Scalar>(&self, params: &[S]) -> Result<Vec<S>> {
        self.check_len(params.len())?;
        let mut ws = self.tape.new_ws::<S>();
        ws[self.params.range()].copy_from_slice(params);
        self.tape.forward(&mut ws);
        Ok(ws[self.out.range()].to_vec())
    }

    /// `y0(params)`.
    pub fn eval(&self, params: &[f64]) -> Result<Vec<f64>> {
        self.eval_scalar(params)
    }

    /// The vector-Jacobian product `ybar^T dy0/dparams` (reverse sweep of T1's `InitY0`).
    pub fn vjp(&self, params: &[f64], ybar: &[f64]) -> Result<Vec<f64>> {
        self.check_len(params.len())?;
        if ybar.len() != self.n_states() {
            return value_err(format!(
                "expected {} output cotangents, got {}.",
                self.n_states(),
                ybar.len()
            ));
        }
        let mut ws = self.tape.new_ws::<f64>();
        ws[self.params.range()].copy_from_slice(params);
        self.tape.forward(&mut ws);
        let mut adj = vec![0.0; ws.len()];
        adj[self.out.range()].copy_from_slice(ybar);
        self.tape.reverse(&ws, &mut adj);
        Ok(adj[self.params.range()].to_vec())
    }
}

// ---------------------------------------------------------------- builder

impl FlowModel {
    /// Set the initial population (replaces any earlier one; summer4 `set_initial_population`).
    pub fn set_initial_population(&mut self, pop: InitialPopulation) {
        self.init = Some(pop);
    }

    /// The initial population set on this model, if any.
    pub fn initial_population(&self) -> Option<&InitialPopulation> {
        self.init.as_ref()
    }
}
