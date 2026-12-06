//! Errors of the model crate, each carrying summer4's exception class and exact message (B11).
//!
//! String fields that hold a Python `repr` (quoted names, lists, tuples) are stored already
//! formatted, so `to_string()` equals summer4's message.

use summer4_expr::ExprError;

use crate::init::InitError;
use summer4_taxonomy::{PyExc, TaxonomyError};

/// Every error of `summer4-model`. `to_string()` equals summer4's message where one exists.
#[derive(thiserror::Error, Clone, PartialEq, Debug)]
#[allow(missing_docs)]
pub enum ModelError {
    #[error(transparent)]
    Taxonomy(#[from] TaxonomyError),
    #[error(transparent)]
    Expr(#[from] ExprError),
    #[error("Duplicate flow name {name}.")]
    DuplicateFlow { name: String },
    #[error("Unknown flow {name}. Known: {{{known}}}")]
    UnknownFlow { name: String, known: String },
    #[error("FlowModel has no flows.")]
    NoFlows,
    #[error("adjust_flow requires at least one adjustment.")]
    AdjustNeedsOne,
    #[error("Source selector matched no compartments.")]
    SourceNoMatch,
    #[error("Destination selector matched no compartments.")]
    DestNoMatch,
    #[error(
        "split= names property {name} more than once (a Property and its name, or two properties with the same name)."
    )]
    SplitTwice { name: String },
    #[error("split key {name} is not a dest-only property. Dest-only: {dest_only}.")]
    SplitNotDestOnly { name: String, dest_only: String },
    #[error("split[{name}] must name every trait that appears on dest {appearing}; got {named}.")]
    SplitMustName {
        name: String,
        appearing: String,
        named: String,
    },
    #[error("split[{name}] proportions must be >= 0.")]
    SplitNegative { name: String },
    #[error("split[{name}] proportions must sum to 1, got {total}.")]
    SplitSum { name: String, total: String },
    #[error("Dest-split weights summed to 0; check split proportions.")]
    SplitZeroWeights,
    #[error("No destination match for source {label} on free properties {free}.")]
    NoDestinationMatch { label: String, free: String },
    #[error(
        "strict_pairing: property {name} is not bound by Trait/IsIn or extra_bound but this flow moves people along it."
    )]
    StrictPairing { name: String },
    #[error("TraitChain requires at least one trait pair.")]
    ChainEmpty,
    #[error("Unknown trait in chain {pair} for {property}. Known: {known}")]
    ChainUnknownTrait {
        pair: String,
        property: String,
        known: String,
    },
    #[error("TraitChain.rates length {got} does not match {pairs} pairs.")]
    ChainRates { got: usize, pairs: usize },
    #[error("unit must be positive, got {unit}.")]
    UnitNotPositive { unit: String },
    #[error("Property {name} needs at least two traits for from_breakpoints, got {traits}.")]
    BreakpointsTooFew { name: String, traits: String },
    #[error(
        "Trait {name} of property {property} is not a numeric lower bound (expected names like '0', '5', '15')."
    )]
    BreakpointsNotNumeric { name: String, property: String },
    #[error(
        "Age breakpoints for {property} must be strictly increasing; got {prev_trait}={prev} then {trait_}={cur}."
    )]
    BreakpointsNotIncreasing {
        property: String,
        prev_trait: String,
        prev: String,
        trait_: String,
        cur: String,
    },
    #[error("TraitMatrix for {property} must have shape ({n}, {n}) dest\u{d7}source, got {got}.")]
    MatrixShape {
        property: String,
        n: usize,
        got: String,
    },
    #[error("Pairing produced no edges.")]
    NoPairingEdges,
    #[error("Pairing parts disagree on rate-valued split properties.")]
    PairingSplitDisagree,
    #[error("Dest(...) in where= on a flow without a destination")]
    DestOnFlowWithoutDest,
    #[error("Source(...) in where= on a flow without a source")]
    SourceOnFlowWithoutSource,
    #[error(
        "Adjustment where={where_repr} can never apply on flow {flow}: property {prop} is absent on the {side} of every edge. Use Dest(...)/Source(...) or split=."
    )]
    AdjustNeverApplies {
        where_repr: String,
        flow: String,
        prop: String,
        side: &'static str,
    },
    #[error(
        "Overlapping Overwrite adjustments at the same precedence level: {left} and {right}. Overlapping edges include: {edges}. Pass precedence= on one of them to resolve the conflict."
    )]
    OverlappingOverwrite {
        left: String,
        right: String,
        edges: String,
    },
    #[error("Cannot sum_by({prop}): some dest rows lack that property.")]
    CannotSumBy { prop: String },
    #[error("Flow {flow} references unknown flow(s) {unknown}.")]
    UnknownFlowRefs { flow: String, unknown: String },
    #[error("Cyclic flow-rate references among {names}.")]
    CyclicFlowRefs { names: String },
    #[error("flow '{flow}' rate depends on a post-solve output")]
    PostStageFlow { flow: String },
    #[error("Capture name {name} is used by two different expressions.")]
    DuplicateCapture { name: String },
    // ---- lowering and the compiled model (card M2)
    #[error("Cannot align grouped rate over {prop}: some gather rows lack that property.")]
    AlignGrouped { prop: String },
    #[error("Rate last axis {n} matches neither pmap.size {size} nor n_edges {edges}.{hint}")]
    AlignLastAxis {
        n: usize,
        size: usize,
        edges: usize,
        hint: String,
    },
    #[error(
        "Flow {flow}: split[{prop}][{trait_}] must evaluate to a scalar (per batch), got shape {shape}."
    )]
    SplitNotScalar {
        flow: String,
        prop: String,
        trait_: String,
        shape: String,
    },
    #[error("Unknown flow {name}. Known: {known}")]
    UnknownFlowKnown { name: String, known: String },
    #[error("Parameter vector has {got} entries, expected {expected}.")]
    ParamLen { expected: usize, got: usize },
    #[error("State vector has {got} entries, expected {expected}.")]
    StateLen { expected: usize, got: usize },
    #[error("No initial population is set on this model; pass y0 explicitly (prepare_with_y0).")]
    NoInitialPopulation,
    #[error("{node} cannot be lowered yet.")]
    NotLowered { node: &'static str },
    // ---- epi and time lowering (card M4)
    #[error(transparent)]
    Init(#[from] InitError),
    #[error("{what} selector {sel} matches no compartment on this map.")]
    NoCompartmentMatch { what: &'static str, sel: String },
    #[error("{what} must be a scalar, got {kind}.")]
    NotScalar { what: String, kind: String },
    #[error("MixingMatrix for {prop} is not reciprocal: max |K_ab N_a - K_ba N_b| = {max_diff}.")]
    NotReciprocal { prop: String, max_diff: String },
    // ---- condition diagnostics (card C1)
    #[error("{message}")]
    HardConditionsRefused { message: String },
    // ---- saves and closed roots (card M5a)
    #[error(
        "eval_closed only evaluates parameter-only expressions (constants and parameters, including exp, log, tanh and pow of them). This expression depends on time, compartment state, or another flow, so it has to be evaluated inside the vector field."
    )]
    ClosedNotRun { repr: String },
    #[error("save times of '{key}' must be finite, non-decreasing and >= t0 ({reason}).")]
    BadSaveTimes { key: String, reason: String },
    #[error("solver '{name}' is not available yet (D7); use 'tsit5' or 'euler'.")]
    SolverNotInMvp { name: String },
    #[error("Unknown solver '{name}'. Known names: 'euler', 'heun', 'tsit5', 'dopri5'.")]
    UnknownSolver { name: String },
    #[error("dt must be > 0, got {dt}.")]
    DtNotPositive { dt: String },
    #[error("t1 must be >= t0.")]
    T1BeforeT0,
    #[error("rtol/atol apply to adaptive diffrax solvers, not euler.")]
    EulerWithTolerances,
    #[error("this model has no save tape; call plan_saves first.")]
    NoSaveTape,
    #[error("GroupedOutput {name} not captured. Known: {known}.")]
    GroupedOutputUnknown { name: String, known: String },
    #[error("Flow {name} not in SaveContext.flows.")]
    FlowNotSaved { name: String },
    #[error("FlowCumulative over several flows ({flows}) needs group_by or total.")]
    CumulativeFlows { flows: String },
    /// A `FlowCumulative` request selects no output at all (an empty `where_` selection).
    #[error("FlowCumulative over {flows} selects no outputs (empty where_ selection).")]
    EmptyCumulative { flows: String },
    #[error("FlowMass flows {a} and {b} do not share selected dims after where/group_by.")]
    FlowMassDims { a: String, b: String },
    #[error(
        "A saved expression evaluated to values grouped by [{prop}], but its over= is {over}. Pass SavedExpr(expr, over={prop_name}) (or check the expression)."
    )]
    SavedExprOver {
        prop: String,
        over: String,
        prop_name: String,
    },
    #[error(
        "A saved expression must give one value, or one per trait of a property; this one has shape {shape}. Save per-compartment or per-edge values with Compartments or FlowMass."
    )]
    SavedExprShape { shape: String },
    // ---- frozen step grid (card D1b; spec perf-phase-d.md section 5.3)
    #[error("cannot use a step grid: {reason}")]
    StepGrid { reason: String },
}

impl ModelError {
    /// The Python exception class summer4 raises for this error.
    pub fn py_exc(&self) -> PyExc {
        use ModelError::*;
        match self {
            Taxonomy(e) => e.py_exc(),
            Expr(e) => e.py_exc(),
            Init(e) => e.py_exc(),
            UnknownFlow { .. }
            | UnknownFlowKnown { .. }
            | ChainUnknownTrait { .. }
            | UnknownFlowRefs { .. }
            | GroupedOutputUnknown { .. }
            | FlowNotSaved { .. } => PyExc::KeyError,
            SavedExprOver { .. } | SavedExprShape { .. } => PyExc::TypeError,
            _ => PyExc::ValueError,
        }
    }
}
