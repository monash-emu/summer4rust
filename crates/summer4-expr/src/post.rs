//! Post-stage data types used by nodes (spec §2.9, §6.1): saved quantities and the post ops of
//! `Expr<Post>`. Start and end times of an op are model times; the post tape resolves them
//! against the output's save axis.

use std::sync::Arc;

use smallvec::SmallVec;
use summer4_taxonomy::{EdgeSelector, Property, Selector, Side};

use crate::node::{F64Bits, NodeRef};

/// What a `Saved` node reads from the solution.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum Quantity {
    /// Compartment values, optionally filtered and summed by a property.
    Compartments {
        /// Keep these compartments.
        where_: Option<Selector>,
        /// Sum into one value per trait of this property.
        group_by: Option<Property>,
    },
    /// Flow mass per step.
    FlowMass {
        /// Flow names.
        flows: SmallVec<[Arc<str>; 1]>,
        /// Edge filter.
        where_: Option<EdgeSelector>,
        /// Sum by a property on one side of the edges.
        group_by: Option<(Property, Side)>,
    },
    /// The integral from `t0` of a flow mass (spec cumulative-outputs.md): `FlowMass` with the same
    /// `flows`, `where_` and `group_by`, then summed over the kept columns when `total`. Solved as
    /// hidden accumulator states; never visible to Python results.
    FlowCumulative {
        /// Flow names.
        flows: SmallVec<[Arc<str>; 1]>,
        /// Edge filter.
        where_: Option<EdgeSelector>,
        /// Sum by a property on one side of the edges.
        group_by: Option<(Property, Side)>,
        /// Sum every kept column into one value (`group_by` must be `None`).
        total: bool,
    },
    /// A grouped value captured during the solve (`Capture`).
    GroupedOutput(Arc<str>),
    /// A saved expression, optionally grouped over a property.
    SavedExpr {
        /// The expression.
        expr: NodeRef,
        /// Grouping property.
        over: Option<Property>,
    },
}

/// Rolling-window aggregation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RollingHow {
    /// Window sum.
    Sum,
    /// Window mean.
    Mean,
}

/// Quadrature rule.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum IntegrateRule {
    /// Trapezoid rule.
    Trapezoid,
    /// Simpson's rule.
    Simpson,
}

/// Which columns of an output a `select` keeps.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum OutputSelector {
    /// Compartment (or group, or property) traits where the selector is Kleene-true.
    Compartments(Selector),
    /// Edges where the edge selector is true.
    Edges(EdgeSelector),
    /// An explicit boolean mask over the strata axis.
    Mask(Arc<[bool]>),
}

/// One row of `IncrementsAt`: the row's time, the save time to read (`None`: the row is 0.0) and
/// the save time to subtract (`None`: the row is NaN).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct IncRow {
    /// The row's time.
    pub t: F64Bits,
    /// The save time to read (`None`: the row is 0.0).
    pub hi: Option<F64Bits>,
    /// The save time to subtract (`None`: the row is NaN).
    pub lo: Option<F64Bits>,
}

/// Post-stage operations (`results/output.py` semantics; spec §6.1).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum PostOpKind {
    /// Keep some columns of the strata axis.
    Select(OutputSelector),
    /// Segment sum over properties (non-empty), optionally on one side of the edges.
    SumBy {
        /// Property names kept.
        props: Box<[Arc<str>]>,
        /// Edge side, for flow quantities.
        side: Option<Side>,
    },
    /// Sum over the strata axis.
    Total,
    /// Rolling window along time.
    Rolling {
        /// Window length.
        window: usize,
        /// Aggregation.
        how: RollingHow,
        /// Centre the window.
        center: bool,
        /// Minimum observations (NaN below); `None` is `window`.
        min_periods: Option<usize>,
    },
    /// Cumulative sum over the save window `[start, end]`.
    CumSum {
        /// First model time kept.
        start: Option<F64Bits>,
        /// Last model time kept.
        end: Option<F64Bits>,
    },
    /// Cumulative trapezoid integral over `[start, end]`.
    CumulativeIntegral {
        /// First model time.
        start: Option<F64Bits>,
        /// Last model time.
        end: Option<F64Bits>,
    },
    /// summer2's midpoint convention for flows.
    Midpoint,
    /// One integral per save interval.
    IntegrateIntervals(IntegrateRule),
    /// The integral over the whole axis (time-free result).
    Integrate(IntegrateRule),
    /// Linear interpolation at times.
    AtTimes(Arc<[F64Bits]>),
    /// The value at the nearest save time (time-free result).
    At(F64Bits),
    /// Exact `integrate_intervals(rule)` over a cumulative input, telescoped over `window` panels:
    /// row m reads C at panel ends; NaN where fewer than `min_periods` panels exist.
    IntervalIncrements {
        /// Quadrature rule.
        rule: IntegrateRule,
        /// Panels per row.
        window: usize,
        /// Panels needed before a row is not NaN.
        min_periods: usize,
    },
    /// Exact `integrate(rule)`: C(last) - C(first), time-free.
    TotalIncrement(IntegrateRule),
    /// Exact `cumulative_integral(start, end)`: C(t_k) - C(t_i0) on [i0, i1], zero elsewhere.
    CumulativeIncrement {
        /// First model time.
        start: Option<F64Bits>,
        /// Last model time.
        end: Option<F64Bits>,
    },
    /// The observation path's form (section 3.5): one row per `IncRow`.
    IncrementsAt(Arc<[IncRow]>),
}

impl PostOpKind {
    /// The method name summer4 uses in its error messages.
    pub fn method(&self) -> &'static str {
        match self {
            PostOpKind::Select(_) => "select",
            PostOpKind::SumBy { .. } => "sum_by",
            PostOpKind::Total => "total",
            PostOpKind::Rolling { .. } => "rolling",
            PostOpKind::CumSum { .. } => "cumsum",
            PostOpKind::CumulativeIntegral { .. } => "cumulative_integral",
            PostOpKind::Midpoint => "midpoint",
            PostOpKind::IntegrateIntervals(_) => "integrate_intervals",
            PostOpKind::Integrate(_) => "integrate",
            PostOpKind::AtTimes(_) => "at_times",
            PostOpKind::At(_) => "at",
            PostOpKind::IntervalIncrements { .. } => "integrate_intervals",
            PostOpKind::TotalIncrement(_) => "integrate",
            PostOpKind::CumulativeIncrement { .. } => "cumulative_integral",
            PostOpKind::IncrementsAt(_) => "increments_at",
        }
    }
}

/// Something naming a property: a `&str`, a `String` or a [`Property`] (by reference).
pub trait PropName {
    /// The property's name.
    fn prop_name(&self) -> Arc<str>;
}
impl PropName for &str {
    fn prop_name(&self) -> Arc<str> {
        Arc::from(*self)
    }
}
impl PropName for String {
    fn prop_name(&self) -> Arc<str> {
        Arc::from(self.as_str())
    }
}
impl PropName for &Property {
    fn prop_name(&self) -> Arc<str> {
        self.name_arc().clone()
    }
}
impl PropName for Property {
    fn prop_name(&self) -> Arc<str> {
        self.name_arc().clone()
    }
}
