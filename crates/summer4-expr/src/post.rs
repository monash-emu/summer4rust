//! Post-stage data types used by nodes (spec §2.9, §7). `PostOpKind` is an outline: the full
//! output spec is Phase 3 and may extend it.

use std::sync::Arc;

use smallvec::SmallVec;
use summer4_taxonomy::{EdgeSelector, Property, Selector, Side};

use crate::node::{F64Bits, NodeRef};

/// What a `Saved` node reads from the solution.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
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

/// Post-stage operations (summer4 plan step 38 names, `results/output.py` semantics).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum PostOpKind {
    /// Gather compartments matching a selector.
    Select(Selector),
    /// Segment sum over properties, optionally on one side of edges.
    SumBy {
        /// Property names kept.
        props: Box<[Arc<str>]>,
        /// Edge side, for flow quantities.
        side: Option<Side>,
    },
    /// Sum over the last axis.
    Total,
    /// Rolling window.
    Rolling {
        /// Window length.
        window: usize,
        /// Aggregation.
        how: RollingHow,
        /// Centre the window.
        center: bool,
        /// Minimum observations (NaN below).
        min_periods: usize,
    },
    /// Cumulative sum over `[i0, i1)`.
    CumSum {
        /// First index.
        i0: usize,
        /// End index.
        i1: usize,
    },
    /// Cumulative trapezoid integral over `[i0, i1)`.
    CumulativeIntegral {
        /// First index.
        i0: usize,
        /// End index.
        i1: usize,
    },
    /// Midpoint values.
    Midpoint,
    /// Integrate between interval ends.
    IntegrateIntervals(IntegrateRule),
    /// Integrate over `[i0, i1)`.
    Integrate {
        /// Rule.
        rule: IntegrateRule,
        /// First index.
        i0: usize,
        /// End index.
        i1: usize,
    },
    /// Linear interpolation at times.
    AtTimes(Arc<[F64Bits]>),
    /// Value at one time.
    At(F64Bits),
}
