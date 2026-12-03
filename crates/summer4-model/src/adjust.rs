//! Flow adjustments (`rates.py:752-840`): `Multiply`, `Overwrite` and `Transform`, with
//! summer4's precedence levels and canonical order.

use std::collections::BTreeSet;
use std::sync::Arc;

use summer4_expr::registry::FnRef;
use summer4_expr::{Expr, NodeRef, Step};
use summer4_taxonomy::{EdgeSelector, FlowWhere, Selector};

/// One adjustment of a flow's per-edge rate.
///
/// `where_` selects the edges it applies to (`None` = every edge). `precedence` overrides the
/// default level (`Overwrite` 0, `Multiply` 1, `Transform` 2).
#[derive(Clone, Debug)]
pub enum Adjustment {
    /// `new = prev * value`.
    Multiply {
        /// The multiplier.
        value: Expr<Step>,
        /// Edges it applies to.
        where_: Option<FlowWhere>,
        /// Level override.
        precedence: Option<i32>,
    },
    /// `new = value`.
    Overwrite {
        /// The replacement.
        value: Expr<Step>,
        /// Edges it applies to.
        where_: Option<FlowWhere>,
        /// Level override.
        precedence: Option<i32>,
    },
    /// `new = f(prev, args...)` with a registry function (replaces summer4's `Transform(fn)`).
    Transform {
        /// The function.
        f: FnRef,
        /// Extra arguments, aligned to the flow's edges.
        args: Vec<Expr<Step>>,
        /// Edges it applies to.
        where_: Option<FlowWhere>,
        /// Level override.
        precedence: Option<i32>,
    },
}

impl Adjustment {
    /// A `Multiply` on every edge.
    pub fn multiply(value: impl Into<Expr<Step>>) -> Self {
        Adjustment::Multiply {
            value: value.into(),
            where_: None,
            precedence: None,
        }
    }

    /// An `Overwrite` on every edge.
    pub fn overwrite(value: impl Into<Expr<Step>>) -> Self {
        Adjustment::Overwrite {
            value: value.into(),
            where_: None,
            precedence: None,
        }
    }

    /// A `Transform` on every edge.
    pub fn transform(f: FnRef, args: Vec<Expr<Step>>) -> Self {
        Adjustment::Transform {
            f,
            args,
            where_: None,
            precedence: None,
        }
    }

    /// Restrict to the edges selected by `w`.
    pub fn with_where(mut self, w: FlowWhere) -> Self {
        match &mut self {
            Adjustment::Multiply { where_, .. }
            | Adjustment::Overwrite { where_, .. }
            | Adjustment::Transform { where_, .. } => *where_ = Some(w),
        }
        self
    }

    /// Restrict by a compartment selector (polarity decided at actualize time).
    pub fn where_compartment(self, sel: Selector) -> Self {
        self.with_where(FlowWhere::Compartment(sel))
    }

    /// Restrict by an edge selector (`Source(..)` / `Dest(..)`).
    pub fn where_edges(self, sel: EdgeSelector) -> Self {
        self.with_where(FlowWhere::Edge(sel))
    }

    /// Set the precedence level.
    pub fn with_precedence(mut self, p: i32) -> Self {
        match &mut self {
            Adjustment::Multiply { precedence, .. }
            | Adjustment::Overwrite { precedence, .. }
            | Adjustment::Transform { precedence, .. } => *precedence = Some(p),
        }
        self
    }

    /// The `where` of this adjustment.
    pub fn where_of(&self) -> Option<&FlowWhere> {
        match self {
            Adjustment::Multiply { where_, .. }
            | Adjustment::Overwrite { where_, .. }
            | Adjustment::Transform { where_, .. } => where_.as_ref(),
        }
    }

    /// The explicit precedence, if any.
    pub fn precedence(&self) -> Option<i32> {
        match self {
            Adjustment::Multiply { precedence, .. }
            | Adjustment::Overwrite { precedence, .. }
            | Adjustment::Transform { precedence, .. } => *precedence,
        }
    }

    /// Evaluation level (`adjustment_level`): `precedence`, else `Overwrite` 0, `Multiply` 1,
    /// `Transform` 2.
    pub fn level(&self) -> i32 {
        self.precedence().unwrap_or(match self {
            Adjustment::Overwrite { .. } => 0,
            Adjustment::Multiply { .. } => 1,
            Adjustment::Transform { .. } => 2,
        })
    }

    /// True for `Overwrite`.
    pub fn is_overwrite(&self) -> bool {
        matches!(self, Adjustment::Overwrite { .. })
    }

    /// The expression roots of this adjustment: its value, or a transform's arguments.
    pub fn roots(&self) -> Vec<&NodeRef> {
        match self {
            Adjustment::Multiply { value, .. } | Adjustment::Overwrite { value, .. } => {
                vec![value.node()]
            }
            Adjustment::Transform { args, .. } => args.iter().map(|a| a.node()).collect(),
        }
    }

    /// Flow names this adjustment reads (`_adjust_flow_refs`).
    pub fn flow_refs(&self) -> BTreeSet<Arc<str>> {
        let mut out = BTreeSet::new();
        for r in self.roots() {
            out.extend(r.flow_refs());
        }
        out
    }
}

/// Stable sort by `(level, declaration index)` (`canonical_adjustments`).
pub fn canonical_adjustments(adjust: Vec<Adjustment>) -> Vec<Adjustment> {
    let mut idx: Vec<usize> = (0..adjust.len()).collect();
    idx.sort_by_key(|&i| (adjust[i].level(), i));
    idx.into_iter().map(|i| adjust[i].clone()).collect()
}
