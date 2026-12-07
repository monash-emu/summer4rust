//! The exact-observation rewrite (spec `docs/specs/cumulative-outputs.md` section 3.4): a
//! quadrature of a flow mass becomes increments of a hidden cumulative flow quantity.
//!
//! [`rewrite_set`] walks every output expression bottom-up and rebuilds the nodes it changes; the
//! names, order and `keep` flags of the set are untouched.

use std::collections::HashMap;
use std::sync::Arc;

use summer4_expr::post::{OutputSelector, PostOpKind, Quantity, RollingHow};
use summer4_expr::stage::{StageKind, StageMemo, stage, stage_with};
use summer4_expr::{BinaryOp, Expr, Node, NodeRef, Post};

use crate::observation::Observation;
use crate::outputset::OutputSet;

/// True when `node` is constant over the solve: parameters and other Run-stage expressions.
///
/// Only such factors may move below an increment op (linearity of `C(t_hi) - C(t_lo)`). A
/// Step-stage factor varies with time or state and must stay above the increment.
///
/// Stages are ordered `Run < Step < Post`. After [`Expr::coerce`] (which every
/// [`OutputSet::set`] applies), a Post expression does not contain Step-stage nodes: a Step
/// subtree becomes `Saved(SavedExpr)`, itself Post. The helper still requires `Run` so a Step
/// factor is never treated as time-free if one appears before coerce.
pub(crate) fn is_time_free(node: &NodeRef) -> bool {
    stage(node) == StageKind::Run
}

/// Which outputs went exact and which quadratures kept summer4's rule (empty with
/// [`Observation::Trapezoid`]).
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct ExactReport {
    /// (output name, method) of every quadrature computed exactly.
    pub exact: Vec<(Arc<str>, &'static str)>,
    /// (output name, method) of every quadrature that keeps summer4's rule (non-flow integrand).
    pub kept: Vec<(Arc<str>, &'static str)>,
}

/// A `FlowMass` leaf (always `Quantity::FlowMass`).
struct FlowBase(Quantity);

struct Rewriter<'a> {
    set: &'a OutputSet,
    memo: HashMap<*const Node, NodeRef>,
    outs: HashMap<Arc<str>, NodeRef>,
    active: Vec<Arc<str>>,
    stages: StageMemo,
    report: ExactReport,
    current: Arc<str>,
}

/// Rewrite every output of `set` (infallible). The result has `Observation::Exact` and
/// `rewritten` set; names, order and `keep` flags are those of `set`.
pub(crate) fn rewrite_set(set: &OutputSet) -> (OutputSet, ExactReport) {
    let mut rw = Rewriter {
        set,
        memo: HashMap::new(),
        outs: HashMap::new(),
        active: Vec::new(),
        stages: StageMemo::new(),
        report: ExactReport::default(),
        current: Arc::from(""),
    };
    for name in &set.order {
        rw.rewrite_named(name);
    }
    let Rewriter { outs, report, .. } = rw;
    let mut out = set.clone();
    out.observation = Observation::Exact;
    out.rewritten = true;
    for (name, node) in outs {
        let e = Expr::<Post>::from_node(node).expect("a rewritten output stays a post expression");
        out.exprs.insert(name, e);
    }
    (out, report)
}

impl Rewriter<'_> {
    fn is_post(&mut self, node: &NodeRef) -> bool {
        stage_with(node, &mut self.stages) == StageKind::Post
    }

    /// The rewritten expression of output `name` (rewriting it now if needed).
    fn rewrite_named(&mut self, name: &Arc<str>) -> Option<NodeRef> {
        if let Some(n) = self.outs.get(name) {
            return Some(n.clone());
        }
        if self.active.contains(name) {
            return None;
        }
        let expr = self.set.exprs.get(name)?.node().clone();
        self.active.push(name.clone());
        let prev = std::mem::replace(&mut self.current, name.clone());
        let out = self.rw(&expr);
        self.current = prev;
        self.active.pop();
        self.outs.insert(name.clone(), out.clone());
        Some(out)
    }

    fn rw(&mut self, node: &NodeRef) -> NodeRef {
        let key = Arc::as_ptr(node);
        if let Some(r) = self.memo.get(&key) {
            return r.clone();
        }
        let out = self.rw_uncached(node);
        self.memo.insert(key, out.clone());
        out
    }

    fn rw_uncached(&mut self, node: &NodeRef) -> NodeRef {
        if !self.is_post(node) {
            return node.clone();
        }
        match &**node {
            Node::Unary { op, arg } => {
                let a = self.rw(arg);
                if Arc::ptr_eq(&a, arg) {
                    node.clone()
                } else {
                    Arc::new(Node::Unary { op: *op, arg: a })
                }
            }
            Node::Binary { op, lhs, rhs } => {
                let (l, r) = (self.rw(lhs), self.rw(rhs));
                if Arc::ptr_eq(&l, lhs) && Arc::ptr_eq(&r, rhs) {
                    node.clone()
                } else {
                    Arc::new(Node::Binary {
                        op: *op,
                        lhs: l,
                        rhs: r,
                    })
                }
            }
            Node::PostOp { op, arg } => self.rw_post(node, op, arg),
            _ => {
                // Not rewritten (an unsupported interior node): list every quadrature beneath it
                // as kept.
                self.note_kept_below(node);
                node.clone()
            }
        }
    }

    fn note_kept_below(&mut self, node: &NodeRef) {
        if let Node::PostOp { op, .. } = &**node
            && matches!(
                op,
                PostOpKind::IntegrateIntervals(_)
                    | PostOpKind::Integrate(_)
                    | PostOpKind::CumulativeIntegral { .. }
            )
        {
            self.report.kept.push((self.current.clone(), op.method()));
        }
        for c in node.children() {
            self.note_kept_below(c);
        }
    }

    fn rebuild_post(node: &NodeRef, op: &PostOpKind, arg: &NodeRef, new_arg: NodeRef) -> NodeRef {
        if Arc::ptr_eq(&new_arg, arg) {
            node.clone()
        } else {
            Arc::new(Node::PostOp {
                op: op.clone(),
                arg: new_arg,
            })
        }
    }

    fn rw_post(&mut self, node: &NodeRef, op: &PostOpKind, arg: &NodeRef) -> NodeRef {
        match op {
            PostOpKind::IntegrateIntervals(_)
            | PostOpKind::Integrate(_)
            | PostOpKind::CumulativeIntegral { .. } => {
                let method = op.method();
                let Some((base, chain)) = self.flow_chain(arg, 0) else {
                    self.report.kept.push((self.current.clone(), method));
                    let a = self.rw(arg);
                    return Self::rebuild_post(node, op, arg, a);
                };
                self.report.exact.push((self.current.clone(), method));
                let new_op = match op {
                    PostOpKind::IntegrateIntervals(r) => PostOpKind::IntervalIncrements {
                        rule: *r,
                        window: 1,
                        min_periods: 1,
                    },
                    PostOpKind::Integrate(r) => PostOpKind::TotalIncrement(*r),
                    PostOpKind::CumulativeIntegral { start, end } => {
                        PostOpKind::CumulativeIncrement {
                            start: *start,
                            end: *end,
                        }
                    }
                    _ => unreachable!("matched above"),
                };
                Arc::new(Node::PostOp {
                    op: new_op,
                    arg: fold_leaf(base, chain),
                })
            }
            PostOpKind::Rolling {
                window,
                how: RollingHow::Sum,
                center: false,
                min_periods,
            } => {
                let a = self.rw(arg);
                let w = *window;
                if w >= 1
                    && min_periods.is_none_or(|m| (1..=w).contains(&m))
                    && let Some(t) = self.telescope(&a, w, min_periods.unwrap_or(w))
                {
                    return t;
                }
                Self::rebuild_post(node, op, arg, a)
            }
            _ => {
                let a = self.rw(arg);
                Self::rebuild_post(node, op, arg, a)
            }
        }
    }

    /// The chain of selects and sums from a `FlowMass` leaf up to `node` (through
    /// `OutputRef`s), in application order.
    fn flow_chain(&self, node: &NodeRef, depth: usize) -> Option<(FlowBase, Vec<PostOpKind>)> {
        if depth > 64 {
            return None;
        }
        match &**node {
            Node::Saved(q @ Quantity::FlowMass { .. }) => Some((FlowBase(q.clone()), Vec::new())),
            Node::OutputRef(n) => {
                let e = self.set.exprs.get(n)?;
                self.flow_chain(e.node(), depth + 1)
            }
            Node::PostOp { op, arg }
                if matches!(
                    op,
                    PostOpKind::Select(_) | PostOpKind::SumBy { .. } | PostOpKind::Total
                ) =>
            {
                let (base, mut chain) = self.flow_chain(arg, depth + 1)?;
                chain.push(op.clone());
                Some((base, chain))
            }
            _ => None,
        }
    }

    /// Rebuild a spine of time-free `*` and `/` factors over exact one-panel increments with the
    /// increments taken over `window` panels (rule E4). The factors are applied to the
    /// cumulative series before the row difference (exact by linearity), so the warm-up rows,
    /// which are NaN by design, come only from the increment op and its adjoint skips them.
    fn telescope(&mut self, node: &NodeRef, w: usize, mp: usize) -> Option<NodeRef> {
        let mut wraps = Vec::new();
        self.telescope_in(node, w, mp, &mut wraps)
    }

    /// `wraps` holds the factors met so far, outermost first: (op, factor, factor is lhs).
    fn telescope_in(
        &mut self,
        node: &NodeRef,
        w: usize,
        mp: usize,
        wraps: &mut Vec<(BinaryOp, NodeRef, bool)>,
    ) -> Option<NodeRef> {
        match &**node {
            Node::Binary { op, lhs, rhs } if matches!(op, BinaryOp::Mul | BinaryOp::Div) => {
                let lf = is_time_free(lhs);
                let rf = is_time_free(rhs);
                let (factor, inner, factor_lhs) = match op {
                    BinaryOp::Mul if rf && !lf => (rhs, lhs, false),
                    BinaryOp::Mul if lf && !rf => (lhs, rhs, true),
                    BinaryOp::Div if rf && !lf => (rhs, lhs, false),
                    _ => return None,
                };
                wraps.push((*op, factor.clone(), factor_lhs));
                let r = self.telescope_in(inner, w, mp, wraps);
                wraps.pop();
                r
            }
            Node::OutputRef(n) => {
                let e = self.rewrite_named(n)?;
                self.telescope_in(&e, w, mp, wraps)
            }
            Node::PostOp {
                op:
                    PostOpKind::IntervalIncrements {
                        rule,
                        window: 1,
                        min_periods: 1,
                    },
                arg,
            } => {
                let mut a = arg.clone();
                for (op, factor, factor_lhs) in wraps.iter().rev() {
                    let (lhs, rhs) = if *factor_lhs {
                        (factor.clone(), a)
                    } else {
                        (a, factor.clone())
                    };
                    a = Arc::new(Node::Binary { op: *op, lhs, rhs });
                }
                Some(Arc::new(Node::PostOp {
                    op: PostOpKind::IntervalIncrements {
                        rule: *rule,
                        window: w,
                        min_periods: mp,
                    },
                    arg: a,
                }))
            }
            _ => None,
        }
    }
}

/// Fold a flow chain into a `FlowCumulative` leaf (fewer states) and re-apply what remains.
fn fold_leaf(base: FlowBase, chain: Vec<PostOpKind>) -> NodeRef {
    let Quantity::FlowMass {
        flows,
        mut where_,
        group_by,
    } = base.0
    else {
        unreachable!("a flow chain starts at a FlowMass leaf");
    };
    let mut start = 0;
    if where_.is_none()
        && group_by.is_none()
        && let Some(PostOpKind::Select(OutputSelector::Edges(sel))) = chain.first()
    {
        where_ = Some(sel.clone());
        start = 1;
    }
    let mut total = false;
    if group_by.is_none() && matches!(chain.get(start), Some(PostOpKind::Total)) {
        total = true;
        start += 1;
    }
    // An ungrouped multi-flow leaf is the summed flow (what the trapezoid path computes); the
    // model accepts several cumulative flows only when summed or grouped.
    if flows.len() > 1 && group_by.is_none() {
        total = true;
    }
    let mut node: NodeRef = Arc::new(Node::Saved(Quantity::FlowCumulative {
        flows,
        where_,
        group_by,
        total,
    }));
    for op in chain.into_iter().skip(start) {
        node = Arc::new(Node::PostOp { op, arg: node });
    }
    node
}
