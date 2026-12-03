//! Condition tree data. **Stub from card E1**: only what `Node::Where` needs to compile. Card E2
//! adds `SoftCond`, `hard::Cond`, `where_`, ramps and the operators
//! (`docs/specs/conditions-and-hermite.md`).

use std::sync::Arc;

use crate::node::NodeRef;

/// Comparison operators of hard conditions (no float equality).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CmpOp {
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
}

/// A hard condition tree over expression leaves.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum CondNode {
    /// `lhs op rhs`.
    Cmp {
        /// Operator.
        op: CmpOp,
        /// Left side.
        lhs: NodeRef,
        /// Right side.
        rhs: NodeRef,
    },
    /// Both.
    And(Arc<CondNode>, Arc<CondNode>),
    /// Either.
    Or(Arc<CondNode>, Arc<CondNode>),
    /// Negation.
    Not(Arc<CondNode>),
}

impl CondNode {
    /// The expression leaves, left to right.
    pub fn leaves<'a>(&'a self, out: &mut Vec<&'a NodeRef>) {
        match self {
            CondNode::Cmp { lhs, rhs, .. } => {
                out.push(lhs);
                out.push(rhs);
            }
            CondNode::And(a, b) | CondNode::Or(a, b) => {
                a.leaves(out);
                b.leaves(out);
            }
            CondNode::Not(a) => a.leaves(out),
        }
    }
}
