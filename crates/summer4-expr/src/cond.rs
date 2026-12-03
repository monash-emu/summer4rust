//! Conditions (`docs/specs/conditions-and-hermite.md` §2, decision 0004).
//!
//! * [`SoftCond`] is the default: a weight in `[0, 1]` built from smooth ramps. `x.gt(at, width)`
//!   and `x.lt(at, width)` build it.
//! * [`hard::Cond`] is explicit: comparisons live in the [`hard`] module, so nothing hard is ever
//!   written by accident. There is no operator overload (`<`, `>`) for either kind.
//! * [`where_`] blends with a soft condition and selects with a hard one.
//! * [`ramp`], [`staircase`] and [`window`] are plain compositions of existing expression nodes;
//!   they add no tape instruction.
//!
//! A soft condition is not an `Expr`, so it cannot be added to a rate by accident:
//!
//! ```compile_fail
//! use summer4_expr::{param, time};
//! let c = time().gt(param("t0"), param("w"));
//! let _ = c + 1.0;
//! ```
//!
//! Hard and soft conditions do not combine implicitly (use [`hard::Cond::as_weight`]):
//!
//! ```compile_fail
//! use summer4_expr::{hard, param, time};
//! let h = hard::gt(time(), param("t0"));
//! let s = time().gt(param("t1"), param("w"));
//! let _ = h & s;
//! ```
//!
//! `Expr` has no ordering, and hard conditions have no equality:
//!
//! ```compile_fail
//! use summer4_expr::{param, time};
//! let _ = time() < param("t0");
//! ```
//!
//! ```compile_fail
//! use summer4_expr::{hard, param, time};
//! let a = hard::gt(time(), param("t0"));
//! let b = hard::gt(time(), param("t0"));
//! let _ = a == b;
//! ```

use std::fmt;
use std::marker::PhantomData;
use std::ops::{BitAnd, BitOr, Not};
use std::sync::Arc;

use crate::error::ExprError;
use crate::expr::{Expr, Operand};
use crate::node::{Node, NodeRef};
use crate::ops::BinaryOp;
use crate::stage::{Join, Run, Stage};

pub use hard::CmpOp;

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

// ---- node-building helpers

fn k(x: f64) -> NodeRef {
    Arc::new(Node::Const(x))
}

fn bin(op: BinaryOp, lhs: NodeRef, rhs: NodeRef) -> NodeRef {
    Arc::new(Node::Binary { op, lhs, rhs })
}

fn add(a: NodeRef, b: NodeRef) -> NodeRef {
    bin(BinaryOp::Add, a, b)
}
fn sub(a: NodeRef, b: NodeRef) -> NodeRef {
    bin(BinaryOp::Sub, a, b)
}
fn mul(a: NodeRef, b: NodeRef) -> NodeRef {
    bin(BinaryOp::Mul, a, b)
}

// ---- ramps

/// The order of a smooth ramp: the Hermite smoothstep polynomial it uses.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RampOrder {
    /// Smoothstep `u²(3 − 2u)`: continuous first derivative.
    One,
    /// Smootherstep `u³(10 − 15u + 6u²)`: continuous first and second derivatives (the default of
    /// `gt` and `lt`).
    Two,
}

/// Ramp node in the reference's operation order (`smooth.py`):
/// `z = (arg − at)/width + 0.5`, `u = min(max(z, 0), 1)`, then the polynomial.
fn ramp_node(arg: NodeRef, at: NodeRef, width: NodeRef, order: RampOrder) -> NodeRef {
    let z = add(bin(BinaryOp::Div, sub(arg, at), width), k(0.5));
    let u = bin(BinaryOp::Minimum, bin(BinaryOp::Maximum, z, k(0.0)), k(1.0));
    match order {
        RampOrder::One => mul(mul(u.clone(), u.clone()), sub(k(3.0), mul(k(2.0), u))),
        RampOrder::Two => {
            let u3 = mul(mul(u.clone(), u.clone()), u.clone());
            let poly = add(
                sub(k(10.0), mul(k(15.0), u.clone())),
                mul(mul(k(6.0), u.clone()), u),
            );
            mul(u3, poly)
        }
    }
}

/// A smooth step from 0 to 1 across `[at − width/2, at + width/2]`.
///
/// Built from existing elementwise nodes in the reference's operation order. The result is exactly
/// 0 below the band, 1 above it and 0.5 at `at`. `width` is a run-stage expression (or `f64`), so
/// it can be calibrated.
pub fn ramp<X, A, W>(
    arg: X,
    at: A,
    width: W,
    order: RampOrder,
) -> Expr<<X::Stage as Join<A::Stage>>::Out>
where
    X: Operand,
    A: Operand,
    W: Operand<Stage = Run>,
    X::Stage: Join<A::Stage>,
{
    Expr::from_parts_ref(ramp_node(
        arg.into_node(),
        at.into_node(),
        width.into_node(),
        order,
    ))
}

/// A smooth staircase: `levels[0] + Σ_i (levels[i+1] − levels[i]) · ramp(arg, times[i], width)`,
/// summed with `i` ascending. `times` may be in any order.
///
/// Errors with [`ExprError::StaircaseLengths`] unless `times` is non-empty and
/// `levels.len() == times.len() + 1`.
pub fn staircase<A, K, W>(
    arg: A,
    times: Vec<Expr<K>>,
    levels: Vec<Expr<K>>,
    width: W,
    order: RampOrder,
) -> Result<Expr<<A::Stage as Join<K>>::Out>, ExprError>
where
    A: Operand,
    K: Stage,
    W: Operand<Stage = Run>,
    A::Stage: Join<K>,
{
    if times.is_empty() || levels.len() != times.len() + 1 {
        return Err(ExprError::StaircaseLengths {
            times: times.len(),
            levels: levels.len(),
        });
    }
    let arg = arg.into_node();
    let width = width.into_node();
    let mut sum: Option<NodeRef> = None;
    for (i, t) in times.into_iter().enumerate() {
        let r = ramp_node(arg.clone(), t.into_node(), width.clone(), order);
        let step = sub(levels[i + 1].node().clone(), levels[i].node().clone());
        let term = mul(step, r);
        sum = Some(match sum {
            None => term,
            Some(s) => add(s, term),
        });
    }
    let total = add(levels[0].node().clone(), sum.expect("times is non-empty"));
    Ok(Expr::from_parts_ref(total))
}

#[allow(clippy::type_complexity)]
/// A smooth window: `ramp(arg, start, w) · (1 − ramp(arg, end, w))`.
///
/// The same expression tree as `arg.gt(start, w) & arg.lt(end, w)` when `order` is `Two`.
pub fn window<A, S, E, W>(
    arg: A,
    start: S,
    end: E,
    width: W,
    order: RampOrder,
) -> Expr<<<A::Stage as Join<S::Stage>>::Out as Join<E::Stage>>::Out>
where
    A: Operand,
    S: Operand,
    E: Operand,
    W: Operand<Stage = Run>,
    A::Stage: Join<S::Stage>,
    <A::Stage as Join<S::Stage>>::Out: Join<E::Stage>,
{
    let arg = arg.into_node();
    let width = width.into_node();
    let up = ramp_node(arg.clone(), start.into_node(), width.clone(), order);
    let down = ramp_node(arg, end.into_node(), width, order);
    Expr::from_parts_ref(mul(up, sub(k(1.0), down)))
}

// ---- soft conditions

/// A weight in `[0, 1]` built from ramps. Not an `Expr`: it cannot be added to a rate by accident.
/// Use [`SoftCond::weight`] for the explicit escape to arithmetic.
#[derive(Clone)]
pub struct SoftCond<S: Stage> {
    weight: NodeRef,
    _s: PhantomData<S>,
}

impl<S: Stage> fmt::Debug for SoftCond<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SoftCond<{:?}>({})", S::KIND, self.weight.py_repr())
    }
}

impl<S: Stage> SoftCond<S> {
    fn new(weight: NodeRef) -> Self {
        SoftCond {
            weight,
            _s: PhantomData,
        }
    }

    /// The weight as an expression (explicit escape to arithmetic).
    pub fn weight(&self) -> Expr<S> {
        Expr::from_parts_ref(self.weight.clone())
    }
}

impl<S: Stage> Expr<S> {
    /// Smooth `self > at`: `ramp(self, at, width, Two)`. `width` is a run-stage expression or
    /// `f64`; there is no default width.
    pub fn gt<E, W>(&self, at: E, width: W) -> SoftCond<<S as Join<E::Stage>>::Out>
    where
        E: Operand,
        W: Operand<Stage = Run>,
        S: Join<E::Stage>,
    {
        self.gt_order(at, width, RampOrder::Two)
    }

    /// Smooth `self < at`: `1 − ramp(self, at, width, Two)`.
    pub fn lt<E, W>(&self, at: E, width: W) -> SoftCond<<S as Join<E::Stage>>::Out>
    where
        E: Operand,
        W: Operand<Stage = Run>,
        S: Join<E::Stage>,
    {
        self.lt_order(at, width, RampOrder::Two)
    }

    /// [`Expr::gt`] with an explicit ramp order.
    pub fn gt_order<E, W>(
        &self,
        at: E,
        width: W,
        order: RampOrder,
    ) -> SoftCond<<S as Join<E::Stage>>::Out>
    where
        E: Operand,
        W: Operand<Stage = Run>,
        S: Join<E::Stage>,
    {
        SoftCond::new(ramp_node(
            self.node().clone(),
            at.into_node(),
            width.into_node(),
            order,
        ))
    }

    /// [`Expr::lt`] with an explicit ramp order.
    pub fn lt_order<E, W>(
        &self,
        at: E,
        width: W,
        order: RampOrder,
    ) -> SoftCond<<S as Join<E::Stage>>::Out>
    where
        E: Operand,
        W: Operand<Stage = Run>,
        S: Join<E::Stage>,
    {
        SoftCond::new(sub(
            k(1.0),
            ramp_node(
                self.node().clone(),
                at.into_node(),
                width.into_node(),
                order,
            ),
        ))
    }
}

/// Free-function form of [`Expr::gt`] (smooth).
pub fn gt<X, E, W>(x: X, at: E, width: W) -> SoftCond<<X::Stage as Join<E::Stage>>::Out>
where
    X: Operand,
    E: Operand,
    W: Operand<Stage = Run>,
    X::Stage: Join<E::Stage>,
{
    SoftCond::new(ramp_node(
        x.into_node(),
        at.into_node(),
        width.into_node(),
        RampOrder::Two,
    ))
}

/// Free-function form of [`Expr::lt`] (smooth).
pub fn lt<X, E, W>(x: X, at: E, width: W) -> SoftCond<<X::Stage as Join<E::Stage>>::Out>
where
    X: Operand,
    E: Operand,
    W: Operand<Stage = Run>,
    X::Stage: Join<E::Stage>,
{
    SoftCond::new(sub(
        k(1.0),
        ramp_node(
            x.into_node(),
            at.into_node(),
            width.into_node(),
            RampOrder::Two,
        ),
    ))
}

/// `w1 · w2`.
impl<A: Join<B>, B: Stage> BitAnd<SoftCond<B>> for SoftCond<A> {
    type Output = SoftCond<<A as Join<B>>::Out>;
    fn bitand(self, rhs: SoftCond<B>) -> Self::Output {
        SoftCond::new(mul(self.weight, rhs.weight))
    }
}

/// `(w1 + w2) − w1·w2`.
impl<A: Join<B>, B: Stage> BitOr<SoftCond<B>> for SoftCond<A> {
    type Output = SoftCond<<A as Join<B>>::Out>;
    fn bitor(self, rhs: SoftCond<B>) -> Self::Output {
        let both = mul(self.weight.clone(), rhs.weight.clone());
        SoftCond::new(sub(add(self.weight, rhs.weight), both))
    }
}

/// `1 − w`.
impl<S: Stage> Not for SoftCond<S> {
    type Output = SoftCond<S>;
    fn not(self) -> SoftCond<S> {
        SoftCond::new(sub(k(1.0), self.weight))
    }
}

// ---- hard conditions

/// Hard conditions: explicit, with no operator overloads. Import this module by name
/// (`hard::gt(t, at)`).
pub mod hard {
    use super::*;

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

    /// A hard (0/1) condition. A separate type from [`Expr`]: it has no arithmetic, ordering or
    /// equality. A NaN in a comparison is false.
    #[derive(Clone)]
    pub struct Cond<S: Stage> {
        node: Arc<CondNode>,
        _s: PhantomData<S>,
    }

    impl<S: Stage> fmt::Debug for Cond<S> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "Cond<{:?}>({:?})", S::KIND, self.node)
        }
    }

    impl<S: Stage> Cond<S> {
        pub(super) fn new(node: CondNode) -> Self {
            Cond {
                node: Arc::new(node),
                _s: PhantomData,
            }
        }

        /// The condition tree.
        pub fn node(&self) -> &Arc<CondNode> {
            &self.node
        }

        /// The exact 0/1 weight `where_(self, 1.0, 0.0)`, which can be multiplied with a soft
        /// weight (`soft.weight() * hard.as_weight()`). The only way hard and soft combine.
        pub fn as_weight(&self) -> Expr<S> {
            Expr::from_parts(Node::Where {
                cond: self.node.clone(),
                then: k(1.0),
                else_: k(0.0),
            })
        }
    }

    fn cmp<A: Operand, B: Operand>(op: CmpOp, a: A, b: B) -> Cond<<A::Stage as Join<B::Stage>>::Out>
    where
        A::Stage: Join<B::Stage>,
    {
        Cond::new(CondNode::Cmp {
            op,
            lhs: a.into_node(),
            rhs: b.into_node(),
        })
    }

    /// `a > b`.
    pub fn gt<A: Operand, B: Operand>(a: A, b: B) -> Cond<<A::Stage as Join<B::Stage>>::Out>
    where
        A::Stage: Join<B::Stage>,
    {
        cmp(CmpOp::Gt, a, b)
    }
    /// `a >= b`.
    pub fn ge<A: Operand, B: Operand>(a: A, b: B) -> Cond<<A::Stage as Join<B::Stage>>::Out>
    where
        A::Stage: Join<B::Stage>,
    {
        cmp(CmpOp::Ge, a, b)
    }
    /// `a < b`.
    pub fn lt<A: Operand, B: Operand>(a: A, b: B) -> Cond<<A::Stage as Join<B::Stage>>::Out>
    where
        A::Stage: Join<B::Stage>,
    {
        cmp(CmpOp::Lt, a, b)
    }
    /// `a <= b`.
    pub fn le<A: Operand, B: Operand>(a: A, b: B) -> Cond<<A::Stage as Join<B::Stage>>::Out>
    where
        A::Stage: Join<B::Stage>,
    {
        cmp(CmpOp::Le, a, b)
    }

    impl<A: Join<B>, B: Stage> BitAnd<Cond<B>> for Cond<A> {
        type Output = Cond<<A as Join<B>>::Out>;
        fn bitand(self, rhs: Cond<B>) -> Self::Output {
            Cond::new(CondNode::And(self.node, rhs.node))
        }
    }
    impl<A: Join<B>, B: Stage> BitOr<Cond<B>> for Cond<A> {
        type Output = Cond<<A as Join<B>>::Out>;
        fn bitor(self, rhs: Cond<B>) -> Self::Output {
            Cond::new(CondNode::Or(self.node, rhs.node))
        }
    }
    impl<S: Stage> Not for Cond<S> {
        type Output = Cond<S>;
        fn not(self) -> Cond<S> {
            Cond::new(CondNode::Not(self.node))
        }
    }

    pub use super::where_;
}

// ---- where_

mod sealed {
    pub trait Sealed {}
}

/// A condition usable in [`where_`]: [`SoftCond`] (blend) or [`hard::Cond`] (select). Sealed.
pub trait Condition: sealed::Sealed {
    /// The condition's stage.
    type Stage: Stage;
    #[doc(hidden)]
    fn select(self, then: NodeRef, else_: NodeRef) -> NodeRef;
}

impl<S: Stage> sealed::Sealed for SoftCond<S> {}
impl<S: Stage> sealed::Sealed for hard::Cond<S> {}

impl<S: Stage> Condition for SoftCond<S> {
    type Stage = S;
    /// `w·a + (1 − w)·b`, as `Add(Mul(w, a), Mul(Sub(1, w), b))`.
    fn select(self, then: NodeRef, else_: NodeRef) -> NodeRef {
        let w = self.weight;
        add(mul(w.clone(), then), mul(sub(k(1.0), w), else_))
    }
}

impl<S: Stage> Condition for hard::Cond<S> {
    type Stage = S;
    fn select(self, then: NodeRef, else_: NodeRef) -> NodeRef {
        Arc::new(Node::Where {
            cond: self.node().clone(),
            then,
            else_,
        })
    }
}

/// Stage of `where_(c, a, b)`: `C ⊔ (A ⊔ B)`.
pub type Join3<C, A, B> = <C as Join<<A as Join<B>>::Out>>::Out;

/// `where_(cond, a, b)`: a soft condition blends (`w·a + (1 − w)·b`); a hard condition selects,
/// sending the cotangent to the branch taken and none to the condition.
///
/// A non-finite branch leaks through a zero soft weight (`0·inf = NaN`), unlike a hard select.
pub fn where_<C, A, B>(c: C, a: A, b: B) -> Expr<Join3<C::Stage, A::Stage, B::Stage>>
where
    C: Condition,
    A: Operand,
    B: Operand,
    A::Stage: Join<B::Stage>,
    C::Stage: Join<<A::Stage as Join<B::Stage>>::Out>,
{
    Expr::from_parts_ref(c.select(a.into_node(), b.into_node()))
}
