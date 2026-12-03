//! Closed op sets (break B2) and summer4's free functions over expressions.
//!
//! Loader names follow `summer4/flows/algebra.py`: canonical strings plus NumPy aliases.
//! summer4 accepts any `jnp` ufunc; the set here is every op used in summer4's source, docs,
//! tests and benchmarks (grep, 2026-12-03). More are added on demand.

use crate::error::ExprError;
use crate::expr::{Expr, Operand};
use crate::node::Node;
use crate::stage::{Join, Stage};

/// Pointwise unary ops.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum UnaryOp {
    /// `-x`
    Neg,
    /// `exp(x)`
    Exp,
    /// natural log
    Log,
    /// `|x|`
    Abs,
    /// `tanh(x)`
    Tanh,
    /// square root
    Sqrt,
    /// round toward minus infinity (zero derivative)
    Floor,
    /// `sin(x)`
    Sin,
    /// `cos(x)`
    Cos,
}

/// Pointwise binary ops.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BinaryOp {
    /// `a + b`
    Add,
    /// `a - b`
    Sub,
    /// `a * b`
    Mul,
    /// `a / b`
    Div,
    /// `a ** b`
    Pow,
    /// NaN-propagating maximum
    Maximum,
    /// NaN-propagating minimum
    Minimum,
}

/// A unary or binary op, as named by the loader.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Op {
    /// A unary op.
    Unary(UnaryOp),
    /// A binary op.
    Binary(BinaryOp),
}

/// Ops summer4 refuses as rates (`algebra.py` `DENY_OPS`), sorted as summer4 prints them.
pub const DENY_OPS: &[&str] = &[
    "equal",
    "greater",
    "greater_equal",
    "isfinite",
    "isinf",
    "isnan",
    "less",
    "less_equal",
    "logical_and",
    "logical_not",
    "logical_or",
    "matmul",
    "not_equal",
    "signbit",
];

impl UnaryOp {
    /// summer4's canonical op string.
    pub fn name(self) -> &'static str {
        match self {
            UnaryOp::Neg => "neg",
            UnaryOp::Exp => "exp",
            UnaryOp::Log => "log",
            UnaryOp::Abs => "abs",
            UnaryOp::Tanh => "tanh",
            UnaryOp::Sqrt => "sqrt",
            UnaryOp::Floor => "floor",
            UnaryOp::Sin => "sin",
            UnaryOp::Cos => "cos",
        }
    }
}

impl BinaryOp {
    /// summer4's canonical op string.
    pub fn name(self) -> &'static str {
        match self {
            BinaryOp::Add => "add",
            BinaryOp::Sub => "sub",
            BinaryOp::Mul => "mul",
            BinaryOp::Div => "div",
            BinaryOp::Pow => "pow",
            BinaryOp::Maximum => "maximum",
            BinaryOp::Minimum => "minimum",
        }
    }
}

impl Op {
    /// Resolve a loader name (canonical string or NumPy alias).
    ///
    /// Names in [`DENY_OPS`] give [`ExprError::DeniedOp`]; anything else unknown gives
    /// [`ExprError::UnknownOp`].
    pub fn from_name(name: &str) -> Result<Op, ExprError> {
        use BinaryOp as B;
        use UnaryOp as U;
        Ok(match name {
            "neg" | "negative" => Op::Unary(U::Neg),
            "exp" => Op::Unary(U::Exp),
            "log" => Op::Unary(U::Log),
            "abs" | "absolute" | "fabs" => Op::Unary(U::Abs),
            "tanh" => Op::Unary(U::Tanh),
            "sqrt" => Op::Unary(U::Sqrt),
            "floor" => Op::Unary(U::Floor),
            "sin" => Op::Unary(U::Sin),
            "cos" => Op::Unary(U::Cos),
            "add" => Op::Binary(B::Add),
            "sub" | "subtract" => Op::Binary(B::Sub),
            "mul" | "multiply" => Op::Binary(B::Mul),
            "div" | "divide" | "true_divide" => Op::Binary(B::Div),
            "pow" | "power" | "float_power" => Op::Binary(B::Pow),
            "maximum" => Op::Binary(B::Maximum),
            "minimum" => Op::Binary(B::Minimum),
            n if DENY_OPS.contains(&n) => return Err(ExprError::DeniedOp { name: n.into() }),
            n => return Err(ExprError::UnknownOp { name: n.into() }),
        })
    }
}

/// `exp(x)` (`rates.py:994`).
pub fn exp<S: Stage>(x: Expr<S>) -> Expr<S> {
    x.exp()
}

/// Natural log (`rates.py`).
pub fn log<S: Stage>(x: Expr<S>) -> Expr<S> {
    x.ln()
}

/// `tanh(x)`.
pub fn tanh<S: Stage>(x: Expr<S>) -> Expr<S> {
    x.tanh()
}

/// Square root.
pub fn sqrt<S: Stage>(x: Expr<S>) -> Expr<S> {
    x.sqrt()
}

/// Round toward minus infinity (derivative zero).
pub fn floor<S: Stage>(x: Expr<S>) -> Expr<S> {
    x.floor()
}

/// Pointwise maximum.
pub fn maximum<A, B>(a: A, b: B) -> Expr<<A::Stage as Join<B::Stage>>::Out>
where
    A: Operand,
    B: Operand,
    A::Stage: Join<B::Stage>,
{
    Expr::from_parts(Node::Binary {
        op: BinaryOp::Maximum,
        lhs: a.into_node(),
        rhs: b.into_node(),
    })
}

/// Pointwise minimum.
pub fn minimum<A, B>(a: A, b: B) -> Expr<<A::Stage as Join<B::Stage>>::Out>
where
    A: Operand,
    B: Operand,
    A::Stage: Join<B::Stage>,
{
    Expr::from_parts(Node::Binary {
        op: BinaryOp::Minimum,
        lhs: a.into_node(),
        rhs: b.into_node(),
    })
}

/// `clip(x, lo, hi)` = `minimum(maximum(x, lo), hi)` (`rates.py:1033`).
///
/// Both bounds `None` is [`ExprError::ClipNoBounds`] (give the types by turbofish).
#[allow(clippy::type_complexity)]
pub fn clip<X, L, H>(
    x: X,
    lo: Option<L>,
    hi: Option<H>,
) -> Result<Expr<<<X::Stage as Join<L::Stage>>::Out as Join<H::Stage>>::Out>, ExprError>
where
    X: Operand,
    L: Operand,
    H: Operand,
    X::Stage: Join<L::Stage>,
    <X::Stage as Join<L::Stage>>::Out: Join<H::Stage>,
{
    if lo.is_none() && hi.is_none() {
        return Err(ExprError::ClipNoBounds);
    }
    let mut node = x.into_node();
    if let Some(lo) = lo {
        node = Node::Binary {
            op: BinaryOp::Maximum,
            lhs: node,
            rhs: lo.into_node(),
        }
        .into();
    }
    if let Some(hi) = hi {
        node = Node::Binary {
            op: BinaryOp::Minimum,
            lhs: node,
            rhs: hi.into_node(),
        }
        .into();
    }
    Ok(Expr::from_parts_ref(node))
}
