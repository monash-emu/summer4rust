//! Op kernels: value and partials in one place, shared by the forward interpreter (through
//! [`Scalar::chain1`]/[`Scalar::chain2`]) and the reverse sweep, so the two modes cannot
//! disagree. Partials reproduce JAX's JVP rules, ties and zeros included (spec §2.3).

use crate::ops::{BinaryOp, UnaryOp};
use crate::scalar::Scalar;

fn sign(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Value and derivative of a unary op at `x`.
#[inline]
pub fn unary(op: UnaryOp, x: f64) -> (f64, f64) {
    match op {
        UnaryOp::Neg => (-x, -1.0),
        UnaryOp::Exp => {
            let f = x.exp();
            (f, f)
        }
        UnaryOp::Log => (x.ln(), 1.0 / x),
        UnaryOp::Abs => (x.abs(), sign(x)),
        UnaryOp::Tanh => {
            let f = x.tanh();
            (f, 1.0 - f * f)
        }
        UnaryOp::Sqrt => {
            let f = x.sqrt();
            (f, 0.5 / f)
        }
        UnaryOp::Floor => (x.floor(), 0.0),
        UnaryOp::Sin => (x.sin(), x.cos()),
        UnaryOp::Cos => (x.cos(), -x.sin()),
    }
}

/// JAX `_balanced_eq(x, z, y)`: the share of the cotangent a max/min operand receives.
fn balanced(x: f64, z: f64, y: f64) -> f64 {
    if x == z {
        if y == z { 0.5 } else { 1.0 }
    } else {
        0.0
    }
}

/// Value and partials `(f, ∂f/∂a, ∂f/∂b)` of a binary op.
#[inline]
pub fn binary(op: BinaryOp, a: f64, b: f64) -> (f64, f64, f64) {
    match op {
        BinaryOp::Add => (a + b, 1.0, 1.0),
        BinaryOp::Sub => (a - b, 1.0, -1.0),
        BinaryOp::Mul => (a * b, b, a),
        BinaryOp::Div => (a / b, 1.0 / b, -a / (b * b)),
        BinaryOp::Pow => {
            let f = a.powf(b);
            let da = if b == 0.0 { 0.0 } else { b * a.powf(b - 1.0) };
            let db = if a == 0.0 { 0.0 } else { a.ln() * f };
            (f, da, db)
        }
        BinaryOp::Maximum => {
            // Not `f64::max`, which drops a NaN operand.
            let f = if a.is_nan() || b.is_nan() {
                f64::NAN
            } else if a > b {
                a
            } else {
                b
            };
            (f, balanced(a, f, b), balanced(b, f, a))
        }
        BinaryOp::Minimum => {
            let f = if a.is_nan() || b.is_nan() {
                f64::NAN
            } else if a < b {
                a
            } else {
                b
            };
            (f, balanced(a, f, b), balanced(b, f, a))
        }
    }
}

/// Apply a unary op to a [`Scalar`] (value and tangent).
#[inline]
pub fn apply_unary<S: Scalar>(op: UnaryOp, x: S) -> S {
    match op {
        UnaryOp::Neg => -x,
        _ => {
            let (f, d) = unary(op, x.re());
            x.chain1(f, d)
        }
    }
}

/// Apply a binary op to [`Scalar`]s. `+ - *` use the type's operators; `/` and the rest go
/// through [`binary`] and [`Scalar::chain2`], because num-dual's `Div` computes the primal as
/// `a * (1/b)`, which differs from `f64` division in the last bit (the tape needs bitwise-equal
/// primals in `f64` and `Dual64`).
#[inline]
pub fn apply_binary<S: Scalar>(op: BinaryOp, a: S, b: S) -> S {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        _ => {
            let (f, da, db) = binary(op, a.re(), b.re());
            S::chain2(a, b, f, da, db)
        }
    }
}
