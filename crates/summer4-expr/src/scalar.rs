//! The [`Scalar`] trait: the number type a tape is evaluated in (`f64`, or a dual number).

use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub};

use crate::registry::DynFn;

/// A number type for forward evaluation. All non-arithmetic ops go through
/// [`crate::kernels`] and `chain*`; `+ - * /` use the type's operators.
pub trait Scalar:
    Copy
    + Debug
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + MulAssign
{
    /// A constant with zero tangent.
    fn cst(x: f64) -> Self;
    /// The primal value (for control flow and masks).
    fn re(self) -> f64;
    /// Value `f`, tangent `dfdx · ẋ`.
    fn chain1(self, f: f64, dfdx: f64) -> Self;
    /// Value `f`, tangent `dfa · ȧ + dfb · ḃ`.
    fn chain2(a: Self, b: Self, f: f64, dfa: f64, dfb: f64) -> Self;
    /// Value `f`, tangent `Σ dfs[i] · ẋs[i]` (registry functions).
    fn chain_n(xs: &[Self], f: f64, dfs: &[f64]) -> Self;
    /// Evaluate a registry function in this number type (static dispatch to
    /// `DynFn::eval_f64` / `DynFn::eval_dual`). Added by card T1 so a generic tape interpreter
    /// can call registry functions without allocating.
    fn call_dyn(f: &dyn DynFn, args: &[&[Self]], out: &mut [&mut [Self]]);
}

impl Scalar for f64 {
    fn cst(x: f64) -> Self {
        x
    }
    fn re(self) -> f64 {
        self
    }
    fn chain1(self, f: f64, _dfdx: f64) -> Self {
        f
    }
    fn chain2(_a: Self, _b: Self, f: f64, _dfa: f64, _dfb: f64) -> Self {
        f
    }
    fn chain_n(_xs: &[Self], f: f64, _dfs: &[f64]) -> Self {
        f
    }
    fn call_dyn(f: &dyn DynFn, args: &[&[Self]], out: &mut [&mut [Self]]) {
        f.eval_f64(args, out);
    }
}

#[cfg(feature = "dual")]
pub use num_dual::Dual64;

#[cfg(feature = "dual")]
impl Scalar for Dual64 {
    fn cst(x: f64) -> Self {
        Dual64::from_re(x)
    }
    fn re(self) -> f64 {
        self.re
    }
    fn chain1(self, f: f64, dfdx: f64) -> Self {
        Dual64::new(f, dfdx * self.eps)
    }
    fn chain2(a: Self, b: Self, f: f64, dfa: f64, dfb: f64) -> Self {
        Dual64::new(f, dfa * a.eps + dfb * b.eps)
    }
    fn chain_n(xs: &[Self], f: f64, dfs: &[f64]) -> Self {
        let mut eps = 0.0;
        for (x, d) in xs.iter().zip(dfs) {
            eps += d * x.eps;
        }
        Dual64::new(f, eps)
    }
    fn call_dyn(f: &dyn DynFn, args: &[&[Self]], out: &mut [&mut [Self]]) {
        f.eval_dual(args, out);
    }
}
