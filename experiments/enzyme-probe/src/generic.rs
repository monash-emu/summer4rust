//! P-c: a right-hand side generic over a `Scalar`-like trait, monomorphised to `f64`.
use crate::reuse::Case;
use crate::rng::Rng;
use std::autodiff::autodiff_reverse;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Minimal scalar abstraction (stand-in for the project's future `Scalar` trait).
pub trait Scalar:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self>
{
    /// Constant.
    fn from_f64(x: f64) -> Self;
    /// Exponential (a trait method that must resolve to `f64::exp` after monomorphisation).
    fn exp(self) -> Self;
}

impl Scalar for f64 {
    #[inline]
    fn from_f64(x: f64) -> f64 {
        x
    }
    #[inline]
    fn exp(self) -> f64 {
        f64::exp(self)
    }
}

/// State length.
pub const N: usize = 32;
/// Parameter count.
pub const NPG: usize = 4;

/// `out_i = p0 y_i (1 - y_i/p1) - p2 e^{-y_i} + p3 (y_{i+1} - y_i)` (ring coupling).
#[inline(always)]
pub fn rhs_generic<S: Scalar>(p: &[S], y: &[S], out: &mut [S]) {
    let n = y.len();
    for i in 0..n {
        let yi = y[i];
        out[i] = p[0] * yi * (S::from_f64(1.0) - yi / p[1]) - p[2] * (-yi).exp() + p[3] * (y[(i + 1) % n] - yi);
    }
}

/// The monomorphised wrapper that is differentiated (generic code inlined into it).
#[autodiff_reverse(d_rhs_mono, Duplicated, Duplicated, Duplicated)]
#[inline(never)]
pub fn rhs_mono(p: &[f64], y: &[f64], out: &mut [f64]) {
    rhs_generic::<f64>(p, y, out)
}

/// The attribute placed directly on the generic function (feature `generic-direct`).
#[cfg(feature = "generic-direct")]
#[autodiff_reverse(d_rhs_gen, Duplicated, Duplicated, Duplicated)]
#[inline(never)]
pub fn rhs_gen<S: Scalar>(p: &[S], y: &[S], out: &mut [S]) {
    rhs_generic::<S>(p, y, out)
}

/// Hand VJP (accumulates).
pub fn vjp_hand(p: &[f64], y: &[f64], ct: &[f64], ct_p: &mut [f64], ct_y: &mut [f64]) {
    let n = y.len();
    for i in 0..n {
        let yi = y[i];
        let e = (-yi).exp();
        let c = ct[i];
        ct_y[i] += c * (p[0] * (1.0 - 2.0 * yi / p[1]) + p[2] * e - p[3]);
        ct_y[(i + 1) % n] += c * p[3];
        ct_p[0] += c * yi * (1.0 - yi / p[1]);
        ct_p[1] += c * p[0] * yi * yi / (p[1] * p[1]);
        ct_p[2] += -c * e;
        ct_p[3] += c * (y[(i + 1) % n] - yi);
    }
}

/// Case over the monomorphised wrapper (`direct = false`) or the directly annotated generic
/// function (`direct = true`, feature `generic-direct`).
pub struct GenericCase {
    direct: bool,
    seed: Vec<f64>,
    out: Vec<f64>,
}

impl GenericCase {
    /// New case.
    pub fn new(direct: bool) -> GenericCase {
        GenericCase { direct, seed: vec![0.0; N], out: vec![0.0; N] }
    }
}

impl Case for GenericCase {
    fn name(&self) -> &'static str {
        if self.direct { "P-c generic fn annotated directly" } else { "P-c generic via f64 wrapper" }
    }
    fn sizes(&self) -> (usize, usize, usize) {
        (NPG, N, N)
    }
    fn randomize(&mut self, rng: &mut Rng, p: &mut [f64], y: &mut [f64]) -> f64 {
        p[0] = rng.range(0.1, 2.0);
        p[1] = rng.range(1.0, 5.0);
        p[2] = rng.range(0.1, 1.0);
        p[3] = rng.range(0.1, 1.0);
        for v in y.iter_mut() {
            *v = rng.range(0.0, 3.0);
        }
        0.0
    }
    fn hand(&mut self, _t: f64, p: &[f64], y: &[f64], ct: &[f64], ct_p: &mut [f64], ct_y: &mut [f64]) {
        vjp_hand(p, y, ct, ct_p, ct_y);
    }
    fn enzyme(&mut self, _t: f64, p: &[f64], y: &[f64], ct: &[f64], ct_p: &mut [f64], ct_y: &mut [f64]) {
        self.seed.copy_from_slice(ct);
        if self.direct {
            #[cfg(feature = "generic-direct")]
            d_rhs_gen::<f64>(p, ct_p, y, ct_y, &mut self.out, &mut self.seed);
            #[cfg(not(feature = "generic-direct"))]
            unreachable!("built without the generic-direct feature");
        } else {
            d_rhs_mono(p, ct_p, y, ct_y, &mut self.out, &mut self.seed);
        }
    }
    fn seed_after_call(&self) -> Option<&[f64]> {
        Some(&self.seed)
    }
}
