//! Special functions for the likelihood kernels (spec card O2, section 5.2).
//!
//! Accuracy, not bitwise parity with JAX, is the target (decision 0005): every function here is
//! scored against arbitrary-precision values. In particular `betaln` is **not** JAX's `algdiv`
//! port (which is off by up to 6.9e-5 relative for `b >= 8`).
//!
//! Methods:
//! * [`lgamma`]: `libm::lgamma` (FreeBSD msun), accurate to about 1 ulp except next to its roots.
//! * [`digamma`]: recurrence up to `x >= 10`, then the asymptotic series with Bernoulli numbers.
//! * [`betaln`]: `lgamma` combinations for `max(a, b) < 10`; otherwise the Stirling series of
//!   `ln Γ`, differenced analytically so that `lgamma(b) - lgamma(a + b)` never cancels two
//!   large numbers (see the function docs).
//! * [`betaln_grad`]: `ψ(a) − ψ(a+b)` and `ψ(b) − ψ(a+b)`, with the differences of two large
//!   digammas formed by [`psi_diff`] (series of the difference) rather than by subtraction.

use std::f64::consts::PI;

/// `ln Γ(x)` (`libm::lgamma`).
pub fn lgamma(x: f64) -> f64 {
    libm::lgamma(x)
}

/// Switch point between recurrence and asymptotic series.
const ASYMP: f64 = 10.0;

/// Asymptotic tail `Σ B₂ₖ/(2k x^{2k})` of `ψ`, so that `ψ(x) = ln x − 1/(2x) − tail(x)`.
fn psi_tail(x: f64) -> f64 {
    let f = 1.0 / (x * x);
    // B2k/(2k): 1/12, -1/120, 1/252, -1/240, 1/132, -691/32760, 1/12, -3617/8160.
    f * (1.0 / 12.0
        + f * (-1.0 / 120.0
            + f * (1.0 / 252.0
                + f * (-1.0 / 240.0
                    + f * (1.0 / 132.0
                        + f * (-691.0 / 32760.0 + f * (1.0 / 12.0 + f * (-3617.0 / 8160.0))))))))
}

/// Digamma `ψ(x)`; NaN for `x <= 0` or NaN (every argument in this crate is positive).
///
/// Recurrence `ψ(x) = ψ(x+1) − 1/x` up to `x >= 10`, then the asymptotic series (Abramowitz and
/// Stegun 6.3.18). Truncation error below 1e-17 for `x >= 10`.
pub fn digamma(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    let mut x = x;
    let mut r = 0.0;
    while x < ASYMP {
        r -= 1.0 / x;
        x += 1.0;
    }
    r + (x.ln() - 0.5 / x - psi_tail(x))
}

/// `ψ(x) − ψ(x + d)` for `x > 0`, `d >= 0`, without cancellation when `x` is large.
///
/// For `x >= 10` the logs and the `1/(2x)` terms combine analytically:
/// `−ln1p(d/x) − d/(2x(x+d)) − (tail(x) − tail(x+d))`. Below that, the plain difference of two
/// digammas has no large cancellation.
pub fn psi_diff(x: f64, d: f64) -> f64 {
    if x >= ASYMP {
        -(d / x).ln_1p() - d / (2.0 * x * (x + d)) - (psi_tail(x) - psi_tail(x + d))
    } else {
        digamma(x) - digamma(x + d)
    }
}

/// Stirling correction `S(x) = ln Γ(x) − ((x − ½) ln x − x + ½ ln 2π)` for `x >= 10`.
fn stirling_corr(x: f64) -> f64 {
    let f = 1.0 / (x * x);
    (1.0 / 12.0
        + f * (-1.0 / 360.0
            + f * (1.0 / 1260.0
                + f * (-1.0 / 1680.0
                    + f * (1.0 / 1188.0 + f * (-691.0 / 360360.0 + f * (1.0 / 156.0)))))))
        / x
}

/// `ln Γ(b) − ln Γ(a + b)` for `b >= 10`, `a >= 0`, with no cancellation of large terms:
/// `a − (b − ½) ln1p(a/b) − a ln(a + b) + S(b) − S(a + b)`.
fn lgamma_ratio(a: f64, b: f64) -> f64 {
    let s = a + b;
    (a - (b - 0.5) * (a / b).ln_1p()) - a * s.ln() + (stirling_corr(b) - stirling_corr(s))
}

/// `ln B(a, b) = ln Γ(a) + ln Γ(b) − ln Γ(a + b)` for `a, b > 0` (NaN otherwise).
///
/// Method (`a <= b` after ordering):
/// * `b < 10`: `b` is shifted to `>= 10` by the recurrence (a sum of `ln1p(a/(b+k))`), then as below.
/// * `a < 10 <= b`: `lgamma(a) + lgamma_ratio(a, b)` (Stirling series, differenced analytically).
/// * `a >= 10`: the Stirling form of `ln Γ(a)` plus `lgamma_ratio(a, b)`.
///
/// The plain three-lgamma form loses digits on large arguments (`ln Γ(1e5)` is 1e6 while the
/// difference can be 10), which is why JAX needed `algdiv`. This version keeps a few ulp
/// everywhere except near the zeros of `ln B`, where the absolute error stays near 1e-16.
pub fn betaln(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    let (a, b) = if a <= b { (a, b) } else { (b, a) };
    if a <= 0.0 {
        return f64::NAN;
    }
    if b < ASYMP {
        // Shift `b` up to the Stirling range with the recurrence
        // ln Γ(b) − ln Γ(a+b) = [ln Γ(b+n) − ln Γ(a+b+n)] + Σ_{k<n} ln1p(a/(b+k)).
        // (The plain `lgamma(a) + (lgamma(b) − lgamma(a+b))` cancels two O(10) numbers and lost
        // 4e-15 near b = 8, a small.)
        let (mut bb, mut acc) = (b, 0.0);
        while bb < ASYMP {
            acc += (a / bb).ln_1p();
            bb += 1.0;
        }
        lgamma(a) + (acc + lgamma_ratio(a, bb))
    } else if a < ASYMP {
        lgamma(a) + lgamma_ratio(a, b)
    } else {
        let lga = 0.5 * (2.0 * PI).ln() + (a - 0.5) * a.ln() - a + stirling_corr(a);
        lga + lgamma_ratio(a, b)
    }
}

/// `(∂/∂a, ∂/∂b)` of [`betaln`]: `ψ(a) − ψ(a+b)` and `ψ(b) − ψ(a+b)`.
///
/// Each difference goes through [`psi_diff`], so large arguments do not cancel. Unlike JAX's
/// `min`/`max` JVP no tie rule is needed: the formulas are symmetric and smooth in `a`, `b`.
pub fn betaln_grad(a: f64, b: f64) -> (f64, f64) {
    (psi_diff(a, b), psi_diff(b, a))
}
