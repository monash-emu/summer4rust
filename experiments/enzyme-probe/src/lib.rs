//! Enzyme probe for summer4rust (lane F). Nightly only; see docs/research/F-enzyme-probe.md.
#![feature(autodiff)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

pub mod generic;
pub mod memcpy;
pub mod patterns;
pub mod reuse;
pub mod rng;
pub mod sir;

/// Largest absolute difference divided by the largest absolute value of `reference`.
/// Returns NaN if any difference is NaN.
pub fn rel_err(a: &[f64], reference: &[f64]) -> f64 {
    assert_eq!(a.len(), reference.len());
    let scale = reference.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
    let mut worst = 0.0f64;
    for (x, r) in a.iter().zip(reference) {
        let d = (x - r).abs();
        if d.is_nan() {
            return f64::NAN;
        }
        worst = worst.max(d);
    }
    worst / scale
}
