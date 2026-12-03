//! P-b5: memcpy-style copies inside the differentiated function (the spike rewrote these as float
//! arithmetic because "Enzyme cannot type memcpy").
use crate::reuse::Case;
use crate::rng::Rng;
use std::autodiff::autodiff_reverse;

/// State length.
pub const NC: usize = 16;

/// Copies with `copy_from_slice` and by-value array copies, then computes.
#[autodiff_reverse(d_f_copy, Duplicated, Duplicated, Duplicated)]
#[inline(never)]
pub fn f_copy(p: &[f64], y: &[f64], out: &mut [f64]) {
    let mut a = [0.0f64; NC];
    a.copy_from_slice(&y[..NC]);
    let b = a;
    let mut c = b;
    for i in 0..NC {
        c[i] = c[i] * c[i] * p[0];
    }
    let mut d = [0.0f64; NC];
    d.copy_from_slice(&c);
    for i in 0..NC {
        out[i] = d[i] + b[i] * p[1];
    }
}

/// Case for [`f_copy`].
pub struct CopyCase {
    seed: Vec<f64>,
    out: Vec<f64>,
}

impl CopyCase {
    /// New case.
    pub fn new() -> CopyCase {
        CopyCase { seed: vec![0.0; NC], out: vec![0.0; NC] }
    }
}

impl Default for CopyCase {
    fn default() -> Self {
        CopyCase::new()
    }
}

impl Case for CopyCase {
    fn name(&self) -> &'static str {
        "P-b5 copy_from_slice and array copies inside the function"
    }
    fn sizes(&self) -> (usize, usize, usize) {
        (2, NC, NC)
    }
    fn randomize(&mut self, rng: &mut Rng, p: &mut [f64], y: &mut [f64]) -> f64 {
        for v in p.iter_mut() {
            *v = rng.range(0.2, 2.0);
        }
        for v in y.iter_mut() {
            *v = rng.range(-3.0, 3.0);
        }
        0.0
    }
    fn hand(&mut self, _t: f64, p: &[f64], y: &[f64], ct: &[f64], ct_p: &mut [f64], ct_y: &mut [f64]) {
        for i in 0..NC {
            ct_p[0] += ct[i] * y[i] * y[i];
            ct_p[1] += ct[i] * y[i];
            ct_y[i] += ct[i] * (2.0 * y[i] * p[0] + p[1]);
        }
    }
    fn enzyme(&mut self, _t: f64, p: &[f64], y: &[f64], ct: &[f64], ct_p: &mut [f64], ct_y: &mut [f64]) {
        self.seed.copy_from_slice(ct);
        d_f_copy(p, ct_p, y, ct_y, &mut self.out, &mut self.seed);
    }
    fn seed_after_call(&self) -> Option<&[f64]> {
        Some(&self.seed)
    }
}
