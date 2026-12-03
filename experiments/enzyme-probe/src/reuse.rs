//! P-b3: reuse one set of shadow buffers across many calls with random inputs, and compare every
//! call with the hand-written VJP.
use crate::rel_err;
use crate::rng::Rng;

/// A function with both an Enzyme VJP and a hand-written VJP, both accumulating into `ct_p` and
/// `ct_y`. Not differentiated itself, so `dyn` is fine here.
pub trait Case {
    /// Display name.
    fn name(&self) -> &'static str;
    /// `(len p, len y, len out)`.
    fn sizes(&self) -> (usize, usize, usize);
    /// Fill `p` and `y` with random plausible values and return `t`.
    fn randomize(&mut self, rng: &mut Rng, p: &mut [f64], y: &mut [f64]) -> f64;
    /// Hand-written VJP (accumulates).
    fn hand(&mut self, t: f64, p: &[f64], y: &[f64], ct: &[f64], ct_p: &mut [f64], ct_y: &mut [f64]);
    /// Enzyme VJP (accumulates); copies `ct` into its own seed buffer.
    fn enzyme(&mut self, t: f64, p: &[f64], y: &[f64], ct: &[f64], ct_p: &mut [f64], ct_y: &mut [f64]);
    /// The seed buffer after the last call, if the case exposes it.
    fn seed_after_call(&self) -> Option<&[f64]>;
}

/// How the caller treats the persistent shadow buffers between calls.
#[derive(Clone, Copy, Debug)]
pub enum Mode {
    /// Zero `ct_p` and `ct_y` before every call (the correct protocol).
    ZeroEach,
    /// Never zero them; check that each call adds exactly the hand-written VJP (accumulation).
    NoZero,
}

/// Outcome of a reuse run.
#[derive(Debug)]
pub struct ReuseResult {
    /// Calls made.
    pub calls: usize,
    /// First call whose error exceeded the tolerance: `(index, error)`.
    pub first_fail: Option<(usize, f64)>,
    /// Worst error over all calls (NaN-aware: NaN counts as infinity).
    pub max_err: f64,
    /// Calls with a NaN anywhere in the shadows.
    pub nan_calls: usize,
    /// Calls after which the seed buffer was not all zero.
    pub seed_nonzero_calls: usize,
    /// Tolerance used.
    pub tol: f64,
}

/// Run `calls` random calls with persistent shadows.
pub fn reuse_test(case: &mut dyn Case, calls: usize, mode: Mode, seed: u64) -> ReuseResult {
    let (np, ny, nout) = case.sizes();
    let mut rng = Rng(seed);
    let mut p = vec![0.0; np];
    let mut y = vec![0.0; ny];
    let mut ct = vec![0.0; nout];
    let (mut hp, mut hy) = (vec![0.0; np], vec![0.0; ny]);
    // persistent shadows, reused for the whole run
    let (mut sp, mut sy) = (vec![0.0; np], vec![0.0; ny]);
    let (mut bp, mut by) = (vec![0.0; np], vec![0.0; ny]);
    let (mut gp, mut gy) = (vec![0.0; np], vec![0.0; ny]);
    let tol = match mode {
        Mode::ZeroEach => 1e-10,
        Mode::NoZero => 1e-8,
    };
    let mut res = ReuseResult {
        calls,
        first_fail: None,
        max_err: 0.0,
        nan_calls: 0,
        seed_nonzero_calls: 0,
        tol,
    };
    for c in 0..calls {
        let t = case.randomize(&mut rng, &mut p, &mut y);
        for v in ct.iter_mut() {
            *v = rng.range(-1.0, 1.0);
        }
        hp.fill(0.0);
        hy.fill(0.0);
        case.hand(t, &p, &y, &ct, &mut hp, &mut hy);
        match mode {
            Mode::ZeroEach => {
                sp.fill(0.0);
                sy.fill(0.0);
            }
            Mode::NoZero => {
                bp.copy_from_slice(&sp);
                by.copy_from_slice(&sy);
            }
        }
        case.enzyme(t, &p, &y, &ct, &mut sp, &mut sy);
        for j in 0..np {
            gp[j] = match mode {
                Mode::ZeroEach => sp[j],
                Mode::NoZero => sp[j] - bp[j],
            };
        }
        for j in 0..ny {
            gy[j] = match mode {
                Mode::ZeroEach => sy[j],
                Mode::NoZero => sy[j] - by[j],
            };
        }
        if sp.iter().chain(sy.iter()).any(|v| v.is_nan()) {
            res.nan_calls += 1;
        }
        if let Some(s) = case.seed_after_call() {
            if s.iter().any(|v| *v != 0.0) {
                res.seed_nonzero_calls += 1;
            }
        }
        let (e1, e2) = (rel_err(&gp, &hp), rel_err(&gy, &hy));
        let e = if e1.is_nan() || e2.is_nan() { f64::INFINITY } else { e1.max(e2) };
        if e > res.max_err {
            res.max_err = e;
        }
        if e > tol && res.first_fail.is_none() {
            res.first_fail = Some((c, e));
        }
    }
    res
}
