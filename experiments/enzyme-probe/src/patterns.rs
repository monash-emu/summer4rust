//! P-b: the earlier spike's suspected failure patterns, each as a small function.
//! (1) global `static` tables, (2) branching on `t` with a binary search, (4) `Active` scalars.
//! (3), shadow reuse, is in `reuse.rs`.
use crate::reuse::Case;
use crate::rng::Rng;
use std::autodiff::autodiff_reverse;

// ---------------------------------------------------------------------------------------------
// (1) global static lookup tables
// ---------------------------------------------------------------------------------------------

/// Table length (and state length) of the static-table probes.
pub const NT: usize = 64;

const fn linear_table(a: f64, b: f64) -> [f64; NT] {
    let mut o = [0.0; NT];
    let mut i = 0;
    while i < NT {
        o[i] = a + b * (i as f64);
        i += 1;
    }
    o
}

/// Global table A.
pub static TAB_A: [f64; NT] = linear_table(0.5, 0.03);
/// Global table B.
pub static TAB_B: [f64; NT] = linear_table(-0.2, 0.01);

/// Reads the global statics directly (the spike's first generation).
#[autodiff_reverse(d_f_static, Duplicated, Duplicated)]
#[inline(never)]
pub fn f_static(y: &[f64], out: &mut [f64]) {
    for i in 0..NT {
        out[i] = y[i] * TAB_A[i] + TAB_B[i] * y[i] * y[i];
    }
}

/// The same function with the tables passed as `Const` slices (the spike's second generation).
#[autodiff_reverse(d_f_tabarg, Duplicated, Duplicated, Const, Const)]
#[inline(never)]
pub fn f_tabarg(y: &[f64], out: &mut [f64], a: &[f64], b: &[f64]) {
    for i in 0..NT {
        out[i] = y[i] * a[i] + b[i] * y[i] * y[i];
    }
}

fn hand_tab(y: &[f64], ct: &[f64], ct_y: &mut [f64]) {
    for i in 0..NT {
        ct_y[i] += ct[i] * (TAB_A[i] + 2.0 * TAB_B[i] * y[i]);
    }
}

/// Case for [`f_static`] (`direct = true`) and [`f_tabarg`] (`direct = false`).
pub struct TabCase {
    direct: bool,
    seed: Vec<f64>,
    out: Vec<f64>,
}

impl TabCase {
    /// New case.
    pub fn new(direct: bool) -> TabCase {
        TabCase { direct, seed: vec![0.0; NT], out: vec![0.0; NT] }
    }
}

impl Case for TabCase {
    fn name(&self) -> &'static str {
        if self.direct { "P-b1 global static tables" } else { "P-b1 tables as Const slices" }
    }
    fn sizes(&self) -> (usize, usize, usize) {
        (0, NT, NT)
    }
    fn randomize(&mut self, rng: &mut Rng, _p: &mut [f64], y: &mut [f64]) -> f64 {
        for v in y.iter_mut() {
            *v = rng.range(-3.0, 3.0);
        }
        0.0
    }
    fn hand(&mut self, _t: f64, _p: &[f64], y: &[f64], ct: &[f64], _cp: &mut [f64], ct_y: &mut [f64]) {
        hand_tab(y, ct, ct_y);
    }
    fn enzyme(&mut self, _t: f64, _p: &[f64], y: &[f64], ct: &[f64], _cp: &mut [f64], ct_y: &mut [f64]) {
        self.seed.copy_from_slice(ct);
        if self.direct {
            d_f_static(y, ct_y, &mut self.out, &mut self.seed);
        } else {
            d_f_tabarg(y, ct_y, &mut self.out, &mut self.seed, &TAB_A, &TAB_B);
        }
    }
    fn seed_after_call(&self) -> Option<&[f64]> {
        Some(&self.seed)
    }
}

// ---------------------------------------------------------------------------------------------
// (2) branching on t: piecewise-linear interpolation with a binary search
// ---------------------------------------------------------------------------------------------

/// Knots of the interpolants.
pub const NK: usize = 24;
/// State length of the interpolation probes.
pub const NYI: usize = 32;
/// Parameter count of [`f_interp_static`].
pub const NPI: usize = 8;

const fn knots() -> [f64; NK] {
    let mut o = [0.0; NK];
    let mut i = 0;
    while i < NK {
        o[i] = 0.5 * (i as f64) + 0.02 * ((i * i) as f64);
        i += 1;
    }
    o
}
const fn vals() -> [f64; NK] {
    let mut o = [0.0; NK];
    let mut i = 0;
    while i < NK {
        o[i] = 0.5 + 0.3 * (((i * 5) % 7) as f64);
        i += 1;
    }
    o
}
/// Global knot times (strictly increasing, uneven spacing).
pub static KNOTS: [f64; NK] = knots();
/// Global knot values.
pub static VALS: [f64; NK] = vals();

/// Clamped piecewise-linear interpolation with a binary search. The branches select between
/// differently active values when `v` is differentiated.
#[inline(never)]
pub fn interp(kn: &[f64], v: &[f64], t: f64) -> f64 {
    let n = kn.len();
    if t <= kn[0] {
        return v[0];
    }
    if t >= kn[n - 1] {
        return v[n - 1];
    }
    let mut lo = 0;
    let mut hi = n - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if kn[mid] <= t {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let f = (t - kn[lo]) / (kn[hi] - kn[lo]);
    v[lo] * (1.0 - f) + v[hi] * f
}

/// Independent (linear scan) interpolation weights: `(lo, hi, f)` so `c = v[lo]*(1-f) + v[hi]*f`.
pub fn interp_weights(kn: &[f64], t: f64) -> (usize, usize, f64) {
    let n = kn.len();
    if t <= kn[0] {
        return (0, 0, 0.0);
    }
    if t >= kn[n - 1] {
        return (n - 1, n - 1, 0.0);
    }
    let mut lo = 0;
    while kn[lo + 1] <= t {
        lo += 1;
    }
    (lo, lo + 1, (t - kn[lo]) / (kn[lo + 1] - kn[lo]))
}

/// `out[i] = p[i % NPI] * c(t) * y[i]` with `c` interpolated from the global static tables.
#[autodiff_reverse(d_f_interp_static, Const, Duplicated, Duplicated, Duplicated)]
#[inline(never)]
pub fn f_interp_static(t: f64, p: &[f64], y: &[f64], out: &mut [f64]) {
    let c = interp(&KNOTS, &VALS, t);
    for i in 0..NYI {
        out[i] = p[i % NPI] * c * y[i];
    }
}

/// `out[i] = c(t; v) * y[i] * (1 + 0.01 i)`: the knot *values* `v` are differentiated.
#[autodiff_reverse(d_f_interp_param, Const, Duplicated, Duplicated, Duplicated)]
#[inline(never)]
pub fn f_interp_param(t: f64, v: &[f64], y: &[f64], out: &mut [f64]) {
    let c = interp(&KNOTS, v, t);
    for i in 0..NYI {
        out[i] = c * y[i] * (1.0 + 0.01 * i as f64);
    }
}

fn random_t(rng: &mut Rng) -> f64 {
    let r = rng.unif();
    if r < 0.15 {
        KNOTS[rng.below(NK)] // exactly on a knot, including both ends
    } else {
        rng.range(-2.0, KNOTS[NK - 1] + 3.0) // includes before the first and after the last
    }
}

/// Case for [`f_interp_static`] (`param = false`) and [`f_interp_param`] (`param = true`).
pub struct InterpCase {
    param: bool,
    seed: Vec<f64>,
    out: Vec<f64>,
}

impl InterpCase {
    /// New case.
    pub fn new(param: bool) -> InterpCase {
        InterpCase { param, seed: vec![0.0; NYI], out: vec![0.0; NYI] }
    }
}

impl Case for InterpCase {
    fn name(&self) -> &'static str {
        if self.param { "P-b2 interp, knot values differentiated" } else { "P-b2 interp, static tables" }
    }
    fn sizes(&self) -> (usize, usize, usize) {
        (if self.param { NK } else { NPI }, NYI, NYI)
    }
    fn randomize(&mut self, rng: &mut Rng, p: &mut [f64], y: &mut [f64]) -> f64 {
        for v in p.iter_mut() {
            *v = rng.range(0.2, 3.0);
        }
        for v in y.iter_mut() {
            *v = rng.range(-5.0, 5.0);
        }
        random_t(rng)
    }
    fn hand(&mut self, t: f64, p: &[f64], y: &[f64], ct: &[f64], ct_p: &mut [f64], ct_y: &mut [f64]) {
        let (lo, hi, f) = interp_weights(&KNOTS, t);
        if self.param {
            let c = p[lo] * (1.0 - f) + p[hi] * f;
            let mut ct_c = 0.0;
            for i in 0..NYI {
                let s = 1.0 + 0.01 * i as f64;
                ct_y[i] += ct[i] * c * s;
                ct_c += ct[i] * y[i] * s;
            }
            ct_p[lo] += ct_c * (1.0 - f);
            ct_p[hi] += ct_c * f;
        } else {
            let c = VALS[lo] * (1.0 - f) + VALS[hi] * f;
            for i in 0..NYI {
                ct_y[i] += ct[i] * p[i % NPI] * c;
                ct_p[i % NPI] += ct[i] * c * y[i];
            }
        }
    }
    fn enzyme(&mut self, t: f64, p: &[f64], y: &[f64], ct: &[f64], ct_p: &mut [f64], ct_y: &mut [f64]) {
        self.seed.copy_from_slice(ct);
        if self.param {
            d_f_interp_param(t, p, ct_p, y, ct_y, &mut self.out, &mut self.seed);
        } else {
            d_f_interp_static(t, p, ct_p, y, ct_y, &mut self.out, &mut self.seed);
        }
    }
    fn seed_after_call(&self) -> Option<&[f64]> {
        Some(&self.seed)
    }
}

/// Derivative of the interpolant with respect to `t` itself (an `Active` scalar through the branch).
#[autodiff_reverse(d_interp_t, Active, Active)]
#[inline(never)]
pub fn interp_t(t: f64) -> f64 {
    interp(&KNOTS, &VALS, t)
}

/// Slope of the interpolant at `t` (hand-written; 0 outside the knots).
pub fn interp_slope(t: f64) -> f64 {
    let n = NK;
    if t <= KNOTS[0] || t >= KNOTS[n - 1] {
        return 0.0;
    }
    let (lo, hi, _) = interp_weights(&KNOTS, t);
    (VALS[hi] - VALS[lo]) / (KNOTS[hi] - KNOTS[lo])
}

/// `d/dt` via Enzyme with `t` as an `Active` scalar: returns `(primal, slope)`.
pub fn interp_t_enzyme(t: f64) -> (f64, f64) {
    d_interp_t(t, 1.0)
}

// ---------------------------------------------------------------------------------------------
// (4) Active versus Duplicated scalars
// ---------------------------------------------------------------------------------------------

/// `sum_i a x_i^2 + sin(b) x_i`, scalars as `Active` by value.
#[autodiff_reverse(d_g_act, Active, Active, Duplicated, Active)]
#[inline(never)]
pub fn g_act(a: f64, b: f64, x: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..x.len() {
        s += a * x[i] * x[i] + b.sin() * x[i];
    }
    s
}

/// The same with scalars passed by reference as `Duplicated`.
#[autodiff_reverse(d_g_ref, Duplicated, Duplicated, Duplicated, Active)]
#[inline(never)]
pub fn g_ref(a: &f64, b: &f64, x: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..x.len() {
        s += *a * x[i] * x[i] + b.sin() * x[i];
    }
    s
}

/// Hand gradient of [`g_act`]: `(da, db, dx)`.
pub fn g_hand(a: f64, b: f64, x: &[f64]) -> (f64, f64, Vec<f64>) {
    let (mut da, mut db) = (0.0, 0.0);
    let mut dx = vec![0.0; x.len()];
    for i in 0..x.len() {
        da += x[i] * x[i];
        db += b.cos() * x[i];
        dx[i] = 2.0 * a * x[i] + b.sin();
    }
    (da, db, dx)
}

/// Enzyme gradient of `g_act`, `Active` scalars: `(primal, da, db, dx)`.
pub fn g_act_enzyme(a: f64, b: f64, x: &[f64]) -> (f64, f64, f64, Vec<f64>) {
    let mut dx = vec![0.0; x.len()];
    let (prim, da, db) = d_g_act(a, b, x, &mut dx, 1.0);
    (prim, da, db, dx)
}

/// Enzyme gradient of `g_ref`, `Duplicated` scalars: `(primal, da, db, dx)`.
pub fn g_ref_enzyme(a: f64, b: f64, x: &[f64]) -> (f64, f64, f64, Vec<f64>) {
    let (mut da, mut db) = (0.0, 0.0);
    let mut dx = vec![0.0; x.len()];
    let prim = d_g_ref(&a, &mut da, &b, &mut db, x, &mut dx, 1.0);
    (prim, da, db, dx)
}

/// Unit-returning function with an `Active` scalar input and a `Duplicated` output.
#[autodiff_reverse(d_f_t, Active, Duplicated, Duplicated)]
#[inline(never)]
pub fn f_t(t: f64, y: &[f64], out: &mut [f64]) {
    for i in 0..y.len() {
        out[i] = (t * (i + 1) as f64).sin() * y[i];
    }
}

/// `d (ct . f_t)/dt` by Enzyme with `t` Active and no return value.
pub fn f_t_enzyme(t: f64, y: &[f64], ct: &[f64]) -> (f64, Vec<f64>) {
    let mut dy = vec![0.0; y.len()];
    let mut out = vec![0.0; y.len()];
    let mut seed = ct.to_vec();
    let dt = d_f_t(t, y, &mut dy, &mut out, &mut seed);
    (dt, dy)
}

/// Hand `d (ct . f_t)/dt` and `d/dy`.
pub fn f_t_hand(t: f64, y: &[f64], ct: &[f64]) -> (f64, Vec<f64>) {
    let mut dt = 0.0;
    let mut dy = vec![0.0; y.len()];
    for i in 0..y.len() {
        let k = (i + 1) as f64;
        dt += ct[i] * (t * k).cos() * k * y[i];
        dy[i] = ct[i] * (t * k).sin();
    }
    (dt, dy)
}
