//! Post-op kernels, forward and VJP, on flat row-major slices (spec §4.2).
//!
//! Conventions, for every kernel:
//!
//! * `x` is a `t × d` row-major matrix (`t` save times, `d` columns). Kernels that map rows to
//!   rows (`lerp`, `row`, the panel kernels) say what their output shape is.
//! * `fwd` kernels **overwrite** `out`; `vjp` kernels **accumulate** into `x_bar` (`+=`), so
//!   several consumers of one value add their cotangents. `v` is the cotangent of the output.
//! * Arithmetic follows summer4's operation order, so f64 results agree with the JAX program to
//!   rounding (sums run in ascending index order).
//! * Every structural map here is linear in `x`, so its VJP is the transpose; the tests check
//!   `<A x, y> = <x, Aᵀ y>` and a central finite difference for each.
//! * Nothing allocates. Kernels that need a work row take it as `scratch`.

use summer4_expr::kernels::{
    apply_binary, apply_unary, binary as binary_partials, unary as unary_partial,
};
use summer4_expr::{BinaryOp, UnaryOp};

/// `out[t, j] = x[t, idx[j]]` (`select`, `output.py:450`). `out` is `t × idx.len()`.
pub fn gather_cols_fwd(x: &[f64], t: usize, d: usize, idx: &[u32], out: &mut [f64]) {
    let k = idx.len();
    debug_assert_eq!(x.len(), t * d);
    debug_assert_eq!(out.len(), t * k);
    for r in 0..t {
        for (j, &i) in idx.iter().enumerate() {
            out[r * k + j] = x[r * d + i as usize];
        }
    }
}

/// VJP of [`gather_cols_fwd`]: `x̄[t, idx[j]] += v[t, j]`.
pub fn gather_cols_vjp(v: &[f64], t: usize, d: usize, idx: &[u32], x_bar: &mut [f64]) {
    let k = idx.len();
    for r in 0..t {
        for (j, &i) in idx.iter().enumerate() {
            x_bar[r * d + i as usize] += v[r * k + j];
        }
    }
}

/// Segment sum over columns (`sum_by(props)`): `out[t, g] = Σ_{r: ids[r] = g} x[t, r]`, `r`
/// ascending. Columns with `ids[r] < 0` (property absent) are skipped (break N19). `out` is
/// `t × n_groups`.
pub fn seg_sum_fwd(x: &[f64], t: usize, d: usize, ids: &[i32], n_groups: usize, out: &mut [f64]) {
    debug_assert_eq!(ids.len(), d);
    out.fill(0.0);
    for r in 0..t {
        for (c, &g) in ids.iter().enumerate() {
            if g >= 0 {
                out[r * n_groups + g as usize] += x[r * d + c];
            }
        }
    }
}

/// VJP of [`seg_sum_fwd`]: `x̄[t, r] += v[t, ids[r]]` for `ids[r] >= 0`.
pub fn seg_sum_vjp(v: &[f64], t: usize, d: usize, ids: &[i32], n_groups: usize, x_bar: &mut [f64]) {
    for r in 0..t {
        for (c, &g) in ids.iter().enumerate() {
            if g >= 0 {
                x_bar[r * d + c] += v[r * n_groups + g as usize];
            }
        }
    }
}

/// `out[t] = Σ_r x[t, r]` (`sum_by()`, `output.py:501`). `out` has length `t`.
pub fn total_fwd(x: &[f64], t: usize, d: usize, out: &mut [f64]) {
    for r in 0..t {
        let mut s = 0.0;
        for c in 0..d {
            s += x[r * d + c];
        }
        out[r] = s;
    }
}

/// VJP of [`total_fwd`]: `x̄[t, r] += v[t]`.
pub fn total_vjp(v: &[f64], t: usize, d: usize, x_bar: &mut [f64]) {
    for r in 0..t {
        for c in 0..d {
            x_bar[r * d + c] += v[r];
        }
    }
}

/// `out[t] = (Σ_r x[t, r]) / d` (target `reduce="mean"`, `targets.py:118`).
pub fn mean_cols_fwd(x: &[f64], t: usize, d: usize, out: &mut [f64]) {
    total_fwd(x, t, d, out);
    let n = d as f64;
    for o in out.iter_mut().take(t) {
        *o /= n;
    }
}

/// VJP of [`mean_cols_fwd`]: `x̄[t, r] += v[t] / d`.
pub fn mean_cols_vjp(v: &[f64], t: usize, d: usize, x_bar: &mut [f64]) {
    let n = d as f64;
    for r in 0..t {
        for c in 0..d {
            x_bar[r * d + c] += v[r] / n;
        }
    }
}

/// Linear interpolation along time (`at_times`, `output.py:581-611`):
/// `out[k, :] = w0[k]·x[i0[k], :] + w1[k]·x[i1[k], :]`. `out` is `i0.len() × d`.
pub fn lerp_fwd(
    x: &[f64],
    d: usize,
    i0: &[u32],
    i1: &[u32],
    w0: &[f64],
    w1: &[f64],
    out: &mut [f64],
) {
    for k in 0..i0.len() {
        let (a, b) = (i0[k] as usize, i1[k] as usize);
        for c in 0..d {
            out[k * d + c] = w0[k] * x[a * d + c] + w1[k] * x[b * d + c];
        }
    }
}

/// VJP of [`lerp_fwd`]: `x̄[i0[k], :] += w0[k]·v[k, :]`, `x̄[i1[k], :] += w1[k]·v[k, :]`.
pub fn lerp_vjp(
    v: &[f64],
    d: usize,
    i0: &[u32],
    i1: &[u32],
    w0: &[f64],
    w1: &[f64],
    x_bar: &mut [f64],
) {
    for k in 0..i0.len() {
        let (a, b) = (i0[k] as usize, i1[k] as usize);
        for c in 0..d {
            x_bar[a * d + c] += w0[k] * v[k * d + c];
            x_bar[b * d + c] += w1[k] * v[k * d + c];
        }
    }
}

/// `out[:] = x[i, :]` (`at`, `output.py:563`). `out` has length `d`.
pub fn row_fwd(x: &[f64], d: usize, i: usize, out: &mut [f64]) {
    out[..d].copy_from_slice(&x[i * d..(i + 1) * d]);
}

/// VJP of [`row_fwd`]: `x̄[i, :] += v`.
pub fn row_vjp(v: &[f64], d: usize, i: usize, x_bar: &mut [f64]) {
    for c in 0..d {
        x_bar[i * d + c] += v[c];
    }
}

/// Windowed running sum (`cumsum`, `output.py:711-736`). With `c[k] = c[k-1] + x[k]`
/// (`c[-1] = 0`): `out[k] = c[k] - c[i0-1]` (or `c[k]` when `i0 = 0`) for `k ∈ [i0, i1]`, else
/// `0`. `out` is `t × d`.
pub fn cumsum_fwd(x: &[f64], t: usize, d: usize, i0: usize, i1: usize, out: &mut [f64]) {
    out.fill(0.0);
    for c in 0..d {
        // Running sum from the start of the series, as `xp.cumsum` does.
        let mut run = 0.0;
        let mut base = 0.0;
        for k in 0..t {
            if k == i0 && i0 > 0 {
                base = run; // c[i0 - 1]
            }
            run += x[k * d + c];
            if k >= i0 && k <= i1 {
                out[k * d + c] = if i0 > 0 { run - base } else { run };
            }
        }
    }
}

/// VJP of [`cumsum_fwd`]: `x̄[r] += Σ_{k=r}^{i1} v[k]` for `r ∈ [i0, i1]`; nothing elsewhere.
pub fn cumsum_vjp(v: &[f64], d: usize, i0: usize, i1: usize, x_bar: &mut [f64]) {
    for c in 0..d {
        let mut acc = 0.0;
        for k in (i0..=i1).rev() {
            acc += v[k * d + c];
            x_bar[k * d + c] += acc;
        }
    }
}

/// Windowed running trapezoid integral (`cumulative_integral`, `output.py:738-774`).
///
/// `p[k] = (x[k] + x[k+1])·(0.5·dt[k])`, `r[0] = 0`, `r[k+1] = r[k] + p[k]`; the output is
/// `r[k] - r[i0]` (or `r[k]` when `i0 = 0`) on `[i0, i1]`, zero elsewhere. `dt` has length
/// `t - 1`; `out` is `t × d`.
pub fn cum_trapz_fwd(
    x: &[f64],
    t: usize,
    d: usize,
    dt: &[f64],
    i0: usize,
    i1: usize,
    out: &mut [f64],
) {
    out.fill(0.0);
    for c in 0..d {
        let panel = |k: usize| (x[k * d + c] + x[(k + 1) * d + c]) * (0.5 * dt[k]);
        let mut r_i0 = 0.0;
        if i0 > 0 {
            for k in 0..i0 {
                r_i0 += panel(k);
            }
        }
        let mut r = 0.0;
        for k in 0..t {
            if k >= i0 && k <= i1 {
                out[k * d + c] = if i0 > 0 { r - r_i0 } else { r };
            }
            if k + 1 < t {
                r += panel(k);
            }
        }
    }
}

/// VJP of [`cum_trapz_fwd`]. With `r̄[k] = v[k]` on `[i0, i1]` and, when `i0 > 0`,
/// `r̄[i0] -= Σ_{k=i0}^{i1} v[k]`: `p̄[j] = Σ_{k>j} r̄[k]`, then
/// `x̄[j] += 0.5·dt[j]·p̄[j]` and `x̄[j+1] += 0.5·dt[j]·p̄[j]`.
pub fn cum_trapz_vjp(
    v: &[f64],
    t: usize,
    d: usize,
    dt: &[f64],
    i0: usize,
    i1: usize,
    x_bar: &mut [f64],
) {
    for c in 0..d {
        let mut vsum = 0.0;
        if i0 > 0 {
            for k in i0..=i1 {
                vsum += v[k * d + c];
            }
        }
        let rbar = |k: usize| {
            let mut g = if k >= i0 && k <= i1 {
                v[k * d + c]
            } else {
                0.0
            };
            if i0 > 0 && k == i0 {
                g -= vsum;
            }
            g
        };
        let mut acc = 0.0;
        for j in (0..t.saturating_sub(1)).rev() {
            acc += rbar(j + 1);
            let g = 0.5 * dt[j] * acc;
            x_bar[j * d + c] += g;
            x_bar[(j + 1) * d + c] += g;
        }
    }
}

/// Summer2 flow midpoint (`midpoint`, `output.py:776-790`): `out[0] = (x[0] + x[0]) / 2`,
/// `out[i] = (x[i] + x[i-1]) / 2`. `out` is `t × d`.
pub fn midpoint_fwd(x: &[f64], t: usize, d: usize, out: &mut [f64]) {
    for k in 0..t {
        let p = k.saturating_sub(1);
        for c in 0..d {
            out[k * d + c] = (x[k * d + c] + x[p * d + c]) / 2.0;
        }
    }
}

/// VJP of [`midpoint_fwd`]: `x̄[0] += v[0]`; for `i ≥ 1`, `x̄[i] += v[i]/2` and
/// `x̄[i-1] += v[i]/2`.
pub fn midpoint_vjp(v: &[f64], t: usize, d: usize, x_bar: &mut [f64]) {
    for k in 0..t {
        for c in 0..d {
            if k == 0 {
                x_bar[c] += v[c];
            } else {
                let h = v[k * d + c] / 2.0;
                x_bar[k * d + c] += h;
                x_bar[(k - 1) * d + c] += h;
            }
        }
    }
}

/// Trapezoid panels (`integrate_intervals("trapezoid")`, `:813-818`):
/// `out[k] = (x[k] + x[k+1])·(0.5·dt[k])`. `out` is `(t-1) × d`.
pub fn trapz_panels_fwd(x: &[f64], t: usize, d: usize, dt: &[f64], out: &mut [f64]) {
    for k in 0..t.saturating_sub(1) {
        for c in 0..d {
            out[k * d + c] = (x[k * d + c] + x[(k + 1) * d + c]) * (0.5 * dt[k]);
        }
    }
}

/// VJP of [`trapz_panels_fwd`]: `x̄[k] += 0.5·dt[k]·v[k]`, `x̄[k+1] += 0.5·dt[k]·v[k]`.
pub fn trapz_panels_vjp(v: &[f64], t: usize, d: usize, dt: &[f64], x_bar: &mut [f64]) {
    for k in 0..t.saturating_sub(1) {
        for c in 0..d {
            let g = 0.5 * dt[k] * v[k * d + c];
            x_bar[k * d + c] += g;
            x_bar[(k + 1) * d + c] += g;
        }
    }
}

/// Simpson panels (`integrate_intervals("simpson")`, `:819-825`):
/// `out[m] = (dt0/3)·(x[2m] + 4·x[2m+1] + x[2m+2])`. `t` must be odd and at least 3; `out` is
/// `((t-1)/2) × d`.
pub fn simpson_panels_fwd(x: &[f64], t: usize, d: usize, dt0: f64, out: &mut [f64]) {
    for m in 0..(t - 1) / 2 {
        for c in 0..d {
            let y0 = x[2 * m * d + c];
            let y1 = x[(2 * m + 1) * d + c];
            let y2 = x[(2 * m + 2) * d + c];
            out[m * d + c] = (dt0 / 3.0) * (y0 + 4.0 * y1 + y2);
        }
    }
}

/// VJP of [`simpson_panels_fwd`], `c = dt0/3`: `x̄[2m] += c·v`, `x̄[2m+1] += 4c·v`,
/// `x̄[2m+2] += c·v`.
pub fn simpson_panels_vjp(v: &[f64], t: usize, d: usize, dt0: f64, x_bar: &mut [f64]) {
    let c0 = dt0 / 3.0;
    for m in 0..(t - 1) / 2 {
        for c in 0..d {
            let g = v[m * d + c];
            x_bar[2 * m * d + c] += c0 * g;
            x_bar[(2 * m + 1) * d + c] += 4.0 * c0 * g;
            x_bar[(2 * m + 2) * d + c] += c0 * g;
        }
    }
}

/// Trapezoid over the whole window (`integrate("trapezoid")`, `:845-850`):
/// `Σ_k (x[k] + x[k+1])·(0.5·dt[k])`, `k` ascending. `out` has length `d`.
pub fn trapz_total_fwd(x: &[f64], t: usize, d: usize, dt: &[f64], out: &mut [f64]) {
    for c in 0..d {
        let mut s = 0.0;
        for k in 0..t.saturating_sub(1) {
            s += (x[k * d + c] + x[(k + 1) * d + c]) * (0.5 * dt[k]);
        }
        out[c] = s;
    }
}

/// VJP of [`trapz_total_fwd`]: each panel gets `v` as in [`trapz_panels_vjp`].
pub fn trapz_total_vjp(v: &[f64], t: usize, d: usize, dt: &[f64], x_bar: &mut [f64]) {
    for k in 0..t.saturating_sub(1) {
        for c in 0..d {
            let g = 0.5 * dt[k] * v[c];
            x_bar[k * d + c] += g;
            x_bar[(k + 1) * d + c] += g;
        }
    }
}

/// Simpson weight of save index `k` out of `t` (odd): `[1, 4, 2, 4, …, 2, 4, 1]`.
pub fn simpson_weight(k: usize, t: usize) -> f64 {
    if k == 0 || k == t - 1 {
        1.0
    } else if k % 2 == 1 {
        4.0
    } else {
        2.0
    }
}

/// Simpson over the whole window (`integrate("simpson")`, `:851-859`):
/// `(dt0/3)·Σ_k w[k]·x[k]`. `out` has length `d`.
pub fn simpson_total_fwd(x: &[f64], t: usize, d: usize, dt0: f64, out: &mut [f64]) {
    for c in 0..d {
        let mut s = 0.0;
        for k in 0..t {
            s += simpson_weight(k, t) * x[k * d + c];
        }
        out[c] = (dt0 / 3.0) * s;
    }
}

/// VJP of [`simpson_total_fwd`]: `x̄[k] += (dt0/3)·w[k]·v`.
pub fn simpson_total_vjp(v: &[f64], t: usize, d: usize, dt0: f64, x_bar: &mut [f64]) {
    for k in 0..t {
        for c in 0..d {
            x_bar[k * d + c] += (dt0 / 3.0) * simpson_weight(k, t) * v[c];
        }
    }
}

/// Length of the `scratch` slice [`rolling_fwd`] and [`rolling_vjp`] need for `t` save times.
pub fn rolling_scratch_len(t: usize) -> usize {
    t + 1
}

/// Rolling sum or mean (`rolling`, `output.py:669-696`). With prefix sums `c[0] = 0`,
/// `c[k+1] = c[k] + x[k]`: `s[i] = c[hi[i]] - c[lo[i]]`; the mean divides by `max(counts[i], 1)`;
/// rows with `valid[i] == false` are NaN. `scratch` has [`rolling_scratch_len`] entries.
#[allow(clippy::too_many_arguments)]
pub fn rolling_fwd(
    x: &[f64],
    t: usize,
    d: usize,
    lo: &[u32],
    hi: &[u32],
    counts: &[u32],
    valid: &[bool],
    mean: bool,
    scratch: &mut [f64],
    out: &mut [f64],
) {
    for c in 0..d {
        scratch[0] = 0.0;
        for k in 0..t {
            scratch[k + 1] = scratch[k] + x[k * d + c];
        }
        for i in 0..t {
            let s = scratch[hi[i] as usize] - scratch[lo[i] as usize];
            out[i * d + c] = if !valid[i] {
                f64::NAN
            } else if mean {
                s / (counts[i].max(1) as f64)
            } else {
                s
            };
        }
    }
}

/// VJP of [`rolling_fwd`]: valid rows only, `g = v[i]` (mean: `/ max(counts[i], 1)`),
/// `c̄[hi[i]] += g`, `c̄[lo[i]] -= g`; then `x̄[k] += Σ_{m ≥ k+1} c̄[m]`. Invalid rows give zero.
#[allow(clippy::too_many_arguments)]
pub fn rolling_vjp(
    v: &[f64],
    t: usize,
    d: usize,
    lo: &[u32],
    hi: &[u32],
    counts: &[u32],
    valid: &[bool],
    mean: bool,
    scratch: &mut [f64],
    x_bar: &mut [f64],
) {
    for c in 0..d {
        scratch[..=t].fill(0.0);
        for i in 0..t {
            if !valid[i] {
                continue;
            }
            let g = if mean {
                v[i * d + c] / (counts[i].max(1) as f64)
            } else {
                v[i * d + c]
            };
            scratch[hi[i] as usize] += g;
            scratch[lo[i] as usize] -= g;
        }
        let mut acc = 0.0;
        for k in (0..t).rev() {
            acc += scratch[k + 1];
            x_bar[k * d + c] += acc;
        }
    }
}

/// Pointwise unary op (`algebra.apply_unary`): `out[i] = op(x[i])`.
pub fn unary_fwd(op: UnaryOp, x: &[f64], out: &mut [f64]) {
    for (o, &xi) in out.iter_mut().zip(x) {
        *o = apply_unary::<f64>(op, xi);
    }
}

/// VJP of [`unary_fwd`]: `x̄[i] += v[i]·op'(x[i])`.
pub fn unary_vjp(op: UnaryOp, x: &[f64], v: &[f64], x_bar: &mut [f64]) {
    for i in 0..x.len() {
        x_bar[i] += v[i] * unary_partial(op, x[i]).1;
    }
}

/// How the operands of a binary op are laid over a `rows × cols` result.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bcast {
    /// Both operands are `rows × cols`.
    Same,
    /// `a` has one element.
    AScalar,
    /// `b` has one element.
    BScalar,
    /// `a` has `cols` elements, repeated over rows.
    ARow,
    /// `b` has `cols` elements, repeated over rows.
    BRow,
    /// `a` has `rows` elements, repeated over columns.
    ACol,
    /// `b` has `rows` elements, repeated over columns.
    BCol,
}

impl Bcast {
    /// Index into `a` for result cell `(r, c)`.
    #[inline]
    pub fn ia(self, r: usize, c: usize, cols: usize) -> usize {
        match self {
            Bcast::AScalar => 0,
            Bcast::ARow => c,
            Bcast::ACol => r,
            _ => r * cols + c,
        }
    }

    /// Index into `b` for result cell `(r, c)`.
    #[inline]
    pub fn ib(self, r: usize, c: usize, cols: usize) -> usize {
        match self {
            Bcast::BScalar => 0,
            Bcast::BRow => c,
            Bcast::BCol => r,
            _ => r * cols + c,
        }
    }
}

/// Pointwise binary op with broadcasting (`algebra.apply_binary`). `out` is `rows × cols`.
pub fn binary_fwd(
    op: BinaryOp,
    bc: Bcast,
    rows: usize,
    cols: usize,
    a: &[f64],
    b: &[f64],
    out: &mut [f64],
) {
    for r in 0..rows {
        for c in 0..cols {
            out[r * cols + c] = apply_binary::<f64>(op, a[bc.ia(r, c, cols)], b[bc.ib(r, c, cols)]);
        }
    }
}

/// VJP of [`binary_fwd`]. A broadcast operand's cotangent is the sum over the repeated axis.
#[allow(clippy::too_many_arguments)]
pub fn binary_vjp(
    op: BinaryOp,
    bc: Bcast,
    rows: usize,
    cols: usize,
    a: &[f64],
    b: &[f64],
    v: &[f64],
    a_bar: &mut [f64],
    b_bar: &mut [f64],
) {
    for r in 0..rows {
        for c in 0..cols {
            let (ia, ib) = (bc.ia(r, c, cols), bc.ib(r, c, cols));
            let (_, da, db) = binary_partials(op, a[ia], b[ib]);
            let g = v[r * cols + c];
            a_bar[ia] += g * da;
            b_bar[ib] += g * db;
        }
    }
}

/// `hi[j] == ROW_ZERO`: the output row is 0.0 (spec cumulative-outputs.md section 3.4).
pub const ROW_ZERO: u32 = u32::MAX;
/// `lo[j] == ROW_NAN`: the output row is NaN.
pub const ROW_NAN: u32 = u32::MAX - 1;

/// Exact increments of a cumulative input: `out[j] = x[hi[j]] - x[lo[j]]` per column;
/// `hi[j] == ROW_ZERO` gives 0.0 and `lo[j] == ROW_NAN` gives NaN. `x` is `t × d` and `out` is
/// `hi.len() × d`.
pub fn row_diff_fwd(x: &[f64], d: usize, hi: &[u32], lo: &[u32], out: &mut [f64]) {
    for (j, (&h, &l)) in hi.iter().zip(lo).enumerate() {
        for c in 0..d {
            out[j * d + c] = if h == ROW_ZERO {
                0.0
            } else if l == ROW_NAN {
                f64::NAN
            } else {
                x[h as usize * d + c] - x[l as usize * d + c]
            };
        }
    }
}

/// VJP of [`row_diff_fwd`]: `x̄[hi] += v`, `x̄[lo] -= v` for every regular row (in row order,
/// columns inner).
pub fn row_diff_vjp(v: &[f64], d: usize, hi: &[u32], lo: &[u32], x_bar: &mut [f64]) {
    for (j, (&h, &l)) in hi.iter().zip(lo).enumerate() {
        if h == ROW_ZERO || l == ROW_NAN {
            continue;
        }
        for c in 0..d {
            let g = v[j * d + c];
            x_bar[h as usize * d + c] += g;
            x_bar[l as usize * d + c] -= g;
        }
    }
}
