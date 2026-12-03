//! Smooth Hermite interpolation: the `KnotDerivs` and `HermiteInterp` instructions (card H1,
//! `docs/specs/conditions-and-hermite.md` §3.4, §3.5).
//!
//! Forward is generic over [`Scalar`] and follows the reference module (`smooth.py`, summer4 commit
//! `fab4fa8`) operation by operation; reverse is hand-written in `f64`. `KnotDerivs` runs in the
//! run stage, once per draw, and allocates small scratch vectors; `HermiteInterp` never allocates.

use summer4_expr::hermite::{DynRule, sdiv};
use summer4_expr::kernels::apply_binary;
use summer4_expr::{BinaryOp, Scalar};

use super::interp::search_right;
use super::plan::Slot;

/// The six basis values of a segment, in the reference's term order:
/// `[y0, m0, c0, y1, m1, c1]` (the `c` entries are zero below order 2; `m` below order 1).
type Basis<T> = [T; 6];

fn basis_fwd<S: Scalar>(order: u8, u: S) -> Basis<S> {
    let c = S::cst;
    let z = c(0.0);
    match order {
        0 => [c(1.0) - u, z, z, u, z, z],
        1 => {
            let u2 = u * u;
            let u3 = u * u * u;
            [
                c(2.0) * u3 - c(3.0) * u2 + c(1.0),
                u3 - c(2.0) * u2 + u,
                z,
                c(3.0) * u2 - c(2.0) * u3,
                u3 - u2,
                z,
            ]
        }
        _ => {
            // JAX's `integer_pow` multiplication order: u³ = u·u², u⁴ = u²·u², u⁵ = u·u⁴.
            let u2 = u * u;
            let u3 = u * u2;
            let u4 = u2 * u2;
            let u5 = u * u4;
            [
                c(1.0) - c(10.0) * u3 + c(15.0) * u4 - c(6.0) * u5,
                u - c(6.0) * u3 + c(8.0) * u4 - c(3.0) * u5,
                c(0.5) * u2 - c(1.5) * u3 + c(1.5) * u4 - c(0.5) * u5,
                c(10.0) * u3 - c(15.0) * u4 + c(6.0) * u5,
                c(-4.0) * u3 + c(7.0) * u4 - c(3.0) * u5,
                c(0.5) * u3 - u4 + c(0.5) * u5,
            ]
        }
    }
}

/// Basis values and their `u`-derivatives (`f64`), for the reverse sweep.
fn basis_rev(order: u8, u: f64) -> (Basis<f64>, Basis<f64>) {
    let (u2, u3) = (u * u, u * u * u);
    match order {
        0 => (
            [1.0 - u, 0.0, 0.0, u, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        ),
        1 => (
            [
                2.0 * u3 - 3.0 * u2 + 1.0,
                u3 - 2.0 * u2 + u,
                0.0,
                3.0 * u2 - 2.0 * u3,
                u3 - u2,
                0.0,
            ],
            [
                6.0 * u2 - 6.0 * u,
                3.0 * u2 - 4.0 * u + 1.0,
                0.0,
                6.0 * u - 6.0 * u2,
                3.0 * u2 - 2.0 * u,
                0.0,
            ],
        ),
        _ => {
            let (u4, u5) = (u2 * u2, u * u2 * u2);
            (
                [
                    1.0 - 10.0 * u3 + 15.0 * u4 - 6.0 * u5,
                    u - 6.0 * u3 + 8.0 * u4 - 3.0 * u5,
                    0.5 * u2 - 1.5 * u3 + 1.5 * u4 - 0.5 * u5,
                    10.0 * u3 - 15.0 * u4 + 6.0 * u5,
                    -4.0 * u3 + 7.0 * u4 - 3.0 * u5,
                    0.5 * u3 - u4 + 0.5 * u5,
                ],
                [
                    -30.0 * u2 + 60.0 * u3 - 30.0 * u4,
                    1.0 - 18.0 * u2 + 32.0 * u3 - 15.0 * u4,
                    u - 4.5 * u2 + 6.0 * u3 - 2.5 * u4,
                    30.0 * u2 - 60.0 * u3 + 30.0 * u4,
                    -12.0 * u2 + 28.0 * u3 - 15.0 * u4,
                    1.5 * u2 - 4.0 * u3 + 2.5 * u4,
                ],
            )
        }
    }
}

/// `KnotDerivs` forward: for each column, the rule on `(xs, ys[·, k])`, then zero end
/// derivatives; `out[(o·n + i)·K + k]`.
pub(crate) fn knot_derivs_fwd<S: Scalar>(
    rule: &dyn DynRule,
    order: u8,
    xs: Slot,
    ys: Slot,
    out: Slot,
    ws: &mut [S],
) {
    let n = xs.n();
    let k = ys.n() / n;
    let o = order as usize;
    let xv: Vec<S> = (0..n).map(|i| ws[xs.at(i)]).collect();
    let mut yv = vec![S::cst(0.0); n];
    let mut dv = vec![S::cst(0.0); o * n];
    for c in 0..k {
        for (i, y) in yv.iter_mut().enumerate() {
            *y = ws[ys.at(i * k + c)];
        }
        S::rule_derivs(rule, &xv, &yv, order, &mut dv);
        for r in 0..o {
            dv[r * n] = S::cst(0.0);
            dv[r * n + n - 1] = S::cst(0.0);
            for i in 0..n {
                ws[out.at((r * n + i) * k + c)] = dv[r * n + i];
            }
        }
    }
}

/// `KnotDerivs` reverse: the rule's VJP per column; cotangents on the end derivatives are dropped.
pub(crate) fn knot_derivs_rev(
    rule: &dyn DynRule,
    order: u8,
    xs: Slot,
    ys: Slot,
    out: Slot,
    ws: &[f64],
    adj: &mut [f64],
) {
    let n = xs.n();
    let k = ys.n() / n;
    let o = order as usize;
    let xv: Vec<f64> = (0..n).map(|i| ws[xs.at(i)]).collect();
    let mut xb = vec![0.0; n];
    let mut yv = vec![0.0; n];
    let mut yb = vec![0.0; n];
    let mut dv = vec![0.0; o * n];
    let mut db = vec![0.0; o * n];
    for c in 0..k {
        for i in 0..n {
            yv[i] = ws[ys.at(i * k + c)];
        }
        for r in 0..o {
            for i in 0..n {
                dv[r * n + i] = ws[out.at((r * n + i) * k + c)];
                db[r * n + i] = adj[out.at((r * n + i) * k + c)];
            }
            db[r * n] = 0.0;
            db[r * n + n - 1] = 0.0;
        }
        xb.fill(0.0);
        yb.fill(0.0);
        rule.vjp(&xv, &yv, order, &dv, &db, &mut xb, &mut yb);
        for i in 0..n {
            adj[xs.at(i)] += xb[i];
            adj[ys.at(i * k + c)] += yb[i];
        }
    }
}

/// The segment of `x`: `idx = clamp(searchsorted_right(xs, x) − 1, 0, n − 2)`.
fn segment(n: usize, xs: impl Fn(usize) -> f64, x: f64) -> usize {
    (search_right(n, &xs, x) as isize - 1).clamp(0, n as isize - 2) as usize
}

/// `HermiteInterp` forward (`smooth.py` `Hermite.__call__`): clamp through `u`, no outer `where`.
pub(crate) fn interp_fwd<S: Scalar>(
    order: u8,
    x: Slot,
    xs: Slot,
    ys: Slot,
    d: Slot,
    out: Slot,
    ws: &mut [S],
) {
    let n = xs.n();
    let k = ys.n() / n;
    let xv = ws[x.at(0)];
    let idx = segment(n, |i| ws[xs.at(i)].re(), xv.re());
    let (x0, x1) = (ws[xs.at(idx)], ws[xs.at(idx + 1)]);
    let h = x1 - x0;
    let r = sdiv(xv - x0, h);
    let u = apply_binary(
        BinaryOp::Minimum,
        apply_binary(BinaryOp::Maximum, r, S::cst(0.0)),
        S::cst(1.0),
    );
    let b = basis_fwd(order, u);
    for c in 0..k {
        let y0 = ws[ys.at(idx * k + c)];
        let y1 = ws[ys.at((idx + 1) * k + c)];
        let f = match order {
            0 => y0 + u * (y1 - y0),
            1 => {
                let m0 = ws[d.at(idx * k + c)];
                let m1 = ws[d.at((idx + 1) * k + c)];
                b[0] * y0 + b[1] * h * m0 + b[3] * y1 + b[4] * h * m1
            }
            _ => {
                let m0 = ws[d.at(idx * k + c)];
                let m1 = ws[d.at((idx + 1) * k + c)];
                let c0 = ws[d.at((n + idx) * k + c)];
                let c1 = ws[d.at((n + idx + 1) * k + c)];
                b[0] * y0
                    + b[1] * h * m0
                    + b[2] * h * h * c0
                    + b[3] * y1
                    + b[4] * h * m1
                    + b[5] * h * h * c1
            }
        };
        ws[out.at(c)] = f;
    }
}

/// `HermiteInterp` reverse (spec §3.5). Inside `[0, 1]` (ends included) the true one-sided
/// derivative in `x` is used; JAX's `clip` would give half of it exactly at a knot.
#[allow(clippy::too_many_arguments)]
pub(crate) fn interp_rev(
    order: u8,
    x: Slot,
    xs: Slot,
    ys: Slot,
    d: Slot,
    out: Slot,
    ws: &[f64],
    adj: &mut [f64],
) {
    let n = xs.n();
    let k = ys.n() / n;
    let xv = ws[x.at(0)];
    let idx = segment(n, |i| ws[xs.at(i)], xv);
    let (x0, x1) = (ws[xs.at(idx)], ws[xs.at(idx + 1)]);
    let h = x1 - x0;
    let r = (xv - x0) / h;
    let inside = (0.0..=1.0).contains(&r);
    let u = if r.is_nan() { r } else { r.clamp(0.0, 1.0) };
    let (b, bd) = basis_rev(order, u);
    let (mut g_u_all, mut g_h_all) = (0.0, 0.0);
    for c in 0..k {
        let v = adj[out.at(c)];
        let y0 = ws[ys.at(idx * k + c)];
        let y1 = ws[ys.at((idx + 1) * k + c)];
        adj[ys.at(idx * k + c)] += v * b[0];
        adj[ys.at((idx + 1) * k + c)] += v * b[3];
        let (mut m0, mut m1, mut c0, mut c1) = (0.0, 0.0, 0.0, 0.0);
        if order >= 1 {
            m0 = ws[d.at(idx * k + c)];
            m1 = ws[d.at((idx + 1) * k + c)];
            adj[d.at(idx * k + c)] += v * b[1] * h;
            adj[d.at((idx + 1) * k + c)] += v * b[4] * h;
        }
        if order >= 2 {
            c0 = ws[d.at((n + idx) * k + c)];
            c1 = ws[d.at((n + idx + 1) * k + c)];
            adj[d.at((n + idx) * k + c)] += v * b[2] * h * h;
            adj[d.at((n + idx + 1) * k + c)] += v * b[5] * h * h;
        }
        let coef = [y0, h * m0, h * h * c0, y1, h * m1, h * h * c1];
        let g_u: f64 = (0..6).map(|i| bd[i] * coef[i]).sum::<f64>() * v;
        let g_h = v * (b[1] * m0 + b[4] * m1 + 2.0 * h * (b[2] * c0 + b[5] * c1));
        g_u_all += g_u;
        g_h_all += g_h;
    }
    // Every column shares `u` and `h`, so the sums can be applied once.
    adj[xs.at(idx)] -= g_h_all;
    adj[xs.at(idx + 1)] += g_h_all;
    if inside {
        adj[x.at(0)] += g_u_all / h;
        adj[xs.at(idx)] += g_u_all * (r - 1.0) / h;
        adj[xs.at(idx + 1)] += -g_u_all * r / h;
    }
}
