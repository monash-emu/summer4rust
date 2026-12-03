//! Interpolation kernels shared by `Interp` and `TableInterp` (spec §5.3-§5.5), written over
//! accessor closures so knots can live in the workspace or in a pool.
#![allow(clippy::too_many_arguments)]

use summer4_expr::kernels::apply_unary;
use summer4_expr::{InterpKind, Scalar, UnaryOp};

use super::forward::sdiv;

/// `np.spacing(np.finfo(float64).eps)` = 2^-104: `jnp.interp` treats a smaller knot gap as zero.
const DX_EPS: f64 = 4.930_380_657_631_324e-32;

/// What a reverse accumulation targets.
#[derive(Clone, Copy)]
pub(crate) enum Wrt {
    /// Knot positions `xp[i]`.
    Xp,
    /// Knot values `fp[i]` (flat row-major index).
    Fp,
    /// The argument.
    X,
}

/// `searchsorted(xp, x, side="right")`: the number of `xp[j] <= x`. A NaN argument counts as
/// larger than every knot (NaN sorts last in JAX).
pub(crate) fn search_right(n: usize, xp: &impl Fn(usize) -> f64, x: f64) -> usize {
    if x.is_nan() {
        return n;
    }
    let (mut lo, mut hi) = (0, n);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if xp(mid) <= x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Sigmoid blend constants: `(offset, scale)` of `_norm_sigmoid` (`compiled.py:222`).
fn sig_consts(s: f64) -> (f64, f64) {
    let off = 1.0 / (1.0 + (s * (0.5 - 0.0)).exp());
    (off, 1.0 / (1.0 - off * 2.0))
}

fn g_f64(s: f64, u: f64) -> f64 {
    1.0 / (1.0 + (s * (0.5 - u)).exp())
}

fn g_scalar<S: Scalar>(s: f64, u: S) -> S {
    let e = apply_unary(UnaryOp::Exp, S::cst(s) * (S::cst(0.5) - u));
    sdiv(S::cst(1.0), S::cst(1.0) + e)
}

/// Forward interpolation. `n` knots, `k` columns; `fp` has `n * k` entries (`(n + 1) * k` for
/// `Step`). Writes `k` values through `out`.
pub(crate) fn fwd<S: Scalar>(
    kind: InterpKind,
    sharp: f64,
    n: usize,
    k: usize,
    xp: impl Fn(usize) -> S,
    fp: impl Fn(usize) -> S,
    x: S,
    mut out: impl FnMut(usize, S),
) {
    let xr = x.re();
    let xpr = |i: usize| xp(i).re();
    match kind {
        InterpKind::Step => {
            let j = search_right(n, &xpr, xr);
            for c in 0..k {
                out(c, fp(j * k + c));
            }
        }
        InterpKind::Linear => {
            if n == 1 {
                for c in 0..k {
                    out(c, fp(c));
                }
                return;
            }
            let i = search_right(n, &xpr, xr).clamp(1, n - 1);
            let x0 = xp(i - 1);
            let dx = xp(i) - x0;
            let delta = x - x0;
            let dx0 = dx.re().abs() <= DX_EPS;
            for c in 0..k {
                let lo = fp((i - 1) * k + c);
                let d = fp(i * k + c) - lo;
                let mut f = if dx0 { lo } else { lo + sdiv(delta, dx) * d };
                if xr < xpr(0) {
                    f = fp(c);
                }
                if xr > xpr(n - 1) {
                    f = fp((n - 1) * k + c);
                }
                out(c, f);
            }
        }
        InterpKind::Sigmoidal => {
            if n < 2 {
                for c in 0..k {
                    out(c, fp(c));
                }
                return;
            }
            let (off, sc) = sig_consts(sharp);
            let idx = (search_right(n, &xpr, xr) as isize - 1).clamp(0, n as isize - 2) as usize;
            let x0 = xp(idx);
            let x1 = xp(idx + 1);
            let rel = sdiv(x - x0, x1 - x0);
            let b = (g_scalar(sharp, rel) - S::cst(off)) * S::cst(sc);
            for c in 0..k {
                let y0 = fp(idx * k + c);
                let y1 = fp((idx + 1) * k + c);
                let inner = y0 + b * (y1 - y0);
                let f = if xr <= xpr(0) {
                    fp(c)
                } else if xr >= xpr(n - 1) {
                    fp((n - 1) * k + c)
                } else {
                    inner
                };
                out(c, f);
            }
        }
    }
}

/// Reverse of [`fwd`]: `v(c)` is the output cotangent of column `c`; each contribution is
/// reported through `acc(target, index, value)` (`index` is flat into `xp` / `fp`, unused for `X`).
pub(crate) fn rev(
    kind: InterpKind,
    sharp: f64,
    n: usize,
    k: usize,
    xp: impl Fn(usize) -> f64,
    fp: impl Fn(usize) -> f64,
    x: f64,
    v: impl Fn(usize) -> f64,
    mut acc: impl FnMut(Wrt, usize, f64),
) {
    match kind {
        InterpKind::Step => {
            let j = search_right(n, &xp, x);
            for c in 0..k {
                acc(Wrt::Fp, j * k + c, v(c));
            }
        }
        InterpKind::Linear => {
            if n == 1 {
                for c in 0..k {
                    acc(Wrt::Fp, c, v(c));
                }
                return;
            }
            let i = search_right(n, &xp, x).clamp(1, n - 1);
            let dx = xp(i) - xp(i - 1);
            let delta = x - xp(i - 1);
            let r = delta / dx;
            let dx0 = dx.abs() <= DX_EPS;
            for c in 0..k {
                let vc = v(c);
                if x < xp(0) {
                    acc(Wrt::Fp, c, vc);
                } else if x > xp(n - 1) {
                    acc(Wrt::Fp, (n - 1) * k + c, vc);
                } else if dx0 {
                    acc(Wrt::Fp, (i - 1) * k + c, vc);
                } else {
                    let d = fp(i * k + c) - fp((i - 1) * k + c);
                    acc(Wrt::Fp, (i - 1) * k + c, vc * (1.0 - r));
                    acc(Wrt::Fp, i * k + c, vc * r);
                    acc(Wrt::X, 0, vc * d / dx);
                    acc(Wrt::Xp, i - 1, vc * d * (r - 1.0) / dx);
                    acc(Wrt::Xp, i, -vc * d * r / dx);
                }
            }
        }
        InterpKind::Sigmoidal => {
            if n < 2 {
                for c in 0..k {
                    acc(Wrt::Fp, c, v(c));
                }
                return;
            }
            let (off, sc) = sig_consts(sharp);
            let idx = (search_right(n, &xp, x) as isize - 1).clamp(0, n as isize - 2) as usize;
            let (x0, x1) = (xp(idx), xp(idx + 1));
            let rel = (x - x0) / (x1 - x0);
            let g = g_f64(sharp, rel);
            let b = (g - off) * sc;
            for c in 0..k {
                let vc = v(c);
                if x <= xp(0) {
                    acc(Wrt::Fp, c, vc);
                } else if x >= xp(n - 1) {
                    acc(Wrt::Fp, (n - 1) * k + c, vc);
                } else {
                    let y0 = fp(idx * k + c);
                    let y1 = fp((idx + 1) * k + c);
                    acc(Wrt::Fp, idx * k + c, vc * (1.0 - b));
                    acc(Wrt::Fp, (idx + 1) * k + c, vc * b);
                    let gb = vc * (y1 - y0) * sc * sharp * g * (1.0 - g);
                    let w = x1 - x0;
                    acc(Wrt::X, 0, gb / w);
                    acc(Wrt::Xp, idx, gb * (rel - 1.0) / w);
                    acc(Wrt::Xp, idx + 1, -gb * rel / w);
                }
            }
        }
    }
}
