//! Forward interpreter entry points, generic over [`Scalar`] (spec §5.0-§5.13): `Tape::forward`
//! dispatches between the fast kernels and the reference interpreter (`reference.rs`). Never
//! allocates.

use summer4_expr::kernels::{apply_binary, apply_unary};
use summer4_expr::{BinaryOp, Scalar, UnaryOp};

use super::instr::{CmpOp, Instr};
use super::matvec;
use super::plan::{Run, Tape};
use super::slices::{Arg, arg, arg_ro, split_out, split_rw};

/// `a / b` with an exact primal (`f64` division): num-dual's `/` multiplies by a reciprocal,
/// which can differ from `f64` division in the last bit.
pub(crate) fn sdiv<S: Scalar>(a: S, b: S) -> S {
    let (x, y) = (a.re(), b.re());
    S::chain2(a, b, x / y, 1.0 / y, -x / (y * y))
}

pub(crate) fn cmp(op: CmpOp, a: f64, b: f64) -> bool {
    match op {
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
    }
}

/// Row index of a `Lookup` (spec §5.6): `trunc` to `i32` (NaN gives 0), then clamp, or wrap
/// negative indices once; `None` means out of range (a NaN row).
pub(crate) fn lookup_row(index: f64, rows: usize, clamp: bool) -> Option<usize> {
    let i = index.trunc() as i32 as i64;
    let rows = rows as i64;
    if clamp {
        return Some(i.clamp(0, rows - 1) as usize);
    }
    let j = if i < 0 { i + rows } else { i };
    (0..rows).contains(&j).then_some(j as usize)
}

/// Element `i` of an operand.
#[inline(always)]
fn at<S: Copy>(a: &Arg<'_, S>, i: usize) -> S {
    match a {
        Arg::Full(v) => v[i],
        Arg::Splat(s) => *s,
    }
}

/// An operand over `n` elements from a bare slice (`Splat` for a single value with `n > 1`).
#[inline(always)]
fn arg_of<S: Copy>(v: &[S], n: usize) -> Arg<'_, S> {
    if v.len() == 1 && n > 1 {
        Arg::Splat(v[0])
    } else {
        Arg::Full(v)
    }
}

/// `out[i] = f(a_i, b_i)`, with the four `Full`/`Splat` combinations as separate loops.
#[inline(always)]
fn zip2<S: Scalar>(a: Arg<'_, S>, b: Arg<'_, S>, out: &mut [S], f: impl Fn(S, S) -> S) {
    match (a, b) {
        (Arg::Full(a), Arg::Full(b)) => {
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                *o = f(x, y);
            }
        }
        (Arg::Full(a), Arg::Splat(y)) => {
            for (o, &x) in out.iter_mut().zip(a) {
                *o = f(x, y);
            }
        }
        (Arg::Splat(x), Arg::Full(b)) => {
            for (o, &y) in out.iter_mut().zip(b) {
                *o = f(x, y);
            }
        }
        (Arg::Splat(x), Arg::Splat(y)) => out.fill(f(x, y)),
    }
}

#[inline(always)]
fn map1<S: Scalar>(x: &[S], out: &mut [S], f: impl Fn(S) -> S) {
    for (o, &v) in out.iter_mut().zip(x) {
        *o = f(v);
    }
}

/// The op is matched outside the loops and passed as a literal inside them, so the compiler folds
/// each arm (and drops the unused partials in the `f64` forward).
fn binary_fast<S: Scalar>(op: BinaryOp, a: Arg<'_, S>, b: Arg<'_, S>, out: &mut [S]) {
    match op {
        BinaryOp::Add => zip2(a, b, out, |x, y| x + y),
        BinaryOp::Sub => zip2(a, b, out, |x, y| x - y),
        BinaryOp::Mul => zip2(a, b, out, |x, y| x * y),
        BinaryOp::Div => zip2(a, b, out, |x, y| apply_binary(BinaryOp::Div, x, y)),
        BinaryOp::Pow => zip2(a, b, out, |x, y| apply_binary(BinaryOp::Pow, x, y)),
        BinaryOp::Maximum => zip2(a, b, out, |x, y| apply_binary(BinaryOp::Maximum, x, y)),
        BinaryOp::Minimum => zip2(a, b, out, |x, y| apply_binary(BinaryOp::Minimum, x, y)),
    }
}

fn unary_fast<S: Scalar>(op: UnaryOp, x: &[S], out: &mut [S]) {
    match op {
        UnaryOp::Neg => map1(x, out, |v| apply_unary(UnaryOp::Neg, v)),
        UnaryOp::Exp => map1(x, out, |v| apply_unary(UnaryOp::Exp, v)),
        UnaryOp::Log => map1(x, out, |v| apply_unary(UnaryOp::Log, v)),
        UnaryOp::Abs => map1(x, out, |v| apply_unary(UnaryOp::Abs, v)),
        UnaryOp::Tanh => map1(x, out, |v| apply_unary(UnaryOp::Tanh, v)),
        UnaryOp::Sqrt => map1(x, out, |v| apply_unary(UnaryOp::Sqrt, v)),
        UnaryOp::Floor => map1(x, out, |v| apply_unary(UnaryOp::Floor, v)),
        UnaryOp::Sin => map1(x, out, |v| apply_unary(UnaryOp::Sin, v)),
        UnaryOp::Cos => map1(x, out, |v| apply_unary(UnaryOp::Cos, v)),
    }
}

// `d = d - x` (not `-=`) keeps the reference arm's exact expression for every `Scalar`.
#[allow(clippy::assign_op_pattern)]
/// `dy[idx[k]] -= vals[k]` (`neg`) or `+= vals[k]` in ascending `k`; per run when `runs` is
/// present (a run's targets are distinct and runs ascend, so every target accumulates in the
/// reference's order).
fn scatter<S: Scalar>(
    dy: &mut [S],
    vals: Arg<'_, S>,
    idx: &[u32],
    runs: Option<&[Run]>,
    neg: bool,
) {
    match (runs, vals) {
        (Some(runs), Arg::Full(v)) => {
            for r in runs {
                let (k0, j0, len) = (r.k0 as usize, r.j0 as usize, r.len as usize);
                let d = &mut dy[j0..j0 + len];
                let v = &v[k0..k0 + len];
                if neg {
                    for (d, &x) in d.iter_mut().zip(v) {
                        *d = *d - x;
                    }
                } else {
                    for (d, &x) in d.iter_mut().zip(v) {
                        *d += x;
                    }
                }
            }
        }
        (Some(runs), Arg::Splat(x)) => {
            for r in runs {
                let d = &mut dy[r.j0 as usize..(r.j0 + r.len) as usize];
                if neg {
                    for d in d.iter_mut() {
                        *d = *d - x;
                    }
                } else {
                    for d in d.iter_mut() {
                        *d += x;
                    }
                }
            }
        }
        (None, vals) => {
            for (k, &j) in idx.iter().enumerate() {
                let v = at(&vals, k);
                let d = &mut dy[j as usize];
                if neg {
                    *d = *d - v;
                } else {
                    *d += v;
                }
            }
        }
    }
}

/// The gather source of a flow: index array, its runs, and `y`.
type Gather<'a, S> = (&'a [u32], Option<&'a [Run]>, &'a [S]);

#[allow(clippy::assign_op_pattern)]
/// `mass[e] = rate_e * y[gather[e]]` (or `rate_e`), then `* weight_e` when present: the shared
/// first steps of `FlowMass` and `FlowAccum`.
fn flow_mass<S: Scalar>(
    mass: &mut [S],
    rate: Arg<'_, S>,
    gather: Option<Gather<'_, S>>,
    weight: Option<Arg<'_, S>>,
) {
    match gather {
        Some((_, Some(runs), y)) => {
            for r in runs {
                let (k0, j0, len) = (r.k0 as usize, r.j0 as usize, r.len as usize);
                let o = &mut mass[k0..k0 + len];
                let yv = &y[j0..j0 + len];
                match rate {
                    Arg::Full(rv) => {
                        for ((o, &r), &y) in o.iter_mut().zip(&rv[k0..k0 + len]).zip(yv) {
                            *o = r * y;
                        }
                    }
                    Arg::Splat(r) => {
                        for (o, &y) in o.iter_mut().zip(yv) {
                            *o = r * y;
                        }
                    }
                }
            }
        }
        Some((g, None, y)) => {
            for (e, (o, &j)) in mass.iter_mut().zip(g).enumerate() {
                *o = at(&rate, e) * y[j as usize];
            }
        }
        None => match rate {
            Arg::Full(rv) => mass.copy_from_slice(&rv[..mass.len()]),
            Arg::Splat(r) => mass.fill(r),
        },
    }
    match weight {
        Some(Arg::Full(wv)) => {
            for (o, &w) in mass.iter_mut().zip(wv) {
                *o = *o * w;
            }
        }
        Some(Arg::Splat(w)) => {
            for o in mass.iter_mut() {
                *o = *o * w;
            }
        }
        None => {}
    }
}

impl Tape {
    /// Run the tape forward (the fast interpreter when [`Tape::takes_fast_path`], else the
    /// reference one). Inputs must already be written into `ws` (see [`Tape::new_ws`]). Both give
    /// exactly the same values.
    pub fn forward<S: Scalar>(&self, ws: &mut [S]) {
        if !self.takes_fast_path() {
            return self.forward_reference(ws);
        }
        for (i, ins) in self.instrs.iter().enumerate() {
            #[cfg(feature = "tape-profile")]
            super::profile::timed(ins, false, || self.forward_one_fast(i, ins, ws));
            #[cfg(not(feature = "tape-profile"))]
            self.forward_one_fast(i, ins, ws);
        }
    }

    /// One instruction through the fast interpreter: slice kernels doing the same operations in
    /// the same order as the reference arm, so the values are exactly equal. Instructions whose
    /// slots break the layout invariant (`!info.fast_ok[i]`), and instructions without a fast
    /// arm, run the reference arm.
    fn forward_one_fast<S: Scalar>(&self, i: usize, ins: &Instr, ws: &mut [S]) {
        if !self.info.fast_ok[i] {
            return self.forward_one_ref(ins, ws);
        }
        let p = &self.pools;
        match ins {
            Instr::Unary { op, x, out } => {
                let (lo, o) = split_out(ws, *out);
                unary_fast(*op, &lo[x.range()], o);
            }
            Instr::Binary { op, a, b, out } => {
                let n = out.n();
                let (lo, o) = split_out(ws, *out);
                binary_fast(*op, arg(lo, *a, n), arg(lo, *b, n), o);
            }
            Instr::Copy { src, out } => {
                let (lo, o) = split_out(ws, *out);
                let a = src.off as usize;
                o.copy_from_slice(&lo[a..a + o.len()]);
            }
            Instr::Stack { xs, out } => {
                let (lo, o) = split_out(ws, *out);
                let mut at = 0;
                for x in xs.iter() {
                    o[at..at + x.n()].copy_from_slice(&lo[x.range()]);
                    at += x.n();
                }
            }
            Instr::Zero { out } => ws[out.range()].fill(S::cst(0.0)),
            Instr::Gather { x, idx, out } => {
                let (lo, o) = split_out(ws, *out);
                let xs = &lo[x.range()];
                match p.runs(*idx) {
                    Some(runs) => {
                        for r in runs {
                            let (k0, j0, len) = (r.k0 as usize, r.j0 as usize, r.len as usize);
                            o[k0..k0 + len].copy_from_slice(&xs[j0..j0 + len]);
                        }
                    }
                    None => {
                        for (o, &j) in o.iter_mut().zip(p.idx[idx.0 as usize].iter()) {
                            *o = xs[j as usize];
                        }
                    }
                }
            }
            Instr::GatherSum { x, idx, out } => {
                let (lo, o) = split_out(ws, *out);
                let xs = &lo[x.range()];
                let mut s = S::cst(0.0);
                for &j in p.idx[idx.0 as usize].iter() {
                    s += xs[j as usize];
                }
                o[0] = s;
            }
            Instr::Sum { x, out } => {
                let (lo, o) = split_out(ws, *out);
                let mut s = S::cst(0.0);
                for &v in &lo[x.range()] {
                    s += v;
                }
                o[0] = s;
            }
            Instr::Mean { x, out } => {
                let (lo, o) = split_out(ws, *out);
                let mut s = S::cst(0.0);
                for &v in &lo[x.range()] {
                    s += v;
                }
                o[0] = sdiv(s, S::cst(x.n() as f64));
            }
            Instr::SegmentSum { x, ids, out } => {
                let ids_len = p.codes[ids.0 as usize].len();
                match p.code_runs_of(*ids) {
                    Some(runs) if x.n() == ids_len => {
                        let (lo, o) = split_out(ws, *out);
                        let xs = &lo[x.range()];
                        o.fill(S::cst(0.0));
                        for r in runs {
                            let (k0, j0, len) = (r.k0 as usize, r.j0 as usize, r.len as usize);
                            for (o, &v) in o[j0..j0 + len].iter_mut().zip(&xs[k0..k0 + len]) {
                                *o += v;
                            }
                        }
                    }
                    _ => self.forward_one_ref(ins, ws),
                }
            }
            Instr::ScatterAdd { dy, vals, idx, neg } => {
                let (ro, d, _) = split_rw(ws, *dy, None);
                let ix = &p.idx[idx.0 as usize];
                scatter(d, arg_ro(&ro, *vals, ix.len()), ix, p.runs(*idx), *neg);
            }
            Instr::MaskSelect {
                mask,
                new,
                prev,
                out,
            } => {
                let mask = &p.masks[mask.0 as usize];
                let n = mask.len();
                let (lo, o) = split_out(ws, *out);
                match (arg(lo, *new, n), arg(lo, *prev, n)) {
                    (Arg::Full(a), Arg::Full(b)) => {
                        for (((o, &m), &a), &b) in o.iter_mut().zip(mask.iter()).zip(a).zip(b) {
                            *o = if m { a } else { b };
                        }
                    }
                    (Arg::Full(a), Arg::Splat(b)) => {
                        for ((o, &m), &a) in o.iter_mut().zip(mask.iter()).zip(a) {
                            *o = if m { a } else { b };
                        }
                    }
                    (Arg::Splat(a), Arg::Full(b)) => {
                        for ((o, &m), &b) in o.iter_mut().zip(mask.iter()).zip(b) {
                            *o = if m { a } else { b };
                        }
                    }
                    (Arg::Splat(a), Arg::Splat(b)) => {
                        for (o, &m) in o.iter_mut().zip(mask.iter()) {
                            *o = if m { a } else { b };
                        }
                    }
                }
            }
            Instr::MaskedScale { mask, x, s, out } => {
                let mask = &p.masks[mask.0 as usize];
                let (lo, o) = split_out(ws, *out);
                let s = lo[s.off as usize];
                for ((o, &m), &v) in o.iter_mut().zip(mask.iter()).zip(&lo[x.range()]) {
                    *o = if m { v * s } else { v };
                }
            }
            Instr::MulChain {
                x,
                factors,
                mids,
                out,
            } => {
                let n = out.n();
                let k_last = factors.len() - 1;
                for (k, fac) in factors.iter().enumerate() {
                    let src = if k == 0 { *x } else { mids[k - 1] };
                    let dst = if k == k_last { *out } else { mids[k] };
                    let (lo, o) = split_out(ws, dst);
                    let pv = &lo[src.range()];
                    let fa = arg(lo, fac.f, n);
                    match fac.mask {
                        None => binary_fast(BinaryOp::Mul, Arg::Full(pv), fa, o),
                        Some(mid) => {
                            let mask = &p.masks[mid.0 as usize];
                            match fa {
                                Arg::Full(fv) => {
                                    for (((o, &m), &pe), &fe) in
                                        o.iter_mut().zip(mask.iter()).zip(pv).zip(fv)
                                    {
                                        *o = if m { pe * fe } else { pe };
                                    }
                                }
                                Arg::Splat(fs) => {
                                    for ((o, &m), &pe) in o.iter_mut().zip(mask.iter()).zip(pv) {
                                        *o = if m { pe * fs } else { pe };
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Instr::Where { c, a, b, out } => {
                let n = out.n();
                let (lo, o) = split_out(ws, *out);
                let (c, a, b) = (arg(lo, *c, n), arg(lo, *a, n), arg(lo, *b, n));
                for (i, o) in o.iter_mut().enumerate() {
                    *o = if at(&c, i).re() != 0.0 {
                        at(&a, i)
                    } else {
                        at(&b, i)
                    };
                }
            }
            Instr::FlowMass {
                rate,
                src,
                y,
                weight,
                out,
            } => {
                let n = out.n();
                let (lo, o) = split_out(ws, *out);
                let gather = src.map(|s| (&p.idx[s.0 as usize][..], p.runs(s), &lo[y.range()]));
                flow_mass(o, arg(lo, *rate, n), gather, Some(arg(lo, *weight, n)));
            }
            Instr::FlowAccum {
                rate,
                gather,
                y,
                weight,
                minus,
                plus,
                dy,
                mass,
            } => {
                let n = mass.n();
                let (ro, d, m) = split_rw(ws, *dy, Some(*mass));
                let g = gather.map(|s| (&p.idx[s.0 as usize][..], p.runs(s), ro.get(*y)));
                flow_mass(
                    m,
                    arg_ro(&ro, *rate, n),
                    g,
                    weight.map(|w| arg_ro(&ro, w, n)),
                );
                if let Some(mi) = minus {
                    let ix = &p.idx[mi.0 as usize];
                    scatter(d, arg_of(m, ix.len()), ix, p.runs(*mi), true);
                }
                if let Some(pl) = plus {
                    let ix = &p.idx[pl.0 as usize];
                    scatter(d, arg_of(m, ix.len()), ix, p.runs(*pl), false);
                }
            }
            Instr::MatVec { m, x, k, out } => {
                let k = *k as usize;
                let (lo, o) = split_out(ws, *out);
                let (ms, xs) = (&lo[m.range()], &lo[x.range()]);
                for (o, row) in o.iter_mut().zip(ms.chunks_exact(k)) {
                    let mut s = S::cst(0.0);
                    for (&a, &b) in row.iter().zip(xs) {
                        s += a * b;
                    }
                    *o = s;
                }
            }
            Instr::MatVecT { mt, x, k, out, .. } => {
                let k = *k as usize;
                let (lo, o) = split_out(ws, *out);
                let (mts, xs) = (&lo[mt.range()], &lo[x.range()]);
                if self.matvec_blocked && matvec::matvec_t_fwd(mts, xs, o, k) {
                    return;
                }
                o.fill(S::cst(0.0));
                for (col, &xj) in mts.chunks_exact(k).zip(xs) {
                    for (o, &c) in o.iter_mut().zip(col) {
                        *o += c * xj;
                    }
                }
            }
            Instr::Transpose { m, k, out } => {
                let k = *k as usize;
                let (lo, o) = split_out(ws, *out);
                let ms = &lo[m.range()];
                for (i, row) in ms.chunks_exact(k).enumerate() {
                    for (j, &v) in row.iter().enumerate() {
                        o[j * k + i] = v;
                    }
                }
            }
            _ => self.forward_one_ref(ins, ws),
        }
    }
}
