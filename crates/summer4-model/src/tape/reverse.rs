//! Reverse sweep (spec §5, perf-phase-a.md section 7): `Tape::reverse` dispatches between the fast
//! kernels and the reference interpreter (`reference.rs`), which holds the per-instruction
//! vector-Jacobian products in `f64`. Never allocates.
//!
//! `ws` is a forward workspace (from `forward::<f64>`); `adj` has the workspace's length and is
//! seeded at the outputs by the caller. Adjoints accumulate (`+=`) into every operand slot,
//! inputs and constants included. Output adjoints are read, never cleared (except the private
//! scratch of `Call`, `DynSplit` and `InitY0`).
//!
//! The fast interpreter skips instructions that depend on no input (`info.instr_active`) and
//! never accumulates into an inactive operand, so adjoints of inactive slots are left stale:
//! callers zero only the active ranges (`Tape::zero_active_adj`) and read only active slots.
//! Every active adjoint is exactly (bit for bit, NaN to NaN) what the reference computes, because
//! each target receives the same additions in the same order: one pass per operand, with passes
//! only where the targets cannot alias (otherwise the reference arm runs).

use summer4_expr::kernels::{binary, unary};
use summer4_expr::{BinaryOp, UnaryOp};

use super::instr::Instr;
use super::matvec;
use super::plan::{IdxId, Run, Slot, Tape};
use super::slices::{Arg, arg, partial_overlap, split_rw};

/// Element `i` of an operand.
#[inline(always)]
fn at(a: &Arg<'_, f64>, i: usize) -> f64 {
    match a {
        Arg::Full(v) => v[i],
        Arg::Splat(s) => *s,
    }
}

/// Whether an operand slot of an `n`-element instruction is a broadcast value.
#[inline(always)]
fn is_splat(s: Slot, n: usize) -> bool {
    s.len == 1 && n > 1
}

/// Whether two slots share no element.
fn disjoint(a: Slot, b: Slot) -> bool {
    a.len == 0 || b.len == 0 || a.off + a.len <= b.off || b.off + b.len <= a.off
}

/// `tgt[i] += v[i] * f(a_i, b_i)`; with a broadcast target, one sequential sum into `tgt[0]`
/// in element order (exactly the reference's repeated `+=`).
#[inline(always)]
fn acc2(
    tgt: &mut [f64],
    splat: bool,
    v: &[f64],
    a: Arg<'_, f64>,
    b: Arg<'_, f64>,
    f: impl Fn(f64, f64) -> f64,
) {
    if splat {
        let mut s = tgt[0];
        for (i, &vi) in v.iter().enumerate() {
            s += vi * f(at(&a, i), at(&b, i));
        }
        tgt[0] = s;
        return;
    }
    match (a, b) {
        (Arg::Full(a), Arg::Full(b)) => {
            for (((t, &vi), &x), &y) in tgt.iter_mut().zip(v).zip(a).zip(b) {
                *t += vi * f(x, y);
            }
        }
        (Arg::Full(a), Arg::Splat(y)) => {
            for ((t, &vi), &x) in tgt.iter_mut().zip(v).zip(a) {
                *t += vi * f(x, y);
            }
        }
        (Arg::Splat(x), Arg::Full(b)) => {
            for ((t, &vi), &y) in tgt.iter_mut().zip(v).zip(b) {
                *t += vi * f(x, y);
            }
        }
        (Arg::Splat(x), Arg::Splat(y)) => {
            for (t, &vi) in tgt.iter_mut().zip(v) {
                *t += vi * f(x, y);
            }
        }
    }
}

/// One operand's pass of a `Binary`: the partial is chosen by a `match` outside the loop.
fn bin_pass(
    op: BinaryOp,
    wrt_b: bool,
    tgt: &mut [f64],
    splat: bool,
    v: &[f64],
    a: Arg<'_, f64>,
    b: Arg<'_, f64>,
) {
    macro_rules! go {
        ($o:expr) => {
            if wrt_b {
                acc2(tgt, splat, v, a, b, |x, y| binary($o, x, y).2)
            } else {
                acc2(tgt, splat, v, a, b, |x, y| binary($o, x, y).1)
            }
        };
    }
    match op {
        BinaryOp::Add => go!(BinaryOp::Add),
        BinaryOp::Sub => go!(BinaryOp::Sub),
        BinaryOp::Mul => go!(BinaryOp::Mul),
        BinaryOp::Div => go!(BinaryOp::Div),
        BinaryOp::Pow => go!(BinaryOp::Pow),
        BinaryOp::Maximum => go!(BinaryOp::Maximum),
        BinaryOp::Minimum => go!(BinaryOp::Minimum),
    }
}

#[inline(always)]
fn un_loop(tgt: &mut [f64], v: &[f64], x: &[f64], f: impl Fn(f64) -> f64) {
    for ((t, &vi), &xi) in tgt.iter_mut().zip(v).zip(x) {
        *t += vi * f(xi);
    }
}

fn unary_pass(op: UnaryOp, tgt: &mut [f64], v: &[f64], x: &[f64]) {
    macro_rules! go {
        ($o:expr) => {
            un_loop(tgt, v, x, |xi| unary($o, xi).1)
        };
    }
    match op {
        UnaryOp::Neg => go!(UnaryOp::Neg),
        UnaryOp::Exp => go!(UnaryOp::Exp),
        UnaryOp::Log => go!(UnaryOp::Log),
        UnaryOp::Abs => go!(UnaryOp::Abs),
        UnaryOp::Tanh => go!(UnaryOp::Tanh),
        UnaryOp::Sqrt => go!(UnaryOp::Sqrt),
        UnaryOp::Floor => go!(UnaryOp::Floor),
        UnaryOp::Sin => go!(UnaryOp::Sin),
        UnaryOp::Cos => go!(UnaryOp::Cos),
    }
}

/// `tgt[i] += v[i]`.
#[inline(always)]
fn add_slice(tgt: &mut [f64], v: &[f64]) {
    for (t, &x) in tgt.iter_mut().zip(v) {
        *t += x;
    }
}

/// `tgt[i] += v[i]` where `sel(i)`, else `+= -0.0` (a bitwise no-op, unlike `+0.0`); for a
/// broadcast target, a sequential sum over the selected elements only.
#[inline(always)]
fn acc_sel(tgt: &mut [f64], splat: bool, v: &[f64], sel: impl Fn(usize) -> bool) {
    if splat {
        let mut s = tgt[0];
        for (i, &vi) in v.iter().enumerate() {
            if sel(i) {
                s += vi;
            }
        }
        tgt[0] = s;
    } else {
        for (i, (t, &vi)) in tgt.iter_mut().zip(v).enumerate() {
            *t += if sel(i) { vi } else { -0.0 };
        }
    }
}

/// `tgt[idx[k]] += v[k]` in ascending `k`, per run when `runs` is present (a run's targets are
/// distinct and runs ascend, so every target accumulates in the reference's order).
fn scatter_back(tgt: &mut [f64], v: &[f64], idx: &[u32], runs: Option<&[Run]>) {
    match runs {
        Some(runs) => {
            for r in runs {
                let (k0, j0, len) = (r.k0 as usize, r.j0 as usize, r.len as usize);
                add_slice(&mut tgt[j0..j0 + len], &v[k0..k0 + len]);
            }
        }
        None => {
            for (&j, &x) in idx.iter().zip(v) {
                tgt[j as usize] += x;
            }
        }
    }
}

/// `m[e] += d[idx[e]]` (`+= -d[idx[e]]` when `neg`) in ascending `e`, per run when present.
fn gather_into(m: &mut [f64], d: &[f64], idx: &[u32], runs: Option<&[Run]>, neg: bool) {
    match runs {
        Some(runs) => {
            for r in runs {
                let (k0, j0, len) = (r.k0 as usize, r.j0 as usize, r.len as usize);
                let (t, d) = (&mut m[k0..k0 + len], &d[j0..j0 + len]);
                if neg {
                    for (t, &x) in t.iter_mut().zip(d) {
                        *t += -x;
                    }
                } else {
                    add_slice(t, d);
                }
            }
        }
        None => {
            for (t, &j) in m.iter_mut().zip(idx) {
                let x = d[j as usize];
                *t += if neg { -x } else { x };
            }
        }
    }
}

/// Whether the operand adjoints of a flow (rate, source, weight) are pairwise disjoint, so the
/// per-operand passes keep each element's accumulation order.
fn flow_operands_disjoint(rate: Slot, y: Option<Slot>, weight: Option<Slot>) -> bool {
    let ok = |a: Slot, b: Option<Slot>| b.is_none_or(|b| disjoint(a, b));
    ok(rate, y) && ok(rate, weight) && y.is_none_or(|y| ok(y, weight))
}

impl Tape {
    /// Run the reverse sweep (the fast interpreter when [`Tape::takes_fast_path`], else the
    /// reference one). `ws` holds the forward values; `adj` is seeded at the outputs. Both give
    /// exactly the same adjoints at active slots (the fast one leaves inactive adjoints untouched).
    pub fn reverse(&self, ws: &[f64], adj: &mut [f64]) {
        if !self.takes_fast_path() {
            return self.reverse_reference(ws, adj);
        }
        for (i, ins) in self.instrs.iter().enumerate().rev() {
            #[cfg(feature = "tape-profile")]
            super::profile::timed(ins, true, || self.reverse_one_fast(i, ins, ws, adj));
            #[cfg(not(feature = "tape-profile"))]
            self.reverse_one_fast(i, ins, ws, adj);
        }
    }

    /// One instruction's reverse through the fast interpreter: slice kernels that do the same
    /// additions to every active adjoint in the same order as the reference arm, so the
    /// adjoints are exactly equal. Inactive instructions are skipped; instructions whose slots
    /// break the layout invariant or whose target adjoints could alias, and instructions without
    /// a fast arm, run the reference arm. Inactive operands get no accumulation.
    fn reverse_one_fast(&self, i: usize, ins: &Instr, ws: &[f64], adj: &mut [f64]) {
        if !self.info.instr_active[i] {
            return;
        }
        if !self.info.fast_ok[i] {
            return self.reverse_one_ref(ins, ws, adj);
        }
        let p = &self.pools;
        let act = |s: Slot| self.slot_active(s);
        match ins {
            Instr::Unary { op, x, out } => {
                let (lo, hi) = adj.split_at_mut(out.off as usize);
                if act(*x) {
                    unary_pass(*op, &mut lo[x.range()], &hi[..out.n()], &ws[x.range()]);
                }
            }
            Instr::Binary { op, a, b, out } => {
                let n = out.n();
                // Two passes would reorder the sums of a shared broadcast target, or the
                // interleaved updates of overlapping targets.
                if partial_overlap(*a, *b) || (a == b && is_splat(*a, n)) {
                    return self.reverse_one_ref(ins, ws, adj);
                }
                let (lo, hi) = adj.split_at_mut(out.off as usize);
                let v = &hi[..n];
                let (av, bv) = (arg(ws, *a, n), arg(ws, *b, n));
                if act(*a) {
                    bin_pass(*op, false, &mut lo[a.range()], is_splat(*a, n), v, av, bv);
                }
                if act(*b) {
                    bin_pass(*op, true, &mut lo[b.range()], is_splat(*b, n), v, av, bv);
                }
            }
            Instr::Copy { src, out } => {
                let (lo, hi) = adj.split_at_mut(out.off as usize);
                if act(*src) {
                    add_slice(&mut lo[src.range()], &hi[..out.n()]);
                }
            }
            Instr::Stack { xs, out } => {
                // Parts in order, as the reference: overlap between parts is harmless.
                let (lo, hi) = adj.split_at_mut(out.off as usize);
                let mut o = 0;
                for x in xs.iter() {
                    if act(*x) {
                        add_slice(&mut lo[x.range()], &hi[o..o + x.n()]);
                    }
                    o += x.n();
                }
            }
            Instr::Gather { x, idx, out } => {
                if !act(*x) {
                    return;
                }
                let (lo, hi) = adj.split_at_mut(out.off as usize);
                let ix = &p.idx[idx.0 as usize];
                scatter_back(&mut lo[x.range()], &hi[..ix.len()], ix, p.runs(*idx));
            }
            Instr::GatherSum { x, idx, out } => {
                if !act(*x) {
                    return;
                }
                let (lo, hi) = adj.split_at_mut(out.off as usize);
                let v = hi[0];
                let t = &mut lo[x.range()];
                for &j in p.idx[idx.0 as usize].iter() {
                    t[j as usize] += v;
                }
            }
            Instr::Sum { x, out } => {
                let (lo, hi) = adj.split_at_mut(out.off as usize);
                let v = hi[0];
                for t in lo[x.range()].iter_mut() {
                    *t += v;
                }
            }
            Instr::Mean { x, out } => {
                let (lo, hi) = adj.split_at_mut(out.off as usize);
                let v = hi[0] / x.n() as f64;
                for t in lo[x.range()].iter_mut() {
                    *t += v;
                }
            }
            Instr::SegmentSum { x, ids, out } => {
                let ids_len = p.codes[ids.0 as usize].len();
                match p.code_runs_of(*ids) {
                    Some(runs) if x.n() == ids_len => {
                        let (lo, hi) = adj.split_at_mut(out.off as usize);
                        let t = &mut lo[x.range()];
                        let v = &hi[..out.n()];
                        for r in runs {
                            let (k0, j0, len) = (r.k0 as usize, r.j0 as usize, r.len as usize);
                            add_slice(&mut t[k0..k0 + len], &v[j0..j0 + len]);
                        }
                    }
                    _ => self.reverse_one_ref(ins, ws, adj),
                }
            }
            Instr::ScatterAdd { dy, vals, idx, neg } => {
                // The mutable piece is the values' adjoint; `dy`'s adjoint is only read.
                let ix = &p.idx[idx.0 as usize];
                let (ro, t, _) = split_rw(adj, *vals, None);
                let d = ro.get(*dy);
                let neg = *neg;
                let one = |j: u32| if neg { -d[j as usize] } else { d[j as usize] };
                if is_splat(*vals, ix.len()) {
                    let mut s = t[0];
                    for &j in ix.iter() {
                        s += one(j);
                    }
                    t[0] = s;
                } else if let Some(runs) = p.runs(*idx) {
                    for r in runs {
                        let (k0, j0, len) = (r.k0 as usize, r.j0 as usize, r.len as usize);
                        let (t, d) = (&mut t[k0..k0 + len], &d[j0..j0 + len]);
                        if neg {
                            for (t, &x) in t.iter_mut().zip(d) {
                                *t += -x;
                            }
                        } else {
                            add_slice(t, d);
                        }
                    }
                } else {
                    for (t, &j) in t.iter_mut().zip(ix.iter()) {
                        *t += one(j);
                    }
                }
            }
            Instr::MaskSelect {
                mask,
                new,
                prev,
                out,
            } => {
                let mask = &p.masks[mask.0 as usize];
                let n = mask.len();
                if partial_overlap(*new, *prev) || (new == prev && is_splat(*new, n)) {
                    return self.reverse_one_ref(ins, ws, adj);
                }
                let (lo, hi) = adj.split_at_mut(out.off as usize);
                let v = &hi[..n];
                if act(*new) {
                    acc_sel(&mut lo[new.range()], is_splat(*new, n), v, |e| mask[e]);
                }
                if act(*prev) {
                    acc_sel(&mut lo[prev.range()], is_splat(*prev, n), v, |e| !mask[e]);
                }
            }
            Instr::MaskedScale { mask, x, s, out } => {
                let mask = &p.masks[mask.0 as usize];
                if partial_overlap(*x, *s) {
                    return self.reverse_one_ref(ins, ws, adj);
                }
                let (lo, hi) = adj.split_at_mut(out.off as usize);
                let v = &hi[..mask.len()];
                let sv = ws[s.at(0)];
                if act(*x) {
                    let t = &mut lo[x.range()];
                    for ((t, &vi), &m) in t.iter_mut().zip(v).zip(mask.iter()) {
                        *t += if m { vi * sv } else { vi };
                    }
                }
                if act(*s) {
                    let mut acc = lo[s.at(0)];
                    for ((&vi, &m), &xi) in v.iter().zip(mask.iter()).zip(&ws[x.range()]) {
                        if m {
                            acc += vi * xi;
                        }
                    }
                    lo[s.at(0)] = acc;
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
                for k in (0..factors.len()).rev() {
                    let fac = factors[k];
                    let src = if k == 0 { *x } else { mids[k - 1] };
                    let dst = if k == k_last { *out } else { mids[k] };
                    let mask = fac.mask.map(|m| &p.masks[m.0 as usize][..]);
                    let (lo, hi) = adj.split_at_mut(dst.off as usize);
                    let v = &hi[..n];
                    let pv = &ws[src.range()];
                    let fa = arg(ws, fac.f, n);
                    // The adjoint the replaced Mul output would hold.
                    let am = |e: usize| match mask {
                        Some(mk) => {
                            if mk[e] {
                                0.0 + v[e]
                            } else {
                                0.0
                            }
                        }
                        None => v[e],
                    };
                    if act(src) {
                        let t = &mut lo[src.range()];
                        match mask {
                            Some(mk) => {
                                for (e, ((te, &mk_e), &ve)) in
                                    t.iter_mut().zip(mk.iter()).zip(v.iter()).enumerate()
                                {
                                    *te += if mk_e { -0.0 } else { ve };
                                    *te += am(e) * at(&fa, e);
                                }
                            }
                            None => {
                                for (e, (te, &ve)) in t.iter_mut().zip(v.iter()).enumerate() {
                                    *te += ve * at(&fa, e);
                                }
                            }
                        }
                    }
                    if act(fac.f) {
                        let t = &mut lo[fac.f.range()];
                        if is_splat(fac.f, n) {
                            let mut s = t[0];
                            for (e, &pe) in pv.iter().enumerate() {
                                s += am(e) * pe;
                            }
                            t[0] = s;
                        } else {
                            for (e, (te, &pe)) in t.iter_mut().zip(pv.iter()).enumerate() {
                                *te += am(e) * pe;
                            }
                        }
                    }
                }
            }
            Instr::Where { c, a, b, out } => {
                let n = out.n();
                if partial_overlap(*a, *b) || (a == b && is_splat(*a, n)) {
                    return self.reverse_one_ref(ins, ws, adj);
                }
                let (lo, hi) = adj.split_at_mut(out.off as usize);
                let v = &hi[..n];
                let cv = arg(ws, *c, n);
                if act(*a) {
                    acc_sel(&mut lo[a.range()], is_splat(*a, n), v, |i| {
                        at(&cv, i) != 0.0
                    });
                }
                if act(*b) {
                    acc_sel(&mut lo[b.range()], is_splat(*b, n), v, |i| {
                        at(&cv, i) == 0.0
                    });
                }
            }
            Instr::FlowMass {
                rate,
                src,
                y,
                weight,
                out,
            } => {
                if !flow_operands_disjoint(*rate, src.map(|_| *y), Some(*weight)) {
                    return self.reverse_one_ref(ins, ws, adj);
                }
                self.flow_operand_passes(ws, adj, *rate, *src, *y, Some(*weight), *out);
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
                if !flow_operands_disjoint(*rate, gather.map(|_| *y), *weight) {
                    return self.reverse_one_ref(ins, ws, adj);
                }
                {
                    // `v` into the mass adjoint: `plus` first, then `minus`, reading `dy`'s
                    // adjoint from the read-write hole.
                    let (_, d, m) = split_rw(adj, *dy, Some(*mass));
                    if let Some(pl) = plus {
                        gather_into(m, d, &p.idx[pl.0 as usize], p.runs(*pl), false);
                    }
                    if let Some(mi) = minus {
                        gather_into(m, d, &p.idx[mi.0 as usize], p.runs(*mi), true);
                    }
                }
                self.flow_operand_passes(ws, adj, *rate, *gather, *y, *weight, *mass);
            }
            Instr::MatVec { m, x, k, out } | Instr::MatVecT { m, x, k, out, .. } => {
                if partial_overlap(*m, *x) {
                    return self.reverse_one_ref(ins, ws, adj);
                }
                let k = *k as usize;
                let (lo, hi) = adj.split_at_mut(out.off as usize);
                let v = &hi[..k];
                if act(*m) {
                    let xs = &ws[x.range()];
                    for (row, &vi) in lo[m.range()].chunks_exact_mut(k).zip(v) {
                        for (t, &xj) in row.iter_mut().zip(xs) {
                            *t += vi * xj;
                        }
                    }
                }
                if act(*x) {
                    let ms = &ws[m.range()];
                    let t = &mut lo[x.range()];
                    if !(self.matvec_blocked && matvec::matvec_rev_x(ms, v, t, k)) {
                        for (row, &vi) in ms.chunks_exact(k).zip(v) {
                            for (t, &mij) in t.iter_mut().zip(row) {
                                *t += mij * vi;
                            }
                        }
                    }
                }
            }
            Instr::Transpose { m, k, out } => {
                let k = *k as usize;
                let (lo, hi) = adj.split_at_mut(out.off as usize);
                let v = &hi[..k * k];
                for (i, row) in lo[m.range()].chunks_exact_mut(k).enumerate() {
                    for (j, t) in row.iter_mut().enumerate() {
                        *t += v[j * k + i];
                    }
                }
            }
            _ => self.reverse_one_ref(ins, ws, adj),
        }
    }

    /// The operand passes of `FlowMass` / `FlowAccum` with `v` (the mass adjoint) final:
    /// `g[e] = v[e] * w_e` (or `v[e]`), then one pass per active operand, each in ascending `e`.
    #[allow(clippy::too_many_arguments)]
    fn flow_operand_passes(
        &self,
        ws: &[f64],
        adj: &mut [f64],
        rate: Slot,
        gather: Option<IdxId>,
        y: Slot,
        weight: Option<Slot>,
        mass: Slot,
    ) {
        let p = &self.pools;
        let n = mass.n();
        let (lo, hi) = adj.split_at_mut(mass.off as usize);
        let v = &hi[..n];
        let rv = arg(ws, rate, n);
        let gx = gather.map(|s| (&p.idx[s.0 as usize][..], p.runs(s), &ws[y.range()]));
        let ra = self.slot_active(rate);
        let ya = gather.is_some() && self.slot_active(y);
        let wa = weight.filter(|w| self.slot_active(*w));

        macro_rules! passes {
            ($g:ident) => {
                if ra {
                    let t = &mut lo[rate.range()];
                    let splat = is_splat(rate, n);
                    match gx {
                        Some((ix, runs, ys)) if !splat => match runs {
                            Some(runs) => {
                                for r in runs {
                                    let (k0, j0, len) =
                                        (r.k0 as usize, r.j0 as usize, r.len as usize);
                                    for (q, (t, &yy)) in t[k0..k0 + len]
                                        .iter_mut()
                                        .zip(&ys[j0..j0 + len])
                                        .enumerate()
                                    {
                                        *t += $g(k0 + q) * yy;
                                    }
                                }
                            }
                            None => {
                                for (e, (t, &j)) in t.iter_mut().zip(ix).enumerate() {
                                    *t += $g(e) * ys[j as usize];
                                }
                            }
                        },
                        Some((ix, _, ys)) => {
                            let mut s = t[0];
                            for (e, &j) in ix.iter().enumerate() {
                                s += $g(e) * ys[j as usize];
                            }
                            t[0] = s;
                        }
                        None if !splat => {
                            for (e, t) in t.iter_mut().enumerate() {
                                *t += $g(e);
                            }
                        }
                        None => {
                            let mut s = t[0];
                            for e in 0..n {
                                s += $g(e);
                            }
                            t[0] = s;
                        }
                    }
                }
                if ya {
                    let (ix, runs, _) = gx.unwrap();
                    let t = &mut lo[y.range()];
                    match runs {
                        Some(runs) => {
                            for r in runs {
                                let (k0, j0, len) = (r.k0 as usize, r.j0 as usize, r.len as usize);
                                for (q, t) in t[j0..j0 + len].iter_mut().enumerate() {
                                    *t += $g(k0 + q) * at(&rv, k0 + q);
                                }
                            }
                        }
                        None => {
                            for (e, &j) in ix.iter().enumerate() {
                                t[j as usize] += $g(e) * at(&rv, e);
                            }
                        }
                    }
                }
            };
        }
        match weight.map(|w| arg(ws, w, n)) {
            None => {
                let g = |e: usize| v[e];
                passes!(g);
            }
            Some(Arg::Full(wf)) => {
                let g = |e: usize| v[e] * wf[e];
                passes!(g);
            }
            Some(Arg::Splat(w)) => {
                let g = |e: usize| v[e] * w;
                passes!(g);
            }
        }
        if let Some(w) = wa {
            // `w̄_e += v[e] * c[e]`, `c` recomputed exactly as in the forward.
            let c = |e: usize| match gx {
                Some((ix, _, ys)) => at(&rv, e) * ys[ix[e] as usize],
                None => at(&rv, e),
            };
            let t = &mut lo[w.range()];
            if is_splat(w, n) {
                let mut s = t[0];
                for (e, &vi) in v.iter().enumerate() {
                    s += vi * c(e);
                }
                t[0] = s;
            } else {
                for (e, (t, &vi)) in t.iter_mut().zip(v).enumerate() {
                    *t += vi * c(e);
                }
            }
        }
    }
}
