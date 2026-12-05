//! The reference interpreter: the original per-instruction forward and reverse rules, kept
//! unchanged as the semantics the fast kernels are judged against (spec perf-phase-a.md section
//! 5; decision D-perf-1). Reachable through [`Tape::forward_reference`] and
//! [`Tape::reverse_reference`], and used by the fast interpreter for instructions that have no
//! fast arm or whose slots break the layout invariant. Never allocates.

use summer4_expr::Scalar;
use summer4_expr::kernels::{apply_binary, apply_unary, binary, unary};

use super::forward::{cmp, lookup_row, sdiv};
use super::hermite;
use super::init_kernel;
use super::instr::{Instr, MAX_CALL_ARGS};
use super::interp::{self, Wrt};
use super::plan::{Slot, Tape};

impl Tape {
    /// Run the tape forward with the reference interpreter, whatever `fast_kernels` says.
    pub fn forward_reference<S: Scalar>(&self, ws: &mut [S]) {
        for ins in self.instrs.iter() {
            #[cfg(feature = "tape-profile")]
            super::profile::timed(ins, false, || self.forward_one_ref(ins, ws));
            #[cfg(not(feature = "tape-profile"))]
            self.forward_one_ref(ins, ws);
        }
    }

    /// Run the reverse sweep with the reference interpreter, whatever `fast_kernels` says.
    pub fn reverse_reference(&self, ws: &[f64], adj: &mut [f64]) {
        for ins in self.instrs.iter().rev() {
            #[cfg(feature = "tape-profile")]
            super::profile::timed(ins, true, || self.reverse_one_ref(ins, ws, adj));
            #[cfg(not(feature = "tape-profile"))]
            self.reverse_one_ref(ins, ws, adj);
        }
    }

    pub(super) fn forward_one_ref<S: Scalar>(&self, ins: &Instr, ws: &mut [S]) {
        let p = &self.pools;
        match ins {
            Instr::Unary { op, x, out } => {
                for i in 0..out.n() {
                    ws[out.at(i)] = apply_unary(*op, ws[x.at(i)]);
                }
            }
            Instr::Binary { op, a, b, out } => {
                for i in 0..out.n() {
                    ws[out.at(i)] = apply_binary(*op, ws[a.bi(i)], ws[b.bi(i)]);
                }
            }
            Instr::CmpMask { op, a, b, out } => {
                for i in 0..out.n() {
                    let r = cmp(*op, ws[a.bi(i)].re(), ws[b.bi(i)].re());
                    ws[out.at(i)] = S::cst(if r { 1.0 } else { 0.0 });
                }
            }
            Instr::MaskAnd { a, b, out } => {
                for i in 0..out.n() {
                    let r = ws[a.bi(i)].re().min(ws[b.bi(i)].re());
                    ws[out.at(i)] = S::cst(r);
                }
            }
            Instr::MaskOr { a, b, out } => {
                for i in 0..out.n() {
                    let r = ws[a.bi(i)].re().max(ws[b.bi(i)].re());
                    ws[out.at(i)] = S::cst(r);
                }
            }
            Instr::MaskNot { x, out } => {
                for i in 0..out.n() {
                    ws[out.at(i)] = S::cst(1.0 - ws[x.bi(i)].re());
                }
            }
            Instr::Where { c, a, b, out } => {
                for i in 0..out.n() {
                    let take_a = ws[c.bi(i)].re() != 0.0;
                    ws[out.at(i)] = if take_a { ws[a.bi(i)] } else { ws[b.bi(i)] };
                }
            }
            Instr::Call { f, args, outs, .. } => {
                assert!(args.len() <= MAX_CALL_ARGS && outs.len() <= MAX_CALL_ARGS);
                let first = outs.iter().map(|o| o.off).min().unwrap_or(0) as usize;
                let (lo, mut hi) = ws.split_at_mut(first);
                let mut a: [&[S]; MAX_CALL_ARGS] = [&[]; MAX_CALL_ARGS];
                for (slot, dst) in args.iter().zip(a.iter_mut()) {
                    *dst = &lo[slot.range()];
                }
                let mut o: [&mut [S]; MAX_CALL_ARGS] = std::array::from_fn(|_| &mut [][..]);
                let mut base = first;
                for (slot, dst) in outs.iter().zip(o.iter_mut()) {
                    let skip = slot.off as usize - base;
                    let (_, rest) = std::mem::take(&mut hi).split_at_mut(skip);
                    let (mine, rest) = rest.split_at_mut(slot.n());
                    *dst = mine;
                    hi = rest;
                    base = slot.range().end;
                }
                S::call_dyn(&**f, &a[..args.len()], &mut o[..outs.len()]);
            }
            Instr::Copy { src, out } => {
                for i in 0..out.n() {
                    ws[out.at(i)] = ws[src.at(i)];
                }
            }
            Instr::Stack { xs, out } => {
                let mut o = 0;
                for x in xs.iter() {
                    for i in 0..x.n() {
                        ws[out.at(o + i)] = ws[x.at(i)];
                    }
                    o += x.n();
                }
            }
            Instr::Gather { x, idx, out } => {
                let idx = &p.idx[idx.0 as usize];
                for (k, &j) in idx.iter().enumerate() {
                    ws[out.at(k)] = ws[x.at(j as usize)];
                }
            }
            Instr::GatherSum { x, idx, out } => {
                let idx = &p.idx[idx.0 as usize];
                let mut s = S::cst(0.0);
                for &j in idx.iter() {
                    s += ws[x.at(j as usize)];
                }
                ws[out.at(0)] = s;
            }
            Instr::Sum { x, out } => {
                let mut s = S::cst(0.0);
                for i in 0..x.n() {
                    s += ws[x.at(i)];
                }
                ws[out.at(0)] = s;
            }
            Instr::Mean { x, out } => {
                let mut s = S::cst(0.0);
                for i in 0..x.n() {
                    s += ws[x.at(i)];
                }
                ws[out.at(0)] = sdiv(s, S::cst(x.n() as f64));
            }
            Instr::SegmentSum { x, ids, out } => {
                let ids = &p.codes[ids.0 as usize];
                for i in 0..out.n() {
                    ws[out.at(i)] = S::cst(0.0);
                }
                for (k, &g) in ids.iter().enumerate() {
                    if g >= 0 {
                        let v = ws[x.bi(k)];
                        ws[out.at(g as usize)] += v;
                    }
                }
            }
            Instr::ScatterAdd { dy, vals, idx, neg } => {
                let idx = &p.idx[idx.0 as usize];
                for (k, &j) in idx.iter().enumerate() {
                    let v = ws[vals.bi(k)];
                    if *neg {
                        ws[dy.at(j as usize)] = ws[dy.at(j as usize)] - v;
                    } else {
                        ws[dy.at(j as usize)] += v;
                    }
                }
            }
            Instr::Zero { out } => {
                for i in 0..out.n() {
                    ws[out.at(i)] = S::cst(0.0);
                }
            }
            Instr::PairGather { m, k, dc, sc, out } => {
                let dc = &p.idx[dc.0 as usize];
                let sc = &p.idx[sc.0 as usize];
                for e in 0..out.n() {
                    ws[out.at(e)] = ws[m.at(dc[e] as usize * *k as usize + sc[e] as usize)];
                }
            }
            Instr::MaskSelect {
                mask,
                new,
                prev,
                out,
            } => {
                let mask = &p.masks[mask.0 as usize];
                for (e, &m) in mask.iter().enumerate() {
                    ws[out.at(e)] = if m { ws[new.bi(e)] } else { ws[prev.bi(e)] };
                }
            }
            Instr::MaskedScale { mask, x, s, out } => {
                let mask = &p.masks[mask.0 as usize];
                let s = ws[s.at(0)];
                for (c, &m) in mask.iter().enumerate() {
                    let v = ws[x.at(c)];
                    ws[out.at(c)] = if m { v * s } else { v };
                }
            }
            Instr::MulChain {
                x,
                factors,
                mids,
                out,
            } => {
                let k_last = factors.len() - 1;
                for (k, fac) in factors.iter().enumerate() {
                    let src = if k == 0 { *x } else { mids[k - 1] };
                    let dst = if k == k_last { *out } else { mids[k] };
                    for e in 0..out.n() {
                        let pe = ws[src.at(e)];
                        let keep = match fac.mask {
                            Some(m) => !p.masks[m.0 as usize][e],
                            None => false,
                        };
                        ws[dst.at(e)] = if keep { pe } else { pe * ws[fac.f.bi(e)] };
                    }
                }
            }
            Instr::Interp {
                kind,
                sharpness,
                xp,
                fp,
                k,
                x,
                out,
            } => {
                let xv = ws[x.at(0)];
                // Read knots and write results through the same workspace: results go to a
                // slot after the operands, so reads see unchanged values.
                let (ro, wo) = ws.split_at_mut(out.off as usize);
                interp::fwd(
                    *kind,
                    *sharpness,
                    xp.n(),
                    *k as usize,
                    |i| ro[xp.at(i)],
                    |i| ro[fp.at(i)],
                    xv,
                    |c, v| wo[c] = v,
                );
            }
            Instr::TableInterp {
                kind,
                sharpness,
                times,
                table,
                k,
                x,
                out,
            } => {
                let t = &p.tables[times.0 as usize];
                let tab = &p.tables[table.0 as usize];
                let xv = ws[x.at(0)];
                let (_, wo) = ws.split_at_mut(out.off as usize);
                interp::fwd(
                    *kind,
                    *sharpness,
                    t.len(),
                    *k as usize,
                    |i| S::cst(t[i]),
                    |i| S::cst(tab[i]),
                    xv,
                    |c, v| wo[c] = v,
                );
            }
            Instr::KnotDerivs {
                rule,
                order,
                xs,
                ys,
                out,
            } => hermite::knot_derivs_fwd(&**rule, *order, *xs, *ys, *out, ws),
            Instr::HermiteInterp {
                order,
                x,
                xs,
                ys,
                d,
                out,
            } => hermite::interp_fwd(*order, *x, *xs, *ys, *d, *out, ws),
            Instr::Lookup {
                table,
                rows,
                row_len,
                clamp,
                index,
                out,
            } => {
                let r = lookup_row(ws[index.at(0)].re(), *rows as usize, *clamp);
                let rl = *row_len as usize;
                for j in 0..rl {
                    ws[out.at(j)] = match r {
                        Some(i) => ws[table.at(i * rl + j)],
                        None => S::cst(f64::NAN),
                    };
                }
            }
            Instr::MatVec { m, x, k, out } => {
                let k = *k as usize;
                for i in 0..k {
                    let mut s = S::cst(0.0);
                    for j in 0..k {
                        s += ws[m.at(i * k + j)] * ws[x.at(j)];
                    }
                    ws[out.at(i)] = s;
                }
            }
            Instr::RowNormalize { m, k, out } => {
                let k = *k as usize;
                for i in 0..k {
                    let mut r = S::cst(0.0);
                    for j in 0..k {
                        r += ws[m.at(i * k + j)];
                    }
                    for j in 0..k {
                        ws[out.at(i * k + j)] = sdiv(ws[m.at(i * k + j)], r);
                    }
                }
            }
            Instr::DynSplit {
                static_w,
                terms,
                group,
                n_groups,
                singleton,
                out,
                aux,
            } => {
                let group = &p.idx[group.0 as usize];
                let singleton = &p.masks[singleton.0 as usize];
                for g in 0..*n_groups as usize {
                    ws[aux.at(g)] = S::cst(0.0);
                }
                for e in 0..out.n() {
                    let raw = dyn_raw(ws, p, *static_w, terms, e);
                    ws[aux.at(group[e] as usize)] += raw;
                }
                for e in 0..out.n() {
                    let st = ws[static_w.at(e)];
                    ws[out.at(e)] = if singleton[e] {
                        st
                    } else {
                        let tot = ws[aux.at(group[e] as usize)];
                        if tot.re() > 0.0 {
                            sdiv(dyn_raw(ws, p, *static_w, terms, e), tot)
                        } else {
                            S::cst(0.0)
                        }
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
                let src = src.map(|s| &p.idx[s.0 as usize]);
                for e in 0..out.n() {
                    let r = ws[rate.bi(e)];
                    let c = match src {
                        Some(s) => r * ws[y.at(s[e] as usize)],
                        None => r,
                    };
                    ws[out.at(e)] = c * ws[weight.bi(e)];
                }
            }
            Instr::MatVecT { mt, x, k, out, .. } => {
                let k = *k as usize;
                for i in 0..k {
                    ws[out.at(i)] = S::cst(0.0);
                }
                for j in 0..k {
                    for i in 0..k {
                        let v = ws[mt.at(j * k + i)] * ws[x.at(j)];
                        ws[out.at(i)] += v;
                    }
                }
            }
            Instr::Transpose { m, k, out } => {
                let k = *k as usize;
                for i in 0..k {
                    for j in 0..k {
                        ws[out.at(j * k + i)] = ws[m.at(i * k + j)];
                    }
                }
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
                let gather = gather.map(|s| &p.idx[s.0 as usize]);
                for e in 0..mass.n() {
                    let r = ws[rate.bi(e)];
                    let c = match gather {
                        Some(s) => r * ws[y.at(s[e] as usize)],
                        None => r,
                    };
                    ws[mass.at(e)] = match weight {
                        Some(w) => c * ws[w.bi(e)],
                        None => c,
                    };
                }
                if let Some(m) = minus {
                    for (e, &j) in p.idx[m.0 as usize].iter().enumerate() {
                        let v = ws[mass.bi(e)];
                        ws[dy.at(j as usize)] = ws[dy.at(j as usize)] - v;
                    }
                }
                if let Some(pl) = plus {
                    for (e, &j) in p.idx[pl.0 as usize].iter().enumerate() {
                        let v = ws[mass.bi(e)];
                        ws[dy.at(j as usize)] += v;
                    }
                }
            }
            Instr::InitY0 {
                plan,
                bases,
                tables,
                out,
                aux,
            } => {
                init_kernel::forward(&p.inits[plan.0 as usize], bases, tables, *aux, *out, ws);
            }
        }
    }

    pub(super) fn reverse_one_ref(&self, ins: &Instr, ws: &[f64], adj: &mut [f64]) {
        let p = &self.pools;
        match ins {
            Instr::Unary { op, x, out } => {
                for i in 0..out.n() {
                    let v = adj[out.at(i)];
                    adj[x.at(i)] += v * unary(*op, ws[x.at(i)]).1;
                }
            }
            Instr::Binary { op, a, b, out } => {
                for i in 0..out.n() {
                    let v = adj[out.at(i)];
                    let (_, da, db) = binary(*op, ws[a.bi(i)], ws[b.bi(i)]);
                    adj[a.bi(i)] += v * da;
                    adj[b.bi(i)] += v * db;
                }
            }
            Instr::CmpMask { .. }
            | Instr::MaskAnd { .. }
            | Instr::MaskOr { .. }
            | Instr::MaskNot { .. }
            | Instr::Zero { .. } => {}
            Instr::Where { c, a, b, out } => {
                for i in 0..out.n() {
                    let v = adj[out.at(i)];
                    if ws[c.bi(i)] != 0.0 {
                        adj[a.bi(i)] += v;
                    } else {
                        adj[b.bi(i)] += v;
                    }
                }
            }
            Instr::Call { f, args, outs, aux } => {
                assert!(args.len() <= MAX_CALL_ARGS && outs.len() <= MAX_CALL_ARGS);
                let (lo, hi) = adj.split_at_mut(aux.off as usize);
                let mut a: [&[f64]; MAX_CALL_ARGS] = [&[]; MAX_CALL_ARGS];
                for (slot, dst) in args.iter().zip(a.iter_mut()) {
                    *dst = &ws[slot.range()];
                }
                let mut ob: [&[f64]; MAX_CALL_ARGS] = [&[]; MAX_CALL_ARGS];
                for (slot, dst) in outs.iter().zip(ob.iter_mut()) {
                    *dst = &lo[slot.range()];
                }
                hi[..aux.n()].fill(0.0);
                let mut rest = &mut hi[..aux.n()];
                let mut ab: [&mut [f64]; MAX_CALL_ARGS] = std::array::from_fn(|_| &mut [][..]);
                for (slot, dst) in args.iter().zip(ab.iter_mut()) {
                    let (mine, r) = std::mem::take(&mut rest).split_at_mut(slot.n());
                    *dst = mine;
                    rest = r;
                }
                f.vjp(&a[..args.len()], &ob[..outs.len()], &mut ab[..args.len()]);
                // Fold the scratch back into the argument adjoints.
                let mut o = 0;
                for slot in args.iter() {
                    for i in 0..slot.n() {
                        lo[slot.at(i)] += hi[o + i];
                    }
                    o += slot.n();
                }
            }
            Instr::Copy { src, out } => {
                for i in 0..out.n() {
                    adj[src.at(i)] += adj[out.at(i)];
                }
            }
            Instr::Stack { xs, out } => {
                let mut o = 0;
                for x in xs.iter() {
                    for i in 0..x.n() {
                        adj[x.at(i)] += adj[out.at(o + i)];
                    }
                    o += x.n();
                }
            }
            Instr::Gather { x, idx, out } => {
                let idx = &p.idx[idx.0 as usize];
                for (k, &j) in idx.iter().enumerate() {
                    adj[x.at(j as usize)] += adj[out.at(k)];
                }
            }
            Instr::GatherSum { x, idx, out } => {
                let idx = &p.idx[idx.0 as usize];
                let v = adj[out.at(0)];
                for &j in idx.iter() {
                    adj[x.at(j as usize)] += v;
                }
            }
            Instr::Sum { x, out } => {
                let v = adj[out.at(0)];
                for i in 0..x.n() {
                    adj[x.at(i)] += v;
                }
            }
            Instr::Mean { x, out } => {
                let v = adj[out.at(0)] / x.n() as f64;
                for i in 0..x.n() {
                    adj[x.at(i)] += v;
                }
            }
            Instr::SegmentSum { x, ids, out } => {
                let ids = &p.codes[ids.0 as usize];
                for (k, &g) in ids.iter().enumerate() {
                    if g >= 0 {
                        adj[x.bi(k)] += adj[out.at(g as usize)];
                    }
                }
            }
            Instr::ScatterAdd { dy, vals, idx, neg } => {
                let idx = &p.idx[idx.0 as usize];
                for (k, &j) in idx.iter().enumerate() {
                    let v = adj[dy.at(j as usize)];
                    adj[vals.bi(k)] += if *neg { -v } else { v };
                }
            }
            Instr::PairGather { m, k, dc, sc, out } => {
                let dc = &p.idx[dc.0 as usize];
                let sc = &p.idx[sc.0 as usize];
                for e in 0..out.n() {
                    adj[m.at(dc[e] as usize * *k as usize + sc[e] as usize)] += adj[out.at(e)];
                }
            }
            Instr::MaskSelect {
                mask,
                new,
                prev,
                out,
            } => {
                let mask = &p.masks[mask.0 as usize];
                for (e, &m) in mask.iter().enumerate() {
                    let v = adj[out.at(e)];
                    if m {
                        adj[new.bi(e)] += v;
                    } else {
                        adj[prev.bi(e)] += v;
                    }
                }
            }
            Instr::MaskedScale { mask, x, s, out } => {
                let mask = &p.masks[mask.0 as usize];
                let sv = ws[s.at(0)];
                for (c, &m) in mask.iter().enumerate() {
                    let v = adj[out.at(c)];
                    if m {
                        adj[x.at(c)] += v * sv;
                        adj[s.at(0)] += v * ws[x.at(c)];
                    } else {
                        adj[x.at(c)] += v;
                    }
                }
            }
            Instr::MulChain {
                x,
                factors,
                mids,
                out,
            } => {
                let k_last = factors.len() - 1;
                for k in (0..factors.len()).rev() {
                    let fac = factors[k];
                    let src = if k == 0 { *x } else { mids[k - 1] };
                    let dst = if k == k_last { *out } else { mids[k] };
                    for e in 0..out.n() {
                        let v = adj[dst.at(e)];
                        let am = match fac.mask {
                            Some(m) => {
                                if p.masks[m.0 as usize][e] {
                                    0.0 + v
                                } else {
                                    adj[src.at(e)] += v;
                                    0.0
                                }
                            }
                            None => v,
                        };
                        adj[src.at(e)] += am * ws[fac.f.bi(e)];
                        adj[fac.f.bi(e)] += am * ws[src.at(e)];
                    }
                }
            }
            Instr::Interp {
                kind,
                sharpness,
                xp,
                fp,
                k,
                x,
                out,
            } => {
                let mut dx = 0.0;
                {
                    let (lo, hi) = adj.split_at_mut(out.off as usize);
                    interp::rev(
                        *kind,
                        *sharpness,
                        xp.n(),
                        *k as usize,
                        |i| ws[xp.at(i)],
                        |i| ws[fp.at(i)],
                        ws[x.at(0)],
                        |c| hi[c],
                        |w, i, val| match w {
                            Wrt::Xp => lo[xp.at(i)] += val,
                            Wrt::Fp => lo[fp.at(i)] += val,
                            Wrt::X => dx += val,
                        },
                    );
                }
                adj[x.at(0)] += dx;
            }
            Instr::TableInterp {
                kind,
                sharpness,
                times,
                table,
                k,
                x,
                out,
            } => {
                let t = &p.tables[times.0 as usize];
                let tab = &p.tables[table.0 as usize];
                let mut dx = 0.0;
                {
                    let hi = &adj[out.range()];
                    interp::rev(
                        *kind,
                        *sharpness,
                        t.len(),
                        *k as usize,
                        |i| t[i],
                        |i| tab[i],
                        ws[x.at(0)],
                        |c| hi[c],
                        |w, _, val| {
                            if let Wrt::X = w {
                                dx += val;
                            }
                        },
                    );
                }
                adj[x.at(0)] += dx;
            }
            Instr::KnotDerivs {
                rule,
                order,
                xs,
                ys,
                out,
            } => hermite::knot_derivs_rev(&**rule, *order, *xs, *ys, *out, ws, adj),
            Instr::HermiteInterp {
                order,
                x,
                xs,
                ys,
                d,
                out,
            } => hermite::interp_rev(*order, *x, *xs, *ys, *d, *out, ws, adj),
            Instr::Lookup {
                table,
                rows,
                row_len,
                clamp,
                index,
                out,
            } => {
                if let Some(i) = lookup_row(ws[index.at(0)], *rows as usize, *clamp) {
                    let rl = *row_len as usize;
                    for j in 0..rl {
                        adj[table.at(i * rl + j)] += adj[out.at(j)];
                    }
                }
            }
            Instr::MatVec { m, x, k, out } => {
                let k = *k as usize;
                for i in 0..k {
                    let v = adj[out.at(i)];
                    for j in 0..k {
                        adj[m.at(i * k + j)] += v * ws[x.at(j)];
                        adj[x.at(j)] += ws[m.at(i * k + j)] * v;
                    }
                }
            }
            Instr::RowNormalize { m, k, out } => {
                let k = *k as usize;
                for i in 0..k {
                    let mut r = 0.0;
                    let mut dot = 0.0;
                    for j in 0..k {
                        r += ws[m.at(i * k + j)];
                        dot += adj[out.at(i * k + j)] * ws[m.at(i * k + j)];
                    }
                    for j in 0..k {
                        adj[m.at(i * k + j)] += adj[out.at(i * k + j)] / r - dot / (r * r);
                    }
                }
            }
            Instr::DynSplit {
                static_w,
                terms,
                group,
                n_groups,
                singleton,
                out,
                aux,
            } => {
                let group = &p.idx[group.0 as usize];
                let singleton = &p.masks[singleton.0 as usize];
                // The aux adjoint region holds the group-total cotangents.
                for g in 0..*n_groups as usize {
                    adj[aux.at(g)] = 0.0;
                }
                for e in 0..out.n() {
                    let tot = ws[aux.at(group[e] as usize)];
                    if !singleton[e] && tot > 0.0 {
                        let raw = dyn_raw_f64(ws, p, *static_w, terms, e);
                        adj[aux.at(group[e] as usize)] += -adj[out.at(e)] * raw / (tot * tot);
                    }
                }
                for e in 0..out.n() {
                    let tot = ws[aux.at(group[e] as usize)];
                    if singleton[e] || tot <= 0.0 {
                        continue;
                    }
                    let raw_bar = adj[out.at(e)] / tot + adj[aux.at(group[e] as usize)];
                    let factor_bar = raw_bar * ws[static_w.at(e)];
                    for (r, (table, codes)) in terms.iter().enumerate() {
                        let c = p.codes[codes.0 as usize][e];
                        if c < 0 {
                            continue;
                        }
                        let mut prod = 1.0;
                        for (q, (tq, cq)) in terms.iter().enumerate() {
                            if q != r {
                                let c2 = p.codes[cq.0 as usize][e];
                                prod *= if c2 >= 0 { ws[tq.at(c2 as usize)] } else { 1.0 };
                            }
                        }
                        adj[table.at(c as usize)] += factor_bar * prod;
                    }
                }
            }
            Instr::FlowMass {
                rate,
                src,
                y,
                weight,
                out,
            } => {
                let src = src.map(|s| &p.idx[s.0 as usize]);
                for e in 0..out.n() {
                    let v = adj[out.at(e)];
                    let w = ws[weight.bi(e)];
                    let g = v * w;
                    let r = ws[rate.bi(e)];
                    let c = match src {
                        Some(s) => {
                            let yi = y.at(s[e] as usize);
                            adj[rate.bi(e)] += g * ws[yi];
                            adj[yi] += g * r;
                            r * ws[yi]
                        }
                        None => {
                            adj[rate.bi(e)] += g;
                            r
                        }
                    };
                    adj[weight.bi(e)] += v * c;
                }
            }
            Instr::MatVecT { m, x, k, out, .. } => {
                let k = *k as usize;
                for i in 0..k {
                    let v = adj[out.at(i)];
                    for j in 0..k {
                        adj[m.at(i * k + j)] += v * ws[x.at(j)];
                        adj[x.at(j)] += ws[m.at(i * k + j)] * v;
                    }
                }
            }
            Instr::Transpose { m, k, out } => {
                let k = *k as usize;
                for i in 0..k {
                    for j in 0..k {
                        adj[m.at(i * k + j)] += adj[out.at(j * k + i)];
                    }
                }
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
                if let Some(pl) = plus {
                    for (e, &j) in p.idx[pl.0 as usize].iter().enumerate() {
                        adj[mass.bi(e)] += adj[dy.at(j as usize)];
                    }
                }
                if let Some(m) = minus {
                    for (e, &j) in p.idx[m.0 as usize].iter().enumerate() {
                        adj[mass.bi(e)] += -adj[dy.at(j as usize)];
                    }
                }
                let gather = gather.map(|s| &p.idx[s.0 as usize]);
                for e in 0..mass.n() {
                    let v = adj[mass.at(e)];
                    let g = match weight {
                        Some(w) => v * ws[w.bi(e)],
                        None => v,
                    };
                    let r = ws[rate.bi(e)];
                    let c = match gather {
                        Some(s) => {
                            let yi = y.at(s[e] as usize);
                            adj[rate.bi(e)] += g * ws[yi];
                            adj[yi] += g * r;
                            r * ws[yi]
                        }
                        None => {
                            adj[rate.bi(e)] += g;
                            r
                        }
                    };
                    if let Some(w) = weight {
                        adj[w.bi(e)] += v * c;
                    }
                }
            }
            Instr::InitY0 {
                plan,
                bases,
                tables,
                out,
                aux,
            } => {
                init_kernel::reverse(
                    &p.inits[plan.0 as usize],
                    bases,
                    tables,
                    *aux,
                    *out,
                    ws,
                    adj,
                );
            }
        }
    }
}

/// `raw[e] = static[e] * term_0[e] * term_1[e] ...` of a `DynSplit` (left to right).
fn dyn_raw<S: Scalar>(
    ws: &[S],
    p: &super::plan::Pools,
    static_w: Slot,
    terms: &[(Slot, super::plan::CodeId)],
    e: usize,
) -> S {
    let mut factor: Option<S> = None;
    for (table, codes) in terms {
        let c = p.codes[codes.0 as usize][e];
        let term = if c >= 0 {
            ws[table.at(c as usize)]
        } else {
            S::cst(1.0)
        };
        factor = Some(match factor {
            None => term,
            Some(f) => f * term,
        });
    }
    match factor {
        Some(f) => ws[static_w.at(e)] * f,
        None => ws[static_w.at(e)],
    }
}

fn dyn_raw_f64(
    ws: &[f64],
    p: &super::plan::Pools,
    static_w: super::plan::Slot,
    terms: &[(super::plan::Slot, super::plan::CodeId)],
    e: usize,
) -> f64 {
    let mut factor: Option<f64> = None;
    for (table, codes) in terms {
        let c = p.codes[codes.0 as usize][e];
        let term = if c >= 0 {
            ws[table.at(c as usize)]
        } else {
            1.0
        };
        factor = Some(match factor {
            None => term,
            Some(f) => f * term,
        });
    }
    match factor {
        Some(f) => ws[static_w.at(e)] * f,
        None => ws[static_w.at(e)],
    }
}
