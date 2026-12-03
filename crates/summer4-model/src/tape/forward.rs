//! Forward interpreter, generic over [`Scalar`] (spec §5.0-§5.13). Never allocates.

use summer4_expr::Scalar;
use summer4_expr::kernels::{apply_binary, apply_unary};

use super::hermite;
use super::init_kernel;
use super::instr::{CmpOp, Instr, MAX_CALL_ARGS};
use super::interp;
use super::plan::{Slot, Tape};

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

impl Tape {
    /// Run the tape forward. Inputs must already be written into `ws` (see [`Tape::new_ws`]).
    pub fn forward<S: Scalar>(&self, ws: &mut [S]) {
        for ins in self.instrs.iter() {
            #[cfg(feature = "tape-profile")]
            super::profile::timed(ins, false, || self.forward_one(ins, ws));
            #[cfg(not(feature = "tape-profile"))]
            self.forward_one(ins, ws);
        }
    }

    fn forward_one<S: Scalar>(&self, ins: &Instr, ws: &mut [S]) {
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
