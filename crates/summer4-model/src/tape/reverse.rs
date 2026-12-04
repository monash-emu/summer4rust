//! Reverse sweep (spec §5): per-instruction vector-Jacobian products in `f64`. Never allocates.
//!
//! `ws` is a forward workspace (from `forward::<f64>`); `adj` has the workspace's length and is
//! seeded at the outputs by the caller. Adjoints accumulate (`+=`) into every operand slot,
//! inputs and constants included. Output adjoints are read, never cleared (except the private
//! scratch of `Call`, `DynSplit` and `InitY0`).

use summer4_expr::kernels::{binary, unary};

use super::forward::lookup_row;
use super::hermite;
use super::init_kernel;
use super::instr::{Instr, MAX_CALL_ARGS};
use super::interp::{self, Wrt};
use super::plan::Tape;

impl Tape {
    /// Run the reverse sweep. `ws` holds the forward values; `adj` is seeded at the outputs.
    pub fn reverse(&self, ws: &[f64], adj: &mut [f64]) {
        for ins in self.instrs.iter().rev() {
            #[cfg(feature = "tape-profile")]
            super::profile::timed(ins, true, || self.reverse_one(ins, ws, adj));
            #[cfg(not(feature = "tape-profile"))]
            self.reverse_one(ins, ws, adj);
        }
    }

    fn reverse_one(&self, ins: &Instr, ws: &[f64], adj: &mut [f64]) {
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
                        let raw = dyn_raw(ws, p, *static_w, terms, e);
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

fn dyn_raw(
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
