//! Card C2 (spec perf-phase-c.md section 5): the multiply-chain pass.

use summer4_expr::BinaryOp;

use super::instr::{ChainFactor, Instr, MAX_CHAIN_FACTORS};
use super::plan::{Slot, Tape};

fn overlaps(a: Slot, b: Slot) -> bool {
    a.len > 0 && b.len > 0 && a.off < b.off + b.len && b.off < a.off + a.len
}

fn disjoint(a: Slot, b: Slot) -> bool {
    a.len == 0 || b.len == 0 || a.off + a.len <= b.off || b.off + b.len <= a.off
}

/// One accepted link of a multiply chain.
struct Link {
    /// Instructions spanned (`1` unmasked, `2` masked).
    n_instr: usize,
    factor: ChainFactor,
    /// Kept output (`m` unmasked, `q` masked).
    kept: Slot,
    /// Private `Mul` output of a masked link (not kept).
    private_m: Option<Slot>,
}

/// Replace every multiply chain of `tape` (section 5.5's pattern) with one `Instr::MulChain`.
/// `protected` are slots read from outside the tape (layouts, captures, saves); `boundary` is
/// the step tape's length inside a save tape (`tape.instrs.len()` when there is no save
/// suffix). Returns the new tape (built with `Tape::with_instrs`) and the new boundary. A chain
/// never spans `boundary`.
pub(crate) fn fuse_mul_chains(tape: &Tape, protected: &[Slot], boundary: usize) -> (Tape, usize) {
    let instrs = &tape.instrs;
    let n = instrs.len();
    let boundary = boundary.min(n);

    // Readers: every (instruction index, slot) from operands and rw.
    let mut readers: Vec<(usize, Slot)> = Vec::new();
    for (j, ins) in instrs.iter().enumerate() {
        ins.for_each_operand(&mut |s| readers.push((j, s)));
        if let Some(rw) = ins.rw() {
            readers.push((j, rw));
        }
    }

    let is_private = |m: Slot, mask_j: usize| -> bool {
        if protected.iter().any(|p| overlaps(*p, m)) {
            return false;
        }
        readers.iter().all(|&(j, s)| {
            if !overlaps(s, m) {
                return true;
            }
            j == mask_j && s == m
        })
    };

    let try_link = |j: usize, p: Slot, e: u32| -> Option<Link> {
        if j >= n || !tape.info.fast_ok[j] {
            return None;
        }
        let Instr::Binary {
            op: BinaryOp::Mul,
            a,
            b,
            out: m,
        } = &instrs[j]
        else {
            return None;
        };
        if *a != p || m.len != e {
            return None;
        }
        if !(b.len == 1 || b.len == e) || !disjoint(*b, p) {
            return None;
        }
        // Masked link?
        let j1 = j + 1;
        if j1 < n
            && ((j < boundary) == (j1 < boundary))
            && tape.info.fast_ok[j1]
            && let Instr::MaskSelect {
                mask,
                new,
                prev,
                out: q,
            } = &instrs[j1]
            && *new == *m
            && *prev == p
            && tape.pools.masks[mask.0 as usize].len() == e as usize
            && is_private(*m, j1)
        {
            return Some(Link {
                n_instr: 2,
                factor: ChainFactor {
                    f: *b,
                    mask: Some(*mask),
                },
                kept: *q,
                private_m: Some(*m),
            });
        }
        Some(Link {
            n_instr: 1,
            factor: ChainFactor { f: *b, mask: None },
            kept: *m,
            private_m: None,
        })
    };

    let mut out_instrs: Vec<Instr> = Vec::with_capacity(n);
    let mut new_boundary = 0usize;
    let mut i = 0usize;
    while i < n {
        let start_below = i < boundary;
        // Candidate chain start: Binary(Mul) satisfying link condition 1 with p = a.
        let started = match &instrs[i] {
            Instr::Binary {
                op: BinaryOp::Mul,
                a,
                out,
                ..
            } if a.len == out.len && out.len > 0 => {
                let e = out.len;
                if let Some(first) = try_link(i, *a, e) {
                    let x = *a;
                    let mut factors = vec![first.factor];
                    let mut kepts = vec![first.kept];
                    let mut privates: Vec<Slot> = first.private_m.into_iter().collect();
                    let mut j = i + first.n_instr;
                    let mut p = first.kept;
                    while factors.len() < MAX_CHAIN_FACTORS
                        && j < n
                        && ((j < boundary) == start_below)
                        && let Some(link) = try_link(j, p, e)
                    {
                        factors.push(link.factor);
                        kepts.push(link.kept);
                        if let Some(m) = link.private_m {
                            privates.push(m);
                        }
                        j += link.n_instr;
                        p = link.kept;
                    }
                    let n_instr_span = j - i;
                    // At least 2 instructions; factor slots disjoint from x, kepts, privates.
                    let ok = n_instr_span >= 2
                        && factors.iter().all(|fac| {
                            disjoint(fac.f, x)
                                && kepts.iter().all(|k| disjoint(fac.f, *k))
                                && privates.iter().all(|m| disjoint(fac.f, *m))
                        });
                    if ok {
                        let k = factors.len();
                        let out = kepts[k - 1];
                        let mids: Box<[Slot]> = kepts[..k - 1].to_vec().into();
                        Some((
                            Instr::MulChain {
                                x,
                                factors: factors.into(),
                                mids,
                                out,
                            },
                            j,
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        match started {
            Some((ins, next)) => {
                out_instrs.push(ins);
                if start_below {
                    new_boundary += 1;
                }
                i = next;
            }
            None => {
                out_instrs.push(instrs[i].clone());
                if start_below {
                    new_boundary += 1;
                }
                i += 1;
            }
        }
    }
    (tape.with_instrs(out_instrs.into()), new_boundary)
}
