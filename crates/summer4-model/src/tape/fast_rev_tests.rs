//! Tests of the fast reverse kernels against the reference interpreter (card A3): exact equality
//! (bit for bit, NaN equal to NaN) of the adjoint at every active slot after `reverse`, on tapes
//! that cover each instruction with a fast reverse arm, its run paths and indexed paths,
//! broadcast operands, inactive (constant) operands, a repeated operand slot, aliasing operands
//! (the reference fallback), and `-0.0` and NaN values and seeds. The forward values of both
//! interpreters are compared too, by `assert_fast_matches_reference`.

use summer4_expr::{BinaryOp, UnaryOp};

use super::plan::Slot;
use super::testkit::{In, Rng, assert_fast_matches_reference};
use super::*;

fn st(b: &mut TapeBuilder, n: usize) -> Slot {
    b.input(InputKind::State, n)
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// Fixed input values, then seeds drawn from a pool of awkward values (`-0.0`, `0.0`, NaN,
/// infinities) on every active non-input slot: the adjoints at every active slot must be equal
/// bit for bit between the fast and the reference reverse.
fn fixed(tape: &Tape, ins: &[(Slot, Vec<f64>)], seed: u64) {
    let pool = [-0.0, 0.0, f64::NAN, 1.5, -2.0, f64::INFINITY, 1e-300, -0.0];
    let mut rng = Rng(seed | 1);
    let mut fast = tape.clone();
    fast.fast_kernels = true;
    let mut refr = tape.clone();
    refr.fast_kernels = false;
    let mut ws = tape.new_ws::<f64>();
    for (s, v) in ins {
        for (i, x) in v.iter().enumerate() {
            ws[s.at(i)] = *x;
        }
    }
    tape.forward(&mut ws);
    let is_input = |e: usize| {
        tape.layout
            .inputs
            .iter()
            .any(|(_, s)| s.range().contains(&e))
    };
    for _ in 0..4 {
        let mut af = vec![0.0; ws.len()];
        for e in 0..ws.len() {
            if tape.info.slot_active[e] && !is_input(e) {
                af[e] = pool[(rng.next() * pool.len() as f64) as usize];
            }
        }
        let mut ar = af.clone();
        fast.reverse(&ws, &mut af);
        refr.reverse(&ws, &mut ar);
        for e in 0..ws.len() {
            if tape.info.slot_active[e] {
                assert!(
                    same(af[e], ar[e]),
                    "adj[{e}] fast {:?} ref {:?}",
                    af[e],
                    ar[e]
                );
            }
        }
    }
}

/// Values for a slot of `n` elements with awkward entries.
fn awkward(n: usize, salt: usize) -> Vec<f64> {
    let pool = [-0.0, 0.0, f64::NAN, 0.5, -3.0, 2.0, 1e-3];
    (0..n).map(|i| pool[(i + salt) % pool.len()]).collect()
}

#[test]
fn unary_reverse_matches() {
    for op in [
        UnaryOp::Neg,
        UnaryOp::Exp,
        UnaryOp::Log,
        UnaryOp::Abs,
        UnaryOp::Tanh,
        UnaryOp::Sqrt,
        UnaryOp::Floor,
        UnaryOp::Sin,
        UnaryOp::Cos,
    ] {
        let mut b = TapeBuilder::new();
        let x = st(&mut b, 7);
        let out = b.alloc(7);
        b.push(Instr::Unary { op, x, out });
        // A constant operand: the instruction is inactive and skipped.
        let c = b.constant(&[0.5; 7]);
        let o2 = b.alloc(7);
        b.push(Instr::Unary { op, x: c, out: o2 });
        let t = b.finish();
        assert!(t.info.instr_active[0] && !t.info.instr_active[1]);
        assert_fast_matches_reference(&t, &[In::rand(x, 0.2, 2.0)], 11);
        fixed(&t, &[(x, awkward(7, 0))], 12);
    }
}

#[test]
fn binary_reverse_matches_in_every_shape_and_activity() {
    for op in [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Pow,
        BinaryOp::Maximum,
        BinaryOp::Minimum,
    ] {
        for (la, lb) in [(6, 6), (1, 6), (6, 1), (1, 1)] {
            // 0: both inputs; 1: `a` constant; 2: `b` constant.
            for variant in 0..3 {
                let mut b = TapeBuilder::new();
                let mut ins = Vec::new();
                let mut fixed_in = Vec::new();
                let a = if variant == 1 {
                    b.constant(&awkward(la, 1))
                } else {
                    let s = st(&mut b, la);
                    ins.push(In::rand(s, 0.3, 2.0));
                    fixed_in.push((s, awkward(la, 1)));
                    s
                };
                let c = if variant == 2 {
                    b.constant(&awkward(lb, 3))
                } else {
                    let s = st(&mut b, lb);
                    ins.push(In::rand(s, 0.3, 2.0));
                    fixed_in.push((s, awkward(lb, 3)));
                    s
                };
                // Keep one input so the tape has an active instruction.
                if ins.is_empty() {
                    continue;
                }
                let out = b.alloc(6);
                b.push(Instr::Binary { op, a, b: c, out });
                let t = b.finish();
                assert!(t.slow_instrs().is_empty());
                assert_fast_matches_reference(&t, &ins, 21);
                fixed(&t, &fixed_in, 22);
            }
        }
    }
}

#[test]
fn repeated_and_aliasing_operands_match() {
    for op in [BinaryOp::Mul, BinaryOp::Div, BinaryOp::Maximum] {
        // The same slot twice, full and broadcast (the latter falls back).
        for len in [5usize, 1] {
            let mut b = TapeBuilder::new();
            let x = st(&mut b, len);
            let out = b.alloc(5);
            b.push(Instr::Binary {
                op,
                a: x,
                b: x,
                out,
            });
            let t = b.finish();
            assert_fast_matches_reference(&t, &[In::rand(x, 0.3, 2.0)], 31);
            fixed(&t, &[(x, awkward(len, 2))], 32);
        }
    }
    // Operands that partially overlap (the reference arm runs).
    let mut b = TapeBuilder::new();
    let x = st(&mut b, 8);
    let a = Slot { off: x.off, len: 5 };
    let c = Slot {
        off: x.off + 3,
        len: 5,
    };
    let out = b.alloc(5);
    b.push(Instr::Binary {
        op: BinaryOp::Mul,
        a,
        b: c,
        out,
    });
    let t = b.finish();
    assert!(t.slow_instrs().is_empty());
    assert_fast_matches_reference(&t, &[In::rand(x, 0.3, 2.0)], 33);
    fixed(&t, &[(x, awkward(8, 4))], 34);
}

#[test]
fn copy_stack_gather_family_reverse_matches() {
    let mut b = TapeBuilder::new();
    let x = st(&mut b, 16);
    let y = st(&mut b, 3);
    let k = b.constant(&[1.0, 2.0, 3.0]);
    let cp = b.alloc(16);
    b.push(Instr::Copy { src: x, out: cp });
    // `k` is constant: its part gets no accumulation.
    let sk = b.alloc(22);
    b.push(Instr::Stack {
        xs: vec![y, x, k].into(),
        out: sk,
    });
    // The same part twice.
    let sk2 = b.alloc(6);
    b.push(Instr::Stack {
        xs: vec![y, y].into(),
        out: sk2,
    });
    let runs = b.idx(vec![0u32, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7]);
    let g1 = b.alloc(12);
    b.push(Instr::Gather {
        x,
        idx: runs,
        out: g1,
    });
    let shuffle = b.idx(vec![5u32, 3, 9, 1, 0, 15, 2, 8, 7, 7, 4, 6]);
    let g2 = b.alloc(12);
    b.push(Instr::Gather {
        x,
        idx: shuffle,
        out: g2,
    });
    let short = b.idx(vec![2u32, 3, 4]);
    let g3 = b.alloc(3);
    b.push(Instr::Gather {
        x,
        idx: short,
        out: g3,
    });
    // Repeated runs: the same rows gathered twice.
    let rep = b.idx(vec![0u32, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7]);
    let g4 = b.alloc(16);
    b.push(Instr::Gather {
        x,
        idx: rep,
        out: g4,
    });
    let t = b.finish();
    assert!(t.pools.runs(runs).is_some() && t.pools.runs(shuffle).is_none());
    assert!(t.slow_instrs().is_empty());
    let ins = [In::rand(x, 0.3, 2.0), In::rand(y, 0.3, 2.0)];
    assert_fast_matches_reference(&t, &ins, 51);
    fixed(&t, &[(x, awkward(16, 0)), (y, awkward(3, 3))], 52);
}

#[test]
fn reductions_reverse_match() {
    let mut b = TapeBuilder::new();
    let x = st(&mut b, 16);
    let idx = b.idx(vec![15u32, 0, 7, 7, 3]);
    let gs = b.alloc(1);
    b.push(Instr::GatherSum { x, idx, out: gs });
    let s = b.alloc(1);
    b.push(Instr::Sum { x, out: s });
    let m = b.alloc(1);
    b.push(Instr::Mean { x, out: m });
    let t = b.finish();
    assert_fast_matches_reference(&t, &[In::rand(x, 0.3, 2.0)], 61);
    fixed(&t, &[(x, awkward(16, 1))], 62);
}

#[test]
fn segment_sum_reverse_matches() {
    let codes: Vec<i32> = vec![0, 1, 2, 3, 4, 5, 6, 7, -1, -1, 8, 9, 10, 11, 0, 1];
    for x_len in [16usize, 1] {
        let mut b = TapeBuilder::new();
        let x = st(&mut b, x_len);
        let ids = b.codes(codes.clone());
        let out = b.alloc(12);
        b.push(Instr::SegmentSum { x, ids, out });
        let t = b.finish();
        assert!(t.pools.code_runs_of(ids).is_some());
        assert_fast_matches_reference(&t, &[In::rand(x, 0.3, 2.0)], 71);
        fixed(&t, &[(x, awkward(x_len, 2))], 72);
    }
    let mut b = TapeBuilder::new();
    let x = st(&mut b, 9);
    let ids = b.codes(vec![2i32, 0, 1, 2, 0, 1, 1, 0, 2]);
    let out = b.alloc(3);
    b.push(Instr::SegmentSum { x, ids, out });
    let t = b.finish();
    assert!(t.pools.code_runs_of(ids).is_none());
    assert_fast_matches_reference(&t, &[In::rand(x, 0.3, 2.0)], 73);
}

#[test]
fn scatter_add_reverse_matches() {
    for neg in [false, true] {
        for vals_len in [12usize, 1] {
            for kind in 0..3 {
                if vals_len == 12 && kind == 2 {
                    continue;
                }
                let mut b = TapeBuilder::new();
                let dy = b.alloc(16);
                b.push(Instr::Zero { out: dy });
                let vals = st(&mut b, vals_len);
                let idx = match kind {
                    0 => b.idx(vec![0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1]),
                    1 => b.idx(vec![5u32, 3, 5, 1, 0, 15, 2, 8, 7, 7, 4, 6]),
                    _ => b.idx(vec![4u32, 4, 4]),
                };
                b.push(Instr::ScatterAdd { dy, vals, idx, neg });
                // A second scatter of constants: inactive, never touches an adjoint.
                let cv = b.constant(&[1.0; 3]);
                let i2 = b.idx(vec![0u32, 1, 2]);
                b.push(Instr::ScatterAdd {
                    dy,
                    vals: cv,
                    idx: i2,
                    neg: false,
                });
                let t = b.finish();
                assert_fast_matches_reference(&t, &[In::rand(vals, 0.3, 2.0)], 81 + kind);
                fixed(&t, &[(vals, awkward(vals_len, 1))], 82);
            }
        }
    }
}

#[test]
fn masks_and_where_reverse_match() {
    let mask_v: Vec<bool> = (0..10).map(|i| i % 3 != 0).collect();
    for (la, lb) in [(10, 10), (1, 10), (10, 1), (1, 1)] {
        for same_slot in [false, true] {
            if same_slot && la != lb {
                continue;
            }
            let mut b = TapeBuilder::new();
            let new = st(&mut b, la);
            let prev = if same_slot { new } else { st(&mut b, lb) };
            let mask = b.mask(mask_v.clone());
            let out = b.alloc(10);
            b.push(Instr::MaskSelect {
                mask,
                new,
                prev,
                out,
            });
            let c = st(&mut b, 10);
            let w = b.alloc(10);
            b.push(Instr::Where {
                c,
                a: new,
                b: prev,
                out: w,
            });
            let t = b.finish();
            let mut ins = vec![
                In::rand(new, 0.3, 2.0),
                In::around(
                    c,
                    &[0.0, 1.0, -1.0, 0.0, 2.0, f64::NAN, -0.0, 1.0, 0.0, 3.0],
                    0.0,
                ),
            ];
            if !same_slot {
                ins.push(In::rand(prev, 0.3, 2.0));
            }
            assert_fast_matches_reference(&t, &ins, 91);
            let cv = vec![0.0, 1.0, -1.0, 0.0, 2.0, f64::NAN, -0.0, 1.0, 0.0, 3.0];
            let mut fi = vec![(new, awkward(la, 0)), (c, cv)];
            if !same_slot {
                fi.push((prev, awkward(lb, 2)));
            }
            fixed(&t, &fi, 93);
        }
    }
    // Constant branches: only one side of `MaskSelect` and `Where` is active.
    for const_new in [false, true] {
        let mut b = TapeBuilder::new();
        let (new, prev) = if const_new {
            (b.constant(&[1.0; 10]), st(&mut b, 10))
        } else {
            (st(&mut b, 10), b.constant(&[2.0; 10]))
        };
        let live = if const_new { prev } else { new };
        let mask = b.mask(mask_v.clone());
        let out = b.alloc(10);
        b.push(Instr::MaskSelect {
            mask,
            new,
            prev,
            out,
        });
        let t = b.finish();
        assert_fast_matches_reference(&t, &[In::rand(live, 0.3, 2.0)], 94);
    }
    // MaskedScale, with `x` or `s` constant.
    for kind in 0..3 {
        let mut b = TapeBuilder::new();
        let x = if kind == 1 {
            b.constant(&[1.5; 10])
        } else {
            st(&mut b, 10)
        };
        let s = if kind == 2 {
            b.constant(&[0.7])
        } else {
            st(&mut b, 1)
        };
        let mask = b.mask(mask_v.clone());
        let out = b.alloc(10);
        b.push(Instr::MaskedScale { mask, x, s, out });
        let t = b.finish();
        let mut ins = Vec::new();
        let mut fi = Vec::new();
        if kind != 1 {
            ins.push(In::rand(x, 0.3, 2.0));
            fi.push((x, awkward(10, 1)));
        }
        if kind != 2 {
            ins.push(In::rand(s, 0.3, 2.0));
            fi.push((s, vec![-0.0]));
        }
        assert_fast_matches_reference(&t, &ins, 95);
        fixed(&t, &fi, 96);
    }
}

/// A flow tape, its inputs and fixed awkward values.
type FlowCase = (Tape, Vec<In>, Vec<(Slot, Vec<f64>)>);

/// Which of rate, y and weight are constants (bits 0, 1, 2).
fn flow_tape(
    rate_len: usize,
    gather: u8,
    weight: Option<usize>,
    minus: u8,
    plus: u8,
    consts: u8,
    fused: bool,
) -> FlowCase {
    const E: usize = 12;
    const N: usize = 16;
    let mut b = TapeBuilder::new();
    let mut ins = Vec::new();
    let mut fi = Vec::new();
    let mut slot = |b: &mut TapeBuilder, n: usize, is_const: bool, salt: usize| {
        if is_const {
            b.constant(&awkward(n, salt))
        } else {
            let s = b.input(InputKind::State, n);
            ins.push(In::rand(s, 0.3, 2.0));
            fi.push((s, awkward(n, salt)));
            s
        }
    };
    let rate = slot(&mut b, rate_len, consts & 1 != 0, 0);
    let y = slot(&mut b, N, consts & 2 != 0, 2);
    let w = weight.map(|n| slot(&mut b, n, consts & 4 != 0, 4));
    let pick = |b: &mut TapeBuilder, kind: u8, runs: Vec<u32>, shuffled: Vec<u32>| match kind {
        0 => None,
        1 => Some(b.idx(runs)),
        _ => Some(b.idx(shuffled)),
    };
    let g = pick(
        &mut b,
        gather,
        vec![0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7],
        vec![3, 0, 0, 5, 9, 15, 2, 8, 7, 7, 4, 6],
    );
    let mi = pick(
        &mut b,
        minus,
        vec![0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7],
        vec![0, 0, 2, 3, 3, 3, 1, 5, 4, 0, 6, 7],
    );
    let pl = pick(
        &mut b,
        plus,
        vec![4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        vec![1, 3, 1, 15, 14, 12, 4, 4, 9, 9, 10, 11],
    );
    if fused {
        let dy = b.alloc(N);
        b.push(Instr::Zero { out: dy });
        let mass = b.alloc(E);
        b.push(Instr::FlowAccum {
            rate,
            gather: g,
            y,
            weight: w,
            minus: mi,
            plus: pl,
            dy,
            mass,
        });
    } else {
        let weight = w.unwrap_or_else(|| b.constant(&[1.0; E]));
        let mass = b.alloc(E);
        b.push(Instr::FlowMass {
            rate,
            src: g,
            y,
            weight,
            out: mass,
        });
        let dy = b.alloc(N);
        b.push(Instr::Zero { out: dy });
        if let Some(mi) = mi {
            b.push(Instr::ScatterAdd {
                dy,
                vals: mass,
                idx: mi,
                neg: true,
            });
        }
        if let Some(pl) = pl {
            b.push(Instr::ScatterAdd {
                dy,
                vals: mass,
                idx: pl,
                neg: false,
            });
        }
    }
    (b.finish(), ins, fi)
}

#[test]
fn flow_mass_and_flow_accum_reverse_match() {
    let mut case = 0u64;
    for fused in [true, false] {
        for rate_len in [12usize, 1] {
            for gather in [0u8, 1, 2] {
                for weight in [None, Some(12usize), Some(1)] {
                    for (minus, plus) in [(0u8, 0u8), (1, 1), (2, 2), (1, 0), (0, 2), (2, 1)] {
                        for consts in [0u8, 1, 2, 4, 3, 5, 6] {
                            if weight.is_none() && consts & 4 != 0 {
                                continue;
                            }
                            case += 1;
                            let (t, ins, fi) =
                                flow_tape(rate_len, gather, weight, minus, plus, consts, fused);
                            if ins.is_empty() {
                                continue;
                            }
                            assert!(t.slow_instrs().is_empty(), "case {case}");
                            assert_fast_matches_reference(&t, &ins, 2000 + case);
                            if case.is_multiple_of(7) {
                                fixed(&t, &fi, 3000 + case);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn flow_accum_aliasing_operands_fall_back_and_match() {
    // `rate` and `weight` the same slot, and `rate` and `y` the same slot with an indexed gather.
    for kind in 0..2 {
        let mut b = TapeBuilder::new();
        let rate = st(&mut b, 12);
        let (y, weight) = if kind == 0 {
            (st(&mut b, 16), Some(rate))
        } else {
            (rate, None)
        };
        let g = b.idx(vec![3u32, 0, 0, 5, 9, 11, 2, 8, 7, 7, 4, 6]);
        let pl = b.idx(vec![1u32, 3, 1, 15, 14, 12, 4, 4, 9, 9, 10, 11]);
        let dy = b.alloc(16);
        b.push(Instr::Zero { out: dy });
        let mass = b.alloc(12);
        b.push(Instr::FlowAccum {
            rate,
            gather: Some(g),
            y,
            weight,
            minus: None,
            plus: Some(pl),
            dy,
            mass,
        });
        let t = b.finish();
        assert!(t.slow_instrs().is_empty());
        let mut ins = vec![In::rand(rate, 0.3, 2.0)];
        if kind == 0 {
            ins.push(In::rand(y, 0.3, 2.0));
        }
        assert_fast_matches_reference(&t, &ins, 4000 + kind);
    }
}

#[test]
fn matvec_family_reverse_matches() {
    for k in [1usize, 2, 3, 4, 7] {
        // 0: both inputs; 1: `m` constant; 2: `x` constant.
        for variant in 0..3 {
            let mut b = TapeBuilder::new();
            let mut ins = Vec::new();
            let mut fi = Vec::new();
            let m = if variant == 1 {
                b.constant(&awkward(k * k, 0))
            } else {
                let s = st(&mut b, k * k);
                ins.push(In::rand(s, 0.2, 2.0));
                fi.push((s, awkward(k * k, 0)));
                s
            };
            let x = if variant == 2 {
                b.constant(&awkward(k, 2))
            } else {
                let s = st(&mut b, k);
                ins.push(In::rand(s, 0.2, 2.0));
                fi.push((s, awkward(k, 2)));
                s
            };
            let mv = b.alloc(k);
            b.push(Instr::MatVec {
                m,
                x,
                k: k as u32,
                out: mv,
            });
            let mt = b.alloc(k * k);
            b.push(Instr::Transpose {
                m,
                k: k as u32,
                out: mt,
            });
            let mvt = b.alloc(k);
            b.push(Instr::MatVecT {
                m,
                mt,
                x,
                k: k as u32,
                out: mvt,
            });
            let t = b.finish();
            assert!(t.slow_instrs().is_empty());
            assert_fast_matches_reference(&t, &ins, 7 + k as u64);
            fixed(&t, &fi, 8);
        }
    }
}

#[test]
fn inactive_instructions_leave_their_adjoints_untouched() {
    // A chain on a constant is skipped: stale adjoints in its (inactive) operand stay as left.
    let mut b = TapeBuilder::new();
    let x = st(&mut b, 4);
    let c = b.constant(&[1.0, 2.0, 3.0, 4.0]);
    let sq = b.alloc(4);
    b.push(Instr::Binary {
        op: BinaryOp::Mul,
        a: c,
        b: c,
        out: sq,
    });
    let out = b.alloc(4);
    b.push(Instr::Binary {
        op: BinaryOp::Mul,
        a: x,
        b: sq,
        out,
    });
    let t = b.finish();
    assert!(!t.info.instr_active[0] && t.info.instr_active[1]);
    let ws = {
        let mut ws = t.new_ws::<f64>();
        ws[x.range()].copy_from_slice(&[0.5, 1.0, 1.5, 2.0]);
        t.forward(&mut ws);
        ws
    };
    let mut adj = vec![7.0; ws.len()];
    t.zero_active_adj(&mut adj);
    adj[out.range()].fill(1.0);
    t.reverse(&ws, &mut adj);
    assert!(adj[c.range()].iter().all(|v| *v == 7.0));
    // `sq` is inactive too (a constant product): not zeroed, not accumulated.
    assert!(adj[sq.range()].iter().all(|v| *v == 7.0));
    assert_eq!(adj[x.range()], [1.0, 4.0, 9.0, 16.0]);
}
