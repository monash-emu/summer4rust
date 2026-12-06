//! Tests of the fast forward kernels against the reference interpreter (card A2): exact equality
//! (bit for bit, NaN equal to NaN) of every workspace element, in `f64` and `Dual64`, on tapes
//! that cover each instruction with a fast arm, its run paths and indexed paths, broadcast
//! operands, a repeated operand slot, a partial overlap (the reference fallback), and `-0.0` and
//! NaN inputs. Every other tape test in `tests.rs` and `hermite_tests.rs` also runs through the
//! fast interpreter, because `Tape::forward` dispatches on `fast_kernels` (default on).

use summer4_expr::{BinaryOp, UnaryOp};

use super::plan::{Run, Slot};
use super::testkit::{In, assert_fast_matches_reference};
use super::*;

fn st(b: &mut TapeBuilder, n: usize) -> Slot {
    b.input(InputKind::State, n)
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// Forward with explicit input values, fast against reference, `f64` bits (so the sign of zero
/// counts).
fn fixed(tape: &Tape, ins: &[(Slot, Vec<f64>)]) {
    let run = |fast: bool| {
        let mut t = tape.clone();
        t.fast_kernels = fast;
        let mut ws = t.new_ws::<f64>();
        for (s, v) in ins {
            for (i, x) in v.iter().enumerate() {
                ws[s.at(i)] = *x;
            }
        }
        t.forward(&mut ws);
        ws
    };
    let (f, r) = (run(true), run(false));
    for (e, (a, b)) in f.iter().zip(&r).enumerate() {
        assert!(same(*a, *b), "ws[{e}] fast {a:?} ref {b:?}");
    }
}

#[test]
fn unary_ops_match() {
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
        let t = b.finish();
        assert!(t.slow_instrs().is_empty());
        assert_fast_matches_reference(&t, &[In::rand(x, 0.2, 2.0)], 11);
        fixed(
            &t,
            &[(x, vec![-0.0, 0.0, f64::NAN, -1.5, 1.5, f64::INFINITY, 0.0])],
        );
    }
}

#[test]
fn binary_ops_match_in_every_broadcast_shape() {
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
            let mut b = TapeBuilder::new();
            let a = st(&mut b, la);
            let c = st(&mut b, lb);
            let out = b.alloc(6);
            b.push(Instr::Binary { op, a, b: c, out });
            let t = b.finish();
            assert!(t.slow_instrs().is_empty());
            let ins = [In::rand(a, 0.3, 2.0), In::rand(c, 0.3, 2.0)];
            assert_fast_matches_reference(&t, &ins, 21);
            let va: Vec<f64> = [-0.0, 0.0, f64::NAN, 2.0, -2.0, 0.5][..la].to_vec();
            let vb: Vec<f64> = [0.0, -0.0, 1.0, f64::NAN, 0.5, -3.0][..lb].to_vec();
            fixed(&t, &[(a, va), (c, vb)]);
        }
    }
}

#[test]
fn repeated_operand_slot_matches() {
    let mut b = TapeBuilder::new();
    let x = st(&mut b, 5);
    let sq = b.alloc(5);
    b.push(Instr::Binary {
        op: BinaryOp::Mul,
        a: x,
        b: x,
        out: sq,
    });
    let dv = b.alloc(5);
    b.push(Instr::Binary {
        op: BinaryOp::Div,
        a: x,
        b: x,
        out: dv,
    });
    let t = b.finish();
    assert_fast_matches_reference(&t, &[In::rand(x, 0.3, 2.0)], 31);
}

#[test]
fn partial_overlap_runs_the_reference_arm() {
    let mut b = TapeBuilder::new();
    let x = st(&mut b, 4);
    b.alloc(6);
    // The output starts inside the operand: breaks the layout invariant.
    let out = Slot {
        off: x.off + 2,
        len: 4,
    };
    b.push(Instr::Unary {
        op: UnaryOp::Neg,
        x,
        out,
    });
    let t = b.finish();
    assert_eq!(t.slow_instrs(), vec![0]);
    assert_fast_matches_reference(&t, &[In::rand(x, 0.3, 2.0)], 41);
}

#[test]
fn copy_stack_zero_and_gather_match() {
    let mut b = TapeBuilder::new();
    let x = st(&mut b, 16);
    let y = st(&mut b, 3);
    let cp = b.alloc(16);
    b.push(Instr::Copy { src: x, out: cp });
    let sk = b.alloc(19);
    b.push(Instr::Stack {
        xs: vec![y, x].into(),
        out: sk,
    });
    let z = b.alloc(4);
    b.push(Instr::Zero { out: z });
    // Runs: 12 entries in three runs of four.
    let runs = b.idx(vec![0u32, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7]);
    let g1 = b.alloc(12);
    b.push(Instr::Gather {
        x,
        idx: runs,
        out: g1,
    });
    // No runs: a shuffle.
    let shuffle = b.idx(vec![5u32, 3, 9, 1, 0, 15, 2, 8, 7, 7, 4, 6]);
    let g2 = b.alloc(12);
    b.push(Instr::Gather {
        x,
        idx: shuffle,
        out: g2,
    });
    // Short index: no runs recorded.
    let short = b.idx(vec![2u32, 3, 4]);
    let g3 = b.alloc(3);
    b.push(Instr::Gather {
        x,
        idx: short,
        out: g3,
    });
    let t = b.finish();
    assert!(t.pools.runs(runs).is_some());
    assert!(t.pools.runs(shuffle).is_none());
    assert!(t.slow_instrs().is_empty());
    assert_fast_matches_reference(&t, &[In::rand(x, 0.3, 2.0), In::rand(y, 0.3, 2.0)], 51);
}

#[test]
fn reductions_match() {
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
    let vals: Vec<f64> = (0..16)
        .map(|i| {
            if i % 5 == 0 {
                -0.0
            } else {
                1e16 * f64::from(i)
            }
        })
        .collect();
    fixed(&t, &[(x, vals)]);
}

#[test]
fn segment_sum_runs_and_fallbacks_match() {
    // 16 entries, groups 0..4 / 4..8 / skipped / 8..12, then a repeat of 0..2.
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
        let v: Vec<f64> = (0..x_len)
            .map(|i| if i % 3 == 0 { -0.0 } else { 0.25 * i as f64 })
            .collect();
        fixed(&t, &[(x, v)]);
    }
    // Ids without runs: reference arm.
    let mut b = TapeBuilder::new();
    let x = st(&mut b, 9);
    let ids = b.codes(vec![2i32, 0, 1, 2, 0, 1, 1, 0, 2]);
    let out = b.alloc(3);
    b.push(Instr::SegmentSum { x, ids, out });
    let t = b.finish();
    assert!(t.pools.code_runs_of(ids).is_none());
    assert_fast_matches_reference(&t, &[In::rand(x, 0.3, 2.0)], 72);
}

#[test]
fn scatter_add_paths_match() {
    // `dy` first, then values above it (so `dy` and `vals` are disjoint either way).
    for neg in [false, true] {
        for vals_len in [12usize, 1] {
            for kind in 0..3 {
                let mut b = TapeBuilder::new();
                let dy = b.alloc(16);
                b.push(Instr::Zero { out: dy });
                let vals = st(&mut b, vals_len);
                let idx = match kind {
                    // runs, with a repeat (new run) at the end
                    0 => b.idx(vec![0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1]),
                    // no runs (shuffle with repeats)
                    1 => b.idx(vec![5u32, 3, 5, 1, 0, 15, 2, 8, 7, 7, 4, 6]),
                    // short: no runs recorded
                    _ => b.idx(vec![4u32, 4, 4]),
                };
                b.push(Instr::ScatterAdd { dy, vals, idx, neg });
                let t = b.finish();
                // Keep `vals` of length `n` when it is not a broadcast value.
                if vals_len == 12 && kind == 2 {
                    continue;
                }
                assert_fast_matches_reference(&t, &[In::rand(vals, 0.3, 2.0)], 81 + kind);
                let v: Vec<f64> = (0..vals_len)
                    .map(|i| if i % 2 == 0 { -0.0 } else { f64::NAN })
                    .collect();
                fixed(&t, &[(vals, v)]);
            }
        }
    }
}

#[test]
fn masks_and_where_match() {
    let mask_v: Vec<bool> = (0..10).map(|i| i % 3 != 0).collect();
    for (la, lb) in [(10, 10), (1, 10), (10, 1), (1, 1)] {
        let mut b = TapeBuilder::new();
        let new = st(&mut b, la);
        let prev = st(&mut b, lb);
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
        assert!(t.slow_instrs().is_empty());
        let ins = [
            In::rand(new, 0.3, 2.0),
            In::rand(prev, 0.3, 2.0),
            In::around(
                c,
                &[0.0, 1.0, -1.0, 0.0, 2.0, f64::NAN, -0.0, 1.0, 0.0, 3.0],
                0.0,
            ),
        ];
        assert_fast_matches_reference(&t, &ins, 91);
    }
    let mut b = TapeBuilder::new();
    let x = st(&mut b, 10);
    let s = st(&mut b, 1);
    let mask = b.mask(mask_v);
    let out = b.alloc(10);
    b.push(Instr::MaskedScale { mask, x, s, out });
    let t = b.finish();
    assert_fast_matches_reference(&t, &[In::rand(x, 0.3, 2.0), In::rand(s, 0.3, 2.0)], 92);
    fixed(
        &t,
        &[
            (
                x,
                vec![-0.0, 1.0, f64::NAN, 2.0, -0.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            ),
            (s, vec![0.0]),
        ],
    );
}

/// One flow: `rate_len` rates, gather (`runs` or shuffled or none), weight (length `E`, 1 or
/// none), `minus` and `plus` index kinds (0 none, 1 runs, 2 indexed).
fn flow_tape(
    rate_len: usize,
    gather: u8,
    weight: Option<usize>,
    minus: u8,
    plus: u8,
    fused: bool,
) -> (Tape, Vec<In>) {
    const E: usize = 12;
    const N: usize = 16;
    let mut b = TapeBuilder::new();
    let rate = st(&mut b, rate_len);
    let y = st(&mut b, N);
    let w = weight.map(|n| st(&mut b, n));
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
    let mut ins = vec![In::rand(rate, 0.3, 2.0), In::rand(y, 0.3, 2.0)];
    if let Some(w) = w {
        ins.push(In::rand(w, 0.3, 2.0));
    }
    (b.finish(), ins)
}

#[test]
fn flow_mass_and_flow_accum_match() {
    let mut case = 0u64;
    for fused in [true, false] {
        for rate_len in [12usize, 1] {
            for gather in [0u8, 1, 2] {
                for weight in [None, Some(12usize), Some(1)] {
                    for minus in [0u8, 1, 2] {
                        for plus in [0u8, 1, 2] {
                            case += 1;
                            let (t, ins) = flow_tape(rate_len, gather, weight, minus, plus, fused);
                            assert!(t.slow_instrs().is_empty(), "case {case}");
                            assert_fast_matches_reference(&t, &ins, 1000 + case);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn flow_accum_run_paths_are_taken() {
    let (t, _) = flow_tape(12, 1, Some(12), 1, 1, true);
    let Instr::FlowAccum {
        gather,
        minus,
        plus,
        ..
    } = &t.instrs[1]
    else {
        panic!("expected FlowAccum")
    };
    for id in [gather.unwrap(), minus.unwrap(), plus.unwrap()] {
        let runs = t.pools.runs(id).expect("runs");
        assert!(runs.len() <= 3);
    }
    assert_eq!(
        t.pools.runs(plus.unwrap()).unwrap(),
        &[Run {
            k0: 0,
            j0: 4,
            len: 12
        }]
    );
}

#[test]
fn flow_accum_nan_and_negative_zero_inputs_match() {
    let (t, ins) = flow_tape(12, 1, Some(12), 1, 1, true);
    let rate: Vec<f64> = (0..12)
        .map(|i| if i == 3 { f64::NAN } else { -0.0 })
        .collect();
    let y: Vec<f64> = (0..16)
        .map(|i| if i % 2 == 0 { -0.0 } else { 1.5 })
        .collect();
    let w: Vec<f64> = (0..12)
        .map(|i| if i == 5 { f64::INFINITY } else { 0.0 })
        .collect();
    fixed(
        &t,
        &[(ins[0].slot, rate), (ins[1].slot, y), (ins[2].slot, w)],
    );
}

#[test]
fn matvec_family_matches() {
    for k in [1usize, 2, 3, 4, 7] {
        let mut b = TapeBuilder::new();
        let m = st(&mut b, k * k);
        let x = st(&mut b, k);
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
        assert_fast_matches_reference(
            &t,
            &[In::rand(m, 0.2, 2.0), In::rand(x, 0.2, 2.0)],
            7 + k as u64,
        );
        let mv_: Vec<f64> = (0..k * k)
            .map(|i| if i % 2 == 0 { -0.0 } else { 1e-3 })
            .collect();
        let xv: Vec<f64> = (0..k)
            .map(|i| if i == 0 { f64::NAN } else { -0.0 })
            .collect();
        fixed(&t, &[(m, mv_), (x, xv)]);
    }
}
