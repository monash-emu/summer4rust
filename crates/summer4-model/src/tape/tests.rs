//! Per-instruction tests (spec §10.1, X10-X12): forward on hand cases, reverse against central
//! finite differences and against the dual-number JVP (dot-product identity), dual primal
//! equality, edge cases.

use std::sync::Arc;

use summer4_expr::kernels;
use summer4_expr::registry::DynFn;
use summer4_expr::scalar::Dual64;
use summer4_expr::{BinaryOp, ExprError, InterpKind, Kind, Scalar, UnaryOp};

use super::plan::{Run, code_runs, index_runs};
use super::testkit::{In, assert_fast_matches_reference, check, run_f64};
use super::*;

fn state(b: &mut TapeBuilder, n: usize) -> Slot {
    b.input(InputKind::State, n)
}

fn assert_close(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-14 * (1.0 + want.abs()),
        "got {got}, want {want}"
    );
}

fn vals(tape: &Tape, ins: &[(Slot, &[f64])], out: Slot) -> Vec<f64> {
    let mut ws = tape.new_ws::<f64>();
    for (s, v) in ins {
        for (i, x) in v.iter().enumerate() {
            ws[s.at(i)] = *x;
        }
    }
    tape.forward(&mut ws);
    ws[out.range()].to_vec()
}

/// Reverse with `seed` at `out`; returns the adjoint of `of`.
fn grad(tape: &Tape, ins: &[(Slot, &[f64])], out: Slot, seed: &[f64], of: Slot) -> Vec<f64> {
    let mut ws = tape.new_ws::<f64>();
    for (s, v) in ins {
        for (i, x) in v.iter().enumerate() {
            ws[s.at(i)] = *x;
        }
    }
    tape.forward(&mut ws);
    let mut adj = vec![0.0; ws.len()];
    for (i, v) in seed.iter().enumerate() {
        adj[out.at(i)] = *v;
    }
    tape.reverse(&ws, &mut adj);
    adj[of.range()].to_vec()
}

// ---------------------------------------------------------------- unary and binary

#[test]
fn unary_ops() {
    for (op, lo, hi) in [
        (UnaryOp::Neg, -1.0, 1.0),
        (UnaryOp::Exp, -1.0, 1.0),
        (UnaryOp::Log, 0.5, 2.0),
        (UnaryOp::Abs, 0.3, 2.0),
        (UnaryOp::Abs, -2.0, -0.3),
        (UnaryOp::Tanh, -1.0, 1.0),
        (UnaryOp::Sqrt, 0.5, 2.0),
        (UnaryOp::Floor, 0.1, 0.9),
        (UnaryOp::Sin, -1.0, 1.0),
        (UnaryOp::Cos, -1.0, 1.0),
    ] {
        let mut b = TapeBuilder::new();
        let x = state(&mut b, 5);
        let out = b.alloc(5);
        b.push(Instr::Unary { op, x, out });
        let t = b.finish();
        check(&t, &[In::rand(x, lo, hi)], &[out], true, 11);
        let xs = [lo, (lo + hi) / 2.0, hi, lo, hi];
        let got = vals(&t, &[(x, &xs)], out);
        for (g, xv) in got.iter().zip(xs) {
            assert_eq!(*g, kernels::unary(op, xv).0, "{op:?}");
        }
    }
}

#[test]
fn unary_edge_cases() {
    let mut b = TapeBuilder::new();
    let x = state(&mut b, 3);
    let out = b.alloc(3);
    b.push(Instr::Unary {
        op: UnaryOp::Log,
        x,
        out,
    });
    let t = b.finish();
    let xs = [0.0, -1.0, f64::NAN];
    let v = vals(&t, &[(x, &xs)], out);
    assert_eq!(v[0], f64::NEG_INFINITY);
    assert!(v[1].is_nan() && v[2].is_nan());
    // d log at 0 = inf.
    let g = grad(&t, &[(x, &xs)], out, &[1.0, 1.0, 1.0], x);
    assert_eq!(g[0], f64::INFINITY);

    // sign(0) = 0 for abs; sqrt'(0) = inf.
    let mut b = TapeBuilder::new();
    let x = state(&mut b, 1);
    let a = b.alloc(1);
    b.push(Instr::Unary {
        op: UnaryOp::Abs,
        x,
        out: a,
    });
    let t = b.finish();
    assert_eq!(grad(&t, &[(x, &[0.0])], a, &[1.0], x), vec![0.0]);
    let mut b = TapeBuilder::new();
    let x = state(&mut b, 1);
    let s = b.alloc(1);
    b.push(Instr::Unary {
        op: UnaryOp::Sqrt,
        x,
        out: s,
    });
    let t = b.finish();
    assert_eq!(grad(&t, &[(x, &[0.0])], s, &[1.0], x), vec![f64::INFINITY]);
}

#[test]
fn binary_ops_elementwise_and_broadcast() {
    for (op, la, ha, lb, hb) in [
        (BinaryOp::Add, -1.0, 1.0, -1.0, 1.0),
        (BinaryOp::Sub, -1.0, 1.0, -1.0, 1.0),
        (BinaryOp::Mul, -1.0, 1.0, -1.0, 1.0),
        (BinaryOp::Div, -1.0, 1.0, 0.5, 2.0),
        (BinaryOp::Pow, 0.5, 2.0, -1.0, 2.0),
        (BinaryOp::Maximum, -1.0, 1.0, -1.0, 1.0),
        (BinaryOp::Minimum, -1.0, 1.0, -1.0, 1.0),
    ] {
        for (la_len, lb_len) in [(5, 5), (5, 1), (1, 5)] {
            let mut b = TapeBuilder::new();
            let a = state(&mut b, la_len);
            let bb = state(&mut b, lb_len);
            let out = b.alloc(5);
            b.push(Instr::Binary { op, a, b: bb, out });
            let t = b.finish();
            check(
                &t,
                &[In::rand(a, la, ha), In::rand(bb, lb, hb)],
                &[out],
                true,
                23,
            );
        }
    }
}

#[test]
fn binary_edge_cases() {
    let mut b = TapeBuilder::new();
    let a = state(&mut b, 4);
    let bb = state(&mut b, 4);
    let mx = b.alloc(4);
    let mn = b.alloc(4);
    let pw = b.alloc(4);
    b.push(Instr::Binary {
        op: BinaryOp::Maximum,
        a,
        b: bb,
        out: mx,
    });
    b.push(Instr::Binary {
        op: BinaryOp::Minimum,
        a,
        b: bb,
        out: mn,
    });
    b.push(Instr::Binary {
        op: BinaryOp::Pow,
        a,
        b: bb,
        out: pw,
    });
    let t = b.finish();
    let av = [2.0, 1.0, f64::NAN, 0.0];
    let bv = [2.0, f64::NAN, 1.0, 0.0];
    let ins = [(a, &av[..]), (bb, &bv[..])];
    let m = vals(&t, &ins, mx);
    assert_eq!(m[0], 2.0);
    assert!(m[1].is_nan() && m[2].is_nan());
    assert_eq!(m[3], 0.0);
    // Ties split the cotangent evenly (JAX `_balanced_eq`).
    assert_eq!(grad(&t, &ins, mx, &[1.0; 4], a)[0], 0.5);
    assert_eq!(grad(&t, &ins, mx, &[1.0; 4], bb)[0], 0.5);
    assert_eq!(grad(&t, &ins, mn, &[1.0; 4], a)[0], 0.5);
    // pow(0, 0) = 1 with zero partials.
    assert_eq!(vals(&t, &ins, pw)[3], 1.0);
    assert_eq!(grad(&t, &ins, pw, &[0., 0., 0., 1.], a)[3], 0.0);
    assert_eq!(grad(&t, &ins, pw, &[0., 0., 0., 1.], bb)[3], 0.0);
    // 0 / 0 = NaN, 1 / 0 = inf.
    let mut b = TapeBuilder::new();
    let a = state(&mut b, 2);
    let bb = state(&mut b, 2);
    let dv = b.alloc(2);
    b.push(Instr::Binary {
        op: BinaryOp::Div,
        a,
        b: bb,
        out: dv,
    });
    let t = b.finish();
    let ins = [(a, &[0.0, 1.0][..]), (bb, &[0.0, 0.0][..])];
    let v = vals(&t, &ins, dv);
    assert!(v[0].is_nan());
    assert_eq!(v[1], f64::INFINITY);
}

// ---------------------------------------------------------------- masks and where

#[test]
fn masks_and_where() {
    let mut b = TapeBuilder::new();
    let a = state(&mut b, 4);
    let c = state(&mut b, 1);
    let x = state(&mut b, 4);
    let y = state(&mut b, 1);
    let gt = b.alloc(4);
    let lt = b.alloc(4);
    let both = b.alloc(4);
    let either = b.alloc(4);
    let not = b.alloc(4);
    let w = b.alloc(4);
    b.push(Instr::CmpMask {
        op: CmpOp::Gt,
        a,
        b: c,
        out: gt,
    });
    b.push(Instr::CmpMask {
        op: CmpOp::Lt,
        a,
        b: c,
        out: lt,
    });
    b.push(Instr::MaskAnd {
        a: gt,
        b: lt,
        out: both,
    });
    b.push(Instr::MaskOr {
        a: gt,
        b: lt,
        out: either,
    });
    b.push(Instr::MaskNot { x: gt, out: not });
    b.push(Instr::Where {
        c: gt,
        a: x,
        b: y,
        out: w,
    });
    let t = b.finish();
    let ins = [
        (a, &[1.0, 2.0, 3.0, f64::NAN][..]),
        (c, &[2.0][..]),
        (x, &[10.0, 20.0, 30.0, 40.0][..]),
        (y, &[-1.0][..]),
    ];
    assert_eq!(vals(&t, &ins, gt), vec![0.0, 0.0, 1.0, 0.0]);
    assert_eq!(vals(&t, &ins, lt), vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(vals(&t, &ins, both), vec![0.0; 4]);
    assert_eq!(vals(&t, &ins, either), vec![1.0, 0.0, 1.0, 0.0]);
    assert_eq!(vals(&t, &ins, not), vec![1.0, 1.0, 0.0, 1.0]);
    assert_eq!(vals(&t, &ins, w), vec![-1.0, -1.0, 30.0, -1.0]);
    // Cotangent goes to the taken branch only; a scalar branch sums.
    assert_eq!(grad(&t, &ins, w, &[1.0; 4], x), vec![0.0, 0.0, 1.0, 0.0]);
    assert_eq!(grad(&t, &ins, w, &[1.0; 4], y), vec![3.0]);
    check(
        &t,
        &[
            In::around(a, &[1.0, 2.5, 3.0, 0.0], 0.2),
            In::around(c, &[2.0], 0.0),
            In::rand(x, 1.0, 2.0),
            In::rand(y, 1.0, 2.0),
        ],
        &[w],
        true,
        5,
    );
}

// ---------------------------------------------------------------- copy, stack, index ops

#[test]
fn copy_stack_gather_family() {
    let mut b = TapeBuilder::new();
    let p = b.input(InputKind::Params, 6);
    let cp = b.alloc(3);
    let st = b.alloc(5);
    let ga = b.alloc(4);
    let gs = b.alloc(1);
    let sm = b.alloc(1);
    let mn = b.alloc(1);
    let sg = b.alloc(3);
    let idx = b.idx(vec![5u32, 0, 2, 2]);
    let ids = b.codes(vec![0i32, 2, -1, 2, 1, 0]);
    b.push(Instr::Copy {
        src: Slot {
            off: p.off + 2,
            len: 3,
        },
        out: cp,
    });
    b.push(Instr::Stack {
        xs: vec![cp, Slot { off: p.off, len: 2 }].into(),
        out: st,
    });
    b.push(Instr::Gather { x: p, idx, out: ga });
    b.push(Instr::GatherSum { x: p, idx, out: gs });
    b.push(Instr::Sum { x: p, out: sm });
    b.push(Instr::Mean { x: p, out: mn });
    b.push(Instr::SegmentSum { x: p, ids, out: sg });
    let t = b.finish();
    let pv = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let ins = [(p, &pv[..])];
    assert_eq!(vals(&t, &ins, cp), vec![3.0, 4.0, 5.0]);
    assert_eq!(vals(&t, &ins, st), vec![3.0, 4.0, 5.0, 1.0, 2.0]);
    assert_eq!(vals(&t, &ins, ga), vec![6.0, 1.0, 3.0, 3.0]);
    assert_eq!(vals(&t, &ins, gs), vec![13.0]);
    assert_eq!(vals(&t, &ins, sm), vec![21.0]);
    assert_eq!(vals(&t, &ins, mn), vec![3.5]);
    // ids: 0 <- {1,6}, 1 <- {5}, 2 <- {2,4}; the `-1` row is skipped.
    assert_eq!(vals(&t, &ins, sg), vec![7.0, 5.0, 6.0]);
    check(
        &t,
        &[In::rand(p, 0.5, 2.0)],
        &[cp, st, ga, gs, sm, mn, sg],
        true,
        3,
    );
}

#[test]
fn scatter_add_conserves_and_reverses() {
    // dy = 0; dy[src] -= m; dy[dst] += m.
    let mut b = TapeBuilder::new();
    let m = state(&mut b, 3);
    let dy = b.alloc(4);
    let src = b.idx(vec![0u32, 0, 1]);
    let dst = b.idx(vec![1u32, 2, 3]);
    b.push(Instr::Zero { out: dy });
    b.push(Instr::ScatterAdd {
        dy,
        vals: m,
        idx: src,
        neg: true,
    });
    b.push(Instr::ScatterAdd {
        dy,
        vals: m,
        idx: dst,
        neg: false,
    });
    let t = b.finish();
    let ins = [(m, &[1.0, 2.0, 4.0][..])];
    let d = vals(&t, &ins, dy);
    assert_eq!(d, vec![-3.0, -3.0, 2.0, 4.0]);
    assert_eq!(d.iter().sum::<f64>(), 0.0);
    // dm[e] = adj[dst[e]] - adj[src[e]].
    assert_eq!(
        grad(&t, &ins, dy, &[1.0, 2.0, 3.0, 4.0], m),
        vec![2.0 - 1.0, 3.0 - 1.0, 4.0 - 2.0]
    );
    check(&t, &[In::rand(m, 0.5, 2.0)], &[dy], true, 8);

    // A scalar value broadcasts over its indices.
    let mut b = TapeBuilder::new();
    let s = state(&mut b, 1);
    let dy = b.alloc(3);
    let idx = b.idx(vec![0u32, 2]);
    b.push(Instr::Zero { out: dy });
    b.push(Instr::ScatterAdd {
        dy,
        vals: s,
        idx,
        neg: false,
    });
    let t = b.finish();
    assert_eq!(vals(&t, &[(s, &[2.0])], dy), vec![2.0, 0.0, 2.0]);
    check(&t, &[In::rand(s, 0.5, 2.0)], &[dy], true, 9);
}

#[test]
fn pair_gather_mask_select_masked_scale() {
    let mut b = TapeBuilder::new();
    let m = state(&mut b, 4);
    let dc = b.idx(vec![1u32, 0, 1]);
    let sc = b.idx(vec![0u32, 1, 1]);
    let pg = b.alloc(3);
    b.push(Instr::PairGather {
        m,
        k: 2,
        dc,
        sc,
        out: pg,
    });
    let t = b.finish();
    assert_eq!(
        vals(&t, &[(m, &[1.0, 2.0, 3.0, 4.0])], pg),
        vec![3.0, 2.0, 4.0]
    );
    check(&t, &[In::rand(m, 0.5, 2.0)], &[pg], true, 1);

    let mut b = TapeBuilder::new();
    let nw = state(&mut b, 3);
    let pv = state(&mut b, 1);
    let x = state(&mut b, 3);
    let s = state(&mut b, 1);
    let mask = b.mask(vec![true, false, true]);
    let ms = b.alloc(3);
    let sc = b.alloc(3);
    b.push(Instr::MaskSelect {
        mask,
        new: nw,
        prev: pv,
        out: ms,
    });
    b.push(Instr::MaskedScale {
        mask,
        x,
        s,
        out: sc,
    });
    let t = b.finish();
    let ins = [
        (nw, &[1.0, 2.0, 3.0][..]),
        (pv, &[9.0][..]),
        (x, &[10.0, 20.0, 30.0][..]),
        (s, &[0.5][..]),
    ];
    assert_eq!(vals(&t, &ins, ms), vec![1.0, 9.0, 3.0]);
    assert_eq!(vals(&t, &ins, sc), vec![5.0, 20.0, 15.0]);
    check(
        &t,
        &[
            In::rand(nw, 1.0, 2.0),
            In::rand(pv, 1.0, 2.0),
            In::rand(x, 1.0, 2.0),
            In::rand(s, 1.0, 2.0),
        ],
        &[ms, sc],
        true,
        2,
    );
}

// ---------------------------------------------------------------- interpolation

fn interp_tape(kind: InterpKind, n: usize, k: usize, sharp: f64) -> (Tape, Slot, Slot, Slot, Slot) {
    let mut b = TapeBuilder::new();
    let xp = state(&mut b, n);
    let rows = if kind == InterpKind::Step { n + 1 } else { n };
    let fp = state(&mut b, rows * k);
    let x = state(&mut b, 1);
    let out = b.alloc(k);
    b.push(Instr::Interp {
        kind,
        sharpness: sharp,
        xp,
        fp,
        k: k as u32,
        x,
        out,
    });
    (b.finish(), xp, fp, x, out)
}

#[test]
fn interp_linear() {
    let (t, xp, fp, x, out) = interp_tape(InterpKind::Linear, 4, 2, 1.0);
    let xpv = [0.0, 1.0, 2.0, 4.0];
    let fpv = [0.0, 100.0, 10.0, 200.0, 20.0, 300.0, 40.0, 400.0];
    let at = |xv: f64| vals(&t, &[(xp, &xpv), (fp, &fpv), (x, &[xv])], out);
    assert_close(at(1.5)[0], 15.0);
    assert_close(at(1.5)[1], 250.0);
    assert_eq!(at(-3.0), vec![0.0, 100.0]); // left of the first knot
    assert_eq!(at(9.0), vec![40.0, 400.0]); // right of the last knot
    assert_eq!(at(0.0), vec![0.0, 100.0]);
    assert_eq!(at(4.0), vec![40.0, 400.0]);
    assert_close(at(3.0)[0], 30.0);
    assert!(at(f64::NAN)[0].is_nan());
    // Outside: cotangent goes to the end value only.
    let g = grad(
        &t,
        &[(xp, &xpv), (fp, &fpv), (x, &[-3.0])],
        out,
        &[1.0, 2.0],
        fp,
    );
    assert_eq!(g, vec![1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let gx = grad(
        &t,
        &[(xp, &xpv), (fp, &fpv), (x, &[-3.0])],
        out,
        &[1.0, 2.0],
        x,
    );
    assert_eq!(gx, vec![0.0]);
    check(
        &t,
        &[
            In::around(xp, &xpv, 0.05),
            In::rand(fp, 0.0, 5.0),
            In::rand(x, 0.3, 3.7),
        ],
        &[out],
        true,
        31,
    );
    // Outside the knots: only fp matters.
    check(
        &t,
        &[
            In::around(xp, &xpv, 0.05),
            In::rand(fp, 0.0, 5.0),
            In::rand(x, 5.0, 6.0),
        ],
        &[out],
        true,
        32,
    );
}

#[test]
fn interp_linear_degenerate() {
    // One knot: constant.
    let (t, xp, fp, x, out) = interp_tape(InterpKind::Linear, 1, 1, 1.0);
    assert_eq!(
        vals(&t, &[(xp, &[3.0]), (fp, &[7.0]), (x, &[100.0])], out),
        vec![7.0]
    );
    assert_eq!(
        grad(
            &t,
            &[(xp, &[3.0]), (fp, &[7.0]), (x, &[0.0])],
            out,
            &[2.0],
            fp
        ),
        vec![2.0]
    );
    // A zero-width segment returns the left value (|dx| <= 2^-104).
    let (t, xp, fp, x, out) = interp_tape(InterpKind::Linear, 3, 1, 1.0);
    let ins = [
        (xp, &[0.0, 1.0, 1.0][..]),
        (fp, &[5.0, 6.0, 9.0][..]),
        (x, &[1.0][..]),
    ];
    assert_eq!(vals(&t, &ins, out), vec![6.0]);
    assert_eq!(grad(&t, &ins, out, &[1.0], fp), vec![0.0, 1.0, 0.0]);
}

#[test]
fn interp_step() {
    let (t, xp, fp, x, out) = interp_tape(InterpKind::Step, 2, 1, 1.0);
    let fpv = [10.0, 20.0, 30.0];
    let at = |xv: f64| vals(&t, &[(xp, &[1.0, 2.0]), (fp, &fpv), (x, &[xv])], out)[0];
    assert_eq!(at(0.5), 10.0);
    assert_eq!(at(1.0), 20.0); // right-continuous
    assert_eq!(at(1.9), 20.0);
    assert_eq!(at(2.0), 30.0);
    assert_eq!(at(5.0), 30.0);
    assert_eq!(at(f64::NAN), 30.0); // NaN sorts last
    let g = grad(
        &t,
        &[(xp, &[1.0, 2.0]), (fp, &fpv), (x, &[1.5])],
        out,
        &[3.0],
        fp,
    );
    assert_eq!(g, vec![0.0, 3.0, 0.0]);
    check(
        &t,
        &[
            In::around(xp, &[1.0, 2.0], 0.01),
            In::rand(fp, 0.0, 5.0),
            In::rand(x, 1.2, 1.8),
        ],
        &[out],
        true,
        33,
    );
}

#[test]
fn interp_sigmoidal() {
    let (t, xp, fp, x, out) = interp_tape(InterpKind::Sigmoidal, 3, 2, 4.0);
    let xpv = [0.0, 1.0, 3.0];
    let fpv = [0.0, 10.0, 10.0, 20.0, 40.0, 60.0];
    let at = |xv: f64| vals(&t, &[(xp, &xpv), (fp, &fpv), (x, &[xv])], out);
    assert_eq!(at(-1.0), vec![0.0, 10.0]);
    assert_eq!(at(0.0), vec![0.0, 10.0]);
    assert_eq!(at(3.0), vec![40.0, 60.0]);
    assert_eq!(at(7.0), vec![40.0, 60.0]);
    // The midpoint of a segment is the average (the blend is odd about 0.5).
    assert_close(at(0.5)[0], 5.0);
    assert_close(at(2.0)[1], 40.0);
    assert!(at(f64::NAN)[0].is_nan());
    let g = grad(
        &t,
        &[(xp, &xpv), (fp, &fpv), (x, &[-1.0])],
        out,
        &[1.0, 1.0],
        fp,
    );
    assert_eq!(g[..2], [1.0, 1.0]);
    check(
        &t,
        &[
            In::around(xp, &xpv, 0.05),
            In::rand(fp, 0.0, 5.0),
            In::rand(x, 0.2, 2.8),
        ],
        &[out],
        true,
        34,
    );
    check(
        &t,
        &[
            In::around(xp, &xpv, 0.05),
            In::rand(fp, 0.0, 5.0),
            In::rand(x, 4.0, 5.0),
        ],
        &[out],
        true,
        35,
    );
}

#[test]
fn table_interp_matches_interp() {
    for (kind, rows) in [
        (InterpKind::Linear, 3),
        (InterpKind::Step, 4),
        (InterpKind::Sigmoidal, 3),
    ] {
        let times = [0.0, 1.0, 2.5];
        let table: Vec<f64> = (0..rows * 2).map(|i| (i * i) as f64 * 0.3 + 1.0).collect();
        let mut b = TapeBuilder::new();
        let x = state(&mut b, 1);
        let out = b.alloc(2);
        let ti = b.table(times.to_vec());
        let tb = b.table(table.clone());
        b.push(Instr::TableInterp {
            kind,
            sharpness: 3.0,
            times: ti,
            table: tb,
            k: 2,
            x,
            out,
        });
        let t = b.finish();
        let (t2, xp, fp, x2, out2) = interp_tape(kind, 3, 2, 3.0);
        for xv in [-1.0, 0.0, 0.4, 1.0, 1.7, 2.5, 9.0] {
            let a = vals(&t, &[(x, &[xv])], out);
            let c = vals(&t2, &[(xp, &times), (fp, &table), (x2, &[xv])], out2);
            assert_eq!(a, c, "{kind:?} at {xv}");
        }
        check(&t, &[In::rand(x, 0.2, 2.3)], &[out], true, 41);
    }
}

#[test]
fn lookup_rows() {
    let mut b = TapeBuilder::new();
    let table = state(&mut b, 6);
    let index = state(&mut b, 1);
    let oc = b.alloc(2);
    let ow = b.alloc(2);
    for (clamp, out) in [(true, oc), (false, ow)] {
        b.push(Instr::Lookup {
            table,
            rows: 3,
            row_len: 2,
            clamp,
            index,
            out,
        });
    }
    let t = b.finish();
    let tv = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let at = |i: f64, out: Slot| vals(&t, &[(table, &tv), (index, &[i])], out);
    assert_eq!(at(-5.0, oc), vec![1.0, 2.0]);
    assert_eq!(at(1.9, oc), vec![3.0, 4.0]); // truncation
    assert_eq!(at(-0.5, oc), vec![1.0, 2.0]);
    assert_eq!(at(7.0, oc), vec![5.0, 6.0]);
    assert_eq!(at(f64::NAN, oc), vec![1.0, 2.0]);
    assert_eq!(at(-1.0, ow), vec![5.0, 6.0]); // negative index wraps once
    assert_eq!(at(2.0, ow), vec![5.0, 6.0]);
    assert!(at(-4.0, ow).iter().all(|v| v.is_nan()));
    assert!(at(3.0, ow).iter().all(|v| v.is_nan()));
    assert_eq!(at(f64::NAN, ow), vec![1.0, 2.0]);
    // Cotangent lands on the selected row; none on the index.
    let ins = [(table, &tv[..]), (index, &[1.5][..])];
    assert_eq!(
        grad(&t, &ins, oc, &[1.0, 2.0], table),
        vec![0.0, 0.0, 1.0, 2.0, 0.0, 0.0]
    );
    assert_eq!(grad(&t, &ins, oc, &[1.0, 2.0], index), vec![0.0]);
    assert_eq!(
        grad(
            &t,
            &[(table, &tv[..]), (index, &[9.0][..])],
            ow,
            &[1.0, 2.0],
            table
        ),
        vec![0.0; 6]
    );
    check(
        &t,
        &[In::rand(table, 0.0, 3.0), In::around(index, &[1.5], 0.3)],
        &[oc, ow],
        true,
        51,
    );
}

// ---------------------------------------------------------------- matrices

#[test]
fn matvec_and_row_normalize() {
    let mut b = TapeBuilder::new();
    let m = state(&mut b, 4);
    let x = state(&mut b, 2);
    let mv = b.alloc(2);
    let rn = b.alloc(4);
    b.push(Instr::MatVec {
        m,
        x,
        k: 2,
        out: mv,
    });
    b.push(Instr::RowNormalize { m, k: 2, out: rn });
    let t = b.finish();
    let ins = [(m, &[1.0, 3.0, 2.0, 2.0][..]), (x, &[10.0, 100.0][..])];
    assert_eq!(vals(&t, &ins, mv), vec![310.0, 220.0]);
    assert_eq!(vals(&t, &ins, rn), vec![0.25, 0.75, 0.5, 0.5]);
    check(
        &t,
        &[In::rand(m, 0.5, 2.0), In::rand(x, 0.5, 2.0)],
        &[mv, rn],
        true,
        61,
    );
}

// ---------------------------------------------------------------- flows

#[test]
fn dyn_split() {
    let build = |two_terms: bool| {
        let mut b = TapeBuilder::new();
        let tab = state(&mut b, 3);
        let tab2 = state(&mut b, 2);
        let st = b.constant(&[0.5, 0.5, 1.0, 0.3, 0.7]);
        let c1 = b.codes(vec![0i32, 1, -1, 2, 0]);
        let c2 = b.codes(vec![1i32, 0, 1, -1, 1]);
        let group = b.idx(vec![0u32, 0, 1, 2, 2]);
        let singleton = b.mask(vec![false, false, true, false, false]);
        let out = b.alloc(5);
        let aux = b.alloc(3);
        let mut terms = vec![(tab, c1)];
        if two_terms {
            terms.push((tab2, c2));
        }
        b.push(Instr::DynSplit {
            static_w: st,
            terms: terms.into(),
            group,
            n_groups: 3,
            singleton,
            out,
            aux,
        });
        (b.finish(), tab, tab2, out)
    };
    let (t, tab, tab2, out) = build(false);
    let ins = [(tab, &[1.0, 3.0, 2.0][..]), (tab2, &[1.0, 1.0][..])];
    let v = vals(&t, &ins, out);
    assert_close(v[0], 0.25);
    assert_close(v[1], 0.75);
    assert_eq!(v[2], 1.0); // singleton keeps its static weight
    assert_close(v[3], 0.6 / 1.3);
    assert_close(v[4], 0.7 / 1.3);
    // All-zero proportions: groups carry no flow, the singleton keeps its weight.
    let z = vals(&t, &[(tab, &[0.0; 3][..]), (tab2, &[1.0, 1.0][..])], out);
    assert_eq!(z, vec![0.0, 0.0, 1.0, 0.0, 0.0]);
    // ... and give zero cotangent (no NaN).
    let g = grad(
        &t,
        &[(tab, &[0.0; 3][..]), (tab2, &[1.0, 1.0][..])],
        out,
        &[1.0; 5],
        tab,
    );
    assert_eq!(g, vec![0.0; 3]);
    check(
        &t,
        &[In::rand(tab, 0.5, 2.0), In::rand(tab2, 0.5, 2.0)],
        &[out],
        true,
        71,
    );
    let (t, tab, tab2, out) = build(true);
    check(
        &t,
        &[In::rand(tab, 0.5, 2.0), In::rand(tab2, 0.5, 2.0)],
        &[out],
        true,
        72,
    );
    // Edge 0 has factor tab[0] * tab2[1].
    let v = vals(
        &t,
        &[(tab, &[1.0, 3.0, 2.0][..]), (tab2, &[1.0, 2.0][..])],
        out,
    );
    // raw = [0.5*1*2, 0.5*3*1, 1*1*2, 0.3*2*1, 0.7*1*2] = [1, 1.5, 2, 0.6, 1.4]
    assert_close(v[0], 1.0 / 2.5);
    assert_close(v[1], 1.5 / 2.5);
    assert_eq!(v[2], 1.0);
    assert_close(v[3], 0.3);
    assert_close(v[4], 0.7);
}

#[test]
fn flow_mass() {
    for with_src in [true, false] {
        for scalar_rate in [true, false] {
            let mut b = TapeBuilder::new();
            let rate = state(&mut b, if scalar_rate { 1 } else { 3 });
            let y = state(&mut b, 4);
            let weight = state(&mut b, 3);
            let src = with_src.then(|| b.idx(vec![3u32, 0, 0]));
            let out = b.alloc(3);
            b.push(Instr::FlowMass {
                rate,
                src,
                y,
                weight,
                out,
            });
            let t = b.finish();
            let rv: Vec<f64> = if scalar_rate {
                vec![0.5]
            } else {
                vec![0.5, 2.0, 3.0]
            };
            let ins = [
                (rate, &rv[..]),
                (y, &[10.0, 20.0, 30.0, 40.0][..]),
                (weight, &[1.0, 0.5, 0.25][..]),
            ];
            let v = vals(&t, &ins, out);
            if with_src {
                let r = |e: usize| if scalar_rate { 0.5 } else { rv[e] };
                assert_eq!(
                    v,
                    vec![r(0) * 40.0 * 1.0, r(1) * 10.0 * 0.5, r(2) * 10.0 * 0.25]
                );
            } else {
                let r = |e: usize| if scalar_rate { 0.5 } else { rv[e] };
                assert_eq!(v, vec![r(0), r(1) * 0.5, r(2) * 0.25]);
            }
            check(
                &t,
                &[
                    In::rand(rate, 0.5, 2.0),
                    In::rand(y, 0.5, 2.0),
                    In::rand(weight, 0.5, 2.0),
                ],
                &[out],
                true,
                81,
            );
        }
    }
}

// ---------------------------------------------------------------- InitY0

fn small_plan() -> InitPlan {
    // One property, K = 2, N = 2, one base entry free over it.
    InitPlan {
        n: 2,
        n_props: 1,
        n_base: 1,
        member: vec![true, true].into(),
        free: vec![true].into(),
        carries: vec![true, true].into(),
        codes: vec![0, 1].into(),
        k: vec![2].into(),
        splits: vec![],
    }
}

fn init_tape(plan: InitPlan, n_tables: &[usize]) -> (Tape, Vec<Slot>, Vec<Slot>, Slot) {
    let mut b = TapeBuilder::new();
    let bases: Vec<Slot> = (0..plan.n_base).map(|_| state(&mut b, 1)).collect();
    let tables: Vec<Slot> = n_tables.iter().map(|&n| state(&mut b, n)).collect();
    let out = b.alloc(plan.n);
    let aux = b.alloc(plan.aux_len());
    let id = b.init(plan);
    b.push(Instr::InitY0 {
        plan: id,
        bases: bases.clone().into(),
        tables: tables.clone().into(),
        out,
        aux,
    });
    (b.finish(), bases, tables, out)
}

#[test]
fn init_y0_equal_shares_and_remainder() {
    let (t, bases, _, out) = init_tape(small_plan(), &[]);
    assert_eq!(vals(&t, &[(bases[0], &[10.0])], out), vec![5.0, 5.0]);
    check(&t, &[In::rand(bases[0], 1.0, 5.0)], &[out], true, 91);

    let mut plan = small_plan();
    plan.splits.push(InitSplitPlan {
        prop: 0,
        rows: vec![0, 1].into(),
        by_flat: vec![0, 0].into(),
        by_k: 1,
        remainder: Some(1),
    });
    let (t, bases, tables, out) = init_tape(plan, &[2]);
    // [0.2, REMAINDER] -> [0.2, 0.8]
    let ins = [(bases[0], &[10.0][..]), (tables[0], &[0.2, 0.0][..])];
    let v = vals(&t, &ins, out);
    assert_close(v[0], 2.0);
    assert_close(v[1], 8.0);
    // The placeholder entry gets no cotangent.
    let g = grad(&t, &ins, out, &[1.0, 0.0], tables[0]);
    assert_eq!(g[1], 0.0);
    check(
        &t,
        &[
            In::rand(bases[0], 1.0, 5.0),
            In::around(tables[0], &[0.3, 0.9], 0.1),
        ],
        &[out],
        true,
        92,
    );
}

#[test]
fn init_y0_two_properties() {
    // age (prop 0) x loc (prop 1), N = 4, row r = (age r/2, loc r%2). Base 0 spreads over all
    // rows (both free); base 1 is the age-0 rows with only loc free.
    let age = |r: usize| (r / 2) as u32;
    let loc = |r: usize| (r % 2) as u32;
    let plan = InitPlan {
        n: 4,
        n_props: 2,
        n_base: 2,
        member: vec![true, true, true, true, true, true, false, false].into(),
        free: vec![true, true, false, true].into(),
        carries: vec![true; 8].into(),
        codes: (0..4)
            .map(age)
            .chain((0..4).map(loc))
            .collect::<Vec<_>>()
            .into(),
        k: vec![2, 2].into(),
        splits: vec![
            InitSplitPlan {
                prop: 0,
                rows: vec![0, 1, 2, 3].into(),
                by_flat: vec![0; 4].into(),
                by_k: 1,
                remainder: Some(1),
            },
            InitSplitPlan {
                prop: 1,
                rows: vec![0, 1, 2, 3].into(),
                by_flat: (0..4).map(age).collect::<Vec<_>>().into(),
                by_k: 2,
                remainder: None,
            },
        ],
    };
    let (t, bases, tables, out) = init_tape(plan, &[2, 4]);
    // t0 = [0.25, 0.75]; t1[age 0] = [0.5, 0.5], t1[age 1] = [0.2, 0.8] (given unnormalised).
    let ins = [
        (bases[0], &[100.0][..]),
        (bases[1], &[40.0][..]),
        (tables[0], &[0.25, 0.0][..]),
        (tables[1], &[1.0, 1.0, 1.0, 4.0][..]),
    ];
    let v = vals(&t, &ins, out);
    // base 0: W = s_age * s_loc * member -> [.25*.5, .25*.5, .75*.2, .75*.8]; sums to 1.
    // base 1: W = s_loc over rows 0,1 -> [.5, .5, 0, 0].
    assert_close(v[0], 100.0 * 0.125 + 40.0 * 0.5);
    assert_close(v[1], 100.0 * 0.125 + 40.0 * 0.5);
    assert_close(v[2], 100.0 * 0.15);
    assert_close(v[3], 100.0 * 0.6);
    check(
        &t,
        &[
            In::rand(bases[0], 50.0, 150.0),
            In::rand(bases[1], 10.0, 50.0),
            In::around(tables[0], &[0.3, 0.0], 0.1),
            In::rand(tables[1], 0.5, 2.0),
        ],
        &[out],
        true,
        93,
    );
}

#[test]
fn init_y0_zero_denominator_is_safe() {
    // A base entry selecting nothing contributes nothing and has no cotangent (no NaN).
    let mut plan = small_plan();
    plan.member = vec![false, false].into();
    let (t, bases, _, out) = init_tape(plan, &[]);
    assert_eq!(vals(&t, &[(bases[0], &[10.0])], out), vec![0.0, 0.0]);
    assert_eq!(
        grad(&t, &[(bases[0], &[10.0])], out, &[1.0, 1.0], bases[0]),
        vec![0.0]
    );
}

// ---------------------------------------------------------------- registry calls

/// Elementwise `f(x, y) = x * sin(y)` with broadcast.
struct MulSin;

fn mul_sin<S: Scalar>(args: &[&[S]], out: &mut [&mut [S]]) {
    let (a, b) = (args[0], args[1]);
    for i in 0..out[0].len() {
        let x = a[if a.len() == 1 { 0 } else { i }];
        let y = b[if b.len() == 1 { 0 } else { i }];
        out[0][i] = x * kernels::apply_unary(UnaryOp::Sin, y);
    }
}

impl DynFn for MulSin {
    fn name(&self) -> &str {
        "mul_sin"
    }
    fn out_kind(&self, _args: &[Kind]) -> Result<Kind, ExprError> {
        Ok(Kind::Scalar)
    }
    fn eval_f64(&self, args: &[&[f64]], out: &mut [&mut [f64]]) {
        mul_sin(args, out);
    }
    fn eval_dual(&self, args: &[&[Dual64]], out: &mut [&mut [Dual64]]) {
        mul_sin(args, out);
    }
    fn vjp(&self, args: &[&[f64]], out_bar: &[&[f64]], args_bar: &mut [&mut [f64]]) {
        let (a, b) = (args[0], args[1]);
        for (i, &ob) in out_bar[0].iter().enumerate() {
            let ia = if a.len() == 1 { 0 } else { i };
            let ib = if b.len() == 1 { 0 } else { i };
            args_bar[0][ia] += ob * b[ib].sin();
            args_bar[1][ib] += ob * a[ia] * b[ib].cos();
        }
    }
}

/// Array function of `a` (3): `out0 = [a0 a1, a1 a2]`, `out1 = [a0 + a1 + a2]`.
struct Arr;

fn arr<S: Scalar>(args: &[&[S]], out: &mut [&mut [S]]) {
    let a = args[0];
    out[0][0] = a[0] * a[1];
    out[0][1] = a[1] * a[2];
    out[1][0] = a[0] + a[1] + a[2];
}

impl DynFn for Arr {
    fn name(&self) -> &str {
        "arr"
    }
    fn out_kind(&self, _args: &[Kind]) -> Result<Kind, ExprError> {
        Ok(Kind::Scalar)
    }
    fn eval_f64(&self, args: &[&[f64]], out: &mut [&mut [f64]]) {
        arr(args, out);
    }
    fn eval_dual(&self, args: &[&[Dual64]], out: &mut [&mut [Dual64]]) {
        arr(args, out);
    }
    fn vjp(&self, args: &[&[f64]], out_bar: &[&[f64]], args_bar: &mut [&mut [f64]]) {
        let a = args[0];
        args_bar[0][0] += out_bar[0][0] * a[1] + out_bar[1][0];
        args_bar[0][1] += out_bar[0][0] * a[0] + out_bar[0][1] * a[2] + out_bar[1][0];
        args_bar[0][2] += out_bar[0][1] * a[1] + out_bar[1][0];
    }
}

#[test]
fn call_elementwise_and_array() {
    for (la, lb) in [(4, 4), (4, 1), (1, 4)] {
        let mut b = TapeBuilder::new();
        let x = state(&mut b, la);
        let y = state(&mut b, lb);
        let out = b.alloc(4);
        let aux = b.alloc(la + lb);
        b.push(Instr::Call {
            f: Arc::new(MulSin),
            args: vec![x, y].into(),
            outs: vec![out].into(),
            aux,
        });
        let t = b.finish();
        check(
            &t,
            &[In::rand(x, 0.5, 2.0), In::rand(y, 0.5, 2.0)],
            &[out],
            true,
            101,
        );
    }
    // The same argument slot twice: adjoints add.
    let mut b = TapeBuilder::new();
    let x = state(&mut b, 3);
    let out = b.alloc(3);
    let aux = b.alloc(6);
    b.push(Instr::Call {
        f: Arc::new(MulSin),
        args: vec![x, x].into(),
        outs: vec![out].into(),
        aux,
    });
    let t = b.finish();
    check(&t, &[In::rand(x, 0.5, 2.0)], &[out], true, 102);

    let mut b = TapeBuilder::new();
    let a = state(&mut b, 3);
    let o0 = b.alloc(2);
    let o1 = b.alloc(1);
    let aux = b.alloc(3);
    b.push(Instr::Call {
        f: Arc::new(Arr),
        args: vec![a].into(),
        outs: vec![o0, o1].into(),
        aux,
    });
    let t = b.finish();
    let ins = [(a, &[2.0, 3.0, 5.0][..])];
    assert_eq!(vals(&t, &ins, o0), vec![6.0, 15.0]);
    assert_eq!(vals(&t, &ins, o1), vec![10.0]);
    check(&t, &[In::rand(a, 0.5, 2.0)], &[o0, o1], true, 103);
}

// ---------------------------------------------------------------- a tiny flow system

#[test]
fn small_sir_step_tape() {
    // dy for S -> I -> R with rates beta * I / N and gamma: the whole chain of instructions
    // a lowered step tape would use.
    let mut b = TapeBuilder::new();
    let tm = b.input(InputKind::Time, 1);
    let y = b.input(InputKind::State, 3);
    let h = b.input(InputKind::Hoisted, 2); // beta, gamma
    let _ = tm;
    let beta = Slot { off: h.off, len: 1 };
    let gamma = Slot {
        off: h.off + 1,
        len: 1,
    };
    let inf = Slot {
        off: y.off + 1,
        len: 1,
    };
    let n = b.alloc(1);
    b.push(Instr::Sum { x: y, out: n });
    let frac = b.alloc(1);
    b.push(Instr::Binary {
        op: BinaryOp::Div,
        a: inf,
        b: n,
        out: frac,
    });
    let r1 = b.alloc(1);
    b.push(Instr::Binary {
        op: BinaryOp::Mul,
        a: beta,
        b: frac,
        out: r1,
    });
    let one = b.constant(&[1.0]);
    let m1 = b.alloc(1);
    let m2 = b.alloc(1);
    let src1 = b.idx(vec![0u32]);
    let src2 = b.idx(vec![1u32]);
    b.push(Instr::FlowMass {
        rate: r1,
        src: Some(src1),
        y,
        weight: one,
        out: m1,
    });
    b.push(Instr::FlowMass {
        rate: gamma,
        src: Some(src2),
        y,
        weight: one,
        out: m2,
    });
    let dy = b.alloc(3);
    b.push(Instr::Zero { out: dy });
    let d1 = b.idx(vec![1u32]);
    let d2 = b.idx(vec![2u32]);
    b.push(Instr::ScatterAdd {
        dy,
        vals: m1,
        idx: src1,
        neg: true,
    });
    b.push(Instr::ScatterAdd {
        dy,
        vals: m1,
        idx: d1,
        neg: false,
    });
    b.push(Instr::ScatterAdd {
        dy,
        vals: m2,
        idx: src2,
        neg: true,
    });
    b.push(Instr::ScatterAdd {
        dy,
        vals: m2,
        idx: d2,
        neg: false,
    });
    let t = b.finish();
    let ins = [(y, &[90.0, 10.0, 0.0][..]), (h, &[0.4, 0.1][..])];
    let d = vals(&t, &ins, dy);
    assert_close(d[0], -3.6);
    assert_close(d[1], 3.6 - 1.0);
    assert_close(d[2], 1.0);
    check(
        &t,
        &[
            In::rand(y, 5.0, 100.0),
            In::rand(h, 0.1, 0.5),
            In::rand(tm, 0.0, 1.0),
        ],
        &[dy],
        true,
        111,
    );
    let _ = run_f64;
}

// ---------------------------------------------------------------- runs

fn run(k0: u32, j0: u32, len: u32) -> Run {
    Run { k0, j0, len }
}

#[test]
fn index_runs_cases() {
    // Too short.
    assert!(index_runs(&[]).is_none());
    assert!(index_runs(&[0, 1, 2, 3, 4, 5, 6]).is_none());
    // One run.
    let r = index_runs(&(3..13).collect::<Vec<u32>>()).unwrap();
    assert_eq!(&*r, &[run(0, 3, 10)]);
    // Several runs.
    let v: Vec<u32> = (0..4).chain(10..14).chain(20..24).collect();
    let r = index_runs(&v).unwrap();
    assert_eq!(&*r, &[run(0, 0, 4), run(4, 10, 4), run(8, 20, 4)]);
    // A repeat starts a new run.
    let v: Vec<u32> = (0..4).chain(0..4).collect();
    let r = index_runs(&v).unwrap();
    assert_eq!(&*r, &[run(0, 0, 4), run(4, 0, 4)]);
    // Descending: every element is its own run, so no decomposition.
    assert!(index_runs(&[9, 8, 7, 6, 5, 4, 3, 2]).is_none());
    // Threshold: at most len / 4 runs. 8 entries allow 2 runs, not 3.
    assert!(index_runs(&[0, 1, 2, 3, 7, 8, 9, 10]).is_some());
    assert!(index_runs(&[0, 1, 2, 5, 6, 7, 10, 11]).is_none());
    // 12 entries allow 3 runs.
    let v: Vec<u32> = (0..4).chain(10..14).chain(20..24).collect();
    assert_eq!(v.len() / 4, 3);
    assert!(index_runs(&v).is_some());
}

#[test]
fn code_runs_cases() {
    assert!(code_runs(&[]).is_none());
    assert!(code_runs(&[0, 1, 2, 3, 4, 5, 6]).is_none());
    let r = code_runs(&(0..10).collect::<Vec<i32>>()).unwrap();
    assert_eq!(&*r, &[run(0, 0, 10)]);
    // Negative entries are skipped and end the run they interrupt.
    let v = vec![0, 1, 2, 3, -1, 4, 5, 6, 7];
    let r = code_runs(&v).unwrap();
    assert_eq!(&*r, &[run(0, 0, 4), run(5, 4, 4)]);
    // Fewer than 8 non-negative entries: none, however long the array.
    let v = vec![0, 1, 2, -1, -1, -1, -1, 3, 4, 5, 6, -1];
    assert!(code_runs(&v).is_none());
    // Repeats start a new run; descending stretches give no decomposition.
    let v: Vec<i32> = (0..4).chain(0..4).collect();
    assert_eq!(&*code_runs(&v).unwrap(), &[run(0, 0, 4), run(4, 0, 4)]);
    assert!(code_runs(&[7, 6, 5, 4, 3, 2, 1, 0]).is_none());
    // Threshold on the non-negative count: 8 allow 2 runs, not 3.
    assert!(code_runs(&[0, 1, 2, 3, -1, 8, 9, 10, 11]).is_some());
    assert!(code_runs(&[0, 1, 2, -1, 5, 6, 7, -1, 9, 10]).is_none());
}

#[test]
fn builder_fills_run_pools() {
    let mut b = TapeBuilder::new();
    let i = b.idx((0..16).collect::<Vec<u32>>());
    let short = b.idx(vec![0u32, 1]);
    let c = b.codes((0..16).collect::<Vec<i32>>());
    let t = b.finish();
    assert_eq!(t.pools.runs(i), Some(&[run(0, 0, 16)][..]));
    assert_eq!(t.pools.runs(short), None);
    assert_eq!(t.pools.code_runs_of(c), Some(&[run(0, 0, 16)][..]));
}

// ---------------------------------------------------------------- analysis

/// Inputs 0..3 (active), constants 3..6, then instructions with a mix of activity.
fn activity_tape() -> Tape {
    let mut b = TapeBuilder::new();
    let x = state(&mut b, 3); // 0..3
    let c = b.constant(&[2.0, 3.0, 4.0]); // 3..6
    let cc = b.alloc(3); // 6..9
    b.push(Instr::Binary {
        op: BinaryOp::Mul,
        a: c,
        b: c,
        out: cc,
    });
    let s = b.alloc(3); // 9..12
    b.push(Instr::Binary {
        op: BinaryOp::Add,
        a: x,
        b: cc,
        out: s,
    });
    let u = b.alloc(3); // 12..15
    b.push(Instr::Unary {
        op: UnaryOp::Neg,
        x,
        out: u,
    });
    let m = b.alloc(3); // 15..18
    b.push(Instr::CmpMask {
        op: CmpOp::Gt,
        a: x,
        b: c,
        out: m,
    });
    let dy = b.alloc(3); // 18..21
    b.push(Instr::Zero { out: dy });
    let idx = b.idx(vec![0u32, 1, 2]);
    b.push(Instr::ScatterAdd {
        dy,
        vals: s,
        idx,
        neg: false,
    });
    b.finish()
}

#[test]
fn analyse_activity() {
    let t = activity_tape();
    assert_eq!(
        &*t.info.instr_active,
        &[false, true, true, false, false, true]
    );
    let a = |s: Slot| t.slot_active(s);
    assert!(a(Slot { off: 0, len: 3 }));
    assert!(!a(Slot { off: 3, len: 6 })); // constants and the constant product
    assert!(a(Slot { off: 9, len: 6 }));
    assert!(!a(Slot { off: 15, len: 3 })); // mask output
    // `dy` is zeroed by an inactive instruction and becomes active at its first active update.
    assert!(a(Slot { off: 18, len: 3 }));
    // Adjacent active elements merge into one range.
    assert_eq!(&*t.info.active_ranges, &[(0, 3), (9, 15), (18, 21)]);
    assert!(t.slow_instrs().is_empty());
}

#[test]
fn analyse_mask_instructions_are_inactive() {
    let mut b = TapeBuilder::new();
    let x = state(&mut b, 2);
    let y = state(&mut b, 2);
    let m1 = b.alloc(2);
    b.push(Instr::CmpMask {
        op: CmpOp::Lt,
        a: x,
        b: y,
        out: m1,
    });
    let m2 = b.alloc(2);
    b.push(Instr::MaskNot { x: m1, out: m2 });
    let m3 = b.alloc(2);
    b.push(Instr::MaskAnd {
        a: m1,
        b: m2,
        out: m3,
    });
    let m4 = b.alloc(2);
    b.push(Instr::MaskOr {
        a: m1,
        b: m3,
        out: m4,
    });
    let t = b.finish();
    assert!(t.info.instr_active.iter().all(|a| !a));
    assert!(!t.slot_active(m4));
}

#[test]
fn analyse_fast_ok() {
    // An operand above its output breaks the invariant.
    let mut b = TapeBuilder::new();
    let o = b.alloc(2);
    let x = state(&mut b, 2);
    b.push(Instr::Unary {
        op: UnaryOp::Neg,
        x,
        out: o,
    });
    let t = b.finish();
    assert_eq!(t.slow_instrs(), vec![0]);
    assert!(!t.info.fast_ok[0]);

    // `FlowAccum`: `dy` before `mass` is fine, after it is not.
    for dy_first in [true, false] {
        let mut b = TapeBuilder::new();
        let rate = state(&mut b, 1);
        let y = state(&mut b, 3);
        let g = b.idx(vec![0u32, 1, 2]);
        let (dy, mass) = if dy_first {
            let dy = b.alloc(3);
            (dy, b.alloc(3))
        } else {
            let mass = b.alloc(3);
            (b.alloc(3), mass)
        };
        b.push(Instr::FlowAccum {
            rate,
            gather: Some(g),
            y,
            weight: None,
            minus: Some(g),
            plus: Some(g),
            dy,
            mass,
        });
        let t = b.finish();
        assert_eq!(t.info.fast_ok[0], dy_first);
    }

    // `ScatterAdd` whose values overlap `dy` is not fast-ok.
    let mut b = TapeBuilder::new();
    let y = state(&mut b, 4);
    let idx = b.idx(vec![0u32, 1]);
    b.push(Instr::ScatterAdd {
        dy: y,
        vals: Slot { off: 1, len: 2 },
        idx,
        neg: false,
    });
    assert!(!b.finish().info.fast_ok[0]);
}

#[test]
fn prefix_recomputes_info() {
    let t = activity_tape();
    let p = t.prefix(2);
    assert_eq!(p.instrs.len(), 2);
    assert_eq!(p.layout.len, t.layout.len);
    assert_eq!(&*p.info.instr_active, &[false, true]);
    // Only `s` has become active; the later outputs have not been written yet.
    assert_eq!(&*p.info.active_ranges, &[(0, 3), (9, 12)]);
    assert_eq!(p.fast_kernels, t.fast_kernels);
}

#[test]
fn zero_active_adj_zeroes_active_ranges_only() {
    let mut t = activity_tape();
    assert!(t.takes_fast_path());
    let mut adj = vec![1.0; t.layout.len];
    t.zero_active_adj(&mut adj);
    for (e, a) in adj.iter().enumerate() {
        assert_eq!(*a == 0.0, t.info.slot_active[e], "element {e}");
    }
    t.fast_kernels = false;
    let mut adj = vec![1.0; t.layout.len];
    t.zero_active_adj(&mut adj);
    assert!(adj.iter().all(|a| *a == 0.0));
}

#[test]
fn tiny_fallback_forces_reference_path() {
    let mut t = activity_tape();
    assert!(t.takes_fast_path());
    t.tiny_fallback = true;
    assert!(!t.takes_fast_path());
    let mut adj = vec![1.0; t.layout.len];
    t.zero_active_adj(&mut adj);
    assert!(adj.iter().all(|a| *a == 0.0));
}

#[test]
fn fast_interpreter_matches_reference_on_the_activity_tape() {
    let t = activity_tape();
    assert_fast_matches_reference(&t, &[In::rand(Slot { off: 0, len: 3 }, 0.5, 2.0)], 5);
}

// ---------------------------------------------------------------- FlowAccum

/// A `FlowAccum` tape and the equivalent `FlowMass` + `ScatterAdd`s tape, built over the same
/// inputs (rate, y, weight at the same offsets). Returns both with their `(mass, dy)` slots.
struct FlowPair {
    accum: Tape,
    split: Tape,
    ins: Vec<In>,
    accum_out: (Slot, Slot),
    split_out: (Slot, Slot),
}

const E: usize = 3;

fn flow_pair(
    gather: bool,
    weight: Option<usize>,
    minus: bool,
    plus: bool,
    rate_len: usize,
) -> FlowPair {
    let build = |fused: bool| {
        let mut b = TapeBuilder::new();
        let rate = state(&mut b, rate_len);
        let y = state(&mut b, 4);
        let w = weight.map(|n| state(&mut b, n));
        let g = gather.then(|| b.idx(vec![3u32, 0, 0]));
        let mi = minus.then(|| b.idx(vec![0u32, 0, 2])); // repeated source rows
        let pl = plus.then(|| b.idx(vec![1u32, 3, 1]));
        let (mass, dy);
        if fused {
            dy = b.alloc(4);
            b.push(Instr::Zero { out: dy });
            mass = b.alloc(E);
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
            mass = b.alloc(E);
            b.push(Instr::FlowMass {
                rate,
                src: g,
                y,
                weight,
                out: mass,
            });
            dy = b.alloc(4);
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
        let mut ins = vec![In::rand(rate, 0.5, 2.0), In::rand(y, 0.5, 2.0)];
        if let Some(w) = w {
            ins.push(In::rand(w, 0.5, 2.0));
        }
        (b.finish(), ins, (mass, dy))
    };
    let (accum, ins, accum_out) = build(true);
    let (split, _, split_out) = build(false);
    FlowPair {
        accum,
        split,
        ins,
        accum_out,
        split_out,
    }
}

fn bits_eq(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

fn flow_cases() -> Vec<(bool, Option<usize>, bool, bool, usize)> {
    let mut v = Vec::new();
    for gather in [true, false] {
        for weight in [None, Some(E), Some(1)] {
            for minus in [true, false] {
                for plus in [true, false] {
                    for rate_len in [E, 1] {
                        v.push((gather, weight, minus, plus, rate_len));
                    }
                }
            }
        }
    }
    v
}

#[test]
fn flow_accum_equals_flow_mass_and_scatters() {
    for (case, (gather, weight, minus, plus, rate_len)) in flow_cases().into_iter().enumerate() {
        let fp = flow_pair(gather, weight, minus, plus, rate_len);
        let mut rng = super::testkit::Rng(77 + case as u64);
        for fast in [false, true] {
            let mut accum = fp.accum.clone();
            accum.fast_kernels = fast;
            let mut split = fp.split.clone();
            split.fast_kernels = fast;
            let vals: Vec<Vec<f64>> = fp
                .ins
                .iter()
                .map(|i| (0..i.slot.n()).map(|_| 0.5 + 1.5 * rng.next()).collect())
                .collect();
            let wa = run_f64(&accum, &fp.ins, &vals);
            let ws = run_f64(&split, &fp.ins, &vals);
            let (ma, da) = fp.accum_out;
            let (ms, ds) = fp.split_out;
            for i in 0..E {
                assert!(bits_eq(wa[ma.at(i)], ws[ms.at(i)]), "case {case} mass {i}");
            }
            for i in 0..4 {
                assert!(bits_eq(wa[da.at(i)], ws[ds.at(i)]), "case {case} dy {i}");
            }
            // Reverse: seed every output adjoint with the same random values.
            let mut aa = vec![0.0; wa.len()];
            let mut as_ = vec![0.0; ws.len()];
            for i in 0..E {
                let v = 2.0 * rng.next() - 1.0;
                aa[ma.at(i)] = v;
                as_[ms.at(i)] = v;
            }
            for i in 0..4 {
                let v = 2.0 * rng.next() - 1.0;
                aa[da.at(i)] = v;
                as_[ds.at(i)] = v;
            }
            accum.reverse(&wa, &mut aa);
            split.reverse(&ws, &mut as_);
            for inp in &fp.ins {
                for i in 0..inp.slot.n() {
                    assert!(
                        bits_eq(aa[inp.slot.at(i)], as_[inp.slot.at(i)]),
                        "case {case} fast={fast} adjoint of input at {} + {i}: {} vs {}",
                        inp.slot.off,
                        aa[inp.slot.at(i)],
                        as_[inp.slot.at(i)]
                    );
                }
            }
        }
    }
}

#[test]
fn flow_accum_fd_dual_and_dot() {
    for (case, (gather, weight, minus, plus, rate_len)) in flow_cases().into_iter().enumerate() {
        let fp = flow_pair(gather, weight, minus, plus, rate_len);
        let (m, d) = fp.accum_out;
        check(&fp.accum, &fp.ins, &[m, d], true, 900 + case as u64);
        assert_fast_matches_reference(&fp.accum, &fp.ins, 950 + case as u64);
    }
}

// ---------------------------------------------------------------- MatVecT, Transpose

#[test]
fn mat_vec_t_and_transpose_equal_mat_vec() {
    for k in [1usize, 2, 3, 5] {
        let build = |transposed: bool| {
            let mut b = TapeBuilder::new();
            let m = state(&mut b, k * k);
            let x = state(&mut b, k);
            let out;
            let mt;
            if transposed {
                mt = Some(b.alloc(k * k));
                b.push(Instr::Transpose {
                    m,
                    k: k as u32,
                    out: mt.unwrap(),
                });
                out = b.alloc(k);
                b.push(Instr::MatVecT {
                    m,
                    mt: mt.unwrap(),
                    x,
                    k: k as u32,
                    out,
                });
            } else {
                mt = None;
                out = b.alloc(k);
                b.push(Instr::MatVec {
                    m,
                    x,
                    k: k as u32,
                    out,
                });
            }
            (
                b.finish(),
                vec![In::rand(m, 0.2, 2.0), In::rand(x, 0.2, 2.0)],
                out,
                mt,
            )
        };
        let (ta, ins, oa, mta) = build(true);
        let (tb, _, ob, _) = build(false);
        let mta = mta.unwrap();
        let mut rng = super::testkit::Rng(31 + k as u64);
        for fast in [false, true] {
            let (mut ta, mut tb) = (ta.clone(), tb.clone());
            ta.fast_kernels = fast;
            tb.fast_kernels = fast;
            let vals: Vec<Vec<f64>> = ins
                .iter()
                .map(|i| (0..i.slot.n()).map(|_| 0.2 + 1.8 * rng.next()).collect())
                .collect();
            let wa = run_f64(&ta, &ins, &vals);
            let wb = run_f64(&tb, &ins, &vals);
            for i in 0..k {
                assert!(bits_eq(wa[oa.at(i)], wb[ob.at(i)]), "k={k} out {i}");
                for j in 0..k {
                    assert_eq!(wa[mta.at(j * k + i)], vals[0][i * k + j], "transpose");
                }
            }
            let mut aa = vec![0.0; wa.len()];
            let mut ab = vec![0.0; wb.len()];
            for i in 0..k {
                let v = 2.0 * rng.next() - 1.0;
                aa[oa.at(i)] = v;
                ab[ob.at(i)] = v;
            }
            ta.reverse(&wa, &mut aa);
            tb.reverse(&wb, &mut ab);
            for inp in &ins {
                for i in 0..inp.slot.n() {
                    assert!(
                        bits_eq(aa[inp.slot.at(i)], ab[inp.slot.at(i)]),
                        "k={k} fast={fast} adjoint {} + {i}",
                        inp.slot.off
                    );
                }
            }
        }
        check(&ta, &ins, &[oa, mta], true, 400 + k as u64);
        assert_fast_matches_reference(&ta, &ins, 500 + k as u64);
    }
}
