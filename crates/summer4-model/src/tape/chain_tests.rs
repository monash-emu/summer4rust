//! Card C2 unit tests (spec perf-phase-c.md section 8.1): `fuse_mul_chains` and `MulChain`.

use summer4_expr::scalar::Dual64;
use summer4_expr::{BinaryOp, UnaryOp};

use super::chain::fuse_mul_chains;
use super::instr::{Instr, MAX_CHAIN_FACTORS};
use super::plan::{InputKind, MaskId, Slot, Tape, TapeBuilder};
use super::testkit::{self, In};

fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// Outputs written by `tape` (every `for_each_output` slot).
fn written_slots(tape: &Tape) -> Vec<Slot> {
    let mut out = Vec::new();
    for ins in tape.instrs.iter() {
        ins.for_each_output(&mut |s| out.push(s));
    }
    out
}

/// Private `m` slots: written by `unfused` but not by `fused`.
fn private_slots(unfused: &Tape, fused: &Tape) -> Vec<Slot> {
    let kept = written_slots(fused);
    written_slots(unfused)
        .into_iter()
        .filter(|s| !kept.iter().any(|k| k == s))
        .collect()
}

fn is_private_elem(e: usize, privates: &[Slot]) -> bool {
    privates.iter().any(|s| s.range().contains(&e))
}

fn count_mul_chains(tape: &Tape) -> usize {
    tape.instrs
        .iter()
        .filter(|i| matches!(i, Instr::MulChain { .. }))
        .count()
}

fn mul_chains(tape: &Tape) -> Vec<&Instr> {
    tape.instrs
        .iter()
        .filter(|i| matches!(i, Instr::MulChain { .. }))
        .collect()
}

/// Bitwise forward / reverse agreement of an unfused tape against its fused form.
fn assert_chain_matches(unfused: &Tape, fused: &Tape, seed: u64) {
    let privates = private_slots(unfused, fused);
    let mut rng = testkit::Rng(seed | 1);
    let inputs: Vec<Slot> = unfused.layout.inputs.iter().map(|(_, s)| *s).collect();
    let is_input = |e: usize| {
        unfused
            .layout
            .inputs
            .iter()
            .any(|(_, s)| s.range().contains(&e))
    };

    // ---- forward f64 and Dual64 ----
    for draw in 0..3 {
        let mut wu = unfused.new_ws::<f64>();
        let mut wf = fused.new_ws::<f64>();
        let mut du = unfused.new_ws::<Dual64>();
        let mut df = fused.new_ws::<Dual64>();
        for s in &inputs {
            for i in 0..s.n() {
                let v = 0.3 + 1.4 * rng.next();
                let t = 2.0 * rng.next() - 1.0;
                wu[s.at(i)] = v;
                wf[s.at(i)] = v;
                du[s.at(i)] = Dual64::new(v, t);
                df[s.at(i)] = Dual64::new(v, t);
            }
        }
        unfused.forward(&mut wu);
        fused.forward(&mut wf);
        unfused.forward(&mut du);
        fused.forward(&mut df);
        for e in 0..wu.len() {
            if is_private_elem(e, &privates) {
                continue;
            }
            assert!(
                same_bits(wu[e], wf[e]),
                "draw {draw}: f64 ws[{e}] unfused {} fused {}",
                wu[e],
                wf[e]
            );
            assert!(
                same_bits(du[e].re, df[e].re) && same_bits(du[e].eps, df[e].eps),
                "draw {draw}: dual ws[{e}] unfused ({}, {}) fused ({}, {})",
                du[e].re,
                du[e].eps,
                df[e].re,
                df[e].eps
            );
        }

        // ---- fast reverse ----
        let mut tu = unfused.clone();
        let mut tf = fused.clone();
        tu.fast_kernels = true;
        tf.fast_kernels = true;
        let mut au = vec![0.0; wu.len()];
        let mut af = vec![0.0; wu.len()];
        tu.zero_active_adj(&mut au);
        tf.zero_active_adj(&mut af);
        for e in 0..wu.len() {
            if fused.info.slot_active[e] && !is_input(e) {
                let v = 2.0 * rng.next() - 1.0;
                au[e] = v;
                af[e] = v;
            }
        }
        tu.reverse(&wu, &mut au);
        tf.reverse(&wf, &mut af);
        for e in 0..wu.len() {
            if unfused.info.slot_active[e] && fused.info.slot_active[e] {
                assert!(
                    same_bits(au[e], af[e]),
                    "draw {draw}: fast adj[{e}] unfused {} fused {}",
                    au[e],
                    af[e]
                );
            }
        }

        // ---- reference reverse ----
        let mut ru = unfused.clone();
        let mut rf = fused.clone();
        ru.fast_kernels = false;
        rf.fast_kernels = false;
        let mut bu = vec![0.0; wu.len()];
        let mut bf = vec![0.0; wu.len()];
        bu.fill(0.0);
        bf.fill(0.0);
        for e in 0..wu.len() {
            if is_private_elem(e, &privates) {
                continue;
            }
            if !is_input(e) {
                let v = 2.0 * rng.next() - 1.0;
                bu[e] = v;
                bf[e] = v;
            }
        }
        ru.reverse(&wu, &mut bu);
        rf.reverse(&wf, &mut bf);
        for e in 0..wu.len() {
            if is_private_elem(e, &privates) {
                continue;
            }
            assert!(
                same_bits(bu[e], bf[e]),
                "draw {draw}: ref adj[{e}] unfused {} fused {}",
                bu[e],
                bf[e]
            );
        }
    }

    let ins: Vec<In> = inputs.iter().map(|s| In::rand(*s, 0.3, 1.7)).collect();
    testkit::assert_fast_matches_reference(fused, &ins, seed.wrapping_add(17));
    // Finite differences only when the tape has no special values forced.
    let outs: Vec<Slot> = fused
        .instrs
        .iter()
        .filter_map(|i| match i {
            Instr::MulChain { out, .. } => Some(*out),
            Instr::Binary { out, .. } | Instr::MaskSelect { out, .. } | Instr::Sum { out, .. } => {
                Some(*out)
            }
            _ => None,
        })
        .collect();
    if !outs.is_empty() {
        testkit::check(fused, &ins, &outs, true, seed.wrapping_add(31));
    }
}

/// Active `x` of length `e` from `Unary(Exp)` of the state (so reverse has something to do).
fn active_x(b: &mut TapeBuilder, e: usize) -> (Slot, Slot) {
    let state = b.input(InputKind::State, e);
    let x = b.alloc(e);
    b.push(Instr::Unary {
        op: UnaryOp::Exp,
        x: state,
        out: x,
    });
    (state, x)
}

fn push_mul(b: &mut TapeBuilder, a: Slot, f: Slot) -> Slot {
    let out = b.alloc(a.n());
    b.push(Instr::Binary {
        op: BinaryOp::Mul,
        a,
        b: f,
        out,
    });
    out
}

fn push_masked(b: &mut TapeBuilder, p: Slot, f: Slot, mask: MaskId) -> Slot {
    let m = push_mul(b, p, f);
    let q = b.alloc(p.n());
    b.push(Instr::MaskSelect {
        mask,
        new: m,
        prev: p,
        out: q,
    });
    q
}

fn expect_one_chain(fused: &Tape, n_factors: usize, n_mids: usize) {
    let chains = mul_chains(fused);
    assert_eq!(
        chains.len(),
        1,
        "expected one MulChain: {:#?}",
        fused.instrs
    );
    let Instr::MulChain { factors, mids, .. } = chains[0] else {
        unreachable!()
    };
    assert_eq!(factors.len(), n_factors);
    assert_eq!(mids.len(), n_mids);
}

#[test]
fn masked_scalar_then_const() {
    let e = 16;
    let mut b = TapeBuilder::new();
    let (_state, x) = active_x(&mut b, e);
    let s = b.input(InputKind::Params, 1);
    let mask_v: Vec<bool> = (0..e).map(|i| i % 3 != 0).collect();
    let mask = b.mask(mask_v);
    let c16: Vec<f64> = (0..e).map(|i| 1.0 + 0.01 * i as f64).collect();
    let c = b.constant(&c16);
    let q = push_masked(&mut b, x, s, mask);
    let _out = push_mul(&mut b, q, c);
    let t = b.finish();
    let (f, nb) = fuse_mul_chains(&t, &[], t.instrs.len());
    assert_eq!(nb, f.instrs.len());
    expect_one_chain(&f, 2, 1);
    let Instr::MulChain { factors, .. } = &f.instrs[f.instrs.len() - 1] else {
        panic!("{:#?}", f.instrs);
    };
    assert_eq!(factors[0].f, s);
    assert_eq!(factors[0].mask, Some(mask));
    assert_eq!(factors[1].f, c);
    assert_eq!(factors[1].mask, None);
    assert_chain_matches(&t, &f, 101);
}

#[test]
fn p9_shape() {
    let e = 16;
    let mut b = TapeBuilder::new();
    let (_state, x) = active_x(&mut b, e);
    let b1 = b.input(InputKind::Params, 1);
    let s = b.input(InputKind::Hoisted, 1);
    let mask_v: Vec<bool> = (0..e).map(|i| i < e / 2).collect();
    let mask = b.mask(mask_v);
    let c16: Vec<f64> = (0..e)
        .map(|i| if i >= e / 2 { 1.25 } else { 1.0 })
        .collect();
    let c = b.constant(&c16);
    let foi = push_mul(&mut b, x, b1);
    let q = push_masked(&mut b, foi, s, mask);
    let _out = push_mul(&mut b, q, c);
    let t = b.finish();
    let (f, _) = fuse_mul_chains(&t, &[foi], t.instrs.len());
    expect_one_chain(&f, 3, 2);
    let Instr::MulChain { mids, factors, .. } = &f.instrs[f.instrs.len() - 1] else {
        panic!("{:#?}", f.instrs);
    };
    assert_eq!(mids[0], foi);
    assert_eq!(factors[0].mask, None);
    assert_eq!(factors[1].mask, Some(mask));
    assert_eq!(factors[2].mask, None);
    assert_chain_matches(&t, &f, 102);
}

#[test]
fn long_odd() {
    let e = 37;
    let mut b = TapeBuilder::new();
    let (_state, x) = active_x(&mut b, e);
    let s = b.input(InputKind::Params, 1);
    let mask_v: Vec<bool> = (0..e).map(|i| i % 2 == 0).collect();
    let mask = b.mask(mask_v);
    let c: Vec<f64> = (0..e).map(|i| 0.5 + 0.01 * i as f64).collect();
    let c1 = b.constant(&c);
    let c2 = b.constant(&(0..e).map(|i| 1.1 + 0.001 * i as f64).collect::<Vec<_>>());
    let p1 = push_masked(&mut b, x, s, mask);
    let p2 = push_mul(&mut b, p1, c1);
    let p3 = push_masked(&mut b, p2, s, mask);
    let _p4 = push_mul(&mut b, p3, c2);
    let t = b.finish();
    let (f, _) = fuse_mul_chains(&t, &[], t.instrs.len());
    expect_one_chain(&f, 4, 3);
    assert_chain_matches(&t, &f, 103);
}

#[test]
fn one_lane() {
    let mut b = TapeBuilder::new();
    let (_state, x) = active_x(&mut b, 1);
    let s1 = b.input(InputKind::Params, 1);
    let s2 = b.constant(&[1.5]);
    let m = push_mul(&mut b, x, s1);
    let _out = push_mul(&mut b, m, s2);
    let t = b.finish();
    let (f, _) = fuse_mul_chains(&t, &[], t.instrs.len());
    expect_one_chain(&f, 2, 1);
    assert_chain_matches(&t, &f, 104);
}

#[test]
fn special_values() {
    let e = 16;
    let mut b = TapeBuilder::new();
    let state = b.input(InputKind::State, e);
    // Use state directly as x (no Exp) so we can inject specials.
    let s = b.input(InputKind::Params, 1);
    let mask_v: Vec<bool> = (0..e).map(|i| i % 3 != 0).collect();
    let mask = b.mask(mask_v);
    let c16: Vec<f64> = (0..e).map(|i| 1.0 + 0.01 * i as f64).collect();
    let c = b.constant(&c16);
    let q = push_masked(&mut b, state, s, mask);
    let _out = push_mul(&mut b, q, c);
    let t = b.finish();
    let (f, _) = fuse_mul_chains(&t, &[], t.instrs.len());
    expect_one_chain(&f, 2, 1);

    let specials = [
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        1.0,
        -2.0,
        0.5,
        3.0,
        -0.25,
        4.0,
        5.0,
        6.0,
        7.0,
        8.0,
        9.0,
    ];
    for &s_val in &[1.25f64, f64::INFINITY] {
        let mut wu = t.new_ws::<f64>();
        let mut wf = f.new_ws::<f64>();
        for i in 0..e {
            wu[state.at(i)] = specials[i];
            wf[state.at(i)] = specials[i];
        }
        wu[s.at(0)] = s_val;
        wf[s.at(0)] = s_val;
        t.forward(&mut wu);
        f.forward(&mut wf);
        let privates = private_slots(&t, &f);
        for e_i in 0..wu.len() {
            if is_private_elem(e_i, &privates) {
                continue;
            }
            assert!(
                same_bits(wu[e_i], wf[e_i]),
                "special f64 ws[{e_i}] unfused {} fused {} (s={s_val})",
                wu[e_i],
                wf[e_i]
            );
        }
        for fast in [true, false] {
            let mut tu = t.clone();
            let mut tf = f.clone();
            tu.fast_kernels = fast;
            tf.fast_kernels = fast;
            let mut au = vec![0.0; wu.len()];
            let mut af = vec![0.0; wu.len()];
            if fast {
                tu.zero_active_adj(&mut au);
                tf.zero_active_adj(&mut af);
            }
            for e_i in 0..wu.len() {
                if is_private_elem(e_i, &privates) {
                    continue;
                }
                if !state.range().contains(&e_i) && !s.range().contains(&e_i) {
                    let v = 0.7;
                    au[e_i] = v;
                    af[e_i] = v;
                }
            }
            tu.reverse(&wu, &mut au);
            tf.reverse(&wf, &mut af);
            for e_i in 0..wu.len() {
                if is_private_elem(e_i, &privates) {
                    continue;
                }
                if fast && !(t.info.slot_active[e_i] && f.info.slot_active[e_i]) {
                    continue;
                }
                assert!(
                    same_bits(au[e_i], af[e_i]),
                    "special adj[{e_i}] fast={fast} unfused {} fused {} (s={s_val})",
                    au[e_i],
                    af[e_i]
                );
            }
        }
    }
}

#[test]
fn same_factor_twice() {
    let e = 8;
    let mut b = TapeBuilder::new();
    let (_state, x) = active_x(&mut b, e);
    let s = b.input(InputKind::Params, 1);
    let m = push_mul(&mut b, x, s);
    let _out = push_mul(&mut b, m, s);
    let t = b.finish();
    let (f, _) = fuse_mul_chains(&t, &[], t.instrs.len());
    expect_one_chain(&f, 2, 1);
    assert_chain_matches(&t, &f, 105);
}

#[test]
fn m_read_twice() {
    let e = 8;
    let mut b = TapeBuilder::new();
    let (_state, x) = active_x(&mut b, e);
    let s = b.input(InputKind::Params, 1);
    let c: Vec<f64> = (0..e).map(|i| 1.0 + 0.1 * i as f64).collect();
    let c16 = b.constant(&c);
    let mask_v: Vec<bool> = (0..e).map(|i| i % 2 == 0).collect();
    let mask = b.mask(mask_v);
    let m = push_mul(&mut b, x, c16);
    let m2 = push_mul(&mut b, m, s);
    let q = b.alloc(e);
    b.push(Instr::MaskSelect {
        mask,
        new: m2,
        prev: m,
        out: q,
    });
    let sum = b.alloc(1);
    b.push(Instr::Sum { x: m2, out: sum });
    let t = b.finish();
    let (f, _) = fuse_mul_chains(&t, &[], t.instrs.len());
    // One MulChain with 2 unmasked factors (out is m2); MaskSelect and Sum remain.
    expect_one_chain(&f, 2, 1);
    assert!(
        f.instrs
            .iter()
            .any(|i| matches!(i, Instr::MaskSelect { .. }))
    );
    assert!(f.instrs.iter().any(|i| matches!(i, Instr::Sum { .. })));
    let Instr::MulChain { out, factors, .. } = mul_chains(&f)[0] else {
        unreachable!()
    };
    assert_eq!(*out, m2);
    assert!(factors.iter().all(|fac| fac.mask.is_none()));
    assert_chain_matches(&t, &f, 106);
}

#[test]
fn m_protected() {
    let e = 8;
    let mut b = TapeBuilder::new();
    let (_state, x) = active_x(&mut b, e);
    let s = b.input(InputKind::Params, 1);
    let c: Vec<f64> = (0..e).map(|i| 1.0 + 0.1 * i as f64).collect();
    let c16 = b.constant(&c);
    let mask_v: Vec<bool> = (0..e).map(|i| i % 2 == 0).collect();
    let mask = b.mask(mask_v);
    let m = push_mul(&mut b, x, c16);
    let m2 = push_mul(&mut b, m, s);
    let q = b.alloc(e);
    b.push(Instr::MaskSelect {
        mask,
        new: m2,
        prev: m,
        out: q,
    });
    let t = b.finish();
    let (f, _) = fuse_mul_chains(&t, &[m2], t.instrs.len());
    expect_one_chain(&f, 2, 1);
    let Instr::MulChain { out, factors, .. } = mul_chains(&f)[0] else {
        unreachable!()
    };
    assert_eq!(*out, m2);
    assert!(factors.iter().all(|fac| fac.mask.is_none()));
    assert!(
        f.instrs
            .iter()
            .any(|i| matches!(i, Instr::MaskSelect { .. }))
    );
    assert_chain_matches(&t, &f, 107);
}

#[test]
fn factor_is_x() {
    let e = 4;
    let mut b = TapeBuilder::new();
    let (_state, x) = active_x(&mut b, e);
    let _ = push_mul(&mut b, x, x);
    let t = b.finish();
    let (f, _) = fuse_mul_chains(&t, &[], t.instrs.len());
    assert_eq!(count_mul_chains(&f), 0, "{:#?}", f.instrs);
    assert_eq!(f.instrs.len(), t.instrs.len());
}

#[test]
fn boundary_split() {
    let e = 4;
    let mut b = TapeBuilder::new();
    // State is an input (active); no leading Unary, so a 4-link chain starts at instr 0.
    let x = b.input(InputKind::State, e);
    let s = b.input(InputKind::Params, 1);
    let c = b.constant(&[1.1, 1.2, 1.3, 1.4]);
    let p1 = push_mul(&mut b, x, s);
    let p2 = push_mul(&mut b, p1, c);
    let boundary = b.n_instrs();
    assert_eq!(boundary, 2, "boundary after link 2");
    let p3 = push_mul(&mut b, p2, s);
    let _p4 = push_mul(&mut b, p3, c);
    let t = b.finish();
    let (f, nb) = fuse_mul_chains(&t, &[], boundary);
    assert_eq!(count_mul_chains(&f), 2, "{:#?}", f.instrs);
    assert_eq!(nb, 1, "boundary after the first MulChain");
    assert_chain_matches(&t, &f, 108);
}

#[test]
fn max_factors() {
    let e = 4;
    let mut b = TapeBuilder::new();
    let (_state, mut p) = active_x(&mut b, e);
    let s = b.input(InputKind::Params, 1);
    for _ in 0..10 {
        p = push_mul(&mut b, p, s);
    }
    let t = b.finish();
    let (f, _) = fuse_mul_chains(&t, &[], t.instrs.len());
    let chains = mul_chains(&f);
    assert_eq!(chains.len(), 2, "{:#?}", f.instrs);
    let lens: Vec<usize> = chains
        .iter()
        .map(|i| {
            let Instr::MulChain { factors, .. } = i else {
                unreachable!()
            };
            factors.len()
        })
        .collect();
    assert_eq!(lens, vec![MAX_CHAIN_FACTORS, 2]);
    assert_chain_matches(&t, &f, 109);
}

#[test]
fn single_unmasked() {
    let e = 4;
    let mut b = TapeBuilder::new();
    let (_state, x) = active_x(&mut b, e);
    let s = b.input(InputKind::Params, 1);
    let _ = push_mul(&mut b, x, s);
    let t = b.finish();
    let (f, _) = fuse_mul_chains(&t, &[], t.instrs.len());
    assert_eq!(count_mul_chains(&f), 0, "{:#?}", f.instrs);
}
