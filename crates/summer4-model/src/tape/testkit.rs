//! Test harness: random inputs, finite differences, dual-number JVP and the dot-product test.

use summer4_expr::scalar::Dual64;

use super::plan::{Slot, Tape};

/// xorshift64* generator.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let r = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (r >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// How one input region is filled.
pub struct In {
    pub slot: Slot,
    pub centre: Vec<f64>,
    pub radius: f64,
}

impl In {
    /// Uniform in `[lo, hi]`.
    pub fn rand(slot: Slot, lo: f64, hi: f64) -> In {
        In {
            slot,
            centre: vec![(lo + hi) / 2.0; slot.n()],
            radius: (hi - lo) / 2.0,
        }
    }
    /// `centre[i] +- radius`.
    pub fn around(slot: Slot, centre: &[f64], radius: f64) -> In {
        assert_eq!(slot.n(), centre.len());
        In {
            slot,
            centre: centre.to_vec(),
            radius,
        }
    }
}

fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// Forward `f64` workspace with the given input values written.
pub fn run_f64(tape: &Tape, ins: &[In], vals: &[Vec<f64>]) -> Vec<f64> {
    let mut ws = tape.new_ws::<f64>();
    for (inp, v) in ins.iter().zip(vals) {
        for (i, x) in v.iter().enumerate() {
            ws[inp.slot.at(i)] = *x;
        }
    }
    tape.forward(&mut ws);
    ws
}

fn objective(ws: &[f64], outs: &[Slot], w: &[Vec<f64>]) -> f64 {
    let mut l = 0.0;
    for (o, wo) in outs.iter().zip(w) {
        for (i, wi) in wo.iter().enumerate() {
            l += wi * ws[o.at(i)];
        }
    }
    l
}

/// Full check of a tape at random points: dual primal equality (bitwise), reverse vs central
/// finite differences, and the dot-product identity against the dual-number JVP. `fd = false`
/// skips the finite-difference comparison (for tapes with kinks the random points cannot avoid).
pub fn check(tape: &Tape, ins: &[In], outs: &[Slot], fd: bool, seed: u64) {
    let mut rng = Rng(seed | 1);
    for _ in 0..3 {
        let vals: Vec<Vec<f64>> = ins
            .iter()
            .map(|i| {
                i.centre
                    .iter()
                    .map(|c| c + i.radius * (2.0 * rng.next() - 1.0))
                    .collect()
            })
            .collect();
        let w: Vec<Vec<f64>> = outs
            .iter()
            .map(|o| (0..o.n()).map(|_| 2.0 * rng.next() - 1.0).collect())
            .collect();
        let ws = run_f64(tape, ins, &vals);

        // Reverse.
        let mut adj = vec![0.0; ws.len()];
        for (o, wo) in outs.iter().zip(&w) {
            for (i, wi) in wo.iter().enumerate() {
                adj[o.at(i)] += wi;
            }
        }
        tape.reverse(&ws, &mut adj);
        let g: Vec<Vec<f64>> = ins
            .iter()
            .map(|i| (0..i.slot.n()).map(|k| adj[i.slot.at(k)]).collect())
            .collect();

        // Dual forward with a random direction: primal equality and the dot identity.
        let u: Vec<Vec<f64>> = ins
            .iter()
            .map(|i| (0..i.slot.n()).map(|_| 2.0 * rng.next() - 1.0).collect())
            .collect();
        let mut wd = tape.new_ws::<Dual64>();
        for ((inp, v), uu) in ins.iter().zip(&vals).zip(&u) {
            for i in 0..v.len() {
                wd[inp.slot.at(i)] = Dual64::new(v[i], uu[i]);
            }
        }
        tape.forward(&mut wd);
        for o in outs {
            for i in 0..o.n() {
                assert!(
                    same_bits(wd[o.at(i)].re, ws[o.at(i)]),
                    "dual primal differs: {} vs {}",
                    wd[o.at(i)].re,
                    ws[o.at(i)]
                );
            }
        }
        let mut lhs = 0.0;
        let mut scale = 0.0;
        for (o, wo) in outs.iter().zip(&w) {
            for (i, wi) in wo.iter().enumerate() {
                lhs += wi * wd[o.at(i)].eps;
                scale += (wi * wd[o.at(i)].eps).abs();
            }
        }
        let mut rhs = 0.0;
        for (uu, gg) in u.iter().zip(&g) {
            for (a, b) in uu.iter().zip(gg) {
                rhs += a * b;
                scale += (a * b).abs();
            }
        }
        assert!(
            (lhs - rhs).abs() <= 1e-12 * scale.max(1e-300) + 1e-300,
            "dot test: <Ju,w> = {lhs}, <u,Jtw> = {rhs}"
        );

        // Central finite differences.
        if fd {
            for (k, inp) in ins.iter().enumerate() {
                for i in 0..inp.slot.n() {
                    let h = 1e-6 * vals[k][i].abs().max(1.0);
                    let mut vp = vals.clone();
                    vp[k][i] += h;
                    let mut vm = vals.clone();
                    vm[k][i] -= h;
                    let lp = objective(&run_f64(tape, ins, &vp), outs, &w);
                    let lm = objective(&run_f64(tape, ins, &vm), outs, &w);
                    let d = (lp - lm) / (2.0 * h);
                    let gi = g[k][i];
                    assert!(
                        (d - gi).abs() <= 1e-6 * (1.0 + gi.abs().max(d.abs())),
                        "FD mismatch input {k}[{i}]: fd {d}, reverse {gi}"
                    );
                }
            }
        }
    }
}
