//! Card D2 (spec perf-phase-d.md section 4): backward liveness slice of a tape.

use super::plan::{Slot, Tape};

impl Tape {
    /// The instructions needed to compute `keep` (section 4.1 of the spec), in order, over this
    /// tape's layout and pools, with `info` and `active_prefix` recomputed. Exact forward values
    /// for every element of `keep`.
    pub(crate) fn slice_to(&self, keep: &[Slot]) -> Tape {
        let mut live = vec![false; self.layout.len];
        for s in keep {
            live[s.range()].fill(true);
        }
        let mut needed = vec![false; self.instrs.len()];
        for (i, ins) in self.instrs.iter().enumerate().rev() {
            let mut outs = Vec::new();
            ins.for_each_output(&mut |s| outs.push(s));
            let mut hit = outs.iter().any(|s| live[s.range()].iter().any(|&b| b));
            if let Some(rw) = ins.rw() {
                hit |= live[rw.range()].iter().any(|&b| b);
            }
            if hit {
                needed[i] = true;
                let mut ops = Vec::new();
                ins.for_each_operand(&mut |s| ops.push(s));
                for s in ops {
                    live[s.range()].fill(true);
                }
            }
        }
        let instrs: Box<[_]> = self
            .instrs
            .iter()
            .zip(&needed)
            .filter(|(_, n)| **n)
            .map(|(ins, _)| ins.clone())
            .collect();
        self.with_instrs(instrs)
    }
}

#[cfg(test)]
mod tests {
    use summer4_expr::{BinaryOp, UnaryOp};

    use super::super::instr::Instr;
    use super::super::plan::{IdxId, InputKind, Slot, Tape, TapeBuilder};
    use super::super::testkit;

    fn same_bits(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    /// Hand-built tape of section 4.5: `a = exp(x)`, `b = a * c`, `d = x + x`, `Zero(dy)`,
    /// `ScatterAdd(dy, b)`, `FlowAccum(rate = d, …, mass)`.
    struct Hand {
        tape: Tape,
        x: Slot,
        c: Slot,
        a: Slot,
        b: Slot,
        d: Slot,
        dy: Slot,
        mass: Slot,
        idx: IdxId,
    }

    fn hand_tape() -> Hand {
        let e = 4;
        let mut b = TapeBuilder::new();
        let x = b.input(InputKind::State, e);
        let c = b.input(InputKind::Params, e);
        let a = b.alloc(e);
        b.push(Instr::Unary {
            op: UnaryOp::Exp,
            x,
            out: a,
        });
        let bb = b.alloc(e);
        b.push(Instr::Binary {
            op: BinaryOp::Mul,
            a,
            b: c,
            out: bb,
        });
        let d = b.alloc(e);
        b.push(Instr::Binary {
            op: BinaryOp::Add,
            a: x,
            b: x,
            out: d,
        });
        let dy = b.alloc(e);
        b.push(Instr::Zero { out: dy });
        let idx = b.idx((0..e as u32).collect::<Vec<_>>());
        b.push(Instr::ScatterAdd {
            dy,
            vals: bb,
            idx,
            neg: false,
        });
        let mass = b.alloc(e);
        b.push(Instr::FlowAccum {
            rate: d,
            gather: None,
            y: x,
            weight: None,
            minus: Some(idx),
            plus: None,
            dy,
            mass,
        });
        Hand {
            tape: b.finish(),
            x,
            c,
            a,
            b: bb,
            d,
            dy,
            mass,
            idx,
        }
    }

    fn assert_instrs(got: &[Instr], want: &[Instr]) {
        assert_eq!(
            got.len(),
            want.len(),
            "instr count: got {got:#?} want {want:#?}"
        );
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(format!("{g:?}"), format!("{w:?}"), "instr {i}");
        }
    }

    fn assert_slice_matches(full: &Tape, sliced: &Tape, keep: &[Slot], seed: u64) {
        let mut rng = testkit::Rng(seed | 1);
        let inputs: Vec<Slot> = full.layout.inputs.iter().map(|(_, s)| *s).collect();
        for _ in 0..3 {
            let mut wf = full.new_ws::<f64>();
            let mut ws = sliced.new_ws::<f64>();
            for s in &inputs {
                for i in 0..s.n() {
                    let v = 0.2 + 0.6 * rng.next();
                    wf[s.at(i)] = v;
                    ws[s.at(i)] = v;
                }
            }
            full.forward(&mut wf);
            sliced.forward(&mut ws);
            for k in keep {
                for i in 0..k.n() {
                    assert!(
                        same_bits(wf[k.at(i)], ws[k.at(i)]),
                        "forward keep {:?}: full {} sliced {}",
                        k,
                        wf[k.at(i)],
                        ws[k.at(i)]
                    );
                }
            }

            let mut af = vec![0.0; wf.len()];
            let mut as_ = vec![0.0; ws.len()];
            for k in keep {
                for i in 0..k.n() {
                    let v = 2.0 * rng.next() - 1.0;
                    af[k.at(i)] = v;
                    as_[k.at(i)] = v;
                }
            }
            full.reverse(&wf, &mut af);
            sliced.reverse(&ws, &mut as_);
            for s in &inputs {
                for i in 0..s.n() {
                    assert!(
                        same_bits(af[s.at(i)], as_[s.at(i)]),
                        "reverse input {:?}: full {} sliced {}",
                        s,
                        af[s.at(i)],
                        as_[s.at(i)]
                    );
                }
            }
        }
    }

    #[test]
    fn slice_to_mass_keeps_add_and_flow() {
        let h = hand_tape();
        let sliced = h.tape.slice_to(&[h.mass]);
        assert_instrs(
            &sliced.instrs,
            &[
                Instr::Binary {
                    op: BinaryOp::Add,
                    a: h.x,
                    b: h.x,
                    out: h.d,
                },
                Instr::FlowAccum {
                    rate: h.d,
                    gather: None,
                    y: h.x,
                    weight: None,
                    minus: Some(h.idx),
                    plus: None,
                    dy: h.dy,
                    mass: h.mass,
                },
            ],
        );
        assert_slice_matches(&h.tape, &sliced, &[h.mass], 11);
    }

    #[test]
    fn slice_to_b_keeps_unary_and_mul() {
        let h = hand_tape();
        let sliced = h.tape.slice_to(&[h.b]);
        assert_instrs(
            &sliced.instrs,
            &[
                Instr::Unary {
                    op: UnaryOp::Exp,
                    x: h.x,
                    out: h.a,
                },
                Instr::Binary {
                    op: BinaryOp::Mul,
                    a: h.a,
                    b: h.c,
                    out: h.b,
                },
            ],
        );
        assert_slice_matches(&h.tape, &sliced, &[h.b], 22);
    }

    #[test]
    fn slice_to_dy_keeps_all_six() {
        let h = hand_tape();
        let sliced = h.tape.slice_to(&[h.dy]);
        assert_eq!(sliced.instrs.len(), 6, "{:#?}", sliced.instrs);
        assert_instrs(&sliced.instrs, &h.tape.instrs);
        assert_slice_matches(&h.tape, &sliced, &[h.dy], 33);
    }
}
