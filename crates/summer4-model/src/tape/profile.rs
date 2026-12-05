//! Per-`Instr`-kind call counts and accumulated time (feature `tape-profile`, off by default).
//!
//! The whole module, and every hook in the interpreter, is compiled out without the feature, so
//! the default build has no timers, atomics or thread-locals. Counters are thread-local: read
//! them on the thread that ran the tape. Each instruction costs two `Instant::now()` calls
//! (tens of ns), so tiny instructions are over-counted; read the table as a ranking.

use std::cell::RefCell;
use std::time::Instant;

use summer4_expr::BinaryOp;

use super::instr::Instr;

/// One row of the profile.
#[derive(Clone, Debug, Default)]
pub struct ProfileRow {
    /// Instruction kind (the `Instr` variant name).
    pub kind: &'static str,
    /// Forward calls.
    pub fwd_calls: u64,
    /// Forward accumulated nanoseconds.
    pub fwd_ns: u64,
    /// Reverse calls.
    pub rev_calls: u64,
    /// Reverse accumulated nanoseconds.
    pub rev_ns: u64,
}

thread_local! {
    static ROWS: RefCell<Vec<ProfileRow>> = const { RefCell::new(Vec::new()) };
}

/// Clear this thread's counters.
pub fn reset() {
    ROWS.with(|r| r.borrow_mut().clear());
}

/// This thread's counters, one row per kind seen.
pub fn snapshot() -> Vec<ProfileRow> {
    ROWS.with(|r| r.borrow().clone())
}

pub(crate) fn kind_name(ins: &Instr) -> &'static str {
    match ins {
        Instr::Unary { .. } => "Unary",
        Instr::Binary { op, .. } => match op {
            BinaryOp::Add => "Binary.Add",
            BinaryOp::Sub => "Binary.Sub",
            BinaryOp::Mul => "Binary.Mul",
            BinaryOp::Div => "Binary.Div",
            BinaryOp::Pow => "Binary.Pow",
            BinaryOp::Maximum => "Binary.Maximum",
            BinaryOp::Minimum => "Binary.Minimum",
        },
        Instr::CmpMask { .. } => "CmpMask",
        Instr::MaskAnd { .. } => "MaskAnd",
        Instr::MaskOr { .. } => "MaskOr",
        Instr::MaskNot { .. } => "MaskNot",
        Instr::Where { .. } => "Where",
        Instr::Call { .. } => "Call",
        Instr::Copy { .. } => "Copy",
        Instr::Stack { .. } => "Stack",
        Instr::Gather { .. } => "Gather",
        Instr::GatherSum { .. } => "GatherSum",
        Instr::Sum { .. } => "Sum",
        Instr::Mean { .. } => "Mean",
        Instr::SegmentSum { .. } => "SegmentSum",
        Instr::ScatterAdd { .. } => "ScatterAdd",
        Instr::Zero { .. } => "Zero",
        Instr::PairGather { .. } => "PairGather",
        Instr::MaskSelect { .. } => "MaskSelect",
        Instr::MaskedScale { .. } => "MaskedScale",
        Instr::MulChain { .. } => "MulChain",
        Instr::Interp { .. } => "Interp",
        Instr::TableInterp { .. } => "TableInterp",
        Instr::Lookup { .. } => "Lookup",
        Instr::KnotDerivs { .. } => "KnotDerivs",
        Instr::HermiteInterp { .. } => "HermiteInterp",
        Instr::MatVec { .. } => "MatVec",
        Instr::RowNormalize { .. } => "RowNormalize",
        Instr::DynSplit { .. } => "DynSplit",
        Instr::FlowMass { .. } => "FlowMass",
        Instr::FlowAccum { .. } => "FlowAccum",
        Instr::MatVecT { .. } => "MatVecT",
        Instr::Transpose { .. } => "Transpose",
        Instr::InitY0 { .. } => "InitY0",
    }
}

/// Run `f`, charging its time to `ins`'s kind (`reverse` selects the column).
pub(crate) fn timed<R>(ins: &Instr, reverse: bool, f: impl FnOnce() -> R) -> R {
    let t0 = Instant::now();
    let r = f();
    let ns = t0.elapsed().as_nanos() as u64;
    let name = kind_name(ins);
    ROWS.with(|rows| {
        let mut rows = rows.borrow_mut();
        let i = match rows.iter().position(|r| r.kind == name) {
            Some(i) => i,
            None => {
                rows.push(ProfileRow {
                    kind: name,
                    ..Default::default()
                });
                rows.len() - 1
            }
        };
        let row = &mut rows[i];
        if reverse {
            row.rev_calls += 1;
            row.rev_ns += ns;
        } else {
            row.fwd_calls += 1;
            row.fwd_ns += ns;
        }
    });
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tape::Slot;

    #[test]
    fn counts_and_resets() {
        reset();
        let z = Instr::Zero {
            out: Slot { off: 0, len: 1 },
        };
        timed(&z, false, || ());
        timed(&z, true, || ());
        timed(&z, true, || ());
        let s = snapshot();
        assert_eq!(s.len(), 1);
        assert_eq!((s[0].kind, s[0].fwd_calls, s[0].rev_calls), ("Zero", 1, 2));
        reset();
        assert!(snapshot().is_empty());
    }

    #[test]
    fn fast_forward_and_reverse_record_one_call_per_instruction() {
        use crate::tape::{InputKind, TapeBuilder};
        let mut b = TapeBuilder::new();
        let x = b.input(InputKind::State, 4);
        let u = b.alloc(4);
        b.push(Instr::Unary {
            op: summer4_expr::UnaryOp::Exp,
            x,
            out: u,
        });
        let s = b.alloc(1);
        b.push(Instr::Sum { x: u, out: s });
        let w = b.alloc(4);
        b.push(Instr::Binary {
            op: BinaryOp::Mul,
            a: u,
            b: s,
            out: w,
        });
        let t = b.finish();
        assert!(t.fast_kernels);
        reset();
        let mut ws = t.new_ws::<f64>();
        t.forward(&mut ws);
        let mut adj = vec![0.0; ws.len()];
        t.reverse(&ws, &mut adj);
        let rows = snapshot();
        let calls = |kind: &str| {
            rows.iter()
                .find(|r| r.kind == kind)
                .map(|r| (r.fwd_calls, r.rev_calls))
        };
        assert_eq!(calls("Unary"), Some((1, 1)));
        assert_eq!(calls("Sum"), Some((1, 1)));
        assert_eq!(calls("Binary.Mul"), Some((1, 1)));
        reset();
    }

    #[test]
    fn new_kinds_have_names() {
        let z = Slot { off: 0, len: 1 };
        let fa = Instr::FlowAccum {
            rate: z,
            gather: None,
            y: z,
            weight: None,
            minus: None,
            plus: None,
            dy: z,
            mass: z,
        };
        assert_eq!(kind_name(&fa), "FlowAccum");
        let mv = Instr::MatVecT {
            m: z,
            mt: z,
            x: z,
            k: 1,
            out: z,
        };
        assert_eq!(kind_name(&mv), "MatVecT");
        assert_eq!(
            kind_name(&Instr::Transpose { m: z, k: 1, out: z }),
            "Transpose"
        );
    }
}
