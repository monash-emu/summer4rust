//! Facts about a finished tape: which slots depend on an input (activity) and which instructions
//! satisfy the layout invariant of the fast kernels (spec perf-phase-a.md section 4.3).

use super::instr::Instr;
use super::plan::{Layout, Slot};

/// Facts about a finished tape, computed once by `TapeBuilder::finish` and `Tape::prefix`.
#[derive(Clone, Debug, Default)]
pub struct TapeInfo {
    /// Per workspace element: depends on an input region (time, state, H or parameters).
    pub slot_active: Box<[bool]>,
    /// Per instruction: its reverse can change an active adjoint.
    pub instr_active: Box<[bool]>,
    /// Per instruction: its slots satisfy the layout invariant, so the fast arm may run.
    pub fast_ok: Box<[bool]>,
    /// Maximal ranges `[start, end)` of active elements, ascending.
    pub active_ranges: Box<[(u32, u32)]>,
}

fn overlaps(a: Slot, b: Slot) -> bool {
    a.len > 0 && b.len > 0 && a.off < b.off + b.len && b.off < a.off + a.len
}

/// Activity and layout facts of an instruction list over `layout`.
///
/// Activity (conservative, one forward walk): the elements of every input region are active; an
/// instruction is active when some operand element is active (mask instructions and `Zero` never
/// are: their reverse does nothing), and then every element of its outputs, `aux` and `rw` becomes
/// active. Activity is never cleared. Skipping an inactive instruction's reverse can change only
/// inactive adjoints, which no active computation reads.
///
/// Layout invariant (`fast_ok`): with `lo` the lowest offset of the instruction's outputs, every
/// operand ends at or before `lo`; an `rw` slot is disjoint from every operand and output and ends
/// at or before `lo`; for an instruction with an `rw` slot and no output (`ScatterAdd`), the
/// operands are disjoint from it.
pub(crate) fn analyse(instrs: &[Instr], layout: &Layout) -> TapeInfo {
    let mut active = vec![false; layout.len];
    for (_, s) in &layout.inputs {
        active[s.range()].fill(true);
    }
    let mut instr_active = Vec::with_capacity(instrs.len());
    let mut fast_ok = Vec::with_capacity(instrs.len());
    for ins in instrs {
        let mut operands: Vec<Slot> = Vec::new();
        ins.for_each_operand(&mut |s| operands.push(s));
        let mut outputs: Vec<Slot> = Vec::new();
        ins.for_each_output(&mut |s| outputs.push(s));
        let rw = ins.rw();

        let never = matches!(
            ins,
            Instr::CmpMask { .. }
                | Instr::MaskAnd { .. }
                | Instr::MaskOr { .. }
                | Instr::MaskNot { .. }
                | Instr::Zero { .. }
        );
        let any = !never
            && operands
                .iter()
                .any(|s| active[s.range()].iter().any(|a| *a));
        instr_active.push(any);
        if any {
            for s in outputs.iter().chain(rw.iter()) {
                active[s.range()].fill(true);
            }
        }

        let lo = outputs.iter().map(|s| s.off).min();
        let mut ok = true;
        if let Some(lo) = lo {
            ok &= operands.iter().all(|s| s.off + s.len <= lo);
        }
        if let Some(rw) = rw {
            ok &= operands.iter().all(|s| !overlaps(*s, rw));
            ok &= outputs.iter().all(|s| !overlaps(*s, rw));
            if let Some(lo) = lo {
                ok &= rw.off + rw.len <= lo;
            }
        }
        fast_ok.push(ok);
    }

    let mut ranges: Vec<(u32, u32)> = Vec::new();
    for (i, a) in active.iter().enumerate() {
        if !a {
            continue;
        }
        match ranges.last_mut() {
            Some(r) if r.1 as usize == i => r.1 += 1,
            _ => ranges.push((i as u32, i as u32 + 1)),
        }
    }
    TapeInfo {
        slot_active: active.into_boxed_slice(),
        instr_active: instr_active.into_boxed_slice(),
        fast_ok: fast_ok.into_boxed_slice(),
        active_ranges: ranges.into_boxed_slice(),
    }
}
