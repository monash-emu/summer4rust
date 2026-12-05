//! Card B2 (performance track, `docs/specs/perf-phase-b.md` section 5 / 7.2): exact lowering
//! folds.
//!
//! * P9 step tape: 16 instructions with `fold_constants` (18 with it off; 27 under reference).
//! * Exactly one `MaskSelect`; exactly one length-16 `Mul` by the `SUSC_OLD` per-edge factor;
//!   ageing `FlowAccum` rate is the constant `AGEING_RATE` on every edge.
//! * No `Unary`/`Binary` on the default corpus tapes has all operands constant.
use std::collections::HashSet;

use summer4_expr::BinaryOp;
use summer4_model::tape::{Instr, Slot, Tape};
use summer4_model::{CompileOptions, CompiledModel, FlowModel, PlanOptions, SavePlan, TapeOptions};
use summer4_parity::models::{mixing_model, tb};
use summer4_parity::p9::{AGEING_RATE, BetaShape, SUSC_OLD, groups, p9};
use summer4_parity::plans::ladder_cases;
use summer4_taxonomy::PropRef;

fn opts_with(tape: TapeOptions) -> CompileOptions {
    CompileOptions {
        tape,
        ..CompileOptions::default()
    }
}

fn step_instrs(cm: &CompiledModel) -> &[Instr] {
    &cm.step_tape().instrs
}

fn const_of(tape: &Tape, s: Slot) -> Option<&[f64]> {
    tape.layout
        .consts
        .iter()
        .find(|(slot, _)| *slot == s)
        .map(|(_, v)| v.as_ref())
}

fn is_const(tape: &Tape, s: Slot) -> bool {
    const_of(tape, s).is_some()
}

/// Expected per-edge `SUSC_OLD` factor from P9's age bands (1.25 on old sources, else 1.0).
fn susc_old_factor(cm: &CompiledModel, n_age: usize) -> Vec<f64> {
    let [_, _, (_, old)] = groups(n_age);
    let old: HashSet<&str> = old.iter().map(String::as_str).collect();
    let pm = cm.pmap();
    let age = pm.get_property("age").unwrap();
    let age_col = pm.column(PropRef::Name("age")).unwrap();
    let infection = cm.flows().iter().find(|f| &*f.name == "infection").unwrap();
    let src = infection.src_idx.as_ref().expect("infection has sources");
    src.iter()
        .map(|&row| {
            let code = age_col[row as usize];
            assert!(code >= 0, "infection source missing age");
            let name = &*age.traits()[code as usize];
            if old.contains(name) { SUSC_OLD } else { 1.0 }
        })
        .collect()
}

#[test]
fn p9_step_tape_folds_constants() {
    let m = p9(BetaShape::Linear, 16);
    // Card C2: keep the Phase B instruction stream by turning only fuse_mul_chains off.
    let mut phase_b = TapeOptions::default();
    phase_b.fuse_mul_chains = false;
    let default = m.compile(&opts_with(phase_b)).unwrap();
    let mut no_fold = TapeOptions::default();
    no_fold.fold_constants = false;
    no_fold.fuse_mul_chains = false;
    let unfolded = m.compile(&opts_with(no_fold)).unwrap();
    let reference = m.compile(&opts_with(TapeOptions::reference())).unwrap();

    let si = step_instrs(&default);
    if si.len() != 16 {
        panic!(
            "expected 16 step instructions after B2 folds, got {}: {si:#?}",
            si.len()
        );
    }
    assert_eq!(
        step_instrs(&unfolded).len(),
        18,
        "fold_constants=false keeps Phase A count: {:#?}",
        step_instrs(&unfolded)
    );
    assert_eq!(step_instrs(&reference).len(), 27);

    let n_mask = si
        .iter()
        .filter(|i| matches!(i, Instr::MaskSelect { .. }))
        .count();
    assert_eq!(n_mask, 1, "exactly one MaskSelect (susc_young): {si:#?}");

    let want = susc_old_factor(&default, 16);
    assert_eq!(want.len(), 16);
    let tape = default.step_tape();
    let mut factor_muls = 0;
    for i in si {
        let Instr::Binary {
            op: BinaryOp::Mul,
            b,
            ..
        } = i
        else {
            continue;
        };
        let Some(vals) = const_of(tape, *b) else {
            continue;
        };
        if vals.len() == 16
            && vals
                .iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        {
            factor_muls += 1;
        }
    }
    assert_eq!(
        factor_muls, 1,
        "exactly one Mul by the length-16 SUSC_OLD factor: {si:#?}"
    );

    let ageing_i = default
        .flows()
        .iter()
        .position(|f| &*f.name == "ageing")
        .expect("ageing flow");
    let rates: Vec<Slot> = si
        .iter()
        .filter_map(|i| match i {
            Instr::FlowAccum { rate, .. } => Some(*rate),
            _ => None,
        })
        .collect();
    assert_eq!(rates.len(), 4, "four FlowAccum: {si:#?}");
    let rate = rates[ageing_i];
    let vals = const_of(tape, rate).unwrap_or_else(|| {
        panic!("ageing FlowAccum rate is not a constant slot: {rate:?}; tape {si:#?}")
    });
    assert!(
        !vals.is_empty() && vals.iter().all(|&v| v.to_bits() == AGEING_RATE.to_bits()),
        "ageing rate constant should be AGEING_RATE on every edge, got {vals:?}"
    );

    // All-default compile (C2 on) has 13 step instructions.
    let all_default = m.compile(&CompileOptions::default()).unwrap();
    assert_eq!(
        step_instrs(&all_default).len(),
        13,
        "{:#?}",
        step_instrs(&all_default)
    );
}

fn assert_no_const_ops(label: &str, tape: &Tape, which: &str) {
    for (k, i) in tape.instrs.iter().enumerate() {
        let all_const = match i {
            Instr::Unary { x, .. } => is_const(tape, *x),
            Instr::Binary { a, b, .. } => is_const(tape, *a) && is_const(tape, *b),
            _ => false,
        };
        assert!(
            !all_const,
            "{label}: {which} instr[{k}] has all-constant operands: {i:?}"
        );
    }
}

fn assert_no_folded_ops_left(label: &str, m: &FlowModel, plan: &SavePlan) {
    let sm = m
        .compile(&CompileOptions::default())
        .unwrap_or_else(|e| panic!("{label}: compile: {e}"))
        .plan_saves(plan, &PlanOptions::default())
        .unwrap_or_else(|e| panic!("{label}: plan_saves: {e}"));
    let cm = sm.model();
    let save = cm.save_tape().expect("plan_saves builds a save tape");
    assert_no_const_ops(label, cm.run_tape(), "run");
    assert_no_const_ops(label, cm.step_tape(), "step");
    assert_no_const_ops(label, &save.tape, "save");
}

#[test]
fn corpus_has_no_unfolded_const_ops() {
    for c in ladder_cases() {
        assert_no_folded_ops_left(c.case, &c.model, &c.plan);
    }
    assert_no_folded_ops_left("tb(false)", &tb(false), &SavePlan::everything());
    assert_no_folded_ops_left("tb(true)", &tb(true), &SavePlan::everything());
    let mix = vec![1.0, 0.5, 0.2, 0.5, 1.0, 0.4, 0.2, 0.4, 1.0];
    assert_no_folded_ops_left("mixing", &mixing_model(mix), &SavePlan::everything());
    assert_no_folded_ops_left(
        "p9(linear, 4)",
        &p9(BetaShape::Linear, 4),
        &SavePlan::everything(),
    );
    assert_no_folded_ops_left(
        "p9(linear, 8)",
        &p9(BetaShape::Linear, 8),
        &SavePlan::everything(),
    );
}
