//! Card C2 (spec perf-phase-c.md section 8.2): `MulChain` on lowered models.
use std::collections::HashSet;

use summer4_model::tape::{InputKind, Instr, Slot, Tape};
use summer4_model::{CompileOptions, CompiledModel, PlanOptions, SavePlan, TapeOptions};
use summer4_parity::models::{mixing_model, tb};
use summer4_parity::p9::{BetaShape, SUSC_OLD, groups, p9};
use summer4_parity::plans::{comp, flow_mass, ladder_cases};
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

fn in_hoisted(tape: &Tape, s: Slot) -> bool {
    tape.layout.inputs.iter().any(|(k, slot)| {
        *k == InputKind::Hoisted && s.off >= slot.off && s.off + s.len <= slot.off + slot.len
    })
}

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

fn young_mask(cm: &CompiledModel, n_age: usize) -> Vec<bool> {
    let [(_, young), _, _] = groups(n_age);
    let young: HashSet<&str> = young.iter().map(String::as_str).collect();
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
            young.contains(name)
        })
        .collect()
}

fn assert_p9_mul_chain(cm: &CompiledModel, n_age: usize) {
    let si = step_instrs(cm);
    if si.len() != 13 {
        panic!(
            "expected 13 step instructions after C2, got {}: {si:#?}",
            si.len()
        );
    }
    assert!(
        !si.iter().any(|i| matches!(i, Instr::MaskSelect { .. })),
        "no MaskSelect after fuse: {si:#?}"
    );
    let chains: Vec<_> = si
        .iter()
        .filter(|i| matches!(i, Instr::MulChain { .. }))
        .collect();
    assert_eq!(chains.len(), 1, "exactly one MulChain: {si:#?}");
    let Instr::MulChain {
        x,
        factors,
        mids,
        out,
    } = chains[0]
    else {
        unreachable!()
    };
    assert_eq!(factors.len(), 3, "{factors:?}");
    assert_eq!(mids.len(), 2);

    // factor 0: length-1, unmasked (beta)
    assert_eq!(factors[0].f.len, 1);
    assert_eq!(factors[0].mask, None);
    // factor 1: length-1 in Hoisted, masked with young
    assert_eq!(factors[1].f.len, 1);
    assert!(
        in_hoisted(cm.step_tape(), factors[1].f),
        "susc_young should be in Hoisted: {:?}",
        factors[1].f
    );
    let mid = factors[1].mask.expect("young mask");
    let want_mask = young_mask(cm, n_age);
    let got = &cm.step_tape().pools.masks[mid.0 as usize];
    assert_eq!(got.as_ref(), want_mask.as_slice(), "young mask");
    // factor 2: length-16 SUSC_OLD constant, unmasked
    assert_eq!(factors[2].mask, None);
    let want = susc_old_factor(cm, n_age);
    let vals = const_of(cm.step_tape(), factors[2].f).unwrap_or_else(|| {
        panic!("factor 2 not a constant: {:?}", factors[2].f);
    });
    assert_eq!(vals.len(), want.len());
    assert!(
        vals.iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "SUSC_OLD factor mismatch: got {vals:?} want {want:?}"
    );

    let foi = cm.step_layout().captures.get("foi").expect("foi capture").1;
    assert_eq!(mids[0], foi);

    let infection_i = cm
        .flows()
        .iter()
        .position(|f| &*f.name == "infection")
        .expect("infection");
    let rates: Vec<Slot> = si
        .iter()
        .filter_map(|i| match i {
            Instr::FlowAccum { rate, .. } => Some(*rate),
            _ => None,
        })
        .collect();
    assert_eq!(*out, rates[infection_i]);

    let matvec = si
        .iter()
        .find_map(|i| match i {
            Instr::MatVecT { out, .. } => Some(*out),
            _ => None,
        })
        .expect("MatVecT");
    assert_eq!(*x, matvec);
}

#[test]
fn p9_linear_has_mul_chain() {
    let m = p9(BetaShape::Linear, 16);
    let default = m.compile(&CompileOptions::default()).unwrap();
    assert_p9_mul_chain(&default, 16);

    let mut no_fuse = TapeOptions::default();
    no_fuse.fuse_mul_chains = false;
    let unfused = m.compile(&opts_with(no_fuse)).unwrap();
    let si = step_instrs(&unfused);
    assert_eq!(si.len(), 16, "{si:#?}");
    assert!(!si.iter().any(|i| matches!(i, Instr::MulChain { .. })));

    let smooth = p9(BetaShape::Smooth, 16)
        .compile(&CompileOptions::default())
        .unwrap();
    assert_eq!(step_instrs(&smooth).len(), 13);
}

#[test]
fn p9_save_prefix_matches_step() {
    let m = p9(BetaShape::Linear, 16);
    let plan = SavePlan::everything()
        .with("compartments", comp(None))
        .with("onset", flow_mass("onset"));

    // With slicing off, the Phase C save tape still has the step tape as its prefix.
    let mut no_slice = TapeOptions::default();
    no_slice.slice_save_tape = false;
    let sm = m
        .compile(&opts_with(no_slice))
        .unwrap()
        .plan_saves(&plan, &PlanOptions::default())
        .unwrap_or_else(|e| panic!("{e}"));
    let cm = sm.model();
    let step = cm.step_tape();
    let save = cm.save_tape().expect("save tape");
    let k = step.instrs.len();
    let step_fmt: Vec<String> = step.instrs.iter().map(|i| format!("{i:?}")).collect();
    let save_fmt: Vec<String> = save.tape.instrs[..k]
        .iter()
        .map(|i| format!("{i:?}"))
        .collect();
    assert_eq!(step_fmt, save_fmt);

    // Default compile (slice on): P9 compartments + onset needs one FlowAccum (4.3).
    let default = m
        .compile(&CompileOptions::default())
        .unwrap()
        .plan_saves(&plan, &PlanOptions::default())
        .unwrap_or_else(|e| panic!("{e}"));
    let save = default.model().save_tape().expect("save tape");
    assert_eq!(
        save.tape.instrs.len(),
        1,
        "default sliced save tape: {:#?}",
        save.tape.instrs
    );
}

#[test]
fn p7_has_no_mul_chain() {
    let c = ladder_cases()
        .into_iter()
        .find(|c| c.case == "P7")
        .expect("P7");
    let cm = c.model.compile(&CompileOptions::default()).unwrap();
    assert!(
        !step_instrs(&cm)
            .iter()
            .any(|i| matches!(i, Instr::MulChain { .. })),
        "P7 must keep the reference instruction stream: {:#?}",
        step_instrs(&cm)
    );
}

fn assert_mul_chains_ok(label: &str, tape: &Tape) {
    for (i, ins) in tape.instrs.iter().enumerate() {
        let Instr::MulChain { factors, .. } = ins else {
            continue;
        };
        assert!(
            tape.info.fast_ok[i],
            "{label}: MulChain at {i} fails layout invariant: {ins:?}"
        );
        assert!(
            factors.len() >= 2 || factors.iter().any(|f| f.mask.is_some()),
            "{label}: MulChain at {i} has too few factors: {ins:?}"
        );
    }
}

#[test]
fn corpus_mul_chains_satisfy_invariant() {
    for c in ladder_cases() {
        let sm = c
            .model
            .compile(&CompileOptions::default())
            .unwrap()
            .plan_saves(&c.plan, &PlanOptions::default())
            .unwrap();
        let cm = sm.model();
        assert_mul_chains_ok(c.case, cm.step_tape());
        if let Some(save) = cm.save_tape() {
            assert_mul_chains_ok(c.case, &save.tape);
        }
    }
    for (label, m) in [
        ("tb(false)", tb(false)),
        ("tb(true)", tb(true)),
        (
            "mixing",
            mixing_model(vec![1.0, 0.5, 0.2, 0.5, 1.0, 0.4, 0.2, 0.4, 1.0]),
        ),
    ] {
        let sm = m
            .compile(&CompileOptions::default())
            .unwrap()
            .plan_saves(&SavePlan::everything(), &PlanOptions::default())
            .unwrap();
        let cm = sm.model();
        assert_mul_chains_ok(label, cm.step_tape());
        if let Some(save) = cm.save_tape() {
            assert_mul_chains_ok(label, &save.tape);
        }
    }
}
