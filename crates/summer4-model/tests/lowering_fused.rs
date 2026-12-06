//! Card A4 (performance track, `docs/specs/perf-phase-a.md` section 8): the fused lowering.
//!
//! * P9 step tape: 4 `FlowAccum`, no `FlowMass`/`ScatterAdd`, one `MatVecT`, no identity `Gather`,
//!   18 instructions (27 under `TapeOptions::reference()`).
//! * A parameter-valued mixing matrix gets a `Transpose` on the run tape and a `MatVecT` on the
//!   step tape; its gradient matches finite differences.
//! * `FlowAccum` operands follow the flow kind (absolute transition, entry, exit).
//! * Each switch independently gives bitwise-equal `dy`.
mod common;

use common::grad::*;
use common::*;
use summer4_expr::foi::{FoiKind, ForceOfInfection, MixingMatrix, MixingNormalize};
use summer4_expr::{ExtraParams, NdArray, NodeRef, ParamPath, ParamValues, constant, foi, param};
use summer4_model::tape::Instr;
use summer4_model::{
    CompileOptions, CompiledModel, EntryFlow, ExitFlow, FlowModel, TapeOptions, TransitionFlow,
};
use summer4_parity::p9::{BetaShape, p9};
use summer4_solve::OdeSystem;

fn opts_with(tape: TapeOptions) -> CompileOptions {
    CompileOptions {
        tape,
        ..CompileOptions::default()
    }
}

fn count(instrs: &[Instr], f: impl Fn(&Instr) -> bool) -> usize {
    instrs.iter().filter(|i| f(i)).count()
}

fn step_instrs(cm: &CompiledModel) -> &[Instr] {
    &cm.step_tape().instrs
}

#[test]
fn p9_step_tape_is_fused() {
    let m = p9(BetaShape::Linear, 4);
    // Card C2: keep the Phase B instruction stream by turning only fuse_mul_chains off.
    let mut phase_b = TapeOptions::default();
    phase_b.fuse_mul_chains = false;
    let fused = m.compile(&opts_with(phase_b)).unwrap();
    let reference = m.compile(&opts_with(TapeOptions::reference())).unwrap();
    let si = step_instrs(&fused);
    assert_eq!(count(si, |i| matches!(i, Instr::FlowAccum { .. })), 4);
    assert_eq!(count(si, |i| matches!(i, Instr::FlowMass { .. })), 0);
    assert_eq!(count(si, |i| matches!(i, Instr::ScatterAdd { .. })), 0);
    assert_eq!(count(si, |i| matches!(i, Instr::MatVecT { .. })), 1);
    assert_eq!(count(si, |i| matches!(i, Instr::MatVec { .. })), 0);
    // The infection rate's identity gather is gone: only the reference keeps it.
    let gathers = |s: &[Instr]| count(s, |i| matches!(i, Instr::Gather { .. }));
    assert_eq!(gathers(si) + 1, gathers(step_instrs(&reference)));
    // Card B2's constant folding takes the step tape from 18 to 16; without it, Phase A's 18.
    assert_eq!(si.len(), 16, "{si:#?}");
    let mut no_fold = TapeOptions::default();
    no_fold.fold_constants = false;
    no_fold.fuse_mul_chains = false;
    let unfolded = m.compile(&opts_with(no_fold)).unwrap();
    assert_eq!(step_instrs(&unfolded).len(), 18);
    assert_eq!(step_instrs(&reference).len(), 27);
    // dy is zeroed first among the flow instructions.
    let zero = si
        .iter()
        .position(|i| matches!(i, Instr::Zero { .. }))
        .unwrap();
    let first_accum = si
        .iter()
        .position(|i| matches!(i, Instr::FlowAccum { .. }))
        .unwrap();
    assert!(zero < first_accum);
    // All-default compile (C2 on) has 13 step instructions.
    let all_default = m.compile(&CompileOptions::default()).unwrap();
    assert_eq!(
        step_instrs(&all_default).len(),
        13,
        "{:#?}",
        step_instrs(&all_default)
    );
}

/// A non-symmetric, non-normalised 3 x 3 contact matrix (row-major).
const K: [f64; 9] = [2.0, 0.5, 0.3, 0.4, 1.5, 0.6, 0.2, 0.7, 1.1];

fn mixing_flow_model(mixing: MixingMatrix) -> FlowModel {
    let (state, age, pm) = sir_age();
    let contact: NodeRef = constant(0.4).node().clone();
    let mut f = ForceOfInfection::new("infection", sel(&state, "I"), FoiKind::Frequency, contact);
    f.group_by = Some(age);
    f.mixing = Some(mixing);
    let mut m = FlowModel::new(pm);
    m.add_flow(TransitionFlow::new(
        "inf",
        sel(&state, "S"),
        sel(&state, "I"),
        foi(f).unwrap(),
    ))
    .unwrap();
    m.add_flow(TransitionFlow::new(
        "rec",
        sel(&state, "I"),
        sel(&state, "R"),
        0.1,
    ))
    .unwrap();
    m
}

fn param_mixing_model(norm: MixingNormalize) -> FlowModel {
    let (_, age, _) = sir_age();
    let node: NodeRef = summer4_expr::param("mixing").node().clone();
    mixing_flow_model(MixingMatrix::from_expr(age, node, norm, false))
}

fn compile_param(m: &FlowModel, tape: TapeOptions) -> CompiledModel {
    let mut opts = opts_with(tape);
    opts.param_shapes
        .insert(ParamPath::from_name("mixing"), vec![3, 3]);
    m.compile(&opts).unwrap_or_else(|e| panic!("{e}"))
}

fn flat_k(cm: &CompiledModel, k: &[f64]) -> Vec<f64> {
    let mut v: ParamValues = ParamValues::default();
    v.insert(
        ParamPath::from_name("mixing"),
        NdArray::new(&[3, 3], k.to_vec()).unwrap(),
    );
    cm.params().flatten(&v, ExtraParams::Error).unwrap()
}

#[test]
fn run_stage_mixing_matrix_uses_transpose_and_gradient_checks() {
    let m = param_mixing_model(MixingNormalize::None);
    let cm = compile_param(&m, TapeOptions::default());
    assert_eq!(
        count(step_instrs(&cm), |i| matches!(i, Instr::MatVecT { .. })),
        1
    );
    assert_eq!(
        count(&cm.run_tape().instrs, |i| matches!(
            i,
            Instr::Transpose { .. }
        )),
        1
    );
    let p = flat_k(&cm, &K);
    let y = Rng(0xA11CE).vec(9, 0.5, 2.0);
    let c = Case { cm, p, y, t: 3.7 };
    check_rhs_vjp(&c, "run-stage mixing, fused");
    check_run_vjp(&c, "run-stage mixing, fused");

    // Row-normalised matrices keep `MatVec`.
    let rows = compile_param(
        &param_mixing_model(MixingNormalize::Rows),
        TapeOptions::default(),
    );
    assert_eq!(
        count(step_instrs(&rows), |i| matches!(i, Instr::MatVecT { .. })),
        0
    );
    assert_eq!(
        count(step_instrs(&rows), |i| matches!(i, Instr::MatVec { .. })),
        1
    );
}

#[test]
fn static_mixing_matrix_uses_matvec_t() {
    let (_, age, _) = sir_age();
    let m = mixing_flow_model(
        MixingMatrix::from_array(
            age,
            NdArray::new(&[3, 3], K.to_vec()).unwrap(),
            MixingNormalize::None,
            false,
        )
        .unwrap(),
    );
    let cm = m.compile(&CompileOptions::default()).unwrap();
    assert_eq!(
        count(step_instrs(&cm), |i| matches!(i, Instr::MatVecT { .. })),
        1
    );
    assert_eq!(
        count(&cm.run_tape().instrs, |i| matches!(
            i,
            Instr::Transpose { .. }
        )),
        0
    );
}

/// `(gather, minus, plus, weight)` presence of every `FlowAccum`, in tape order.
fn accum_shapes(cm: &CompiledModel) -> Vec<(bool, bool, bool, bool)> {
    step_instrs(cm)
        .iter()
        .filter_map(|i| match i {
            Instr::FlowAccum {
                gather,
                minus,
                plus,
                weight,
                ..
            } => Some((
                gather.is_some(),
                minus.is_some(),
                plus.is_some(),
                weight.is_some(),
            )),
            _ => None,
        })
        .collect()
}

#[test]
fn flow_accum_operands_follow_flow_kind() {
    // Need ≥ 8 compartments so card A6 keeps `fuse_flows` on (tiny state spaces fall back to
    // the reference instruction stream). Two entries (plus only) and three exits (gather, minus).
    let (state, _, pm) = sir_age();
    let mut m = FlowModel::new(pm.clone());
    // Constant rates so edge weights stay all-ones and `weight` is elided.
    m.add_flow(EntryFlow::new("birth_s", sel(&state, "S"), 1.0))
        .unwrap();
    m.add_flow(EntryFlow::new("birth_i", sel(&state, "I"), 1.0))
        .unwrap();
    m.add_flow(ExitFlow::new("death_s", sel(&state, "S"), 0.1))
        .unwrap();
    m.add_flow(ExitFlow::new("death_i", sel(&state, "I"), 0.1))
        .unwrap();
    m.add_flow(ExitFlow::new("death_r", sel(&state, "R"), 0.1))
        .unwrap();
    let cm = m.compile(&CompileOptions::default()).unwrap();
    assert!(cm.n_states() >= 8);
    let mut shapes = accum_shapes(&cm);
    shapes.sort();
    // Entries carry a per-edge weight slot (the rate is broadcast); exits with unit weights omit it.
    let exit = (true, true, false, false);
    let entry = (false, false, true, true);
    assert_eq!(shapes, vec![entry, entry, exit, exit, exit]);

    // An absolute transition keeps its source and destination updates but gathers nothing.
    let mut abs = TransitionFlow::new("abs", sel(&state, "I"), sel(&state, "R"), param("a"));
    abs.absolute = true;
    let mut m = FlowModel::new(pm);
    m.add_flow(abs).unwrap();
    let cm = m.compile(&CompileOptions::default()).unwrap();
    let shapes = accum_shapes(&cm);
    assert_eq!(shapes.len(), 1);
    assert_eq!(shapes[0], (false, true, true, false));
}

fn dy_of(cm: &CompiledModel, p: &[f64], y: &[f64]) -> Vec<f64> {
    let prep = cm.prepare_with_y0(p, y).unwrap();
    let mut ws = prep.workspace();
    let mut dy = vec![0.0; cm.n_states()];
    prep.rhs(&mut ws, 1.3, y, &mut dy);
    dy
}

#[test]
fn each_switch_alone_gives_bitwise_equal_dy() {
    let y = Rng(0xA11CE).vec(9, 0.5, 2.0);
    let m = param_mixing_model(MixingNormalize::None);
    let refc = compile_param(&m, TapeOptions::reference());
    let p = flat_k(&refc, &K);
    let want = dy_of(&refc, &p, &y);
    let r = TapeOptions::reference();
    let variants = [
        ("fuse_flows", {
            let mut o = r;
            o.fuse_flows = true;
            o
        }),
        ("matvec_transpose", {
            let mut o = r;
            o.matvec_transpose = true;
            o
        }),
        ("elide_identity_gather", {
            let mut o = r;
            o.elide_identity_gather = true;
            o
        }),
        ("all", TapeOptions::default()),
    ];
    for (name, o) in variants {
        let cm = compile_param(&m, o);
        let got = dy_of(&cm, &p, &y);
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{name}: dy[{i}] {a} vs {b}");
        }
    }
}
