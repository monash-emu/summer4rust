//! Card D2 (spec perf-phase-d.md section 4.5): sliced save tape counts and exactness.
use summer4_model::tape::Instr;
use summer4_model::{
    CompileOptions, FlowModel, ModelError, PlanOptions, SavePlan, SavedModel, TapeOptions,
};
use summer4_parity::p9::{BetaShape, p9};
use summer4_parity::plans::{comp, flow_mass, ladder_cases};
use summer4_solve::OdeSystem;

/// xorshift64* generator (as in `tape_equiv.rs`).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let r = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (r >> 11) as f64 / (1u64 << 53) as f64
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }

    fn vec(&mut self, n: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..n).map(|_| self.uniform(lo, hi)).collect()
    }
}

fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn assert_same(label: &str, what: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}: {what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(same_bits(*x, *y), "{label}: {what}[{i}]: {x:e} vs {y:e}");
    }
}

fn opts_with(tape: TapeOptions) -> CompileOptions {
    CompileOptions {
        tape,
        ..CompileOptions::default()
    }
}

fn no_slice_opts() -> CompileOptions {
    let mut tape = TapeOptions::default();
    tape.slice_save_tape = false;
    opts_with(tape)
}

fn plan_compartments_onset() -> SavePlan {
    SavePlan::everything()
        .with("compartments", comp(None))
        .with("onset", flow_mass("onset"))
}

fn plan_onset_only() -> SavePlan {
    SavePlan::everything().with("onset", flow_mass("onset"))
}

fn prepare<'a>(sm: &'a SavedModel, p: &[f64], y0: &[f64]) -> summer4_model::Prepared<'a> {
    match sm.prepare(p, None) {
        Ok(prep) => prep,
        Err(ModelError::NoInitialPopulation) => sm.prepare(p, Some(y0)).unwrap(),
        Err(e) => panic!("prepare: {e}"),
    }
}

fn assert_one_onset_flow_accum(label: &str, sm: &SavedModel) {
    let save = sm.model().save_tape().expect("save tape");
    assert_eq!(
        save.tape.instrs.len(),
        1,
        "{label}: expected one save instr, got {:#?}",
        save.tape.instrs
    );
    let Instr::FlowAccum { mass, .. } = &save.tape.instrs[0] else {
        panic!("{label}: expected FlowAccum, got {:#?}", save.tape.instrs);
    };
    let onset = save
        .layout
        .requests
        .get("onset")
        .unwrap_or_else(|| panic!("{label}: no onset request"));
    assert_eq!(*mass, onset.slot, "{label}: FlowAccum mass is onset");
}

#[test]
fn p9_slice_counts() {
    let plan_co = plan_compartments_onset();
    let plan_o = plan_onset_only();

    for (label, model, plan) in [
        (
            "P9-linear 16 compartments+onset",
            p9(BetaShape::Linear, 16),
            &plan_co,
        ),
        (
            "P9-linear 16 onset only",
            p9(BetaShape::Linear, 16),
            &plan_o,
        ),
        (
            "P9-smooth 16 compartments+onset",
            p9(BetaShape::Smooth, 16),
            &plan_co,
        ),
    ] {
        let sm = model
            .compile(&CompileOptions::default())
            .unwrap()
            .plan_saves(plan, &PlanOptions::default())
            .unwrap();
        assert_one_onset_flow_accum(label, &sm);
    }

    // slice_save_tape = false: Phase C save tape; first 13 instructions format-equal the step tape.
    let sm = p9(BetaShape::Linear, 16)
        .compile(&no_slice_opts())
        .unwrap()
        .plan_saves(&plan_co, &PlanOptions::default())
        .unwrap();
    let cm = sm.model();
    let step = cm.step_tape();
    let save = cm.save_tape().expect("save tape");
    assert_eq!(step.instrs.len(), 13, "step tape length");
    let step_fmt: Vec<String> = step.instrs.iter().map(|i| format!("{i:?}")).collect();
    let save_fmt: Vec<String> = save.tape.instrs[..13]
        .iter()
        .map(|i| format!("{i:?}"))
        .collect();
    assert_eq!(step_fmt, save_fmt);

    // SavePlan::everything(): sliced has no Zero(dy), shorter than unsliced; print the count.
    let everything = SavePlan::everything();
    let sliced = p9(BetaShape::Linear, 16)
        .compile(&CompileOptions::default())
        .unwrap()
        .plan_saves(&everything, &PlanOptions::default())
        .unwrap();
    let unsliced = p9(BetaShape::Linear, 16)
        .compile(&no_slice_opts())
        .unwrap()
        .plan_saves(&everything, &PlanOptions::default())
        .unwrap();
    let st = sliced.model().save_tape().expect("save");
    let ut = unsliced.model().save_tape().expect("save");
    let dy = sliced.model().step_layout().dy;
    assert!(
        !st.tape
            .instrs
            .iter()
            .any(|i| matches!(i, Instr::Zero { out } if *out == dy)),
        "everything() sliced save must not keep Zero(dy): {:#?}",
        st.tape.instrs
    );
    assert!(
        st.tape.instrs.len() < ut.tape.instrs.len(),
        "sliced {} vs unsliced {}",
        st.tape.instrs.len(),
        ut.tape.instrs.len()
    );
    println!(
        "PERF save_instrs P9_linear_everything default {} phase_c {}",
        st.tape.instrs.len(),
        ut.tape.instrs.len()
    );
}

fn check_sliced_vs_full(label: &str, model: &FlowModel, plan: &SavePlan, rng: &mut Rng) {
    let sm_s = model
        .compile(&CompileOptions::default())
        .unwrap()
        .plan_saves(plan, &PlanOptions::default())
        .unwrap();
    let sm_f = model
        .compile(&no_slice_opts())
        .unwrap()
        .plan_saves(plan, &PlanOptions::default())
        .unwrap();
    let n = sm_s.model().n_states();
    let n_h = sm_s.model().n_h();
    let width = sm_s.layout().width;
    let p = rng.vec(sm_s.params().len(), 0.2, 0.8);
    let y0_fallback = rng.vec(n, 1.0, 100.0);
    let prep_s = prepare(&sm_s, &p, &y0_fallback);
    let prep_f = prepare(&sm_f, &p, &y0_fallback);
    let y_base = prep_s.y0().to_vec();
    let mut ws_s = prep_s.workspace();
    let mut ws_f = prep_f.workspace();

    for t in [0.0, 3.7, 14.0] {
        // Random positive y (spec 4.5); keep the model's scale when it has a y0.
        let y: Vec<f64> = if y_base.iter().any(|&v| v > 0.0) {
            y_base
                .iter()
                .map(|v| (v.abs() * (0.5 + rng.uniform(0.0, 1.0))).max(1e-6))
                .collect()
        } else {
            rng.vec(n, 0.2, 0.8)
        };
        let tag = format!("{label}/t={t}");
        let (mut s_s, mut s_f) = (vec![0.0; width], vec![0.0; width]);
        prep_s.save(&mut ws_s, t, &y, &mut s_s);
        prep_f.save(&mut ws_f, t, &y, &mut s_f);
        assert_same(&tag, "save", &s_s, &s_f);

        // Second save on the same workspace must match (dy garbage must not leak).
        let mut s_s2 = vec![0.0; width];
        prep_s.save(&mut ws_s, t, &y, &mut s_s2);
        assert_same(&tag, "save again", &s_s, &s_s2);

        let s_bar = rng.vec(width, -1.0, 1.0);
        let y_bar0 = rng.vec(n, -1.0, 1.0);
        let h_bar0 = rng.vec(n_h, -1.0, 1.0);
        let (mut yb_s, mut yb_f) = (y_bar0.clone(), y_bar0.clone());
        let (mut hb_s, mut hb_f) = (h_bar0.clone(), h_bar0.clone());
        prep_s.save_vjp(&mut ws_s, t, &y, &s_bar, &mut yb_s, &mut hb_s);
        prep_f.save_vjp(&mut ws_f, t, &y, &s_bar, &mut yb_f, &mut hb_f);
        assert_same(&tag, "save_vjp y_bar", &yb_s, &yb_f);
        assert_same(&tag, "save_vjp h_bar", &hb_s, &hb_f);

        // Second save_vjp on the same workspace, same starting cotangents.
        let (mut yb_s2, mut hb_s2) = (y_bar0.clone(), h_bar0.clone());
        prep_s.save_vjp(&mut ws_s, t, &y, &s_bar, &mut yb_s2, &mut hb_s2);
        assert_same(&tag, "save_vjp again y_bar", &yb_s, &yb_s2);
        assert_same(&tag, "save_vjp again h_bar", &hb_s, &hb_s2);
    }
}

#[test]
fn sliced_save_matches_full() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for c in ladder_cases() {
        check_sliced_vs_full(c.case, &c.model, &c.plan, &mut rng);
    }
    let plan_all = SavePlan::everything();
    let plan_co = plan_compartments_onset();
    for (label, model, plan) in [
        (
            "p9_linear_4_everything",
            p9(BetaShape::Linear, 4),
            &plan_all,
        ),
        ("p9_linear_4_co", p9(BetaShape::Linear, 4), &plan_co),
        (
            "p9_linear_8_everything",
            p9(BetaShape::Linear, 8),
            &plan_all,
        ),
        ("p9_linear_8_co", p9(BetaShape::Linear, 8), &plan_co),
        (
            "p9_smooth_4_everything",
            p9(BetaShape::Smooth, 4),
            &plan_all,
        ),
        ("p9_smooth_4_co", p9(BetaShape::Smooth, 4), &plan_co),
    ] {
        check_sliced_vs_full(label, &model, plan, &mut rng);
    }
}

#[test]
fn sliced_save_is_fast_ok() {
    let cases: Vec<(&str, FlowModel, SavePlan)> = ladder_cases()
        .into_iter()
        .map(|c| (c.case, c.model, c.plan))
        .chain([
            (
                "p9_linear_4_everything",
                p9(BetaShape::Linear, 4),
                SavePlan::everything(),
            ),
            (
                "p9_linear_4_co",
                p9(BetaShape::Linear, 4),
                plan_compartments_onset(),
            ),
            (
                "p9_linear_8_everything",
                p9(BetaShape::Linear, 8),
                SavePlan::everything(),
            ),
            (
                "p9_linear_8_co",
                p9(BetaShape::Linear, 8),
                plan_compartments_onset(),
            ),
            (
                "p9_smooth_4_everything",
                p9(BetaShape::Smooth, 4),
                SavePlan::everything(),
            ),
            (
                "p9_smooth_4_co",
                p9(BetaShape::Smooth, 4),
                plan_compartments_onset(),
            ),
        ])
        .collect();
    for (label, model, plan) in cases {
        let sm = model
            .compile(&CompileOptions::default())
            .unwrap()
            .plan_saves(&plan, &PlanOptions::default())
            .unwrap();
        let save = sm.model().save_tape().expect("save tape");
        assert_eq!(
            save.tape.slow_instrs(),
            Vec::<usize>::new(),
            "{label}: slow instructions on sliced save tape"
        );
    }
}
