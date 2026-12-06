//! Card A1b (performance track, `docs/specs/perf-phase-a.md` section 10.2): the equivalence
//! harness every fast kernel and lowering rewrite of Phase A is judged by.
//!
//! Phase A is exact: the fast interpreter and the fused lowering compute the same operations in
//! the same order as the reference, so every comparison here is bitwise (NaN equals NaN). For each
//! model of the corpus (every ladder case with its full save plan, `tb` with and without the
//! adjustment, a mixing model, and P9 at 4 and 8 age bands) the test checks
//!
//! 1. **Invariant:** `slow_instrs()` is empty on the run, step and save tapes of the default
//!    compile (no instruction falls back to the reference arm).
//! 2. **Kernels:** each of those tapes, cloned with `fast_kernels` flipped, agrees on every
//!    workspace element (forward `f64`, forward `Dual64` with a random tangent) and on every
//!    active slot after a reverse sweep seeded on every active non-input slot. This is the public
//!    API twin of the crate's `testkit::assert_fast_matches_reference`, which integration tests
//!    cannot reach.
//! 3. **Lowering:** the default and the `TapeOptions::reference()` compiles give equal `y0`, `H`,
//!    `rhs`, `rhs_vjp`, `run_vjp`, `save` and `save_vjp`. On the default compile, `rhs` then
//!    `rhs_vjp_after_rhs` matches `rhs_vjp` bitwise, and a second `rhs_vjp_after_rhs` on the
//!    same workspace matches again.
//!
//! The corpus needs no `parity/refs`, so it always runs.
use summer4_expr::scalar::Dual64;
use summer4_model::tape::{InputKind, Slot, Tape};
use summer4_model::{
    CompileOptions, FlowModel, ModelError, PlanOptions, SavePlan, SavedModel, TapeOptions,
};
use summer4_parity::models::{mixing_model, tb};
use summer4_parity::p9::{BetaShape, p9};
use summer4_parity::plans::ladder_cases;
use summer4_solve::{OdeSystem, OdeVjp};

/// xorshift64* generator.
struct Rng(u64);

impl Rng {
    /// Uniform in `[0, 1)`.
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let r = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (r >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in `[lo, hi)`.
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }

    fn vec(&mut self, n: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..n).map(|_| self.uniform(lo, hi)).collect()
    }
}

/// Bitwise equality, with every NaN equal to every NaN.
fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn assert_same(label: &str, what: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}: {what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(same_bits(*x, *y), "{label}: {what}[{i}]: {x:e} vs {y:e}");
    }
}

/// The values of every input region of `tape`: `p` for parameters, `t`, `y` and `h` for the step
/// and save tapes' time, state and hoisted regions.
fn inputs_for(tape: &Tape, p: &[f64], t: f64, y: &[f64], h: &[f64]) -> Vec<(Slot, Vec<f64>)> {
    tape.layout
        .inputs
        .iter()
        .map(|(kind, slot)| {
            let v: Vec<f64> = match kind {
                InputKind::Params => p.to_vec(),
                InputKind::Time => vec![t],
                InputKind::State | InputKind::Accumulator => y.to_vec(),
                InputKind::Hoisted => h.to_vec(),
                _ => unimplemented!("unknown input kind"),
            };
            assert_eq!(v.len(), slot.n(), "input {kind:?}: length");
            (*slot, v)
        })
        .collect()
}

/// Run `tape` with `fast_kernels` on and off from the same inputs and assert exact equality of
/// every workspace element (forward, `f64` and `Dual64` with a random tangent), then seed a random
/// adjoint on every active non-input slot and assert exact equality of the adjoint on every active
/// slot after `reverse`.
fn assert_fast_matches_reference(
    label: &str,
    tape: &Tape,
    ins: &[(Slot, Vec<f64>)],
    rng: &mut Rng,
) {
    let mut fast = tape.clone();
    fast.fast_kernels = true;
    let mut refr = tape.clone();
    refr.fast_kernels = false;
    let is_input = |e: usize| {
        tape.layout
            .inputs
            .iter()
            .any(|(_, s)| s.range().contains(&e))
    };

    // f64 forward.
    let mut wf = fast.new_ws::<f64>();
    let mut wr = refr.new_ws::<f64>();
    for (slot, v) in ins {
        for (i, x) in v.iter().enumerate() {
            wf[slot.at(i)] = *x;
            wr[slot.at(i)] = *x;
        }
    }
    fast.forward(&mut wf);
    refr.forward(&mut wr);
    assert_same(label, "f64 workspace", &wf, &wr);

    // Dual forward with a random tangent.
    let mut df = fast.new_ws::<Dual64>();
    let mut dr = refr.new_ws::<Dual64>();
    for (slot, v) in ins {
        for (i, x) in v.iter().enumerate() {
            let u = rng.uniform(-1.0, 1.0);
            df[slot.at(i)] = Dual64::new(*x, u);
            dr[slot.at(i)] = Dual64::new(*x, u);
        }
    }
    fast.forward(&mut df);
    refr.forward(&mut dr);
    for (e, (a, b)) in df.iter().zip(&dr).enumerate() {
        assert!(
            same_bits(a.re, b.re) && same_bits(a.eps, b.eps),
            "{label}: dual ws[{e}] fast ({:e}, {:e}) ref ({:e}, {:e})",
            a.re,
            a.eps,
            b.re,
            b.eps
        );
    }

    // Reverse with a random adjoint on every active non-input slot.
    let mut af = vec![0.0; wf.len()];
    let mut ar = vec![0.0; wf.len()];
    for e in 0..wf.len() {
        if tape.info.slot_active[e] && !is_input(e) {
            let v = rng.uniform(-1.0, 1.0);
            af[e] = v;
            ar[e] = v;
        }
    }
    fast.reverse(&wf, &mut af);
    refr.reverse(&wr, &mut ar);
    for e in 0..wf.len() {
        if tape.info.slot_active[e] {
            assert!(
                same_bits(af[e], ar[e]),
                "{label}: adj[{e}] fast {:e} ref {:e}",
                af[e],
                ar[e]
            );
        }
    }
}

/// The model compiled with default and reference tape options, each planned for `plan`.
fn both(model: &FlowModel, plan: &SavePlan) -> (SavedModel, SavedModel) {
    let build = |opts: &CompileOptions| {
        model
            .compile(opts)
            .unwrap()
            .plan_saves(plan, &PlanOptions::default())
            .unwrap()
    };
    let fast = build(&CompileOptions::default());
    let refr = build(&CompileOptions {
        tape: TapeOptions::reference(),
        ..CompileOptions::default()
    });
    (fast, refr)
}

/// Prepare with the model's own initial population, or (P3, which has none) a drawn `y0`.
fn prepare<'a>(sm: &'a SavedModel, p: &[f64], y0: &[f64]) -> summer4_model::Prepared<'a> {
    match sm.prepare(p, None) {
        Ok(prep) => prep,
        Err(ModelError::NoInitialPopulation) => sm.prepare(p, Some(y0)).unwrap(),
        Err(e) => panic!("prepare: {e}"),
    }
}

fn check_model(label: &str, model: &FlowModel, plan: &SavePlan) {
    let (sm_f, sm_r) = both(model, plan);
    let cm_f = sm_f.model();
    let n = cm_f.n_states();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let p = rng.vec(cm_f.params().len(), 0.2, 0.8);
    assert_eq!(p.len(), sm_r.model().params().len(), "{label}: params");
    let y0_fallback = rng.vec(n, 1.0, 100.0);
    let prep_f = prepare(&sm_f, &p, &y0_fallback);
    let prep_r = prepare(&sm_r, &p, &y0_fallback);

    // 1. Invariant: nothing falls back to the reference arm.
    let save_f = cm_f.save_tape().expect("plan_saves builds a save tape");
    for (name, tape) in [
        ("run", cm_f.run_tape()),
        ("step", cm_f.step_tape()),
        ("save", &save_f.tape),
    ] {
        assert!(
            tape.fast_kernels,
            "{label}: {name} tape of the default compile is not fast"
        );
        assert_eq!(
            tape.slow_instrs(),
            Vec::<usize>::new(),
            "{label}: {name} tape has slow instructions"
        );
    }
    assert!(
        !sm_r.model().run_tape().fast_kernels && !sm_r.model().step_tape().fast_kernels,
        "{label}: the reference compile is not reference"
    );

    // 2. Kernels, on the run, step and save tapes.
    for draw in 0..3 {
        let p_draw = rng.vec(p.len(), 0.2, 0.8);
        let ins = inputs_for(cm_f.run_tape(), &p_draw, 0.0, &[], &[]);
        assert_fast_matches_reference(
            &format!("{label}/run/{draw}"),
            cm_f.run_tape(),
            &ins,
            &mut rng,
        );
    }
    let y_base = prep_f.y0().to_vec();
    for t in [0.0, 3.7, 14.0] {
        let y: Vec<f64> = y_base
            .iter()
            .map(|v| v * (1.0 + 0.1 * rng.uniform(-1.0, 1.0)))
            .collect();
        for (name, tape) in [("step", cm_f.step_tape()), ("save", &save_f.tape)] {
            let ins = inputs_for(tape, &p, t, &y, prep_f.h());
            assert_fast_matches_reference(&format!("{label}/{name}/t={t}"), tape, &ins, &mut rng);
        }
    }

    // 3. Lowering: default against reference compile.
    assert_same(label, "y0", prep_f.y0(), prep_r.y0());
    assert_same(label, "H", prep_f.h(), prep_r.h());
    assert_same(label, "closed", prep_f.closed(), prep_r.closed());
    let n_h = prep_f.h().len();
    let width = sm_f.layout().width;
    let mut ws_f = prep_f.workspace();
    let mut ws_r = prep_r.workspace();
    for t in [0.0, 3.7, 14.0] {
        let y: Vec<f64> = y_base
            .iter()
            .map(|v| v * (1.0 + 0.1 * rng.uniform(-1.0, 1.0)))
            .collect();
        let tag = format!("{label}/t={t}");

        let (mut dy_f, mut dy_r) = (vec![0.0; n], vec![0.0; n]);
        prep_f.rhs(&mut ws_f, t, &y, &mut dy_f);
        prep_r.rhs(&mut ws_r, t, &y, &mut dy_r);
        assert_same(&tag, "rhs", &dy_f, &dy_r);

        let v = rng.vec(n, -1.0, 1.0);
        let (mut yb_f, mut yb_r) = (vec![0.0; n], vec![0.0; n]);
        let (mut pb_f, mut pb_r) = (vec![0.0; n_h], vec![0.0; n_h]);
        prep_f.rhs_vjp(&mut ws_f, t, &y, &v, &mut yb_f, &mut pb_f);
        prep_r.rhs_vjp(&mut ws_r, t, &y, &v, &mut yb_r, &mut pb_r);
        assert_same(&tag, "rhs_vjp y_bar", &yb_f, &yb_r);
        assert_same(&tag, "rhs_vjp h_bar", &pb_f, &pb_r);

        // Default compile: rhs then rhs_vjp_after_rhs equals rhs_vjp; a second after_rhs
        // on the same workspace matches again (reverse leaves forward values intact).
        let mut ws_a = prep_f.workspace();
        let mut ws_b = prep_f.workspace();
        let mut dy_a = vec![0.0; n];
        prep_f.rhs(&mut ws_a, t, &y, &mut dy_a);
        let (mut yb_a, mut yb_b) = (vec![0.0; n], vec![0.0; n]);
        let (mut pb_a, mut pb_b) = (vec![0.0; n_h], vec![0.0; n_h]);
        prep_f.rhs_vjp_after_rhs(&mut ws_a, t, &y, &v, &mut yb_a, &mut pb_a);
        prep_f.rhs_vjp(&mut ws_b, t, &y, &v, &mut yb_b, &mut pb_b);
        assert_same(&tag, "rhs_vjp_after_rhs y_bar", &yb_a, &yb_b);
        assert_same(&tag, "rhs_vjp_after_rhs h_bar", &pb_a, &pb_b);
        let (mut yb_a2, mut pb_a2) = (vec![0.0; n], vec![0.0; n_h]);
        prep_f.rhs_vjp_after_rhs(&mut ws_a, t, &y, &v, &mut yb_a2, &mut pb_a2);
        assert_same(&tag, "rhs_vjp_after_rhs again y_bar", &yb_a2, &yb_b);
        assert_same(&tag, "rhs_vjp_after_rhs again h_bar", &pb_a2, &pb_b);

        let (mut s_f, mut s_r) = (vec![0.0; width], vec![0.0; width]);
        prep_f.save(&mut ws_f, t, &y, &mut s_f);
        prep_r.save(&mut ws_r, t, &y, &mut s_r);
        assert_same(&tag, "save", &s_f, &s_r);

        let s_bar = rng.vec(width, -1.0, 1.0);
        let (mut yb_f, mut yb_r) = (vec![0.0; n], vec![0.0; n]);
        let (mut hb_f, mut hb_r) = (vec![0.0; n_h], vec![0.0; n_h]);
        prep_f.save_vjp(&mut ws_f, t, &y, &s_bar, &mut yb_f, &mut hb_f);
        prep_r.save_vjp(&mut ws_r, t, &y, &s_bar, &mut yb_r, &mut hb_r);
        assert_same(&tag, "save_vjp y_bar", &yb_f, &yb_r);
        assert_same(&tag, "save_vjp h_bar", &hb_f, &hb_r);

        // The parameter gradient through the run tape, from the H cotangent of the step and save
        // tapes (and a drawn y0 cotangent).
        let h_bar: Vec<f64> = pb_f.iter().zip(&hb_f).map(|(a, b)| a + b).collect();
        let y0_bar = rng.vec(n, -1.0, 1.0);
        let gp_f = prep_f.run_vjp(&h_bar, &y0_bar);
        let gp_r = prep_r.run_vjp(&h_bar, &y0_bar);
        assert_same(&tag, "run_vjp p_bar", &gp_f, &gp_r);
    }
}

// ---- the corpus --------------------------------------------------------------------------------

fn ladder(case: &str) {
    let c = ladder_cases()
        .into_iter()
        .find(|c| c.case == case)
        .unwrap_or_else(|| panic!("no ladder case {case}"));
    check_model(case, &c.model, &c.plan);
}

macro_rules! ladder_test {
    ($name:ident, $case:literal) => {
        #[test]
        fn $name() {
            ladder($case);
        }
    };
}

ladder_test!(ladder_p1, "P1");
ladder_test!(ladder_p2, "P2");
ladder_test!(ladder_p3, "P3");
ladder_test!(ladder_p5a, "P5a");
ladder_test!(ladder_p5b, "P5b");
ladder_test!(ladder_p5b_adjust, "P5b_adjust");
ladder_test!(ladder_p6_proportionate, "P6_proportionate");
ladder_test!(ladder_p6_assortative, "P6_assortative");
ladder_test!(ladder_p7, "P7");
ladder_test!(ladder_p9_linear, "P9_linear");
ladder_test!(ladder_p9_smooth, "P9_smooth");

#[test]
fn tb_plain() {
    check_model("tb(false)", &tb(false), &SavePlan::everything());
}

#[test]
fn tb_adjusted() {
    check_model("tb(true)", &tb(true), &SavePlan::everything());
}

#[test]
fn mixing_reciprocal() {
    // A symmetric (so reciprocal, at equal group sizes) 3x3 contact matrix.
    let m = vec![1.0, 0.5, 0.2, 0.5, 1.0, 0.4, 0.2, 0.4, 1.0];
    check_model("mixing", &mixing_model(m), &SavePlan::everything());
}

#[test]
fn p9_four_age_bands() {
    check_model(
        "p9(linear, 4)",
        &p9(BetaShape::Linear, 4),
        &SavePlan::everything(),
    );
}

#[test]
fn p9_eight_age_bands() {
    check_model(
        "p9(linear, 8)",
        &p9(BetaShape::Linear, 8),
        &SavePlan::everything(),
    );
}

#[test]
fn p9_default_tapes_have_phase_c() {
    use summer4_model::tape::Instr;
    for n_age in [4, 8] {
        let cm = p9(BetaShape::Linear, n_age)
            .compile(&CompileOptions::default())
            .unwrap();
        let n = cm
            .step_tape()
            .instrs
            .iter()
            .filter(|i| matches!(i, Instr::MulChain { .. }))
            .count();
        assert_eq!(
            n,
            1,
            "p9(linear, {n_age}): expected one MulChain, got {n}: {:#?}",
            cm.step_tape().instrs
        );
    }
}

/// `rhs_vjp_after_rhs` requires the workspace to hold the forward at the same `(t, y)`.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "rhs_vjp_after_rhs: t mismatch")]
fn rhs_vjp_after_rhs_rejects_wrong_t() {
    let c = ladder_cases()
        .into_iter()
        .find(|c| c.case == "P7")
        .expect("P7");
    let sm = c
        .model
        .compile(&CompileOptions::default())
        .unwrap()
        .plan_saves(&c.plan, &PlanOptions::default())
        .unwrap();
    let p = vec![0.5; sm.params().len()];
    let prep = sm.prepare(&p, None).unwrap();
    let n = prep.y0().len();
    let y = prep.y0().to_vec();
    let v = vec![1.0; n];
    let mut ws = prep.workspace();
    let mut dy = vec![0.0; n];
    prep.rhs(&mut ws, 1.0, &y, &mut dy);
    let mut y_bar = vec![0.0; n];
    let mut p_bar = vec![0.0; prep.h().len()];
    prep.rhs_vjp_after_rhs(&mut ws, 2.0, &y, &v, &mut y_bar, &mut p_bar);
}
