//! Card X1 (spec `docs/specs/cumulative-outputs.md` section 6.2): hidden accumulator states for
//! `Quantity::FlowCumulative`.
mod common;

use std::sync::Arc;

use common::grad::*;
use common::*;
use indexmap::IndexMap;
use summer4_expr::post::Quantity;
use summer4_expr::{Expr, ExtraParams, NdArray, ParamPath, ParamValues, Step, constant, param};
use summer4_model::tape::Instr;
use summer4_model::{
    CompileOptions, CompiledModel, End, EntryFlow, ExitFlow, FlowModel, Jumps, ModelError,
    PlanOptions, RawResult, RunSpec, SavePlan, SavedModel, SolverChoice, TapeOptions,
};
use summer4_parity::p9::{BetaShape, age_traits, groups, p9};
use summer4_parity::plans::{comp, flow_mass};
use summer4_solve::OdeSystem;
use summer4_taxonomy::{EdgeSelector, PropertyMap};

/// `dy/dt = rate(t) - k y` with one compartment (as `tests/jumps.rs`).
fn decay_model(rate: Expr<Step>) -> CompiledModel {
    let state = prop("state", &["Y"]);
    let mut m = FlowModel::new(PropertyMap::from_property(&state));
    m.add_flow(EntryFlow::new("in", sel(&state, "Y"), rate))
        .unwrap();
    m.add_flow(ExitFlow::new("out", sel(&state, "Y"), param("k")))
        .unwrap();
    m.compile(&CompileOptions::default()).unwrap()
}

fn cum(flow: &str) -> Quantity {
    Quantity::FlowCumulative {
        flows: [Arc::<str>::from(flow)].into_iter().collect(),
        where_: None,
        group_by: None,
        total: false,
    }
}

fn days(n: usize) -> Vec<f64> {
    (0..=n).map(|d| d as f64).collect()
}

fn tol(rtol: f64, atol: f64) -> SolverChoice {
    SolverChoice::Default {
        rtol: Some(rtol),
        atol: Some(atol),
    }
}

fn spec(t1: f64, dt: f64, solver: SolverChoice, jumps: Jumps) -> RunSpec {
    RunSpec {
        t0: 0.0,
        end: End::T1(t1),
        dt,
        solver,
        max_steps: None,
        jumps,
    }
}

fn run_decay(
    rate: Expr<Step>,
    y0: f64,
    plan: SavePlan,
    solver: SolverChoice,
) -> (SavedModel, RawResult) {
    let sm = decay_model(rate)
        .plan_saves(&plan, &PlanOptions::default())
        .unwrap();
    let p = sm
        .params()
        .flatten(&values(&[("k", 0.5)]), ExtraParams::Ignore)
        .unwrap();
    let prep = sm.prepare(&p, Some(&[y0])).unwrap();
    let raw = sm
        .run(&prep, &spec(20.0, 0.1, solver, Jumps::Auto))
        .unwrap();
    (sm, raw)
}

#[test]
fn constant_flow_integral_is_exact() {
    let plan = SavePlan::everything()
        .with("cin", cum("in"))
        .with("comp", comp(None))
        .grid(&days(20));
    let (_, raw) = run_decay(constant(2.0).up::<Step>(), 0.0, plan, tol(1e-6, 1e-9));
    let c = &raw.saves["cin"];
    for (i, &t) in c.ts.iter().enumerate() {
        let got = c.row(i)[0];
        assert!(
            (got - 2.0 * t).abs() <= 1e-12 * (1.0 + 2.0 * t),
            "t={t}: {got}"
        );
    }
}

#[test]
fn exponential_flow_integral() {
    let plan = SavePlan::everything()
        .with("cout", cum("out"))
        .with("out", flow_mass("out"))
        .grid(&days(20));
    for (label, solver, check) in [
        (
            "default",
            tol(1e-6, 1e-9),
            (|err: f64, truth: f64| err <= 10.0 * (1e-9 + 1e-6 * truth.abs()))
                as fn(f64, f64) -> bool,
        ),
        ("tight", tol(1e-12, 1e-14), |err, _| err <= 1e-10),
    ] {
        let (_, raw) = run_decay(constant(0.0).up::<Step>(), 1.0, plan.clone(), solver);
        let c = &raw.saves["cout"];
        for (i, &t) in c.ts.iter().enumerate() {
            let truth = 1.0 - (-0.5 * t).exp();
            let err = (c.row(i)[0] - truth).abs();
            assert!(check(err, truth), "{label}: t={t}: err {err:e}");
        }
        if label == "default" {
            let o = &raw.saves["out"];
            let trap: f64 = (0..20).map(|i| 0.5 * (o.row(i)[0] + o.row(i + 1)[0])).sum();
            let truth = 1.0 - (-10.0f64).exp();
            let trap_err = (trap - truth).abs();
            let exact_err = (c.row(20)[0] - truth).abs();
            println!("trapezoid err at t=20: {trap_err:e}; exact err: {exact_err:e}");
            assert!(
                trap_err >= 100.0 * exact_err,
                "{trap_err:e} vs {exact_err:e}"
            );
        }
    }
}

// ---- P9 ---------------------------------------------------------------------------------------

fn p9_values() -> ParamValues {
    let mut v: Vec<(String, f64)> = vec![
        ("beta0".into(), 0.5),
        ("susc_young".into(), 1.1),
        ("rw_sigma".into(), 0.1),
    ];
    for k in 1..16 {
        v.push((format!("rw_z_{k:02}"), 0.5 * (0.7 * k as f64).sin()));
    }
    v.into_iter()
        .map(|(k, x)| (ParamPath::from_name(&k), NdArray::scalar(x)))
        .collect()
}

fn dest_group(n_age: usize, g: usize) -> EdgeSelector {
    let traits = age_traits(n_age);
    let tr: Vec<&str> = traits.iter().map(String::as_str).collect();
    let age = prop("age", &tr);
    let bands = groups(n_age)[g].1.clone();
    EdgeSelector::Dest(age.isin(&bands).unwrap())
}

fn total_over(where_: Option<EdgeSelector>) -> Quantity {
    Quantity::FlowCumulative {
        flows: [Arc::<str>::from("onset")].into_iter().collect(),
        where_,
        group_by: None,
        total: true,
    }
}

fn three_totals(n_age: usize) -> SavePlan {
    (0..3).fold(SavePlan::everything(), |p, g| {
        p.with(&format!("tot{g}"), total_over(Some(dest_group(n_age, g))))
    })
}

fn base_plan() -> SavePlan {
    SavePlan::everything()
        .with("compartments", comp(None))
        .with("onset", flow_mass("onset"))
        .grid(&days(210))
}

fn p9_sm(n_age: usize, opts: &CompileOptions, plan: &SavePlan) -> SavedModel {
    p9(BetaShape::Linear, n_age)
        .compile(opts)
        .unwrap()
        .plan_saves(plan, &PlanOptions::default())
        .unwrap()
}

fn p9_spec(jumps: Jumps) -> RunSpec {
    spec(210.0, 1.0, tol(1e-6, 1e-9), jumps)
}

fn p9_params(sm: &SavedModel) -> Vec<f64> {
    sm.params()
        .flatten(&p9_values(), ExtraParams::Ignore)
        .unwrap()
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn n_segment_sums(cm: &CompiledModel) -> usize {
    cm.step_tape()
        .instrs
        .iter()
        .filter(|i| matches!(i, Instr::SegmentSum { .. }))
        .count()
}

#[test]
fn step_sequence_unchanged() {
    let opts = CompileOptions::default();
    let base = base_plan();
    let mut plus = base.clone();
    for g in 0..3 {
        plus = plus.with(&format!("tot{g}"), total_over(Some(dest_group(4, g))));
    }
    let (sm0, sm1) = (p9_sm(4, &opts, &base), p9_sm(4, &opts, &plus));
    for jumps in [Jumps::Auto, Jumps::Off] {
        let r0 = sm0
            .run(
                &sm0.prepare(&p9_params(&sm0), None).unwrap(),
                &p9_spec(jumps),
            )
            .unwrap();
        let r1 = sm1
            .run(
                &sm1.prepare(&p9_params(&sm1), None).unwrap(),
                &p9_spec(jumps),
            )
            .unwrap();
        assert_eq!(r0.stats.accepted, r1.stats.accepted);
        assert_eq!(r0.stats.rejected, r1.stats.rejected);
        assert_eq!(r0.stats.rhs_evals, r1.stats.rhs_evals);
        assert_eq!(r0.stats.jumps, r1.stats.jumps);
        assert!(same_bits(
            &r0.saves["compartments"].values,
            &r1.saves["compartments"].values
        ));
        assert_eq!(
            r0.max_err_norm.to_bits(),
            r1.max_err_norm.to_bits(),
            "max_err_norm"
        );
    }
}

#[test]
fn p9_accumulator_layout() {
    let opts = CompileOptions::default();
    let base = base_plan();
    let plan = three_totals(16);
    let sm0 = p9_sm(16, &opts, &base);
    let sm = p9_sm(16, &opts, &plan);
    let cm = sm.model();
    assert_eq!(sm0.model().n_acc(), 0);
    assert_eq!(cm.n_acc(), 3);
    let with = p9_sm(16, &opts, &base.clone().with("t", total_over(None)));
    // The plan with the three totals and the base plan differ by exactly one instruction.
    let both = {
        let mut p = base.clone();
        for g in 0..3 {
            p = p.with(&format!("tot{g}"), total_over(Some(dest_group(16, g))));
        }
        p9_sm(16, &opts, &p)
    };
    assert_eq!(
        both.model().step_tape().instrs.len(),
        sm0.model().step_tape().instrs.len() + 1
    );
    assert_eq!(with.model().n_acc(), 1);
    let last = both.model().step_tape().instrs.last().unwrap();
    let Instr::SegmentSum { x, out, .. } = last else {
        panic!("last step instruction is not a SegmentSum: {last:?}");
    };
    assert_eq!(*x, both.model().flow_mass_slot("onset").unwrap());
    assert_eq!(out.n(), 3);

    let n = cm.n_states();
    let prep = sm.prepare(&p9_params(&sm), None).unwrap();
    assert_eq!(prep.dim(), n + 3);
    assert_eq!(prep.error_dim(), n);
    assert_eq!(prep.solve_y0().len(), n + 3);
    let raw = sm.run(&prep, &p9_spec(Jumps::Auto)).unwrap();
    assert_eq!(raw.y_final.len(), n);

    // Only accumulator requests: the sliced save tape is empty.
    assert_eq!(cm.save_tape().unwrap().tape.instrs.len(), 0);
    // Unsliced: its first `n_step` instructions are the step tape's.
    let mut tape = TapeOptions::default();
    tape.slice_save_tape = false;
    let un = p9_sm(
        16,
        &CompileOptions {
            tape,
            ..CompileOptions::default()
        },
        &plan,
    );
    let step: Vec<String> = un
        .model()
        .step_tape()
        .instrs
        .iter()
        .map(|i| format!("{i:?}"))
        .collect();
    let save: Vec<String> = un
        .model()
        .save_tape()
        .unwrap()
        .tape
        .instrs
        .iter()
        .map(|i| format!("{i:?}"))
        .collect();
    assert_eq!(step[..], save[..step.len()]);
}

#[test]
fn merge_rules() {
    let opts = CompileOptions::default();
    let base = SavePlan::everything().with("compartments", comp(None));
    let sm0 = p9_sm(16, &opts, &base);
    let disjoint = p9_sm(16, &opts, &three_totals(16));
    assert_eq!(disjoint.model().n_acc(), 3);
    // Exactly one accumulator block: one block slot, spanning all three accumulators.
    let acc = disjoint.model().step_layout().acc.as_ref().unwrap();
    assert_eq!(acc.blocks.len(), 1);
    assert_eq!(acc.blocks[0].1, 0);
    assert_eq!(acc.blocks[0].0.n(), 3);
    assert_eq!(
        n_segment_sums(disjoint.model()),
        n_segment_sums(sm0.model()) + 1
    );
    let overlap = base
        .clone()
        .with("young", total_over(Some(dest_group(16, 0))))
        .with("all", cum("onset"));
    let sm = p9_sm(16, &opts, &overlap);
    assert_eq!(sm.model().n_acc(), 1 + 16);
    assert_eq!(
        sm.model().step_layout().acc.as_ref().unwrap().blocks.len(),
        2
    );
    assert_eq!(n_segment_sums(sm.model()), n_segment_sums(sm0.model()) + 2);
}

#[test]
fn fold_matches_unfolded() {
    let w = dest_group(4, 1);
    let plan = SavePlan::everything()
        .with("fold", total_over(Some(w.clone())))
        .with(
            "edges",
            Quantity::FlowCumulative {
                flows: [Arc::<str>::from("onset")].into_iter().collect(),
                where_: Some(w),
                group_by: None,
                total: false,
            },
        )
        .grid(&days(210));
    let sm = p9_sm(4, &CompileOptions::default(), &plan);
    let raw = sm
        .run(
            &sm.prepare(&p9_params(&sm), None).unwrap(),
            &p9_spec(Jumps::Auto),
        )
        .unwrap();
    let (f, e) = (&raw.saves["fold"], &raw.saves["edges"]);
    for i in 0..f.ts.len() {
        let want: f64 = e.row(i).iter().sum();
        let got = f.row(i)[0];
        assert!(
            (got - want).abs() <= 1e-12 * want.abs().max(1e-300),
            "row {i}: {got} vs {want}"
        );
    }
}

#[test]
fn cumulative_gradient() {
    let plan = SavePlan::everything().with("cout", cum("out")).grid(&[8.0]);
    let sm = decay_model(constant(0.0).up::<Step>())
        .plan_saves(&plan, &PlanOptions::default())
        .unwrap();
    let at = |k: f64| {
        sm.params()
            .flatten(&values(&[("k", k)]), ExtraParams::Ignore)
            .unwrap()
    };
    let grad = |solver: SolverChoice| {
        let prep = sm.prepare(&at(0.5), Some(&[1.0])).unwrap();
        let rs = spec(8.0, 0.1, solver, Jumps::Auto);
        let (_, tape) = sm.run_with_tape(prep, &rs).unwrap();
        let mut s_bar = IndexMap::new();
        s_bar.insert(Arc::<str>::from("cout"), vec![1.0]);
        sm.vjp(&tape, &s_bar, &[]).unwrap().p_bar[0]
    };
    let t = 8.0f64;
    let truth = t * (-0.5 * t).exp();
    let g = grad(tol(1e-12, 1e-14));
    assert!((g - truth).abs() <= 1e-8 * truth, "{g} vs {truth}");

    let solver = tol(1e-6, 1e-9);
    let g = grad(solver.clone());
    let loss = |k: f64| {
        let prep = sm.prepare(&at(k), Some(&[1.0])).unwrap();
        sm.run(&prep, &spec(8.0, 0.1, solver.clone(), Jumps::Auto))
            .unwrap()
            .saves["cout"]
            .values[0]
    };
    let h = 1e-6;
    let fd = (loss(0.5 + h) - loss(0.5 - h)) / (2.0 * h);
    assert!((g - fd).abs() <= 1e-6 * fd.abs(), "{g} vs FD {fd}");
}

#[test]
fn save_vjp_accumulates_once() {
    let plan = SavePlan::everything()
        .with("cout", cum("out"))
        .with("comp", comp(None))
        .grid(&[1.0]);
    let sm = decay_model(constant(0.0).up::<Step>())
        .plan_saves(&plan, &PlanOptions::default())
        .unwrap();
    let p = sm
        .params()
        .flatten(&values(&[("k", 0.5)]), ExtraParams::Ignore)
        .unwrap();
    let prep = sm.prepare(&p, Some(&[1.0])).unwrap();
    let mut ws = prep.workspace();
    let y = [0.7, 0.3];
    let s_bar = vec![1.0; sm.layout().width];
    let n_h = sm.model().n_h();
    let mut outs = Vec::new();
    for _ in 0..2 {
        let mut y_bar = vec![0.1, 0.2];
        let mut h_bar = vec![0.3; n_h];
        prep.save_vjp(&mut ws, 1.0, &y, &s_bar, &mut y_bar, &mut h_bar);
        outs.push((y_bar, h_bar));
    }
    assert!(same_bits(&outs[0].0, &outs[1].0), "{:?}", outs);
    assert!(same_bits(&outs[0].1, &outs[1].1), "{:?}", outs);
    // The accumulator's cotangent is the seed itself.
    assert!((outs[0].0[1] - 1.2).abs() < 1e-15, "{:?}", outs[0].0);
}

#[test]
fn reference_matches_default() {
    let plan = three_totals(4)
        .with("compartments", comp(None))
        .grid(&days(210));
    let run_with = |tape: TapeOptions| {
        let sm = p9_sm(
            4,
            &CompileOptions {
                tape,
                ..CompileOptions::default()
            },
            &plan,
        );
        let prep = sm.prepare(&p9_params(&sm), None).unwrap();
        let (raw, rt) = sm.run_with_tape(prep, &p9_spec(Jumps::Auto)).unwrap();
        let s_bar: IndexMap<Arc<str>, Vec<f64>> = raw
            .saves
            .iter()
            .map(|(k, s)| (k.clone(), vec![1.0; s.values.len()]))
            .collect();
        let g = sm.vjp(&rt, &s_bar, &[]).unwrap();
        (raw, g.p_bar)
    };
    let (ra, ga) = run_with(TapeOptions::default());
    let (rb, gb) = run_with(TapeOptions::reference());
    assert_eq!(ra.saves.len(), rb.saves.len());
    for (k, s) in &ra.saves {
        assert!(same_bits(&s.values, &rb.saves[k].values), "save {k}");
    }
    assert!(same_bits(&ga, &gb), "gradient");
}

#[test]
fn cumulative_errors() {
    let cm = p9(BetaShape::Linear, 4)
        .compile(&CompileOptions::default())
        .unwrap();
    let two = Quantity::FlowCumulative {
        flows: ["onset", "recovery"]
            .into_iter()
            .map(Arc::<str>::from)
            .collect(),
        where_: None,
        group_by: None,
        total: false,
    };
    match cm.plan_saves(
        &SavePlan::everything().with("x", two),
        &PlanOptions::default(),
    ) {
        Err(e @ ModelError::CumulativeFlows { .. }) => assert_eq!(
            e.to_string(),
            "FlowCumulative over several flows (onset, recovery) needs group_by or total."
        ),
        Err(e) => panic!("wrong error: {e}"),
        Ok(_) => panic!("expected an error"),
    }
    match cm.plan_saves(
        &SavePlan::everything().with("x", cum("nope")),
        &PlanOptions::default(),
    ) {
        Err(ModelError::FlowNotSaved { .. }) => {}
        Err(e) => panic!("wrong error: {e}"),
        Ok(_) => panic!("expected an error"),
    }
}

#[test]
fn check_reciprocity_with_accumulators() {
    let model = summer4_parity::models::mixing_model(vec![1.0; 9]);
    let cm = model.compile(&CompileOptions::default()).unwrap();
    let plain = cm
        .plan_saves(
            &SavePlan::everything().with("compartments", comp(None)),
            &PlanOptions::default(),
        )
        .unwrap();
    let with = cm
        .plan_saves(
            &SavePlan::everything()
                .with("compartments", comp(None))
                .with("cinf", total_over_flow("infection")),
            &PlanOptions::default(),
        )
        .unwrap();
    assert_eq!(plain.model().n_acc(), 0);
    assert_eq!(with.model().n_acc(), 1);
    let y = vec![1.0; plain.model().n_states()];
    let flat_of = |sm: &SavedModel| {
        sm.params()
            .flatten(&values(&[("contact_rate", 0.5)]), ExtraParams::Ignore)
            .unwrap()
    };
    let a = plain.model().check_reciprocity(&flat_of(&plain), 0.0, &y);
    let b = with.model().check_reciprocity(&flat_of(&with), 0.0, &y);
    assert!(a.is_ok(), "{a:?}");
    assert!(b.is_ok(), "{b:?}");
}

fn total_over_flow(flow: &str) -> Quantity {
    Quantity::FlowCumulative {
        flows: [Arc::<str>::from(flow)].into_iter().collect(),
        where_: None,
        group_by: None,
        total: true,
    }
}

fn cum_total_where(flow: &str, where_: Option<EdgeSelector>) -> Quantity {
    Quantity::FlowCumulative {
        flows: [Arc::<str>::from(flow)].into_iter().collect(),
        where_,
        group_by: None,
        total: true,
    }
}

#[test]
fn shared_dacc_slot_accumulates_cotangents() {
    let state = prop("state", &["Y"]);
    let all = || Some(EdgeSelector::Source(sel(&state, "Y")));
    let single = |name: &str, q: Quantity| {
        let plan = SavePlan::everything().with(name, q).grid(&[8.0]);
        decay_model(constant(0.0).up::<Step>())
            .plan_saves(&plan, &PlanOptions::default())
            .unwrap()
    };
    let run = |sm: &SavedModel, seeds: &[(&str, f64)]| {
        let p = sm
            .params()
            .flatten(&values(&[("k", 0.5)]), ExtraParams::Ignore)
            .unwrap();
        let prep = sm.prepare(&p, Some(&[1.0])).unwrap();
        let (raw, tape) = sm
            .run_with_tape(prep, &spec(8.0, 0.1, tol(1e-10, 1e-12), Jumps::Auto))
            .unwrap();
        let mut s_bar = IndexMap::new();
        for (n, w) in seeds {
            s_bar.insert(Arc::<str>::from(*n), vec![*w]);
        }
        let g = sm.vjp(&tape, &s_bar, &[]).unwrap().p_bar;
        (raw, g)
    };
    let both = decay_model(constant(0.0).up::<Step>())
        .plan_saves(
            &SavePlan::everything()
                .with("a", cum_total_where("out", None))
                .with("b", cum_total_where("out", all()))
                .grid(&[8.0]),
            &PlanOptions::default(),
        )
        .unwrap();
    // Overlapping kept edges: two blocks, not one.
    assert_eq!(both.model().n_acc(), 2);
    let (raw, g_both) = run(&both, &[("a", 1.0), ("b", 1.0)]);
    let truth = 1.0 - (-0.5f64 * 8.0).exp();
    for n in ["a", "b"] {
        let v = raw.saves[n].values[0];
        assert!((v - truth).abs() <= 1e-8 * truth, "{n}: {v} vs {truth}");
    }
    let (_, ga) = run(&single("a", cum_total_where("out", None)), &[("a", 1.0)]);
    let (_, gb) = run(&single("b", cum_total_where("out", all())), &[("b", 1.0)]);
    for i in 0..g_both.len() {
        let want = ga[i] + gb[i];
        assert!(
            (g_both[i] - want).abs() <= 1e-12 * want.abs().max(1e-300),
            "{i}: {} vs {want}",
            g_both[i]
        );
    }
}

#[test]
fn empty_cumulative_selection_is_an_error() {
    let state = prop("state", &["Y"]);
    let q = Quantity::FlowCumulative {
        flows: [Arc::<str>::from("in")].into_iter().collect(),
        where_: Some(EdgeSelector::Source(sel(&state, "Y"))),
        group_by: None,
        total: false,
    };
    match decay_model(constant(0.0).up::<Step>()).plan_saves(
        &SavePlan::everything().with("x", q),
        &PlanOptions::default(),
    ) {
        Err(ModelError::EmptyCumulative { .. }) => {}
        Err(e) => panic!("wrong error: {e}"),
        Ok(_) => panic!("expected an error"),
    }
}
