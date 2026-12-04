//! Card B5 (performance track, `docs/specs/perf-phase-b.md`): Rust-only multi-arm A/B of Phase B
//! against Phase A and the reference interpreter in the same process.
//!
//! All tests are `#[ignore]`: they are timings, not checks. They print parseable lines,
//! `PERF <key> <values...>`, and skip with a message when `parity/refs` lacks the case.
//!
//! * `p9_scaling`: ms per gradient for P7 and P9 (linear n_age 4/8/16, smooth 16, linear 16 with
//!   jumps), six arms interleaved, per-item gains, solver statistics, sweep counts (reference and
//!   default formulas), step-tape instruction counts, and the log-log slope for `default` and
//!   `phase_a`.
//! * `p9_rhs`: ns per `rhs`, `rhs_vjp`, and reverse-alone (`rhs_vjp_after_rhs` after one `rhs`)
//!   for the default arm, plus the Phase B tape-share estimate.
//! * `p7_attr`: card A6 attribution (kept for re-checks).
//!
//! Run (perf-phase-b.md section 8): build with `scripts/laptop.sh test --release -p summer4-model
//! --test perf_p9 --no-run`, then `LAPTOP_BENCH=1 LAPTOP_BENCH_WAIT=1200 scripts/laptop.sh test
//! --release -p summer4-model --test perf_p9 -- --ignored --nocapture <test>`.
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use indexmap::IndexMap;
use summer4_expr::ExtraParams;
use summer4_model::{
    CompileOptions, FlowModel, Jumps, PlanOptions, RunSpec, SavePlan, SavedModel, TapeOptions,
};
use summer4_parity::models::p7;
use summer4_parity::npz::open_case;
use summer4_parity::outputs::{run_params, tsit5_run};
use summer4_parity::p9::{BetaShape, p9};
use summer4_parity::plans::{comp, flow_mass};
use summer4_solve::{OdeSystem, OdeVjp};

const WARMUPS: usize = 3;
/// Timed rounds per cell (each round runs every arm once).
const TIMED: usize = 15;
const RHS_BATCHES: usize = 20;
const RHS_BATCH: usize = 100;
const REV_CALLS: usize = 2000;

/// Arm order for interleaved timing (perf-phase-b.md section 8.1).
const ARM_NAMES: [&str; 6] = ["reference", "phase_a", "no_b1", "no_b2", "no_b4", "default"];

/// `(shape, n_age)` of the P9 cells (jumps-off export).
const P9_CELLS: [(BetaShape, usize); 4] = [
    (BetaShape::Linear, 4),
    (BetaShape::Linear, 8),
    (BetaShape::Linear, 16),
    (BetaShape::Smooth, 16),
];

type SBar = IndexMap<Arc<str>, Vec<f64>>;

fn label(shape: BetaShape) -> &'static str {
    match shape {
        BetaShape::Linear => "linear",
        BetaShape::Smooth => "smooth",
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn opts(tape: TapeOptions) -> CompileOptions {
    CompileOptions {
        tape,
        ..Default::default()
    }
}

/// Phase A only: Phase A switches on, Phase B switches off.
fn phase_a_opts() -> TapeOptions {
    let mut o = TapeOptions::default();
    o.fold_constants = false;
    o.solver_reuse_stages = false;
    o.solver_vector_loops = false;
    o
}

fn arm_opts(name: &str) -> TapeOptions {
    match name {
        "reference" => TapeOptions::reference(),
        "phase_a" => phase_a_opts(),
        "no_b1" => {
            let mut o = TapeOptions::default();
            o.solver_reuse_stages = false;
            o
        }
        "no_b2" => {
            let mut o = TapeOptions::default();
            o.fold_constants = false;
            o
        }
        "no_b4" => {
            let mut o = TapeOptions::default();
            o.solver_vector_loops = false;
            o
        }
        "default" => TapeOptions::default(),
        _ => panic!("unknown arm {name}"),
    }
}

/// One cell: saved models for every arm, shared parameters and run spec.
struct Cell {
    arms: Vec<(String, SavedModel)>,
    p: Vec<f64>,
    spec: RunSpec,
    n_states: usize,
    /// Step-tape instruction counts: (default, phase_a, reference).
    step_instrs: (usize, usize, usize),
}

fn compile_arms(model: &FlowModel, plan: &SavePlan, p: Vec<f64>, spec: RunSpec) -> Cell {
    let mut arms = Vec::with_capacity(ARM_NAMES.len());
    let mut step_default = 0;
    let mut step_phase_a = 0;
    let mut step_ref = 0;
    for &name in &ARM_NAMES {
        let cm = model.compile(&opts(arm_opts(name))).unwrap();
        let n_instr = cm.step_tape().instrs.len();
        match name {
            "default" => step_default = n_instr,
            "phase_a" => step_phase_a = n_instr,
            "reference" => step_ref = n_instr,
            _ => {}
        }
        let sm = cm.plan_saves(plan, &PlanOptions::default()).unwrap();
        arms.push((name.to_string(), sm));
    }
    let n_states = arms
        .iter()
        .find(|(n, _)| n == "default")
        .unwrap()
        .1
        .prepare(&p, None)
        .unwrap()
        .y0()
        .len();
    Cell {
        arms,
        p,
        spec,
        n_states,
        step_instrs: (step_default, step_phase_a, step_ref),
    }
}

fn load_p9(shape: BetaShape, n_age: usize, jumps: Option<Jumps>) -> Option<Cell> {
    let (meta, _npz) = open_case(shape.case())?;
    let run = &meta["runs"][0];
    let (mut spec, _) = tsit5_run(run);
    if let Some(j) = jumps {
        spec.jumps = j;
    }
    let days: Vec<f64> = (0..=210).map(f64::from).collect();
    let plan = SavePlan::everything()
        .with("compartments", comp(None))
        .with("onset", flow_mass("onset"))
        .grid(&days);
    let model = p9(shape, n_age);
    // Flatten params from a throwaway default compile.
    let p = model
        .compile(&opts(TapeOptions::default()))
        .unwrap()
        .plan_saves(&plan, &PlanOptions::default())
        .unwrap()
        .params()
        .flatten(&run_params(run), ExtraParams::Ignore)
        .unwrap();
    Some(compile_arms(&model, &plan, p, spec))
}

fn load_p7() -> Option<Cell> {
    let (meta, _npz) = open_case("P7")?;
    let run = &meta["runs"][0];
    let (spec, _) = tsit5_run(run);
    let plan = SavePlan::everything().with("new_infections", flow_mass("infection"));
    let model = p7();
    let p = model
        .compile(&opts(TapeOptions::default()))
        .unwrap()
        .plan_saves(&plan, &PlanOptions::default())
        .unwrap()
        .params()
        .flatten(&run_params(run), ExtraParams::Ignore)
        .unwrap();
    Some(compile_arms(&model, &plan, p, spec))
}

/// P7 with a custom "fast" side against the reference interpreter (for option attribution).
/// Uses a two-arm cell: reference + variant named "default" for `time_gradient_ab`.
fn load_p7_ab(fast_opts: TapeOptions) -> Option<Cell> {
    let (meta, _npz) = open_case("P7")?;
    let run = &meta["runs"][0];
    let (spec, _) = tsit5_run(run);
    let plan = SavePlan::everything().with("new_infections", flow_mass("infection"));
    let model = p7();
    let refr_cm = model.compile(&opts(TapeOptions::reference())).unwrap();
    let fast_cm = model.compile(&opts(fast_opts)).unwrap();
    let step_instrs = (
        fast_cm.step_tape().instrs.len(),
        fast_cm.step_tape().instrs.len(),
        refr_cm.step_tape().instrs.len(),
    );
    let refr = refr_cm.plan_saves(&plan, &PlanOptions::default()).unwrap();
    let fast = fast_cm.plan_saves(&plan, &PlanOptions::default()).unwrap();
    let p = fast
        .params()
        .flatten(&run_params(run), ExtraParams::Ignore)
        .unwrap();
    let n_states = fast.prepare(&p, None).unwrap().y0().len();
    Some(Cell {
        arms: vec![
            ("reference".to_string(), refr),
            ("default".to_string(), fast),
        ],
        p,
        spec,
        n_states,
        step_instrs,
    })
}

/// What one gradient did, from its run.
struct GradStats {
    accepted: usize,
    rejected: usize,
    rhs_evals: usize,
    saves: usize,
    jumps: usize,
}

impl GradStats {
    /// Forward sweeps under the reference adjoint (perf-phase-b.md section 1.1).
    fn forward_reference(&self) -> usize {
        self.rhs_evals + 14 * self.accepted + 2 * self.saves
    }

    /// Forward sweeps with stage reuse: `R + 7A - C + 2S`, `C = A - 1 - jumps` (0 if `A == 0`).
    fn forward_default(&self) -> usize {
        let c = if self.accepted == 0 {
            0
        } else {
            self.accepted - 1 - self.jumps
        };
        self.rhs_evals + 7 * self.accepted - c + 2 * self.saves
    }

    /// Reverse sweeps: 7 per accepted step + one per save (unchanged by B1).
    fn reverse(&self) -> usize {
        7 * self.accepted + self.saves
    }

    fn c(&self) -> usize {
        if self.accepted == 0 {
            0
        } else {
            self.accepted - 1 - self.jumps
        }
    }
}

fn arm<'a>(c: &'a Cell, name: &str) -> &'a SavedModel {
    c.arms
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, sm)| sm)
        .unwrap_or_else(|| panic!("arm {name} missing"))
}

/// One gradient with all-ones save cotangents on `sm`.
fn gradient(sm: &SavedModel, p: &[f64], spec: &RunSpec, s_bar: &SBar) {
    let prep = sm.prepare(p, None).unwrap();
    let (raw, rt) = sm.run_with_tape(prep, spec).unwrap();
    black_box(&raw);
    black_box(sm.vjp(&rt, s_bar, &[]).unwrap());
}

/// One run for the statistics and the all-ones cotangents (from the default / last arm).
fn probe(c: &Cell) -> (SBar, GradStats) {
    let sm = &c.arms.last().unwrap().1;
    let prep = sm.prepare(&c.p, None).unwrap();
    let (raw, _rt) = sm.run_with_tape(prep, &c.spec).unwrap();
    let s_bar: SBar = raw
        .saves
        .iter()
        .map(|(k, s)| (k.clone(), vec![1.0; s.values.len()]))
        .collect();
    let st = GradStats {
        accepted: raw.stats.accepted,
        rejected: raw.stats.rejected,
        rhs_evals: raw.stats.rhs_evals,
        saves: raw.saves.values().next().map(|s| s.ts.len()).unwrap_or(0),
        jumps: raw.stats.jumps,
    };
    (s_bar, st)
}

/// Median and min ms per arm, interleaved in `ARM_NAMES` / `c.arms` order.
fn time_gradient_arms(c: &Cell) -> (Vec<(f64, f64)>, GradStats) {
    let (s_bar, st) = probe(c);
    for _ in 0..WARMUPS {
        for (_, sm) in &c.arms {
            gradient(sm, &c.p, &c.spec, &s_bar);
        }
    }
    let n_arms = c.arms.len();
    let mut samples: Vec<Vec<f64>> = (0..n_arms).map(|_| Vec::with_capacity(TIMED)).collect();
    for _ in 0..TIMED {
        for (i, (_, sm)) in c.arms.iter().enumerate() {
            let t0 = Instant::now();
            gradient(sm, &c.p, &c.spec, &s_bar);
            samples[i].push(t0.elapsed().as_secs_f64() * 1e3);
        }
    }
    let out = samples
        .iter_mut()
        .map(|v| {
            let min = v.iter().copied().fold(f64::INFINITY, f64::min);
            (median(v), min)
        })
        .collect();
    (out, st)
}

/// Two-arm helper for `p7_attr` (reference then default/variant).
fn time_gradient_ab(c: &Cell) -> ((f64, f64), (f64, f64), GradStats) {
    let (times, st) = time_gradient_arms(c);
    assert_eq!(times.len(), 2);
    (times[0], times[1], st)
}

/// Interleaved median ns per `rhs` / `rhs_vjp` for every full-arm cell's default and reference,
/// plus reverse-alone on the default arm.
fn time_rhs_default(c: &Cell) -> (f64, f64, f64) {
    let sm = arm(c, "default");
    let prep = sm.prepare(&c.p, None).unwrap();
    let y = prep.y0().to_vec();
    let n = y.len();
    let mut ws = prep.workspace();
    let mut dy = vec![0.0; n];
    for _ in 0..WARMUPS * RHS_BATCH {
        prep.rhs(&mut ws, 50.0, &y, &mut dy);
        black_box(&dy);
    }
    let mut fwd = Vec::with_capacity(RHS_BATCHES);
    for _ in 0..RHS_BATCHES {
        let t0 = Instant::now();
        for _ in 0..RHS_BATCH {
            prep.rhs(&mut ws, 50.0, &y, &mut dy);
            black_box(&dy);
        }
        fwd.push(t0.elapsed().as_secs_f64() * 1e9 / RHS_BATCH as f64);
    }
    let v = vec![1.0; n];
    let mut yb = vec![0.0; n];
    let mut pb = vec![0.0; prep.n_params()];
    for _ in 0..WARMUPS * RHS_BATCH {
        prep.rhs_vjp(&mut ws, 50.0, &y, &v, &mut yb, &mut pb);
        black_box((&yb, &pb));
    }
    let mut vjp = Vec::with_capacity(RHS_BATCHES);
    for _ in 0..RHS_BATCHES {
        let t0 = Instant::now();
        for _ in 0..RHS_BATCH {
            prep.rhs_vjp(&mut ws, 50.0, &y, &v, &mut yb, &mut pb);
            black_box((&yb, &pb));
        }
        vjp.push(t0.elapsed().as_secs_f64() * 1e9 / RHS_BATCH as f64);
    }
    // Reverse alone: one rhs, then many rhs_vjp_after_rhs on that workspace.
    prep.rhs(&mut ws, 50.0, &y, &mut dy);
    black_box(&dy);
    for _ in 0..WARMUPS {
        yb.fill(0.0);
        pb.fill(0.0);
        prep.rhs_vjp_after_rhs(&mut ws, 50.0, &y, &v, &mut yb, &mut pb);
        black_box((&yb, &pb));
    }
    let mut rev_samples = Vec::with_capacity(RHS_BATCHES);
    let chunk = REV_CALLS / RHS_BATCHES;
    for _ in 0..RHS_BATCHES {
        let t0 = Instant::now();
        for _ in 0..chunk {
            yb.fill(0.0);
            pb.fill(0.0);
            prep.rhs_vjp_after_rhs(&mut ws, 50.0, &y, &v, &mut yb, &mut pb);
            black_box((&yb, &pb));
        }
        rev_samples.push(t0.elapsed().as_secs_f64() * 1e9 / chunk as f64);
    }
    (median(&mut fwd), median(&mut vjp), median(&mut rev_samples))
}

/// Per-kind profile of 20 gradients, and the share of wall time inside the instruction timers.
#[cfg(feature = "tape-profile")]
fn profile_gradient(c: &Cell, key: &str, st: &GradStats) {
    use summer4_model::tape::profile;
    let sm = arm(c, "default");
    let (s_bar, _) = probe(c);
    for _ in 0..WARMUPS {
        gradient(sm, &c.p, &c.spec, &s_bar);
    }
    let reps = 20u64;
    profile::reset();
    let t0 = Instant::now();
    for _ in 0..reps {
        gradient(sm, &c.p, &c.spec, &s_bar);
    }
    let wall_ns = t0.elapsed().as_secs_f64() * 1e9 / reps as f64;
    let mut rows = profile::snapshot();
    rows.sort_by_key(|r| std::cmp::Reverse(r.fwd_ns + r.rev_ns));
    let calls: u64 = rows.iter().map(|r| r.fwd_calls + r.rev_calls).sum();
    let instr_ns: u64 = rows.iter().map(|r| r.fwd_ns + r.rev_ns).sum();
    let n_probe = 200_000;
    let t = Instant::now();
    for _ in 0..n_probe {
        let a = Instant::now();
        black_box(a.elapsed());
    }
    let pair_ns = t.elapsed().as_secs_f64() * 1e9 / n_probe as f64;
    let per = |x: u64| x as f64 / reps as f64;
    let corrected = (instr_ns as f64 - calls as f64 * pair_ns).max(0.0) / reps as f64;
    let fwd_formula = st.forward_default();
    let interp_fwd = rows
        .iter()
        .find(|r| r.kind == "Interp" || r.kind == "HermiteInterp")
        .map(|r| r.fwd_calls / reps)
        .unwrap_or(0);
    println!(
        "PERF profile_summary {key} wall_ms {:.3} instr_calls {} instr_ms_raw {:.3} timer_pair_ns {pair_ns:.1} instr_ms_corrected {:.3} share_raw {:.3} share_corrected {:.3}",
        wall_ns / 1e6,
        calls / reps,
        per(instr_ns) / 1e6,
        corrected / 1e6,
        per(instr_ns) / wall_ns,
        corrected / wall_ns,
    );
    println!(
        "PERF profile_sweeps {key} interp_fwd_calls {interp_fwd} formula_forward {fwd_formula}"
    );
    for r in rows.iter().take(14) {
        println!(
            "PERF profile {key} {} fwd_calls {} fwd_us {:.1} rev_calls {} rev_us {:.1}",
            r.kind,
            r.fwd_calls / reps,
            per(r.fwd_ns) / 1e3,
            r.rev_calls / reps,
            per(r.rev_ns) / 1e3,
        );
    }
}

/// Least-squares slope of `ln y` on `ln x`.
fn loglog_slope(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len() as f64;
    let (sx, sy) = pts
        .iter()
        .fold((0.0, 0.0), |a, (x, y)| (a.0 + x.ln(), a.1 + y.ln()));
    let (mx, my) = (sx / n, sy / n);
    let num: f64 = pts.iter().map(|(x, y)| (x.ln() - mx) * (y.ln() - my)).sum();
    let den: f64 = pts.iter().map(|(x, _)| (x.ln() - mx).powi(2)).sum();
    num / den
}

fn med_of(times: &[(f64, f64)], arms: &[(String, SavedModel)], name: &str) -> f64 {
    let i = arms.iter().position(|(n, _)| n == name).expect(name);
    times[i].0
}

fn print_grad_cell(key: &str, c: &Cell) -> Option<Vec<(String, f64)>> {
    let (times, st) = time_gradient_arms(c);
    assert_eq!(times.len(), c.arms.len());

    let mut line = format!("PERF grad {key} states {}", c.n_states);
    for (i, (name, _)) in c.arms.iter().enumerate() {
        let (med, min) = times[i];
        line.push_str(&format!(
            " {name}_median_ms {med:.3} {name}_min_ms {min:.3}"
        ));
    }
    println!("{line}");

    if c.arms.len() == ARM_NAMES.len() {
        let m = |name: &str| med_of(&times, &c.arms, name);
        let phase_a = m("phase_a");
        let no_b1 = m("no_b1");
        let no_b2 = m("no_b2");
        let no_b4 = m("no_b4");
        let def = m("default");
        let refr = m("reference");
        println!(
            "PERF gain {key} phase_b {:.3} b1 {:.3} b2 {:.3} b4 {:.3} vs_ref {:.3}",
            phase_a / def,
            no_b1 / def,
            no_b2 / def,
            no_b4 / def,
            refr / def
        );
    }

    println!(
        "PERF stats {key} rhs_evals {} accepted {} rejected {} saves {} jumps {}",
        st.rhs_evals, st.accepted, st.rejected, st.saves, st.jumps
    );
    println!(
        "PERF sweeps {key} reference forward {} reverse {} default forward {} reverse {}",
        st.forward_reference(),
        st.reverse(),
        st.forward_default(),
        st.reverse()
    );
    println!(
        "PERF step_instrs {key} default {} phase_a {} reference {}",
        c.step_instrs.0, c.step_instrs.1, c.step_instrs.2
    );
    {
        let name = if c.arms.iter().any(|(n, _)| n == "default") {
            "default"
        } else {
            c.arms.last().unwrap().0.as_str()
        };
        let t = arm(c, name).model().step_tape();
        let idx_runs = t.pools.idx_runs.iter().filter(|r| r.is_some()).count();
        let code_runs = t.pools.code_runs.iter().filter(|r| r.is_some()).count();
        let active_elems: usize = t
            .info
            .active_ranges
            .iter()
            .map(|&(a, b)| (b - a) as usize)
            .sum();
        println!(
            "PERF diag {key} ws_len {} active_ranges {} active_elems {active_elems} \
             idx_runs {idx_runs}/{} code_runs {code_runs}/{} fast_kernels {}",
            t.layout.len,
            t.info.active_ranges.len(),
            t.pools.idx_runs.len(),
            t.pools.code_runs.len(),
            t.fast_kernels,
        );
    }
    #[cfg(feature = "tape-profile")]
    profile_gradient(c, key, &st);

    Some(
        c.arms
            .iter()
            .zip(times.iter())
            .map(|((n, _), (med, _))| (n.clone(), *med))
            .collect(),
    )
}

/// Card A6: attribute P7 cost by switching individual `TapeOptions` fields off.
#[test]
#[ignore]
fn p7_attr() {
    let variants: &[(&str, TapeOptions)] = &[
        ("default", TapeOptions::default()),
        ("fast_kernels_only", {
            let mut o = TapeOptions::reference();
            o.fast_kernels = true;
            o
        }),
        ("fuse_flows_only", {
            let mut o = TapeOptions::reference();
            o.fuse_flows = true;
            o
        }),
        ("matvec_t_only", {
            let mut o = TapeOptions::reference();
            o.matvec_transpose = true;
            o
        }),
        ("elide_gather_only", {
            let mut o = TapeOptions::reference();
            o.elide_identity_gather = true;
            o
        }),
        ("no_fuse", {
            let mut o = TapeOptions::default();
            o.fuse_flows = false;
            o
        }),
        ("no_fast", {
            let mut o = TapeOptions::default();
            o.fast_kernels = false;
            o
        }),
        ("no_matvec_t", {
            let mut o = TapeOptions::default();
            o.matvec_transpose = false;
            o
        }),
        ("no_elide", {
            let mut o = TapeOptions::default();
            o.elide_identity_gather = false;
            o
        }),
        ("fast_plus_fuse", {
            let mut o = TapeOptions::reference();
            o.fast_kernels = true;
            o.fuse_flows = true;
            o
        }),
    ];
    for (name, tape) in variants {
        match load_p7_ab(*tape) {
            Some(c) => {
                let ((med_r, _), (med_f, _), _) = time_gradient_ab(&c);
                println!(
                    "PERF attr p7 {name} ref_median_ms {med_r:.3} var_median_ms {med_f:.3} \
                     speedup {:.3} step_instrs {}/{}",
                    med_r / med_f,
                    c.step_instrs.0,
                    c.step_instrs.2
                );
            }
            None => {
                eprintln!("skipping P7 attr: parity/refs lacks the case");
                return;
            }
        }
    }
}

/// Gradient time multi-arm A/B, solver statistics, sweep counts, and slopes over n_age 4, 8, 16.
#[test]
#[ignore]
fn p9_scaling() {
    let mut linear_default = Vec::new();
    let mut linear_phase_a = Vec::new();

    match load_p7() {
        Some(c) => {
            print_grad_cell("p7", &c);
        }
        None => eprintln!("skipping P7: parity/refs lacks the case"),
    }

    for (shape, n_age) in P9_CELLS {
        let Some(c) = load_p9(shape, n_age, None) else {
            eprintln!("skipping {}: parity/refs lacks the case", shape.case());
            continue;
        };
        let key = format!("{}_{n_age}", label(shape));
        if let Some(meds) = print_grad_cell(&key, &c)
            && shape == BetaShape::Linear
        {
            let def = meds.iter().find(|(n, _)| n == "default").unwrap().1;
            let pa = meds.iter().find(|(n, _)| n == "phase_a").unwrap().1;
            linear_default.push((c.n_states as f64, def));
            linear_phase_a.push((c.n_states as f64, pa));
        }
    }

    // NUTS configuration: jumps on.
    match load_p9(BetaShape::Linear, 16, Some(Jumps::Auto)) {
        Some(c) => {
            print_grad_cell("linear_16_jumps", &c);
        }
        None => eprintln!("skipping linear_16_jumps: parity/refs lacks the case"),
    }

    if linear_default.len() == 3 {
        println!(
            "PERF slope default linear n_age 4-8-16 {:.3}",
            loglog_slope(&linear_default)
        );
        println!(
            "PERF slope phase_a linear n_age 4-8-16 {:.3}",
            loglog_slope(&linear_phase_a)
        );
        println!(
            "PERF slope default linear n_age 8-16 {:.3}",
            loglog_slope(&linear_default[1..])
        );
        println!(
            "PERF slope phase_a linear n_age 8-16 {:.3}",
            loglog_slope(&linear_phase_a[1..])
        );
        println!(
            "PERF slope default linear states 16-64 {:.3}",
            loglog_slope(&[linear_default[0], linear_default[2]])
        );
        println!(
            "PERF slope phase_a linear states 16-64 {:.3}",
            loglog_slope(&[linear_phase_a[0], linear_phase_a[2]])
        );
    }
}

/// ns per `rhs`, `rhs_vjp` and reverse-alone on the default arm, and the Phase B tape-share estimate.
#[test]
#[ignore]
fn p9_rhs() {
    for (shape, n_age) in P9_CELLS {
        let Some(c) = load_p9(shape, n_age, None) else {
            eprintln!("skipping {}: parity/refs lacks the case", shape.case());
            continue;
        };
        let key = format!("{}_{n_age}", label(shape));
        let (fwd_ns, vjp_ns, rev_ns) = time_rhs_default(&c);
        let (times, st) = time_gradient_arms(&c);
        let def_i = c.arms.iter().position(|(n, _)| n == "default").unwrap();
        let grad_ms = times[def_i].0;
        let c_reuse = st.c();
        let a = st.accepted;
        let r = st.rhs_evals;
        let s = st.saves;
        // Phase B formula: (fwd × (R + S + 7A − C) + vjp × S + rev × 7A) / grad_ns
        let grad_ns = grad_ms * 1e6;
        let share = (fwd_ns * (r + s + 7 * a - c_reuse) as f64
            + vjp_ns * s as f64
            + rev_ns * (7 * a) as f64)
            / grad_ns;
        println!(
            "PERF rhs {key} fwd_ns {fwd_ns:.0} vjp_ns {vjp_ns:.0} rev_ns {rev_ns:.0} \
             grad_ms {grad_ms:.3} tape_share {share:.3} \
             R {r} A {a} S {s} C {c_reuse} jumps {}",
            st.jumps
        );
    }
}
