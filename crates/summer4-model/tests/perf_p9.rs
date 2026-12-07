//! Card D4a (performance track, `docs/specs/perf-phase-d.md` section 6): Rust-only multi-arm A/B
//! of Phase D (sliced save tape) against Phase C and the reference interpreter in the same process.
//!
//! All tests are `#[ignore]`: they are timings, not checks. They print parseable lines,
//! `PERF <key> <values...>`, and skip with a message when `parity/refs` lacks the case.
//!
//! * `p9_scaling`: ms per gradient for P7 and P9 (linear n_age 4/8/16, smooth 16, linear 16 with
//!   jumps); arms `reference`, `phase_c`, `default`, `grid`, and on P9 the D2 probe arms
//!   `obs_cot` / `obs_saves`; Phase D gains, solver statistics, sweep counts, save-tape
//!   instruction counts, and the log-log slope for `default` and `phase_c`.
//! * `p9_rhs`: ns per `rhs`, `rhs_vjp`, reverse-alone, `save` and `save_vjp` for `phase_c` and
//!   `default`, with tape-share and save-share estimates.
//! * `p9_lanes_probe`: D3 gate — quadratic fit of per-sweep fixed cost (section 7.1).
//! * `p7_attr`: card A6 attribution (kept for re-checks).
//!
//! Run (perf-phase-d.md section 8 / 9.1): build with `scripts/laptop.sh test --release -p
//! summer4-model --test perf_p9 --no-run`, then `LAPTOP_BENCH=1 LAPTOP_BENCH_WAIT=1200
//! scripts/laptop.sh test --release -p summer4-model --test perf_p9 -- --ignored --nocapture
//! --test-threads=1 <test>`.
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use indexmap::IndexMap;
use summer4_expr::ExtraParams;
use summer4_expr::post::Quantity;
use summer4_model::{
    CompileOptions, FlowModel, Grad, Jumps, PlanOptions, RawResult, RunSpec, SavePlan, SavedModel,
    StepGrid, TapeOptions,
};
use summer4_parity::models::p7;
use summer4_parity::npz::open_case;
use summer4_parity::outputs::{run_params, tsit5_run};
use summer4_parity::p9::{BetaShape, age_traits, groups, p9};
use summer4_parity::plans::{comp, flow_mass};
use summer4_parity::prop;
use summer4_solve::{OdeSystem, OdeVjp};
use summer4_taxonomy::EdgeSelector;

const WARMUPS: usize = 3;
/// Timed rounds per cell (each round runs every arm once).
const TIMED: usize = 15;
const RHS_BATCHES: usize = 20;
const RHS_BATCH: usize = 100;
const REV_CALLS: usize = 2000;

/// Core arms shared by every cell (perf-phase-d.md section 6).
const CORE_ARMS: [&str; 3] = ["reference", "phase_c", "default"];
/// P9-only D2 probe arms.
const OBS_ARMS: [&str; 2] = ["obs_cot", "obs_saves"];
/// P9-only exact-accumulator probe arms (spec cumulative-outputs.md section 7).
const EXACT_ARMS: [&str; 2] = ["exact", "exact_daily"];
/// Frozen step-grid arm (card D1c, section 5.6 E2); same compile as `default`.
const GRID_ARM: &str = "grid";

fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn same_bits_slice(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same_bits(*x, *y))
}

fn same_bits_raw(a: &RawResult, b: &RawResult) -> bool {
    same_bits(a.t_final, b.t_final)
        && same_bits(a.max_err_norm, b.max_err_norm)
        && same_bits_slice(&a.y_final, &b.y_final)
        && a.saves.len() == b.saves.len()
        && a.saves.iter().zip(&b.saves).all(|((ka, sa), (kb, sb))| {
            ka == kb && same_bits_slice(&sa.ts, &sb.ts) && same_bits_slice(&sa.values, &sb.values)
        })
}

fn same_bits_grad(a: &Grad, b: &Grad) -> bool {
    same_bits_slice(&a.p_bar, &b.p_bar)
        && match (&a.y0_bar, &b.y0_bar) {
            (None, None) => true,
            (Some(x), Some(y)) => same_bits_slice(x, y),
            _ => false,
        }
}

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

/// Phase C default: every switch on except the Phase D sliced save tape.
fn phase_c_opts() -> TapeOptions {
    let mut o = TapeOptions::default();
    o.slice_save_tape = false;
    o
}

fn arm_opts(name: &str) -> TapeOptions {
    match name {
        "reference" => TapeOptions::reference(),
        "phase_c" => phase_c_opts(),
        "default" | "obs_cot" | "obs_saves" | "grid" => TapeOptions::default(),
        _ => panic!("unknown arm {name}"),
    }
}

/// Observation times for the D2 probe (section 4.6): days 0, 7, ..., 210.
fn obs_days() -> Vec<f64> {
    (0..=30).map(|i| f64::from(i * 7)).collect()
}

fn p9_exact_requests(n_age: usize) -> Vec<(String, Quantity)> {
    let traits = age_traits(n_age);
    let tr: Vec<&str> = traits.iter().map(String::as_str).collect();
    let age = prop("age", &tr);
    groups(n_age)
        .into_iter()
        .map(|(name, bands)| {
            (
                format!("cases_{name}"),
                Quantity::FlowCumulative {
                    flows: [Arc::<str>::from("onset")].into_iter().collect(),
                    where_: Some(EdgeSelector::Dest(age.isin(&bands).unwrap())),
                    group_by: None,
                    total: true,
                },
            )
        })
        .collect()
}

fn is_obs_day(t: f64) -> bool {
    obs_days().iter().any(|d| d.to_bits() == t.to_bits())
}

/// One cell: saved models for every arm, shared parameters and run spec.
struct Cell {
    arms: Vec<(String, SavedModel)>,
    p: Vec<f64>,
    spec: RunSpec,
    n_states: usize,
    /// Save-tape instruction counts: (default, phase_c).
    save_instrs: (usize, usize),
}

fn plan_saves(sm_opts: TapeOptions, model: &FlowModel, plan: &SavePlan) -> SavedModel {
    model
        .compile(&opts(sm_opts))
        .unwrap()
        .plan_saves(plan, &PlanOptions::default())
        .unwrap()
}

fn compile_arms(
    model: &FlowModel,
    daily: &SavePlan,
    obs: Option<&SavePlan>,
    p: Vec<f64>,
    spec: RunSpec,
) -> Cell {
    let mut arms = Vec::new();
    let mut save_default = 0;
    let mut save_phase_c = 0;
    for &name in &CORE_ARMS {
        let sm = plan_saves(arm_opts(name), model, daily);
        let n_save = sm.model().save_tape().expect("save tape").tape.instrs.len();
        match name {
            "default" => save_default = n_save,
            "phase_c" => save_phase_c = n_save,
            _ => {}
        }
        arms.push((name.to_string(), sm));
    }
    if let Some(obs_plan) = obs {
        // Same compile as default; different cotangents at timing time.
        arms.push((
            "obs_cot".to_string(),
            plan_saves(arm_opts("obs_cot"), model, daily),
        ));
        arms.push((
            "obs_saves".to_string(),
            plan_saves(arm_opts("obs_saves"), model, obs_plan),
        ));
    }
    // Same compile as default; timed with a recorded step grid (section 5.6 E2).
    arms.push((
        GRID_ARM.to_string(),
        plan_saves(arm_opts(GRID_ARM), model, daily),
    ));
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
        save_instrs: (save_default, save_phase_c),
    }
}

fn load_p9(shape: BetaShape, n_age: usize, jumps: Option<Jumps>, with_obs: bool) -> Option<Cell> {
    let (meta, _npz) = open_case(shape.case())?;
    let run = &meta["runs"][0];
    let (mut spec, _) = tsit5_run(run);
    if let Some(j) = jumps {
        spec.jumps = j;
    }
    let days: Vec<f64> = (0..=210).map(f64::from).collect();
    let daily = SavePlan::everything()
        .with("compartments", comp(None))
        .with("onset", flow_mass("onset"))
        .grid(&days);
    let obs_plan = SavePlan::everything()
        .with("compartments", comp(None))
        .with("onset", flow_mass("onset"))
        .grid(&obs_days());
    let model = p9(shape, n_age);
    let p = model
        .compile(&opts(TapeOptions::default()))
        .unwrap()
        .plan_saves(&daily, &PlanOptions::default())
        .unwrap()
        .params()
        .flatten(&run_params(run), ExtraParams::Ignore)
        .unwrap();
    let mut cell = compile_arms(&model, &daily, with_obs.then_some(&obs_plan), p, spec);
    if with_obs {
        let mut exact_obs = SavePlan::everything().grid(&obs_days());
        let mut exact_daily = SavePlan::everything().grid(&days);
        for (name, q) in p9_exact_requests(n_age) {
            exact_obs = exact_obs.with(&name, q.clone());
            exact_daily = exact_daily.with(&name, q);
        }
        cell.arms.push((
            "exact".to_string(),
            plan_saves(arm_opts("default"), &model, &exact_obs),
        ));
        cell.arms.push((
            "exact_daily".to_string(),
            plan_saves(arm_opts("default"), &model, &exact_daily),
        ));
    }
    Some(cell)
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
    Some(compile_arms(&model, &plan, None, p, spec))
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
    let refr = refr_cm.plan_saves(&plan, &PlanOptions::default()).unwrap();
    let fast = fast_cm.plan_saves(&plan, &PlanOptions::default()).unwrap();
    let save_instrs = (
        fast.model().save_tape().expect("save").tape.instrs.len(),
        refr.model().save_tape().expect("save").tape.instrs.len(),
    );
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
        save_instrs,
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
        let c = self.c();
        self.rhs_evals + 7 * self.accepted - c + 2 * self.saves
    }

    /// Reverse sweeps: 7 per accepted step + one per save.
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

/// Unit cotangents, or (for `obs_cot`) ones only on observation-time rows.
fn make_s_bar(raw: &summer4_model::RawResult, obs_only: bool) -> SBar {
    raw.saves
        .iter()
        .map(|(k, s)| {
            let mut v = vec![0.0; s.values.len()];
            for (i, &t) in s.ts.iter().enumerate() {
                if !obs_only || is_obs_day(t) {
                    for x in &mut v[i * s.width..(i + 1) * s.width] {
                        *x = 1.0;
                    }
                }
            }
            (k.clone(), v)
        })
        .collect()
}

/// One gradient with the given save cotangents on `sm` (`grid`: replay on that recorded grid).
fn gradient(
    sm: &SavedModel,
    p: &[f64],
    spec: &RunSpec,
    s_bar: &SBar,
    grid: Option<&Arc<StepGrid>>,
) {
    let prep = sm.prepare(p, None).unwrap();
    let (raw, rt) = sm.run_with_tape_on(prep, spec, grid).unwrap();
    black_box(&raw);
    black_box(sm.vjp(&rt, s_bar, &[]).unwrap());
}

/// One run for the statistics (from the default arm) and per-arm cotangents.
fn probe(c: &Cell) -> (Vec<SBar>, GradStats) {
    let mut s_bars = Vec::with_capacity(c.arms.len());
    let mut st = None;
    for (name, sm) in &c.arms {
        // Probe every arm adaptively (the grid arm's tape matches default's).
        let prep = sm.prepare(&c.p, None).unwrap();
        let (raw, _rt) = sm.run_with_tape(prep, &c.spec).unwrap();
        if name == "default" {
            st = Some(GradStats {
                accepted: raw.stats.accepted,
                rejected: raw.stats.rejected,
                rhs_evals: raw.stats.rhs_evals,
                saves: raw.saves.values().next().map(|s| s.ts.len()).unwrap_or(0),
                jumps: raw.stats.jumps,
            });
        }
        s_bars.push(make_s_bar(&raw, name == "obs_cot"));
    }
    (s_bars, st.expect("default arm present"))
}

/// Record the cell's step grid at its parameters and assert a grid gradient matches default.
fn record_cell_grid(c: &Cell, s_bars: &[SBar]) -> Arc<StepGrid> {
    let sm = arm(c, "default");
    let prep = sm.prepare(&c.p, None).unwrap();
    let grid = Arc::new(sm.record_step_grid(&prep, &c.spec, 1.0).unwrap());

    let i_def = c.arms.iter().position(|(n, _)| n == "default").unwrap();
    let i_grid = c.arms.iter().position(|(n, _)| n == GRID_ARM).unwrap();
    let prep0 = sm.prepare(&c.p, None).unwrap();
    let (raw0, rt0) = sm.run_with_tape(prep0, &c.spec).unwrap();
    let g0 = sm.vjp(&rt0, &s_bars[i_def], &[]).unwrap();

    let sm_g = arm(c, GRID_ARM);
    let prep1 = sm_g.prepare(&c.p, None).unwrap();
    let (raw1, rt1) = sm_g.run_with_tape_on(prep1, &c.spec, Some(&grid)).unwrap();
    let g1 = sm_g.vjp(&rt1, &s_bars[i_grid], &[]).unwrap();
    assert!(
        same_bits_raw(&raw0, &raw1),
        "grid arm raw result differs from default at the recording point"
    );
    assert!(
        same_bits_grad(&g0, &g1),
        "grid arm gradient differs from default at the recording point"
    );
    assert_eq!(raw1.stats.rejected, 0);
    grid
}

/// Median and min ms per arm, interleaved in `c.arms` order.
fn time_gradient_arms(c: &Cell) -> (Vec<(f64, f64)>, GradStats) {
    let (s_bars, st) = probe(c);
    let grid = record_cell_grid(c, &s_bars);
    let arm_grid = |name: &str| -> Option<&Arc<StepGrid>> {
        if name == GRID_ARM { Some(&grid) } else { None }
    };
    for _ in 0..WARMUPS {
        for ((name, sm), s_bar) in c.arms.iter().zip(&s_bars) {
            gradient(sm, &c.p, &c.spec, s_bar, arm_grid(name));
        }
    }
    let n_arms = c.arms.len();
    let mut samples: Vec<Vec<f64>> = (0..n_arms).map(|_| Vec::with_capacity(TIMED)).collect();
    for _ in 0..TIMED {
        for (i, ((name, sm), s_bar)) in c.arms.iter().zip(&s_bars).enumerate() {
            let t0 = Instant::now();
            gradient(sm, &c.p, &c.spec, s_bar, arm_grid(name));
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

/// Interleaved median ns per `rhs` / `rhs_vjp` / reverse-alone for one arm.
fn time_rhs(c: &Cell, arm_name: &str) -> (f64, f64, f64) {
    let sm = arm(c, arm_name);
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

/// Median ns per `Prepared::save` and `Prepared::save_vjp` at `t = 50`, `y0`, unit `s_bar`.
fn time_save(c: &Cell, arm_name: &str) -> (f64, f64) {
    let sm = arm(c, arm_name);
    let prep = sm.prepare(&c.p, None).unwrap();
    let y = prep.y0().to_vec();
    let width = sm.layout().width;
    let mut ws = prep.workspace();
    let mut s = vec![0.0; width];
    for _ in 0..WARMUPS * RHS_BATCH {
        prep.save(&mut ws, 50.0, &y, &mut s);
        black_box(&s);
    }
    let mut save_samples = Vec::with_capacity(RHS_BATCHES);
    for _ in 0..RHS_BATCHES {
        let t0 = Instant::now();
        for _ in 0..RHS_BATCH {
            prep.save(&mut ws, 50.0, &y, &mut s);
            black_box(&s);
        }
        save_samples.push(t0.elapsed().as_secs_f64() * 1e9 / RHS_BATCH as f64);
    }
    let s_bar = vec![1.0; width];
    let mut y_bar = vec![0.0; y.len()];
    let mut h_bar = vec![0.0; prep.h().len()];
    for _ in 0..WARMUPS * RHS_BATCH {
        y_bar.fill(0.0);
        h_bar.fill(0.0);
        prep.save_vjp(&mut ws, 50.0, &y, &s_bar, &mut y_bar, &mut h_bar);
        black_box((&y_bar, &h_bar));
    }
    let mut vjp_samples = Vec::with_capacity(RHS_BATCHES);
    for _ in 0..RHS_BATCHES {
        let t0 = Instant::now();
        for _ in 0..RHS_BATCH {
            y_bar.fill(0.0);
            h_bar.fill(0.0);
            prep.save_vjp(&mut ws, 50.0, &y, &s_bar, &mut y_bar, &mut h_bar);
            black_box((&y_bar, &h_bar));
        }
        vjp_samples.push(t0.elapsed().as_secs_f64() * 1e9 / RHS_BATCH as f64);
    }
    (median(&mut save_samples), median(&mut vjp_samples))
}

/// Per-kind profile of 20 gradients, and the share of wall time inside the instruction timers.
#[cfg(feature = "tape-profile")]
fn profile_gradient(c: &Cell, key: &str, st: &GradStats) {
    use summer4_model::tape::profile;
    let sm = arm(c, "default");
    let (s_bars, _) = probe(c);
    let s_bar = &s_bars[c.arms.iter().position(|(n, _)| n == "default").unwrap()];
    for _ in 0..WARMUPS {
        gradient(sm, &c.p, &c.spec, s_bar, None);
    }
    let reps = 20u64;
    profile::reset();
    let t0 = Instant::now();
    for _ in 0..reps {
        gradient(sm, &c.p, &c.spec, s_bar, None);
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

/// Exact quadratic `t(n) = a + b n + c n^2` through three points (n doubling: 16, 32, 64).
fn fit_quadratic(n: [f64; 3], t: [f64; 3]) -> (f64, f64, f64) {
    let d1 = t[1] - t[0];
    let d2 = t[2] - t[1];
    // For n, 2n, 4n: d2 - 2 d1 = c ( (16-4) - 2(4-1) ) n^2 = c * 6 n^2 with n=16 → 1536 c.
    let c = (d2 - 2.0 * d1) / (6.0 * n[0] * n[0]);
    let b = (d1 - c * (n[1] * n[1] - n[0] * n[0])) / (n[1] - n[0]);
    let a = t[0] - b * n[0] - c * n[0] * n[0];
    (a, b, c)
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

    let has_core = CORE_ARMS.iter().all(|n| c.arms.iter().any(|(a, _)| a == n));
    if has_core {
        let m = |name: &str| med_of(&times, &c.arms, name);
        let phase_c = m("phase_c");
        let def = m("default");
        let refr = m("reference");
        let grid = m(GRID_ARM);
        let has_obs = OBS_ARMS.iter().all(|n| c.arms.iter().any(|(a, _)| a == n));
        let has_exact = EXACT_ARMS
            .iter()
            .all(|n| c.arms.iter().any(|(a, _)| a == n));
        if has_obs {
            let obs_cot = m("obs_cot");
            let obs_saves = m("obs_saves");
            println!(
                "PERF gain {key} phase_d {:.3} obs_cot {:.3} obs_saves {:.3} vs_ref {:.3} grid {:.3}",
                phase_c / def,
                def / obs_cot,
                def / obs_saves,
                refr / def,
                def / grid
            );
            if has_exact {
                let exact = m("exact");
                let exact_daily = m("exact_daily");
                println!(
                    "PERF exact {key} default/exact {:.3} obs_saves/exact {:.3} default/exact_daily {:.3}",
                    def / exact,
                    obs_saves / exact,
                    def / exact_daily
                );
            }
        } else {
            println!(
                "PERF gain {key} phase_d {:.3} obs_cot n/a obs_saves n/a vs_ref {:.3} grid {:.3}",
                phase_c / def,
                refr / def,
                def / grid
            );
        }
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
        "PERF save_instrs {key} default {} phase_c {}",
        c.save_instrs.0, c.save_instrs.1
    );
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
                     speedup {:.3} save_instrs {}/{}",
                    med_r / med_f,
                    c.save_instrs.0,
                    c.save_instrs.1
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
    let mut linear_phase_c = Vec::new();

    match load_p7() {
        Some(c) => {
            print_grad_cell("p7", &c);
        }
        None => eprintln!("skipping P7: parity/refs lacks the case"),
    }

    for (shape, n_age) in P9_CELLS {
        let Some(c) = load_p9(shape, n_age, None, true) else {
            eprintln!("skipping {}: parity/refs lacks the case", shape.case());
            continue;
        };
        let key = format!("{}_{n_age}", label(shape));
        if let Some(meds) = print_grad_cell(&key, &c)
            && shape == BetaShape::Linear
        {
            let def = meds.iter().find(|(n, _)| n == "default").unwrap().1;
            let pc = meds.iter().find(|(n, _)| n == "phase_c").unwrap().1;
            linear_default.push((c.n_states as f64, def));
            linear_phase_c.push((c.n_states as f64, pc));
        }
    }

    // NUTS configuration: jumps on.
    match load_p9(BetaShape::Linear, 16, Some(Jumps::Auto), true) {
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
            "PERF slope phase_c linear n_age 4-8-16 {:.3}",
            loglog_slope(&linear_phase_c)
        );
        println!(
            "PERF slope default linear n_age 8-16 {:.3}",
            loglog_slope(&linear_default[1..])
        );
        println!(
            "PERF slope phase_c linear n_age 8-16 {:.3}",
            loglog_slope(&linear_phase_c[1..])
        );
        println!(
            "PERF slope default linear states 16-64 {:.3}",
            loglog_slope(&[linear_default[0], linear_default[2]])
        );
        println!(
            "PERF slope phase_c linear states 16-64 {:.3}",
            loglog_slope(&[linear_phase_c[0], linear_phase_c[2]])
        );
    }
}

/// ns per `rhs` / `rhs_vjp` / reverse-alone and `save` / `save_vjp` on `phase_c` and `default`.
#[test]
#[ignore]
fn p9_rhs() {
    for (shape, n_age) in P9_CELLS {
        let Some(c) = load_p9(shape, n_age, None, false) else {
            eprintln!("skipping {}: parity/refs lacks the case", shape.case());
            continue;
        };
        let key = format!("{}_{n_age}", label(shape));
        let (times, st) = time_gradient_arms(&c);
        let c_reuse = st.c();
        let a = st.accepted;
        let r = st.rhs_evals;
        let s = st.saves;
        let arm_grad_ms = |name: &str| {
            let i = c.arms.iter().position(|(n, _)| n == name).expect(name);
            times[i].0
        };

        for arm_name in ["phase_c", "default"] {
            let (fwd_ns, vjp_ns, rev_ns) = time_rhs(&c, arm_name);
            let grad_ms = arm_grad_ms(arm_name);
            let grad_ns = grad_ms * 1e6;
            // Phase B formula: (fwd × (R + S + 7A − C) + vjp × S + rev × 7A) / grad_ns
            let share = (fwd_ns * (r + s + 7 * a - c_reuse) as f64
                + vjp_ns * s as f64
                + rev_ns * (7 * a) as f64)
                / grad_ns;
            println!(
                "PERF rhs {key} {arm_name} fwd_ns {fwd_ns:.0} vjp_ns {vjp_ns:.0} rev_ns {rev_ns:.0} \
                 grad_ms {grad_ms:.3} tape_share {share:.3} \
                 R {r} A {a} S {s} C {c_reuse} jumps {}",
                st.jumps
            );

            let (save_ns, save_vjp_ns) = time_save(&c, arm_name);
            // Spec: (save_ns + save_ns + save_vjp_ns) × S / grad_ns
            let save_share = (save_ns + save_ns + save_vjp_ns) * s as f64 / grad_ns;
            println!(
                "PERF save {key} {arm_name} save_ns {save_ns:.0} save_vjp_ns {save_vjp_ns:.0} \
                 save_share {save_share:.3}"
            );
        }
    }
}

/// D3 gate probe (perf-phase-d.md section 7.1): fixed per-sweep cost share from a quadratic fit
/// over n_age 4/8/16 (16/32/64 states) on the default arm.
#[test]
#[ignore]
fn p9_lanes_probe() {
    let mut fwd = [0.0; 3];
    let mut rev = [0.0; 3];
    let mut st64 = None;
    let ns = [16.0, 32.0, 64.0];
    for (i, &n_age) in [4usize, 8, 16].iter().enumerate() {
        let Some(c) = load_p9(BetaShape::Linear, n_age, None, false) else {
            eprintln!("skipping lanes_probe: parity/refs lacks P9_linear");
            return;
        };
        assert_eq!(c.n_states as f64, ns[i]);
        let (fwd_ns, _vjp_ns, rev_ns) = time_rhs(&c, "default");
        fwd[i] = fwd_ns;
        rev[i] = rev_ns;
        if n_age == 16 {
            let (_times, st) = time_gradient_arms(&c);
            st64 = Some(st);
        }
    }
    let st = st64.expect("64-state cell");
    let (a_f, _b_f, _c_f) = fit_quadratic(ns, fwd);
    let (a_r, _b_r, _c_r) = fit_quadratic(ns, rev);
    let t_f64 = fwd[2];
    let t_r64 = rev[2];
    let f_sweeps = st.forward_default();
    let v_sweeps = st.reverse();
    let fixed_share = (a_f * f_sweeps as f64 + a_r * v_sweeps as f64)
        / (t_f64 * f_sweeps as f64 + t_r64 * v_sweeps as f64);
    println!(
        "PERF lanes_probe fixed_fwd_ns {a_f:.1} fixed_rev_ns {a_r:.1} fixed_share {fixed_share:.3} \
         projected_L2 {:.3} projected_L4 {:.3}",
        fixed_share * 0.5,
        fixed_share * 0.75
    );
}
