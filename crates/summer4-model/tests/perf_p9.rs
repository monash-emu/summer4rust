//! Card A5 (performance track, `docs/specs/perf-phase-a.md`): Rust-only A/B of the Phase A
//! tape (default) against `TapeOptions::reference()` in the same process.
//!
//! All tests are `#[ignore]`: they are timings, not checks. They print parseable lines,
//! `PERF <key> <values...>`, and skip with a message when `parity/refs` lacks the case.
//!
//! * `p9_scaling`: ms per gradient for P7 and P9 (linear n_age 4/8/16, smooth 16), default and
//!   reference interleaved, plus the ratio, solver statistics, sweep counts, step-tape
//!   instruction counts, and the log-log slope of gradient time against state count for both.
//! * `p9_rhs`: ns per `rhs` and per `rhs_vjp` (default and reference interleaved), and the
//!   tape-share estimate with the corrected (no double-count) formula.
//!
//! Run (perf-track section 3.2): build with `scripts/laptop.sh test --release -p summer4-model
//! --test perf_p9 --no-run`, then `LAPTOP_BENCH=1 LAPTOP_BENCH_WAIT=1200 scripts/laptop.sh test
//! --release -p summer4-model --test perf_p9 -- --ignored --nocapture p9_scaling`.
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use indexmap::IndexMap;
use summer4_expr::ExtraParams;
use summer4_model::{CompileOptions, PlanOptions, RunSpec, SavePlan, SavedModel, TapeOptions};
use summer4_parity::models::p7;
use summer4_parity::npz::open_case;
use summer4_parity::outputs::{run_params, tsit5_run};
use summer4_parity::p9::{BetaShape, p9};
use summer4_parity::plans::{comp, flow_mass};
use summer4_solve::{OdeSystem, OdeVjp};

const WARMUPS: usize = 3;
/// Timed calls per path (reference and default). Interleaved as ref, fast, ref, fast, …
const TIMED: usize = 15;
const RHS_BATCHES: usize = 20;
const RHS_BATCH: usize = 100;

/// `(shape, n_age)` of the P9 cells.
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

/// One cell: saved models under both tape options, shared parameters and run spec.
struct Cell {
    fast: SavedModel,
    refr: SavedModel,
    p: Vec<f64>,
    spec: RunSpec,
    n_states: usize,
    /// Step-tape instruction counts: (fast, reference).
    step_instrs: (usize, usize),
}

fn load_p9(shape: BetaShape, n_age: usize) -> Option<Cell> {
    let (meta, _npz) = open_case(shape.case())?;
    let run = &meta["runs"][0];
    let (spec, _) = tsit5_run(run);
    let days: Vec<f64> = (0..=210).map(f64::from).collect();
    let plan = SavePlan::everything()
        .with("compartments", comp(None))
        .with("onset", flow_mass("onset"))
        .grid(&days);
    let model = p9(shape, n_age);
    let fast_cm = model.compile(&opts(TapeOptions::default())).unwrap();
    let refr_cm = model.compile(&opts(TapeOptions::reference())).unwrap();
    let step_instrs = (
        fast_cm.step_tape().instrs.len(),
        refr_cm.step_tape().instrs.len(),
    );
    let fast = fast_cm.plan_saves(&plan, &PlanOptions::default()).unwrap();
    let refr = refr_cm.plan_saves(&plan, &PlanOptions::default()).unwrap();
    let p = fast
        .params()
        .flatten(&run_params(run), ExtraParams::Ignore)
        .unwrap();
    let n_states = fast.prepare(&p, None).unwrap().y0().len();
    Some(Cell {
        fast,
        refr,
        p,
        spec,
        n_states,
        step_instrs,
    })
}

fn load_p7() -> Option<Cell> {
    load_p7_ab(TapeOptions::default())
}

/// P7 with a custom "fast" side against the reference interpreter (for option attribution).
fn load_p7_ab(fast_opts: TapeOptions) -> Option<Cell> {
    let (meta, _npz) = open_case("P7")?;
    let run = &meta["runs"][0];
    let (spec, _) = tsit5_run(run);
    let plan = SavePlan::everything().with("new_infections", flow_mass("infection"));
    let model = p7();
    let fast_cm = model.compile(&opts(fast_opts)).unwrap();
    let refr_cm = model.compile(&opts(TapeOptions::reference())).unwrap();
    let step_instrs = (
        fast_cm.step_tape().instrs.len(),
        refr_cm.step_tape().instrs.len(),
    );
    let fast = fast_cm.plan_saves(&plan, &PlanOptions::default()).unwrap();
    let refr = refr_cm.plan_saves(&plan, &PlanOptions::default()).unwrap();
    let p = fast
        .params()
        .flatten(&run_params(run), ExtraParams::Ignore)
        .unwrap();
    let n_states = fast.prepare(&p, None).unwrap().y0().len();
    Some(Cell {
        fast,
        refr,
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
}

impl GradStats {
    /// Forward tape sweeps: RHS evals + 14 per accepted step (7 stage recomputes in the adjoint
    /// and 7 more inside `rhs_vjp`) + 2 per save (the save tape runs forward in the solve and
    /// again in `save_vjp`).
    fn forward(&self) -> usize {
        self.rhs_evals + 14 * self.accepted + 2 * self.saves
    }

    /// Reverse sweeps: 7 per accepted step + one per save.
    fn reverse(&self) -> usize {
        7 * self.accepted + self.saves
    }
}

/// One gradient with all-ones save cotangents on `sm`.
fn gradient(sm: &SavedModel, p: &[f64], spec: &RunSpec, s_bar: &SBar) {
    let prep = sm.prepare(p, None).unwrap();
    let (raw, rt) = sm.run_with_tape(prep, spec).unwrap();
    black_box(&raw);
    black_box(sm.vjp(&rt, s_bar, &[]).unwrap());
}

/// One run for the statistics and the all-ones cotangents (from the fast model).
fn probe(c: &Cell) -> (SBar, GradStats) {
    let prep = c.fast.prepare(&c.p, None).unwrap();
    let (raw, _rt) = c.fast.run_with_tape(prep, &c.spec).unwrap();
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
    };
    (s_bar, st)
}

/// Median and min ms per gradient for reference and default, interleaved.
fn time_gradient_ab(c: &Cell) -> ((f64, f64), (f64, f64), GradStats) {
    let (s_bar, st) = probe(c);
    for _ in 0..WARMUPS {
        gradient(&c.refr, &c.p, &c.spec, &s_bar);
        gradient(&c.fast, &c.p, &c.spec, &s_bar);
    }
    let mut ms_ref = Vec::with_capacity(TIMED);
    let mut ms_fast = Vec::with_capacity(TIMED);
    for _ in 0..TIMED {
        let t0 = Instant::now();
        gradient(&c.refr, &c.p, &c.spec, &s_bar);
        ms_ref.push(t0.elapsed().as_secs_f64() * 1e3);
        let t0 = Instant::now();
        gradient(&c.fast, &c.p, &c.spec, &s_bar);
        ms_fast.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let min_ref = ms_ref.iter().copied().fold(f64::INFINITY, f64::min);
    let min_fast = ms_fast.iter().copied().fold(f64::INFINITY, f64::min);
    (
        (median(&mut ms_ref), min_ref),
        (median(&mut ms_fast), min_fast),
        st,
    )
}

/// Interleaved median ns per `rhs` / `rhs_vjp` for reference and default at `t = 50`, `y = y0`.
fn time_rhs_ab(c: &Cell) -> ((f64, f64), (f64, f64)) {
    let prep_r = c.refr.prepare(&c.p, None).unwrap();
    let prep_f = c.fast.prepare(&c.p, None).unwrap();
    let y_r = prep_r.y0().to_vec();
    let y_f = prep_f.y0().to_vec();
    let n = y_r.len();
    let mut ws_r = prep_r.workspace();
    let mut ws_f = prep_f.workspace();
    let mut dy_r = vec![0.0; n];
    let mut dy_f = vec![0.0; n];
    // Interleave batches: one reference batch, then one fast batch, per outer loop of time_calls
    // would lose pairing; instead time each path with alternating warm-up already done above by
    // calling both. Warm both, then alternate timed batches.
    for _ in 0..WARMUPS * RHS_BATCH {
        prep_r.rhs(&mut ws_r, 50.0, &y_r, &mut dy_r);
        black_box(&dy_r);
        prep_f.rhs(&mut ws_f, 50.0, &y_f, &mut dy_f);
        black_box(&dy_f);
    }
    let mut fwd_r = Vec::with_capacity(RHS_BATCHES);
    let mut fwd_f = Vec::with_capacity(RHS_BATCHES);
    for _ in 0..RHS_BATCHES {
        let t0 = Instant::now();
        for _ in 0..RHS_BATCH {
            prep_r.rhs(&mut ws_r, 50.0, &y_r, &mut dy_r);
            black_box(&dy_r);
        }
        fwd_r.push(t0.elapsed().as_secs_f64() * 1e9 / RHS_BATCH as f64);
        let t0 = Instant::now();
        for _ in 0..RHS_BATCH {
            prep_f.rhs(&mut ws_f, 50.0, &y_f, &mut dy_f);
            black_box(&dy_f);
        }
        fwd_f.push(t0.elapsed().as_secs_f64() * 1e9 / RHS_BATCH as f64);
    }
    let v = vec![1.0; n];
    let mut yb_r = vec![0.0; n];
    let mut yb_f = vec![0.0; n];
    let mut pb_r = vec![0.0; prep_r.n_params()];
    let mut pb_f = vec![0.0; prep_f.n_params()];
    for _ in 0..WARMUPS * RHS_BATCH {
        prep_r.rhs_vjp(&mut ws_r, 50.0, &y_r, &v, &mut yb_r, &mut pb_r);
        black_box((&yb_r, &pb_r));
        prep_f.rhs_vjp(&mut ws_f, 50.0, &y_f, &v, &mut yb_f, &mut pb_f);
        black_box((&yb_f, &pb_f));
    }
    let mut vjp_r = Vec::with_capacity(RHS_BATCHES);
    let mut vjp_f = Vec::with_capacity(RHS_BATCHES);
    for _ in 0..RHS_BATCHES {
        let t0 = Instant::now();
        for _ in 0..RHS_BATCH {
            prep_r.rhs_vjp(&mut ws_r, 50.0, &y_r, &v, &mut yb_r, &mut pb_r);
            black_box((&yb_r, &pb_r));
        }
        vjp_r.push(t0.elapsed().as_secs_f64() * 1e9 / RHS_BATCH as f64);
        let t0 = Instant::now();
        for _ in 0..RHS_BATCH {
            prep_f.rhs_vjp(&mut ws_f, 50.0, &y_f, &v, &mut yb_f, &mut pb_f);
            black_box((&yb_f, &pb_f));
        }
        vjp_f.push(t0.elapsed().as_secs_f64() * 1e9 / RHS_BATCH as f64);
    }
    (
        (median(&mut fwd_r), median(&mut vjp_r)),
        (median(&mut fwd_f), median(&mut vjp_f)),
    )
}

/// Per-kind profile of 20 gradients, and the share of wall time inside the instruction timers.
#[cfg(feature = "tape-profile")]
fn profile_gradient(c: &Cell, key: &str) {
    use summer4_model::tape::profile;
    let (s_bar, _) = probe(c);
    for _ in 0..WARMUPS {
        gradient(&c.fast, &c.p, &c.spec, &s_bar);
    }
    let reps = 20u64;
    profile::reset();
    let t0 = Instant::now();
    for _ in 0..reps {
        gradient(&c.fast, &c.p, &c.spec, &s_bar);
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
    println!(
        "PERF profile_summary {key} wall_ms {:.3} instr_calls {} instr_ms_raw {:.3} timer_pair_ns {pair_ns:.1} instr_ms_corrected {:.3} share_raw {:.3} share_corrected {:.3}",
        wall_ns / 1e6,
        calls / reps,
        per(instr_ns) / 1e6,
        corrected / 1e6,
        per(instr_ns) / wall_ns,
        corrected / wall_ns,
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

fn print_grad_cell(key: &str, c: &Cell) -> Option<(f64, f64)> {
    let ((med_r, min_r), (med_f, min_f), st) = time_gradient_ab(c);
    let ratio = med_r / med_f;
    println!(
        "PERF grad {key} states {} ref_median_ms {med_r:.3} ref_min_ms {min_r:.3} \
         fast_median_ms {med_f:.3} fast_min_ms {min_f:.3} speedup {ratio:.3}",
        c.n_states
    );
    println!(
        "PERF stats {key} rhs_evals {} accepted {} rejected {} saves {}",
        st.rhs_evals, st.accepted, st.rejected, st.saves
    );
    println!(
        "PERF sweeps {key} forward {} reverse {}",
        st.forward(),
        st.reverse()
    );
    println!(
        "PERF step_instrs {key} fast {} reference {}",
        c.step_instrs.0, c.step_instrs.1
    );
    {
        let t = c.fast.model().step_tape();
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
    profile_gradient(c, key);
    Some((med_r, med_f))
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
                    c.step_instrs.1
                );
            }
            None => {
                eprintln!("skipping P7 attr: parity/refs lacks the case");
                return;
            }
        }
    }
}

/// Gradient time A/B, solver statistics, sweep counts, and slopes over n_age 4, 8, 16.
#[test]
#[ignore]
fn p9_scaling() {
    let mut linear_ref = Vec::new();
    let mut linear_fast = Vec::new();

    match load_p7() {
        Some(c) => {
            print_grad_cell("p7", &c);
        }
        None => eprintln!("skipping P7: parity/refs lacks the case"),
    }

    for (shape, n_age) in P9_CELLS {
        let Some(c) = load_p9(shape, n_age) else {
            eprintln!("skipping {}: parity/refs lacks the case", shape.case());
            continue;
        };
        let key = format!("{} {n_age}", label(shape));
        if let Some((med_r, med_f)) = print_grad_cell(&key, &c)
            && shape == BetaShape::Linear
        {
            linear_ref.push((c.n_states as f64, med_r));
            linear_fast.push((c.n_states as f64, med_f));
        }
    }
    if linear_ref.len() == 3 {
        println!(
            "PERF slope ref linear n_age 4-8-16 {:.3}",
            loglog_slope(&linear_ref)
        );
        println!(
            "PERF slope fast linear n_age 4-8-16 {:.3}",
            loglog_slope(&linear_fast)
        );
        println!(
            "PERF slope ref linear n_age 8-16 {:.3}",
            loglog_slope(&linear_ref[1..])
        );
        println!(
            "PERF slope fast linear n_age 8-16 {:.3}",
            loglog_slope(&linear_fast[1..])
        );
        // Track target: slope over 16 → 64 states (n_age 4 → 16).
        println!(
            "PERF slope ref linear states 16-64 {:.3}",
            loglog_slope(&[linear_ref[0], linear_ref[2]])
        );
        println!(
            "PERF slope fast linear states 16-64 {:.3}",
            loglog_slope(&[linear_fast[0], linear_fast[2]])
        );
    }
}

/// ns per `rhs` and `rhs_vjp` A/B, and the tape-share estimate.
#[test]
#[ignore]
fn p9_rhs() {
    for (shape, n_age) in P9_CELLS {
        let Some(c) = load_p9(shape, n_age) else {
            eprintln!("skipping {}: parity/refs lacks the case", shape.case());
            continue;
        };
        let key = format!("{} {n_age}", label(shape));
        let ((fwd_r, vjp_r), (fwd_f, vjp_f)) = time_rhs_ab(&c);
        let ((med_r, _), (med_f, _), st) = time_gradient_ab(&c);
        println!(
            "PERF rhs {key} ref_fwd_ns {fwd_r:.0} ref_vjp_ns {vjp_r:.0} \
             fast_fwd_ns {fwd_f:.0} fast_vjp_ns {vjp_f:.0} \
             fwd_speedup {:.3} vjp_speedup {:.3}",
            fwd_r / fwd_f,
            vjp_r / vjp_f
        );
        // Corrected formula (perf-baseline.md): drop the forward sweeps already inside each
        // reverse (`rhs_vjp` / `save_vjp` recompute).
        let share = |fwd: f64, vjp: f64, grad_ms: f64| {
            let grad_ns = grad_ms * 1e6;
            (fwd * (st.forward() - st.reverse()) as f64 + vjp * st.reverse() as f64) / grad_ns
        };
        println!(
            "PERF tape_share {key} ref_no_double {:.3} fast_no_double {:.3} \
             ref_grad_ms {med_r:.3} fast_grad_ms {med_f:.3}",
            share(fwd_r, vjp_r, med_r),
            share(fwd_f, vjp_f, med_f)
        );
    }
}
