//! Card A0 (performance track, `docs/specs/perf-phase-a.md`): the Rust-only baseline for one P9
//! gradient and for one right-hand-side evaluation.
//!
//! All tests are `#[ignore]`: they are timings, not checks. They print parseable lines,
//! `PERF <key> <values...>`, and skip with a message when `parity/refs` lacks the P9 cases.
//!
//! * `p9_scaling`: ms per gradient (prepare, `run_with_tape`, `vjp` with all-ones save
//!   cotangents) for P9-linear at n_age 4, 8 and 16 and P9-smooth at 16, the solver statistics,
//!   the derived sweep counts, and the log-log slope of gradient time against state count.
//! * `p9_rhs`: ns per `rhs` and per `rhs_vjp`, and the tape-share estimate
//!   `(fwd_ns x forward sweeps + vjp_ns x reverse sweeps) / gradient_ns`.
//!
//! With `--features tape-profile` each `p9_scaling` cell also prints the per-instruction-kind
//! profile and the share of gradient wall time spent inside the instruction timers, before and
//! after removing the timers' own cost. Profiled timings are never a bench: the timers inflate
//! small instructions.
//!
//! Run (perf-track section 3.2): build with `scripts/laptop.sh test --release -p summer4-model
//! --test perf_p9 --no-run`, then `LAPTOP_BENCH=1 scripts/laptop.sh test --release -p
//! summer4-model --test perf_p9 -- --ignored --nocapture --test-threads=1`.
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use indexmap::IndexMap;
use summer4_expr::ExtraParams;
use summer4_model::{CompileOptions, PlanOptions, RunSpec, SavePlan, SavedModel};
use summer4_parity::npz::open_case;
use summer4_parity::outputs::{run_params, tsit5_run};
use summer4_parity::p9::{BetaShape, p9};
use summer4_parity::plans::{comp, flow_mass};
use summer4_solve::{OdeSystem, OdeVjp};

const WARMUPS: usize = 3;
const TIMED: usize = 30;
const RHS_BATCHES: usize = 20;
const RHS_BATCH: usize = 100;

/// `(shape, n_age)` of the baseline cells.
const CELLS: [(BetaShape, usize); 4] = [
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

/// One P9 cell: the saved model, parameters and run spec from the export's first run.
struct Cell {
    sm: SavedModel,
    p: Vec<f64>,
    spec: RunSpec,
    n_states: usize,
}

fn load(shape: BetaShape, n_age: usize) -> Option<Cell> {
    // The parameter names and the run are the same at every n_age (spec A0).
    let (meta, _npz) = open_case(shape.case())?;
    let run = &meta["runs"][0];
    let (spec, _) = tsit5_run(run);
    let cm = p9(shape, n_age)
        .compile(&CompileOptions::default())
        .unwrap();
    let days: Vec<f64> = (0..=210).map(f64::from).collect();
    let plan = SavePlan::everything()
        .with("compartments", comp(None))
        .with("onset", flow_mass("onset"))
        .grid(&days);
    let sm = cm.plan_saves(&plan, &PlanOptions::default()).unwrap();
    let p = sm
        .params()
        .flatten(&run_params(run), ExtraParams::Ignore)
        .unwrap();
    let n_states = sm.prepare(&p, None).unwrap().y0().len();
    Some(Cell {
        sm,
        p,
        spec,
        n_states,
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

/// One gradient with all-ones save cotangents.
fn gradient(c: &Cell, s_bar: &SBar) {
    let prep = c.sm.prepare(&c.p, None).unwrap();
    let (raw, rt) = c.sm.run_with_tape(prep, &c.spec).unwrap();
    black_box(&raw);
    black_box(c.sm.vjp(&rt, s_bar, &[]).unwrap());
}

/// One run for the statistics and the all-ones cotangents.
fn probe(c: &Cell) -> (SBar, GradStats) {
    let prep = c.sm.prepare(&c.p, None).unwrap();
    let (raw, _rt) = c.sm.run_with_tape(prep, &c.spec).unwrap();
    let s_bar: SBar = raw
        .saves
        .iter()
        .map(|(k, s)| (k.clone(), vec![1.0; s.values.len()]))
        .collect();
    let st = GradStats {
        accepted: raw.stats.accepted,
        rejected: raw.stats.rejected,
        rhs_evals: raw.stats.rhs_evals,
        saves: raw.saves["compartments"].ts.len(),
    };
    (s_bar, st)
}

/// Median and min ms per gradient over `TIMED` calls after `WARMUPS`, plus the run statistics.
fn time_gradient(c: &Cell) -> (f64, f64, GradStats) {
    let (s_bar, st) = probe(c);
    for _ in 0..WARMUPS {
        gradient(c, &s_bar);
    }
    let mut ms = Vec::with_capacity(TIMED);
    for _ in 0..TIMED {
        let t0 = Instant::now();
        gradient(c, &s_bar);
        ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let min = ms.iter().copied().fold(f64::INFINITY, f64::min);
    (median(&mut ms), min, st)
}

/// Median ns per call of `f` over `RHS_BATCHES` batches of `RHS_BATCH` calls, after warm-up.
fn time_calls(mut f: impl FnMut()) -> f64 {
    for _ in 0..WARMUPS * RHS_BATCH {
        f();
    }
    let mut ns = Vec::with_capacity(RHS_BATCHES);
    for _ in 0..RHS_BATCHES {
        let t0 = Instant::now();
        for _ in 0..RHS_BATCH {
            f();
        }
        ns.push(t0.elapsed().as_secs_f64() * 1e9 / RHS_BATCH as f64);
    }
    median(&mut ns)
}

/// Median ns per `rhs` and per `rhs_vjp` at `t = 50`, `y = y0`.
fn time_rhs(c: &Cell) -> (f64, f64) {
    let prep = c.sm.prepare(&c.p, None).unwrap();
    let y = prep.y0().to_vec();
    let n = y.len();
    let mut ws = prep.workspace();
    let mut dy = vec![0.0; n];
    let fwd = time_calls(|| {
        prep.rhs(&mut ws, 50.0, &y, &mut dy);
        black_box(&dy);
    });
    let v = vec![1.0; n];
    let mut y_bar = vec![0.0; n];
    let mut p_bar = vec![0.0; prep.n_params()];
    let vjp = time_calls(|| {
        prep.rhs_vjp(&mut ws, 50.0, &y, &v, &mut y_bar, &mut p_bar);
        black_box((&y_bar, &p_bar));
    });
    (fwd, vjp)
}

/// Per-kind profile of 20 gradients, and the share of wall time inside the instruction timers.
#[cfg(feature = "tape-profile")]
fn profile_gradient(c: &Cell, key: &str) {
    use summer4_model::tape::profile;
    let (s_bar, _) = probe(c);
    for _ in 0..WARMUPS {
        gradient(c, &s_bar);
    }
    let reps = 20u64;
    profile::reset();
    let t0 = Instant::now();
    for _ in 0..reps {
        gradient(c, &s_bar);
    }
    let wall_ns = t0.elapsed().as_secs_f64() * 1e9 / reps as f64;
    let mut rows = profile::snapshot();
    rows.sort_by_key(|r| std::cmp::Reverse(r.fwd_ns + r.rev_ns));
    let calls: u64 = rows.iter().map(|r| r.fwd_calls + r.rev_calls).sum();
    let instr_ns: u64 = rows.iter().map(|r| r.fwd_ns + r.rev_ns).sum();
    // The cost of one timed region: two `Instant::now()` calls around an empty body.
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

/// Gradient time, solver statistics, sweep counts, and the slope over n_age 4, 8, 16.
#[test]
#[ignore]
fn p9_scaling() {
    let mut linear = Vec::new();
    for (shape, n_age) in CELLS {
        let Some(c) = load(shape, n_age) else {
            eprintln!("skipping {}: parity/refs lacks the case", shape.case());
            continue;
        };
        let key = format!("{} {n_age}", label(shape));
        let (med, min, st) = time_gradient(&c);
        println!(
            "PERF grad {key} states {} median_ms {med:.3} min_ms {min:.3}",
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
        if shape == BetaShape::Linear {
            linear.push((c.n_states as f64, med));
        }
        #[cfg(feature = "tape-profile")]
        profile_gradient(&c, &key);
    }
    if linear.len() == 3 {
        println!(
            "PERF slope linear n_age 4-8-16 {:.3}",
            loglog_slope(&linear)
        );
        println!(
            "PERF slope linear n_age 8-16 {:.3}",
            loglog_slope(&linear[1..])
        );
    }
}

/// ns per `rhs` and `rhs_vjp`, and the tape-share estimate.
#[test]
#[ignore]
fn p9_rhs() {
    for (shape, n_age) in CELLS {
        let Some(c) = load(shape, n_age) else {
            eprintln!("skipping {}: parity/refs lacks the case", shape.case());
            continue;
        };
        let key = format!("{} {n_age}", label(shape));
        let (fwd, vjp) = time_rhs(&c);
        let (med, _min, st) = time_gradient(&c);
        println!("PERF rhs {key} fwd_ns {fwd:.0} vjp_ns {vjp:.0}");
        let grad_ns = med * 1e6;
        // The spec's formula. `rhs_vjp` includes its own forward recompute, so it counts the 7
        // stage recomputes per accepted step (and one per save) twice.
        let spec_formula = (fwd * st.forward() as f64 + vjp * st.reverse() as f64) / grad_ns;
        // Without the double count: the forward sweeps that `rhs_vjp` and `save_vjp` contain are
        // taken out of the forward count.
        let no_double =
            (fwd * (st.forward() - st.reverse()) as f64 + vjp * st.reverse() as f64) / grad_ns;
        println!(
            "PERF tape_share {key} spec_formula {spec_formula:.3} no_double_count {no_double:.3} grad_ms {med:.3}"
        );
    }
}
