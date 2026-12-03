//! Correctness probes P-a, P-b, P-c. Prints one line per check and exits non-zero on any failure.
//! (A plain binary rather than `cargo test`: fat LTO, which Enzyme needs, applies reliably to
//! binaries.)
use enzyme_probe::generic::GenericCase;
use enzyme_probe::patterns::*;
use enzyme_probe::reuse::{reuse_test, Case, Mode};
use enzyme_probe::rng::Rng;
use enzyme_probe::sir::{self, Net, SirCase, Ws};
use enzyme_probe::rel_err;

struct Report {
    fails: usize,
}

impl Report {
    fn check(&mut self, name: &str, ok: bool, detail: String) {
        if !ok {
            self.fails += 1;
        }
        println!("[{}] {name}: {detail}", if ok { "PASS" } else { "FAIL" });
    }
    fn info(&self, name: &str, detail: String) {
        println!("[INFO] {name}: {detail}");
    }
}

fn nan_to_inf(e: f64) -> f64 {
    if e.is_nan() { f64::INFINITY } else { e }
}

/// P-a: Enzyme vs hand-written vs central finite differences at random points.
fn probe_a(rep: &mut Report) {
    let net = Net::new();
    let mut ws = Ws::new();
    let mut rng = Rng(0x5EED_0001);
    let (mut p, mut y) = (vec![0.0; sir::NP], vec![0.0; sir::NS]);
    let mut ct = vec![0.0; sir::NS];
    let (mut worst_eh, mut worst_ef, mut worst_hf) = (0.0f64, 0.0f64, 0.0f64);
    let n = 200;
    for _ in 0..n {
        let t = sir::random_inputs(&mut rng, &mut p, &mut y);
        for v in ct.iter_mut() {
            *v = rng.range(-1.0, 1.0);
        }
        let (mut hp, mut hy) = (vec![0.0; sir::NP], vec![0.0; sir::NS]);
        sir::vjp_hand(t, &p, &y, &ct, &mut hp, &mut hy, &net);
        let (mut ep, mut ey) = (vec![0.0; sir::NP], vec![0.0; sir::NS]);
        sir::vjp_enzyme(t, &p, &y, &ct, &mut ep, &mut ey, &net, &mut ws);
        let (fp, fy) = sir::vjp_fd(t, &p, &y, &ct, &net);
        let m = |a: f64, b: f64| nan_to_inf(a).max(nan_to_inf(b));
        worst_eh = worst_eh.max(m(rel_err(&ep, &hp), rel_err(&ey, &hy)));
        worst_ef = worst_ef.max(m(rel_err(&ep, &fp), rel_err(&ey, &fy)));
        worst_hf = worst_hf.max(m(rel_err(&hp, &fp), rel_err(&hy, &fy)));
    }
    rep.check(
        "P-a Enzyme vs hand",
        worst_eh < 1e-11,
        format!("worst scaled error {worst_eh:.2e} over {n} random points (tol 1e-11)"),
    );
    rep.check(
        "P-a Enzyme vs central FD",
        worst_ef < 1e-5,
        format!("worst scaled error {worst_ef:.2e} (tol 1e-5)"),
    );
    rep.check(
        "P-a hand vs central FD (sanity of the oracle)",
        worst_hf < 1e-5,
        format!("worst scaled error {worst_hf:.2e} (tol 1e-5)"),
    );
}

fn run_reuse(rep: &mut Report, case: &mut dyn Case, calls: usize) {
    for (mode, label) in [(Mode::ZeroEach, "zero shadows each call"), (Mode::NoZero, "never zero (accumulation)")] {
        let r = reuse_test(case, calls, mode, 0xA11CE);
        let name = format!("P-b3 reuse x{calls}, {label}, {}", case.name());
        let detail = match r.first_fail {
            None => format!("max err {:.2e}, nan calls {}, seed nonzero after {} calls", r.max_err, r.nan_calls, r.seed_nonzero_calls),
            Some((c, e)) => format!(
                "FIRST FAILURE at call {c} (err {e:.2e}); max err {:.2e}, nan calls {}, seed nonzero after {} calls",
                r.max_err, r.nan_calls, r.seed_nonzero_calls
            ),
        };
        rep.check(&name, r.first_fail.is_none() && r.nan_calls == 0, detail);
    }
}

/// Single-point check of a Case against its hand VJP over many random points.
fn run_case(rep: &mut Report, case: &mut dyn Case, label: &str, tol: f64) {
    let r = reuse_test(case, 20_000, Mode::ZeroEach, 0xBEEF);
    let detail = match r.first_fail {
        None => format!("max scaled err {:.2e} over 20000 random points (tol {tol:.0e}); nan {}", r.max_err, r.nan_calls),
        Some((c, e)) => format!("first failure call {c} err {e:.2e}; max {:.2e}; nan {}", r.max_err, r.nan_calls),
    };
    rep.check(label, r.max_err < tol && r.nan_calls == 0, detail);
}

fn probe_b(rep: &mut Report) {
    // (1) global statics
    run_case(rep, &mut TabCase::new(true), "P-b1 global static tables vs hand", 1e-12);
    run_case(rep, &mut TabCase::new(false), "P-b1 tables as Const slices vs hand", 1e-12);
    // (2) branching on t
    run_case(rep, &mut InterpCase::new(false), "P-b2 interp (static tables) vs hand, incl. t before/after/on knots", 1e-12);
    // 1e-10, not 1e-12: the knot-value gradient is a signed sum of 32 terms whose cancellation
    // makes the scaled error depend on summation order (Enzyme and the hand code sum differently).
    run_case(rep, &mut InterpCase::new(true), "P-b2 interp (differentiated knot values) vs hand", 1e-10);
    // (5) memcpy-style copies inside the differentiated function
    run_case(rep, &mut enzyme_probe::memcpy::CopyCase::new(), "P-b5 copy_from_slice / array copies inside the fn vs hand", 1e-12);
    // d/dt through the branch with t Active
    let mut rng = Rng(77);
    let mut worst = 0.0f64;
    let mut worst_t = 0.0;
    let mut grid: Vec<f64> = (0..2000).map(|_| rng.range(-2.0, KNOTS[NK - 1] + 3.0)).collect();
    grid.extend_from_slice(&KNOTS);
    for &t in &grid {
        let (prim, slope) = interp_t_enzyme(t);
        let e = nan_to_inf((slope - interp_slope(t)).abs()).max(nan_to_inf((prim - interp(&KNOTS, &VALS, t)).abs()));
        if e > worst {
            worst = e;
            worst_t = t;
        }
    }
    rep.check(
        "P-b2 d interp/dt, t as Active (slope through the branch)",
        worst < 1e-12,
        format!("worst abs err {worst:.2e} at t={worst_t:.4} over {} points incl. knots", grid.len()),
    );
    // (3) shadow reuse, 1e5 calls
    let calls = 100_000;
    run_reuse(rep, &mut SirCase::new(), calls);
    run_reuse(rep, &mut InterpCase::new(false), calls);
    run_reuse(rep, &mut InterpCase::new(true), calls);
    run_reuse(rep, &mut TabCase::new(true), calls);
    // (4) Active vs Duplicated scalars
    let mut rng = Rng(99);
    let (mut w_act, mut w_ref, mut w_prim) = (0.0f64, 0.0f64, 0.0f64);
    for _ in 0..500 {
        let x: Vec<f64> = (0..16).map(|_| rng.range(-2.0, 2.0)).collect();
        let (a, b) = (rng.range(-2.0, 2.0), rng.range(-3.0, 3.0));
        let (da, db, dx) = g_hand(a, b, &x);
        let mut want = vec![da, db];
        want.extend_from_slice(&dx);
        let mut prim_want = 0.0;
        for xi in &x {
            prim_want += a * xi * xi + b.sin() * xi;
        }
        for which in 0..2 {
            let (prim, ea, eb, edx) = if which == 0 { g_act_enzyme(a, b, &x) } else { g_ref_enzyme(a, b, &x) };
            let mut got = vec![ea, eb];
            got.extend_from_slice(&edx);
            let e = nan_to_inf(rel_err(&got, &want));
            if which == 0 {
                w_act = w_act.max(e);
            } else {
                w_ref = w_ref.max(e);
            }
            w_prim = w_prim.max((prim - prim_want).abs() / prim_want.abs().max(1.0));
        }
    }
    rep.check("P-b4 scalars Active (by value) vs hand", w_act < 1e-12, format!("worst scaled err {w_act:.2e}"));
    rep.check("P-b4 scalars Duplicated (by reference) vs hand", w_ref < 1e-12, format!("worst scaled err {w_ref:.2e}"));
    rep.check("P-b4 primal value returned by the derivative function", w_prim < 1e-12, format!("worst rel err {w_prim:.2e}"));
    let mut w = 0.0f64;
    for _ in 0..500 {
        let y: Vec<f64> = (0..8).map(|_| rng.range(-2.0, 2.0)).collect();
        let ct: Vec<f64> = (0..8).map(|_| rng.range(-1.0, 1.0)).collect();
        let t = rng.range(-3.0, 3.0);
        let (dt, dy) = f_t_enzyme(t, &y, &ct);
        let (hdt, hdy) = f_t_hand(t, &y, &ct);
        w = w.max(nan_to_inf((dt - hdt).abs() / hdt.abs().max(1.0))).max(nan_to_inf(rel_err(&dy, &hdy)));
    }
    rep.check("P-b4 unit-returning fn with Active t, Duplicated out vs hand", w < 1e-12, format!("worst err {w:.2e}"));
}

fn probe_c(rep: &mut Report) {
    run_case(rep, &mut GenericCase::new(false), "P-c generic over Scalar, monomorphised to f64 vs hand", 1e-12);
    #[cfg(feature = "generic-direct")]
    run_case(rep, &mut GenericCase::new(true), "P-c #[autodiff_reverse] directly on generic fn vs hand", 1e-12);
    #[cfg(not(feature = "generic-direct"))]
    rep.info("P-c directly annotated generic fn", "not built (enable feature generic-direct)".into());
}

fn main() {
    let mut rep = Report { fails: 0 };
    rep.info("config", format!("states {}, params {}, edges {}", sir::NS, sir::NP, sir::E));
    probe_a(&mut rep);
    probe_b(&mut rep);
    probe_c(&mut rep);
    println!("failures: {}", rep.fails);
    if rep.fails > 0 {
        std::process::exit(1);
    }
}
