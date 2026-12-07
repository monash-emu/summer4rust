//! Card R9b, decision 0005 item 5, spec p9 section 3.2: importance-weight the summer4 posterior
//! draws of `P9_linear` / `P9_smooth` by `delta = logp_rust - logp_jax`, with
//! `logp_rust = logp_prior + ll_rust`. The IS efficiency must be at least 0.99 and every site's
//! weighted posterior mean may shift by at most 0.05 posterior sd.
//!
//! Reads `parity/refs/posterior/<case>.json` and `<case>_draws.npz` (card X3b) and skips with a
//! message when they are absent. 1,000 solves per case: run with `--release` (about 10-30 s; a
//! debug build takes several minutes). Run with `-- --nocapture` for the numbers.

#[path = "common/p9.rs"]
mod p9;

use std::fs::File;

use ndarray_npy::NpzReader;
use summer4_outputs::likelihood::LogLikStatus;

fn draws(key: &str, npz: &mut NpzReader<File>) -> Vec<f64> {
    let a: ndarray::ArrayD<f64> = npz.by_name(key).unwrap_or_else(|e| panic!("{key}: {e}"));
    a.iter().copied().collect()
}

/// `case` is the Rust case; `post_case` names the summer4 posterior files (`P9_linear_jumps`
/// is judged against summer4's jumps-off `P9_linear` posterior: inference must not change).
fn check(case: &str, post_case: &str) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../parity/refs/posterior");
    let Ok(f) = File::open(dir.join(format!("{post_case}_draws.npz"))) else {
        eprintln!("skipping: parity/refs/posterior/{post_case}_draws.npz is absent");
        return;
    };
    let Ok(json) = std::fs::read_to_string(dir.join(format!("{post_case}.json"))) else {
        eprintln!("skipping: parity/refs/posterior/{post_case}.json is absent");
        return;
    };
    let Some(c) = p9::load(case) else { return };
    let mut npz = NpzReader::new(f).unwrap();
    let post: serde_json::Value = serde_json::from_str(&json).unwrap();
    let cols: Vec<Vec<f64>> = c.sites.iter().map(|s| draws(s, &mut npz)).collect();
    let prior = draws("logp_prior", &mut npz);
    let lik_jax = draws("logp_lik", &mut npz);
    let jax = draws("logp_jax", &mut npz);
    let truth = draws("logp_lik_truth", &mut npz);
    let n = prior.len();
    assert!(n >= 500, "{case}: only {n} draws");
    assert!(cols.iter().all(|v| v.len() == n) && [jax.len(), lik_jax.len(), truth.len()] == [n; 3]);

    let p = c.problem(c.spec.clone());
    let mut delta = Vec::with_capacity(n);
    let (mut max_lik_diff, mut e_rust, mut e_jax) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let theta: Vec<f64> = cols.iter().map(|v| v[i]).collect();
        let ll = p.log_likelihood(&theta).unwrap();
        assert_eq!(ll.status, LogLikStatus::Ok, "{case}: draw {i}");
        delta.push(prior[i] + ll.value - jax[i]);
        max_lik_diff = max_lik_diff.max((ll.value - lik_jax[i]).abs());
        e_rust = e_rust.max((ll.value - truth[i]).abs());
        e_jax = e_jax.max((lik_jax[i] - truth[i]).abs());
    }
    let m = delta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = delta.iter().map(|d| (d - m).exp()).collect();
    let sw: f64 = w.iter().sum();
    let sw2: f64 = w.iter().map(|x| x * x).sum();
    let eff = sw * sw / (n as f64 * sw2);
    let dmax = delta.iter().fold(0.0f64, |a, d| a.max(d.abs()));
    println!(
        "{case} inference check over {n} draws: IS efficiency {eff:.8}, max |delta| {dmax:.3e}, \
         max |ll_rust - ll_jax| {max_lik_diff:.3e}, max error vs truth: rust {e_rust:.3e}, summer4 {e_jax:.3e}"
    );
    let mut worst = 0.0f64;
    for (s, x) in c.sites.iter().zip(&cols) {
        let sd = post["sites"][s.as_str()]["sd"].as_f64().unwrap();
        let mean = x.iter().sum::<f64>() / n as f64;
        let wmean = w.iter().zip(x).map(|(a, b)| a * b).sum::<f64>() / sw;
        let shift = (wmean - mean) / sd;
        println!("  {s:<11} mean shift {shift:+.3e} sd (posterior sd {sd:.4e})");
        worst = worst.max(shift.abs());
        assert!(
            shift.abs() <= 0.05,
            "{case}/{s}: mean shift {shift} sd > 0.05"
        );
    }
    println!("  worst |shift| {worst:.3e} sd");
    assert!(eff >= 0.99, "{case}: IS efficiency {eff} < 0.99");
}

#[test]
fn p9_linear_inference_is_unchanged() {
    check("P9_linear", "P9_linear");
}

#[test]
fn p9_smooth_inference_is_unchanged() {
    check("P9_smooth", "P9_smooth");
}

/// Rust with jump times (the default, `Auto`) against summer4's `P9_linear` posterior draws:
/// `delta = logp_rust(jumps) - logp_jax`.
#[test]
fn p9_linear_jumps_inference_is_unchanged() {
    check("P9_linear_jumps", "P9_linear");
}

/// Card X3 (spec cumulative-outputs.md section 6.5, informational): the exact observation mode
/// against `Trapezoid` for `P9_linear_jumps` over summer4's `P9_linear` posterior draws,
/// `delta = ll_exact - ll_trapezoid` per draw. Prints the IS efficiency, max `|delta|` and the
/// weighted mean shift of every site in posterior sd (the formulas of `check`); asserts only that
/// every solve succeeds. The posteriors may differ legitimately; card X5 reports the numbers.
#[test]
fn p9_exact_vs_trapezoid_report() {
    use summer4_expr::ParamPath;
    use summer4_outputs::{Observation, ProblemBuilder};
    let case = "P9_linear_jumps";
    let post_case = "P9_linear";
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../parity/refs/posterior");
    let Ok(f) = File::open(dir.join(format!("{post_case}_draws.npz"))) else {
        eprintln!("skipping: parity/refs/posterior/{post_case}_draws.npz is absent");
        return;
    };
    let Ok(json) = std::fs::read_to_string(dir.join(format!("{post_case}.json"))) else {
        eprintln!("skipping: parity/refs/posterior/{post_case}.json is absent");
        return;
    };
    let Some(c) = p9::load(case) else { return };
    let mut npz = NpzReader::new(f).unwrap();
    let post: serde_json::Value = serde_json::from_str(&json).unwrap();
    let cols: Vec<Vec<f64>> = c.sites.iter().map(|s| draws(s, &mut npz)).collect();
    let n = cols[0].len();
    assert!(n >= 500, "{case}: only {n} draws");
    assert!(cols.iter().all(|v| v.len() == n));

    let build = |mode: Observation| {
        ProblemBuilder::new(&c.cm, c.spec.clone())
            .outputs(&c.set)
            .observation(mode)
            .targets(&c.targets)
            .free(c.sites.iter().map(|s| ParamPath::from_name(s)).collect())
            .build()
            .unwrap()
    };
    let (exact, trap) = (build(Observation::Exact), build(Observation::Trapezoid));
    let mut delta = Vec::with_capacity(n);
    for i in 0..n {
        let theta: Vec<f64> = cols.iter().map(|v| v[i]).collect();
        let (e, t) = (
            exact.log_likelihood(&theta).unwrap(),
            trap.log_likelihood(&theta).unwrap(),
        );
        assert_eq!(e.status, LogLikStatus::Ok, "{case}: exact draw {i}");
        assert_eq!(t.status, LogLikStatus::Ok, "{case}: trapezoid draw {i}");
        delta.push(e.value - t.value);
    }
    let m = delta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = delta.iter().map(|d| (d - m).exp()).collect();
    let sw: f64 = w.iter().sum();
    let sw2: f64 = w.iter().map(|x| x * x).sum();
    let eff = sw * sw / (n as f64 * sw2);
    let dmax = delta.iter().fold(0.0f64, |a, d| a.max(d.abs()));
    println!(
        "{case} exact vs trapezoid over {n} draws: IS efficiency {eff:.8}, max |delta| {dmax:.3e}"
    );
    let mut worst = 0.0f64;
    for (s, x) in c.sites.iter().zip(&cols) {
        let sd = post["sites"][s.as_str()]["sd"].as_f64().unwrap();
        let mean = x.iter().sum::<f64>() / n as f64;
        let wmean = w.iter().zip(x).map(|(a, b)| a * b).sum::<f64>() / sw;
        let shift = (wmean - mean) / sd;
        println!("  {s:<11} mean shift {shift:+.3e} sd (posterior sd {sd:.4e})");
        worst = worst.max(shift.abs());
    }
    println!("  worst |shift| {worst:.3e} sd");
}

/// Card D1c E5 (perf-phase-d.md section 5.6): same IS check under a frozen step grid recorded
/// at the mean of the summer4 posterior draws.
#[test]
fn p9_linear_jumps_grid_inference_is_unchanged() {
    let case = "P9_linear_jumps";
    let post_case = "P9_linear";
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../parity/refs/posterior");
    let Ok(f) = File::open(dir.join(format!("{post_case}_draws.npz"))) else {
        eprintln!("skipping: parity/refs/posterior/{post_case}_draws.npz is absent");
        return;
    };
    let Ok(json) = std::fs::read_to_string(dir.join(format!("{post_case}.json"))) else {
        eprintln!("skipping: parity/refs/posterior/{post_case}.json is absent");
        return;
    };
    let Some(c) = p9::load(case) else { return };
    let mut npz = NpzReader::new(f).unwrap();
    let post: serde_json::Value = serde_json::from_str(&json).unwrap();
    let cols: Vec<Vec<f64>> = c.sites.iter().map(|s| draws(s, &mut npz)).collect();
    let prior = draws("logp_prior", &mut npz);
    let lik_jax = draws("logp_lik", &mut npz);
    let jax = draws("logp_jax", &mut npz);
    let truth = draws("logp_lik_truth", &mut npz);
    let n = prior.len();
    assert!(n >= 500, "{case}: only {n} draws");
    assert!(cols.iter().all(|v| v.len() == n) && [jax.len(), lik_jax.len(), truth.len()] == [n; 3]);

    let theta_mean: Vec<f64> = cols
        .iter()
        .map(|v| v.iter().sum::<f64>() / n as f64)
        .collect();
    let p = c.problem(c.spec.clone());
    let grid = p.record_step_grid(&theta_mean, 1.0).unwrap();
    p.set_step_grid(Some(grid));

    let mut delta = Vec::with_capacity(n);
    let (mut max_lik_diff, mut e_rust, mut e_jax) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let theta: Vec<f64> = cols.iter().map(|v| v[i]).collect();
        let ll = p.log_likelihood(&theta).unwrap();
        assert_eq!(ll.status, LogLikStatus::Ok, "{case}: draw {i}");
        delta.push(prior[i] + ll.value - jax[i]);
        max_lik_diff = max_lik_diff.max((ll.value - lik_jax[i]).abs());
        e_rust = e_rust.max((ll.value - truth[i]).abs());
        e_jax = e_jax.max((lik_jax[i] - truth[i]).abs());
    }
    let m = delta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = delta.iter().map(|d| (d - m).exp()).collect();
    let sw: f64 = w.iter().sum();
    let sw2: f64 = w.iter().map(|x| x * x).sum();
    let eff = sw * sw / (n as f64 * sw2);
    let dmax = delta.iter().fold(0.0f64, |a, d| a.max(d.abs()));
    let gs = p.grid_stats();
    println!(
        "{case} grid inference check over {n} draws: IS efficiency {eff:.8}, max |delta| {dmax:.3e}, \
         max |ll_rust - ll_jax| {max_lik_diff:.3e}, max error vs truth: rust {e_rust:.3e}, summer4 {e_jax:.3e}; \
         grid_stats calls={} calls_over_tol={} max_err_norm={}",
        gs.calls, gs.calls_over_tol, gs.max_err_norm
    );
    let mut worst = 0.0f64;
    for (s, x) in c.sites.iter().zip(&cols) {
        let sd = post["sites"][s.as_str()]["sd"].as_f64().unwrap();
        let mean = x.iter().sum::<f64>() / n as f64;
        let wmean = w.iter().zip(x).map(|(a, b)| a * b).sum::<f64>() / sw;
        let shift = (wmean - mean) / sd;
        println!("  {s:<11} mean shift {shift:+.3e} sd (posterior sd {sd:.4e})");
        worst = worst.max(shift.abs());
        assert!(
            shift.abs() <= 0.05,
            "{case}/{s}: mean shift {shift} sd > 0.05"
        );
    }
    println!("  worst |shift| {worst:.3e} sd");
    assert!(eff >= 0.99, "{case}: IS efficiency {eff} < 0.99");
}
