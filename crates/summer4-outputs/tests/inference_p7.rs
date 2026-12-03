//! Decision 0005, item 5: importance-weight the summer4 posterior draws of P7 by
//! `delta = logp_rust - logp_jax`. The IS efficiency must be at least 0.99 and the weighted
//! posterior mean may shift by at most 0.05 posterior sd. Run with `-- --nocapture`.

mod common;

use std::fs::File;

use common::load_p7;
use ndarray_npy::NpzReader;

fn draws(key: &str, npz: &mut NpzReader<File>) -> Vec<f64> {
    let a: ndarray::ArrayD<f64> = npz.by_name(key).unwrap_or_else(|e| panic!("{key}: {e}"));
    a.iter().copied().collect()
}

#[test]
fn p7_inference_is_unchanged() {
    let Some(p7) = load_p7() else { return };
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../parity/refs/posterior");
    let Ok(f) = File::open(dir.join("P7_draws.npz")) else {
        eprintln!("skipping: parity/refs/posterior/P7_draws.npz is absent");
        return;
    };
    let mut npz = NpzReader::new(f).unwrap();
    let theta = draws("contact_rate", &mut npz);
    let prior = draws("logp_prior", &mut npz);
    let lik_jax = draws("logp_lik", &mut npz);
    let jax = draws("logp_jax", &mut npz);
    let truth = draws("logp_lik_truth", &mut npz);
    let n = theta.len();
    assert!(n >= 1000 && [prior.len(), jax.len(), lik_jax.len(), truth.len()] == [n; 4]);
    let post: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("P7.json")).unwrap()).unwrap();
    let sd = post["sites"]["contact_rate"]["sd"].as_f64().unwrap();

    let t = p7.poisson_targets();
    let p = p7.problem(&t, p7.spec.clone());
    // logp_rust = logp_prior (numpyro) + the Rust log-likelihood: constrained space, no Jacobian.
    let mut delta = Vec::with_capacity(n);
    let (mut max_lik_diff, mut e_rust, mut e_jax) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let ll = p.log_likelihood(&theta[i..=i]).unwrap();
        assert_eq!(ll.status, summer4_outputs::likelihood::LogLikStatus::Ok);
        let logp_rust = prior[i] + ll.value;
        delta.push(logp_rust - jax[i]);
        max_lik_diff = max_lik_diff.max((ll.value - lik_jax[i]).abs());
        e_rust = e_rust.max((ll.value - truth[i]).abs());
        e_jax = e_jax.max((lik_jax[i] - truth[i]).abs());
    }
    let m = delta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = delta.iter().map(|d| (d - m).exp()).collect();
    let sw: f64 = w.iter().sum();
    let sw2: f64 = w.iter().map(|x| x * x).sum();
    let eff = sw * sw / (n as f64 * sw2);
    let mean = theta.iter().sum::<f64>() / n as f64;
    let wmean = w.iter().zip(&theta).map(|(a, b)| a * b).sum::<f64>() / sw;
    let shift = (wmean - mean) / sd;
    let dmax = delta.iter().fold(0.0f64, |a, d| a.max(d.abs()));
    println!(
        "P7 inference check over {n} draws: IS efficiency {eff:.8}, mean shift {shift:.3e} sd \
         (posterior sd {sd:.4e}), max |delta| {dmax:.3e}, max |ll_rust - ll_jax| {max_lik_diff:.3e}, \
         max error vs truth: rust {e_rust:.3e}, summer4 {e_jax:.3e}"
    );
    assert!(eff >= 0.99, "IS efficiency {eff} < 0.99");
    assert!(shift.abs() <= 0.05, "mean shift {shift} sd > 0.05");
}
