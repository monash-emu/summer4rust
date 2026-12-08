//! Card N2 / N5: ignored full P9-linear-with-jumps NUTS run (section 7 of the native-nuts spec).
//!
//! Build-checked with the crate tests; run explicitly with
//! `cargo test -p summer4-infer --release --test nuts_p9 -- --ignored --nocapture`.

#[path = "common/mod.rs"]
mod common;

use std::sync::Arc;

use summer4_infer::{Init, Mass, NutsOptions, Posterior, sample};
use summer4_outputs::Observation;

use common::p9::load;
use common::{p9_problem, p9_sites};
use summer4_parity::npz::open_case;

#[test]
#[ignore = "full P9 NUTS run (600+800, 4 chains); run with --ignored --nocapture"]
fn nuts_p9_linear_jumps_full() {
    let case = "P9_linear_jumps";
    let Some(c) = load(case) else {
        eprintln!("skipping: parity/refs lacks {case}");
        return;
    };
    let Some((meta, _)) = open_case(case) else {
        eprintln!("skipping: could not reopen {case} meta");
        return;
    };
    let beta0 = meta["p9"]["BETA0_TRUE"].as_f64().unwrap();
    let phi = meta["p9"]["constants"]["PHI_TRUE"].as_f64().unwrap();

    let problem = Arc::new(p9_problem(&c, c.spec.clone(), Observation::Exact));
    let post = Arc::new(Posterior::new(problem, p9_sites(beta0, phi)).unwrap());
    let mut opts = NutsOptions::default();
    opts.num_warmup = 600;
    opts.num_samples = 800;
    opts.num_chains = 4;
    opts.max_tree_depth = 8;
    opts.target_accept = 0.95;
    opts.mass = Mass::LowRank;
    opts.init = Init::PriorMedian { num_samples: 15 };
    opts.seed = 0;
    let samples = sample(&post, &opts).expect("sample");
    let dim = samples.names.len();
    let n = samples.num_samples;
    let n_chains = samples.num_chains;

    println!(
        "P9_linear_jumps native NUTS: {n_chains} chains × {n} draws, wall {:.1} s",
        samples.wall_seconds
    );
    for (ch, &ge) in samples.gradient_evals.iter().enumerate() {
        println!("  chain {ch}: gradient_evals={ge}");
    }

    assert!(
        samples.draws.iter().all(|x| x.is_finite()),
        "non-finite draws"
    );
    let divergences: usize = samples.stats.diverging.iter().filter(|&&d| d).count();
    let n_draws = samples.stats.diverging.len();
    assert!(
        (divergences as f64) < 0.05 * (n_draws as f64),
        "divergences {divergences}/{n_draws} >= 5%"
    );
    let mean_steps: f64 = samples
        .stats
        .num_steps
        .iter()
        .map(|&s| s as f64)
        .sum::<f64>()
        / samples.stats.num_steps.len() as f64;
    println!("  divergences (post-warmup): {divergences}");
    println!("  mean leapfrog steps (post-warmup): {mean_steps:.2}");

    for (si, name) in samples.names.iter().enumerate() {
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        let mut count = 0_usize;
        for ch in 0..n_chains {
            for d in 0..n {
                let x = samples.draws[(ch * n + d) * dim + si];
                sum += x;
                sum_sq += x * x;
                count += 1;
            }
        }
        let mean = sum / count as f64;
        let var = sum_sq / count as f64 - mean * mean;
        let sd = var.max(0.0).sqrt();
        println!("  {name:<12} mean={mean:.6}  sd={sd:.6}");
    }
}
