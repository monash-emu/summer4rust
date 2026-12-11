//! Card N2: `Posterior` log-density / gradient and short `sample` smokes on P9.

#[path = "common/mod.rs"]
mod common;

use std::collections::HashMap;
use std::sync::Arc;

use rand_distr::{Distribution, Normal};
use summer4_infer::nuts_rs::LogpError;
use summer4_infer::nuts_rs::rand::{SeedableRng, rngs::SmallRng};
use summer4_infer::{
    InferError, Init, LogDensityError, Mass, NutsOptions, Posterior, Prior, Site, sample,
};
use summer4_outputs::likelihood::LogLikStatus;
use summer4_outputs::{Observation, Problem};

use common::{load_p9_jumps, p9_problem, p9_sites};

const FD_H: f64 = 1e-4;

/// Map site name → index in a `sites` slice.
fn site_index(sites: &[Site]) -> HashMap<&str, usize> {
    sites
        .iter()
        .enumerate()
        .map(|(i, s)| (s.name.as_str(), i))
        .collect()
}

/// §3.1 expected unconstrained gradient, built from `Problem::free_names()` (not from
/// `Posterior`'s internal theta map). `u` / `grad` are in `sites` order.
fn expected_grad_via_free_names(problem: &Problem, sites: &[Site], u: &[f64]) -> (f64, Vec<f64>) {
    let by_name = site_index(sites);
    let frees = problem.free_names();
    let n_theta = problem.n_free();
    let mut theta = vec![0.0; n_theta];
    let mut free_site: Vec<(usize, usize)> = Vec::with_capacity(frees.len());
    for (path, offset, len) in &frees {
        assert_eq!(*len, 1, "P9 frees are scalars; got {path} len {len}");
        let parts = path.parts();
        assert_eq!(parts.len(), 1, "expected scalar path, got {path}");
        let site_i = *by_name
            .get(parts[0].as_ref())
            .unwrap_or_else(|| panic!("free path {path} has no matching site"));
        let c = sites[site_i].prior.constrain(u[site_i]);
        theta[*offset] = c.x;
        free_site.push((*offset, site_i));
    }

    let (ll, ll_grad, st) = problem.log_likelihood_and_grad(&theta).unwrap();
    assert_eq!(st, LogLikStatus::Ok);

    let mut dll_by_site = vec![0.0; sites.len()];
    for &(offset, site_i) in &free_site {
        dll_by_site[site_i] = ll_grad[offset];
    }

    let mut expected = vec![0.0; sites.len()];
    let mut prior_lp = 0.0;
    for (i, site) in sites.iter().enumerate() {
        let c = site.prior.constrain(u[i]);
        prior_lp += site.prior.log_prob(c.x) + c.log_det;
        expected[i] = (site.prior.d_log_prob(c.x) + dll_by_site[i]) * c.dx_du + c.dlog_det_du;
    }
    (prior_lp + ll, expected)
}

/// Permute `u` (in `from` site order) into `to` site order.
fn permute_u(u_from: &[f64], from: &[Site], to: &[Site]) -> Vec<f64> {
    let idx = site_index(from);
    to.iter()
        .map(|s| u_from[*idx.get(s.name.as_str()).expect(s.name.as_str())])
        .collect()
}

/// Permute gradient from `from` order into `to` order.
fn permute_grad(g_from: &[f64], from: &[Site], to: &[Site]) -> Vec<f64> {
    let idx = site_index(from);
    to.iter()
        .map(|s| g_from[*idx.get(s.name.as_str()).expect(s.name.as_str())])
        .collect()
}

fn assert_draw_stats_len(stats: &summer4_infer::DrawStats, n: usize) {
    assert_eq!(stats.diverging.len(), n);
    assert_eq!(stats.tree_depth.len(), n);
    assert_eq!(stats.num_steps.len(), n);
    assert_eq!(stats.step_size.len(), n);
    assert_eq!(stats.log_density.len(), n);
}

fn site_col(samples: &summer4_infer::Samples, name: &str) -> Vec<f64> {
    let si = samples
        .names
        .iter()
        .position(|n| n == name)
        .unwrap_or_else(|| panic!("missing site {name}"));
    let dim = samples.names.len();
    let n = samples.num_samples;
    let mut out = Vec::with_capacity(samples.num_chains * n);
    for ch in 0..samples.num_chains {
        for d in 0..n {
            out.push(samples.draws[(ch * n + d) * dim + si]);
        }
    }
    out
}

#[test]
fn gradient_matches_central_finite_differences() {
    let Some((mut c, beta0, phi)) = load_p9_jumps() else {
        eprintln!("skipping: parity/refs lacks P9_linear_jumps");
        return;
    };
    let problem = Arc::new(p9_problem(&c, c.spec.clone(), Observation::Trapezoid));
    let sites = p9_sites(beta0, phi);
    assert_eq!(
        c.sites,
        sites.iter().map(|s| s.name.clone()).collect::<Vec<_>>(),
        "fixture site order must match p9_sites names before building u0 from L5.theta"
    );
    let post = Posterior::new(Arc::clone(&problem), sites.clone()).unwrap();
    let dim = post.dim();
    assert_eq!(dim, 20);

    // --- §3.1 identity with theta / ll_grad ordered by Problem::free_names() ---
    let mut rng = SmallRng::seed_from_u64(7);
    let noise = Normal::new(0.0, 0.5).unwrap();
    let mut grad = vec![0.0; dim];
    for pt in 0..5 {
        let u = loop {
            let cand: Vec<f64> = (0..dim).map(|_| noise.sample(&mut rng)).collect();
            let mut gbuf = vec![0.0; dim];
            if post.log_density_and_grad(&cand, &mut gbuf).is_ok() {
                break cand;
            }
        };
        let lp = post
            .log_density_and_grad(&u, &mut grad)
            .unwrap_or_else(|e| panic!("log_density_and_grad failed at point {pt}: {e}"));
        let (want_lp, want_g) = expected_grad_via_free_names(&problem, &sites, &u);
        assert!(
            (lp - want_lp).abs() <= 1e-10 * (1.0 + lp.abs()),
            "point {pt}: value {lp} vs free_names rebuild {want_lp}"
        );
        for i in 0..dim {
            assert!(
                (grad[i] - want_g[i]).abs() <= 1e-12 * (1.0 + grad[i].abs().max(want_g[i].abs())),
                "point {pt} site {}: chain-rule {} vs posterior {}",
                sites[i].name,
                want_g[i],
                grad[i]
            );
        }
    }

    // --- Full unconstrained FD near the exported truth (L5 point 0) ---
    let truth_x = c.row("L5.theta", 0);
    assert_eq!(truth_x.len(), dim);
    let u0 = post.unconstrain(&truth_x);
    let mut rng = SmallRng::seed_from_u64(11);
    let jitter = Normal::new(0.0, 0.1).unwrap();
    let mut worst = 0.0_f64;

    for pt in 0..3 {
        let u: Vec<f64> = u0.iter().map(|&ui| ui + jitter.sample(&mut rng)).collect();
        let lp = post
            .log_density_and_grad(&u, &mut grad)
            .unwrap_or_else(|e| panic!("FD centre failed at point {pt}: {e}"));
        assert!(lp.is_finite(), "point {pt}: non-finite log density");
        let gmax = grad.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
        let mut gbuf = vec![0.0; dim];
        for i in 0..dim {
            let mut up = u.clone();
            let mut dn = u.clone();
            up[i] += FD_H;
            dn[i] -= FD_H;
            let f_up = post
                .log_density_and_grad(&up, &mut gbuf)
                .unwrap_or_else(|e| panic!("f_up failed point {pt} site {i}: {e}"));
            let f_dn = post
                .log_density_and_grad(&dn, &mut gbuf)
                .unwrap_or_else(|e| panic!("f_dn failed point {pt} site {i}: {e}"));
            let fd = (f_up - f_dn) / (2.0 * FD_H);
            let g = grad[i];
            let err = (g - fd).abs();
            let tol = 1e-4 * g.abs() + 1e-5 * gmax;
            let rel = err / g.abs().max(gmax).max(1e-300);
            worst = worst.max(rel);
            assert!(
                err <= tol,
                "point {pt} site {} (i={i}): analytic {g} vs fd {fd}, err {err} > tol {tol} (gmax={gmax})",
                sites[i].name
            );
            if g.abs() > 1e-3 * gmax {
                assert!(
                    g.signum() == fd.signum() || fd.abs() < 1e-30,
                    "point {pt} site {}: sign disagreement analytic {g} vs fd {fd}",
                    sites[i].name
                );
            }
        }
    }
    println!("P9 posterior FD near truth: worst rel {worst:.3e}");
}

#[test]
fn failed_solve_is_recoverable() {
    let Some((c, beta0, phi)) = load_p9_jumps() else {
        eprintln!("skipping: parity/refs lacks P9_linear_jumps");
        return;
    };
    let mut spec = c.spec.clone();
    spec.max_steps = Some(5);
    let problem = Arc::new(p9_problem(&c, spec, Observation::Exact));
    let post = Posterior::new(problem, p9_sites(beta0, phi)).unwrap();
    let u = vec![0.1; post.dim()];
    let mut grad = vec![0.0; post.dim()];
    let err = post
        .log_density_and_grad(&u, &mut grad)
        .expect_err("expected recoverable failure with max_steps=5");
    assert!(
        matches!(err, LogDensityError::Recoverable(_)),
        "got {err:?}"
    );
    assert!(err.is_recoverable());
}

#[test]
fn unmatched_free_and_duplicate_site() {
    let Some((c, beta0, phi)) = load_p9_jumps() else {
        eprintln!("skipping: parity/refs lacks P9_linear_jumps");
        return;
    };
    let problem = Arc::new(p9_problem(&c, c.spec.clone(), Observation::Exact));

    let mut sites = p9_sites(beta0, phi);
    sites.push(sites[0].clone());
    match Posterior::new(Arc::clone(&problem), sites) {
        Err(InferError::DuplicateSite(ref n)) if n == "beta0" => {}
        Err(e) => panic!("expected DuplicateSite(beta0), got {e:?}"),
        Ok(_) => panic!("expected DuplicateSite(beta0), got Ok"),
    }

    let mut sites = p9_sites(beta0, phi);
    sites.retain(|s| s.name != "beta0");
    match Posterior::new(problem, sites) {
        Err(InferError::UnmatchedFree(ref p)) if p.contains("beta0") => {}
        Err(e) => panic!("expected UnmatchedFree(beta0), got {e:?}"),
        Ok(_) => panic!("expected UnmatchedFree(beta0), got Ok"),
    }
}

#[test]
fn prior_only_site_contributes_prior_and_log_det() {
    let Some((mut c, beta0, phi)) = load_p9_jumps() else {
        eprintln!("skipping: parity/refs lacks P9_linear_jumps");
        return;
    };
    let problem = Arc::new(p9_problem(&c, c.spec.clone(), Observation::Exact));
    let mut sites = p9_sites(beta0, phi);
    sites.push(Site {
        name: "prior_only_extra".into(),
        prior: Prior::Normal {
            loc: 0.0,
            scale: 1.0,
        },
    });
    let post = Posterior::new(Arc::clone(&problem), sites.clone()).unwrap();
    assert_eq!(post.dim(), 21);

    let base_sites = p9_sites(beta0, phi);
    let base = Posterior::new(Arc::clone(&problem), base_sites.clone()).unwrap();
    let theta = c.row("L5.theta", 2);
    let mut u = base.unconstrain(&theta);
    u.push(-0.35);
    let mut g_full = vec![0.0; 21];
    let mut g_base = vec![0.0; 20];
    let lp_full = post.log_density_and_grad(&u, &mut g_full).unwrap();
    let lp_base = base.log_density_and_grad(&u[..20], &mut g_base).unwrap();
    let prior = Prior::Normal {
        loc: 0.0,
        scale: 1.0,
    };
    let cstr = prior.constrain(u[20]);
    let want_extra = prior.log_prob(cstr.x) + cstr.log_det;
    assert!(
        (lp_full - lp_base - want_extra).abs() < 1e-10,
        "extra contribution {}: full {lp_full}, base {lp_base}, want {want_extra}",
        lp_full - lp_base
    );
    let want_g = prior.d_log_prob(cstr.x) * cstr.dx_du + cstr.dlog_det_du;
    assert!(
        (g_full[20] - want_g).abs() < 1e-10,
        "extra grad {} vs {want_g}",
        g_full[20]
    );
    for i in 0..20 {
        assert!(
            (g_full[i] - g_base[i]).abs() < 1e-10,
            "site {i}: grad changed by prior-only site"
        );
    }

    let mut shuffled = sites.clone();
    shuffled.reverse();
    let post_rev = Posterior::new(problem, shuffled.clone()).unwrap();
    let u_rev = permute_u(&u, &sites, &shuffled);
    let mut g_rev = vec![0.0; 21];
    let lp_rev = post_rev.log_density_and_grad(&u_rev, &mut g_rev).unwrap();
    let rel = (lp_rev - lp_full).abs() / (1.0 + lp_full.abs());
    assert!(
        rel <= 1e-12,
        "reversed sites: lp {lp_rev} vs {lp_full} (rel {rel})"
    );
    let g_perm = permute_grad(&g_full, &sites, &shuffled);
    for i in 0..21 {
        let tol = 1e-12 * (1.0 + g_rev[i].abs().max(g_perm[i].abs()));
        assert!(
            (g_rev[i] - g_perm[i]).abs() <= tol,
            "reversed sites grad[{i}]: {} vs permuted {} (tol {tol})",
            g_rev[i],
            g_perm[i]
        );
    }
}

#[test]
fn sample_smoke_p9_one_chain() {
    let Some((mut c, beta0, phi)) = load_p9_jumps() else {
        eprintln!("skipping: parity/refs lacks P9_linear_jumps");
        return;
    };
    let problem = Arc::new(p9_problem(&c, c.spec.clone(), Observation::Exact));
    let sites = p9_sites(beta0, phi);
    let post = Arc::new(Posterior::new(Arc::clone(&problem), sites.clone()).unwrap());

    let mut shuffled = sites.clone();
    shuffled.reverse();
    assert_ne!(
        shuffled.first().map(|s| s.name.as_str()),
        sites.first().map(|s| s.name.as_str()),
        "shuffle must change order"
    );
    let post_rev = Posterior::new(Arc::clone(&problem), shuffled.clone()).unwrap();
    let truth = c.row("L5.theta", 0);
    let u = post.unconstrain(&truth);
    let u_rev = permute_u(&u, &sites, &shuffled);
    let mut g = vec![0.0; sites.len()];
    let mut g_rev = vec![0.0; shuffled.len()];
    let lp = post.log_density_and_grad(&u, &mut g).unwrap();
    let lp_rev = post_rev.log_density_and_grad(&u_rev, &mut g_rev).unwrap();
    let rel = (lp_rev - lp).abs() / (1.0 + lp.abs());
    assert!(
        rel <= 1e-12,
        "smoke shuffle: lp {lp_rev} vs {lp} (rel {rel})"
    );
    let g_perm = permute_grad(&g, &sites, &shuffled);
    for i in 0..shuffled.len() {
        let tol = 1e-12 * (1.0 + g_rev[i].abs().max(g_perm[i].abs()));
        assert!(
            (g_rev[i] - g_perm[i]).abs() <= tol,
            "smoke shuffle grad[{i}]: {} vs {}",
            g_rev[i],
            g_perm[i]
        );
    }

    let mut opts = NutsOptions::default();
    opts.num_warmup = 30;
    opts.num_samples = 30;
    opts.num_chains = 1;
    opts.max_tree_depth = 8;
    opts.target_accept = 0.95;
    opts.mass = Mass::LowRank;
    opts.init = Init::PriorMedian { num_samples: 15 };
    opts.seed = 0;
    let samples = sample(&post, &opts).expect("sample");
    assert_eq!(samples.num_chains, 1);
    assert_eq!(samples.num_samples, 30);
    assert_eq!(samples.names.len(), 20);
    assert_eq!(samples.draws.len(), 30 * 20);
    assert!(
        samples.draws.iter().all(|x| x.is_finite()),
        "non-finite draw"
    );
    assert_draw_stats_len(&samples.stats, 30);
    assert_draw_stats_len(&samples.warmup_stats, 30);
    assert!(samples.wall_seconds > 0.0, "wall_seconds");
    assert_eq!(samples.gradient_evals.len(), 1);
    assert!(samples.gradient_evals[0] > 0, "gradient_evals");

    let sum_steps: u64 = samples.stats.num_steps.iter().sum::<u64>()
        + samples.warmup_stats.num_steps.iter().sum::<u64>();
    assert!(
        samples.gradient_evals[0] >= sum_steps,
        "gradient_evals {} < sum num_steps {sum_steps}",
        samples.gradient_evals[0]
    );

    // Draws vary within the chain.
    let first = &samples.draws[..20];
    let varies = (1..30).any(|d| {
        let row = &samples.draws[d * 20..(d + 1) * 20];
        row != first
    });
    assert!(varies, "draws did not vary within the chain");

    let rho = site_col(&samples, "rho");
    assert!(
        rho.iter().all(|&x| x > 0.0 && x < 1.0),
        "rho not in (0,1): {rho:?}"
    );
    for name in ["rw_sigma", "beta0", "susc_young", "nb_phi"] {
        let col = site_col(&samples, name);
        assert!(col.iter().all(|&x| x > 0.0), "{name} not all > 0: {col:?}");
    }
    assert!(
        samples.stats.log_density.iter().all(|x| x.is_finite()),
        "non-finite log_density"
    );
    assert!(
        samples.stats.num_steps.iter().all(|&s| s >= 1),
        "num_steps < 1"
    );
    assert!(
        samples.stats.step_size.iter().all(|&s| s > 0.0),
        "step_size <= 0"
    );
    assert!(
        samples
            .stats
            .tree_depth
            .iter()
            .all(|&d| d <= opts.max_tree_depth),
        "tree_depth > max_tree_depth"
    );
}

#[test]
fn sample_same_seed_identical_different_seeds_differ() {
    let Some((c, beta0, phi)) = load_p9_jumps() else {
        eprintln!("skipping: parity/refs lacks P9_linear_jumps");
        return;
    };
    let problem = Arc::new(p9_problem(&c, c.spec.clone(), Observation::Exact));
    let post = Arc::new(Posterior::new(problem, p9_sites(beta0, phi)).unwrap());

    let mut opts = NutsOptions::default();
    opts.num_warmup = 20;
    opts.num_samples = 20;
    opts.num_chains = 1;
    opts.max_tree_depth = 8;
    opts.target_accept = 0.95;
    opts.mass = Mass::LowRank;
    opts.init = Init::PriorMedian { num_samples: 15 };
    opts.seed = 42;
    let a = sample(&post, &opts).expect("seed 42 a");
    let b = sample(&post, &opts).expect("seed 42 b");
    assert_eq!(a.draws, b.draws, "same seed must give identical draws");

    opts.seed = 43;
    let c_draw = sample(&post, &opts).expect("seed 43");
    assert_ne!(
        a.draws, c_draw.draws,
        "different seeds must give different draws"
    );
}

#[test]
fn sample_two_chains_diag_mass() {
    let Some((c, beta0, phi)) = load_p9_jumps() else {
        eprintln!("skipping: parity/refs lacks P9_linear_jumps");
        return;
    };
    let problem = Arc::new(p9_problem(&c, c.spec.clone(), Observation::Exact));
    let post = Arc::new(Posterior::new(problem, p9_sites(beta0, phi)).unwrap());
    let mut opts = NutsOptions::default();
    opts.num_warmup = 20;
    opts.num_samples = 20;
    opts.num_chains = 2;
    opts.max_tree_depth = 8;
    opts.target_accept = 0.95;
    opts.mass = Mass::Diag;
    opts.init = Init::PriorMedian { num_samples: 15 };
    opts.seed = 1;
    let samples = sample(&post, &opts).expect("diag 2-chain");
    assert_eq!(samples.num_chains, 2);
    assert_eq!(samples.draws.len(), 2 * 20 * 20);
    assert_draw_stats_len(&samples.stats, 2 * 20);
    assert_draw_stats_len(&samples.warmup_stats, 2 * 20);
    assert_eq!(samples.gradient_evals.len(), 2);
}

#[test]
fn sample_uniform_unconstrained_init() {
    let Some((c, beta0, phi)) = load_p9_jumps() else {
        eprintln!("skipping: parity/refs lacks P9_linear_jumps");
        return;
    };
    let problem = Arc::new(p9_problem(&c, c.spec.clone(), Observation::Exact));
    let post = Arc::new(Posterior::new(problem, p9_sites(beta0, phi)).unwrap());
    let mut opts = NutsOptions::default();
    opts.num_warmup = 15;
    opts.num_samples = 15;
    opts.num_chains = 1;
    opts.max_tree_depth = 8;
    opts.target_accept = 0.95;
    opts.mass = Mass::LowRank;
    opts.init = Init::UniformUnconstrained { radius: 1.0 };
    opts.seed = 7;
    let samples = sample(&post, &opts).expect("uniform init");
    assert_eq!(samples.num_samples, 15);
    assert!(samples.draws.iter().all(|x| x.is_finite()));
}

#[test]
fn invalid_options_num_samples_zero() {
    let Some((c, beta0, phi)) = load_p9_jumps() else {
        eprintln!("skipping: parity/refs lacks P9_linear_jumps");
        return;
    };
    let problem = Arc::new(p9_problem(&c, c.spec.clone(), Observation::Exact));
    let post = Arc::new(Posterior::new(problem, p9_sites(beta0, phi)).unwrap());
    let mut opts = NutsOptions::default();
    opts.num_samples = 0;
    opts.num_warmup = 1;
    opts.num_chains = 1;
    match sample(&post, &opts) {
        Err(InferError::InvalidOptions(ref m)) if m.contains("num_samples") => {}
        other => panic!("expected InvalidOptions(num_samples), got {other:?}"),
    }
}

#[test]
fn invalid_options_low_rank_eigval_cutoff_below_one() {
    let Some((c, beta0, phi)) = load_p9_jumps() else {
        eprintln!("skipping: parity/refs lacks P9_linear_jumps");
        return;
    };
    let problem = Arc::new(p9_problem(&c, c.spec.clone(), Observation::Exact));
    let post = Arc::new(Posterior::new(problem, p9_sites(beta0, phi)).unwrap());
    let mut opts = NutsOptions::default();
    opts.low_rank_eigval_cutoff = 0.5;
    opts.num_warmup = 1;
    opts.num_samples = 1;
    opts.num_chains = 1;
    match sample(&post, &opts) {
        Err(InferError::InvalidOptions(ref m)) if m.contains("low_rank_eigval_cutoff") => {}
        other => panic!("expected InvalidOptions(low_rank_eigval_cutoff), got {other:?}"),
    }
}

#[test]
fn invalid_options_min_tree_depth_above_max() {
    let Some((c, beta0, phi)) = load_p9_jumps() else {
        eprintln!("skipping: parity/refs lacks P9_linear_jumps");
        return;
    };
    let problem = Arc::new(p9_problem(&c, c.spec.clone(), Observation::Exact));
    let post = Arc::new(Posterior::new(problem, p9_sites(beta0, phi)).unwrap());
    let mut opts = NutsOptions::default();
    opts.max_tree_depth = 3;
    opts.min_tree_depth = 4;
    opts.num_warmup = 1;
    opts.num_samples = 1;
    opts.num_chains = 1;
    match sample(&post, &opts) {
        Err(InferError::InvalidOptions(ref m)) if m.contains("min_tree_depth") => {}
        other => panic!("expected InvalidOptions(min_tree_depth), got {other:?}"),
    }
}
