//! Card D1b / D1c (spec perf-phase-d.md section 5.7): frozen step grid through `Problem`.
//!
//! Non-ignored tests: bitwise replay at the recording point, evaluation near it, and refusal of
//! a non-adaptive solver. The ignored `roughness_p9` is card D1c (section 5.6 E3).

mod common;
#[path = "common/p9.rs"]
mod p9;

use std::fs::File;

use ndarray_npy::NpzReader;
use summer4_model::{Jumps, SolverChoice};
use summer4_outputs::likelihood::LogLikStatus;
use summer4_parity::npz::get1;

fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn same_bits_slice(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same_bits(*x, *y))
}

fn point_index(points: &[String], name: &str) -> usize {
    points
        .iter()
        .position(|p| p == name)
        .unwrap_or_else(|| panic!("L5 point '{name}' missing from {points:?}"))
}

#[test]
fn p9_grid_replay_is_exact() {
    for case in ["P9_linear", "P9_smooth", "P9_linear_jumps"] {
        let Some(mut c) = p9::load(case) else {
            continue;
        };
        let problem = c.problem(c.spec.clone());
        let i = point_index(&c.points, "truth");
        let theta = c.row("L5.theta", i);
        check_replay(case, &problem, &theta);
    }
    let Some(mut p7) = common::load_p7() else {
        return;
    };
    let targets = p7.poisson_targets();
    let problem = p7.problem(&targets, p7.spec.clone());
    // P7 export parameters: L5.theta rows are the calibration points; use the middle (true) one.
    let thetas = get1::<f64>(&mut p7.npz, "L5.theta").unwrap();
    let theta = vec![thetas[thetas.len() / 2]];
    check_replay("P7", &problem, &theta);
}

fn check_replay(label: &str, problem: &summer4_outputs::Problem, theta: &[f64]) {
    let (v0, g0, s0) = problem.log_likelihood_and_grad(theta).unwrap();
    assert_eq!(s0, LogLikStatus::Ok, "{label}");
    let grid = problem.record_step_grid(theta, 1.0).unwrap();
    assert!(!grid.is_empty(), "{label}: empty grid");
    problem.set_step_grid(Some(grid));
    let (v1, g1, s1) = problem.log_likelihood_and_grad(theta).unwrap();
    assert_eq!(s1, s0, "{label}: status");
    assert!(same_bits(v1, v0), "{label}: value {v1} vs {v0}");
    assert!(same_bits_slice(&g1, &g0), "{label}: gradient bits differ");
    let st = problem.grid_stats();
    assert!(st.calls >= 1, "{label}: calls={}", st.calls);
    assert_eq!(st.calls_over_tol, 0, "{label}: calls_over_tol");
    assert!(
        st.max_err_norm < 1.0,
        "{label}: max_err_norm={}",
        st.max_err_norm
    );
    problem.set_step_grid(None);
    let (v2, g2, s2) = problem.log_likelihood_and_grad(theta).unwrap();
    assert_eq!(s2, s0, "{label}: restored status");
    assert!(same_bits(v2, v0), "{label}: restored value");
    assert!(same_bits_slice(&g2, &g0), "{label}: restored gradient");
}

#[test]
fn p9_grid_near_point() {
    let Some(mut c) = p9::load("P9_linear") else {
        return;
    };
    let problem = c.problem(c.spec.clone());
    let i_truth = point_index(&c.points, "truth");
    let theta_truth = c.row("L5.theta", i_truth);
    let truth_ll = c.at("TRUTH.L5.log_likelihood", i_truth);
    let grid = problem.record_step_grid(&theta_truth, 1.0).unwrap();
    for name in ["near", "prior_median"] {
        let i = point_index(&c.points, name);
        let theta = c.row("L5.theta", i);
        problem.set_step_grid(None);
        let (v_ad, _, _) = problem.log_likelihood_and_grad(&theta).unwrap();
        problem.set_step_grid(Some(grid.clone()));
        let (v_grid, g_grid, st) = problem.log_likelihood_and_grad(&theta).unwrap();
        assert_eq!(st, LogLikStatus::Ok, "{name}");
        assert!(
            v_grid.is_finite() && g_grid.iter().all(|x| x.is_finite()),
            "{name}"
        );
        println!(
            "p9_grid_near_point {name}: |ll_grid - TRUTH|={} |ll_adaptive - TRUTH|={} stats={:?}",
            (v_grid - truth_ll).abs(),
            (v_ad - truth_ll).abs(),
            problem.grid_stats()
        );
    }
}

#[test]
fn grid_rejects_non_adaptive() {
    let Some(p7) = common::load_p7() else { return };
    let targets = p7.poisson_targets();
    let mut spec = p7.spec.clone();
    spec.solver = SolverChoice::Euler;
    spec.jumps = Jumps::Off;
    let problem = p7.problem(&targets, spec);
    let err = problem.record_step_grid(&[0.5], 1.0).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("step grids need the adaptive Tsit5 solver"),
        "got {msg}"
    );
}

/// Deterministic uniforms in `[0, 1)` and standard normals (Box–Muller).
struct Rng(u64);
impl Rng {
    fn next_u01(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.next_u01().max(f64::MIN_POSITIVE);
        let u2 = self.next_u01();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn draws(key: &str, npz: &mut NpzReader<File>) -> Vec<f64> {
    let a: ndarray::ArrayD<f64> = npz.by_name(key).unwrap_or_else(|e| panic!("{key}: {e}"));
    a.iter().copied().collect()
}

/// Unit vector along site `i`, then scaled componentwise by the posterior sds.
fn dir_one_site(i: usize, sds: &[f64]) -> Vec<f64> {
    let mut d = vec![0.0; sds.len()];
    d[i] = sds[i];
    d
}

/// Unit vector from `Rng(0x5EED)` normals, then scaled componentwise by the posterior sds.
fn dir_random(sds: &[f64]) -> Vec<f64> {
    let mut rng = Rng(0x5EED);
    let mut n: Vec<f64> = (0..sds.len()).map(|_| rng.normal()).collect();
    let norm = n.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(norm > 0.0 && norm.is_finite());
    for x in &mut n {
        *x /= norm;
    }
    n.iter().zip(sds).map(|(u, s)| u * s).collect()
}

/// Card D1c E3 (perf-phase-d.md section 5.6): roughness of the log-density along three
/// posterior-scaled directions, adaptive vs frozen grid. ~2 min in release.
#[test]
#[ignore]
fn roughness_p9() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../parity/refs/posterior");
    let Ok(f) = File::open(dir.join("P9_linear_draws.npz")) else {
        eprintln!("skipping roughness_p9: parity/refs/posterior/P9_linear_draws.npz is absent");
        return;
    };
    let Ok(json) = std::fs::read_to_string(dir.join("P9_linear.json")) else {
        eprintln!("skipping roughness_p9: parity/refs/posterior/P9_linear.json is absent");
        return;
    };
    let Some(c) = p9::load("P9_linear_jumps") else {
        return;
    };
    let mut npz = NpzReader::new(f).unwrap();
    let post: serde_json::Value = serde_json::from_str(&json).unwrap();
    let cols: Vec<Vec<f64>> = c.sites.iter().map(|s| draws(s, &mut npz)).collect();
    let n_draws = cols[0].len();
    assert!(n_draws >= 500, "only {n_draws} draws");
    let theta_c: Vec<f64> = cols
        .iter()
        .map(|v| v.iter().sum::<f64>() / n_draws as f64)
        .collect();
    let sds: Vec<f64> = c
        .sites
        .iter()
        .map(|s| {
            post["sites"][s.as_str()]["sd"]
                .as_f64()
                .unwrap_or_else(|| panic!("sd missing for {s}"))
        })
        .collect();

    let i_beta0 = c.sites.iter().position(|s| s == "beta0").expect("beta0");
    let i_rw07 = c
        .sites
        .iter()
        .position(|s| s == "rw_z_07")
        .expect("rw_z_07");
    let dirs: [(&str, Vec<f64>); 3] = [
        ("beta0", dir_one_site(i_beta0, &sds)),
        ("rw_z_07", dir_one_site(i_rw07, &sds)),
        ("random", dir_random(&sds)),
    ];

    let p_ad = c.problem(c.spec.clone());
    let p_grid = c.problem(c.spec.clone());
    let grid = p_ad.record_step_grid(&theta_c, 1.0).unwrap();
    p_grid.set_step_grid(Some(grid));

    const N_PTS: usize = 2001;
    for (dname, d) in &dirs {
        let mut ll_ad = Vec::with_capacity(N_PTS);
        let mut ll_grid = Vec::with_capacity(N_PTS);
        let mut steps = Vec::with_capacity(N_PTS);
        for i in 0..N_PTS {
            let u = -0.5 + (i as f64) / ((N_PTS - 1) as f64);
            let theta: Vec<f64> = theta_c
                .iter()
                .zip(d.iter())
                .map(|(c0, di)| c0 + u * di)
                .collect();
            let ll_a = p_ad.log_likelihood(&theta).unwrap();
            let ll_g = p_grid.log_likelihood(&theta).unwrap();
            assert!(
                ll_a.value.is_finite() && ll_g.value.is_finite(),
                "{dname} point {i}: non-finite ll adaptive={} grid={}",
                ll_a.value,
                ll_g.value
            );
            let raw = p_ad.run_raw(&theta).unwrap();
            ll_ad.push(ll_a.value);
            ll_grid.push(ll_g.value);
            steps.push((raw.stats.accepted, raw.stats.rejected));
        }

        let step_flips = steps.windows(2).filter(|w| w[0] != w[1]).count();
        println!(
            "roughness_p9 {dname}: adaptive step-sequence changes at {step_flips} of {} intervals",
            N_PTS - 1
        );

        for (mode, ll) in [("adaptive", &ll_ad), ("grid", &ll_grid)] {
            let mut d2: Vec<f64> = Vec::with_capacity(N_PTS - 2);
            for i in 1..N_PTS - 1 {
                d2.push(ll[i + 1] - 2.0 * ll[i] + ll[i - 1]);
            }
            let mut abs_d2: Vec<f64> = d2.iter().map(|x| x.abs()).collect();
            abs_d2.sort_by(f64::total_cmp);
            let m2 = abs_d2[abs_d2.len() / 2];
            let thresh = 100.0 * m2;
            let mut spikes = Vec::new();
            let mut largest = 0.0_f64;
            for (i, &v) in d2.iter().enumerate() {
                let a = v.abs();
                largest = largest.max(a);
                if a > thresh {
                    // Index in the point array (second-difference centre).
                    spikes.push((i + 1, a));
                }
            }
            println!(
                "roughness_p9 {dname} {mode}: m2={m2:.6e} largest_|d2|={largest:.6e} \
                 spikes(|d2|>100 m2)={} {:?}",
                spikes.len(),
                spikes
            );
            if mode == "grid" {
                // Grid has no step changes; design guarantee: no large second-difference spikes.
                assert!(
                    spikes.is_empty(),
                    "{dname} grid: |d2| spikes {spikes:?} (m2={m2})"
                );
            }
        }
        println!("roughness_p9 {dname} grid_stats={:?}", p_grid.grid_stats());
    }
}
