//! L1 parity of the initial state: `y0` from `InitialPopulation` (host plan plus T1's `InitY0`
//! kernel) against summer4's `L1.<run>.y0`, rtol 1e-14 (D5), plus the `L0.init.member/free`
//! masks where exported. Skips (with a message) when `parity/refs/models/<case>` is absent.
//! Also checks the `InitY0` gradient against central finite differences on parameter-dependent
//! variants of P5 and P7.
mod common;
#[path = "common/parity_models.rs"]
mod parity_models;

use std::fs::File;
use std::path::PathBuf;

use common::*;
use ndarray::{Array1, Array2, OwnedRepr};
use ndarray_npy::NpzReader;
use summer4_expr::{ParamLayout, param};
use summer4_model::{FlowModel, InitSplit, InitWeight, InitWeights, InitialPopulation};
use summer4_taxonomy::{PropertyMap, Selector};

fn case_dir(case: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../parity/refs/models")
        .join(case)
}

fn check(case: &str, model: &FlowModel) {
    let dir = case_dir(case);
    if !dir.is_dir() {
        eprintln!("skipping {case}: {} is absent", dir.display());
        return;
    }
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json")).unwrap()).unwrap();
    let mut npz = NpzReader::new(File::open(dir.join("arrays.npz")).unwrap()).unwrap();
    let pop = model.initial_population().unwrap();
    let layout = ParamLayout::new(pop.param_paths(), &Default::default()).unwrap();
    let prog = pop.compile(model.pmap(), &layout).unwrap();
    let y = prog.eval(&vec![0.0; layout.len()]).unwrap();

    let mut worst: f64 = 0.0;
    let runs = meta["runs"].as_array().unwrap();
    for run in runs {
        let name = run["name"].as_str().unwrap();
        let want: Array1<f64> = npz
            .by_name::<OwnedRepr<f64>, _>(&format!("L1.{name}.y0"))
            .unwrap();
        assert_eq!(want.len(), y.len(), "{case}/{name}: length");
        for (i, (w, g)) in want.iter().zip(&y).enumerate() {
            let rel = (w - g).abs() / w.abs().max(g.abs()).max(f64::MIN_POSITIVE);
            let rel = if w == g { 0.0 } else { rel };
            worst = worst.max(rel);
            assert!(
                rel <= 1e-14,
                "{case}/{name}: y0[{i}] {g} vs {w} (rel {rel:e})"
            );
        }
    }
    eprintln!(
        "{case}: y0 max relative error {worst:e} over {} run(s)",
        runs.len()
    );

    let has = |npz: &mut NpzReader<File>, k: &str| {
        npz.names()
            .unwrap()
            .iter()
            .any(|n| n.trim_end_matches(".npy") == k)
    };
    if has(&mut npz, "L0.init.member") {
        let host = &prog.host;
        let (n, m, e) = (host.plan.n, host.plan.n_props, host.plan.n_base);
        let member: Array2<u8> = npz.by_name::<OwnedRepr<u8>, _>("L0.init.member").unwrap();
        let free: Array2<u8> = npz.by_name::<OwnedRepr<u8>, _>("L0.init.free").unwrap();
        for ei in 0..e {
            for r in 0..n {
                assert_eq!(
                    member[[ei, r]] != 0,
                    host.plan.member[ei * n + r],
                    "{case}: member"
                );
            }
            for p in 0..m {
                assert_eq!(
                    free[[ei, p]] != 0,
                    host.plan.free[ei * m + p],
                    "{case}: free"
                );
            }
        }
    }
}

#[test]
fn parity_l1_y0_p1() {
    check("P1", &parity_models::p1());
}

#[test]
fn parity_l1_y0_p2() {
    check("P2", &parity_models::p2());
}

#[test]
fn parity_l1_y0_p5a() {
    check("P5a", &parity_models::p5a());
}

#[test]
fn parity_l1_y0_p5b() {
    check("P5b", &parity_models::tb(false));
}

#[test]
fn parity_l1_y0_p5b_adjust() {
    check("P5b_adjust", &parity_models::tb(true));
}

#[test]
fn parity_l1_y0_p6() {
    check(
        "P6_proportionate",
        &parity_models::mixing_model(vec![1.0; 9]),
    );
    check(
        "P6_assortative",
        &parity_models::mixing_model(vec![0.8, 0.15, 0.05, 0.1, 0.8, 0.1, 0.05, 0.15, 0.8]),
    );
}

#[test]
fn parity_l1_y0_p7() {
    check("P7", &parity_models::p7());
}

// ---- gradient of InitY0 against central finite differences

/// Central-difference check of `vjp` for random cotangents.
fn fd_check(pop: &InitialPopulation, pm: &PropertyMap, p0: &[f64]) {
    let layout = ParamLayout::new(pop.param_paths(), &Default::default()).unwrap();
    assert_eq!(layout.len(), p0.len());
    let prog = pop.compile(pm, &layout).unwrap();
    let n = prog.n_states();
    let ybar: Vec<f64> = (0..n).map(|i| 0.5 + ((i * 7 + 3) % 5) as f64).collect();
    let g = prog.vjp(p0, &ybar).unwrap();
    let f = |p: &[f64]| -> f64 {
        prog.eval(p)
            .unwrap()
            .iter()
            .zip(&ybar)
            .map(|(a, b)| a * b)
            .sum()
    };
    let mut worst: f64 = 0.0;
    for k in 0..p0.len() {
        let h = 1e-6 * p0[k].abs().max(1.0);
        let (mut a, mut b) = (p0.to_vec(), p0.to_vec());
        a[k] += h;
        b[k] -= h;
        let fd = (f(&a) - f(&b)) / (2.0 * h);
        let rel = (fd - g[k]).abs() / fd.abs().max(g[k].abs()).max(1e-300);
        worst = worst.max(rel);
        // Rounding floor of a central difference: eps * |f| / h (f ~ 1e4, h ~ 1e-5 for P7).
        assert!(
            rel < 1e-6,
            "param {k}: vjp {} vs fd {fd} (rel {rel:e})",
            g[k]
        );
    }
    eprintln!("InitY0 gradient vs central FD: max relative error {worst:e}");
}

#[test]
fn init_gradient_p7_variant() {
    // P7 structure (state S/I/R) with parameter-dependent totals: S = pop - seed, I = seed.
    let state = prop("state", &["S", "I", "R"]);
    let pm = PropertyMap::from_property(&state);
    let pop = InitialPopulation::new([
        (sel(&state, "S"), param("pop") - param("seed")),
        (sel(&state, "I"), param("seed")),
        (Selector::everything(), param("pop") * 0.01),
    ]);
    // Layout order: pop, seed.
    fd_check(&pop, &pm, &[9990.0, 10.0]);
}

#[test]
fn init_gradient_p5_variant() {
    // P5a structure (state x age): totals by age from parameters, state split with a REMAINDER
    // and a parametric weight, plus an age-restricted second split on state.
    let state = prop("state", &["S", "I", "R"]);
    let age = prop("age", &["young", "old"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap();
    let pop = InitialPopulation::new([
        (sel(&age, "young"), param("n_young")),
        (sel(&age, "old"), param("n_old")),
    ])
    .with_split(InitSplit::new(
        &state,
        InitWeights::map([
            ("S", InitWeight::Remainder),
            ("I", InitWeight::Expr(param("seed_frac"))),
            ("R", InitWeight::Expr(param("r_frac"))),
        ]),
    ))
    .with_split(
        InitSplit::new(
            &state,
            InitWeights::map([
                ("S", InitWeight::Expr(param("old_s"))),
                ("I", InitWeight::Expr(param("old_i") * 2.0)),
                ("R", InitWeight::Remainder),
            ]),
        )
        .where_(sel(&age, "old")),
    );
    // Layout order: n_old, n_young, old_i, old_s, r_frac, seed_frac.
    fd_check(&pop, &pm, &[300.0, 700.0, 0.05, 0.7, 0.2, 0.01]);
}
