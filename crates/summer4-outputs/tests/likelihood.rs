//! Card O2 tests: special functions and likelihood kernels.
//!
//! References: `parity/refs/special.npz` (JAX, card X1) and, when present, arbitrary-precision
//! mpmath values under the `mp.` prefix (card X2). Tests against `mp.*` check accuracy; tests
//! against JAX use tolerances that allow for JAX's own `betaln` error (up to 6.9e-5 relative for
//! `b >= 8`). Each test prints its worst errors (run with `--nocapture`).

use std::fs::File;
use std::path::PathBuf;

use ndarray::ArrayD;
use ndarray_npy::NpzReader;
use summer4_outputs::likelihood::*;
use summer4_outputs::special::*;
use summer4_solve::Status;

struct Refs(NpzReader<File>);

impl Refs {
    fn open() -> Option<Refs> {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../parity/refs/special.npz");
        match File::open(&p) {
            Ok(f) => Some(Refs(NpzReader::new(f).unwrap())),
            Err(_) => {
                eprintln!("skipping: {} is absent", p.display());
                None
            }
        }
    }
    fn get(&mut self, key: &str) -> Option<Vec<f64>> {
        let a: ArrayD<f64> = self.0.by_name(key).ok()?;
        Some(a.iter().copied().collect())
    }
    fn jax(&mut self, key: &str) -> Vec<f64> {
        self.get(key)
            .unwrap_or_else(|| panic!("special.npz lacks {key}"))
    }
    fn mp(&mut self, key: &str) -> Option<Vec<f64>> {
        let v = self.get(&format!("mp.{key}"));
        if v.is_none() {
            eprintln!("skipping mp.{key}: not in special.npz yet");
        }
        v
    }
}

/// Worst error of `got` against `want`, measured as `|d| / max(|want|, floor)`.
fn worst(got: &[f64], want: &[f64], floor: f64) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / w.abs().max(floor))
        .fold(0.0, f64::max)
}

fn report(name: &str, vs: &str, e: f64) {
    eprintln!("{name} vs {vs}: worst error {e:.3e}");
}

#[test]
fn lgamma_digamma_vs_references() {
    let Some(mut r) = Refs::open() else { return };
    let x = r.jax("x");
    let lg: Vec<f64> = x.iter().map(|&v| lgamma(v)).collect();
    let dg: Vec<f64> = x.iter().map(|&v| digamma(v)).collect();
    let jl = r.jax("gammaln");
    let jd = r.jax("digamma");
    let abs_lg = lg
        .iter()
        .zip(&jl)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0, f64::max);
    report("lgamma", "JAX", abs_lg);
    assert!(abs_lg <= 1e-13);
    let e = worst(&dg, &jd, 1e-2);
    report("digamma", "JAX", e);
    // Away from the root at 1.4616 relative; near it the reference value is itself small.
    for ((&xi, g), j) in x.iter().zip(&dg).zip(&jd) {
        assert!(
            (g - j).abs() <= 1e-12 * j.abs() + 1e-14,
            "digamma({xi}) = {g}, JAX {j}"
        );
    }
    if let Some(m) = r.mp("gammaln") {
        let e = lg
            .iter()
            .zip(&m)
            .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
            .fold(0.0, f64::max);
        report("lgamma", "mpmath", e);
        assert!(e <= 1e-14);
    }
    if let Some(m) = r.mp("digamma") {
        let e = dg
            .iter()
            .zip(&m)
            .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
            .fold(0.0, f64::max);
        report("digamma", "mpmath", e);
        assert!(e <= 5e-15, "digamma vs mpmath {e:e}");
    }
}

fn betaln_grid(r: &mut Refs) -> (Vec<f64>, Vec<f64>) {
    (r.jax("betaln.a"), r.jax("betaln.b"))
}

#[test]
fn betaln_vs_references() {
    let Some(mut r) = Refs::open() else { return };
    let (ga, gb) = betaln_grid(&mut r);
    let (mut v, mut da, mut db) = (vec![], vec![], vec![]);
    for &a in &ga {
        for &b in &gb {
            v.push(betaln(a, b));
            let (x, y) = betaln_grad(a, b);
            da.push(x);
            db.push(y);
        }
    }
    // Against JAX: its betaln is off by up to 6.9e-5 relative where b >= 8; elsewhere it is exact
    // to rounding, and its gradients are digamma differences (about 1e-10 relative at worst).
    let jv = r.jax("betaln.value");
    let mut e_lo = 0.0f64;
    let mut e_hi = 0.0f64;
    let mut k = 0;
    for &a in &ga {
        for &b in &gb {
            let e = (v[k] - jv[k]).abs() / jv[k].abs().max(1e-3);
            if a.max(b) < 8.0 {
                e_lo = e_lo.max(e)
            } else {
                e_hi = e_hi.max(e)
            }
            k += 1;
        }
    }
    eprintln!("betaln vs JAX: max(a,b)<8 {e_lo:.3e}; max(a,b)>=8 {e_hi:.3e} (JAX's algdiv error)");
    assert!(e_lo <= 1e-12);
    assert!(e_hi <= 2e-4);
    report("betaln.da", "JAX", worst(&da, &r.jax("betaln.da"), 1e-3));
    report("betaln.db", "JAX", worst(&db, &r.jax("betaln.db"), 1e-3));
    // JAX's gradients inherit its algdiv error for b >= 8.
    assert!(worst(&da, &r.jax("betaln.da"), 1e-3) <= 1e-4);
    assert!(worst(&db, &r.jax("betaln.db"), 1e-3) <= 1e-4);

    if let Some(m) = r.mp("betaln.value") {
        // Error relative to max(|value|, 1): near the zeros of ln B the value is small while the
        // lgamma terms it is built from are O(1), so the absolute error is about 2.5e-16 there.
        let e = v
            .iter()
            .zip(&m)
            .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
            .fold(0.0, f64::max);
        let strict = v
            .iter()
            .zip(&m)
            .filter(|(_, b)| b.abs() >= 1.0)
            .map(|(a, b)| (a - b).abs() / b.abs())
            .fold(0.0, f64::max);
        for (k, (a, b)) in v.iter().zip(&m).enumerate() {
            if (a - b).abs() / b.abs().max(1.0) > 1e-15 {
                eprintln!("  betaln({}, {}) = {a:e}, mp {b:e}", ga[k / 30], gb[k % 30]);
            }
        }
        report("betaln (floor 1)", "mpmath", e);
        report("betaln (|value| >= 1, pure relative)", "mpmath", strict);
        assert!(
            e <= 1e-15 && strict <= 1e-15,
            "betaln vs mpmath {e:e} {strict:e}"
        );
    }
    for (key, got) in [("betaln.da", &da), ("betaln.db", &db)] {
        if let Some(m) = r.mp(key) {
            let e = worst(got, &m, 1e-3);
            report(key, "mpmath", e);
            assert!(e <= 1e-13, "{key} vs mpmath {e:e}");
        }
    }
}

/// Closed forms give arbitrary-precision truth without mpmath: `B(1, b) = 1/b`,
/// `B(2, b) = 1/(b(b+1))`, `B(1/2, 1/2) = π`, and the recurrence `B(a+1, b) = B(a, b) a/(a+b)`.
#[test]
fn betaln_closed_forms_including_large_arguments() {
    for &b in &[1.0f64, 3.0, 9.999, 10.0, 11.5, 1e3, 1e5, 1e8] {
        let want1 = -b.ln();
        assert!(
            (betaln(1.0, b) - want1).abs() <= 4e-15 * want1.abs().max(1.0),
            "b={b}"
        );
        assert!((betaln(b, 1.0) - want1).abs() <= 4e-15 * want1.abs().max(1.0));
        let want2 = -(b.ln() + (b + 1.0).ln());
        assert!(
            (betaln(2.0, b) - want2).abs() <= 4e-15 * want2.abs(),
            "b={b}"
        );
    }
    assert!((betaln(0.5, 0.5) - std::f64::consts::PI.ln()).abs() <= 1e-15);
    // Recurrence at large arguments: ln B(a+1, b) = ln B(a, b) + ln a − ln(a + b).
    for &(a, b) in &[
        (12.0, 30.0),
        (50.0, 1e4),
        (10.0, 1e6),
        (3.3, 1e5),
        (1e4, 1e5),
    ] {
        let want = betaln(a, b) + a.ln() - (a + b).ln();
        let got = betaln(a + 1.0, b);
        assert!(
            (got - want).abs() <= 1e-14 * want.abs(),
            "({a},{b}): {got} vs {want}"
        );
    }
    assert!(betaln(0.0, 1.0).is_nan() && betaln(-1.0, 2.0).is_nan());
}

#[test]
fn digamma_special_values() {
    let g = std::f64::consts::EULER_GAMMA;
    assert!((digamma(1.0) + g).abs() <= 1e-15);
    assert!((digamma(0.5) - (-g - 2.0 * 2f64.ln())).abs() <= 1e-15);
    assert!(digamma(0.0).is_nan() && digamma(-1.0).is_nan() && digamma(f64::NAN).is_nan());
    // Recurrence consistency across the switch point at 10.
    for &x in &[9.5, 9.999999, 10.0, 10.5] {
        assert!((digamma(x + 1.0) - digamma(x) - 1.0 / x).abs() <= 1e-15);
    }
}

/// A central finite difference with step `h·max(|x|, 1)`... using Richardson on two steps.
fn fd(f: &dyn Fn(f64) -> f64, x: f64) -> f64 {
    let h = 1e-4 * x.abs().max(1e-2);
    let d = |h: f64| (f(x + h) - f(x - h)) / (2.0 * h);
    (4.0 * d(h / 2.0) - d(h)) / 3.0
}

#[test]
fn betaln_gradients_vs_finite_differences() {
    for &(a, b) in &[
        (0.2, 0.7),
        (1.5, 3.0),
        (2.0, 9.0),
        (0.5, 12.0),
        (5.0, 40.0),
        (15.0, 20.0),
        (30.0, 1e3),
        (1e3, 2.0),
    ] {
        let (da, db) = betaln_grad(a, b);
        let fa = fd(&|x| betaln(x, b), a);
        let fb = fd(&|x| betaln(a, x), b);
        assert!(
            (da - fa).abs() <= 1e-8 * da.abs().max(1e-3),
            "da({a},{b}) {da} vs fd {fa}"
        );
        assert!(
            (db - fb).abs() <= 1e-8 * db.abs().max(1e-3),
            "db({a},{b}) {db} vs fd {fb}"
        );
    }
}

struct Case {
    name: &'static str,
    y: Vec<f64>,
    mu: Vec<f64>,
    scale: Vec<f64>,
    logp: Vec<f64>,
    dmu: Vec<f64>,
    dscale: Vec<f64>,
}

fn case(r: &mut Refs, name: &'static str, has_scale: bool) -> Case {
    let n = |k: &str| format!("{name}.{k}");
    let y = r.jax(&n("y"));
    Case {
        name,
        mu: r.jax(&n("mu")),
        scale: if has_scale {
            r.jax(&n("scale"))
        } else {
            vec![1.0; y.len()]
        },
        logp: r.jax(&n("logp")),
        dmu: r.jax(&n("dmu")),
        dscale: if has_scale {
            r.jax(&n("dscale"))
        } else {
            vec![0.0; y.len()]
        },
        y,
    }
}

fn kernel(name: &str, y: f64, mu: f64, s: f64) -> (f64, f64, f64) {
    match name {
        "normal" => normal_kernel(y, mu, s),
        "poisson" => {
            let (l, d) = poisson_kernel(y, mu);
            (l, d, 0.0)
        }
        _ => negbin_kernel(y, mu, s),
    }
}

#[test]
fn kernels_vs_references() {
    let Some(mut r) = Refs::open() else { return };
    let cases = [
        case(&mut r, "normal", true),
        case(&mut r, "poisson", false),
        case(&mut r, "negbin", true),
    ];
    for c in &cases {
        let (mut el, mut em, mut es) = (0.0f64, 0.0f64, 0.0f64);
        let (mut vals, mut dms, mut dss) = (vec![], vec![], vec![]);
        for i in 0..c.y.len() {
            let (l, dm, ds) = kernel(c.name, c.y[i], c.mu[i], c.scale[i]);
            el = el.max((l - c.logp[i]).abs() / c.logp[i].abs().max(1.0));
            em = em.max((dm - c.dmu[i]).abs() / c.dmu[i].abs().max(1e-3));
            es = es.max((ds - c.dscale[i]).abs() / c.dscale[i].abs().max(1e-3));
            vals.push(l);
            dms.push(dm);
            dss.push(ds);
        }
        eprintln!(
            "{}: vs JAX value {el:.2e}, dmu {em:.2e}, dscale {es:.2e}",
            c.name
        );
        // JAX's negbin carries the betaln(b >= 8) error (relative 7e-5 of betaln).
        let (tv, tg) = if c.name == "negbin" {
            (2e-4, 2e-4)
        } else {
            (1e-12, 1e-10)
        };
        assert!(
            el <= tv && em <= tg && es <= tg,
            "{}: {el:e} {em:e} {es:e}",
            c.name
        );
        for (k, got, abs_floor) in [
            ("logp", &vals, 1.0),
            ("dmu", &dms, 1e-3),
            ("dscale", &dss, 1e-3),
        ] {
            if let Some(m) = r.mp(&format!("{}.{k}", c.name)) {
                let e = got
                    .iter()
                    .zip(&m)
                    .map(|(a, b)| (a - b).abs() / b.abs().max(abs_floor))
                    .fold(0.0, f64::max);
                report(&format!("{}.{k}", c.name), "mpmath", e);
                assert!(e <= 1e-12, "{}.{k} vs mpmath {e:e}", c.name);
            }
        }
    }
}

#[test]
fn kernel_gradients_vs_finite_differences() {
    let pts: [(f64, f64, f64); 6] = [
        (0.0, 0.3, 1.5),
        (3.0, 2.0, 0.4),
        (7.0, 12.0, 25.0),
        (8.0, 50.0, 3.0),
        (40.0, 33.0, 100.0),
        (0.5, 4.0, 0.9),
    ];
    for &(y, mu, s) in &pts {
        for name in ["normal", "poisson", "negbin"] {
            if name != "normal" && y.fract() != 0.0 {
                continue;
            }
            let (_, dm, ds) = kernel(name, y, mu, s);
            let fm = fd(&|m| kernel(name, y, m, s).0, mu);
            let fs = fd(&|c| kernel(name, y, mu, c).0, s);
            assert!(
                (dm - fm).abs() <= 1e-7 * dm.abs().max(1e-2),
                "{name} dmu at {y},{mu},{s}: {dm} vs {fm}"
            );
            if name != "poisson" {
                assert!(
                    (ds - fs).abs() <= 1e-7 * ds.abs().max(1e-2),
                    "{name} dscale at {y},{mu},{s}: {ds} vs {fs}"
                );
            }
        }
    }
}

#[test]
fn aggregate_mean_vs_sum_and_partials() {
    let obs = [1.0, 4.0, 2.0];
    let pred = [1.5, 3.0, 2.5];
    let mut pb_mean = [0.0; 3];
    let mut pb_sum = [0.0; 3];
    let mean = Likelihood::Normal {
        sd: Scale::Fixed(2.0),
        aggregate: Aggregate::Mean,
    };
    let sum = Likelihood::Normal {
        sd: Scale::Fixed(2.0),
        aggregate: Aggregate::Sum,
    };
    let (lm, sm) = mean.log_prob(&obs, &pred, 2.0, &mut pb_mean);
    let (ls, ss) = sum.log_prob(&obs, &pred, 2.0, &mut pb_sum);
    let hand: f64 = (0..3).map(|i| normal_kernel(obs[i], pred[i], 2.0).0).sum();
    assert!((ls - hand).abs() <= 1e-15 && (lm - hand / 3.0).abs() <= 1e-15);
    assert!((sm - ss / 3.0).abs() <= 1e-15);
    for i in 0..3 {
        assert!((pb_mean[i] - pb_sum[i] / 3.0).abs() <= 1e-15);
    }
    // Hand value: z = (y-mu)/sd, partial dmu = z/sd.
    assert!((pb_sum[0] - (1.0 - 1.5) / 4.0).abs() <= 1e-15);
    // Aggregate partials against finite differences of the aggregate, all three likelihoods.
    let nb = Likelihood::NegativeBinomial {
        dispersion: Scale::Fixed(3.0),
        aggregate: Aggregate::Mean,
    };
    let po = Likelihood::Poisson {
        aggregate: Aggregate::Sum,
    };
    let (o, p) = ([2.0, 0.0, 9.0], [3.0, 1.2, 6.5]);
    for lik in [&nb, &po, &mean] {
        let mut pb = [0.0; 3];
        let (_, dsc) = lik.log_prob(&o, &p, 3.0, &mut pb);
        for i in 0..3 {
            let f = |m: f64| {
                let mut pp = p;
                pp[i] = m;
                lik.log_prob(&o, &pp, 3.0, &mut [0.0; 3]).0
            };
            assert!((pb[i] - fd(&f, p[i])).abs() <= 1e-7 * pb[i].abs().max(1e-2));
        }
        if lik.scale().is_some() {
            let f = |s: f64| lik.log_prob(&o, &p, s, &mut [0.0; 3]).0;
            assert!((dsc - fd(&f, 3.0)).abs() <= 1e-7 * dsc.abs().max(1e-2));
        } else {
            assert_eq!(dsc, 0.0);
        }
    }
}

#[test]
fn normal_from_tolerance_and_errors() {
    let l = Likelihood::normal_from_tolerance(&[10.0, -30.0], 10.0, Aggregate::Mean).unwrap();
    match l {
        Likelihood::Normal {
            sd: Scale::Fixed(sd),
            aggregate: Aggregate::Mean,
        } => {
            assert!((sd - 0.10 * 20.0 / 1.96).abs() <= 1e-15)
        }
        _ => panic!("wrong variant"),
    }
    let e = Likelihood::normal_from_tolerance(&[], 10.0, Aggregate::Sum).unwrap_err();
    assert_eq!(
        e.to_string(),
        "Normal.from_tolerance requires non-empty data."
    );
    let e = Likelihood::normal_from_tolerance(&[0.0, 0.0], 10.0, Aggregate::Sum).unwrap_err();
    assert_eq!(
        e.to_string(),
        "Normal.from_tolerance: mean absolute value is zero."
    );
}

#[test]
fn failure_rule_gives_sentinel_and_zero_gradient() {
    let lik = Likelihood::Poisson {
        aggregate: Aggregate::Mean,
    };
    let mut pb = [0.0; 2];
    let (ll, _) = lik.log_prob(&[1.0, 2.0], &[f64::NAN, 1.0], 1.0, &mut pb);
    assert!(ll.is_nan());
    let mut sg = [0.5];
    let (v, st) = apply_failure_rule(ll, None, &mut [&mut pb, &mut sg]);
    assert_eq!((v, st), (-1e30, LogLikStatus::NonFinite));
    assert!(pb.iter().all(|&g| g == 0.0) && sg[0] == 0.0);
    // A failed solve with a finite value.
    let mut pb = [0.3, 0.4];
    let (v, st) = apply_failure_rule(-2.0, Some(Status::MaxStepsReached), &mut [&mut pb]);
    assert_eq!(
        (v, st),
        (-1e30, LogLikStatus::SolverFailed(Status::MaxStepsReached))
    );
    assert_eq!(pb, [0.0, 0.0]);
    // Success keeps everything.
    let mut pb = [0.3];
    let (v, st) = apply_failure_rule(-2.0, Some(Status::Success), &mut [&mut pb]);
    assert_eq!((v, st, pb[0]), (-2.0, LogLikStatus::Ok, 0.3));
}
