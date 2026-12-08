//! Card N1: prior log densities, bijections, and sampling (spec §4.2).

use summer4_infer::nuts_rs::rand::{SeedableRng, rngs::SmallRng};
use summer4_infer::{Constrained, InferError, Prior};

const H: f64 = 1e-6;
const REL: f64 = 1e-6;

fn assert_close(got: f64, expected: f64, rel: f64, floor: f64, label: &str) {
    if got.is_nan() && expected.is_nan() {
        return;
    }
    if got.is_infinite() && expected.is_infinite() && got.signum() == expected.signum() {
        return;
    }
    let tol = (rel * expected.abs()).max(floor);
    assert!(
        (got - expected).abs() <= tol,
        "{label}: got {got}, expected {expected}, tol {tol}"
    );
}

fn central_diff(f: impl Fn(f64) -> f64, x: f64) -> f64 {
    (f(x + H) - f(x - H)) / (2.0 * H)
}

fn check_d_log_prob(prior: Prior, xs: &[f64], label: &str) {
    for &x in xs {
        let analytic = prior.d_log_prob(x);
        let numeric = central_diff(|t| prior.log_prob(t), x);
        assert_close(
            analytic,
            numeric,
            REL,
            deriv_floor(analytic),
            &format!("{label} d_log_prob at {x}"),
        );
    }
}

fn deriv_floor(analytic: f64) -> f64 {
    1e-9 * analytic.abs().max(1.0)
}

fn check_bijection_derivs(prior: Prior, us: &[f64], label: &str) {
    for &u in us {
        let c = prior.constrain(u);
        let dx = central_diff(|t| prior.constrain(t).x, u);
        assert_close(
            c.dx_du,
            dx,
            REL,
            deriv_floor(c.dx_du),
            &format!("{label} dx_du at {u}"),
        );
        let dld = central_diff(|t| prior.constrain(t).log_det, u);
        assert_close(
            c.dlog_det_du,
            dld,
            REL,
            deriv_floor(c.dlog_det_du),
            &format!("{label} dlog_det_du at {u}"),
        );
    }
}

fn check_roundtrip(prior: Prior, us: &[f64], label: &str) {
    // Rel 1e-12 on |u| ≤ 8; 1e-10 on 8 < |u| ≤ 10 (logit/exp round-trip).
    for &u in us {
        let x = prior.constrain(u).x;
        let u2 = prior.unconstrain(x);
        let rel = if u.abs() <= 8.0 { 1e-12 } else { 1e-10 };
        let tol = rel * u.abs().max(1.0);
        assert!(
            (u2 - u).abs() <= tol,
            "{label} roundtrip at {u}: got {u2}, tol {tol}"
        );
    }
}

const NP_REL: f64 = 1e-12;

fn assert_np(got: f64, expected: f64, label: &str) {
    assert_close(got, expected, NP_REL, 0.0, label);
}

#[test]
fn log_prob_fixed_points() {
    // Hard-coded values from numpyro 0.18 in the pyparity env (jax float64), e.g.
    // `float(numpyro.distributions.Normal(0., 1.).log_prob(0.))`.
    let n01 = Prior::Normal {
        loc: 0.0,
        scale: 1.0,
    };
    // float(d.Normal(0., 1.).log_prob(0.))
    assert_np(n01.log_prob(0.0), -0.918_938_533_204_672_7, "N(0,1)@0");
    // float(d.Normal(0., 1.).log_prob(1.))
    assert_np(n01.log_prob(1.0), -1.418_938_533_204_672_7, "N(0,1)@1");

    let n23 = Prior::Normal {
        loc: 2.0,
        scale: 3.0,
    };
    // float(d.Normal(2., 3.).log_prob(2.))
    assert_np(n23.log_prob(2.0), -2.017_550_821_872_782_2, "N(2,3)@2");
    // float(d.Normal(2., 3.).log_prob(5.))
    assert_np(n23.log_prob(5.0), -2.517_550_821_872_782_2, "N(2,3)@5");

    let ln01 = Prior::LogNormal {
        loc: 0.0,
        scale: 1.0,
    };
    // float(d.LogNormal(0., 1.).log_prob(1.))
    assert_np(ln01.log_prob(1.0), -0.918_938_533_204_672_7, "LN(0,1)@1");
    // float(d.LogNormal(0., 1.).log_prob(np.e))
    assert_np(
        ln01.log_prob(std::f64::consts::E),
        -2.418_938_533_204_672_7,
        "LN(0,1)@e",
    );
    let ln15 = Prior::LogNormal {
        loc: 1.0,
        scale: 0.5,
    };
    // float(d.LogNormal(1., 0.5).log_prob(np.e))
    assert_np(
        ln15.log_prob(std::f64::consts::E),
        -1.225_791_352_644_727_3,
        "LN(1,0.5)@e",
    );

    let u01 = Prior::Uniform { lo: 0.0, hi: 1.0 };
    // float(d.Uniform(0., 1.).log_prob(0.5))
    assert_np(u01.log_prob(0.5), -0.0, "U(0,1)@0.5");
    assert_eq!(u01.log_prob(-0.1), f64::NEG_INFINITY);
    assert_eq!(u01.log_prob(1.1), f64::NEG_INFINITY);
    // float(d.Uniform(0., 1.).log_prob(1e-12))
    assert_np(u01.log_prob(1e-12), -0.0, "U(0,1)@edge_lo");
    // float(d.Uniform(0., 1.).log_prob(1. - 1e-12))
    assert_np(u01.log_prob(1.0 - 1e-12), -0.0, "U(0,1)@edge_hi");

    let um = Prior::Uniform { lo: -2.0, hi: 3.0 };
    // float(d.Uniform(-2., 3.).log_prob(0.))
    assert_np(um.log_prob(0.0), -1.609_437_912_434_100_3, "U(-2,3)@0");

    let beta = Prior::Beta { a: 2.0, b: 3.0 };
    // float(d.Beta(2., 3.).log_prob(0.5))
    assert_np(beta.log_prob(0.5), 0.405_465_108_108_166_4, "Beta(2,3)@0.5");
    // float(d.Beta(2., 3.).log_prob(0.01))
    assert_np(
        beta.log_prob(0.01),
        -2.140_364_207_907_092,
        "Beta(2,3)@0.01",
    );
    // float(d.Beta(2., 3.).log_prob(0.99))
    assert_np(
        beta.log_prob(0.99),
        -6.735_484_058_041_681,
        "Beta(2,3)@0.99",
    );
    let beta_half = Prior::Beta { a: 0.5, b: 0.5 };
    // float(d.Beta(0.5, 0.5).log_prob(0.5))
    assert_np(
        beta_half.log_prob(0.5),
        -0.451_582_705_289_455_54,
        "Beta(0.5,0.5)@0.5",
    );
    assert_eq!(beta.log_prob(0.0), f64::NEG_INFINITY);
    assert_eq!(beta.log_prob(1.0), f64::NEG_INFINITY);

    let g21 = Prior::Gamma {
        concentration: 2.0,
        rate: 1.0,
    };
    // float(d.Gamma(2., 1.).log_prob(1.))
    assert_np(g21.log_prob(1.0), -1.0, "Gamma(2,1)@1");
    let g32 = Prior::Gamma {
        concentration: 3.0,
        rate: 2.0,
    };
    // float(d.Gamma(3., 2.).log_prob(1.5))
    assert_np(
        g32.log_prob(1.5),
        -0.802_775_422_663_779_5,
        "Gamma(3,2)@1.5",
    );

    // TruncatedNormal: neither / low only / high only / both
    let tn_none = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: None,
        high: None,
    };
    // float(d.TruncatedNormal(0., 1.).log_prob(0.))
    assert_np(
        tn_none.log_prob(0.0),
        -0.918_938_533_204_672_7,
        "TN neither@0",
    );

    let tn_low = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: Some(0.0),
        high: None,
    };
    // float(d.TruncatedNormal(0., 1., low=0.).log_prob(1.))
    assert_np(tn_low.log_prob(1.0), -0.725_791_352_644_727_4, "TN low@1");
    assert_eq!(tn_low.log_prob(-0.1), f64::NEG_INFINITY);

    let tn_high = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: None,
        high: Some(1.0),
    };
    // float(d.TruncatedNormal(0., 1., high=1.).log_prob(0.))
    assert_np(tn_high.log_prob(0.0), -0.746_184_754_181_222_8, "TN high@0");
    assert_eq!(tn_high.log_prob(1.1), f64::NEG_INFINITY);

    let tn_both = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: Some(0.0),
        high: Some(2.0),
    };
    // float(d.TruncatedNormal(0., 1., low=0., high=2.).log_prob(1.))
    assert_np(
        tn_both.log_prob(1.0),
        -0.679_223_440_352_337_1,
        "TN both[0,2]@1",
    );

    let tn_sym = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: Some(-1.0),
        high: Some(1.0),
    };
    // float(d.TruncatedNormal(0., 1., low=-1., high=1.).log_prob(0.))
    assert_np(
        tn_sym.log_prob(0.0),
        -0.537_223_386_902_546_7,
        "TN both[-1,1]@0",
    );

    // a > 0 branch of Z
    let tn_pos = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: Some(1.0),
        high: Some(3.0),
    };
    // float(d.TruncatedNormal(0., 1., low=1., high=3.).log_prob(2.))
    assert_np(
        tn_pos.log_prob(2.0),
        -1.069_372_112_657_064_6,
        "TN both[1,3]@2",
    );

    // Far-left two-sided (numpyro accurate at |a|,|b| ≲ 5.5).
    // float(d.TruncatedNormal(0., 1., low=-5.5, high=-5.).log_prob(-5.2))
    let tn_far_left = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: Some(-5.5),
        high: Some(-5.0),
    };
    assert_np(
        tn_far_left.log_prob(-5.2),
        0.694_602_278_066_614_8,
        "TN both[-5.5,-5]@-5.2",
    );

    // Straddling loc with non-unit loc/scale (|a|,|b| ≲ 3 → numpyro).
    // float(d.TruncatedNormal(1.5, 0.7, low=0.2, high=3.1).log_prob(1.5))
    let tn_straddle = Prior::TruncatedNormal {
        loc: 1.5,
        scale: 0.7,
        low: Some(0.2),
        high: Some(3.1),
    };
    assert_np(
        tn_straddle.log_prob(1.5),
        -0.518_540_614_305_134,
        "TN straddle@1.5",
    );

    // One-sided moderate (numpyro).
    // float(d.TruncatedNormal(0., 1., low=2.).log_prob(3.))
    let tn_low2 = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: Some(2.0),
        high: None,
    };
    assert_np(
        tn_low2.log_prob(3.0),
        -1.635_754_199_522_640_1,
        "TN low=2@3",
    );
    // float(d.TruncatedNormal(0., 1., high=-2.).log_prob(-3.))
    let tn_high_m2 = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: None,
        high: Some(-2.0),
    };
    assert_np(
        tn_high_m2.log_prob(-3.0),
        -1.635_754_199_522_640_1,
        "TN high=-2@-3",
    );

    // Far right: scipy stays finite; numpyro may underflow Z.
    // float(scipy.stats.truncnorm(a=40, b=np.inf, loc=0, scale=1).logpdf(40.5))
    let tn_far = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: Some(40.0),
        high: None,
    };
    assert_np(
        tn_far.log_prob(40.5),
        -16.435_496_519_450_908,
        "TN low=40@40.5",
    );
    // float(scipy.stats.truncnorm(a=40, b=41, loc=0, scale=1).logpdf(40.5))
    let tn_far_iv = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: Some(40.0),
        high: Some(41.0),
    };
    assert_np(
        tn_far_iv.log_prob(40.5),
        -16.435_496_519_450_908,
        "TN both[40,41]@40.5",
    );
}

#[test]
fn log_prob_nan_is_neg_infinity() {
    let nan = f64::NAN;
    assert_eq!(
        Prior::Uniform { lo: 0.0, hi: 1.0 }.log_prob(nan),
        f64::NEG_INFINITY
    );
    assert_eq!(
        Prior::Beta { a: 2.0, b: 3.0 }.log_prob(nan),
        f64::NEG_INFINITY
    );
    assert_eq!(
        Prior::Gamma {
            concentration: 2.0,
            rate: 1.0
        }
        .log_prob(nan),
        f64::NEG_INFINITY
    );
    assert_eq!(
        Prior::LogNormal {
            loc: 0.0,
            scale: 1.0
        }
        .log_prob(nan),
        f64::NEG_INFINITY
    );
    assert_eq!(
        Prior::Normal {
            loc: 0.0,
            scale: 1.0
        }
        .log_prob(nan),
        f64::NEG_INFINITY
    );
}

#[test]
fn constrain_matches_numpyro_biject_to() {
    // Hard-coded from numpyro 0.18 `biject_to(dist.support)` in pyparity (jax float64):
    //   t = biject_to(dist.support); x = t(u); ld = t.log_abs_det_jacobian(u, x)
    fn check(prior: Prior, u: f64, x_np: f64, ld_np: f64, label: &str) {
        let c = prior.constrain(u);
        assert_np(c.x, x_np, &format!("{label} x at u={u}"));
        assert_np(c.log_det, ld_np, &format!("{label} log_det at u={u}"));
    }

    let identity = Prior::Normal {
        loc: 0.0,
        scale: 1.0,
    };
    // biject_to(d.Normal(0., 1.).support)
    check(identity, -2.0, -2.0, 0.0, "identity");
    check(identity, 0.5, 0.5, 0.0, "identity");
    check(identity, 40.0, 40.0, 0.0, "identity");

    let exp = Prior::LogNormal {
        loc: 0.0,
        scale: 1.0,
    };
    // biject_to(d.LogNormal(0., 1.).support)  # Positive
    check(exp, -2.0, 0.135_335_283_236_612_7, -2.0, "exp");
    check(exp, 0.5, 1.648_721_270_700_128_2, 0.5, "exp");
    check(exp, 40.0, 2.353_852_668_370_199_7e17, 40.0, "exp");

    let gamma = Prior::Gamma {
        concentration: 2.0,
        rate: 1.0,
    };
    // biject_to(d.Gamma(2., 1.).support)  # same Positive/exp map
    check(gamma, -2.0, 0.135_335_283_236_612_7, -2.0, "gamma_exp");
    check(gamma, 0.5, 1.648_721_270_700_128_2, 0.5, "gamma_exp");
    check(gamma, 40.0, 2.353_852_668_370_199_7e17, 40.0, "gamma_exp");

    let unit = Prior::Beta { a: 2.0, b: 3.0 };
    // biject_to(d.Beta(2., 3.).support)  # UnitInterval / sigmoid
    check(
        unit,
        -2.0,
        0.119_202_922_022_117_55,
        -2.253_856_022_085_945_4,
        "sigmoid",
    );
    check(
        unit,
        0.5,
        0.622_459_331_201_854_6,
        -1.448_153_968_360_213_4,
        "sigmoid",
    );
    check(unit, 40.0, 0.999_999_999_999_999_8, -40.0, "sigmoid");

    let u01 = Prior::Uniform { lo: 0.0, hi: 1.0 };
    // biject_to(d.Uniform(0., 1.).support)
    check(
        u01,
        -2.0,
        0.119_202_922_022_117_55,
        -2.253_856_022_085_945_4,
        "interval[0,1]",
    );
    check(
        u01,
        0.5,
        0.622_459_331_201_854_6,
        -1.448_153_968_360_213_4,
        "interval[0,1]",
    );
    check(u01, 40.0, 0.999_999_999_999_999_8, -40.0, "interval[0,1]");

    let um = Prior::Uniform { lo: -2.0, hi: 5.0 };
    // biject_to(d.Uniform(-2., 5.).support)
    check(
        um,
        -2.0,
        -1.165_579_545_845_177_2,
        -0.307_945_873_030_632_14,
        "interval[-2,5]",
    );
    check(
        um,
        0.5,
        2.357_215_318_412_982_3,
        0.497_756_180_695_099_86,
        "interval[-2,5]",
    );
    check(
        um,
        40.0,
        4.999_999_999_999_998,
        -38.054_089_850_944_685,
        "interval[-2,5]",
    );

    let tn_gt = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: Some(0.0),
        high: None,
    };
    // biject_to(d.TruncatedNormal(0., 1., low=0.).support)  # GreaterThan
    check(tn_gt, -2.0, 0.135_335_283_236_612_7, -2.0, "greater_than");
    check(tn_gt, 0.5, 1.648_721_270_700_128_2, 0.5, "greater_than");
    check(
        tn_gt,
        40.0,
        2.353_852_668_370_199_7e17,
        40.0,
        "greater_than",
    );

    let tn_lt = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: None,
        high: Some(1.0),
    };
    // biject_to(d.TruncatedNormal(0., 1., high=1.).support)  # LessThan
    check(tn_lt, -2.0, 0.864_664_716_763_387_3, -2.0, "less_than");
    check(tn_lt, 0.5, -0.648_721_270_700_128_2, 0.5, "less_than");
    check(tn_lt, 40.0, -2.353_852_668_370_199_7e17, 40.0, "less_than");

    let tn_iv = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: Some(-1.0),
        high: Some(2.0),
    };
    // biject_to(d.TruncatedNormal(0., 1., low=-1., high=2.).support)
    check(
        tn_iv,
        -2.0,
        -0.642_391_233_933_647_4,
        -1.155_243_733_417_835_6,
        "interval[-1,2]",
    );
    check(
        tn_iv,
        0.5,
        0.867_377_993_605_563_9,
        -0.349_541_679_692_103_6,
        "interval[-1,2]",
    );
    check(
        tn_iv,
        40.0,
        1.999_999_999_999_999_1,
        -38.901_387_711_331_89,
        "interval[-1,2]",
    );
}

#[test]
fn derivatives_match_finite_differences() {
    let us = [-2.0, -0.5, 0.0, 0.5, 2.0];
    let us_wide = [-20.0, -8.0, -2.0, -0.5, 0.0, 0.5, 2.0, 8.0, 20.0];

    let normal = Prior::Normal {
        loc: 1.0,
        scale: 2.0,
    };
    check_d_log_prob(normal, &[0.0, 1.0, 3.0], "Normal");
    check_bijection_derivs(normal, &us, "Normal");

    let lognormal = Prior::LogNormal {
        loc: 0.0,
        scale: 1.0,
    };
    check_d_log_prob(lognormal, &[0.5, 1.0, 2.0], "LogNormal");
    check_bijection_derivs(lognormal, &us, "LogNormal");

    let uniform = Prior::Uniform { lo: -1.0, hi: 2.0 };
    check_d_log_prob(uniform, &[-0.5, 0.0, 1.5], "Uniform");
    check_bijection_derivs(uniform, &us_wide, "Uniform");

    let beta = Prior::Beta { a: 2.0, b: 5.0 };
    check_d_log_prob(beta, &[0.1, 0.3, 0.7], "Beta");
    check_bijection_derivs(beta, &us_wide, "Beta");

    let gamma = Prior::Gamma {
        concentration: 2.5,
        rate: 1.5,
    };
    check_d_log_prob(gamma, &[0.5, 1.0, 2.0], "Gamma");
    check_bijection_derivs(gamma, &us, "Gamma");

    let tn_none = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.5,
        low: None,
        high: None,
    };
    check_d_log_prob(tn_none, &[-1.0, 0.0, 2.0], "TN none");
    check_bijection_derivs(tn_none, &us, "TN none");

    let tn_low = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: Some(-0.5),
        high: None,
    };
    check_d_log_prob(tn_low, &[0.0, 1.0, 2.0], "TN low");
    check_bijection_derivs(tn_low, &us, "TN low");

    let tn_high = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: None,
        high: Some(2.0),
    };
    check_d_log_prob(tn_high, &[-1.0, 0.0, 1.0], "TN high");
    check_bijection_derivs(tn_high, &us, "TN high");

    let tn_both = Prior::TruncatedNormal {
        loc: 0.0,
        scale: 1.0,
        low: Some(-1.0),
        high: Some(2.0),
    };
    check_d_log_prob(tn_both, &[-0.5, 0.0, 1.0], "TN both");
    check_bijection_derivs(tn_both, &us_wide, "TN both");
}

#[test]
fn unconstrain_constrain_roundtrip() {
    let us: Vec<f64> = (-10..=10).map(|i| i as f64).collect();
    let priors = [
        Prior::Normal {
            loc: 0.0,
            scale: 1.0,
        },
        Prior::LogNormal {
            loc: 0.0,
            scale: 1.0,
        },
        Prior::Uniform { lo: -2.0, hi: 5.0 },
        Prior::Beta { a: 2.0, b: 3.0 },
        Prior::Gamma {
            concentration: 2.0,
            rate: 1.0,
        },
        Prior::TruncatedNormal {
            loc: 0.0,
            scale: 1.0,
            low: None,
            high: None,
        },
        Prior::TruncatedNormal {
            loc: 0.0,
            scale: 1.0,
            low: Some(0.0),
            high: None,
        },
        Prior::TruncatedNormal {
            loc: 0.0,
            scale: 1.0,
            low: None,
            high: Some(1.0),
        },
        Prior::TruncatedNormal {
            loc: 0.0,
            scale: 1.0,
            low: Some(-1.0),
            high: Some(2.0),
        },
    ];
    for (i, prior) in priors.into_iter().enumerate() {
        check_roundtrip(prior, &us, &format!("prior[{i}]"));
    }
}

#[test]
fn clipped_sigmoid_dx_du_is_zero() {
    let beta = Prior::Beta { a: 2.0, b: 3.0 };
    let uniform = Prior::Uniform { lo: 0.0, hi: 1.0 };
    for prior in [beta, uniform] {
        for &u in &[36.5_f64, 40.0, -745.0, -800.0] {
            let c = prior.constrain(u);
            assert_eq!(c.dx_du, 0.0, "dx_du at u={u}");
        }
    }
}

fn assert_constrained(
    c: Constrained,
    x: f64,
    dx_du: f64,
    log_det: f64,
    dlog_det_du: f64,
    label: &str,
) {
    assert_np(c.x, x, &format!("{label} x"));
    assert_np(c.dx_du, dx_du, &format!("{label} dx_du"));
    assert_np(c.log_det, log_det, &format!("{label} log_det"));
    assert_np(c.dlog_det_du, dlog_det_du, &format!("{label} dlog_det_du"));
}

#[test]
fn clipping_at_large_u() {
    // Exact expected constrain values for |u| ∈ {37, 40, 745, 800} (and negatives).
    let beta = Prior::Beta { a: 2.0, b: 3.0 };
    let u01 = Prior::Uniform { lo: 0.0, hi: 1.0 };
    let um = Prior::Uniform { lo: -2.0, hi: 5.0 };
    let ln = Prior::LogNormal {
        loc: 0.0,
        scale: 1.0,
    };
    let one_eps = 1.0 - f64::EPSILON;
    let tiny = f64::MIN_POSITIVE;

    for (u, x_unit, ld, dld) in [
        (-800.0, tiny, -800.0, 1.0),
        (-745.0, tiny, -745.0, 1.0),
        (-40.0, 4.248_354_255_291_589e-18, -40.0, 1.0),
        (
            -37.0,
            8.533_047_625_744_066e-17,
            -37.0,
            0.999_999_999_999_999_8,
        ),
        (37.0, one_eps, -37.0, -1.0),
        (40.0, one_eps, -40.0, -1.0),
        (745.0, one_eps, -745.0, -1.0),
        (800.0, one_eps, -800.0, -1.0),
    ] {
        // Clip-active ⇒ dx_du = 0 (JAX clip grad); else sig(1-sig) with sig ≈ x_unit here.
        let dx_du = if u <= -745.0 || u >= 37.0 {
            0.0
        } else {
            x_unit * (1.0 - x_unit)
        };
        assert_constrained(
            beta.constrain(u),
            x_unit,
            dx_du,
            ld,
            dld,
            &format!("sigmoid u={u}"),
        );
        assert_constrained(
            u01.constrain(u),
            x_unit,
            dx_du,
            ld,
            dld,
            &format!("interval[0,1] u={u}"),
        );
    }

    for (u, x, dx_du, ld, dld) in [
        (-800.0, -2.0, 0.0, -798.054_089_850_944_7, 1.0),
        (-745.0, -2.0, 0.0, -743.054_089_850_944_7, 1.0),
        (
            -40.0,
            -2.0,
            2.973_847_978_704_112_5e-17,
            -38.054_089_850_944_685,
            1.0,
        ),
        (
            -37.0,
            -1.999_999_999_999_999_3,
            5.973_133_338_020_845e-16,
            -35.054_089_850_944_685,
            0.999_999_999_999_999_8,
        ),
        (
            37.0,
            4.999_999_999_999_998,
            0.0,
            -35.054_089_850_944_685,
            -1.0,
        ),
        (
            40.0,
            4.999_999_999_999_998,
            0.0,
            -38.054_089_850_944_685,
            -1.0,
        ),
        (
            745.0,
            4.999_999_999_999_998,
            0.0,
            -743.054_089_850_944_7,
            -1.0,
        ),
        (
            800.0,
            4.999_999_999_999_998,
            0.0,
            -798.054_089_850_944_7,
            -1.0,
        ),
    ] {
        assert_constrained(
            um.constrain(u),
            x,
            dx_du,
            ld,
            dld,
            &format!("interval[-2,5] u={u}"),
        );
    }

    for (u, x, ld) in [
        (-800.0, 0.0, -800.0),
        (-745.0, 0.0, -745.0),
        (-40.0, 4.248_354_255_291_589e-18, -40.0),
        (-37.0, 8.533_047_625_744_066e-17, -37.0),
        (37.0, 1.171_914_237_280_261_2e16, 37.0),
        (40.0, 2.353_852_668_370_199_7e17, 40.0),
        (745.0, f64::INFINITY, 745.0),
        (800.0, f64::INFINITY, 800.0),
    ] {
        let c = ln.constrain(u);
        if x.is_infinite() {
            assert!(c.x.is_infinite() && c.x.is_sign_positive(), "exp x at {u}");
        } else if x == 0.0 {
            // libm may return a +0 denormal where Python math.exp underflows to 0.
            assert!(
                c.x == 0.0 || (c.x > 0.0 && c.x <= f64::MIN_POSITIVE),
                "exp x at {u}: {}",
                c.x
            );
        } else {
            assert_np(c.x, x, &format!("exp x at {u}"));
        }
        assert_np(c.dx_du, c.x, &format!("exp dx_du at {u}"));
        assert_np(c.log_det, ld, &format!("exp log_det at {u}"));
        assert_np(c.dlog_det_du, 1.0, &format!("exp dlog_det_du at {u}"));
    }

    // Overflow / underflow of exp: log_prob must not be a finite wrong value.
    let lp_pos = ln.log_prob(ln.constrain(800.0).x);
    assert!(
        lp_pos.is_nan() || lp_pos.is_infinite(),
        "log_prob(exp(800)) = {lp_pos}"
    );
    let lp_neg = ln.log_prob(ln.constrain(-800.0).x);
    assert!(
        lp_neg.is_nan() || lp_neg == f64::NEG_INFINITY,
        "log_prob(exp(-800)) = {lp_neg}"
    );
}

#[test]
fn validate_rejects_bad_parameters() {
    let bad = [
        (Prior::Uniform { lo: 1.0, hi: 0.0 }, "lo must be < hi"),
        (
            Prior::Normal {
                loc: 0.0,
                scale: 0.0,
            },
            "scale must be > 0",
        ),
        (
            Prior::LogNormal {
                loc: 0.0,
                scale: -1.0,
            },
            "scale must be > 0",
        ),
        (Prior::Beta { a: 0.0, b: 1.0 }, "a and b must be > 0"),
        (
            Prior::Gamma {
                concentration: 1.0,
                rate: -0.5,
            },
            "concentration and rate must be > 0",
        ),
        (
            Prior::TruncatedNormal {
                loc: 0.0,
                scale: 1.0,
                low: Some(2.0),
                high: Some(1.0),
            },
            "low must be < high",
        ),
        (
            Prior::Normal {
                loc: f64::NAN,
                scale: 1.0,
            },
            "loc and scale must be finite",
        ),
    ];
    for (prior, needle) in bad {
        let err = prior.validate("site_a").expect_err("expected invalid");
        match err {
            InferError::InvalidPrior { site, reason } => {
                assert_eq!(site, "site_a");
                assert!(
                    reason.contains(needle),
                    "reason {reason:?} missing {needle:?}"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
    Prior::Normal {
        loc: 0.0,
        scale: 1.0,
    }
    .validate("ok")
    .unwrap();
}

fn check_truncated_samples(
    prior: Prior,
    expected_mean: f64,
    variance: f64,
    n: usize,
    rng: &mut SmallRng,
    label: &str,
) {
    let (low, high) = match prior {
        Prior::TruncatedNormal { low, high, .. } => (low, high),
        _ => panic!("{label}: expected TruncatedNormal"),
    };
    let mut sum = 0.0;
    for _ in 0..n {
        let x = prior.sample(rng);
        if let Some(lo) = low {
            assert!(x >= lo, "{label}: draw {x} < low {lo}");
        }
        if let Some(hi) = high {
            assert!(x <= hi, "{label}: draw {x} > high {hi}");
        }
        sum += x;
    }
    let mean = sum / n as f64;
    let se = (variance / n as f64).sqrt();
    assert!(
        (mean - expected_mean).abs() < 4.0 * se,
        "{label}: mean {mean} vs {expected_mean}, se {se}"
    );
}

#[test]
fn truncated_normal_sample_means() {
    let n = 20_000_usize;
    let mut rng = SmallRng::seed_from_u64(42);

    // TruncatedNormal(0, 1, low=0): Z > 0.1 (rejection). mean = √(2/π), var = 1 − 2/π
    // float(scipy.stats.truncnorm(a=0, b=np.inf, loc=0, scale=1).mean())
    check_truncated_samples(
        Prior::TruncatedNormal {
            loc: 0.0,
            scale: 1.0,
            low: Some(0.0),
            high: None,
        },
        (2.0 / std::f64::consts::PI).sqrt(),
        1.0 - 2.0 / std::f64::consts::PI,
        n,
        &mut rng,
        "low=0 Z>0.1",
    );

    // High-only with Z > 0.1 (rejection).
    // float(scipy.stats.truncnorm(a=-np.inf, b=1, loc=0, scale=1).mean())
    // float(scipy.stats.truncnorm(a=-np.inf, b=1, loc=0, scale=1).var())
    check_truncated_samples(
        Prior::TruncatedNormal {
            loc: 0.0,
            scale: 1.0,
            low: None,
            high: Some(1.0),
        },
        -0.287_599_970_939_178_4,
        0.629_686_285_776_605_5,
        n,
        &mut rng,
        "high=1 Z>0.1",
    );

    // Two-sided with Z > 0.1; mean 0 by symmetry.
    // float(scipy.stats.truncnorm(a=-1, b=1, loc=0, scale=1).var())
    check_truncated_samples(
        Prior::TruncatedNormal {
            loc: 0.0,
            scale: 1.0,
            low: Some(-1.0),
            high: Some(1.0),
        },
        0.0,
        0.291_125_094_772_793,
        n,
        &mut rng,
        "both[-1,1] Z>0.1",
    );

    // Z <= 0.1: low-only far right tail (inverse CDF via Q).
    // float(scipy.stats.truncnorm(a=8, b=np.inf, loc=0, scale=1).mean())
    // float(scipy.stats.truncnorm(a=8, b=np.inf, loc=0, scale=1).var())
    check_truncated_samples(
        Prior::TruncatedNormal {
            loc: 0.0,
            scale: 1.0,
            low: Some(8.0),
            high: None,
        },
        8.121_368_112_236_123,
        0.014_324_883_443_255_998,
        n,
        &mut rng,
        "low=8 Z<=0.1",
    );

    // Z <= 0.1: high-only far left tail (inverse CDF via Φ).
    // float(scipy.stats.truncnorm(a=-np.inf, b=-8, loc=0, scale=1).mean())
    // float(scipy.stats.truncnorm(a=-np.inf, b=-8, loc=0, scale=1).var())
    check_truncated_samples(
        Prior::TruncatedNormal {
            loc: 0.0,
            scale: 1.0,
            low: None,
            high: Some(-8.0),
        },
        -8.121_368_112_236_123,
        0.014_324_883_443_255_998,
        n,
        &mut rng,
        "high=-8 Z<=0.1",
    );

    // Z <= 0.1: two-sided narrow far-right interval (inverse CDF via Q).
    // float(scipy.stats.truncnorm(a=5, b=5.5, loc=0, scale=1).mean())
    // float(scipy.stats.truncnorm(a=5, b=5.5, loc=0, scale=1).var())
    check_truncated_samples(
        Prior::TruncatedNormal {
            loc: 0.0,
            scale: 1.0,
            low: Some(5.0),
            high: Some(5.5),
        },
        5.152_101_776_907_276,
        0.015_174_083_348_772_35,
        n,
        &mut rng,
        "both[5,5.5] Z<=0.1",
    );
}
