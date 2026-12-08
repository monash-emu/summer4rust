//! Scalar prior families and numpyro `biject_to` change-of-variables (spec §3.2).

use crate::error::InferError;
use rand::Rng;
use rand::distr::Open01;
use rand_distr::{Beta as BetaDist, Distribution, Gamma as GammaDist, LogNormal, Normal, Uniform};

/// Constrained value of a bijection together with the Jacobian factors of §3.2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Constrained {
    /// Constrained-space value `x = f(u)`.
    pub x: f64,
    /// `dx/du`. For sigmoid/interval this is 0 where numpyro's clipped expit saturates
    /// (JAX gradient of `clip` is 0 outside the open interval); otherwise `sig(1-sig)`
    /// (times `hi-lo` for interval).
    pub dx_du: f64,
    /// `log|f'(u)|`.
    pub log_det: f64,
    /// `d/du log|f'(u)|`.
    pub dlog_det_du: f64,
}

/// A prior on one scalar sample site. Mirrors `summer4rust.priors` (and summer4's `epi.priors`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Prior {
    /// Uniform on `[lo, hi]`.
    Uniform {
        /// Lower endpoint.
        lo: f64,
        /// Upper endpoint.
        hi: f64,
    },
    /// Normal with mean `loc` and standard deviation `scale`.
    Normal {
        /// Mean.
        loc: f64,
        /// Standard deviation.
        scale: f64,
    },
    /// Log-normal: `ln x ~ Normal(loc, scale)`.
    LogNormal {
        /// Mean of `ln x`.
        loc: f64,
        /// Standard deviation of `ln x`.
        scale: f64,
    },
    /// Truncated normal on `(low, high)` (each bound optional).
    TruncatedNormal {
        /// Mean of the untruncated normal.
        loc: f64,
        /// Standard deviation of the untruncated normal.
        scale: f64,
        /// Optional lower truncation point.
        low: Option<f64>,
        /// Optional upper truncation point.
        high: Option<f64>,
    },
    /// Beta(`a`, `b`) on `(0, 1)`.
    Beta {
        /// First shape.
        a: f64,
        /// Second shape.
        b: f64,
    },
    /// Gamma with shape `concentration` and rate `rate` (mean = concentration / rate).
    Gamma {
        /// Shape `k`.
        concentration: f64,
        /// Rate `r` (scale = `1/r`).
        rate: f64,
    },
}

const LN_2PI: f64 = 1.837_877_066_409_345_3; // ln(2 π)
const SQRT_2: f64 = std::f64::consts::SQRT_2;
const FRAC_2_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;
const LN_SQRT_PI: f64 = 0.572_364_942_924_700_1; // 0.5 ln π

/// Stable softplus: `sp(v) = max(v,0) + ln1p(exp(-|v|))` (numpyro / JAX).
#[inline]
fn softplus(v: f64) -> f64 {
    v.max(0.0) + libm::log1p(libm::exp(-v.abs()))
}

/// Unclipped logistic sigmoid.
#[inline]
fn sigmoid(u: f64) -> f64 {
    1.0 / (1.0 + libm::exp(-u))
}

/// numpyro `_clipped_expit`: sigmoid clipped to `[f64::MIN_POSITIVE, 1 - f64::EPSILON]`.
#[inline]
fn clipped_sigmoid(u: f64) -> f64 {
    sigmoid(u).clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON)
}

#[inline]
fn logit(x: f64) -> f64 {
    libm::log(x) - libm::log1p(-x)
}

/// Standard normal CDF via erfc: `Φ(z) = 0.5 erfc(-z / √2)`.
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn norm_cdf(z: f64) -> f64 {
    0.5 * libm::erfc(-z / SQRT_2)
}

/// Standard normal survival / upper tail: `Q(z) = 0.5 erfc(z / √2)`.
#[inline]
fn norm_sf(z: f64) -> f64 {
    0.5 * libm::erfc(z / SQRT_2)
}

/// `ln erfc(x)`, with an erfcx-style asymptotic when `erfc` underflows.
fn ln_erfc(x: f64) -> f64 {
    if x < 0.0 {
        // erfc(x) = 2 - erfc(-x) ∈ (1, 2) for x < 0.
        return libm::log(libm::erfc(x));
    }
    let e = libm::erfc(x);
    if e > 0.0 {
        libm::log(e)
    } else {
        // erfc(x) ∼ exp(-x²) / (x √π) · (1 - 1/(2x²) + …).
        let x2 = x * x;
        let series = 1.0 - 0.5 / x2 + 0.75 / (x2 * x2);
        -x2 - libm::log(x) - LN_SQRT_PI + libm::log(series)
    }
}

/// Mills-ratio asymptotic for `ln Q(z)` at large positive `z`
/// (`Q(z) ∼ φ(z)/z · (1 - 1/z² + 3/z⁴ - 15/z⁶ + …)`).
fn ln_norm_sf_asymptotic(z: f64) -> f64 {
    let z2 = z * z;
    let r = 1.0 / z2;
    // Partial sum of the asymptotic series inside the mills factor.
    let series = 1.0 - r + 3.0 * r * r - 15.0 * r * r * r + 105.0 * r * r * r * r;
    -0.5 * z2 - 0.5 * LN_2PI - libm::log(z) + libm::log(series)
}

/// `ln Q(z)` for the standard normal survival function.
fn ln_norm_sf(z: f64) -> f64 {
    if z < 0.0 {
        // Q(z) = 1 - Φ(z) = 1 - Q(-z); use log1p when the upper tail of -z is small.
        let q_pos = norm_sf(-z);
        if q_pos < 0.5 {
            libm::log1p(-q_pos)
        } else {
            libm::log(norm_sf(z))
        }
    } else {
        let q = norm_sf(z);
        if q > 0.0 {
            libm::log(q)
        } else {
            ln_norm_sf_asymptotic(z)
        }
    }
}

/// `ln Φ(z)`.
fn ln_norm_cdf(z: f64) -> f64 {
    ln_norm_sf(-z)
}

/// Inverse complementary error function by Newton refinement (relative / log residual).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn erfcinv(y: f64) -> f64 {
    // Domain (0, 2). Use symmetry around 1 so we only solve on (0, 1].
    let (y, sign) = if y > 1.0 { (2.0 - y, -1.0) } else { (y, 1.0) };
    if y <= 0.0 {
        return sign * f64::INFINITY;
    }
    if y >= 1.0 {
        return 0.0;
    }
    sign * erfcinv_unit(y)
}

/// `erfcinv` on `(0, 1]`.
fn erfcinv_unit(y: f64) -> f64 {
    // Initial guess: asymptotic for small y, linear near y = 1.
    let mut w = if y < 0.05 {
        let t = libm::sqrt(-libm::log(y));
        t - libm::log(t * std::f64::consts::PI.sqrt()) / (2.0 * t)
    } else {
        (1.0 - y) * (std::f64::consts::PI.sqrt() / 2.0)
    };

    if y < 1e-20 {
        // Newton on ln erfc(w) − ln y (stable for tiny y).
        let ln_y = libm::log(y);
        for _ in 0..64 {
            let err = ln_erfc(w) - ln_y;
            if err.abs() < 1e-14 {
                break;
            }
            let erfc_w = libm::erfc(w);
            let deriv = if erfc_w > 0.0 {
                -FRAC_2_SQRT_PI * libm::exp(-w * w) / erfc_w
            } else {
                // d/dw ln erfc ∼ −2x − 1/x for the asymptotic form.
                -2.0 * w - 1.0 / w
            };
            let step = err / deriv;
            w -= step;
            if step.abs() < 1e-14 * (1.0 + w.abs()) {
                break;
            }
        }
    } else {
        for _ in 0..32 {
            let ew = libm::erfc(w);
            let rel = (ew - y).abs() / y;
            if rel < 1e-14 {
                break;
            }
            let deriv = -FRAC_2_SQRT_PI * libm::exp(-w * w);
            let step = (ew - y) / deriv;
            w -= step;
            if step.abs() < 1e-14 * (1.0 + w.abs()) {
                break;
            }
        }
    }
    w
}

/// `erfcinv(exp(ln_y))` for possibly underflowing `exp(ln_y)`.
fn erfcinv_from_ln_y(ln_y: f64) -> f64 {
    if ln_y >= 0.0 {
        return erfcinv_unit(libm::exp(ln_y).min(1.0));
    }
    if ln_y > -700.0 {
        let y = libm::exp(ln_y);
        if y > 0.0 {
            return erfcinv_unit(y);
        }
    }
    // Asymptotic guess then log-Newton.
    let mut w = libm::sqrt(-ln_y);
    w -= libm::log(w * std::f64::consts::PI.sqrt()) / (2.0 * w);
    for _ in 0..64 {
        let err = ln_erfc(w) - ln_y;
        if err.abs() < 1e-14 {
            break;
        }
        let erfc_w = libm::erfc(w);
        let deriv = if erfc_w > 0.0 {
            -FRAC_2_SQRT_PI * libm::exp(-w * w) / erfc_w
        } else {
            -2.0 * w - 1.0 / w
        };
        let step = err / deriv;
        w -= step;
        if step.abs() < 1e-14 * (1.0 + w.abs()) {
            break;
        }
    }
    w
}

/// Inverse standard normal CDF: `Φ⁻¹(p) = -√2 · erfcinv(2p)`.
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn norm_inv_cdf(p: f64) -> f64 {
    -SQRT_2 * erfcinv(2.0 * p)
}

fn norm_inv_sf_log(ln_v: f64) -> f64 {
    SQRT_2 * erfcinv_from_ln_y(ln_v + std::f64::consts::LN_2)
}

fn norm_inv_cdf_log(ln_p: f64) -> f64 {
    -norm_inv_sf_log(ln_p)
}

#[inline]
fn normal_log_prob(x: f64, loc: f64, scale: f64) -> f64 {
    let z = (x - loc) / scale;
    -0.5 * z * z - libm::log(scale) - 0.5 * LN_2PI
}

#[inline]
fn normal_d_log_prob(x: f64, loc: f64, scale: f64) -> f64 {
    -(x - loc) / (scale * scale)
}

/// `ln Z` for the truncated-normal normaliser of §3.2 (`a = (lo-m)/s`, `b = (hi-m)/s`).
///
/// One-sided tails use a stable `ln Q` / `ln Φ`; two-sided uses
/// `ln Q(a) + ln1p(-exp(ln Q(b) - ln Q(a)))` (and the left-side mirror).
fn truncated_normal_log_z(loc: f64, scale: f64, low: Option<f64>, high: Option<f64>) -> f64 {
    let a = low.map(|lo| (lo - loc) / scale);
    let b = high.map(|hi| (hi - loc) / scale);
    match (a, b) {
        (None, None) => 0.0,
        (Some(a), None) => ln_norm_sf(a),
        (None, Some(b)) => ln_norm_cdf(b),
        (Some(a), Some(b)) => {
            if a > 0.0 {
                let ln_qa = ln_norm_sf(a);
                let ln_qb = ln_norm_sf(b);
                ln_qa + libm::log1p(-libm::exp(ln_qb - ln_qa))
            } else {
                let ln_pb = ln_norm_cdf(b);
                let ln_pa = ln_norm_cdf(a);
                ln_pb + libm::log1p(-libm::exp(ln_pa - ln_pb))
            }
        }
    }
}

fn constrain_identity(u: f64) -> Constrained {
    Constrained {
        x: u,
        dx_du: 1.0,
        log_det: 0.0,
        dlog_det_du: 0.0,
    }
}

fn constrain_exp(u: f64) -> Constrained {
    let x = libm::exp(u);
    Constrained {
        x,
        dx_du: x,
        log_det: u,
        dlog_det_du: 1.0,
    }
}

fn constrain_greater_than(lo: f64, u: f64) -> Constrained {
    let e = libm::exp(u);
    Constrained {
        x: lo + e,
        dx_du: e,
        log_det: u,
        dlog_det_du: 1.0,
    }
}

fn constrain_less_than(hi: f64, u: f64) -> Constrained {
    let e = libm::exp(u);
    Constrained {
        x: hi - e,
        dx_du: -e,
        log_det: u,
        dlog_det_du: 1.0,
    }
}

fn sigmoid_dx_du(sig: f64) -> f64 {
    // JAX gradient of clip(expit(u), tiny, 1-eps) is 0 where the clip is active.
    if sig >= 1.0 - f64::EPSILON || sig <= f64::MIN_POSITIVE {
        0.0
    } else {
        sig * (1.0 - sig)
    }
}

fn constrain_sigmoid(u: f64) -> Constrained {
    let sig = sigmoid(u);
    let x = clipped_sigmoid(u);
    Constrained {
        x,
        dx_du: sigmoid_dx_du(sig),
        log_det: -softplus(u) - softplus(-u),
        dlog_det_du: 1.0 - 2.0 * sig,
    }
}

fn constrain_interval(lo: f64, hi: f64, u: f64) -> Constrained {
    let sig = sigmoid(u);
    let width = hi - lo;
    let x = lo + width * clipped_sigmoid(u);
    Constrained {
        x,
        dx_du: width * sigmoid_dx_du(sig),
        log_det: libm::log(width) - softplus(u) - softplus(-u),
        dlog_det_du: 1.0 - 2.0 * sig,
    }
}

impl Prior {
    /// Parameter checks (finite, scale > 0, lo < hi, a, b, concentration, rate > 0, low < high).
    ///
    /// `site` is the sample-site name carried in [`InferError::InvalidPrior`].
    pub fn validate(&self, site: &str) -> Result<(), InferError> {
        let err = |reason: &str| InferError::InvalidPrior {
            site: site.to_owned(),
            reason: reason.to_owned(),
        };
        match *self {
            Prior::Uniform { lo, hi } => {
                if !lo.is_finite() || !hi.is_finite() {
                    return Err(err("lo and hi must be finite"));
                }
                if lo >= hi {
                    return Err(err("lo must be < hi"));
                }
            }
            Prior::Normal { loc, scale } | Prior::LogNormal { loc, scale } => {
                if !loc.is_finite() || !scale.is_finite() {
                    return Err(err("loc and scale must be finite"));
                }
                if scale <= 0.0 {
                    return Err(err("scale must be > 0"));
                }
            }
            Prior::TruncatedNormal {
                loc,
                scale,
                low,
                high,
            } => {
                if !loc.is_finite() || !scale.is_finite() {
                    return Err(err("loc and scale must be finite"));
                }
                if scale <= 0.0 {
                    return Err(err("scale must be > 0"));
                }
                if let Some(lo) = low
                    && !lo.is_finite()
                {
                    return Err(err("low must be finite"));
                }
                if let Some(hi) = high
                    && !hi.is_finite()
                {
                    return Err(err("high must be finite"));
                }
                if let (Some(lo), Some(hi)) = (low, high)
                    && lo >= hi
                {
                    return Err(err("low must be < high"));
                }
            }
            Prior::Beta { a, b } => {
                if !a.is_finite() || !b.is_finite() {
                    return Err(err("a and b must be finite"));
                }
                if a <= 0.0 || b <= 0.0 {
                    return Err(err("a and b must be > 0"));
                }
            }
            Prior::Gamma {
                concentration,
                rate,
            } => {
                if !concentration.is_finite() || !rate.is_finite() {
                    return Err(err("concentration and rate must be finite"));
                }
                if concentration <= 0.0 || rate <= 0.0 {
                    return Err(err("concentration and rate must be > 0"));
                }
            }
        }
        Ok(())
    }

    /// Log density at constrained `x` (full normalisation, as numpyro); `-inf` outside the support
    /// (including when `x` is NaN).
    pub fn log_prob(&self, x: f64) -> f64 {
        match *self {
            Prior::Normal { loc, scale } => {
                if !x.is_finite() {
                    return f64::NEG_INFINITY;
                }
                normal_log_prob(x, loc, scale)
            }
            Prior::LogNormal { loc, scale } => {
                // NaN and non-positive → -inf (NaN comparisons are false).
                if x.is_nan() || x <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                normal_log_prob(libm::log(x), loc, scale) - libm::log(x)
            }
            Prior::Uniform { lo, hi } => {
                if x.is_nan() || x < lo || x > hi {
                    return f64::NEG_INFINITY;
                }
                -libm::log(hi - lo)
            }
            Prior::Beta { a, b } => {
                if x.is_nan() || x <= 0.0 || x >= 1.0 {
                    return f64::NEG_INFINITY;
                }
                (a - 1.0) * libm::log(x) + (b - 1.0) * libm::log1p(-x)
                    - (libm::lgamma(a) + libm::lgamma(b) - libm::lgamma(a + b))
            }
            Prior::Gamma {
                concentration: k,
                rate: r,
            } => {
                if x.is_nan() || x <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                k * libm::log(r) + (k - 1.0) * libm::log(x) - r * x - libm::lgamma(k)
            }
            Prior::TruncatedNormal {
                loc,
                scale,
                low,
                high,
            } => {
                if !x.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if let Some(lo) = low
                    && x < lo
                {
                    return f64::NEG_INFINITY;
                }
                if let Some(hi) = high
                    && x > hi
                {
                    return f64::NEG_INFINITY;
                }
                let ln_z = truncated_normal_log_z(loc, scale, low, high);
                if !ln_z.is_finite() {
                    return f64::NEG_INFINITY;
                }
                normal_log_prob(x, loc, scale) - ln_z
            }
        }
    }

    /// `d log_prob / dx` inside the support.
    pub fn d_log_prob(&self, x: f64) -> f64 {
        match *self {
            Prior::Normal { loc, scale } => normal_d_log_prob(x, loc, scale),
            Prior::LogNormal { loc, scale } => {
                // d/dx [Normal(ln x) − ln x] = (−z/s)/x − 1/x
                let z = (libm::log(x) - loc) / scale;
                (-z / scale - 1.0) / x
            }
            Prior::Uniform { .. } => 0.0,
            Prior::Beta { a, b } => (a - 1.0) / x - (b - 1.0) / (1.0 - x),
            Prior::Gamma {
                concentration: k,
                rate: r,
            } => (k - 1.0) / x - r,
            Prior::TruncatedNormal { loc, scale, .. } => {
                // Z does not depend on x.
                normal_d_log_prob(x, loc, scale)
            }
        }
    }

    /// The support's bijection (§3.2): `x = f(u)` with `log|f'(u)|` and their `u`-derivatives.
    ///
    /// For the `exp` map (LogNormal / Gamma / one-sided TruncatedNormal), `|u|` large enough that
    /// `exp(u)` overflows yields `x = ±∞` or `0`; [`Self::log_prob`] of that `x` is then `-inf`
    /// (never a finite incorrect density). Sigmoid/interval clip `x` into the closed support.
    pub fn constrain(&self, u: f64) -> Constrained {
        match *self {
            Prior::Normal { .. } => constrain_identity(u),
            Prior::LogNormal { .. } | Prior::Gamma { .. } => constrain_exp(u),
            Prior::Uniform { lo, hi } => constrain_interval(lo, hi, u),
            Prior::Beta { .. } => constrain_sigmoid(u),
            Prior::TruncatedNormal { low, high, .. } => match (low, high) {
                (None, None) => constrain_identity(u),
                (Some(lo), None) => constrain_greater_than(lo, u),
                (None, Some(hi)) => constrain_less_than(hi, u),
                (Some(lo), Some(hi)) => constrain_interval(lo, hi, u),
            },
        }
    }

    /// `f⁻¹(x)`, for initial points.
    pub fn unconstrain(&self, x: f64) -> f64 {
        match *self {
            Prior::Normal { .. } => x,
            Prior::LogNormal { .. } | Prior::Gamma { .. } => libm::log(x),
            Prior::Uniform { lo, hi } => logit((x - lo) / (hi - lo)),
            Prior::Beta { .. } => logit(x),
            Prior::TruncatedNormal { low, high, .. } => match (low, high) {
                (None, None) => x,
                (Some(lo), None) => libm::log(x - lo),
                (None, Some(hi)) => libm::log(hi - x),
                (Some(lo), Some(hi)) => logit((x - lo) / (hi - lo)),
            },
        }
    }

    /// One draw from the prior (initialisation only).
    ///
    /// `TruncatedNormal` uses rejection sampling when the truncation mass `Z > 0.1`, and
    /// inverse-CDF via `erfc` + Newton otherwise.
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        match *self {
            Prior::Uniform { lo, hi } => {
                Uniform::new(lo, hi).expect("validated Uniform").sample(rng)
            }
            Prior::Normal { loc, scale } => Normal::new(loc, scale)
                .expect("validated Normal")
                .sample(rng),
            Prior::LogNormal { loc, scale } => LogNormal::new(loc, scale)
                .expect("validated LogNormal")
                .sample(rng),
            Prior::Beta { a, b } => BetaDist::new(a, b).expect("validated Beta").sample(rng),
            Prior::Gamma {
                concentration,
                rate,
            } => GammaDist::new(concentration, 1.0 / rate)
                .expect("validated Gamma")
                .sample(rng),
            Prior::TruncatedNormal {
                loc,
                scale,
                low,
                high,
            } => sample_truncated_normal(rng, loc, scale, low, high),
        }
    }
}

fn sample_truncated_normal<R: Rng + ?Sized>(
    rng: &mut R,
    loc: f64,
    scale: f64,
    low: Option<f64>,
    high: Option<f64>,
) -> f64 {
    if low.is_none() && high.is_none() {
        return Normal::new(loc, scale)
            .expect("validated TruncatedNormal")
            .sample(rng);
    }
    let ln_z = truncated_normal_log_z(loc, scale, low, high);
    let x = if ln_z > (0.1_f64).ln() {
        let dist = Normal::new(loc, scale).expect("validated TruncatedNormal");
        loop {
            let x = dist.sample(rng);
            let ok_lo = low.is_none_or(|lo| x >= lo);
            let ok_hi = high.is_none_or(|hi| x <= hi);
            if ok_lo && ok_hi {
                break x;
            }
        }
    } else {
        // Inverse CDF in the same stable erfc / log-Q parametrisation as `truncated_normal_log_z`.
        let a = low.map(|lo| (lo - loc) / scale);
        let b = high.map(|hi| (hi - loc) / scale);
        let t: f64 = Open01.sample(rng);
        let z = match (a, b) {
            (Some(a), None) => {
                // Q(z) = t · Q(a)
                norm_inv_sf_log(ln_norm_sf(a) + libm::log(t))
            }
            (None, Some(b)) => {
                // Φ(z) = t · Φ(b)
                norm_inv_cdf_log(ln_norm_cdf(b) + libm::log(t))
            }
            (Some(a), Some(b)) => {
                if a > 0.0 {
                    let ln_qa = ln_norm_sf(a);
                    let ln_qb = ln_norm_sf(b);
                    let ratio = libm::exp(ln_qb - ln_qa);
                    // Q(z) = (1-t) Q(a) + t Q(b)
                    let weight = (1.0 - t) + t * ratio;
                    norm_inv_sf_log(ln_qa + libm::log(weight))
                } else {
                    let ln_pb = ln_norm_cdf(b);
                    let ln_pa = ln_norm_cdf(a);
                    let ratio = libm::exp(ln_pa - ln_pb);
                    // Φ(z) = (1-t) Φ(a) + t Φ(b)
                    let weight = (1.0 - t) * ratio + t;
                    norm_inv_cdf_log(ln_pb + libm::log(weight))
                }
            }
            (None, None) => unreachable!("untruncated handled above"),
        };
        loc + scale * z
    };
    // Last guard: keep the draw inside the closed truncation interval.
    let x = match low {
        Some(lo) => x.max(lo),
        None => x,
    };
    match high {
        Some(hi) => x.min(hi),
        None => x,
    }
}

#[cfg(test)]
mod tests {
    use super::{erfcinv, norm_cdf, norm_inv_cdf};

    #[test]
    fn erfcinv_roundtrip_relative() {
        for &y in &[1e-300_f64, 1e-100, 1e-20, 1e-10, 1e-3, 0.3, 1.5] {
            let w = erfcinv(y);
            let got = libm::erfc(w);
            let rel = got / y;
            assert!(
                (rel - 1.0).abs() <= 1e-12,
                "erfc(erfcinv({y}))/y = {rel}, w={w}"
            );
        }
    }

    #[test]
    fn norm_inv_cdf_roundtrip() {
        for &p in &[
            1e-12_f64,
            1e-6,
            1e-3,
            0.1,
            0.5,
            0.9,
            1.0 - 1e-3,
            1.0 - 1e-6,
            1.0 - 1e-12,
        ] {
            let z = norm_inv_cdf(p);
            let got = norm_cdf(z);
            let rel = (got - p).abs() / p.max(1e-300);
            assert!(
                rel <= 1e-12 || (got - p).abs() <= 1e-12,
                "Φ(Φ⁻¹({p})) = {got}"
            );
        }
    }
}
