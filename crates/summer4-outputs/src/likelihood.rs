//! Observation likelihood kernels (spec card O2, section 5): per-observation log densities of
//! Normal, Poisson and NegativeBinomial2 (numpyro 0.18, `validate_args=False`), their partials
//! with respect to the prediction and the scale, mean/sum aggregation and the failure rule.

use std::f64::consts::PI;

use summer4_expr::{Expr, Run};
use summer4_solve::Status;

use crate::error::{OutputError, Result};
use crate::special::{betaln, betaln_grad, lgamma};

/// The value reported when a solve fails or the log density is not finite (summer4 `model.py`).
pub const FAILURE_LOGLIK: f64 = -1.0e30;

/// How per-observation log densities collapse into a scalar (`likelihoods.py:84`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Aggregate {
    /// Arithmetic mean (the default).
    #[default]
    Mean,
    /// Sum.
    Sum,
}

/// A likelihood scale: a constant or a closed (parameter-only) expression.
#[derive(Clone)]
pub enum Scale {
    /// A fixed number.
    Fixed(f64),
    /// A parameter-only expression, resolved by the caller (a prior's scale is `param(name)`).
    Expr(Expr<Run>),
}

impl std::fmt::Debug for Scale {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Scale::Fixed(v) => write!(f, "Fixed({v})"),
            Scale::Expr(_) => write!(f, "Expr(..)"),
        }
    }
}

/// An observation likelihood.
#[derive(Clone, Debug)]
pub enum Likelihood {
    /// `Normal(pred, sd)`.
    Normal {
        /// Standard deviation.
        sd: Scale,
        /// Aggregation over observations.
        aggregate: Aggregate,
    },
    /// `Poisson(pred)`.
    Poisson {
        /// Aggregation over observations.
        aggregate: Aggregate,
    },
    /// `NegativeBinomial2(mean = pred, concentration = dispersion)`.
    NegativeBinomial {
        /// Concentration (summer4's `dispersion`).
        dispersion: Scale,
        /// Aggregation over observations.
        aggregate: Aggregate,
    },
}

/// How a log-likelihood evaluation ended (spec section 8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogLikStatus {
    /// A finite value from a successful solve.
    Ok,
    /// The solve did not succeed; the value is [`FAILURE_LOGLIK`].
    SolverFailed(Status),
    /// The log density was not finite; the value is [`FAILURE_LOGLIK`].
    NonFinite,
}

/// Apply summer4's failure rule to a total log-likelihood and its partials.
///
/// `solver` is the solve status (`None` when there was no solve). When the solve failed, or the
/// value is not finite, the value becomes [`FAILURE_LOGLIK`] and every entry of `grads` is set to
/// exactly zero (no NaN), and the status says why.
pub fn apply_failure_rule(
    ll: f64,
    solver: Option<Status>,
    grads: &mut [&mut [f64]],
) -> (f64, LogLikStatus) {
    let status = match solver {
        Some(s) if s != Status::Success => LogLikStatus::SolverFailed(s),
        _ if !ll.is_finite() => LogLikStatus::NonFinite,
        _ => return (ll, LogLikStatus::Ok),
    };
    for g in grads.iter_mut() {
        g.fill(0.0);
    }
    (FAILURE_LOGLIK, status)
}

/// `(ℓ, ∂ℓ/∂μ, ∂ℓ/∂sd)` of `Normal(μ, sd).log_prob(y)`.
pub fn normal_kernel(y: f64, mu: f64, sd: f64) -> (f64, f64, f64) {
    let z = (y - mu) / sd;
    let sqrt_2pi = (2.0 * PI).sqrt();
    (
        -0.5 * z * z - (sqrt_2pi * sd).ln(),
        z / sd,
        z * z / sd - 1.0 / sd,
    )
}

/// `(ℓ, ∂ℓ/∂μ)` of `Poisson(μ).log_prob(y)`.
pub fn poisson_kernel(y: f64, mu: f64) -> (f64, f64) {
    (mu.ln() * y - lgamma(y + 1.0) - mu, y / mu - 1.0)
}

/// `(ℓ, ∂ℓ/∂μ, ∂ℓ/∂c)` of `NegativeBinomial2(μ, c).log_prob(y)`
/// (`r = c/μ`, `q = c + y`, `ℓ = −betaln(c, y+1) − ln q + c ln r − q ln1p(r)`).
pub fn negbin_kernel(y: f64, mu: f64, c: f64) -> (f64, f64, f64) {
    let r = c / mu;
    let q = c + y;
    let ll = -betaln(c, y + 1.0) - q.ln() + c * r.ln() - q * r.ln_1p();
    let dmu = (q * r / (1.0 + r) - c) / mu;
    let (dbeta_c, _) = betaln_grad(c, y + 1.0);
    let dc = -dbeta_c - 1.0 / q + r.ln() + 1.0 - r.ln_1p() - q / ((1.0 + r) * mu);
    (ll, dmu, dc)
}

impl Likelihood {
    /// `Normal` with `sd = (tol_pct/100)·mean(|data|)/1.96` (`likelihoods.py:103-123`).
    pub fn normal_from_tolerance(data: &[f64], tol_pct: f64, aggregate: Aggregate) -> Result<Self> {
        if data.is_empty() {
            return Err(OutputError::Value(
                "Normal.from_tolerance requires non-empty data.".into(),
            ));
        }
        let mean = data.iter().map(|v| v.abs()).sum::<f64>() / data.len() as f64;
        if mean == 0.0 {
            return Err(OutputError::Value(
                "Normal.from_tolerance: mean absolute value is zero.".into(),
            ));
        }
        Ok(Likelihood::Normal {
            sd: Scale::Fixed((tol_pct / 100.0) * mean / 1.96),
            aggregate,
        })
    }

    /// The aggregation of this likelihood.
    pub fn aggregate(&self) -> Aggregate {
        match self {
            Likelihood::Normal { aggregate, .. }
            | Likelihood::Poisson { aggregate }
            | Likelihood::NegativeBinomial { aggregate, .. } => *aggregate,
        }
    }

    /// The scale specification, if the likelihood has one.
    pub fn scale(&self) -> Option<&Scale> {
        match self {
            Likelihood::Normal { sd, .. } => Some(sd),
            Likelihood::NegativeBinomial { dispersion, .. } => Some(dispersion),
            Likelihood::Poisson { .. } => None,
        }
    }

    /// Aggregated log density of one target and its partials.
    ///
    /// `scale` is the resolved scale (ignored by Poisson). `pred_bar[i]` is **set** to the partial
    /// of the aggregate with respect to `pred[i]` (already divided by `n` for `Mean`). Returns
    /// `(ll, ∂ll/∂scale)`; the scale partial is 0 for Poisson. Observations are summed in
    /// ascending order. `obs`, `pred`, `pred_bar` must have equal length (panics otherwise).
    pub fn log_prob(
        &self,
        obs: &[f64],
        pred: &[f64],
        scale: f64,
        pred_bar: &mut [f64],
    ) -> (f64, f64) {
        assert!(
            obs.len() == pred.len() && pred.len() == pred_bar.len(),
            "length mismatch"
        );
        let n = obs.len();
        let w = match self.aggregate() {
            Aggregate::Sum => 1.0,
            Aggregate::Mean => 1.0 / n as f64,
        };
        let (mut ll, mut ds) = (0.0, 0.0);
        for i in 0..n {
            let (l, dm, dsc) = match self {
                Likelihood::Normal { .. } => normal_kernel(obs[i], pred[i], scale),
                Likelihood::Poisson { .. } => {
                    let (l, dm) = poisson_kernel(obs[i], pred[i]);
                    (l, dm, 0.0)
                }
                Likelihood::NegativeBinomial { .. } => negbin_kernel(obs[i], pred[i], scale),
            };
            ll += l;
            ds += dsc;
            pred_bar[i] = dm * w;
        }
        match self.aggregate() {
            Aggregate::Mean => (ll / n as f64, ds * w),
            Aggregate::Sum => (ll, ds),
        }
    }
}
