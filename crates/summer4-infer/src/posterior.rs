//! Unconstrained-space posterior log density (`docs/specs/native-nuts.md` §3.1).

use std::collections::HashMap;
use std::ops::Deref;
use std::sync::Arc;

use summer4_outputs::Problem;
use summer4_outputs::error::OutputError;
use summer4_outputs::likelihood::LogLikStatus;

use crate::error::{InferError, LogDensityError};
use crate::prior::Prior;

/// One named sample site and its prior.
#[derive(Clone, Debug)]
pub struct Site {
    /// Site name (must match a scalar free path of the `Problem` when the site is free).
    pub name: String,
    /// Prior on the constrained value.
    pub prior: Prior,
}

/// Ownership of the calibration [`Problem`]: shared or a leaked `'static` (Python `PyProblem`).
enum ProblemRef {
    Shared(Arc<Problem>),
    Static(&'static Problem),
}

impl Deref for ProblemRef {
    type Target = Problem;

    fn deref(&self) -> &Problem {
        match self {
            Self::Shared(p) => p.as_ref(),
            Self::Static(p) => p,
        }
    }
}

/// Log density in unconstrained space: priors + log|Jacobian| + log-likelihood.
///
/// Sites without a free entry of the `Problem` are prior-only (they contribute only their
/// prior and log-det terms).
pub struct Posterior {
    problem: ProblemRef,
    sites: Vec<Site>,
    /// For each site: `Some(theta_offset)` when the site is a length-1 free entry, else `None`.
    theta_index: Vec<Option<usize>>,
    n_theta: usize,
}

impl Posterior {
    /// Every free parameter of `problem` must be a scalar path `[site.name]` of some site
    /// (`InferError::UnmatchedFree` otherwise). Sites with no free parameter are prior-only.
    /// Duplicate site names are an error. The problem must be calibratable.
    pub fn new(problem: Arc<Problem>, sites: Vec<Site>) -> Result<Self, InferError> {
        Self::build(ProblemRef::Shared(problem), sites)
    }

    /// Like [`Self::new`], but borrows a leaked `'static` [`Problem`] (as held by Python's
    /// `PyProblem`) without wrapping it in an `Arc`.
    pub fn from_static(problem: &'static Problem, sites: Vec<Site>) -> Result<Self, InferError> {
        Self::build(ProblemRef::Static(problem), sites)
    }

    fn build(problem: ProblemRef, sites: Vec<Site>) -> Result<Self, InferError> {
        // Once here: `log_likelihood_and_grad` would otherwise re-check every call.
        problem
            .saved()
            .model()
            .check_calibratable()
            .map_err(|e| InferError::InvalidOptions(format!("problem is not calibratable: {e}")))?;
        if let Some(obs) = problem.observation_saved() {
            obs.model().check_calibratable().map_err(|e| {
                InferError::InvalidOptions(format!("observation path is not calibratable: {e}"))
            })?;
        }

        let mut seen: HashMap<&str, usize> = HashMap::with_capacity(sites.len());
        for (i, site) in sites.iter().enumerate() {
            if seen.insert(site.name.as_str(), i).is_some() {
                return Err(InferError::DuplicateSite(site.name.clone()));
            }
            site.prior.validate(&site.name)?;
        }

        let frees = problem.free_names();
        let n_theta = problem.n_free();
        let mut theta_index = vec![None; sites.len()];
        let mut claimed = vec![false; sites.len()];

        for (path, offset, len) in &frees {
            let parts = path.parts();
            let matched = if parts.len() == 1 && *len == 1 {
                seen.get(parts[0].as_ref()).copied()
            } else {
                None
            };
            let Some(site_i) = matched else {
                return Err(InferError::UnmatchedFree(path.to_string()));
            };
            if claimed[site_i] {
                return Err(InferError::UnmatchedFree(format!(
                    "{path} (site '{}' already claimed)",
                    sites[site_i].name
                )));
            }
            claimed[site_i] = true;
            theta_index[site_i] = Some(*offset);
        }

        Ok(Self {
            problem,
            sites,
            theta_index,
            n_theta,
        })
    }

    /// Number of sites (= unconstrained dimension).
    pub fn dim(&self) -> usize {
        self.sites.len()
    }

    /// Site names in site order.
    pub fn site_names(&self) -> Vec<&str> {
        self.sites.iter().map(|s| s.name.as_str()).collect()
    }

    /// The sites (name + prior) in order.
    pub fn sites(&self) -> &[Site] {
        &self.sites
    }

    /// Value and gradient wrt unconstrained `u`.
    ///
    /// `Err(LogDensityError::Recoverable)` on a failed solve, a non-finite value or gradient,
    /// a prior `log_prob` of `-inf`, or an `OutputError::Model` from the likelihood path.
    /// The gradient buffer is then unspecified.
    pub fn log_density_and_grad(
        &self,
        u: &[f64],
        grad: &mut [f64],
    ) -> Result<f64, LogDensityError> {
        if u.len() != self.sites.len() || grad.len() != self.sites.len() {
            return Err(LogDensityError::Unrecoverable(format!(
                "expected dim {}, got u={}, grad={}",
                self.sites.len(),
                u.len(),
                grad.len()
            )));
        }

        let mut theta = vec![0.0; self.n_theta];
        let mut logp = 0.0;
        // Per-site: (d log_prob / dx, dx/du, dlog_det/du) for the chain rule of §3.1.
        let mut dlogp_dx = vec![0.0; self.sites.len()];
        let mut dx_du = vec![0.0; self.sites.len()];
        let mut dlog_det_du = vec![0.0; self.sites.len()];

        for (i, site) in self.sites.iter().enumerate() {
            let c = site.prior.constrain(u[i]);
            let lp = site.prior.log_prob(c.x);
            if !lp.is_finite() {
                return Err(LogDensityError::Recoverable(format!(
                    "prior log_prob at site '{}' is not finite",
                    site.name
                )));
            }
            logp += lp + c.log_det;
            dlogp_dx[i] = site.prior.d_log_prob(c.x);
            dx_du[i] = c.dx_du;
            dlog_det_du[i] = c.dlog_det_du;
            if let Some(off) = self.theta_index[i] {
                theta[off] = c.x;
            }
        }

        let (ll, ll_grad, status) = match self.problem.log_likelihood_and_grad(&theta) {
            Ok(v) => v,
            // Solver / tape / prepare failures at extreme parameters: recoverable divergence.
            Err(OutputError::Model(msg)) => {
                return Err(LogDensityError::Recoverable(msg));
            }
            // Dimension mismatch (Value), Key, Type, …: stop the chain.
            Err(e) => {
                return Err(LogDensityError::Unrecoverable(e.to_string()));
            }
        };
        debug_assert_eq!(
            ll_grad.len(),
            self.n_theta,
            "ll_grad len {} != n_theta {}",
            ll_grad.len(),
            self.n_theta
        );

        if status != LogLikStatus::Ok {
            return Err(LogDensityError::Recoverable(format!(
                "log-likelihood status {status:?}"
            )));
        }
        if !ll.is_finite() || ll_grad.iter().any(|g| !g.is_finite()) {
            return Err(LogDensityError::Recoverable(
                "non-finite log-likelihood value or gradient".into(),
            ));
        }

        logp += ll;

        for i in 0..self.sites.len() {
            let dll_dtheta = self.theta_index[i].map(|off| ll_grad[off]).unwrap_or(0.0);
            // §3.1: (d log_prob/dx + dloglik/dtheta) * dx/du + dlog|f'|/du.
            // dx_du is already 0 where the sigmoid/interval clip saturates.
            let g = (dlogp_dx[i] + dll_dtheta) * dx_du[i] + dlog_det_du[i];
            if !g.is_finite() {
                return Err(LogDensityError::Recoverable(
                    "non-finite unconstrained gradient".into(),
                ));
            }
            grad[i] = g;
        }

        if !logp.is_finite() {
            return Err(LogDensityError::Recoverable(
                "non-finite unconstrained log density".into(),
            ));
        }
        Ok(logp)
    }

    /// Constrain each site: `x_i = f_i(u_i)`.
    pub fn constrain(&self, u: &[f64]) -> Vec<f64> {
        assert_eq!(u.len(), self.sites.len());
        self.sites
            .iter()
            .zip(u)
            .map(|(s, &ui)| s.prior.constrain(ui).x)
            .collect()
    }

    /// Unconstrain each site: `u_i = f_i^{-1}(x_i)`.
    pub fn unconstrain(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.sites.len());
        self.sites
            .iter()
            .zip(x)
            .map(|(s, &xi)| s.prior.unconstrain(xi))
            .collect()
    }
}
