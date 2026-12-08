//! Errors of the native NUTS / prior API (`docs/specs/native-nuts.md` section 2).

use std::fmt;

use nuts_rs::LogpError;

/// Errors from prior validation, posterior construction, initialisation, or sampling.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum InferError {
    /// A prior failed its parameter checks.
    #[error("invalid prior at site '{site}': {reason}")]
    InvalidPrior {
        /// Sample-site name.
        site: String,
        /// Why the parameters are invalid.
        reason: String,
    },
    /// A free parameter of the `Problem` did not match any site.
    #[error("unmatched free parameter path: {0}")]
    UnmatchedFree(String),
    /// Two sites share the same name.
    #[error("duplicate site name: {0}")]
    DuplicateSite(String),
    /// No finite starting point after the init retry budget.
    #[error("failed to initialise chain {chain}: {reason}")]
    Init {
        /// Chain index.
        chain: usize,
        /// Why initialisation failed.
        reason: String,
    },
    /// An unrecoverable error from nuts-rs on one chain.
    #[error("sampler error on chain {chain}: {message}")]
    Sampler {
        /// Chain index.
        chain: usize,
        /// Upstream message.
        message: String,
    },
    /// Invalid sampler options.
    #[error("invalid options: {0}")]
    InvalidOptions(String),
}

/// Error from [`crate::posterior::Posterior::log_density_and_grad`].
///
/// Implements nuts-rs [`LogpError`]: [`Self::Recoverable`] is treated as a divergence;
/// [`Self::Unrecoverable`] stops the chain.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum LogDensityError {
    /// A failed solve, a non-finite value or gradient, or a prior log-prob of `-inf`.
    Recoverable(String),
    /// A structural failure (wrong dimension, `Problem` error, …).
    Unrecoverable(String),
}

impl fmt::Display for LogDensityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Recoverable(msg) => write!(f, "recoverable log-density error: {msg}"),
            Self::Unrecoverable(msg) => write!(f, "unrecoverable log-density error: {msg}"),
        }
    }
}

impl std::error::Error for LogDensityError {}

impl LogpError for LogDensityError {
    fn is_recoverable(&self) -> bool {
        matches!(self, Self::Recoverable(_))
    }
}
