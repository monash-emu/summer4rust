//! Errors of the native NUTS / prior API (`docs/specs/native-nuts.md` section 2).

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
