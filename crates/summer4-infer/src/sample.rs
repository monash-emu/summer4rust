//! NUTS driver over [`crate::posterior::Posterior`] (`docs/specs/native-nuts.md` §3.3).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use nuts_rs::rand::SeedableRng;
use nuts_rs::rand::rngs::SmallRng;
use nuts_rs::{
    Chain, CpuLogpFunc, CpuMath, CpuMathError, DiagNutsSettings, HasDims, LowRankNutsSettings,
    Settings, Storable, Value,
};
use rand::Rng;
use rand_distr::{Distribution, Uniform};

use crate::error::{InferError, LogDensityError};
use crate::posterior::Posterior;

/// Sampler options (numpyro-aligned names where noted).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct NutsOptions {
    /// Warmup / tuning draws. Default 1000.
    pub num_warmup: u64,
    /// Post-warmup draws. Default 1000.
    pub num_samples: u64,
    /// Number of chains (one OS thread each). Default 4.
    pub num_chains: usize,
    /// Max NUTS tree depth (`leapfrog steps < 2^max_tree_depth`). Default 10.
    pub max_tree_depth: u64,
    /// Min NUTS tree depth (nuts-rs `mindepth`): no early stop before this depth. Must be
    /// <= `max_tree_depth`. Default 0.
    pub min_tree_depth: u64,
    /// Target acceptance probability. Default 0.8.
    pub target_accept: f64,
    /// Mass-matrix adaptation. Default [`Mass::LowRank`].
    pub mass: Mass,
    /// Initialisation strategy. Default [`Init::PriorMedian`] with 15 draws.
    pub init: Init,
    /// Base RNG seed. Default 0.
    pub seed: u64,
    /// Regularisation of the low-rank mass-matrix estimate (nuts-rs `gamma`).
    /// Used only for [`Mass::LowRank`]. Must be finite and > 0. Default 1e-5.
    pub low_rank_gamma: f64,
    /// Eigenvalue cutoff of the low-rank mass matrix (nuts-rs `eigval_cutoff`): only
    /// eigen-directions with eigenvalue above the cutoff or below its reciprocal get
    /// a low-rank correction, so a cutoff near 1 approaches a dense mass. Used only
    /// for [`Mass::LowRank`]. Must be finite and >= 1. Default 2.0.
    pub low_rank_eigval_cutoff: f64,
}

impl Default for NutsOptions {
    fn default() -> Self {
        Self {
            num_warmup: 1000,
            num_samples: 1000,
            num_chains: 4,
            max_tree_depth: 10,
            min_tree_depth: 0,
            target_accept: 0.8,
            mass: Mass::LowRank,
            init: Init::PriorMedian { num_samples: 15 },
            seed: 0,
            low_rank_gamma: 1e-5,
            low_rank_eigval_cutoff: 2.0,
        }
    }
}

/// Mass-matrix adaptation kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Mass {
    /// Diagonal mass.
    Diag,
    /// Low-rank (dense-like) mass.
    LowRank,
}

/// Starting-point strategy.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Init {
    /// Per site, median of `num_samples` prior draws, then unconstrain (numpyro `init_to_median`).
    PriorMedian {
        /// Number of prior draws per site (odd → middle; even → mean of the middle two).
        num_samples: usize,
    },
    /// `u_i ~ Uniform(-radius, radius)` (numpyro `init_to_uniform`).
    UniformUnconstrained {
        /// Half-width of the uniform box.
        radius: f64,
    },
}

/// Draws in constrained space (post-warmup only) plus per-draw stats.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Samples {
    /// Site names in draw order.
    pub names: Vec<String>,
    /// Number of chains.
    pub num_chains: usize,
    /// Number of post-warmup draws per chain.
    pub num_samples: usize,
    /// Constrained draws, layout `[chain][draw][site]`.
    pub draws: Vec<f64>,
    /// Post-warmup draw stats, layout `[chain][draw]`.
    pub stats: DrawStats,
    /// Warmup draw stats, layout `[chain][warmup draw]`.
    pub warmup_stats: DrawStats,
    /// Wall time of the whole `sample` call (seconds).
    pub wall_seconds: f64,
    /// Gradient evaluations per chain (warmup + sampling).
    ///
    /// Summed from `Progress::num_gradients`, which nuts-rs 0.19.1 reports **per draw**
    /// (`last_num_gradients` for that trajectory), not cumulatively.
    pub gradient_evals: Vec<u64>,
}

/// Per-draw NUTS diagnostics, laid out `[chain][draw]`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DrawStats {
    /// Whether the draw diverged.
    pub diverging: Vec<bool>,
    /// Tree depth from nuts-rs `NutsStats::depth` (via `expanded_draw`).
    pub tree_depth: Vec<u64>,
    /// Leapfrog steps in the trajectory.
    pub num_steps: Vec<u64>,
    /// Step size after the draw.
    pub step_size: Vec<f64>,
    /// Unconstrained log density at the accepted point (`PointStats::logp`).
    pub log_density: Vec<f64>,
}

impl DrawStats {
    fn with_capacity(n: usize) -> Self {
        Self {
            diverging: Vec::with_capacity(n),
            tree_depth: Vec::with_capacity(n),
            num_steps: Vec::with_capacity(n),
            step_size: Vec::with_capacity(n),
            log_density: Vec::with_capacity(n),
        }
    }

    fn push(
        &mut self,
        diverging: bool,
        tree_depth: u64,
        num_steps: u64,
        step_size: f64,
        log_density: f64,
    ) {
        self.diverging.push(diverging);
        self.tree_depth.push(tree_depth);
        self.num_steps.push(num_steps);
        self.step_size.push(step_size);
        self.log_density.push(log_density);
    }

    fn append(&mut self, other: &Self) {
        self.diverging.extend_from_slice(&other.diverging);
        self.tree_depth.extend_from_slice(&other.tree_depth);
        self.num_steps.extend_from_slice(&other.num_steps);
        self.step_size.extend_from_slice(&other.step_size);
        self.log_density.extend_from_slice(&other.log_density);
    }
}

/// nuts-rs logp wrapper around a shared [`Posterior`].
struct LogpFn {
    post: Arc<Posterior>,
}

impl HasDims for LogpFn {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        HashMap::from([(
            "unconstrained_parameter".to_string(),
            self.post.dim() as u64,
        )])
    }
}

impl CpuLogpFunc for LogpFn {
    type LogpError = LogDensityError;
    type FlowParameters = ();
    type ExpandedVector = Vec<f64>;

    fn dim(&self) -> usize {
        self.post.dim()
    }

    fn logp(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<f64, Self::LogpError> {
        self.post.log_density_and_grad(position, gradient)
    }

    fn expand_vector<R: Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        position: &[f64],
    ) -> Result<Self::ExpandedVector, CpuMathError> {
        Ok(self.post.constrain(position))
    }
}

/// Splitmix64-style mixer so `(seed, chain, stream)` triples are distinct and
/// distinct `(seed, chain)` pairs cannot collide across stream ids.
fn stream_seed(seed: u64, chain: usize, stream: u64) -> u64 {
    let mut z = seed
        .wrapping_add(0x9E3779B97F4A7C15)
        .wrapping_add((chain as u64).wrapping_mul(0xBF58476D1CE4E5B9))
        .wrapping_add(stream.wrapping_mul(0x94D049BB133111EB));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

const STREAM_INIT: u64 = 1;
const STREAM_SAMPLER: u64 = 2;

fn validate_options(opts: &NutsOptions, dim: usize) -> Result<(), InferError> {
    if dim == 0 {
        return Err(InferError::InvalidOptions(
            "posterior dimension must be > 0".into(),
        ));
    }
    if opts.num_samples == 0 {
        return Err(InferError::InvalidOptions("num_samples must be > 0".into()));
    }
    if opts.num_chains == 0 {
        return Err(InferError::InvalidOptions("num_chains must be > 0".into()));
    }
    if opts.max_tree_depth == 0 {
        return Err(InferError::InvalidOptions(
            "max_tree_depth must be > 0".into(),
        ));
    }
    if opts.min_tree_depth > opts.max_tree_depth {
        return Err(InferError::InvalidOptions(
            "min_tree_depth must be <= max_tree_depth".into(),
        ));
    }
    if !(opts.target_accept > 0.0 && opts.target_accept < 1.0) {
        return Err(InferError::InvalidOptions(
            "target_accept must be in (0, 1)".into(),
        ));
    }
    if !(opts.low_rank_gamma > 0.0 && opts.low_rank_gamma.is_finite()) {
        return Err(InferError::InvalidOptions(
            "low_rank_gamma must be finite and > 0".into(),
        ));
    }
    if !(opts.low_rank_eigval_cutoff >= 1.0 && opts.low_rank_eigval_cutoff.is_finite()) {
        return Err(InferError::InvalidOptions(
            "low_rank_eigval_cutoff must be finite and >= 1".into(),
        ));
    }
    match opts.init {
        Init::PriorMedian { num_samples: 0 } => {
            return Err(InferError::InvalidOptions(
                "Init::PriorMedian num_samples must be > 0".into(),
            ));
        }
        Init::UniformUnconstrained { radius } if !(radius > 0.0 && radius.is_finite()) => {
            return Err(InferError::InvalidOptions(
                "Init::UniformUnconstrained radius must be finite and > 0".into(),
            ));
        }
        _ => {}
    }
    Ok(())
}

/// Pull the constrained `Vec<f64>` out of nuts-rs's private `ExpandedVectorWrapper`
/// via [`Storable::get_all`] (the wrapper field is not publicly accessible).
fn expanded_constrained(
    expanded: &mut impl Storable<CpuMath<LogpFn>>,
    math: &CpuMath<LogpFn>,
) -> Option<Vec<f64>> {
    for (name, val) in expanded.get_all(math) {
        if name == "value"
            && let Some(Value::F64(v)) = val
        {
            return Some(v);
        }
    }
    None
}

/// Draw an initial unconstrained point. Retries up to 100 times when the log density is not
/// finite, when the gradient is non-finite, or when any gradient component is exactly zero
/// (nuts-rs 0.19.1 `array_all_finite_and_nonzero` requires **every** element finite and `!= 0`).
fn initial_position(
    post: &Posterior,
    init: Init,
    chain: usize,
    rng: &mut SmallRng,
) -> Result<Vec<f64>, InferError> {
    let dim = post.dim();
    let mut grad = vec![0.0; dim];
    let mut last_reason =
        String::from("no finite starting point with every gradient component nonzero");
    for _ in 0..100 {
        let u = match init {
            Init::PriorMedian { num_samples } => {
                let mut x = Vec::with_capacity(dim);
                for site in post.sites() {
                    let mut draws: Vec<f64> =
                        (0..num_samples).map(|_| site.prior.sample(rng)).collect();
                    draws.sort_by(|a, b| a.total_cmp(b));
                    let med = if num_samples % 2 == 1 {
                        draws[num_samples / 2]
                    } else {
                        // jnp.median: mean of the two middle values when n is even.
                        0.5 * (draws[num_samples / 2 - 1] + draws[num_samples / 2])
                    };
                    x.push(site.prior.unconstrain(med));
                }
                x
            }
            Init::UniformUnconstrained { radius } => {
                let dist = Uniform::new(-radius, radius).map_err(|e| InferError::Init {
                    chain,
                    reason: e.to_string(),
                })?;
                (0..dim).map(|_| dist.sample(rng)).collect()
            }
        };

        match post.log_density_and_grad(&u, &mut grad) {
            // Match nuts-rs: every element finite AND nonzero (not merely "not all zero").
            Ok(lp) if lp.is_finite() && grad.iter().all(|g| g.is_finite() && *g != 0.0) => {
                return Ok(u);
            }
            Ok(lp) if !lp.is_finite() => {
                last_reason = "log density not finite".into();
            }
            Ok(_) => {
                last_reason =
                    "gradient has a non-finite or zero component (nuts-rs requires all nonzero)"
                        .into();
            }
            Err(LogDensityError::Recoverable(msg)) => {
                last_reason = msg;
            }
            Err(LogDensityError::Unrecoverable(msg)) => {
                return Err(InferError::Init { chain, reason: msg });
            }
        }
    }
    Err(InferError::Init {
        chain,
        reason: format!(
            "no finite starting point with every gradient component nonzero after 100 tries; last: {last_reason}"
        ),
    })
}

struct ChainOut {
    draws: Vec<f64>,
    stats: DrawStats,
    warmup_stats: DrawStats,
    gradient_evals: u64,
}

/// Drive one concrete nuts-rs chain. Written as a macro so `expanded_draw`'s
/// `NutsStats::{depth, point.logp}` fields are visible (they are not accessible
/// through the generic `Settings::Chain::Stats` associated type).
macro_rules! run_concrete_chain {
    ($settings:expr, $post:expr, $opts:expr, $chain:expr, $abort:expr) => {{
        let post: Arc<Posterior> = $post;
        let opts: &NutsOptions = $opts;
        let chain: usize = $chain;
        let abort: &AtomicBool = $abort;
        let dim = post.dim();
        let mut init_rng = SmallRng::seed_from_u64(stream_seed(opts.seed, chain, STREAM_INIT));
        let mut sampler_rng =
            SmallRng::seed_from_u64(stream_seed(opts.seed, chain, STREAM_SAMPLER));

        let fail = |e: InferError| {
            abort.store(true, Ordering::Relaxed);
            e
        };

        let init_u = initial_position(&post, opts.init, chain, &mut init_rng).map_err(fail)?;

        let logp = LogpFn {
            post: Arc::clone(&post),
        };
        let math = CpuMath::new(logp);
        let mut nuts = $settings
            .new_chain(chain as u64, math, &mut sampler_rng)
            .map_err(|e| fail(InferError::InvalidOptions(e.to_string())))?;

        nuts.set_position(&init_u).map_err(|e| {
            fail(InferError::Init {
                chain,
                reason: e.to_string(),
            })
        })?;

        let total = opts.num_warmup + opts.num_samples;
        let mut draws = Vec::with_capacity(opts.num_samples as usize * dim);
        let mut warmup_stats = DrawStats::with_capacity(opts.num_warmup as usize);
        let mut stats = DrawStats::with_capacity(opts.num_samples as usize);
        let mut gradient_evals = 0_u64;

        for i in 0..total {
            if abort.load(Ordering::Relaxed) {
                return Err(InferError::Sampler {
                    chain,
                    message: "aborted: another chain failed".into(),
                });
            }
            let (position, mut expanded, nuts_stats, progress) =
                nuts.expanded_draw().map_err(|e| {
                    fail(InferError::Sampler {
                        chain,
                        message: e.to_string(),
                    })
                })?;
            // Progress::num_gradients is per-draw in nuts-rs 0.19.1.
            gradient_evals += progress.num_gradients;
            let depth = nuts_stats.depth;
            let log_density = nuts_stats.point.logp;
            if i < opts.num_warmup {
                warmup_stats.push(
                    progress.diverging,
                    depth,
                    progress.num_steps,
                    progress.step_size,
                    log_density,
                );
            } else {
                // ExpandedVectorWrapper's field is private; extract via Storable::get_all.
                let x = expanded_constrained(&mut expanded, &*nuts.math())
                    .unwrap_or_else(|| post.constrain(&position));
                draws.extend_from_slice(&x);
                stats.push(
                    progress.diverging,
                    depth,
                    progress.num_steps,
                    progress.step_size,
                    log_density,
                );
            }
        }

        Ok(ChainOut {
            draws,
            stats,
            warmup_stats,
            gradient_evals,
        })
    }};
}

fn run_one_chain(
    post: Arc<Posterior>,
    opts: &NutsOptions,
    chain: usize,
    abort: &AtomicBool,
) -> Result<ChainOut, InferError> {
    match opts.mass {
        Mass::Diag => {
            let mut settings = DiagNutsSettings {
                num_tune: opts.num_warmup,
                num_draws: opts.num_samples,
                maxdepth: opts.max_tree_depth,
                mindepth: opts.min_tree_depth,
                seed: opts.seed,
                num_chains: opts.num_chains,
                ..Default::default()
            };
            settings.adapt_options.step_size_settings.target_accept = opts.target_accept;
            run_concrete_chain!(settings, post, opts, chain, abort)
        }
        Mass::LowRank => {
            let mut settings = LowRankNutsSettings {
                num_tune: opts.num_warmup,
                num_draws: opts.num_samples,
                maxdepth: opts.max_tree_depth,
                mindepth: opts.min_tree_depth,
                seed: opts.seed,
                num_chains: opts.num_chains,
                ..Default::default()
            };
            settings.adapt_options.step_size_settings.target_accept = opts.target_accept;
            settings.adapt_options.mass_matrix_options.gamma = opts.low_rank_gamma;
            settings.adapt_options.mass_matrix_options.eigval_cutoff = opts.low_rank_eigval_cutoff;
            run_concrete_chain!(settings, post, opts, chain, abort)
        }
    }
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "chain thread panicked".into()
    }
}

fn is_abort_error(e: &InferError) -> bool {
    matches!(
        e,
        InferError::Sampler {
            message,
            ..
        } if message.starts_with("aborted:")
    )
}

/// Sample the posterior with NUTS: one scoped OS thread per chain (D-nuts-3).
pub fn sample(posterior: &Arc<Posterior>, opts: &NutsOptions) -> Result<Samples, InferError> {
    validate_options(opts, posterior.dim())?;
    let names: Vec<String> = posterior
        .site_names()
        .into_iter()
        .map(str::to_string)
        .collect();
    let dim = posterior.dim();
    let n_chains = opts.num_chains;
    let n_samples = opts.num_samples as usize;
    let n_warmup = opts.num_warmup as usize;

    let t0 = Instant::now();
    let abort = Arc::new(AtomicBool::new(false));
    let results: Vec<Result<ChainOut, InferError>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..n_chains)
            .map(|chain| {
                let post = Arc::clone(posterior);
                let opts = opts.clone();
                let abort = Arc::clone(&abort);
                scope.spawn(move || run_one_chain(post, &opts, chain, &abort))
            })
            .collect();
        handles
            .into_iter()
            .enumerate()
            .map(|(chain, h)| {
                h.join().unwrap_or_else(|payload| {
                    abort.store(true, Ordering::Relaxed);
                    Err(InferError::Sampler {
                        chain,
                        message: panic_message(payload),
                    })
                })
            })
            .collect()
    });
    let wall_seconds = t0.elapsed().as_secs_f64();

    let mut chain_outs = Vec::with_capacity(n_chains);
    let mut failures: Vec<InferError> = Vec::new();
    for r in results {
        match r {
            Ok(out) => chain_outs.push(out),
            Err(e) => failures.push(e),
        }
    }
    if !failures.is_empty() {
        // Prefer real failures over cooperative abort notices; report all of them.
        let real: Vec<_> = failures
            .iter()
            .filter(|e| !is_abort_error(e))
            .cloned()
            .collect();
        let report = if real.is_empty() { failures } else { real };
        if report.len() == 1 {
            return Err(report.into_iter().next().unwrap());
        }
        let first_chain = match &report[0] {
            InferError::Sampler { chain, .. } | InferError::Init { chain, .. } => *chain,
            _ => 0,
        };
        let message = report
            .iter()
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(InferError::Sampler {
            chain: first_chain,
            message,
        });
    }

    let mut draws = Vec::with_capacity(n_chains * n_samples * dim);
    let mut stats = DrawStats::with_capacity(n_chains * n_samples);
    let mut warmup_stats = DrawStats::with_capacity(n_chains * n_warmup);
    let mut gradient_evals = Vec::with_capacity(n_chains);

    for out in chain_outs {
        draws.extend_from_slice(&out.draws);
        stats.append(&out.stats);
        warmup_stats.append(&out.warmup_stats);
        gradient_evals.push(out.gradient_evals);
    }

    Ok(Samples {
        names,
        num_chains: n_chains,
        num_samples: n_samples,
        draws,
        stats,
        warmup_stats,
        wall_seconds,
        gradient_evals,
    })
}
