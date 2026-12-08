//! Card N0: `Problem: Send + Sync`, and a 5-d standard-normal NUTS smoke (diag and low-rank).

use std::collections::HashMap;
use std::error::Error;
use std::fmt;

use summer4_infer::nuts_rs::rand::{Rng, SeedableRng, rngs::SmallRng};
use summer4_infer::nuts_rs::{
    Chain, CpuLogpFunc, CpuMath, CpuMathError, DiagNutsSettings, HasDims, LogpError,
    LowRankNutsSettings, Settings,
};
use summer4_outputs::Problem;

fn _assert_send_sync<T: Send + Sync>() {}

#[test]
fn problem_is_send_sync() {
    // Needed for Arc<Problem> shared across chain threads (spec section 3.3).
    _assert_send_sync::<Problem>();
}

#[derive(Debug)]
struct ToyLogpError;

impl fmt::Display for ToyLogpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("toy logp error")
    }
}

impl Error for ToyLogpError {}

impl LogpError for ToyLogpError {
    fn is_recoverable(&self) -> bool {
        false
    }
}

/// Unnormalized log density of a `dim`-dimensional standard normal: −½ Σ xᵢ².
#[derive(Clone, Debug)]
struct StdNormal {
    dim: usize,
}

impl HasDims for StdNormal {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        HashMap::from([("unconstrained_parameter".to_string(), self.dim as u64)])
    }
}

impl CpuLogpFunc for StdNormal {
    type LogpError = ToyLogpError;
    type FlowParameters = ();
    type ExpandedVector = Vec<f64>;

    fn dim(&self) -> usize {
        self.dim
    }

    fn logp(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<f64, Self::LogpError> {
        let mut logp = 0.0;
        for (x, g) in position.iter().zip(gradient.iter_mut()) {
            logp -= 0.5 * x * x;
            *g = -x;
        }
        Ok(logp)
    }

    fn expand_vector<R: Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        position: &[f64],
    ) -> Result<Self::ExpandedVector, CpuMathError> {
        Ok(position.to_vec())
    }
}

const DIM: usize = 5;
const NUM_TUNE: u64 = 1000;
const NUM_DRAWS: u64 = 1000;

struct ChainResult {
    draws: Vec<Box<[f64]>>,
    divergences_after_warmup: u64,
    final_step_size: f64,
}

fn run_chain<S: Settings>(settings: S, seed: u64) -> ChainResult {
    let logp = StdNormal { dim: DIM };
    let math = CpuMath::new(logp);
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut chain = settings
        .new_chain(0, math, &mut rng)
        .expect("new_chain settings");
    // nuts-rs rejects an all-zero transformed gradient (`array_all_finite_and_nonzero`);
    // a standard normal at the origin has grad = 0, so start slightly off zero.
    chain.set_position(&[0.1; DIM]).expect("set_position");
    let total = NUM_TUNE + NUM_DRAWS;
    let mut draws = Vec::with_capacity(NUM_DRAWS as usize);
    let mut divergences_after_warmup = 0_u64;
    let mut final_step_size = 0.0;
    for i in 0..total {
        let (draw, progress) = chain.draw().expect("draw");
        if i >= NUM_TUNE {
            draws.push(draw);
            if progress.diverging {
                divergences_after_warmup += 1;
            }
            final_step_size = progress.step_size;
        }
    }
    ChainResult {
        draws,
        divergences_after_warmup,
        final_step_size,
    }
}

/// Mean within 4 MCSE of 0 and sample variance within 15% of 1, per component.
///
/// MCSE uses `sd / sqrt(n)` with `n = draw_count / 4` as a conservative ESS (N0).
fn assert_standard_normal(draws: &[Box<[f64]>], label: &str) {
    let n_draws = draws.len();
    assert_eq!(n_draws, NUM_DRAWS as usize);
    let n_ess = (n_draws / 4) as f64;
    assert!(n_ess > 0.0);

    for d in 0..DIM {
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for draw in draws {
            let x = draw[d];
            sum += x;
            sum_sq += x * x;
        }
        let mean = sum / n_draws as f64;
        let var = sum_sq / n_draws as f64 - mean * mean;
        let sd = var.sqrt();
        let mcse = sd / n_ess.sqrt();
        assert!(
            mean.abs() <= 4.0 * mcse,
            "{label} dim {d}: mean {mean} outside 4 MCSE (mcse={mcse})"
        );
        assert!(
            (var - 1.0).abs() <= 0.15,
            "{label} dim {d}: variance {var} not within 15% of 1"
        );
    }
}

#[test]
fn toy_diag_standard_normal() {
    let settings = DiagNutsSettings {
        num_tune: NUM_TUNE,
        num_draws: NUM_DRAWS,
        seed: 1,
        ..Default::default()
    };
    let result = run_chain(settings, 1);
    assert_eq!(result.divergences_after_warmup, 0, "diag divergences");
    assert!(
        result.final_step_size.is_finite() && result.final_step_size > 0.0,
        "diag step_size {}",
        result.final_step_size
    );
    assert_standard_normal(&result.draws, "diag");
}

#[test]
fn toy_low_rank_standard_normal() {
    let settings = LowRankNutsSettings {
        num_tune: NUM_TUNE,
        num_draws: NUM_DRAWS,
        seed: 2,
        ..Default::default()
    };
    let result = run_chain(settings, 2);
    assert_eq!(result.divergences_after_warmup, 0, "low_rank divergences");
    assert!(
        result.final_step_size.is_finite() && result.final_step_size > 0.0,
        "low_rank step_size {}",
        result.final_step_size
    );
    assert_standard_normal(&result.draws, "low_rank");
}
