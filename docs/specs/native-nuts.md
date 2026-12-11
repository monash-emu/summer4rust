# Spec: native NUTS with nuts-rs (Phase 6)

Status: implementation spec, 2026-12-08. Branch `phase6/nuts`, base `phase5/cumulative-onset`.
Provisional decision ids **D-nuts-1** to **D-nuts-9** (real numbers are taken on `main`). Card ids
N0 to N5. Plan entry: `docs/plan.md` "Later" ("a native Rust posterior with nuts-rs") and
"Revisit step-grid reuse once the native Rust NUTS exists".

---

## 0. Summary

| Item | Decision |
|---|---|
| What | Sample a `BayesianModel` posterior with NUTS entirely in Rust: priors, the change of variables to unconstrained space, the likelihood (`Problem::log_likelihood_and_grad`) and the sampler (nuts-rs). No JAX, no `pure_callback`, no GIL during sampling. |
| Why | Today numpyro drives NUTS and calls Rust once per leapfrog step for all chains in lockstep. On P9-linear with jumps (Phase D control, 600+800 draws, 4 vectorized chains) a call costs about 2.35 ms of wall (334 s / (1400 x 101.4 steps)), while one native gradient costs 0.86 ms (strict, `perf-phase-d.md`). The step-grid variants Phase D dropped (`plan.md`) need a sampler that sees trajectory boundaries. |
| Where | New crate `crates/summer4-infer` (priors, `Posterior`, `sample`); Python `BayesianModel.sample(...)` in `summer4-py`. Additive: no existing API changes. |
| Sampler | `nuts-rs` (pymc-devs, the core of nutpie), pinned `=0.19.1`. Chains are driven by our own code, one OS thread per chain (D-nuts-3). |
| Priors | The six built-in families (`Uniform`, `NormalPrior`, `LogNormal`, `TruncatedNormal`, `Beta`, `Gamma`), scalar sites only. `NumpyroPrior` is refused with a clear error (D-nuts-2). |
| Change of variables | numpyro's `biject_to` for each support, bit-for-bit in formula, so the native log density equals numpyro's `-potential_energy` to rounding (D-nuts-4). |
| Failure rule | A failed solve (any `LogLikStatus` other than `Ok`) or a non-finite value is a *recoverable* logp error: nuts-rs treats it as a divergence. |
| Equivalence | Under decision 0005: the log density and its gradient match numpyro's potential at random points (N3); the posterior matches summer4's reference posteriors with the same bounds the numpyro-through-Rust tests use (N4). |
| Expected effect, P9-linear with jumps | Wall time about 2-2.7x lower than numpyro through Rust at the same settings (section 5); no JAX compile. ESS per second is the headline metric because nuts-rs adapts differently from numpyro. |

---

## 1. Where calibration lives today

- `crates/summer4-py/python/summer4rust/calibration.py`, `BayesianModel`: holds `compiled`, fixed
  parameters, `priors`, `targets`, and a native `Problem` built with `drop_unused_free=True`.
  `_sites` = priors, then prior-valued likelihood scales (P9's `nb_phi`), unique by name.
  `numpyro_model()` samples each site from `p.to_numpyro()` and adds
  `numpyro.factor("likelihood", self.log_likelihood(draws))`; with `likelihood="rust"` that is one
  `pure_callback` into `Problem::log_likelihood_and_grad`.
- `priors.py`: frozen dataclasses with `name` and family parameters, each with `to_numpyro()`.
- `Problem` (`crates/summer4-outputs/src/problem.rs`): `n_free()`, `free_names() ->
  Vec<(ParamPath, offset, len)>`, `log_likelihood_and_grad(&self, theta) -> Result<(f64, Vec<f64>,
  LogLikStatus)>`. Sites that nothing reads are dropped from `free` (unused sample sites: they keep
  their prior and no likelihood term).
- Reference runs: `crates/summer4-py/tests/test_numpyro_p9.py` (`run_nuts`, `site_stats`, the
  bounds against `parity/refs/posterior/P9_{linear,smooth}.json`) and `test_numpyro_p7.py`
  against `P7.json`. Settings for P9: 600 warmup, 800 draws, 4 chains, dense mass, max tree depth
  8, `target_accept_prob` 0.95, `init_to_median(15)`.

---

## 2. Rust API (`crates/summer4-infer`)

Dependencies: `summer4-outputs`, `nuts-rs = "=0.19.1"` (default features off unless N0 finds one
is required; we do not use its `Sampler`/trace storage), `rand` at the version nuts-rs uses,
`rand_distr` matching it, `libm` (for `erfc`, `lgamma`). N0 confirms each version and records it.

```rust
/// A prior on one scalar sample site. Mirrors `summer4rust.priors` (and summer4's `epi.priors`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Prior {
    Uniform { lo: f64, hi: f64 },
    Normal { loc: f64, scale: f64 },
    LogNormal { loc: f64, scale: f64 },
    TruncatedNormal { loc: f64, scale: f64, low: Option<f64>, high: Option<f64> },
    Beta { a: f64, b: f64 },
    Gamma { concentration: f64, rate: f64 },
}

impl Prior {
    /// Parameter checks (finite, scale > 0, lo < hi, a, b, concentration, rate > 0, low < high);
    /// `site` names the site in `InferError::InvalidPrior`.
    pub fn validate(&self, site: &str) -> Result<(), InferError>;
    /// log density at constrained x (full normalisation, as numpyro); -inf outside the support.
    pub fn log_prob(&self, x: f64) -> f64;
    /// d log_prob / dx.
    pub fn d_log_prob(&self, x: f64) -> f64;
    /// The support's bijection (section 3.2): x = f(u) with log|f'(u)| and their u-derivatives.
    pub fn constrain(&self, u: f64) -> Constrained;
    /// f^{-1}(x), for initial points.
    pub fn unconstrain(&self, x: f64) -> f64;
    /// One draw from the prior (initialisation only).
    pub fn sample<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> f64;
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Constrained { pub x: f64, pub dx_du: f64, pub log_det: f64, pub dlog_det_du: f64 }

#[derive(Clone, Debug)]
pub struct Site { pub name: String, pub prior: Prior }

/// log p(u) in unconstrained space: priors + log|Jacobian| + log-likelihood.
pub struct Posterior { /* Arc<Problem>, Vec<Site>, theta index per site: Option<usize> */ }

impl Posterior {
    /// Every free parameter of `problem` must be a scalar path `[site.name]` of some site
    /// (error otherwise: InferError::UnmatchedFree(path)). Sites with no free parameter are
    /// prior-only. Duplicate site names are an error.
    pub fn new(problem: Arc<Problem>, sites: Vec<Site>) -> Result<Self, InferError>;
    pub fn dim(&self) -> usize;                       // == sites.len()
    pub fn site_names(&self) -> Vec<&str>;
    /// Value and gradient wrt u. Err(LogDensityError::Recoverable) on a failed solve or a
    /// non-finite value or gradient; the gradient buffer is then unspecified.
    pub fn log_density_and_grad(&self, u: &[f64], grad: &mut [f64]) -> Result<f64, LogDensityError>;
    pub fn constrain(&self, u: &[f64]) -> Vec<f64>;
    pub fn unconstrain(&self, x: &[f64]) -> Vec<f64>;
}

#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct NutsOptions {
    pub num_warmup: u64,        // default 1000
    pub num_samples: u64,       // default 1000
    pub num_chains: usize,      // default 4
    pub max_tree_depth: u64,    // default 10 (numpyro's); leapfrog steps < 2^max_tree_depth
    pub target_accept: f64,     // default 0.8
    pub mass: Mass,             // default Mass::LowRank (D-nuts-5)
    pub init: Init,             // default Init::PriorMedian { num_samples: 15 }
    pub seed: u64,              // default 0
    pub min_tree_depth: u64,    // default 0 (nuts-rs mindepth); <= max_tree_depth
    pub low_rank_gamma: f64,    // default 1e-5 (nuts-rs LowRankSettings), Mass::LowRank only
    pub low_rank_eigval_cutoff: f64, // default 2.0, >= 1, Mass::LowRank only
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Mass { Diag, LowRank }

#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Init { PriorMedian { num_samples: usize }, UniformUnconstrained { radius: f64 } }

/// Draws in constrained space, post-warmup only, plus per-draw stats for warmup and sampling.
#[non_exhaustive]
pub struct Samples {
    pub names: Vec<String>,
    pub num_chains: usize, pub num_samples: usize,
    pub draws: Vec<f64>,          // [chain][draw][site], constrained
    pub stats: DrawStats,         // post-warmup, [chain][draw]
    pub warmup_stats: DrawStats,  // [chain][warmup draw]
    pub wall_seconds: f64,
    pub gradient_evals: Vec<u64>, // per chain, warmup + sampling
}

#[non_exhaustive]
pub struct DrawStats {
    pub diverging: Vec<bool>, pub tree_depth: Vec<u64>, pub num_steps: Vec<u64>,
    pub step_size: Vec<f64>, pub log_density: Vec<f64>,
}

pub fn sample(posterior: &Arc<Posterior>, opts: &NutsOptions) -> Result<Samples, InferError>;
```

`InferError` is a `thiserror` enum (`#[non_exhaustive]`): `InvalidPrior { site, reason }`,
`UnmatchedFree(String)`, `DuplicateSite(String)`, `Init { chain, reason }` (no finite starting
point after 100 tries), `Sampler { chain, message }` (an unrecoverable nuts-rs error),
`InvalidOptions(String)`.

### 2.1 Python

```python
res = bm.sample(num_warmup=600, num_samples=800, num_chains=4, seed=0,
                max_tree_depth=8, target_accept_prob=0.95, mass="low_rank",
                init="median")            # or init="uniform"
res.draws            # dict[site] -> np.ndarray (num_chains, num_samples), constrained
res.stats            # dict: diverging, tree_depth, num_steps, step_size, log_density -> (chains, draws)
res.warmup_stats     # same keys, (chains, num_warmup)
res.wall_seconds, res.gradient_evals, res.settings (dict of the arguments)
res.get_samples(group_by_chain=False)   # numpyro-shaped: dict[site] -> (chains*draws,)
```

- `BayesianModel.sample` keyword names follow numpyro's (`num_warmup`, `num_samples`,
  `num_chains`, `max_tree_depth`, `target_accept_prob`); defaults as in `NutsOptions`.
- It requires `likelihood="rust"` (`ValueError` otherwise: the native sampler scores the targets
  in Rust).
- Each site's prior is converted by a new method `Prior._native()` returning a tuple
  (`("uniform", lo, hi)`, `("normal", loc, scale)`, `("lognormal", loc, scale)`,
  `("truncnorm", loc, scale, low_or_None, high_or_None)`, `("beta", a, b)`,
  `("gamma", concentration, rate)`). `NumpyroPrior._native()` raises
  `NotImplementedError("BayesianModel.sample supports Uniform, NormalPrior, LogNormal,
  TruncatedNormal, Beta and Gamma priors; site '<name>' is a NumpyroPrior. Use numpyro NUTS
  with bm.numpyro_model() instead.")`.
- The native call releases the GIL (`py.allow_threads`). Ctrl-C is not handled in this phase.
- `import summer4rust` stays free of JAX (D6): `sample` imports nothing from numpyro or JAX.
- The binding is `_native.sample_nuts(problem, sites, options) -> dict`; the Python dataclass
  `NutsResult` (in a new `summer4rust/nuts.py`) wraps it. The binding holds the `Problem` the
  `BayesianModel` built (an `Arc`; see the `Box::leak` follow-up in `plan.md`: N3 may switch
  `build_problem` to an `Arc` if that is the simplest way to share it; that is allowed, with no
  Python-visible change).

---

## 3. Mechanism

### 3.1 Log density

For unconstrained `u` (one entry per site, in site order):

```
x_i = f_i(u_i)                                (3.2)
log p(u) = sum_i [ log_prob_i(x_i) + log|f_i'(u_i)| ] + loglik(theta(x))
d/du_i   = (d log_prob_i/dx (x_i) + dloglik/dtheta_{k(i)}) * dx_i/du_i + dlog|f_i'|/du_i
```

`theta` is the `Problem`'s free vector: `theta[k(i)] = x_i` for each site with a free entry; sites
without one add only their prior terms. `loglik` and its gradient come from one
`Problem::log_likelihood_and_grad(theta)` call. Any status other than `LogLikStatus::Ok`, or a
non-finite result, gives `Err(LogDensityError::Recoverable)`. A prior `log_prob` of `-inf` (x on
the support boundary after clipping) is also recoverable.

This is exactly numpyro's `-potential_energy` for `bm.numpyro_model()` with the same priors
(numpyro adds `log_prob` of each site at the constrained value plus the transform's
`log_abs_det_jacobian`, and the `factor`).

### 3.2 Priors and bijections (numpyro `biject_to`, float64)

Log densities (full normalisation, as numpyro):

| Prior | log_prob(x) | Support -> bijection |
|---|---|---|
| Normal(m, s) | `-0.5 z^2 - ln s - 0.5 ln(2 pi)`, `z = (x-m)/s` | real -> identity |
| LogNormal(m, s) | Normal(m, s) at `ln x`, minus `ln x` | positive -> exp |
| Uniform(lo, hi) | `-ln(hi - lo)` | interval(lo, hi) -> affine o sigmoid |
| Beta(a, b) | `(a-1) ln x + (b-1) ln(1-x) - (lgamma a + lgamma b - lgamma(a+b))` | unit interval -> sigmoid |
| Gamma(k, r) | `k ln r + (k-1) ln x - r x - lgamma k` | positive -> exp |
| TruncatedNormal(m, s, lo, hi) | Normal(m, s) minus `ln Z` | lo and hi: interval; lo only: greater_than(lo); hi only: less_than(hi); neither: real |

`Z` for the truncated normal, with `a = (lo-m)/s`, `b = (hi-m)/s`, `Phi(z) = 0.5 erfc(-z/sqrt 2)`:
lo only `Z = 0.5 erfc(a/sqrt 2)`; hi only `Z = 0.5 erfc(-b/sqrt 2)`; both: if `a > 0`,
`Z = 0.5 (erfc(a/sqrt 2) - erfc(b/sqrt 2))`, else `Z = 0.5 (erfc(-b/sqrt 2) - erfc(-a/sqrt 2))`.
`Z` does not depend on `x`, so it only shifts the value.

Bijections and their log-Jacobians (`sp(v) = ln(1 + e^v)` computed stably as `max(v,0) +
ln1p(exp(-|v|))`):

| Bijection | x = f(u) | dx/du | log\|f'(u)\| | d/du of it |
|---|---|---|---|---|
| identity | `u` | 1 | 0 | 0 |
| exp | `exp(u)` | `x` | `u` | 1 |
| greater_than(lo) | `lo + exp(u)` | `exp(u)` | `u` | 1 |
| less_than(hi) | `hi - exp(u)` | `-exp(u)` | `u` | 1 |
| sigmoid (unit) | `clip(sigmoid(u))` | `sig (1-sig)` | `-sp(u) - sp(-u)` | `1 - 2 sig` |
| interval(lo, hi) | `lo + (hi-lo) clip(sigmoid(u))` | `(hi-lo) sig (1-sig)` | `ln(hi-lo) - sp(u) - sp(-u)` | `1 - 2 sig` |

`clip` is numpyro's `_clipped_expit`: `sigmoid(u)` clipped to `[f64::MIN_POSITIVE, 1 -
f64::EPSILON]`; `sig` above is the unclipped `sigmoid(u)` (the derivative numpyro's JAX gradient
takes through `log_abs_det_jacobian`, which is written in `u`). `dx/du` carries the clip mask: it
is 0 where `sigmoid(u)` is clipped, as JAX's gradient of `clip` is. The truncated normal's `ln Z`
is computed in log space (finite for bounds far in a tail); numpyro computes `log(1 - Phi(a))` for a
lower bound, which loses accuracy for `a` above about 3, so the N3 parity points keep `|a|, |b|`
below about 2. `unconstrain` inverts each map
(`logit((x-lo)/(hi-lo))`, `ln(x-lo)`, ...).

`sample` (initialisation only): `rand_distr` `Normal`, `LogNormal`, `Beta`, `Gamma` (shape `k`,
scale `1/r`), `Uniform`; `TruncatedNormal` by inverse CDF on `u ~ U(Phi(a), Phi(b))` using the
same `erfc`-based `Phi` and an `erfc` inverse by Newton (or rejection when `Z > 0.1`); N1 chooses
and tests.

### 3.3 Sampler driver (D-nuts-3)

- One `Posterior` behind an `Arc`; each chain gets a `LogpFn { post: Arc<Posterior> }` implementing
  nuts-rs `CpuLogpFunc` (`type LogpError = LogDensityError` with `is_recoverable() == true` for
  `Recoverable`; `type FlowParameters = ()`; `ExpandedVector = Vec<f64>` holding the constrained
  draw; `HasDims::dim_sizes` returns `{"unconstrained": dim}` or what N0 finds nuts-rs needs).
- `std::thread::scope`, one thread per chain. Each thread: build the nuts-rs settings
  (`DiagNutsSettings` or `LowRankNutsSettings` per `Mass`) with `num_tune = num_warmup`,
  `num_draws = num_samples`, `maxdepth = max_tree_depth`, the target acceptance (N0 finds the
  field), `seed`; `new_chain(chain, CpuMath::new(logp), &mut rng)`; `set_position(init)`;
  `num_warmup + num_samples` calls to `draw()`; record the draw (constrained via
  `Posterior::constrain`) and the stats.
- RNG: `rand::rngs::SmallRng` (or nuts-rs's recommended RNG) seeded from `(seed, chain)` by
  `seed.wrapping_mul(0x9E3779B97F4A7C15) ^ chain`; initialisation uses its own stream from the
  same `(seed, chain)` (so `Init` does not shift the sampler stream).
- `Init::PriorMedian { n }` (numpyro `init_to_median`): per chain, per site, the median of `n`
  prior draws (`n` odd: the middle one; even: the mean of the middle two, as `jnp.median`), then
  `unconstrain`. If the log density there is not finite, redraw (up to 100 tries), else
  `InferError::Init`. `Init::UniformUnconstrained { radius }`: `u_i ~ U(-radius, radius)`, same
  retry rule (numpyro `init_to_uniform`, radius 2).
- Threads: `num_chains` threads with no cap. The solver itself is single-threaded per call, so a
  chain uses one core. On the build laptop (4 performance cores) P9 runs 4 chains.
- Tree depth per draw: from nuts-rs's per-draw stats if exposed (N0 finds it), otherwise
  `ceil(log2(num_steps + 1))`, documented as derived.

### 3.4 What numpyro does that we do not copy

- numpyro's warmup schedule (fast/slow windows, dense mass by Welford covariance). nuts-rs uses
  nutpie's gradient-based diagonal adaptation and, for `LowRank`, its low-rank update. The same
  `num_warmup` therefore does not mean the same adaptation; the comparison metric is ESS per
  second and the posterior checks, not step counts.
- `chain_method="vectorized"` lockstep: chains here run independently.
- Draws are not bitwise comparable with numpyro (different RNG and algorithm).

---

## 4. Equivalence (decision 0005)

1. **Log density (N3, `test_native_density.py`, default py env):** at 20 points `u ~ N(0, 1)` per
   site (seeded) for P7 and P9-linear (with jumps, `observation="trapezoid"` and `"exact"`), the
   native `log_density_and_grad` (exposed for tests as `_native.posterior_log_density(problem,
   sites, u) -> (value, grad)`) equals `-numpyro.infer.util.potential_energy(bm.numpyro_model(),
   (), {}, params)`, where `params` maps each site name to its unconstrained value `u_i`
   (`potential_energy` takes unconstrained values): value to `1e-10` relative, gradient (JAX `grad` of the
   potential, through the existing Rust bridge) to `1e-8` relative per component with a floor of
   `1e-8 * max|g|`. Also a pure-prior case (each family alone, no likelihood) at the same points
   to `1e-12`.
2. **Priors (N1, Rust unit tests):** `log_prob` at fixed points equals hard-coded values computed
   once with scipy.stats (written into the test with the scipy call in a comment); every
   derivative in 3.2 against central finite differences (`h = 1e-6`, rel `1e-6`); `unconstrain(
   constrain(u).x) == u` to `1e-12` for `u` in `[-10, 10]`; clipping at `|u| = 40`.
3. **Posterior (N4, pyparity `e2e`):** `test_native_p7.py` and `test_native_p9.py` run
   `bm.sample` with the reference counts (P9: 600+800, 4 chains, max tree depth 8; P7: the
   counts in `test_numpyro_p7.py`), `mass="low_rank"`, seed 0, and apply **the same posterior
   checks** as the numpyro-through-Rust tests against summer4's reference JSONs: per-site mean
   within `4 * hypot(mcse_rs, mcse_s4)`, sd ratio within the same bound, `r_hat < 1.02`,
   `ESS > 200` (P7: its own `r_hat < 1.01`, `ESS > 400`). P9 deviates from the reference's
   sampler settings (N4 finding, D-nuts-9): `min_tree_depth = 7` and `target_accept_prob = 0.98`
   instead of 0.95, so the settings assertion compares only warmup, draws, chains and max tree
   depth. Divergences are bounded at 2% (P9-linear), 1% (P9-smooth) and 1% (P7) of draws: an
   absolute sanity gate, not a comparison with the reference, since the native run uses a higher
   target acceptance and longer trajectories. The helpers (`site_stats`, the check loops) move
   into a shared `tests/posterior_checks.py` (it imports numpyro: pyparity only), with no change
   to the numpyro tests' checks. These tests show that the native density and sampler give
   summer4's posterior with these settings; they do not show that nuts-rs's defaults are adequate
   on P9 (they are not: see the N4 finding).

---

## 5. Expected effect (P9-linear with jumps, 64 states, 600+800, 4 chains)

- numpyro through Rust, Phase D control: 334 s and 303 s wall (two seeds), 101.4 mean leapfrog
  steps per draw, so about 2.35 ms per 4-chain lockstep call (the Rust callback solves the 4 rows
  in parallel; lockstep waits for the longest tree, so this overstates the per-step cost a little).
- Native: about 1400 x 101 = 141 000 gradients per chain at about 0.86 ms (strict, one core) is
  122 s per chain, chains in parallel on 4 cores; plus about 1-2 s nuts-rs overhead (20 dims,
  low-rank mass). Four busy cores run slower than one (shared cache, thermals): allow 10-25%.
- **Estimate: 135-155 s wall, about 2.0-2.5x faster than 303-334 s**, plus the JAX compile time
  numpyro needs (not separated in Phase D's numbers). ESS per second moves with nuts-rs's
  adaptation in either direction; no estimate is made for it.
- Divergences: Phase D's control had 75 of 6400 (1.17%) against summer4's 0.53%. A native sampler
  may differ; N5 reports it, nothing asserts more than N4's bound.

---

## 6. Decisions

- **D-nuts-1** Native sampling is additive (`BayesianModel.sample`); `numpyro_model()` and the
  JAX bridge stay, unchanged.
- **D-nuts-2** Only the six built-in prior families, scalar sites. `NumpyroPrior` is refused
  (array priors such as P9's `rw_z` array variant need numpyro).
- **D-nuts-3** Chains are driven by our code on scoped threads (`Settings::new_chain` +
  `Chain::draw`), not nuts-rs's `Sampler`/trace storage: fewer moving parts and nothing of
  nuts-rs's storage API in our public types. Revisit if nuts-rs's storage is wanted (Zarr, arviz).
- **D-nuts-4** The change of variables follows numpyro's `biject_to` exactly, so the native and
  numpyro posteriors are the same density (testable to rounding), not merely the same distribution.
- **D-nuts-5** Default mass adaptation `LowRank` (closest to numpyro's dense mass used for P9);
  `Diag` is offered. N5 measures both on P9; the default may change on that evidence (maintainers).
- **D-nuts-6** Failed solves are recoverable logp errors (nuts-rs divergences), matching
  numpyro's `-1e30` rule in effect.
- **D-nuts-7** `nuts-rs` pinned exactly (`=0.19.1`); its API moved between minor versions.
- **D-nuts-8** `summer4-infer` is a new crate so the model and outputs crates gain no sampler
  dependency.
- **D-nuts-9** `NutsOptions` exposes `min_tree_depth`, `low_rank_gamma` and
  `low_rank_eigval_cutoff` (the last two used only with `Mass::LowRank`, validated always). P9's
  validation runs with `min_tree_depth = 7` and `target_accept_prob = 0.98` (N4 finding): with
  nuts-rs's defaults native NUTS does not mix P9's `rw_sigma` well enough to pass the checks, and
  the forced settings cost at least 128 leapfrog steps per draw. ESS-per-second comparisons with
  numpyro (N5) are labelled with the settings they used.

---

## 7. Measurement (card N5)

On the build laptop, through `devq` (`LAPTOP_BENCH=1`, strict; NUTS runs are long, so
`--opportunistic --wait` is acceptable with re-queue on exit 75). Each arm, seeds 0 and 1, P9-linear
with jumps (`observation="exact"`, the default) at the section 4.3 settings:

| Arm | What |
|---|---|
| `numpyro` | `test_numpyro_p9.py`'s `run_nuts` (control, as Phase D, `P9_SPLIT=1`) |
| `native_lowrank` | `bm.sample(mass="low_rank")` |
| `native_diag` | `bm.sample(mass="diag")` |

Report per arm and seed: wall (s), gradient evaluations per chain, wall per gradient (ms), min and
median ESS, min ESS per second, max r_hat, divergences, max-depth hits, mean steps per draw, the
posterior checks' pass/fail. Also P9-smooth one seed, and P7 one seed (overhead-dominated case).
Write `docs/results/native-nuts.md` in the style of `perf-phase-d.md` (strict status table first),
with the section 5 estimate against the measured numbers. Report numbers as measured.

A pure-Rust ignored bench `crates/summer4-infer/tests/nuts_p9.rs` (`--ignored --nocapture`) runs
`sample` on the Rust P9 fixture (`crates/summer4-outputs/tests/common/p9.rs`, made reachable from
`summer4-infer` by a `#[path]` include) with the same settings, to separate Python overhead.

---

## 8. Cards

Order: N0 -> N1 -> N2 -> N3 -> N4 -> N5 (each needs the previous; one worktree).

### N0: crate skeleton and nuts-rs facts (small)
Files: `Cargo.toml` (workspace members already glob `crates/*`), `crates/summer4-infer/{Cargo.toml,
src/lib.rs}`, `crates/summer4-infer/tests/toy.rs`, `docs/research/nuts-rs-api.md` (new, short).
- Add the crate with the dependencies of section 2; build-check on the laptop.
- Record in `docs/research/nuts-rs-api.md`, from the vendored source (`cargo vendor` or the registry
  copy on the laptop, not the web): the license; nuts-rs's `rust-version` (must be <= the
  workspace's 1.100); its default features and whether `CpuMath` / `new_chain` work without
  `parallel`; where the target acceptance is set; whether `LowRankNutsSettings` gives a dense-like
  mass at 20 dims (`eigval_cutoff`, `gamma` defaults); whether per-draw stats expose tree depth; the
  rand / rand_distr versions; whether `CpuLogpFunc` needs `'static` or `Send`.
- A compile-time check that `summer4_outputs::Problem: Send + Sync` (a `fn _assert<T: Send +
  Sync>() {}` in a test). If it fails, stop and report: that changes section 3.3.
- `tests/toy.rs`: a 5-dimensional standard normal through `new_chain` / `draw` (diag and low-rank),
  1000+1000 draws, assert each mean within 4 MCSE (use `sd/sqrt(n)` with n the draw count / 4 as a
  conservative ESS) and each variance within 15% of 1.
Done when the toy test passes and the research note answers every question above.

### N1: priors and bijections
Files: `crates/summer4-infer/src/prior.rs`, `tests/prior.rs`. Section 3.2 exactly; tests of 4.2.

### N2: `Posterior` and `sample`
Files: `src/posterior.rs`, `src/sample.rs`, `src/error.rs`, `src/lib.rs`, `tests/posterior.rs`,
`tests/nuts_p9.rs`.
- `Posterior` per 3.1; tests: gradient vs central finite differences of the full log density on
  the Rust P9 fixture at 3 seeded points near the truth (`h = 1e-4`, rel `1e-4`, floor `1e-4 *
  max|g|`; at `h = 1e-6` the solver's step noise dominates, measured about 3e-5; near the truth the
  worst error is 2.2e-6), plus the 3.1 identity with `theta` built from `Problem::free_names()`; a failed solve gives `Recoverable`;
  `UnmatchedFree` and `DuplicateSite` errors.
- `sample` per 3.3; tests: the toy posterior through `Posterior` is not possible (it needs a
  `Problem`), so test `sample` on P9 with 1 chain, 30+30 draws, asserting shapes, finite draws, and
  that `wall_seconds > 0`; `nuts_p9.rs` is the ignored full run (section 7).

### N3: Python binding
Files: `crates/summer4-py/src/infer.rs` (new), `src/lib.rs` registration,
`crates/summer4-py/Cargo.toml`, `python/summer4rust/{priors.py, calibration.py, nuts.py}`,
`tests/test_native_density.py`, `tests/test_native_sample.py` (the package has no `.pyi` stubs).
The density test (4.1) is split so both sides evaluate the likelihood at the same `theta`: prior and
Jacobian terms against a prior-only numpyro model (1e-12, 20 points `u ~ N(0, 1)`); the likelihood
value and chain rule at the native `theta` (1e-10); full parity with numpyro's potential (1e-10 /
1e-8). The last two use points near the truth (P9: `u_truth + 0.25 N(0, 1)`): at prior-scale points
most P9 solves fail, and ULP differences between libm and JAX in the constrained `theta` flip
adaptive steps, so the two sides would solve at different `theta`.
- 2.1 exactly. Tests: 4.1; `NumpyroPrior` error text; `likelihood="numpyro"` `ValueError`; a P7
  smoke sample (1 chain, 50+50) asserting shapes, keys and finite draws; the GIL is released
  (a second Python thread makes progress during a 1-chain 200+200 P7 sample).

### N4: posterior validation (pyparity `e2e`)

**Finding (2026-12-11), adopted as D-nuts-9.** Indicative runs on the shared build machine
(4 chains, 600+800, low-rank mass unless stated; `rw_sigma` is the scale of P9's non-centred random
walk and was the minimum-ESS site in every run; numbers are `rw_sigma` ESS / r_hat, divergences of
3200, mean leapfrog steps, wall, minimum ESS per second over all 20 sites):

| P9 | Settings (target 0.95 unless stated) | rw_sigma ESS / r_hat | Div. | Steps | Wall | Min ESS/s |
|---|---|---|---|---|---|---|
| linear, seed 0 | nuts-rs defaults | 127 / 1.026 | 10 | 36 | 98 s | 1.29 |
| linear, seed 0 | `num_warmup` 1500 | 79 / 1.083 | 14 | 35 | 214 s | 0.37 |
| linear, seed 0 | `Mass::Diag` | 660 / 1.005 | 2 | 247 | 557 s | 0.85 |
| linear, seeds 0, 1 | `low_rank_eigval_cutoff` 1.0001 | 190, 226 | 17, 3 | 34 | 86-107 s | 1.66, 2.64 |
| linear, seeds 0, 1 | cutoff 1.2 | 151, 129 | 42, 14 | 32 | 77-87 s | 1.73, 1.65 |
| linear, seeds 0, 1 | cutoff 1.0001, `low_rank_gamma` 1e-3 | 132, 228 | 11, 7 | 33 | 73-82 s | 1.81, 2.80 |
| linear, seeds 0, 1 | `min_tree_depth` 6 | 257, 92 | 89, 88 | 96 | 172-180 s | 1.49, 0.51 |
| linear, seeds 0, 1, 2 | `min_tree_depth` 7 | 1249, 1123, 1375 (r_hat <= 1.0024) | 42, 50, 29 | 163 | 267-279 s | 4.68, 4.08, 4.92 |
| smooth, seeds 0, 1 | `min_tree_depth` 7 | 995, 1239 (r_hat <= 1.0019) | 41, 25 | 162 | 259-260 s | 3.84, 4.76 |
| linear, seed 0 | `min_tree_depth` 7, target 0.98 | 710 / 1.0043 | 18 | 176 | 306 s | 2.32 |
| smooth, seed 0 | `min_tree_depth` 7, target 0.98 | 1072 / 1.0016 | 7 | 179 | 294 s | 3.65 |
| linear, seed 0 | numpyro through Rust (dense mass), for comparison | 486 / 1.003 | 48 | 101 | 440 s | 1.10 |

With nuts-rs's defaults native NUTS takes short trajectories and `rw_sigma` mixes too slowly to pass
the posterior checks; changing the mass adaptation did not fix it, forcing longer trajectories did.
Why the U-turn criterion stops early on `rw_sigma` was not measured (a hypothesis: the curved
`rw_sigma`-`rw_z` geometry of the non-centred walk). At target 0.95 depth 7 gave 25-50 divergences,
above the 1% bound for P9-smooth in one run; target 0.98 was chosen to bring divergences under the
bounds with margin, at about a 30-40% cost in ESS per second. `test_native_p9.py` runs with
`min_tree_depth = 7` and `target_accept_prob = 0.98`; the library defaults stay general (0 and
0.8).

Files: `crates/summer4-py/tests/{posterior_checks.py, test_native_p7.py, test_native_p9.py,
test_numpyro_p7.py, test_numpyro_p9.py}`, `pixi.toml` tasks `sample-native-p7`,
`sample-native-p9`. Section 4.3. Result (2026-12-11, seed 0, shared build machine): P7 passes
(0.3 s); P9-linear passes (306 s, `rw_sigma` ESS 710, 18 divergences); P9-smooth passes (283 s,
`rw_sigma` ESS 1072, 7 divergences).

### N5: measurement and write-up
Section 7. Also update `docs/plan.md` (move the nuts-rs line from "Later" into a Phase 6 entry
linking this spec and the results).
