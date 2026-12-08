# nuts-rs 0.19.1 API notes (card N0)

Source: the crates.io registry copy of `nuts-rs` 0.19.1 on the build laptop (not the web).
Workspace `rust-version` is 1.100. Spec: `docs/specs/native-nuts.md`.

## License

MIT (`LICENSE` in the crate; `Cargo.toml` `license = "MIT"`).

## rust-version / MSRV

No `rust-version` field in `Cargo.toml` / `Cargo.toml.orig`. Edition is 2024. Upstream CI
(`.github/workflows/test.yml`) runs `stable` and `nightly` only — no pinned MSRV. Edition 2024
needs a recent rustc; the workspace pin 1.100 is above that floor, so the crate is fine for us.

## Default features

`default = ["parallel", "relaxed-simd"]`.

| Feature | Effect |
|---|---|
| `parallel` | Gates the multi-thread `Sampler` driver (`MaybeSend: Send`, background threads). |
| `relaxed-simd` | Enables `pulp/relaxed-simd`. |
| `zarr` / `ndarray` / `arrow` | Optional storage backends we do not use. |

`CpuMath` and `Settings::new_chain` are compiled without `parallel`. That feature only affects
nuts-rs's own `Sampler` orchestration. With `default-features = false` (this crate), diag and
low-rank `new_chain` / `draw` work. We do not need `parallel` because we drive one OS thread per
chain ourselves (D-nuts-3).

## Target acceptance

Field path on both `DiagNutsSettings` and `LowRankNutsSettings`:

```text
settings.adapt_options.step_size_settings.target_accept
```

Type `StepSizeSettings` in `stepsize/adapt.rs`; default `0.8`. Also carries `initial_step`,
`jitter`, and `adapt_options` (the dual-averaging / Adam method knobs).

## Low-rank mass at ~20 dims

`LowRankNutsSettings = NutsSettings<EuclideanAdaptOptions<LowRankSettings>>`.

`LowRankSettings` defaults (`transform/low_rank.rs`):

| Field | Default |
|---|---|
| `store_mass_matrix` | `false` |
| `gamma` | `1e-5` |
| `eigval_cutoff` | `2.0` |

Adaptation builds a diagonal scale plus a spectral correction: eigenvalues with
`λ > eigval_cutoff` or `λ < 1/eigval_cutoff` are kept (then clamped to `[1e-20, 1e20]`). With
`eigval_cutoff = 2`, directions whose variance is within a factor of two of the diagonal scale
stay diagonal-only; strongly correlated / anisotropic directions get low-rank updates. At 20
dims that is dense-*like* when many eigenvalues leave `[0.5, 2]`, not a full dense mass matrix.
`gamma` regularises the draw/grad covariance estimate inside `estimate_mass_matrix`.

## Per-draw tree depth

Two surfaces:

1. **`Chain::draw` → `Progress`**: `draw`, `chain`, `diverging`, `tuning`, `step_size`,
   `num_steps`, `num_gradients`, `fisher_distance`. **No tree depth.**
2. **`NutsStats`** (via `expanded_draw` / `SamplerStats::extract_stats`): includes `depth: u64`
   and `maxdepth_reached: bool` (from the last draw's `info.depth`).

So depth is exposed if we take the stats path; with plain `draw()` alone, derive
`ceil(log2(num_steps + 1))` from `Progress::num_steps` and document it as derived.

## rand / rand_distr versions

From nuts-rs 0.19.1 `Cargo.toml`:

- `rand = { version = "0.10.0", features = ["chacha"] }`
- `rand_distr = "0.6.0"`

Resolved on the build laptop in this worktree's lockfile: `rand` 0.10.4, `rand_distr` 0.6.0.
`summer4-infer` pins the same major lines (`rand = "0.10"`, `rand_distr = "0.6"`). Internally,
`new_chain` reseeds a `rand::rngs::ChaCha8Rng` from the caller-supplied RNG
(`ChaCha8Rng::try_from_rng`). Spec section 3.3's `SmallRng` is available in rand 0.10
(`rand::rngs::SmallRng`) and is a fine outer stream.

## `CpuLogpFunc` bounds (`Send` / `'static`)

```rust
pub trait CpuLogpFunc: HasDims {
    type LogpError: Debug + Send + Sync + Error + LogpError + 'static;
    type FlowParameters;
    type ExpandedVector: Storable<Self>;
    fn dim(&self) -> usize;
    fn logp(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<f64, Self::LogpError>;
    fn expand_vector<R: Rng + ?Sized>(...) -> Result<Self::ExpandedVector, CpuMathError>;
    // transform hooks default to unimplemented!()
}
```

The trait object / implementor itself is **not** required to be `Send` or `'static` by
`CpuLogpFunc` or `CpuMath::new`. `LogpError` must be `Send + Sync + 'static`. `LogpError` as a
supertrait also requires `Send` and `is_recoverable()`.

`HasDims::dim_sizes` in upstream examples / docs uses the key `"unconstrained_parameter"` (not
`"unconstrained"`). `ExpandedVector = Vec<f64>` is already `Storable`.

For our driver (one `Arc<Posterior>` shared across scoped threads), the `LogpFn` wrapper must
still be `Send` so it can move onto each chain thread; that is our bound, not nuts-rs's.

`set_position` / `init_state` requires the transformed gradient to be finite **and every
element nonzero** (`array_all_finite_and_nonzero` in nuts-rs 0.19.1
`cpu_math.rs`: `.all(|&x| x.is_finite() & (x != 0f64))` — not merely “not all zero”). A
standard normal at the origin fails that check; start off zero (the N0 toy uses `0.1` in
every coordinate). Init rejection in `summer4-infer` mirrors that check and records the last
recoverable error message in `InferError::Init`.

## `Problem: Send + Sync`

Compile-time check in `crates/summer4-infer/tests/toy.rs` (`fn _assert_send_sync<T: Send + Sync>`).
It compiles: `Problem` is `Send + Sync` (its interior `RwLock` grid is the shared mutable bit).
Section 3.3's `Arc<Problem>` across chain threads stands.
