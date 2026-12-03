//! The equivalence check of decision 0005 (`docs/decisions/0005-equivalence-not-exact-parity.md`),
//! items 2 and 3, for one saved array.
//!
//! * **Accuracy.** Per column `c` of the array (trailing axes row-major; one column per state or
//!   edge), with `M_c = max_t |truth|`:
//!   `err_rust <= max(1.5 * err_jax, floor)` for the maximum absolute error and for the maximum
//!   relative error (`|err| / max(|truth|, REL_FLOOR * M_c)`, the definition the exporter's
//!   `TRUTH.<run>.err.*.max_rel` uses). The floors are the run's own envelope:
//!   `atol + rtol * M_c` (absolute) and `rtol + atol / (REL_FLOOR * M_c)` (relative).
//! * **Agreement.** Rust against summer4 element by element:
//!   `|rust - jax| <= k * (atol + rtol * |jax|)`, `k = 10`.
//!
//! Step counts and step times are never inputs here: they are reported by the caller.

/// The relative-error floor of the exporter (`parity/README.md`, "Truth: solver cases").
pub const REL_FLOOR: f64 = 1e-6;

/// How much worse than summer4 summer4rust may be against the truth (decision 0005, item 2).
pub const ACCURACY_SLACK: f64 = 1.5;

/// The run's own tolerances and the agreement factor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Envelope {
    /// Relative tolerance of the run.
    pub rtol: f64,
    /// Absolute tolerance of the run.
    pub atol: f64,
    /// Agreement factor (decision 0005: 10).
    pub k: f64,
}

impl Envelope {
    /// The envelope of an adaptive run at its controller's tolerances, `k = 10`.
    pub fn solver(rtol: f64, atol: f64) -> Self {
        Self {
            rtol,
            atol,
            k: 10.0,
        }
    }
}

/// summer4's errors against the truth, per column (`TRUTH.<run>.err.saves.<key>.{max_abs,max_rel}`).
#[derive(Clone, Debug, PartialEq)]
pub struct JaxError {
    /// Maximum absolute error per column.
    pub max_abs: Vec<f64>,
    /// Maximum relative error per column.
    pub max_rel: Vec<f64>,
}

/// Maximum absolute and relative error of `values` (`n x width`, row-major) against `truth`,
/// per column.
pub fn column_errors(values: &[f64], truth: &[f64], width: usize) -> JaxError {
    assert_eq!(values.len(), truth.len(), "array lengths differ");
    assert!(
        width > 0 && values.len().is_multiple_of(width),
        "width {width}"
    );
    let mut max_abs = vec![0.0_f64; width];
    let mut max_rel = vec![0.0_f64; width];
    let scale = column_scale(truth, width);
    for (i, (&v, &t)) in values.iter().zip(truth).enumerate() {
        let c = i % width;
        let e = (v - t).abs();
        // A NaN error must not vanish in `max`.
        max_abs[c] = if e.is_nan() {
            f64::NAN
        } else {
            max_abs[c].max(e)
        };
        let rel = e / t.abs().max(REL_FLOOR * scale[c]);
        let rel = if scale[c] == 0.0 && e == 0.0 {
            0.0
        } else {
            rel
        };
        max_rel[c] = if rel.is_nan() {
            f64::NAN
        } else {
            max_rel[c].max(rel)
        };
    }
    JaxError { max_abs, max_rel }
}

fn column_scale(truth: &[f64], width: usize) -> Vec<f64> {
    let mut m = vec![0.0_f64; width];
    for (i, &t) in truth.iter().enumerate() {
        m[i % width] = m[i % width].max(t.abs());
    }
    m
}

/// What [`assert_equivalent`] measured (for the per-case report table).
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    /// Largest absolute error of summer4rust against the truth, over all columns.
    pub rust_max_abs: f64,
    /// Largest relative error of summer4rust against the truth.
    pub rust_max_rel: f64,
    /// The same for summer4.
    pub jax_max_abs: f64,
    /// The same for summer4.
    pub jax_max_rel: f64,
    /// `max |rust - truth| / (atol + rtol |truth|)`.
    pub rust_env_ratio: f64,
    /// Largest `|rust - jax| / (atol + rtol |jax|)`; the agreement passes at `<= k`.
    pub agree_ratio: f64,
}

/// Check one saved array (`n x width`, row-major) of summer4rust against summer4's and the
/// high-accuracy truth, as the module docs say, and panic with `label` and the offending
/// column or element if it is not equivalent. `jax_err` is summer4's stored error baseline
/// (`TRUTH.<run>.err.saves.<key>`); when `None` it is computed from `jax` and `truth`.
pub fn assert_equivalent(
    label: &str,
    rust: &[f64],
    jax: &[f64],
    truth: &[f64],
    width: usize,
    jax_err: Option<&JaxError>,
    env: &Envelope,
) -> Report {
    assert_eq!(
        rust.len(),
        truth.len(),
        "{label}: rust and truth lengths differ"
    );
    assert_eq!(
        jax.len(),
        truth.len(),
        "{label}: jax and truth lengths differ"
    );
    assert!(
        rust.iter().all(|v| v.is_finite()),
        "{label}: summer4rust values are not all finite"
    );
    let computed;
    let jax_err = match jax_err {
        Some(j) => j,
        None => {
            computed = column_errors(jax, truth, width);
            &computed
        }
    };
    assert_eq!(jax_err.max_abs.len(), width, "{label}: baseline width");
    let err = column_errors(rust, truth, width);
    let scale = column_scale(truth, width);
    for c in 0..width {
        let floor_abs = env.atol + env.rtol * scale[c];
        let limit = (ACCURACY_SLACK * jax_err.max_abs[c]).max(floor_abs);
        assert!(
            err.max_abs[c] <= limit,
            "{label} column {c}: abs error {:e} against the truth exceeds max(1.5 x summer4's {:e}, floor {:e})",
            err.max_abs[c],
            jax_err.max_abs[c],
            floor_abs
        );
        if scale[c] > 0.0 {
            let floor_rel = env.rtol + env.atol / (REL_FLOOR * scale[c]);
            let limit = (ACCURACY_SLACK * jax_err.max_rel[c]).max(floor_rel);
            assert!(
                err.max_rel[c] <= limit,
                "{label} column {c}: rel error {:e} against the truth exceeds max(1.5 x summer4's {:e}, floor {:e})",
                err.max_rel[c],
                jax_err.max_rel[c],
                floor_rel
            );
        }
    }
    let mut agree = 0.0_f64;
    let mut rust_env = 0.0_f64;
    for (i, ((&r, &j), &t)) in rust.iter().zip(jax).zip(truth).enumerate() {
        let ratio = (r - j).abs() / (env.atol + env.rtol * j.abs());
        assert!(
            ratio <= env.k,
            "{label} element {i} (column {}): rust {r:e} vs summer4 {j:e} is {ratio:.2} x the envelope (limit {})",
            i % width,
            env.k
        );
        agree = agree.max(ratio);
        rust_env = rust_env.max((r - t).abs() / (env.atol + env.rtol * t.abs()));
    }
    let max = |v: &[f64]| v.iter().copied().fold(0.0_f64, f64::max);
    Report {
        rust_max_abs: max(&err.max_abs),
        rust_max_rel: max(&err.max_rel),
        jax_max_abs: max(&jax_err.max_abs),
        jax_max_rel: max(&jax_err.max_rel),
        rust_env_ratio: rust_env,
        agree_ratio: agree,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENV: Envelope = Envelope {
        rtol: 1e-6,
        atol: 1e-9,
        k: 10.0,
    };

    fn truth() -> Vec<f64> {
        (0..6).map(|i| 1.0 + i as f64).collect() // 3 rows x 2 columns
    }

    #[test]
    fn passes_when_rust_is_as_accurate_and_close() {
        let t = truth();
        let jax: Vec<f64> = t.iter().map(|v| v * (1.0 + 1e-6)).collect();
        let rust: Vec<f64> = t.iter().map(|v| v * (1.0 + 1.2e-6)).collect();
        let r = assert_equivalent("ok", &rust, &jax, &t, 2, None, &ENV);
        assert!(r.agree_ratio < 1.0 && r.rust_max_abs > r.jax_max_abs);
    }

    #[test]
    #[should_panic(expected = "exceeds max(1.5 x summer4's")]
    fn fails_when_rust_is_less_accurate() {
        let t = truth();
        let jax: Vec<f64> = t.iter().map(|v| v * (1.0 + 1e-9)).collect();
        // 1e-5 relative: far above both 1.5 x jax's error and the 1e-6 floor.
        let rust: Vec<f64> = t.iter().map(|v| v * (1.0 + 1e-5)).collect();
        assert_equivalent("bad", &rust, &jax, &t, 2, None, &ENV);
    }

    #[test]
    #[should_panic(expected = "x the envelope")]
    fn fails_when_the_two_disagree_beyond_the_envelope() {
        let t = truth();
        // Both are within 1.5 x the other's error of the truth only if each is accurate;
        // make jax err 3e-5 (so the accuracy check passes for rust at -3e-5) but 6e-5 apart.
        let jax: Vec<f64> = t.iter().map(|v| v * (1.0 + 3e-5)).collect();
        let rust: Vec<f64> = t.iter().map(|v| v * (1.0 - 3e-5)).collect();
        assert_equivalent("far", &rust, &jax, &t, 2, None, &ENV);
    }

    #[test]
    #[should_panic(expected = "not all finite")]
    fn fails_on_inf() {
        let t = truth();
        let mut rust = t.clone();
        rust[3] = f64::INFINITY;
        assert_equivalent("inf", &rust, &t, &t, 2, None, &ENV);
    }

    #[test]
    fn column_errors_are_per_column() {
        let e = column_errors(&[1.0, 10.0, 1.5, 10.0], &[1.0, 10.0, 1.0, 10.0], 2);
        assert_eq!(e.max_abs, [0.5, 0.0]);
        assert_eq!(e.max_rel, [0.5 / 1.0, 0.0]);
    }
}
