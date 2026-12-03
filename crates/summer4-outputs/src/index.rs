//! Host-side index builders (spec §4.3). They run once, on concrete save times, when an op is
//! compiled; the kernels then only gather and add.

use crate::error::{OutputError, Result};
use crate::repr::float_repr;

/// Indices and weights of linear interpolation: `(idx, w)`, each `[left, right]`.
pub type InterpWeights = (Vec<[u32; 2]>, Vec<[f64; 2]>);

/// Linear-interpolation indices and weights for `ts` on `times` (summer4 `TimeAxis.weights_for`,
/// `time.py:318-358`). On-grid, below-grid and above-grid times are exact gathers
/// (`w = [1, 0]`, equal indices).
///
/// A NaN time is an error here (summer4 raises an `IndexError` from numpy).
pub fn weights_for(times: &[f64], ts: &[f64]) -> Result<InterpWeights> {
    if times.is_empty() {
        return Err(OutputError::value(
            "Cannot interpolate on an empty TimeAxis.",
        ));
    }
    let last = times.len() - 1;
    let mut idx = Vec::with_capacity(ts.len());
    let mut w = Vec::with_capacity(ts.len());
    for &t in ts {
        if t.is_nan() {
            return Err(OutputError::value("Cannot interpolate at a NaN time."));
        }
        if t <= times[0] {
            idx.push([0, 0]);
            w.push([1.0, 0.0]);
            continue;
        }
        if t >= times[last] {
            idx.push([last as u32, last as u32]);
            w.push([1.0, 0.0]);
            continue;
        }
        // numpy searchsorted(side="left"): first index with times[right] >= t.
        let right = times.partition_point(|&v| v < t);
        if times[right] == t {
            idx.push([right as u32, right as u32]);
            w.push([1.0, 0.0]);
            continue;
        }
        let left = right - 1;
        let span = times[right] - times[left];
        if span == 0.0 {
            idx.push([left as u32, left as u32]);
            w.push([1.0, 0.0]);
        } else {
            let alpha = (t - times[left]) / span;
            idx.push([left as u32, right as u32]);
            w.push([1.0 - alpha, alpha]);
        }
    }
    Ok((idx, w))
}

/// Index of the grid point nearest to `t`: the first index of the minimum of `|times[i] - t|`
/// (`np.argmin`, `time.py:301`).
pub fn locate(times: &[f64], t: f64) -> Result<usize> {
    if times.is_empty() {
        return Err(OutputError::value(
            "attempt to get argmin of an empty sequence",
        ));
    }
    let mut best = 0;
    let mut best_d = (times[0] - t).abs();
    for (i, &v) in times.iter().enumerate().skip(1) {
        let d = (v - t).abs();
        if d < best_d {
            best = i;
            best_d = d;
        }
    }
    Ok(best)
}

/// The unique index with `times[i] == t`; else the unique one within `1e-8`; else an error
/// (`output.py:213-230`). `op` and `bound` name the call in the message.
pub fn exact_save_index(times: &[f64], t: f64, op: &str, bound: &str) -> Result<usize> {
    let hits: Vec<usize> = (0..times.len()).filter(|&i| times[i] == t).collect();
    let hits = if hits.len() == 1 {
        hits
    } else {
        (0..times.len())
            .filter(|&i| (times[i] - t).abs() <= 1e-8)
            .collect()
    };
    if hits.len() != 1 {
        let (first, last) = match (times.first(), times.last()) {
            (Some(&a), Some(&b)) => (a, b),
            _ => (f64::NAN, f64::NAN),
        };
        return Err(OutputError::value(format!(
            "{op} {bound}={r} (model time {r}) is not a save time. Save times run from {} to {} ({} points).",
            float_repr(first),
            float_repr(last),
            times.len(),
            r = float_repr(t),
        )));
    }
    Ok(hits[0])
}

/// Save-index window `[i0, i1]` of optional model-time bounds (defaults `0` and `n - 1`).
pub fn save_window(
    times: &[f64],
    start: Option<f64>,
    end: Option<f64>,
    op: &str,
) -> Result<(usize, usize)> {
    let n = times.len();
    if n == 0 {
        return Err(OutputError::value(format!(
            "{op} needs at least one save time."
        )));
    }
    let i0 = match start {
        None => 0,
        Some(t) => exact_save_index(times, t, op, "start")?,
    };
    let i1 = match end {
        None => n - 1,
        Some(t) => exact_save_index(times, t, op, "end")?,
    };
    if i1 < i0 {
        return Err(OutputError::value(format!(
            "{op} end is before start (save indexes {i0} and {i1})."
        )));
    }
    Ok((i0, i1))
}

/// Host-side plan of a rolling window (summer4 `TimeAxis.rolling` plus `_window_bounds`).
#[derive(Clone, PartialEq, Debug)]
pub struct WindowBounds {
    /// Inclusive start of each window, clipped to `[0, n]`.
    pub lo: Vec<u32>,
    /// Exclusive end of each window, clipped to `[0, n]`.
    pub hi: Vec<u32>,
    /// Points in each window, `hi - lo`.
    pub counts: Vec<u32>,
    /// Whether `counts[i] >= min_periods`.
    pub valid: Vec<bool>,
}

/// Window bounds for `n` save times. `left = i - window / 2` (integer division) if `center`,
/// else `i - window + 1`; `right = left + window`; both clipped to `[0, n]`. `min_periods`
/// defaults to `window`.
pub fn window_bounds(
    n: usize,
    window: usize,
    center: bool,
    min_periods: Option<usize>,
) -> Result<WindowBounds> {
    if window < 1 {
        return Err(OutputError::value(format!(
            "window must be >= 1, got {window}."
        )));
    }
    let mp = min_periods.unwrap_or(window);
    if mp < 1 {
        return Err(OutputError::value(format!(
            "min_periods must be >= 1, got {mp}."
        )));
    }
    let (w, nn) = (window as i64, n as i64);
    let mut lo = Vec::with_capacity(n);
    let mut hi = Vec::with_capacity(n);
    let mut counts = Vec::with_capacity(n);
    let mut valid = Vec::with_capacity(n);
    for i in 0..nn {
        let left = if center { i - w / 2 } else { i - w + 1 };
        let right = left + w;
        let l = left.clamp(0, nn) as u32;
        let h = right.clamp(0, nn) as u32;
        lo.push(l);
        hi.push(h);
        counts.push(h - l);
        valid.push((h - l) as usize >= mp);
    }
    Ok(WindowBounds {
        lo,
        hi,
        counts,
        valid,
    })
}

/// The common step of a uniform grid with an odd number of points, for Simpson's rule
/// (`output.py:82-95`). `np.allclose(dts, dt0, rtol=1e-9, atol=1e-12)` decides uniformity.
pub fn simpson_dt(times: &[f64], op: &str) -> Result<f64> {
    let n = times.len();
    if n < 3 {
        return Err(OutputError::value(format!(
            "{op}(method='simpson') needs at least 3 time points, got {n}."
        )));
    }
    if n.is_multiple_of(2) {
        return Err(OutputError::value(format!(
            "{op}(method='simpson') requires an odd number of time points (even number of intervals), got {n}."
        )));
    }
    let dt0 = times[1] - times[0];
    let uniform = times
        .windows(2)
        .all(|w| ((w[1] - w[0]) - dt0).abs() <= 1e-12 + 1e-9 * dt0.abs());
    if !uniform {
        return Err(OutputError::value(format!(
            "{op}(method='simpson') requires a uniform time grid."
        )));
    }
    Ok(dt0)
}

/// `np.diff(times)`.
pub fn diff(times: &[f64]) -> Vec<f64> {
    times.windows(2).map(|w| w[1] - w[0]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_on_grid_are_an_exact_gather() {
        let (idx, w) = weights_for(&[0.0, 1.0, 2.0, 3.0], &[1.0, 2.0]).unwrap();
        assert_eq!(idx, vec![[1, 1], [2, 2]]);
        assert_eq!(w, vec![[1.0, 0.0], [1.0, 0.0]]);
    }

    #[test]
    fn weights_interpolate_and_clamp() {
        let (idx, w) = weights_for(&[0.0, 2.0, 4.0], &[1.0, -5.0, 9.0, 3.0]).unwrap();
        assert_eq!(idx, vec![[0, 1], [0, 0], [2, 2], [1, 2]]);
        assert_eq!(w[0], [0.5, 0.5]);
        assert_eq!(w[1], [1.0, 0.0]);
        assert_eq!(w[2], [1.0, 0.0]);
        assert_eq!(w[3], [0.5, 0.5]);
        assert_eq!(
            weights_for(&[], &[1.0]).unwrap_err().to_string(),
            "Cannot interpolate on an empty TimeAxis."
        );
    }

    #[test]
    fn weights_repeated_time_has_zero_span_gather() {
        // times [0, 1, 1, 2], t = 1 hits the equality branch first; a non-equal t cannot have
        // zero span, so only the equality path is reachable. Check it picks the first match.
        let (idx, _) = weights_for(&[0.0, 1.0, 1.0, 2.0], &[1.0]).unwrap();
        assert_eq!(idx, vec![[1, 1]]);
    }

    #[test]
    fn locate_picks_first_nearest() {
        assert_eq!(locate(&[0.0, 1.0, 2.0], 0.5).unwrap(), 0);
        assert_eq!(locate(&[0.0, 1.0, 2.0], 1.4).unwrap(), 1);
        assert_eq!(locate(&[0.0, 1.0, 2.0], 9.0).unwrap(), 2);
    }

    #[test]
    fn exact_save_index_rules() {
        let t = [0.0, 0.5, 2.0, 2.5, 6.0, 10.0];
        assert_eq!(exact_save_index(&t, 2.0, "cumsum", "start").unwrap(), 2);
        assert_eq!(
            exact_save_index(&t, 2.0 + 1e-9, "cumsum", "start").unwrap(),
            2
        );
        let e = exact_save_index(&t, 1.0, "cumulative_integral", "start").unwrap_err();
        assert_eq!(
            e.to_string(),
            "cumulative_integral start=1.0 (model time 1.0) is not a save time. \
             Save times run from 0.0 to 10.0 (6 points)."
        );
    }

    #[test]
    fn save_window_defaults_and_order() {
        let t = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(save_window(&t, None, None, "cumsum").unwrap(), (0, 3));
        assert_eq!(
            save_window(&t, Some(1.0), Some(2.0), "cumsum").unwrap(),
            (1, 2)
        );
        let e = save_window(&t, Some(3.0), Some(1.0), "cumsum").unwrap_err();
        assert_eq!(
            e.to_string(),
            "cumsum end is before start (save indexes 3 and 1)."
        );
    }

    #[test]
    fn rolling_spec_counts() {
        // port of test_time.py::test_rolling_spec_counts (window 3, min_periods 2, n = 10)
        let b = window_bounds(10, 3, false, Some(2)).unwrap();
        assert_eq!(b.counts[0], 1);
        assert_eq!(b.counts[2], 3);
        assert!(!b.valid[0]);
        assert!(b.valid[1]);
    }

    #[test]
    fn window_bounds_centered_and_errors() {
        let b = window_bounds(12, 4, true, Some(3)).unwrap();
        // i = 0: left = -2, right = 2 -> [0, 2): 2 points < 3 -> invalid
        assert_eq!((b.lo[0], b.hi[0], b.valid[0]), (0, 2, false));
        // i = 5: left = 3, right = 7
        assert_eq!((b.lo[5], b.hi[5], b.valid[5]), (3, 7, true));
        // i = 11: left = 9, right = 13 -> [9, 12)
        assert_eq!((b.lo[11], b.hi[11], b.counts[11]), (9, 12, 3));
        assert_eq!(
            window_bounds(5, 0, false, None).unwrap_err().to_string(),
            "window must be >= 1, got 0."
        );
        assert_eq!(
            window_bounds(5, 2, false, Some(0)).unwrap_err().to_string(),
            "min_periods must be >= 1, got 0."
        );
    }

    #[test]
    fn simpson_dt_errors() {
        assert_eq!(
            simpson_dt(&[0.0, 0.25, 0.5, 0.75, 1.0], "integrate").unwrap(),
            0.25
        );
        assert_eq!(
            simpson_dt(&[0.0, 1.0], "integrate")
                .unwrap_err()
                .to_string(),
            "integrate(method='simpson') needs at least 3 time points, got 2."
        );
        assert_eq!(
            simpson_dt(&[0.0, 1.0, 2.0, 3.0], "integrate_intervals")
                .unwrap_err()
                .to_string(),
            "integrate_intervals(method='simpson') requires an odd number of time points \
             (even number of intervals), got 4."
        );
        assert_eq!(
            simpson_dt(&[0.0, 0.2, 0.5, 0.8, 1.0], "integrate")
                .unwrap_err()
                .to_string(),
            "integrate(method='simpson') requires a uniform time grid."
        );
    }
}
