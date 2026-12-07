//! Host-side planning of post operations: from the input's [`OutMeta`] and an op, build the
//! result's [`OutMeta`] (every index table and every error of spec §4.3 and §4.4) and one
//! [`Op1`] instruction that runs a kernel of [`crate::kernels`].
//!
//! Both the eager [`Output`](crate::Output) methods and the [`PostTape`](crate::post_tape) use
//! these functions, so they share kernels, metadata and error messages. An [`Op1`] knows the
//! shape of its input, so running it needs no further host work and never allocates (a rolling
//! window needs caller scratch of [`Op1::scratch_len`]).

use std::sync::Arc;

use summer4_expr::F64Bits;
use summer4_expr::UnaryOp;
use summer4_expr::post::{IncRow, IntegrateRule, OutputSelector, PostOpKind, RollingHow};
use summer4_taxonomy::{EdgeSelector, PropRef, Selector, Side, TaxonomyError, product_map};

use crate::axes::{AxisName, Labels, Strata, TimeAxis};
use crate::error::{OutputError, Result};
use crate::index::{self, WindowBounds};
use crate::kernels::{self, Bcast, ROW_NAN, ROW_ZERO};
use crate::output::OutMeta;
use crate::repr::{dims_repr, float_list_repr, float_repr, shape_repr};

/// The kernel of an [`Op1`] and its host-side tables.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Kernel {
    /// `gather_cols(idx)`.
    Gather(Arc<[u32]>),
    /// `seg_sum(ids, n_groups)`.
    SegSum {
        /// Group of each input column (`-1` skipped).
        ids: Arc<[i32]>,
        /// Number of groups.
        n_groups: usize,
    },
    /// `total`.
    Total,
    /// `row(i)`.
    Row(usize),
    /// `lerp`.
    Lerp {
        /// Lower row of each output row.
        i0: Arc<[u32]>,
        /// Upper row.
        i1: Arc<[u32]>,
        /// Weight of the lower row.
        w0: Arc<[f64]>,
        /// Weight of the upper row.
        w1: Arc<[f64]>,
    },
    /// `cumsum(i0, i1)`.
    CumSum {
        /// First kept row.
        i0: usize,
        /// Last kept row.
        i1: usize,
    },
    /// `cum_trapz(dt, i0, i1)`.
    CumTrapz {
        /// Time steps.
        dt: Arc<[f64]>,
        /// First row.
        i0: usize,
        /// Last row.
        i1: usize,
    },
    /// `midpoint`.
    Midpoint,
    /// `rolling`.
    Rolling {
        /// Window tables.
        wb: Arc<WindowBounds>,
        /// Mean rather than sum.
        mean: bool,
    },
    /// `trapz_panels(dt)`.
    TrapzPanels(Arc<[f64]>),
    /// `simpson_panels(dt0)`.
    SimpsonPanels(f64),
    /// `trapz_total(dt)`.
    TrapzTotal(Arc<[f64]>),
    /// `simpson_total(dt0)`.
    SimpsonTotal(f64),
    /// A pointwise unary function.
    Unary(UnaryOp),
    /// `out[j] = x[hi[j]] - x[lo[j]]` per column; `hi[j] == ROW_ZERO`: 0.0; `lo[j] == ROW_NAN`:
    /// NaN.
    RowDiff {
        /// Row read for each output row.
        hi: Arc<[u32]>,
        /// Row subtracted for each output row.
        lo: Arc<[u32]>,
    },
}

/// One unary post instruction: a kernel and the `t × d` shape of its input.
#[derive(Clone, Debug)]
pub struct Op1 {
    /// The kernel.
    pub kernel: Kernel,
    /// Input rows.
    pub t: usize,
    /// Input columns.
    pub d: usize,
}

impl Op1 {
    /// Scratch the kernel needs (rolling windows only).
    pub fn scratch_len(&self) -> usize {
        match self.kernel {
            Kernel::Rolling { .. } => kernels::rolling_scratch_len(self.t),
            _ => 0,
        }
    }

    /// Number of values the instruction writes.
    pub fn out_len(&self) -> usize {
        let (t, d) = (self.t, self.d);
        match &self.kernel {
            Kernel::Gather(idx) => t * idx.len(),
            Kernel::SegSum { n_groups, .. } => t * n_groups,
            Kernel::Total => t,
            Kernel::Row(_) => d,
            Kernel::Lerp { i0, .. } => i0.len() * d,
            Kernel::CumSum { .. }
            | Kernel::CumTrapz { .. }
            | Kernel::Midpoint
            | Kernel::Rolling { .. }
            | Kernel::Unary(_) => t * d,
            Kernel::TrapzPanels(_) => (t - 1) * d,
            Kernel::SimpsonPanels(_) => (t - 1) / 2 * d,
            Kernel::TrapzTotal(_) | Kernel::SimpsonTotal(_) => d,
            Kernel::RowDiff { hi, .. } => hi.len() * d,
        }
    }

    /// Forward: `out = f(x)`. `x` is `t × d`, `out` has [`Op1::out_len`] values, `scratch`
    /// [`Op1::scratch_len`]. Allocation-free.
    pub fn fwd(&self, x: &[f64], out: &mut [f64], scratch: &mut [f64]) {
        let (t, d) = (self.t, self.d);
        match &self.kernel {
            Kernel::Gather(idx) => kernels::gather_cols_fwd(x, t, d, idx, out),
            Kernel::SegSum { ids, n_groups } => kernels::seg_sum_fwd(x, t, d, ids, *n_groups, out),
            Kernel::Total => kernels::total_fwd(x, t, d, out),
            Kernel::Row(i) => kernels::row_fwd(x, d, *i, out),
            Kernel::Lerp { i0, i1, w0, w1 } => kernels::lerp_fwd(x, d, i0, i1, w0, w1, out),
            Kernel::CumSum { i0, i1 } => kernels::cumsum_fwd(x, t, d, *i0, *i1, out),
            Kernel::CumTrapz { dt, i0, i1 } => kernels::cum_trapz_fwd(x, t, d, dt, *i0, *i1, out),
            Kernel::Midpoint => kernels::midpoint_fwd(x, t, d, out),
            Kernel::Rolling { wb, mean } => kernels::rolling_fwd(
                x, t, d, &wb.lo, &wb.hi, &wb.counts, &wb.valid, *mean, scratch, out,
            ),
            Kernel::TrapzPanels(dt) => kernels::trapz_panels_fwd(x, t, d, dt, out),
            Kernel::SimpsonPanels(dt0) => kernels::simpson_panels_fwd(x, t, d, *dt0, out),
            Kernel::TrapzTotal(dt) => kernels::trapz_total_fwd(x, t, d, dt, out),
            Kernel::SimpsonTotal(dt0) => kernels::simpson_total_fwd(x, t, d, *dt0, out),
            Kernel::Unary(op) => kernels::unary_fwd(*op, x, out),
            Kernel::RowDiff { hi, lo } => kernels::row_diff_fwd(x, d, hi, lo, out),
        }
    }

    /// Reverse: `x_bar += J(x)ᵀ v`, with `v` the cotangent of the output and `x` the forward
    /// input. Allocation-free.
    pub fn vjp(&self, x: &[f64], v: &[f64], x_bar: &mut [f64], scratch: &mut [f64]) {
        let (t, d) = (self.t, self.d);
        match &self.kernel {
            Kernel::Gather(idx) => kernels::gather_cols_vjp(v, t, d, idx, x_bar),
            Kernel::SegSum { ids, n_groups } => {
                kernels::seg_sum_vjp(v, t, d, ids, *n_groups, x_bar);
            }
            Kernel::Total => kernels::total_vjp(v, t, d, x_bar),
            Kernel::Row(i) => kernels::row_vjp(v, d, *i, x_bar),
            Kernel::Lerp { i0, i1, w0, w1 } => kernels::lerp_vjp(v, d, i0, i1, w0, w1, x_bar),
            Kernel::CumSum { i0, i1 } => kernels::cumsum_vjp(v, d, *i0, *i1, x_bar),
            Kernel::CumTrapz { dt, i0, i1 } => kernels::cum_trapz_vjp(v, t, d, dt, *i0, *i1, x_bar),
            Kernel::Midpoint => kernels::midpoint_vjp(v, t, d, x_bar),
            Kernel::Rolling { wb, mean } => kernels::rolling_vjp(
                v, t, d, &wb.lo, &wb.hi, &wb.counts, &wb.valid, *mean, scratch, x_bar,
            ),
            Kernel::TrapzPanels(dt) => kernels::trapz_panels_vjp(v, t, d, dt, x_bar),
            Kernel::SimpsonPanels(dt0) => kernels::simpson_panels_vjp(v, t, d, *dt0, x_bar),
            Kernel::TrapzTotal(dt) => kernels::trapz_total_vjp(v, t, d, dt, x_bar),
            Kernel::SimpsonTotal(dt0) => kernels::simpson_total_vjp(v, t, d, *dt0, x_bar),
            Kernel::Unary(op) => kernels::unary_vjp(*op, x, v, x_bar),
            Kernel::RowDiff { hi, lo } => kernels::row_diff_vjp(v, d, hi, lo, x_bar),
        }
    }
}

/// summer4's `_describe_times` (`epoch=None`).
pub(crate) fn describe_times(times: &[f64]) -> String {
    let list = if times.len() <= 6 {
        float_list_repr(times)
    } else {
        format!(
            "[{}, '…', {}]",
            times[..3]
                .iter()
                .map(|&t| float_repr(t))
                .collect::<Vec<_>>()
                .join(", "),
            float_repr(times[times.len() - 1])
        )
    };
    format!("{list} epoch=None")
}

fn selector_type_name(sel: &Selector) -> &'static str {
    match sel {
        Selector::Trait(_) => "Trait",
        Selector::IsIn { .. } => "IsIn",
        Selector::Present(_) => "Present",
        Selector::Absent(_) => "Absent",
        Selector::Everything => "Everything",
        Selector::Nothing => "Nothing",
        Selector::And(..) => "And",
        Selector::Or(..) => "Or",
        Selector::Not(..) => "Not",
    }
}

fn td(m: &OutMeta) -> (usize, usize) {
    (m.rows(), m.cols())
}

fn labelled(m: &OutMeta) -> Option<(&Strata, &Labels)> {
    let s = m.strata.as_ref()?;
    s.labels.as_ref().map(|l| (s, l))
}

fn require_time(m: &OutMeta) -> Result<()> {
    if m.timed {
        Ok(())
    } else {
        Err(OutputError::value(format!(
            "Output dims {} have no 'time' axis.",
            dims_repr(&m.dims())
        )))
    }
}

fn same_shape(m: &OutMeta, kernel: Kernel, meta: OutMeta) -> (OutMeta, Op1) {
    let (t, d) = td(m);
    (meta, Op1 { kernel, t, d })
}

fn gather(m: &OutMeta, idx: &[u32], labels: Labels) -> (OutMeta, Op1) {
    let name = m.strata.as_ref().expect("strata").name.clone();
    let meta = OutMeta {
        strata: Some(Strata {
            name,
            width: idx.len(),
            labels: Some(labels),
        }),
        ..m.clone()
    };
    same_shape(m, Kernel::Gather(idx.into()), meta)
}

/// `select(sel)` on compartments (or group or property traits).
pub fn plan_select(m: &OutMeta, sel: &Selector) -> Result<(OutMeta, Op1)> {
    let Some((_, labels)) = labelled(m) else {
        return Err(OutputError::type_err(
            "select() requires PropertyData values.",
        ));
    };
    match labels {
        Labels::Map(pm) => {
            let idx = pm.select(sel)?;
            let sub = pm.take(&idx)?;
            Ok(gather(m, &idx, Labels::Map(Arc::new(sub))))
        }
        Labels::Edges { .. } => Err(TaxonomyError::CompartmentSelectorOnEdges {
            type_name: selector_type_name(sel).to_string(),
        }
        .into()),
    }
}

/// `select(sel)` on edges.
pub fn plan_select_edges(m: &OutMeta, sel: &EdgeSelector) -> Result<(OutMeta, Op1)> {
    let Some((_, labels)) = labelled(m) else {
        return Err(OutputError::type_err(
            "select() requires PropertyData values.",
        ));
    };
    match labels {
        Labels::Edges { map, rows } => {
            let mask = map.mask(sel)?;
            let kept: Vec<u32> = match rows {
                None => (0..mask.len() as u32).collect(),
                Some(r) => r.to_vec(),
            };
            let idx: Vec<u32> = (0..kept.len() as u32)
                .filter(|&j| mask[kept[j as usize] as usize])
                .collect();
            let new_rows: Vec<u32> = idx.iter().map(|&j| kept[j as usize]).collect();
            Ok(gather(
                m,
                &idx,
                Labels::Edges {
                    map: map.clone(),
                    rows: Some(new_rows.into()),
                },
            ))
        }
        Labels::Map(_) => Err(TaxonomyError::EdgeSelectorOnCompartments.into()),
    }
}

/// `select(mask)` with a boolean mask over the strata axis.
pub fn plan_select_mask(m: &OutMeta, mask: &[bool]) -> Result<(OutMeta, Op1)> {
    let Some((s, labels)) = labelled(m) else {
        return Err(OutputError::type_err(
            "select() requires PropertyData values.",
        ));
    };
    if mask.len() != s.width {
        return Err(OutputError::value(format!(
            "Boolean mask shape {} does not match aligned size {}.",
            shape_repr(&[mask.len()]),
            s.width
        )));
    }
    let idx: Vec<u32> = (0..mask.len() as u32)
        .filter(|&i| mask[i as usize])
        .collect();
    let new = match labels {
        Labels::Map(pm) => Labels::Map(Arc::new(pm.take(&idx)?)),
        Labels::Edges { map, rows } => {
            let new_rows: Vec<u32> = match rows {
                None => idx.clone(),
                Some(r) => idx.iter().map(|&j| r[j as usize]).collect(),
            };
            Labels::Edges {
                map: map.clone(),
                rows: Some(new_rows.into()),
            }
        }
    };
    Ok(gather(m, &idx, new))
}

/// `sum_by(props, side)`; no props is [`plan_total`].
pub fn plan_sum_by(
    m: &OutMeta,
    props: &[PropRef<'_>],
    side: Option<Side>,
) -> Result<(OutMeta, Op1)> {
    if props.is_empty() {
        if side.is_some() {
            return Err(OutputError::value(
                "side= is only valid with properties to keep.",
            ));
        }
        return plan_total(m);
    }
    let Some((s, labels)) = labelled(m) else {
        return Err(OutputError::type_err(
            "sum_by(prop, ...) requires PropertyData values.",
        ));
    };
    let gi = match labels {
        Labels::Edges { map, rows } => {
            let Some(side) = side else {
                return Err(OutputError::value(
                    "sum_by() on a flow (edge) output requires side='source' or \
                     side='dest'; neither is a safe default.",
                ));
            };
            let mut gi = map.group_ids(props, side)?;
            if let Some(r) = rows {
                gi.ids = r.iter().map(|&e| gi.ids[e as usize]).collect();
            }
            gi
        }
        Labels::Map(pm) => {
            if side.is_some() {
                return Err(OutputError::value("side= is only valid on edge outputs."));
            }
            pm.group_ids(props)?
        }
    };
    debug_assert_eq!(gi.ids.len(), s.width);
    let gmap = product_map(&gi.props)?;
    let meta = OutMeta {
        strata: Some(Strata {
            name: AxisName::Group,
            width: gi.n_groups,
            labels: Some(Labels::Map(Arc::new(gmap))),
        }),
        ..m.clone()
    };
    Ok(same_shape(
        m,
        Kernel::SegSum {
            ids: gi.ids.into(),
            n_groups: gi.n_groups,
        },
        meta,
    ))
}

/// `sum_by()` with no properties.
pub fn plan_total(m: &OutMeta) -> Result<(OutMeta, Op1)> {
    if m.strata.is_none() {
        return Err(OutputError::value(if m.timed {
            "sum_by() keeps time, and this output has nothing else to sum. Reduce over \
             time with integrate(), cumulative_integral() or rolling()."
        } else {
            "sum_by() has nothing to sum: this output is 0-d."
        }));
    }
    let meta = OutMeta {
        strata: None,
        ..m.clone()
    };
    Ok(same_shape(m, Kernel::Total, meta))
}

/// `at(t)`: the nearest save time, time-free.
pub fn plan_at(m: &OutMeta, t: f64) -> Result<(OutMeta, Op1)> {
    require_time(m)?;
    let i = index::locate(&m.times.values, t)?;
    let meta = OutMeta {
        times: TimeAxis::new(vec![m.times.values[i]]),
        timed: false,
        strata: m.strata.clone(),
    };
    Ok(same_shape(m, Kernel::Row(i), meta))
}

/// `at_times(ts)`: linear interpolation onto `ts`.
pub fn plan_at_times(m: &OutMeta, ts: &[f64]) -> Result<(OutMeta, Op1)> {
    if !m.timed {
        return Err(OutputError::value(format!(
            "at_times() needs a 'time' axis, but this output has dims {}: it was reduced \
             over time (anchor {}). Combine it with a series first (series / total), read \
             a running total with cumsum(), or give an array times with with_values().",
            dims_repr(&m.dims()),
            describe_times(&m.times.values)
        )));
    }
    let (idx, w) = index::weights_for(&m.times.values, ts)?;
    let kernel = Kernel::Lerp {
        i0: idx.iter().map(|p| p[0]).collect(),
        i1: idx.iter().map(|p| p[1]).collect(),
        w0: w.iter().map(|p| p[0]).collect(),
        w1: w.iter().map(|p| p[1]).collect(),
    };
    let meta = OutMeta {
        times: TimeAxis::new(ts),
        ..m.clone()
    };
    Ok(same_shape(m, kernel, meta))
}

/// `cumsum(start, end)`.
pub fn plan_cumsum(m: &OutMeta, start: Option<f64>, end: Option<f64>) -> Result<(OutMeta, Op1)> {
    require_time(m)?;
    let (i0, i1) = index::save_window(&m.times.values, start, end, "cumsum")?;
    Ok(same_shape(m, Kernel::CumSum { i0, i1 }, m.clone()))
}

/// `cumulative_integral(start, end)` (trapezoid).
pub fn plan_cumulative_integral(
    m: &OutMeta,
    start: Option<f64>,
    end: Option<f64>,
) -> Result<(OutMeta, Op1)> {
    require_time(m)?;
    let (i0, i1) = index::save_window(&m.times.values, start, end, "cumulative_integral")?;
    let dt: Arc<[f64]> = index::diff(&m.times.values).into();
    Ok(same_shape(m, Kernel::CumTrapz { dt, i0, i1 }, m.clone()))
}

/// `midpoint()`.
pub fn plan_midpoint(m: &OutMeta) -> Result<(OutMeta, Op1)> {
    require_time(m)?;
    Ok(same_shape(m, Kernel::Midpoint, m.clone()))
}

/// `rolling(window, how, center, min_periods)`.
pub fn plan_rolling(
    m: &OutMeta,
    window: usize,
    how: RollingHow,
    center: bool,
    min_periods: Option<usize>,
) -> Result<(OutMeta, Op1)> {
    require_time(m)?;
    let wb = index::window_bounds(m.rows(), window, center, min_periods)?;
    Ok(same_shape(
        m,
        Kernel::Rolling {
            wb: Arc::new(wb),
            mean: how == RollingHow::Mean,
        },
        m.clone(),
    ))
}

/// `integrate_intervals(rule)`.
pub fn plan_integrate_intervals(m: &OutMeta, rule: IntegrateRule) -> Result<(OutMeta, Op1)> {
    require_time(m)?;
    let t = m.rows();
    let times = &m.times.values;
    let (new_t, kernel) = match rule {
        IntegrateRule::Trapezoid => {
            if t < 2 {
                return Err(OutputError::value(
                    "integrate_intervals() needs at least 2 time points.",
                ));
            }
            (
                times[1..].to_vec(),
                Kernel::TrapzPanels(index::diff(times).into()),
            )
        }
        IntegrateRule::Simpson => {
            let dt0 = index::simpson_dt(times, "integrate_intervals")?;
            (
                times.iter().skip(2).step_by(2).copied().collect(),
                Kernel::SimpsonPanels(dt0),
            )
        }
    };
    let meta = OutMeta {
        times: TimeAxis::new(new_t),
        ..m.clone()
    };
    Ok(same_shape(m, kernel, meta))
}

/// `integrate(rule)`: time-free, anchored at the last time.
pub fn plan_integrate(m: &OutMeta, rule: IntegrateRule) -> Result<(OutMeta, Op1)> {
    require_time(m)?;
    let t = m.rows();
    let times = &m.times.values;
    let kernel = match rule {
        IntegrateRule::Trapezoid => {
            if t < 2 {
                return Err(OutputError::value(
                    "integrate() needs at least 2 time points.",
                ));
            }
            Kernel::TrapzTotal(index::diff(times).into())
        }
        IntegrateRule::Simpson => Kernel::SimpsonTotal(index::simpson_dt(times, "integrate")?),
    };
    let meta = OutMeta {
        times: TimeAxis::new(vec![times[t - 1]]),
        timed: false,
        strata: m.strata.clone(),
    };
    Ok(same_shape(m, kernel, meta))
}

/// A pointwise unary function: axes unchanged.
pub fn plan_unary(m: &OutMeta, op: UnaryOp) -> (OutMeta, Op1) {
    same_shape(m, Kernel::Unary(op), m.clone())
}

fn row_diff(m: &OutMeta, hi: Vec<u32>, lo: Vec<u32>, meta: OutMeta) -> (OutMeta, Op1) {
    same_shape(
        m,
        Kernel::RowDiff {
            hi: hi.into(),
            lo: lo.into(),
        },
        meta,
    )
}

/// Exact `integrate_intervals(rule)` of a cumulative input `m`, telescoped over `window` panels
/// (spec cumulative-outputs.md section 3.4): row `r` reads `C` at panel ends; NaN where fewer
/// than `min_periods` panels exist.
pub fn plan_interval_increments(
    m: &OutMeta,
    rule: IntegrateRule,
    window: usize,
    min_periods: usize,
) -> Result<(OutMeta, Op1)> {
    require_time(m)?;
    if min_periods < 1 || min_periods > window {
        return Err(OutputError::value(
            "rolling() min_periods must be between 1 and window.",
        ));
    }
    let t = m.rows();
    let times = &m.times.values;
    let (rows, lag) = match rule {
        IntegrateRule::Trapezoid => {
            if t < 2 {
                return Err(OutputError::value(
                    "integrate_intervals() needs at least 2 time points.",
                ));
            }
            (t - 1, 1)
        }
        IntegrateRule::Simpson => {
            index::simpson_dt(times, "integrate_intervals")?;
            ((t - 1) / 2, 2)
        }
    };
    let mut hi = Vec::with_capacity(rows);
    let mut lo = Vec::with_capacity(rows);
    for r in 0..rows {
        hi.push(((r + 1) * lag) as u32);
        let n = (r + 1).min(window);
        lo.push(if n < min_periods {
            ROW_NAN
        } else {
            ((r + 1 - n) * lag) as u32
        });
    }
    let new_t: Vec<f64> = hi.iter().map(|&h| times[h as usize]).collect();
    let meta = OutMeta {
        times: TimeAxis::new(new_t),
        ..m.clone()
    };
    Ok(row_diff(m, hi, lo, meta))
}

/// Exact `integrate(rule)` of a cumulative input: `C(last) - C(first)`, time-free.
pub fn plan_total_increment(m: &OutMeta, rule: IntegrateRule) -> Result<(OutMeta, Op1)> {
    require_time(m)?;
    let t = m.rows();
    let times = &m.times.values;
    match rule {
        IntegrateRule::Trapezoid => {
            if t < 2 {
                return Err(OutputError::value(
                    "integrate() needs at least 2 time points.",
                ));
            }
        }
        IntegrateRule::Simpson => {
            index::simpson_dt(times, "integrate")?;
        }
    }
    let meta = OutMeta {
        times: TimeAxis::new(vec![times[t - 1]]),
        timed: false,
        strata: m.strata.clone(),
    };
    Ok(row_diff(m, vec![(t - 1) as u32], vec![0], meta))
}

/// Exact `cumulative_integral(start, end)` of a cumulative input: `C(t_k) - C(t_i0)` on
/// `[i0, i1]`, zero elsewhere.
pub fn plan_cumulative_increment(
    m: &OutMeta,
    start: Option<f64>,
    end: Option<f64>,
) -> Result<(OutMeta, Op1)> {
    require_time(m)?;
    let (i0, i1) = index::save_window(&m.times.values, start, end, "cumulative_integral")?;
    let t = m.rows();
    let hi: Vec<u32> = (0..t)
        .map(|k| {
            if (i0..=i1).contains(&k) {
                k as u32
            } else {
                ROW_ZERO
            }
        })
        .collect();
    let lo = vec![i0 as u32; t];
    Ok(row_diff(m, hi, lo, m.clone()))
}

/// The observation path's exact increments: one row per [`IncRow`].
pub fn plan_increments_at(m: &OutMeta, rows: &[IncRow]) -> Result<(OutMeta, Op1)> {
    require_time(m)?;
    let times = &m.times.values;
    let find = |x: F64Bits| -> Result<u32> {
        times
            .iter()
            .position(|t| t.to_bits() == x.0.to_bits())
            .map(|i| i as u32)
            .ok_or_else(|| {
                OutputError::value(format!(
                    "increments_at: time {} is not a save time of its input.",
                    float_repr(x.0)
                ))
            })
    };
    let mut hi = Vec::with_capacity(rows.len());
    let mut lo = Vec::with_capacity(rows.len());
    for r in rows {
        hi.push(r.hi.map_or(Ok(ROW_ZERO), find)?);
        lo.push(r.lo.map_or(Ok(ROW_NAN), find)?);
    }
    let meta = OutMeta {
        times: TimeAxis::new(rows.iter().map(|r| r.t.0).collect::<Vec<_>>()),
        ..m.clone()
    };
    Ok(row_diff(m, hi, lo, meta))
}

/// Plan one [`PostOpKind`] on an input of axes `m`.
pub fn plan_op(m: &OutMeta, op: &PostOpKind) -> Result<(OutMeta, Op1)> {
    match op {
        PostOpKind::Select(OutputSelector::Compartments(s)) => plan_select(m, s),
        PostOpKind::Select(OutputSelector::Edges(s)) => plan_select_edges(m, s),
        PostOpKind::Select(OutputSelector::Mask(mask)) => plan_select_mask(m, mask),
        PostOpKind::SumBy { props, side } => {
            let refs: Vec<PropRef<'_>> = props.iter().map(|p| PropRef::Name(p)).collect();
            plan_sum_by(m, &refs, *side)
        }
        PostOpKind::Total => plan_total(m),
        PostOpKind::Rolling {
            window,
            how,
            center,
            min_periods,
        } => plan_rolling(m, *window, *how, *center, *min_periods),
        PostOpKind::CumSum { start, end } => plan_cumsum(m, start.map(|b| b.0), end.map(|b| b.0)),
        PostOpKind::CumulativeIntegral { start, end } => {
            plan_cumulative_integral(m, start.map(|b| b.0), end.map(|b| b.0))
        }
        PostOpKind::Midpoint => plan_midpoint(m),
        PostOpKind::IntegrateIntervals(r) => plan_integrate_intervals(m, *r),
        PostOpKind::Integrate(r) => plan_integrate(m, *r),
        PostOpKind::AtTimes(ts) => {
            let ts: Vec<f64> = ts.iter().map(|b| b.0).collect();
            plan_at_times(m, &ts)
        }
        PostOpKind::At(t) => plan_at(m, t.0),
        PostOpKind::IntervalIncrements {
            rule,
            window,
            min_periods,
        } => plan_interval_increments(m, *rule, *window, *min_periods),
        PostOpKind::TotalIncrement(r) => plan_total_increment(m, *r),
        PostOpKind::CumulativeIncrement { start, end } => {
            plan_cumulative_increment(m, start.map(|b| b.0), end.map(|b| b.0))
        }
        PostOpKind::IncrementsAt(rows) => plan_increments_at(m, rows),
        // `PostOpKind` is `#[non_exhaustive]`; a new kind is planned here when it lands.
        _ => unreachable!("every PostOpKind is planned above"),
    }
}

// --- binary algebra ------------------------------------------------------------------------

fn unbroadcastable(l: &OutMeta, r: &OutMeta) -> OutputError {
    OutputError::value(format!(
        "Output dims {} and {} are not broadcastable. One side's names must equal the \
         other's, or be a subset (for example a per-age output divided by a total).",
        dims_repr(&l.dims()),
        dims_repr(&r.dims())
    ))
}

fn keep_if_other_unaligned(labels: &Labels, other: &OutMeta) -> Option<Labels> {
    let aligned = other.strata.as_ref().is_some_and(|s| s.name.is_aligned());
    if aligned { None } else { Some(labels.clone()) }
}

/// summer4's `_shared_pmap`.
fn shared_labels(l: &OutMeta, r: &OutMeta) -> Result<Option<Labels>> {
    let ll = labelled(l).map(|(_, x)| x);
    let rl = labelled(r).map(|(_, x)| x);
    match (ll, rl) {
        (None, None) => Ok(None),
        (Some(a), Some(b)) => {
            if a.same(b) {
                Ok(Some(a.clone()))
            } else {
                Err(OutputError::value(format!(
                    "Output operands do not share a PropertyMap (dims {} and {}).",
                    dims_repr(&l.dims()),
                    dims_repr(&r.dims())
                )))
            }
        }
        (Some(a), None) => Ok(keep_if_other_unaligned(a, r)),
        (None, Some(b)) => Ok(keep_if_other_unaligned(b, l)),
    }
}

/// The axes and broadcast of `l ∘ r` for two outputs (`_combine_outputs`): both timed requires
/// equal times; dims must be equal as sets or one a subset of the other; labels are kept when
/// the maps agree (or the other side has no aligned axis).
pub fn plan_binary(l: &OutMeta, r: &OutMeta) -> Result<(OutMeta, Bcast)> {
    if l.timed && r.timed && l.times != r.times {
        return Err(OutputError::value(format!(
            "Output time axes differ: {} vs {}.",
            describe_times(&l.times.values),
            describe_times(&r.times.values)
        )));
    }
    let times = if r.timed && !l.timed {
        r.times.clone()
    } else {
        l.times.clone()
    };
    let (ld, rd) = (l.dims(), r.dims());
    let subset = |a: &[String], b: &[String]| a.iter().all(|x| b.contains(x));
    if !(subset(&ld, &rd) || subset(&rd, &ld)) {
        return Err(unbroadcastable(l, r));
    }
    let timed = l.timed || r.timed;
    let strata_src = l.strata.as_ref().or(r.strata.as_ref());
    if let (Some(a), Some(b)) = (&l.strata, &r.strata)
        && a.width != b.width
    {
        return Err(OutputError::value(format!(
            "Output strata widths differ: {} vs {} on dim '{}'.",
            a.width,
            b.width,
            a.name.as_str()
        )));
    }
    let labels = shared_labels(l, r)?;
    let strata = strata_src.map(|s| {
        let labels = labels.filter(|lab| s.name.is_aligned() && lab.size() == s.width);
        Strata {
            name: s.name.clone(),
            width: s.width,
            labels,
        }
    });
    let meta = OutMeta {
        times,
        timed,
        strata,
    };
    let (rows, cols) = (meta.rows(), meta.cols());
    let (sl, sr) = (td(l), td(r));
    let full = (rows, cols);
    let bc = if sl == full && sr == full {
        Bcast::Same
    } else if sl == full {
        match sr {
            (1, 1) => Bcast::BScalar,
            (1, c) if c == cols => Bcast::BRow,
            (rr, 1) if rr == rows => Bcast::BCol,
            _ => return Err(unbroadcastable(l, r)),
        }
    } else if sr == full {
        match sl {
            (1, 1) => Bcast::AScalar,
            (1, c) if c == cols => Bcast::ARow,
            (rr, 1) if rr == rows => Bcast::ACol,
            _ => return Err(unbroadcastable(l, r)),
        }
    } else {
        return Err(unbroadcastable(l, r));
    };
    Ok((meta, bc))
}

/// The broadcast of `m ∘ c` (`reflected = false`) or `c ∘ m` for a scalar or array `c` of
/// length `clen`: 1 or the output's width (row broadcast). The axes are `m`'s.
pub fn plan_binary_array(m: &OutMeta, clen: usize, reflected: bool) -> Result<Bcast> {
    let (_, cols) = td(m);
    if clen == 1 {
        Ok(if reflected {
            Bcast::AScalar
        } else {
            Bcast::BScalar
        })
    } else if clen == cols && m.strata.is_some() {
        Ok(if reflected { Bcast::ARow } else { Bcast::BRow })
    } else {
        Err(OutputError::Broadcast {
            out: shape_repr(&m.shape()),
            arr: shape_repr(&[clen]),
        })
    }
}
