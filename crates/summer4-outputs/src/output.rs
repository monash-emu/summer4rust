//! The eager [`Output`] type and summer4's query surface (spec §4.1, §4.4, §4.5; summer4
//! `results/output.py`).
//!
//! An output is time (optional) plus one strata axis (optional), stored row-major as
//! `rows × cols`. Every op builds the new [`OutMeta`] first (so all index arithmetic and every
//! error happens on the host), then runs one kernel from [`crate::kernels`].

use std::sync::Arc;

use summer4_expr::post::{IntegrateRule, PostOpKind, RollingHow};
use summer4_expr::{BinaryOp, UnaryOp};
use summer4_taxonomy::{EdgeSelector, PropRef, Selector, Side};

use crate::axes::{AxisName, Labels, Strata, TimeAxis};
use crate::error::{OutputError, Result};
use crate::kernels;
use crate::plan::{self, Op1};
use crate::repr::{dims_repr, shape_repr};

/// Axes of an output without its values.
#[derive(Clone, Debug)]
pub struct OutMeta {
    /// Save times. Kept on time-free outputs as summer4's anchor (`at(t)` keeps `[t_i]`,
    /// `integrate()` keeps `[t_last]`).
    pub times: TimeAxis,
    /// Whether the values have a time axis (dims start with `"time"`).
    pub timed: bool,
    /// The strata axis, if any.
    pub strata: Option<Strata>,
}

impl OutMeta {
    /// Dim names, summer4's `dims`: `"time"` if timed, then the strata name.
    pub fn dims(&self) -> Vec<String> {
        let mut d = Vec::with_capacity(2);
        if self.timed {
            d.push("time".to_string());
        }
        if let Some(s) = &self.strata {
            d.push(s.name.as_str().to_string());
        }
        d
    }

    /// Number of rows of the value matrix: the number of times if timed, else 1.
    pub fn rows(&self) -> usize {
        if self.timed { self.times.len() } else { 1 }
    }

    /// Number of columns of the value matrix: the strata width, or 1.
    pub fn cols(&self) -> usize {
        self.strata.as_ref().map_or(1, |s| s.width)
    }

    /// The shape of the value array (`()` for a 0-d output).
    pub fn shape(&self) -> Vec<usize> {
        let mut s = Vec::with_capacity(2);
        if self.timed {
            s.push(self.times.len());
        }
        if let Some(st) = &self.strata {
            s.push(st.width);
        }
        s
    }

    pub(crate) fn dims_repr(&self) -> String {
        dims_repr(&self.dims())
    }
}

/// One named quantity from a solve: times, an optional strata axis and the values.
#[derive(Clone, Debug)]
pub struct Output {
    /// Axes.
    pub meta: OutMeta,
    /// Values, row-major `rows × cols`.
    pub values: Arc<[f64]>,
}

impl Output {
    /// Build an output, checking `values.len() == rows × cols`, that labels (when present) have
    /// `width` columns, and that edge axes carry edge labels (and no other axis does).
    pub fn new(meta: OutMeta, values: impl Into<Arc<[f64]>>) -> Result<Output> {
        let values = values.into();
        let want = meta.rows() * meta.cols();
        if values.len() != want {
            return Err(OutputError::value(format!(
                "Output values have {} elements, but dims {} with shape {} need {want}.",
                values.len(),
                meta.dims_repr(),
                shape_repr(&meta.shape()),
            )));
        }
        if let Some(s) = &meta.strata
            && let Some(l) = &s.labels
        {
            if l.size() != s.width {
                return Err(OutputError::value(format!(
                    "Output labels describe {} columns, but the {} axis has width {}.",
                    l.size(),
                    s.name.as_str(),
                    s.width
                )));
            }
            let edge_labels = matches!(l, Labels::Edges { .. });
            if edge_labels != (s.name == AxisName::Edge) {
                return Err(OutputError::value(
                    "Edge labels belong on the 'edge' axis, and only there.",
                ));
            }
        }
        Ok(Output { meta, values })
    }

    /// A time series with no strata axis: dims `("time",)`.
    pub fn series(times: &[f64], values: &[f64]) -> Result<Output> {
        Output::new(
            OutMeta {
                times: TimeAxis::new(times),
                timed: true,
                strata: None,
            },
            values,
        )
    }

    /// Dim names, summer4's `dims`.
    pub fn dims(&self) -> Vec<String> {
        self.meta.dims()
    }

    /// The shape of the value array.
    pub fn shape(&self) -> Vec<usize> {
        self.meta.shape()
    }

    /// The values as a plain row-major slice, axes in `dims` order.
    pub fn array(&self) -> &[f64] {
        &self.values
    }

    /// The value of a 0-d output (`dims == ()`).
    pub fn scalar(&self) -> Result<f64> {
        if self.meta.timed || self.meta.strata.is_some() {
            return Err(OutputError::value(format!(
                "scalar() needs a 0-d output, but dims {} have shape {}. Reduce it first \
                 (sum_by(), integrate(), at()), or use array().",
                self.meta.dims_repr(),
                shape_repr(&self.shape())
            )));
        }
        Ok(self.values[0])
    }

    /// One label per column (`state=S`, or `state=S -> state=I` for edges); empty when the
    /// values are unlabelled.
    pub fn labels(&self) -> Vec<String> {
        self.meta
            .strata
            .as_ref()
            .and_then(|s| s.labels.as_ref())
            .map(|l| l.labels())
            .unwrap_or_default()
    }

    fn with_values(&self, meta: OutMeta, values: Vec<f64>) -> Output {
        debug_assert_eq!(values.len(), meta.rows() * meta.cols());
        Output {
            meta,
            values: values.into(),
        }
    }

    /// Plan with `plan`, then run the kernel on this output's values: the eager form of one
    /// post-tape instruction.
    fn run1(&self, planned: Result<(OutMeta, Op1)>) -> Result<Output> {
        let (meta, ins) = planned?;
        let mut out = vec![0.0; ins.out_len()];
        let mut scratch = vec![0.0; ins.scratch_len()];
        ins.fwd(&self.values, &mut out, &mut scratch);
        Ok(self.with_values(meta, out))
    }

    // --- selection ------------------------------------------------------------------------

    /// Restrict a compartment (or group, or property) axis to where `sel` is Kleene-true
    /// (`select`). On an edge output a compartment selector is an error: use
    /// [`Output::select_edges`].
    pub fn select(&self, sel: &Selector) -> Result<Output> {
        self.run1(plan::plan_select(&self.meta, sel))
    }

    /// Restrict an edge axis to the edges where `sel` is Kleene-true.
    pub fn select_edges(&self, sel: &EdgeSelector) -> Result<Output> {
        self.run1(plan::plan_select_edges(&self.meta, sel))
    }

    /// Restrict the strata axis to the columns where `mask` is true (`select` with a boolean
    /// array, e.g. `EdgeMap::moves_mask`).
    pub fn select_mask(&self, mask: &[bool]) -> Result<Output> {
        self.run1(plan::plan_select_mask(&self.meta, mask))
    }

    // --- strata reductions ----------------------------------------------------------------

    /// Sum across the strata, keeping time and the traits of `props` (`sum_by`). With no props
    /// it sums everything (the strata axis disappears). On an edge output with props, `side` is
    /// required; on a compartment output it must be `None`.
    pub fn sum_by(&self, props: &[PropRef<'_>], side: Option<Side>) -> Result<Output> {
        self.run1(plan::plan_sum_by(&self.meta, props, side))
    }

    /// `sum_by()` with no properties: add up every compartment (or edge) at each time.
    pub fn total(&self) -> Result<Output> {
        self.run1(plan::plan_total(&self.meta))
    }

    // --- time selection -------------------------------------------------------------------

    /// The nearest save time, as a time-free output (`at`). The anchor keeps `[times[i]]`.
    pub fn at(&self, t: f64) -> Result<Output> {
        self.run1(plan::plan_at(&self.meta, t))
    }

    /// Linear interpolation onto `ts` (an exact gather when on the grid) (`at_times`).
    pub fn at_times(&self, ts: &[f64]) -> Result<Output> {
        self.run1(plan::plan_at_times(&self.meta, ts))
    }

    // --- along time -----------------------------------------------------------------------

    /// Running sum along time, zero outside the optional save-time window `[start, end]`
    /// (`cumsum`).
    pub fn cumsum(&self, start: Option<f64>, end: Option<f64>) -> Result<Output> {
        self.run1(plan::plan_cumsum(&self.meta, start, end))
    }

    /// Running trapezoid integral on the same save times: zero at `start`, zero outside the
    /// window (`cumulative_integral`).
    pub fn cumulative_integral(&self, start: Option<f64>, end: Option<f64>) -> Result<Output> {
        self.run1(plan::plan_cumulative_integral(&self.meta, start, end))
    }

    /// [`Output::cumulative_integral`] with an explicit rule: only the trapezoid rule exists.
    pub fn cumulative_integral_rule(
        &self,
        start: Option<f64>,
        end: Option<f64>,
        rule: IntegrateRule,
    ) -> Result<Output> {
        if rule != IntegrateRule::Trapezoid {
            return Err(OutputError::value(
                "cumulative_integral supports method='trapezoid' only, got 'simpson'.",
            ));
        }
        self.cumulative_integral(start, end)
    }

    /// Summer2's flow convention: `out[0] = x[0]`, `out[i] = (x[i] + x[i-1]) / 2`
    /// (`midpoint`).
    pub fn midpoint(&self) -> Result<Output> {
        self.run1(plan::plan_midpoint(&self.meta))
    }

    /// Rolling sum or mean along time; rows with fewer than `min_periods` points are NaN
    /// (`rolling`).
    pub fn rolling(
        &self,
        window: usize,
        how: RollingHow,
        center: bool,
        min_periods: Option<usize>,
    ) -> Result<Output> {
        self.run1(plan::plan_rolling(
            &self.meta,
            window,
            how,
            center,
            min_periods,
        ))
    }

    /// One integral per save interval: `T-1` trapezoid panels (times at each panel's right
    /// edge) or `(T-1)/2` Simpson panels (`integrate_intervals`).
    pub fn integrate_intervals(&self, rule: IntegrateRule) -> Result<Output> {
        self.run1(plan::plan_integrate_intervals(&self.meta, rule))
    }

    /// The integral over the whole window; drops the time axis and keeps `[times[last]]` as the
    /// anchor (`integrate`).
    pub fn integrate(&self, rule: IntegrateRule) -> Result<Output> {
        self.run1(plan::plan_integrate(&self.meta, rule))
    }

    /// Apply a [`PostOpKind`] (the op of an `Expr<Post>` node) eagerly.
    pub fn apply(&self, op: &PostOpKind) -> Result<Output> {
        self.run1(plan::plan_op(&self.meta, op))
    }

    // --- algebra --------------------------------------------------------------------------

    /// Pointwise unary op; axes unchanged.
    pub fn unary(&self, op: UnaryOp) -> Output {
        let (meta, ins) = plan::plan_unary(&self.meta, op);
        let mut out = vec![0.0; ins.out_len()];
        ins.fwd(&self.values, &mut out, &mut []);
        self.with_values(meta, out)
    }

    /// `self ∘ other` for two outputs, name-aligned (`_combine_outputs`): both timed requires
    /// equal times; dims must be equal as sets or one a subset of the other; labels are kept
    /// when the maps agree (or the other side has no aligned axis).
    pub fn binary(&self, op: BinaryOp, other: &Output) -> Result<Output> {
        let (meta, bc) = plan::plan_binary(&self.meta, &other.meta)?;
        let (rows, cols) = (meta.rows(), meta.cols());
        let mut out = vec![0.0; rows * cols];
        kernels::binary_fwd(op, bc, rows, cols, &self.values, &other.values, &mut out);
        Ok(Output {
            meta,
            values: out.into(),
        })
    }

    /// `self ∘ c` for a scalar or an array (`reflected = false`), or `c ∘ self`
    /// (`reflected = true`). `c` must have length 1 or the output's width (row broadcast).
    pub fn binary_array(&self, op: BinaryOp, c: &[f64], reflected: bool) -> Result<Output> {
        let bc = plan::plan_binary_array(&self.meta, c.len(), reflected)?;
        let (rows, cols) = (self.meta.rows(), self.meta.cols());
        let mut out = vec![0.0; rows * cols];
        if reflected {
            kernels::binary_fwd(op, bc, rows, cols, c, &self.values, &mut out);
        } else {
            kernels::binary_fwd(op, bc, rows, cols, &self.values, c, &mut out);
        }
        Ok(self.with_values(self.meta.clone(), out))
    }
}
