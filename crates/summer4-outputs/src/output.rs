//! The eager [`Output`] type and summer4's query surface (spec §4.1, §4.4, §4.5; summer4
//! `results/output.py`).
//!
//! An output is time (optional) plus one strata axis (optional), stored row-major as
//! `rows × cols`. Every op builds the new [`OutMeta`] first (so all index arithmetic and every
//! error happens on the host), then runs one kernel from [`crate::kernels`].

use std::sync::Arc;

use summer4_expr::post::{IntegrateRule, RollingHow};
use summer4_expr::{BinaryOp, UnaryOp};
use summer4_taxonomy::{EdgeSelector, PropRef, Selector, Side, TaxonomyError, product_map};

use crate::axes::{AxisName, Labels, Strata, TimeAxis};
use crate::error::{OutputError, Result};
use crate::index;
use crate::kernels::{self, Bcast};
use crate::repr::{dims_repr, float_list_repr, float_repr, shape_repr};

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

    fn dims_repr(&self) -> String {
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

/// summer4's `_describe_times` (`epoch=None`).
fn describe_times(times: &[f64]) -> String {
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

    fn td(&self) -> (usize, usize) {
        (self.meta.rows(), self.meta.cols())
    }

    fn require_time(&self) -> Result<()> {
        if self.meta.timed {
            Ok(())
        } else {
            Err(OutputError::value(format!(
                "Output dims {} have no 'time' axis.",
                self.meta.dims_repr()
            )))
        }
    }

    fn with_values(&self, meta: OutMeta, values: Vec<f64>) -> Output {
        debug_assert_eq!(values.len(), meta.rows() * meta.cols());
        Output {
            meta,
            values: values.into(),
        }
    }

    fn labelled(&self) -> Option<(&Strata, &Labels)> {
        let s = self.meta.strata.as_ref()?;
        s.labels.as_ref().map(|l| (s, l))
    }

    // --- selection ------------------------------------------------------------------------

    fn gather(&self, idx: &[u32], labels: Labels) -> Output {
        let (t, d) = self.td();
        let mut out = vec![0.0; t * idx.len()];
        kernels::gather_cols_fwd(&self.values, t, d, idx, &mut out);
        let name = self.meta.strata.as_ref().expect("strata").name.clone();
        let meta = OutMeta {
            strata: Some(Strata {
                name,
                width: idx.len(),
                labels: Some(labels),
            }),
            ..self.meta.clone()
        };
        self.with_values(meta, out)
    }

    /// Restrict a compartment (or group, or property) axis to where `sel` is Kleene-true
    /// (`select`). On an edge output a compartment selector is an error: use
    /// [`Output::select_edges`].
    pub fn select(&self, sel: &Selector) -> Result<Output> {
        let Some((_, labels)) = self.labelled() else {
            return Err(OutputError::type_err(
                "select() requires PropertyData values.",
            ));
        };
        match labels {
            Labels::Map(pm) => {
                let idx = pm.select(sel)?;
                let sub = pm.take(&idx)?;
                Ok(self.gather(&idx, Labels::Map(Arc::new(sub))))
            }
            Labels::Edges { .. } => Err(TaxonomyError::CompartmentSelectorOnEdges {
                type_name: selector_type_name(sel).to_string(),
            }
            .into()),
        }
    }

    /// Restrict an edge axis to the edges where `sel` is Kleene-true.
    pub fn select_edges(&self, sel: &EdgeSelector) -> Result<Output> {
        let Some((_, labels)) = self.labelled() else {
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
                Ok(self.gather(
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

    /// Restrict the strata axis to the columns where `mask` is true (`select` with a boolean
    /// array, e.g. `EdgeMap::moves_mask`).
    pub fn select_mask(&self, mask: &[bool]) -> Result<Output> {
        let Some((s, labels)) = self.labelled() else {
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
        Ok(self.gather(&idx, new))
    }

    // --- strata reductions ----------------------------------------------------------------

    /// Sum across the strata, keeping time and the traits of `props` (`sum_by`). With no props
    /// it sums everything (the strata axis disappears). On an edge output with props, `side` is
    /// required; on a compartment output it must be `None`.
    pub fn sum_by(&self, props: &[PropRef<'_>], side: Option<Side>) -> Result<Output> {
        if props.is_empty() {
            if side.is_some() {
                return Err(OutputError::value(
                    "side= is only valid with properties to keep.",
                ));
            }
            return self.total();
        }
        let Some((s, labels)) = self.labelled() else {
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
        let (t, d) = self.td();
        let mut out = vec![0.0; t * gi.n_groups];
        kernels::seg_sum_fwd(&self.values, t, d, &gi.ids, gi.n_groups, &mut out);
        let meta = OutMeta {
            strata: Some(Strata {
                name: AxisName::Group,
                width: gi.n_groups,
                labels: Some(Labels::Map(Arc::new(gmap))),
            }),
            ..self.meta.clone()
        };
        Ok(self.with_values(meta, out))
    }

    /// `sum_by()` with no properties: add up every compartment (or edge) at each time.
    pub fn total(&self) -> Result<Output> {
        if self.meta.strata.is_none() {
            return Err(OutputError::value(if self.meta.timed {
                "sum_by() keeps time, and this output has nothing else to sum. Reduce over \
                 time with integrate(), cumulative_integral() or rolling()."
            } else {
                "sum_by() has nothing to sum: this output is 0-d."
            }));
        }
        let (t, d) = self.td();
        let mut out = vec![0.0; t];
        kernels::total_fwd(&self.values, t, d, &mut out);
        let meta = OutMeta {
            strata: None,
            ..self.meta.clone()
        };
        Ok(self.with_values(meta, out))
    }

    // --- time selection -------------------------------------------------------------------

    /// The nearest save time, as a time-free output (`at`). The anchor keeps `[times[i]]`.
    pub fn at(&self, t: f64) -> Result<Output> {
        self.require_time()?;
        let i = index::locate(&self.meta.times.values, t)?;
        let d = self.meta.cols();
        let mut out = vec![0.0; d];
        kernels::row_fwd(&self.values, d, i, &mut out);
        let meta = OutMeta {
            times: TimeAxis::new(vec![self.meta.times.values[i]]),
            timed: false,
            strata: self.meta.strata.clone(),
        };
        Ok(self.with_values(meta, out))
    }

    /// Linear interpolation onto `ts` (an exact gather when on the grid) (`at_times`).
    pub fn at_times(&self, ts: &[f64]) -> Result<Output> {
        if !self.meta.timed {
            return Err(OutputError::value(format!(
                "at_times() needs a 'time' axis, but this output has dims {}: it was reduced \
                 over time (anchor {}). Combine it with a series first (series / total), read \
                 a running total with cumsum(), or give an array times with with_values().",
                self.meta.dims_repr(),
                describe_times(&self.meta.times.values)
            )));
        }
        let (idx, w) = index::weights_for(&self.meta.times.values, ts)?;
        let i0: Vec<u32> = idx.iter().map(|p| p[0]).collect();
        let i1: Vec<u32> = idx.iter().map(|p| p[1]).collect();
        let w0: Vec<f64> = w.iter().map(|p| p[0]).collect();
        let w1: Vec<f64> = w.iter().map(|p| p[1]).collect();
        let d = self.meta.cols();
        let mut out = vec![0.0; ts.len() * d];
        kernels::lerp_fwd(&self.values, d, &i0, &i1, &w0, &w1, &mut out);
        let meta = OutMeta {
            times: TimeAxis::new(ts),
            ..self.meta.clone()
        };
        Ok(self.with_values(meta, out))
    }

    // --- along time -----------------------------------------------------------------------

    /// Running sum along time, zero outside the optional save-time window `[start, end]`
    /// (`cumsum`).
    pub fn cumsum(&self, start: Option<f64>, end: Option<f64>) -> Result<Output> {
        self.require_time()?;
        let (i0, i1) = index::save_window(&self.meta.times.values, start, end, "cumsum")?;
        let (t, d) = self.td();
        let mut out = vec![0.0; t * d];
        kernels::cumsum_fwd(&self.values, t, d, i0, i1, &mut out);
        Ok(self.with_values(self.meta.clone(), out))
    }

    /// Running trapezoid integral on the same save times: zero at `start`, zero outside the
    /// window (`cumulative_integral`).
    pub fn cumulative_integral(&self, start: Option<f64>, end: Option<f64>) -> Result<Output> {
        self.require_time()?;
        let (i0, i1) =
            index::save_window(&self.meta.times.values, start, end, "cumulative_integral")?;
        let dt = index::diff(&self.meta.times.values);
        let (t, d) = self.td();
        let mut out = vec![0.0; t * d];
        kernels::cum_trapz_fwd(&self.values, t, d, &dt, i0, i1, &mut out);
        Ok(self.with_values(self.meta.clone(), out))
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
        self.require_time()?;
        let (t, d) = self.td();
        let mut out = vec![0.0; t * d];
        kernels::midpoint_fwd(&self.values, t, d, &mut out);
        Ok(self.with_values(self.meta.clone(), out))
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
        self.require_time()?;
        let (t, d) = self.td();
        let wb = index::window_bounds(t, window, center, min_periods)?;
        let mut scratch = vec![0.0; kernels::rolling_scratch_len(t)];
        let mut out = vec![0.0; t * d];
        kernels::rolling_fwd(
            &self.values,
            t,
            d,
            &wb.lo,
            &wb.hi,
            &wb.counts,
            &wb.valid,
            how == RollingHow::Mean,
            &mut scratch,
            &mut out,
        );
        Ok(self.with_values(self.meta.clone(), out))
    }

    /// One integral per save interval: `T-1` trapezoid panels (times at each panel's right
    /// edge) or `(T-1)/2` Simpson panels (`integrate_intervals`).
    pub fn integrate_intervals(&self, rule: IntegrateRule) -> Result<Output> {
        self.require_time()?;
        let (t, d) = self.td();
        let times = &self.meta.times.values;
        let (new_t, out) = match rule {
            IntegrateRule::Trapezoid => {
                if t < 2 {
                    return Err(OutputError::value(
                        "integrate_intervals() needs at least 2 time points.",
                    ));
                }
                let dt = index::diff(times);
                let mut out = vec![0.0; (t - 1) * d];
                kernels::trapz_panels_fwd(&self.values, t, d, &dt, &mut out);
                (times[1..].to_vec(), out)
            }
            IntegrateRule::Simpson => {
                let dt0 = index::simpson_dt(times, "integrate_intervals")?;
                let mut out = vec![0.0; (t - 1) / 2 * d];
                kernels::simpson_panels_fwd(&self.values, t, d, dt0, &mut out);
                (times.iter().skip(2).step_by(2).copied().collect(), out)
            }
        };
        let meta = OutMeta {
            times: TimeAxis::new(new_t),
            ..self.meta.clone()
        };
        Ok(self.with_values(meta, out))
    }

    /// The integral over the whole window; drops the time axis and keeps `[times[last]]` as the
    /// anchor (`integrate`).
    pub fn integrate(&self, rule: IntegrateRule) -> Result<Output> {
        self.require_time()?;
        let (t, d) = self.td();
        let times = &self.meta.times.values;
        let mut out = vec![0.0; d];
        match rule {
            IntegrateRule::Trapezoid => {
                if t < 2 {
                    return Err(OutputError::value(
                        "integrate() needs at least 2 time points.",
                    ));
                }
                let dt = index::diff(times);
                kernels::trapz_total_fwd(&self.values, t, d, &dt, &mut out);
            }
            IntegrateRule::Simpson => {
                let dt0 = index::simpson_dt(times, "integrate")?;
                kernels::simpson_total_fwd(&self.values, t, d, dt0, &mut out);
            }
        }
        let meta = OutMeta {
            times: TimeAxis::new(vec![times[t - 1]]),
            timed: false,
            strata: self.meta.strata.clone(),
        };
        Ok(self.with_values(meta, out))
    }

    // --- algebra --------------------------------------------------------------------------

    /// Pointwise unary op; axes unchanged.
    pub fn unary(&self, op: UnaryOp) -> Output {
        let mut out = vec![0.0; self.values.len()];
        kernels::unary_fwd(op, &self.values, &mut out);
        self.with_values(self.meta.clone(), out)
    }

    /// `self ∘ other` for two outputs, name-aligned (`_combine_outputs`): both timed requires
    /// equal times; dims must be equal as sets or one a subset of the other; labels are kept
    /// when the maps agree (or the other side has no aligned axis).
    pub fn binary(&self, op: BinaryOp, other: &Output) -> Result<Output> {
        let (l, r) = (self, other);
        if l.meta.timed && r.meta.timed && l.meta.times != r.meta.times {
            return Err(OutputError::value(format!(
                "Output time axes differ: {} vs {}.",
                describe_times(&l.meta.times.values),
                describe_times(&r.meta.times.values)
            )));
        }
        let times = if r.meta.timed && !l.meta.timed {
            r.meta.times.clone()
        } else {
            l.meta.times.clone()
        };
        // Broadcast dims: equal name sets, or one a subset of the other.
        let (ld, rd) = (l.meta.dims(), r.meta.dims());
        let subset = |a: &[String], b: &[String]| a.iter().all(|x| b.contains(x));
        if !(subset(&ld, &rd) || subset(&rd, &ld)) {
            return Err(OutputError::value(format!(
                "Output dims {} and {} are not broadcastable. One side's names must equal the \
                 other's, or be a subset (for example a per-age output divided by a total).",
                dims_repr(&ld),
                dims_repr(&rd)
            )));
        }
        let timed = l.meta.timed || r.meta.timed;
        let strata_src = l.meta.strata.as_ref().or(r.meta.strata.as_ref());
        if let (Some(a), Some(b)) = (&l.meta.strata, &r.meta.strata)
            && a.width != b.width
        {
            return Err(OutputError::value(format!(
                "Output strata widths differ: {} vs {} on dim '{}'.",
                a.width,
                b.width,
                a.name.as_str()
            )));
        }
        let labels = Self::shared_labels(l, r)?;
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
        let shape_of = |o: &Output| (o.meta.rows(), o.meta.cols());
        let (sl, sr) = (shape_of(l), shape_of(r));
        let full = (rows, cols);
        let bc = if sl == full && sr == full {
            Bcast::Same
        } else if sl == full {
            match sr {
                (1, 1) => Bcast::BScalar,
                (1, c) if c == cols => Bcast::BRow,
                (rr, 1) if rr == rows => Bcast::BCol,
                _ => return Err(Self::unbroadcastable(l, r)),
            }
        } else if sr == full {
            match sl {
                (1, 1) => Bcast::AScalar,
                (1, c) if c == cols => Bcast::ARow,
                (rr, 1) if rr == rows => Bcast::ACol,
                _ => return Err(Self::unbroadcastable(l, r)),
            }
        } else {
            return Err(Self::unbroadcastable(l, r));
        };
        let mut out = vec![0.0; rows * cols];
        kernels::binary_fwd(op, bc, rows, cols, &l.values, &r.values, &mut out);
        Ok(Output {
            meta,
            values: out.into(),
        })
    }

    fn unbroadcastable(l: &Output, r: &Output) -> OutputError {
        OutputError::value(format!(
            "Output dims {} and {} are not broadcastable. One side's names must equal the \
             other's, or be a subset (for example a per-age output divided by a total).",
            l.meta.dims_repr(),
            r.meta.dims_repr()
        ))
    }

    /// summer4's `_shared_pmap`.
    fn shared_labels(l: &Output, r: &Output) -> Result<Option<Labels>> {
        let ll = l.labelled().map(|(_, x)| x);
        let rl = r.labelled().map(|(_, x)| x);
        match (ll, rl) {
            (None, None) => Ok(None),
            (Some(a), Some(b)) => {
                if a.same(b) {
                    Ok(Some(a.clone()))
                } else {
                    Err(OutputError::value(format!(
                        "Output operands do not share a PropertyMap (dims {} and {}).",
                        l.meta.dims_repr(),
                        r.meta.dims_repr()
                    )))
                }
            }
            (Some(a), None) => Ok(Self::keep_if_other_unaligned(a, r)),
            (None, Some(b)) => Ok(Self::keep_if_other_unaligned(b, l)),
        }
    }

    fn keep_if_other_unaligned(labels: &Labels, other: &Output) -> Option<Labels> {
        let aligned = other
            .meta
            .strata
            .as_ref()
            .is_some_and(|s| s.name.is_aligned());
        if aligned { None } else { Some(labels.clone()) }
    }

    /// `self ∘ c` for a scalar or an array (`reflected = false`), or `c ∘ self`
    /// (`reflected = true`). `c` must have length 1 or the output's width (row broadcast).
    pub fn binary_array(&self, op: BinaryOp, c: &[f64], reflected: bool) -> Result<Output> {
        let (rows, cols) = self.td();
        let bc = if c.len() == 1 {
            if reflected {
                Bcast::AScalar
            } else {
                Bcast::BScalar
            }
        } else if c.len() == cols && self.meta.strata.is_some() {
            if reflected { Bcast::ARow } else { Bcast::BRow }
        } else {
            return Err(OutputError::Broadcast {
                out: shape_repr(&self.shape()),
                arr: shape_repr(&[c.len()]),
            });
        };
        let mut out = vec![0.0; rows * cols];
        if reflected {
            kernels::binary_fwd(op, bc, rows, cols, c, &self.values, &mut out);
        } else {
            kernels::binary_fwd(op, bc, rows, cols, &self.values, c, &mut out);
        }
        Ok(self.with_values(self.meta.clone(), out))
    }
}
