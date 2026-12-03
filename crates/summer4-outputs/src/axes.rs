//! Axes of an [`Output`](crate::Output): the time axis and the optional strata axis.

use std::sync::Arc;

use summer4_taxonomy::{EdgeMap, PropertyMap};

/// Save times of an output (summer4's `TimeAxis` without an epoch: calendar axes are not in the
/// MVP, break N25).
#[derive(Clone, PartialEq, Debug)]
pub struct TimeAxis {
    /// The times, in model units.
    pub values: Arc<[f64]>,
}

impl TimeAxis {
    /// An axis over `values`.
    pub fn new(values: impl Into<Arc<[f64]>>) -> Self {
        TimeAxis {
            values: values.into(),
        }
    }

    /// Number of times.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// True when the axis has no times.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// Name of the strata axis: summer4's `dims` entry after `"time"`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum AxisName {
    /// `"compartment"`
    Compartment,
    /// `"edge"`
    Edge,
    /// `"group"`
    Group,
    /// A property's own name (a grouped capture, `GroupedOutput`).
    Prop(Arc<str>),
}

impl AxisName {
    /// The dim name as summer4 prints it.
    pub fn as_str(&self) -> &str {
        match self {
            AxisName::Compartment => "compartment",
            AxisName::Edge => "edge",
            AxisName::Group => "group",
            AxisName::Prop(p) => p,
        }
    }

    /// True for the three names summer4 treats as the aligned axis (`_ALIGNED_DIMS`).
    pub fn is_aligned(&self) -> bool {
        !matches!(self, AxisName::Prop(_))
    }
}

/// What labels the columns of a strata axis. Absent exactly when summer4's values are a raw
/// array rather than `PropertyData`.
#[derive(Clone, Debug)]
pub enum Labels {
    /// Compartment, group and property axes: one row of the map per column.
    Map(Arc<PropertyMap>),
    /// Edge axes: the full edge table and the kept edges (`None` = all, in table order).
    Edges {
        /// The flow's edge map.
        map: Arc<EdgeMap>,
        /// Kept edge rows, ascending.
        rows: Option<Arc<[u32]>>,
    },
}

impl Labels {
    /// Number of columns the labels describe.
    pub fn size(&self) -> usize {
        match self {
            Labels::Map(m) => m.size(),
            Labels::Edges { map, rows } => rows.as_ref().map_or_else(|| map.n_edges(), |r| r.len()),
        }
    }

    /// One label per column (`state=S`, or `state=S -> state=I` for edges).
    pub fn labels(&self) -> Vec<String> {
        match self {
            Labels::Map(m) => m.labels(),
            Labels::Edges { map, rows } => {
                let all = map.labels();
                match rows {
                    None => all,
                    Some(r) => r.iter().map(|&i| all[i as usize].clone()).collect(),
                }
            }
        }
    }

    /// True when both describe the same columns (summer4's `PropertyMap ==`; edges compare
    /// their table, endpoints and kept rows).
    pub fn same(&self, other: &Labels) -> bool {
        match (self, other) {
            (Labels::Map(a), Labels::Map(b)) => Arc::ptr_eq(a, b) || **a == **b,
            (Labels::Edges { map: ma, rows: ra }, Labels::Edges { map: mb, rows: rb }) => {
                let maps = Arc::ptr_eq(ma, mb)
                    || (**ma.pmap() == **mb.pmap()
                        && ma.src_idx() == mb.src_idx()
                        && ma.dest_idx() == mb.dest_idx());
                maps && ra.as_deref() == rb.as_deref()
            }
            _ => false,
        }
    }
}

/// The strata axis of an output.
#[derive(Clone, Debug)]
pub struct Strata {
    /// Axis name.
    pub name: AxisName,
    /// Number of columns.
    pub width: usize,
    /// Column labels, when the values are labelled.
    pub labels: Option<Labels>,
}
