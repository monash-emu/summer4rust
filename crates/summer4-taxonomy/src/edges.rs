//! `EdgeMap`: flow edges as source/destination row indices into a `PropertyMap`.
//!
//! summer4 stores a doubled table with `@source` / `@dest` columns; here the endpoints are kept
//! and edge selectors are evaluated directly. Results are identical (see the spec table).

use std::collections::BTreeSet;
use std::str::FromStr;
use std::sync::Arc;

use crate::error::TaxonomyError;
use crate::kleene::Kleene;
use crate::pmap::{GroupIds, PropRef, PropertyMap, group_ids_from_columns};
use crate::property::Property;
use crate::selector::{EdgeSelector, Selector};

type Result<T> = std::result::Result<T, TaxonomyError>;

/// Which end of an edge.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Side {
    /// The edge's source compartment.
    Source,
    /// The edge's destination compartment.
    Dest,
}

impl Side {
    fn suffix(self) -> &'static str {
        match self {
            Side::Source => "source",
            Side::Dest => "dest",
        }
    }
}

impl FromStr for Side {
    type Err = TaxonomyError;
    fn from_str(s: &str) -> Result<Side> {
        match s {
            "source" => Ok(Side::Source),
            "dest" => Ok(Side::Dest),
            _ => Err(TaxonomyError::InvalidSide {
                side: s.to_string(),
            }),
        }
    }
}

/// How properties take part in an edge map (carried for the model crate).
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct EdgeRoles {
    /// Properties bound by the selectors.
    pub bound: BTreeSet<Arc<str>>,
    /// Properties left free (paired identity).
    pub free: BTreeSet<Arc<str>>,
    /// Properties only on the destination.
    pub dest_only: BTreeSet<Arc<str>>,
    /// Properties only on the source.
    pub src_only: BTreeSet<Arc<str>>,
    /// Properties paired across both ends.
    pub paired: BTreeSet<Arc<str>>,
}

/// Edges over a compartment map. `src_idx` / `dest_idx` are `None` for entry / exit flows.
#[derive(Clone, Debug)]
pub struct EdgeMap {
    pmap: Arc<PropertyMap>,
    src_idx: Option<Arc<[u32]>>,
    dest_idx: Option<Arc<[u32]>>,
    roles: EdgeRoles,
}

/// `s` evaluated on a row where every property is absent (NA).
fn k_absent(s: &Selector) -> Kleene {
    match s {
        Selector::Trait(_) | Selector::IsIn { .. } => Kleene::Unknown,
        Selector::Present(_) => Kleene::False,
        Selector::Absent(_) => Kleene::True,
        Selector::Everything => Kleene::True,
        Selector::Nothing => Kleene::False,
        Selector::And(a, b) => k_absent(a).and(k_absent(b)),
        Selector::Or(a, b) => k_absent(a).or(k_absent(b)),
        Selector::Not(a) => k_absent(a).not(),
    }
}

impl EdgeMap {
    /// Build from endpoint indices; at least one side is required.
    pub fn from_indices(
        pmap: Arc<PropertyMap>,
        src_idx: Option<Vec<u32>>,
        dest_idx: Option<Vec<u32>>,
        roles: EdgeRoles,
    ) -> Result<Self> {
        match (&src_idx, &dest_idx) {
            (None, None) => return Err(TaxonomyError::EdgeMapNoIndices),
            (Some(s), Some(d)) if s.len() != d.len() => {
                return Err(TaxonomyError::EdgeMapLengthMismatch {
                    src: s.len(),
                    dest: d.len(),
                });
            }
            _ => {}
        }
        for &i in src_idx.iter().chain(dest_idx.iter()).flatten() {
            if i as usize >= pmap.size() {
                return Err(TaxonomyError::IndexOutOfRange {
                    index: i as i64,
                    size: pmap.size(),
                });
            }
        }
        Ok(EdgeMap {
            pmap,
            src_idx: src_idx.map(Arc::from),
            dest_idx: dest_idx.map(Arc::from),
            roles,
        })
    }

    /// Number of edges.
    pub fn n_edges(&self) -> usize {
        self.src_idx
            .as_ref()
            .or(self.dest_idx.as_ref())
            .map_or(0, |v| v.len())
    }
    /// The compartment map.
    pub fn pmap(&self) -> &Arc<PropertyMap> {
        &self.pmap
    }
    /// Source rows, if any.
    pub fn src_idx(&self) -> Option<&[u32]> {
        self.src_idx.as_deref()
    }
    /// Destination rows, if any.
    pub fn dest_idx(&self) -> Option<&[u32]> {
        self.dest_idx.as_deref()
    }
    /// Property roles.
    pub fn roles(&self) -> &EdgeRoles {
        &self.roles
    }

    /// Check that `sel` refers only to properties and traits of the compartment map.
    pub fn validate(&self, sel: &EdgeSelector) -> Result<()> {
        match sel {
            EdgeSelector::Source(s) | EdgeSelector::Dest(s) => self.pmap.validate_selector(s),
            EdgeSelector::And(a, b) | EdgeSelector::Or(a, b) => {
                self.validate(a)?;
                self.validate(b)
            }
            EdgeSelector::Not(a) => self.validate(a),
            EdgeSelector::Everything | EdgeSelector::Nothing => Ok(()),
        }
    }

    /// Kleene value of `sel` per edge. A missing endpoint evaluates as an all-absent row, and
    /// `Source`/`Dest` of a missing endpoint are gated Unknown (summer4's marker columns).
    pub fn kleene(&self, sel: &EdgeSelector) -> Result<Vec<Kleene>> {
        self.validate(sel)?;
        self.eval(sel)
    }

    fn eval(&self, sel: &EdgeSelector) -> Result<Vec<Kleene>> {
        let n = self.n_edges();
        Ok(match sel {
            EdgeSelector::Everything => vec![Kleene::True; n],
            EdgeSelector::Nothing => vec![Kleene::False; n],
            EdgeSelector::Source(s) => self.side_kleene(s, self.src_idx.as_deref())?,
            EdgeSelector::Dest(s) => self.side_kleene(s, self.dest_idx.as_deref())?,
            EdgeSelector::And(a, b) => {
                let (x, y) = (self.eval(a)?, self.eval(b)?);
                x.iter().zip(&y).map(|(p, q)| p.and(*q)).collect()
            }
            EdgeSelector::Or(a, b) => {
                let (x, y) = (self.eval(a)?, self.eval(b)?);
                x.iter().zip(&y).map(|(p, q)| p.or(*q)).collect()
            }
            EdgeSelector::Not(a) => self.eval(a)?.iter().map(|k| k.not()).collect(),
        })
    }

    fn side_kleene(&self, s: &Selector, idx: Option<&[u32]>) -> Result<Vec<Kleene>> {
        match idx {
            Some(idx) => {
                let k = self.pmap.kleene(s)?;
                Ok(idx.iter().map(|&i| k[i as usize]).collect())
            }
            None => {
                self.pmap.validate_selector(s)?;
                Ok(vec![Kleene::Unknown.and(k_absent(s)); self.n_edges()])
            }
        }
    }

    /// Edges where `sel` is Kleene-true.
    pub fn mask(&self, sel: &EdgeSelector) -> Result<Vec<bool>> {
        Ok(self.kleene(sel)?.iter().map(|k| k.is_true()).collect())
    }

    /// Check a plain boolean mask has one entry per edge.
    pub fn mask_from_bools(&self, mask: Vec<bool>) -> Result<Vec<bool>> {
        if mask.len() != self.n_edges() {
            return Err(TaxonomyError::MaskShape {
                shape: format!("({},)", mask.len()),
                n_edges: self.n_edges(),
            });
        }
        Ok(mask)
    }

    /// Ascending indices of edges where `sel` is Kleene-true.
    pub fn select(&self, sel: &EdgeSelector) -> Result<Vec<u32>> {
        Ok(self
            .mask(sel)?
            .iter()
            .enumerate()
            .filter(|(_, m)| **m)
            .map(|(i, _)| i as u32)
            .collect())
    }

    /// True where `prop` is present at both ends and the codes differ.
    pub fn moves_mask(&self, prop: PropRef<'_>) -> Result<Vec<bool>> {
        self.pmap.get_property(prop.name())?;
        let s = self.side_codes(prop, Side::Source)?;
        let d = self.side_codes(prop, Side::Dest)?;
        Ok(s.iter()
            .zip(&d)
            .map(|(&a, &b)| a >= 0 && b >= 0 && a != b)
            .collect())
    }

    fn resolve_edge_prop(&self, prop: PropRef<'_>, side: Side) -> Result<&Property> {
        if self
            .pmap
            .properties()
            .iter()
            .all(|p| p.name() != prop.name())
        {
            let mut known = Vec::new();
            for p in self.pmap.properties() {
                known.push(format!("{}@source", p.name()));
                known.push(format!("{}@dest", p.name()));
            }
            known.push("@source".to_string());
            known.push("@dest".to_string());
            return Err(TaxonomyError::UnknownProperty {
                name: format!("{}@{}", prop.name(), side.suffix()),
                known,
            });
        }
        self.pmap.resolve(prop)
    }

    /// The property's code column gathered at one side's endpoints (`-1` throughout when that
    /// side is absent).
    pub fn side_codes(&self, prop: PropRef<'_>, side: Side) -> Result<Vec<i16>> {
        let p = self.resolve_edge_prop(prop, side)?;
        let col = self.pmap.column(PropRef::Name(p.name()))?;
        let idx = match side {
            Side::Source => self.src_idx.as_deref(),
            Side::Dest => self.dest_idx.as_deref(),
        };
        Ok(match idx {
            Some(idx) => idx.iter().map(|&i| col[i as usize]).collect(),
            None => vec![crate::pmap::NA; self.n_edges()],
        })
    }

    /// Group ids over `props` at one side (summer4 `sum_by_edge`).
    pub fn group_ids(&self, props: &[PropRef<'_>], side: Side) -> Result<GroupIds> {
        if props.is_empty() {
            return Err(TaxonomyError::GroupByEmpty);
        }
        let mut resolved = Vec::with_capacity(props.len());
        let mut cols = Vec::with_capacity(props.len());
        for &p in props {
            resolved.push(self.resolve_edge_prop(p, side)?.clone());
            cols.push(self.side_codes(p, side)?);
        }
        group_ids_from_columns(resolved, &cols, self.n_edges())
    }

    /// Edge labels: `state=S -> state=I`, `-> state=S` (entry), `state=S ->` (exit).
    pub fn labels(&self) -> Vec<String> {
        (0..self.n_edges())
            .map(|e| {
                let src = self
                    .src_idx
                    .as_ref()
                    .map(|v| self.pmap.label(v[e] as usize));
                let dest = self
                    .dest_idx
                    .as_ref()
                    .map(|v| self.pmap.label(v[e] as usize));
                match (src, dest) {
                    (None, Some(d)) => format!("-> {d}"),
                    (Some(s), None) => format!("{s} ->"),
                    (Some(s), Some(d)) => format!("{s} -> {d}"),
                    (None, None) => String::new(),
                }
            })
            .collect()
    }
}
