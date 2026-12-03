//! Destination splits (`join.py:38-320`): static proportions folded into edge weights, and
//! rate-valued proportions bound to per-edge trait codes ([`DynamicSplit`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use indexmap::IndexMap;
use summer4_expr::node::py_float_repr;
use summer4_expr::{Expr, Node, NodeRef, Run, Step};
use summer4_taxonomy::{PropRef, Property, PropertyMap, list_repr, str_repr};

use crate::error::ModelError;

type Result<T> = std::result::Result<T, ModelError>;

/// Tolerance of the "proportions sum to 1" check (`_SPLIT_TOL`).
pub const SPLIT_TOL: f64 = 1e-9;

/// One proportion of a split: a plain number, or a rate expression (dynamic).
///
/// A `Const` expression stays an `Expr` and so makes its property dynamic (`join.py:90`).
#[derive(Clone, Debug)]
pub enum SplitValue {
    /// A static proportion.
    Number(f64),
    /// A run-time proportion (`Param`, `1 - Param`, a function of time).
    Expr(Expr<Step>),
}

impl From<f64> for SplitValue {
    fn from(x: f64) -> Self {
        SplitValue::Number(x)
    }
}
impl From<Expr<Step>> for SplitValue {
    fn from(e: Expr<Step>) -> Self {
        SplitValue::Expr(e)
    }
}
impl From<Expr<Run>> for SplitValue {
    fn from(e: Expr<Run>) -> Self {
        SplitValue::Expr(e.up())
    }
}

impl SplitValue {
    /// The proportion as an expression node (`as_rate`).
    pub fn node(&self) -> NodeRef {
        match self {
            SplitValue::Number(x) => Arc::new(Node::Const(*x)),
            SplitValue::Expr(e) => e.node().clone(),
        }
    }
}

/// Proportions per trait, in declaration order, for one property.
pub type Proportions = IndexMap<Arc<str>, SplitValue>;

/// A `split=` argument: property name to proportions per trait, in declaration order.
#[derive(Clone, Debug, Default)]
pub struct SplitSpec(pub IndexMap<Arc<str>, Proportions>);

impl SplitSpec {
    /// An empty split.
    pub fn new() -> Self {
        SplitSpec::default()
    }

    /// Add one property's proportions by name.
    pub fn insert_named<T, V>(
        &mut self,
        property: &str,
        proportions: impl IntoIterator<Item = (T, V)>,
    ) -> Result<()>
    where
        T: Into<Arc<str>>,
        V: Into<SplitValue>,
    {
        if self.0.contains_key(property) {
            return Err(ModelError::SplitTwice {
                name: str_repr(property),
            });
        }
        let props: Proportions = proportions
            .into_iter()
            .map(|(t, v)| (t.into(), v.into()))
            .collect();
        self.0.insert(Arc::from(property), props);
        Ok(())
    }

    /// Builder form of [`SplitSpec::insert_named`] keyed by a `Property` value.
    pub fn with<T, V>(
        mut self,
        property: &Property,
        proportions: impl IntoIterator<Item = (T, V)>,
    ) -> Result<Self>
    where
        T: Into<Arc<str>>,
        V: Into<SplitValue>,
    {
        self.insert_named(property.name(), proportions)?;
        Ok(self)
    }

    /// Build from `(property name, proportions)` entries; a name given twice is an error.
    pub fn from_entries<N, T, V>(
        entries: impl IntoIterator<Item = (N, Vec<(T, V)>)>,
    ) -> Result<Self>
    where
        N: AsRef<str>,
        T: Into<Arc<str>>,
        V: Into<SplitValue>,
    {
        let mut out = SplitSpec::new();
        for (name, props) in entries {
            out.insert_named(name.as_ref(), props)?;
        }
        Ok(out)
    }

    /// The property names, in declaration order.
    pub fn property_names(&self) -> BTreeSet<Arc<str>> {
        self.0.keys().cloned().collect()
    }

    /// True when no property is named.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

fn is_dynamic(p: &Proportions) -> bool {
    p.values().any(|v| matches!(v, SplitValue::Expr(_)))
}

/// Properties whose proportions are all plain numbers (`_static_split`).
pub(crate) type StaticSplit = IndexMap<Arc<str>, IndexMap<Arc<str>, f64>>;

pub(crate) fn static_split(split: &SplitSpec) -> StaticSplit {
    split
        .0
        .iter()
        .filter(|(_, p)| !is_dynamic(p))
        .map(|(name, p)| {
            let nums = p
                .iter()
                .map(|(t, v)| match v {
                    SplitValue::Number(x) => (t.clone(), *x),
                    SplitValue::Expr(_) => unreachable!("static proportions only"),
                })
                .collect();
            (name.clone(), nums)
        })
        .collect()
}

/// Run-time destination weights for split proportions given as rate expressions.
///
/// A property whose proportions include a rate expression is left out of the static edge
/// weights, which then share that property's traits equally. At run time each edge's static
/// weight is multiplied by the proportion of its destination trait and renormalised within its
/// group: the edges of one source compartment within one join (one pairing part), or, for an
/// entry flow, one destination group. `values[r]` holds property `names[r]`'s proportions in
/// `traits[r]` order; `codes[r][e]` indexes `traits[r]` for edge `e`, or is `-1` where the
/// property is absent on that edge's destination (factor 1). Edges alone in their group
/// (`singleton`) keep their static weight.
#[derive(Clone, Debug)]
pub struct DynamicSplit {
    /// Dynamic property names, in split order.
    pub names: Vec<Arc<str>>,
    /// Trait names per property, in proportion order.
    pub traits: Vec<Vec<Arc<str>>>,
    /// Proportion expressions per property, in `traits` order.
    pub values: Vec<Vec<NodeRef>>,
    /// Per property, one code per edge.
    pub codes: Vec<Box<[i32]>>,
    /// Renormalisation group of each edge.
    pub group: Box<[u32]>,
    /// Number of groups.
    pub n_groups: u32,
    /// True where the edge is alone in its group.
    pub singleton: Box<[bool]>,
}

impl DynamicSplit {
    /// Every proportion expression, in property then trait order (`roots`).
    pub fn roots(&self) -> impl Iterator<Item = &NodeRef> {
        self.values.iter().flatten()
    }
}

/// Bind the rate-valued split properties to per-edge trait codes, or `None` (`_build_dynamic_split`).
pub(crate) fn build_dynamic_split(
    pmap: &PropertyMap,
    split: &SplitSpec,
    dest_idx: &[u32],
    group: &[u32],
) -> Result<Option<DynamicSplit>> {
    let mut names = Vec::new();
    let mut traits = Vec::new();
    let mut values = Vec::new();
    let mut codes: Vec<Box<[i32]>> = Vec::new();
    for (name, props) in split.0.iter().filter(|(_, p)| is_dynamic(p)) {
        let prop = pmap.get_property(name)?;
        let col = pmap.column_index(PropRef::Name(name))?;
        let local: Vec<Arc<str>> = props.keys().cloned().collect();
        let mut lookup = vec![-1_i32; prop.n_traits()];
        for (position, t) in local.iter().enumerate() {
            if let Some(code) = prop.code_of(t) {
                lookup[code as usize] = position as i32;
            }
        }
        codes.push(
            dest_idx
                .iter()
                .map(|&d| {
                    let c = pmap.code(d as usize, col);
                    if c >= 0 { lookup[c as usize] } else { -1 }
                })
                .collect(),
        );
        values.push(local.iter().map(|t| props[t].node()).collect());
        traits.push(local);
        names.push(name.clone());
    }
    if names.is_empty() {
        return Ok(None);
    }
    let n_groups = group.iter().copied().max().map_or(0, |m| m + 1);
    let mut counts = vec![0_u32; n_groups as usize];
    for &g in group {
        counts[g as usize] += 1;
    }
    Ok(Some(DynamicSplit {
        names,
        traits,
        values,
        codes,
        group: group.into(),
        n_groups,
        singleton: group.iter().map(|&g| counts[g as usize] == 1).collect(),
    }))
}

fn sorted_repr(items: impl IntoIterator<Item = impl AsRef<str>>) -> String {
    let mut v: Vec<String> = items.into_iter().map(|s| s.as_ref().to_string()).collect();
    v.sort();
    list_repr(&v)
}

/// Check `split` against the destination-only properties (`_validate_split`). Returns the split
/// as is when valid (dynamic properties skip the numeric checks).
pub(crate) fn validate_split(
    pmap: &PropertyMap,
    dest_idx: &[u32],
    dest_only: &[Property],
    split: Option<&SplitSpec>,
) -> Result<SplitSpec> {
    let Some(split) = split else {
        return Ok(SplitSpec::new());
    };
    for (name, props) in &split.0 {
        let Some(prop) = dest_only.iter().find(|p| p.name() == &**name) else {
            return Err(ModelError::SplitNotDestOnly {
                name: str_repr(name),
                dest_only: sorted_repr(dest_only.iter().map(|p| p.name())),
            });
        };
        let col = pmap.column_index(prop.into())?;
        let appearing: BTreeSet<&str> = dest_idx
            .iter()
            .filter_map(|&d| {
                let c = pmap.code(d as usize, col);
                (c >= 0).then(|| &*prop.traits()[c as usize])
            })
            .collect();
        let named: BTreeSet<&str> = props.keys().map(|t| &**t).collect();
        if named != appearing {
            return Err(ModelError::SplitMustName {
                name: str_repr(name),
                appearing: sorted_repr(appearing.iter()),
                named: sorted_repr(named.iter()),
            });
        }
        if is_dynamic(props) {
            continue;
        }
        let numbers: Vec<f64> = props
            .values()
            .map(|v| match v {
                SplitValue::Number(x) => *x,
                SplitValue::Expr(_) => unreachable!("static proportions only"),
            })
            .collect();
        if numbers.iter().any(|&x| x < 0.0) {
            return Err(ModelError::SplitNegative {
                name: str_repr(name),
            });
        }
        let total = numbers.iter().fold(0.0, |a, &b| a + b);
        if (total - 1.0).abs() > SPLIT_TOL {
            return Err(ModelError::SplitSum {
                name: str_repr(name),
                total: py_float_repr(total),
            });
        }
    }
    Ok(split.clone())
}

/// Weights of the members of one entry group, summing to 1 (`_group_weights`; static
/// proportions only).
pub(crate) fn group_weights(
    pmap: &PropertyMap,
    members: &[u32],
    dest_only: &[Property],
    split: &StaticSplit,
) -> Result<Vec<f64>> {
    let n = members.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        return Ok(vec![1.0]);
    }
    let mut weights = vec![1.0_f64; n];
    for prop in dest_only {
        let Some(props) = split.get(prop.name()) else {
            continue;
        };
        let col = pmap.column_index(prop.into())?;
        let lookup = lookup_table(prop, props);
        for (w, &m) in weights.iter_mut().zip(members) {
            let c = pmap.code(m as usize, col);
            if c >= 0 {
                *w *= lookup[c as usize];
            }
        }
    }
    let total: f64 = weights.iter().fold(0.0, |a, &b| a + b);
    if total <= 0.0 {
        return Err(ModelError::SplitZeroWeights);
    }
    Ok(weights.iter().map(|w| w / total).collect())
}

fn lookup_table(prop: &Property, props: &IndexMap<Arc<str>, f64>) -> Vec<f64> {
    let mut lookup = vec![1.0_f64; prop.n_traits()];
    for (t, v) in props {
        if let Some(code) = prop.code_of(t) {
            lookup[code as usize] = *v;
        }
    }
    lookup
}

/// Per-destination weights, equal-split or `split`, renormalised within each group
/// (`_dest_weights_by_group`). `dest_inv[j]` is the group of destination `j`.
pub(crate) fn dest_weights_by_group(
    pmap: &PropertyMap,
    dest_idx: &[u32],
    dest_inv: &[usize],
    n_groups: usize,
    dest_only: &[Property],
    split: &StaticSplit,
) -> Result<Vec<f64>> {
    let n = dest_idx.len();
    let mut counts = vec![0_usize; n_groups];
    for &g in dest_inv {
        counts[g] += 1;
    }
    let multi: Vec<bool> = dest_inv.iter().map(|&g| counts[g] > 1).collect();
    let mut weights = vec![1.0_f64; n];
    for prop in dest_only {
        let Some(props) = split.get(prop.name()) else {
            continue;
        };
        let col = pmap.column_index(prop.into())?;
        let lookup = lookup_table(prop, props);
        for j in 0..n {
            if !multi[j] {
                continue;
            }
            let c = pmap.code(dest_idx[j] as usize, col);
            let factor = if c >= 0 { lookup[c as usize] } else { 1.0 };
            weights[j] *= factor;
        }
    }
    let mut totals: BTreeMap<usize, f64> = BTreeMap::new();
    for j in 0..n {
        if multi[j] {
            *totals.entry(dest_inv[j]).or_insert(0.0) += weights[j];
        }
    }
    let mut out = vec![1.0_f64; n];
    for j in 0..n {
        if multi[j] {
            let total = totals[&dest_inv[j]];
            if total <= 0.0 {
                return Err(ModelError::SplitZeroWeights);
            }
            out[j] = weights[j] / total;
        }
    }
    Ok(out)
}
