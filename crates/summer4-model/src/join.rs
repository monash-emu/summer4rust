//! Selector binding, identity join and pairing overrides (`join.py:154-782`). L0-exact: edge
//! order, weights and scales equal summer4's.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use summer4_expr::error::shape_repr;
use summer4_expr::node::py_float_repr;
use summer4_expr::{Expr, NdArray, Node, Step};
use summer4_taxonomy::{
    EdgeMap, EdgeRoles, EdgeSelector, PropRef, Property, PropertyMap, Selector, list_repr,
    str_repr, tuple_repr,
};

use crate::error::ModelError;
use crate::split::{
    DynamicSplit, SplitSpec, StaticSplit, build_dynamic_split, dest_weights_by_group, static_split,
    validate_split,
};

type Result<T> = std::result::Result<T, ModelError>;

/// A `TraitChain` per-pair rate: a plain number (stored on the edge scale) or an expression.
#[derive(Clone, Debug)]
pub enum ChainRate {
    /// A plain number (an ageing band's `1/5`).
    Number(f64),
    /// A rate expression; becomes a `Multiply` adjustment on that pair's edges.
    Expr(Expr<Step>),
}

impl From<f64> for ChainRate {
    fn from(x: f64) -> Self {
        ChainRate::Number(x)
    }
}
impl From<Expr<Step>> for ChainRate {
    fn from(e: Expr<Step>) -> Self {
        ChainRate::Expr(e)
    }
}

/// Explicit `(source trait, dest trait)` pairs on one property (`join.py:593-715`).
#[derive(Clone, Debug)]
pub struct TraitChain {
    /// The property whose traits move.
    pub property: Property,
    /// `(source, dest)` trait names.
    pub pairs: Vec<(Arc<str>, Arc<str>)>,
    /// Optional per-pair multipliers (a `Const` expression is stored as a `Number`).
    pub rates: Option<Vec<ChainRate>>,
}

impl TraitChain {
    /// Validate and build: non-empty pairs, known traits, `rates` as long as `pairs`.
    pub fn new<A, B>(
        property: Property,
        pairs: impl IntoIterator<Item = (A, B)>,
        rates: Option<Vec<ChainRate>>,
    ) -> Result<Self>
    where
        A: Into<Arc<str>>,
        B: Into<Arc<str>>,
    {
        let pairs: Vec<(Arc<str>, Arc<str>)> = pairs
            .into_iter()
            .map(|(a, b)| (a.into(), b.into()))
            .collect();
        if pairs.is_empty() {
            return Err(ModelError::ChainEmpty);
        }
        for (s, d) in &pairs {
            if property.code_of(s).is_none() || property.code_of(d).is_none() {
                return Err(ModelError::ChainUnknownTrait {
                    pair: tuple_repr(&[&**s, &**d]),
                    property: str_repr(property.name()),
                    known: list_repr(property.traits()),
                });
            }
        }
        let rates = match rates {
            None => None,
            Some(rs) => {
                if rs.len() != pairs.len() {
                    return Err(ModelError::ChainRates {
                        got: rs.len(),
                        pairs: pairs.len(),
                    });
                }
                Some(
                    rs.into_iter()
                        .map(|r| match r {
                            ChainRate::Expr(e) => match &**e.node() {
                                Node::Const(x) => ChainRate::Number(*x),
                                _ => ChainRate::Expr(e),
                            },
                            n => n,
                        })
                        .collect(),
                )
            }
        };
        Ok(TraitChain {
            property,
            pairs,
            rates,
        })
    }

    /// The edge scale of pair `index`: its number, or 1 for a rate expression.
    pub fn static_scale(&self, index: usize) -> f64 {
        match self.rates.as_ref().map(|r| &r[index]) {
            Some(ChainRate::Number(x)) => *x,
            _ => 1.0,
        }
    }

    /// `(rate, edge selector)` for each pair whose rate is an expression, in pair order.
    pub fn rate_adjustments(&self) -> Result<Vec<(Expr<Step>, EdgeSelector)>> {
        let Some(rates) = &self.rates else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for (r, (s, d)) in rates.iter().zip(&self.pairs) {
            if let ChainRate::Expr(e) = r {
                let sel = EdgeSelector::Source(self.property.sel(s)?)
                    & EdgeSelector::Dest(self.property.sel(d)?);
                out.push((e.clone(), sel));
            }
        }
        Ok(out)
    }

    /// An ageing chain from numeric lower-bound trait names; rates are `1 / (width * unit)`
    /// (`from_breakpoints`). The last band has no outgoing edge.
    pub fn from_breakpoints(age: &Property, unit: f64) -> Result<Self> {
        // `unit <= 0.0` is false for NaN, as in Python.
        if unit <= 0.0 {
            return Err(ModelError::UnitNotPositive {
                unit: py_float_repr(unit),
            });
        }
        if age.n_traits() < 2 {
            return Err(ModelError::BreakpointsTooFew {
                name: str_repr(age.name()),
                traits: list_repr(age.traits()),
            });
        }
        let mut bounds = Vec::new();
        for t in age.traits() {
            match t.trim().parse::<f64>() {
                Ok(b) => bounds.push(b),
                Err(_) => {
                    return Err(ModelError::BreakpointsNotNumeric {
                        name: str_repr(t),
                        property: str_repr(age.name()),
                    });
                }
            }
        }
        for i in 1..bounds.len() {
            if bounds[i] <= bounds[i - 1] {
                return Err(ModelError::BreakpointsNotIncreasing {
                    property: str_repr(age.name()),
                    prev_trait: str_repr(&age.traits()[i - 1]),
                    prev: py_float_repr(bounds[i - 1]),
                    trait_: str_repr(&age.traits()[i]),
                    cur: py_float_repr(bounds[i]),
                });
            }
        }
        let pairs: Vec<(Arc<str>, Arc<str>)> = (0..bounds.len() - 1)
            .map(|i| (age.traits()[i].clone(), age.traits()[i + 1].clone()))
            .collect();
        let rates = (0..bounds.len() - 1)
            .map(|i| ChainRate::Number(1.0 / ((bounds[i + 1] - bounds[i]) * unit)))
            .collect();
        TraitChain::new(age.clone(), pairs, Some(rates))
    }
}

/// A dense or sparse transition matrix over one property (`dest x source`).
#[derive(Clone, Debug)]
pub struct TraitMatrix {
    /// The property whose traits move.
    pub property: Property,
    /// `(K, K)` matrix, `dest x source`.
    pub matrix: NdArray,
}

impl TraitMatrix {
    /// Validate the shape and build.
    pub fn new(property: Property, matrix: NdArray) -> Result<Self> {
        let n = property.n_traits();
        if matrix.shape.as_slice() != [n, n] {
            return Err(ModelError::MatrixShape {
                property: str_repr(property.name()),
                n,
                got: shape_repr(&matrix.shape),
            });
        }
        Ok(TraitMatrix { property, matrix })
    }
}

/// How a flow moves along one property.
#[derive(Clone, Debug)]
pub enum Pairing {
    /// Explicit trait pairs.
    Chain(TraitChain),
    /// A transition matrix.
    Matrix(TraitMatrix),
}

impl Pairing {
    /// The property the pairing moves along.
    pub fn property(&self) -> &Property {
        match self {
            Pairing::Chain(c) => &c.property,
            Pairing::Matrix(m) => &m.property,
        }
    }
}

/// Concrete source/dest index pairs plus conservation weights and join roles (`EdgeArrays`).
#[derive(Clone, Debug)]
pub struct EdgeArrays {
    /// Source row per edge.
    pub src_idx: Vec<u32>,
    /// Destination row per edge.
    pub dest_idx: Vec<u32>,
    /// Static conservation weight per edge.
    pub weight: Vec<f64>,
    /// Static rate scale per edge.
    pub scale: Vec<f64>,
    /// Property roles.
    pub roles: EdgeRoles,
    /// The edges over the map.
    pub edge_map: EdgeMap,
    /// Run-time destination weights.
    pub dynamic_split: Option<DynamicSplit>,
}

impl EdgeArrays {
    /// Number of edges.
    pub fn n_edges(&self) -> usize {
        self.src_idx.len()
    }
}

/// True when any selected row of `col` has the property (`_property_present`).
pub(crate) fn property_present(pmap: &PropertyMap, rows: &[u32], col: usize) -> bool {
    rows.iter().any(|&r| pmap.code(r as usize, col) >= 0)
}

/// Raise if an unbound property would move people along an edge (`check_strict_pairing`).
pub fn check_strict_pairing(edge_map: &EdgeMap, bound: &BTreeSet<Arc<str>>) -> Result<()> {
    for prop in edge_map.pmap().properties() {
        if bound.contains(prop.name()) {
            continue;
        }
        if edge_map.moves_mask(PropRef::Prop(prop))?.iter().any(|&m| m) {
            return Err(ModelError::StrictPairing {
                name: str_repr(prop.name()),
            });
        }
    }
    Ok(())
}

fn expand_groups(
    pmap: &PropertyMap,
    src_idx: &[u32],
    dest_idx: &[u32],
    free_cols: &[usize],
    dest_only: &[Property],
    split: &StaticSplit,
) -> Result<(Vec<u32>, Vec<u32>, Vec<f64>)> {
    let key = |row: u32| -> Vec<i16> {
        free_cols
            .iter()
            .map(|&c| pmap.code(row as usize, c))
            .collect()
    };
    // Group ids in ascending key order (`np.unique(axis=0)`).
    let mut ids: BTreeMap<Vec<i16>, usize> = BTreeMap::new();
    for &r in src_idx.iter().chain(dest_idx) {
        ids.insert(key(r), 0);
    }
    for (i, v) in ids.values_mut().enumerate() {
        *v = i;
    }
    let n_groups = ids.len();
    let src_inv: Vec<usize> = src_idx.iter().map(|&r| ids[&key(r)]).collect();
    let dest_inv: Vec<usize> = dest_idx.iter().map(|&r| ids[&key(r)]).collect();
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n_groups];
    for (j, &g) in dest_inv.iter().enumerate() {
        members[g].push(j);
    }
    let mut has_src = vec![false; n_groups];
    for &g in &src_inv {
        has_src[g] = true;
    }
    if let Some(bad) = (0..n_groups).find(|&g| has_src[g] && members[g].is_empty()) {
        let bad_src = src_idx[src_inv.iter().position(|&g| g == bad).unwrap_or(0)];
        let names: Vec<&str> = free_cols
            .iter()
            .map(|&c| pmap.properties()[c].name())
            .collect();
        return Err(ModelError::NoDestinationMatch {
            label: str_repr(&pmap.label(bad_src as usize)),
            free: list_repr(&names),
        });
    }
    let weights = dest_weights_by_group(pmap, dest_idx, &dest_inv, n_groups, dest_only, split)?;
    let mut out_src = Vec::new();
    let mut out_dest = Vec::new();
    let mut out_weight = Vec::new();
    for (i, &s) in src_idx.iter().enumerate() {
        for &j in &members[src_inv[i]] {
            out_src.push(s);
            out_dest.push(dest_idx[j]);
            out_weight.push(weights[j]);
        }
    }
    Ok((out_src, out_dest, out_weight))
}

/// Pair source and dest compartments that agree on every free property (`identity_join`).
///
/// Binding names are the `Trait`/`IsIn` properties of the selectors plus `extra_bound`.
/// `Present`/`Absent` filter the selected sets but do not bind. The result is rejected by
/// `strict_pairing` if it would move people along an unbound property.
pub fn identity_join(
    pmap: &Arc<PropertyMap>,
    source: &Selector,
    dest: &Selector,
    extra_bound: &BTreeSet<Arc<str>>,
    split: Option<&SplitSpec>,
    scale: f64,
    strict_pairing: bool,
) -> Result<EdgeArrays> {
    let src_idx = pmap.select(source)?;
    let dest_idx = pmap.select(dest)?;
    if src_idx.is_empty() {
        return Err(ModelError::SourceNoMatch);
    }
    if dest_idx.is_empty() {
        return Err(ModelError::DestNoMatch);
    }
    let mut value_bound = source.values();
    value_bound.extend(dest.values());
    value_bound.extend(extra_bound.iter().cloned());
    let mut mentioned = source.properties();
    mentioned.extend(dest.properties());

    let mut free_cols = Vec::new();
    let mut dest_only: Vec<Property> = Vec::new();
    let mut src_only = BTreeSet::new();
    let mut paired = BTreeSet::new();
    for (col, prop) in pmap.properties().iter().enumerate() {
        let src_has = property_present(pmap, &src_idx, col);
        let dest_has = property_present(pmap, &dest_idx, col);
        if src_has && dest_has {
            paired.insert(prop.name_arc().clone());
        }
        if value_bound.contains(prop.name()) {
            continue;
        }
        if src_has && dest_has {
            // Present/Absent name a filter, not a pairing value: not a join key.
            if mentioned.contains(prop.name()) {
                continue;
            }
            free_cols.push(col);
        } else if dest_has {
            dest_only.push(prop.clone());
        } else if src_has {
            src_only.insert(prop.name_arc().clone());
        }
    }

    let split_n = validate_split(pmap, &dest_idx, &dest_only, split)?;
    let (out_src, out_dest, out_weight) = expand_groups(
        pmap,
        &src_idx,
        &dest_idx,
        &free_cols,
        &dest_only,
        &static_split(&split_n),
    )?;
    // Each source compartment's edges form one renormalisation group.
    let mut uniq = out_src.clone();
    uniq.sort_unstable();
    uniq.dedup();
    let src_group: Vec<u32> = out_src
        .iter()
        .map(|s| uniq.binary_search(s).unwrap_or(0) as u32)
        .collect();
    let dynamic_split = build_dynamic_split(pmap, &split_n, &out_dest, &src_group)?;
    let n = out_src.len();
    let roles = EdgeRoles {
        bound: value_bound,
        free: free_cols
            .iter()
            .map(|&c| pmap.properties()[c].name_arc().clone())
            .collect(),
        dest_only: dest_only.iter().map(|p| p.name_arc().clone()).collect(),
        src_only,
        paired,
    };
    let edge_map = EdgeMap::from_indices(
        pmap.clone(),
        Some(out_src.clone()),
        Some(out_dest.clone()),
        roles.clone(),
    )?;
    if strict_pairing {
        check_strict_pairing(&edge_map, &roles.bound)?;
    }
    Ok(EdgeArrays {
        src_idx: out_src,
        dest_idx: out_dest,
        weight: out_weight,
        scale: vec![scale; n],
        roles,
        edge_map,
        dynamic_split,
    })
}

fn merge_roles(parts: &[EdgeArrays]) -> EdgeRoles {
    let mut out = EdgeRoles::default();
    for p in parts {
        out.bound.extend(p.roles.bound.iter().cloned());
        out.free.extend(p.roles.free.iter().cloned());
        out.dest_only.extend(p.roles.dest_only.iter().cloned());
        out.src_only.extend(p.roles.src_only.iter().cloned());
        out.paired.extend(p.roles.paired.iter().cloned());
    }
    out
}

fn concat_edges(
    pmap: &Arc<PropertyMap>,
    parts: Vec<EdgeArrays>,
    strict_pairing: bool,
) -> Result<EdgeArrays> {
    if parts.is_empty() {
        return Err(ModelError::NoPairingEdges);
    }
    let src: Vec<u32> = parts
        .iter()
        .flat_map(|p| p.src_idx.iter().copied())
        .collect();
    let dest: Vec<u32> = parts
        .iter()
        .flat_map(|p| p.dest_idx.iter().copied())
        .collect();
    let weight: Vec<f64> = parts
        .iter()
        .flat_map(|p| p.weight.iter().copied())
        .collect();
    let scale: Vec<f64> = parts.iter().flat_map(|p| p.scale.iter().copied()).collect();
    let roles = merge_roles(&parts);
    let edge_map = EdgeMap::from_indices(
        pmap.clone(),
        Some(src.clone()),
        Some(dest.clone()),
        roles.clone(),
    )?;
    if strict_pairing {
        check_strict_pairing(&edge_map, &roles.bound)?;
    }
    let dynamic_split = concat_dynamic_splits(&parts)?;
    Ok(EdgeArrays {
        src_idx: src,
        dest_idx: dest,
        weight,
        scale,
        roles,
        edge_map,
        dynamic_split,
    })
}

/// Join per-part dynamic splits; groups stay per part (`_concat_dynamic_splits`).
fn concat_dynamic_splits(parts: &[EdgeArrays]) -> Result<Option<DynamicSplit>> {
    let Some(first) = parts.iter().find_map(|p| p.dynamic_split.as_ref()) else {
        return Ok(None);
    };
    let mut present: Vec<&DynamicSplit> = Vec::with_capacity(parts.len());
    for p in parts {
        match &p.dynamic_split {
            Some(d) if d.names == first.names => present.push(d),
            _ => return Err(ModelError::PairingSplitDisagree),
        }
    }
    // Re-index each part's codes onto the union of traits per property.
    let n_rows = first.names.len();
    let mut traits: Vec<Vec<Arc<str>>> = Vec::new();
    let mut values = Vec::new();
    for row in 0..n_rows {
        let mut order: Vec<Arc<str>> = Vec::new();
        let mut vals = Vec::new();
        for d in &present {
            for (t, v) in d.traits[row].iter().zip(&d.values[row]) {
                if !order.contains(t) {
                    order.push(t.clone());
                    vals.push(v.clone());
                }
            }
        }
        traits.push(order);
        values.push(vals);
    }
    let mut codes: Vec<Vec<i32>> = vec![Vec::new(); n_rows];
    let mut group = Vec::new();
    let mut singleton = Vec::new();
    let mut offset = 0_u32;
    for d in &present {
        for row in 0..n_rows {
            let remap: Vec<i32> = d.traits[row]
                .iter()
                .map(|t| traits[row].iter().position(|u| u == t).unwrap_or(0) as i32)
                .collect();
            codes[row].extend(
                d.codes[row]
                    .iter()
                    .map(|&c| if c >= 0 { remap[c as usize] } else { -1 }),
            );
        }
        group.extend(d.group.iter().map(|g| g + offset));
        singleton.extend(d.singleton.iter().copied());
        offset += d.n_groups;
    }
    Ok(Some(DynamicSplit {
        names: first.names.clone(),
        traits,
        values,
        codes: codes.into_iter().map(Vec::into_boxed_slice).collect(),
        group: group.into_boxed_slice(),
        n_groups: offset,
        singleton: singleton.into_boxed_slice(),
    }))
}

/// Identity-join, or a chain/matrix of identity-joins on one property (`join_with_pairing`).
pub fn join_with_pairing(
    pmap: &Arc<PropertyMap>,
    source: &Selector,
    dest: &Selector,
    pairing: Option<&Pairing>,
    split: Option<&SplitSpec>,
    strict_pairing: bool,
) -> Result<EdgeArrays> {
    let Some(pairing) = pairing else {
        return identity_join(
            pmap,
            source,
            dest,
            &BTreeSet::new(),
            split,
            1.0,
            strict_pairing,
        );
    };
    let extra: BTreeSet<Arc<str>> = BTreeSet::from([pairing.property().name_arc().clone()]);
    let mut parts = Vec::new();
    match pairing {
        Pairing::Chain(chain) => {
            for (i, (s, d)) in chain.pairs.iter().enumerate() {
                let src_sel = source.clone() & chain.property.sel(s)?;
                let dest_sel = dest.clone() & chain.property.sel(d)?;
                parts.push(identity_join(
                    pmap,
                    &src_sel,
                    &dest_sel,
                    &extra,
                    split,
                    chain.static_scale(i),
                    strict_pairing,
                )?);
            }
        }
        Pairing::Matrix(m) => {
            let traits = m.property.traits();
            let k = traits.len();
            for (dest_code, dest_name) in traits.iter().enumerate() {
                for (src_code, src_name) in traits.iter().enumerate() {
                    let value = m.matrix.data[dest_code * k + src_code];
                    if value == 0.0 {
                        continue;
                    }
                    let src_sel = source.clone() & m.property.sel(src_name)?;
                    let dest_sel = dest.clone() & m.property.sel(dest_name)?;
                    parts.push(identity_join(
                        pmap,
                        &src_sel,
                        &dest_sel,
                        &extra,
                        split,
                        value,
                        strict_pairing,
                    )?);
                }
            }
        }
    }
    concat_edges(pmap, parts, strict_pairing)
}
