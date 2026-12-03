//! Resolve declared flows against a property map into typed edge arrays (`actualize.py`).

use std::collections::BTreeSet;
use std::sync::Arc;

use summer4_expr::{FlowReduce, Node};
use summer4_taxonomy::{
    EdgeMap, EdgeRoles, EdgeSelector, FlowWhere, PropRef, PropertyMap, Selector, Side, str_repr,
};

use crate::adjust::{Adjustment, canonical_adjustments};
use crate::error::ModelError;
use crate::flow::{EntryFlow, ExitFlow, Flow, FlowEdges, FlowKind, PairCodes, TransitionFlow};
use crate::join::{Pairing, join_with_pairing, property_present};
use crate::split::{
    DynamicSplit, SplitSpec, build_dynamic_split, group_weights, static_split, validate_split,
};

type Result<T> = std::result::Result<T, ModelError>;

/// Level of a `TraitChain` rate expression's adjustment: before every `Overwrite`
/// (`CHAIN_RATE_PRECEDENCE`).
pub const CHAIN_RATE_PRECEDENCE: i32 = -1;

fn contains_side(sel: &EdgeSelector, side: Side) -> bool {
    match sel {
        EdgeSelector::Source(_) => side == Side::Source,
        EdgeSelector::Dest(_) => side == Side::Dest,
        EdgeSelector::Everything | EdgeSelector::Nothing => false,
        EdgeSelector::And(a, b) | EdgeSelector::Or(a, b) => {
            contains_side(a, side) || contains_side(b, side)
        }
        EdgeSelector::Not(a) => contains_side(a, side),
    }
}

/// `(side, inner)` for each `Source`/`Dest` node of `sel`, left to right.
fn iter_polarized(sel: &EdgeSelector, out: &mut Vec<(Side, Selector)>) {
    match sel {
        EdgeSelector::Source(s) => out.push((Side::Source, s.clone())),
        EdgeSelector::Dest(s) => out.push((Side::Dest, s.clone())),
        EdgeSelector::Everything | EdgeSelector::Nothing => {}
        EdgeSelector::And(a, b) | EdgeSelector::Or(a, b) => {
            iter_polarized(a, out);
            iter_polarized(b, out);
        }
        EdgeSelector::Not(a) => iter_polarized(a, out),
    }
}

fn side_name(side: Side) -> &'static str {
    match side {
        Side::Source => "source",
        Side::Dest => "dest",
    }
}

fn where_repr(w: &FlowWhere) -> String {
    match w {
        FlowWhere::Compartment(s) => s.py_repr(),
        FlowWhere::Edge(e) => e.py_repr(),
    }
}

fn adj_repr(adj: &Adjustment) -> String {
    let w = adj
        .where_of()
        .map_or_else(|| "None".to_string(), where_repr);
    match adj {
        Adjustment::Multiply { value, .. } => {
            format!("Multiply({}, where={w})", value.node().py_repr())
        }
        Adjustment::Overwrite { value, .. } => {
            format!("Overwrite({}, where={w})", value.node().py_repr())
        }
        Adjustment::Transform { .. } => format!("Transform(..., where={w})"),
    }
}

fn wrap(sel: Selector, side: Side) -> EdgeSelector {
    match side {
        Side::Source => EdgeSelector::Source(sel),
        Side::Dest => EdgeSelector::Dest(sel),
    }
}

/// Wrap a polarity-free `where` in `Source` or `Dest` (`_polarize_where`).
///
/// A property this flow's `split=` introduces is absent on the source, so a bare trait of it
/// selects the destination. Every other bare trait keeps `default_side`. A mix such as
/// `age["young"] & clinical[c]` is polarized one subtree at a time.
fn polarize(sel: &Selector, default_side: Side, split_props: &BTreeSet<Arc<str>>) -> EdgeSelector {
    if split_props.is_empty() || default_side == Side::Dest {
        return wrap(sel.clone(), default_side);
    }
    let props = sel.properties();
    if !props.is_empty() && props.is_subset(split_props) {
        return EdgeSelector::Dest(sel.clone());
    }
    if props.is_disjoint(split_props) {
        return wrap(sel.clone(), default_side);
    }
    match sel {
        Selector::And(l, r) => EdgeSelector::And(
            Box::new(polarize(l, default_side, split_props)),
            Box::new(polarize(r, default_side, split_props)),
        ),
        Selector::Or(l, r) => EdgeSelector::Or(
            Box::new(polarize(l, default_side, split_props)),
            Box::new(polarize(r, default_side, split_props)),
        ),
        Selector::Not(i) => EdgeSelector::Not(Box::new(polarize(i, default_side, split_props))),
        _ => wrap(sel.clone(), default_side),
    }
}

type Masks = Vec<Option<Box<[bool]>>>;

/// Bind each adjustment's `where` to an edge mask (`_bind_adjust_masks`).
fn bind_adjust_masks(
    adjust: &[Adjustment],
    edge_map: &EdgeMap,
    default_side: Side,
    name: &str,
    split_props: &BTreeSet<Arc<str>>,
) -> Result<Masks> {
    let mut masks = Vec::with_capacity(adjust.len());
    for adj in adjust {
        let Some(w) = adj.where_of() else {
            masks.push(None);
            continue;
        };
        let sel = match w {
            FlowWhere::Edge(e) => e.clone(),
            FlowWhere::Compartment(s) => polarize(s, default_side, split_props),
        };
        if edge_map.dest_idx().is_none() && contains_side(&sel, Side::Dest) {
            return Err(ModelError::DestOnFlowWithoutDest);
        }
        if edge_map.src_idx().is_none() && contains_side(&sel, Side::Source) {
            return Err(ModelError::SourceOnFlowWithoutSource);
        }
        let mask = edge_map.mask(&sel)?;
        if !mask.iter().any(|&m| m) {
            let mut sides = Vec::new();
            iter_polarized(&sel, &mut sides);
            for (side, inner) in sides {
                for prop in inner.properties() {
                    let codes = edge_map.side_codes(PropRef::Name(&prop), side)?;
                    if codes.iter().all(|&c| c < 0) {
                        return Err(ModelError::AdjustNeverApplies {
                            where_repr: where_repr(w),
                            flow: str_repr(name),
                            prop: str_repr(&prop),
                            side: side_name(side),
                        });
                    }
                }
            }
        }
        masks.push(Some(mask.into_boxed_slice()));
    }
    Ok(masks)
}

type LevelGroup<'a> = Vec<(&'a Adjustment, &'a Option<Box<[bool]>>)>;

/// Raise if two same-level `Overwrite` masks share an edge (`_check_overwrite_overlap`).
fn check_overwrite_overlap(adjust: &[Adjustment], masks: &Masks, edge_map: &EdgeMap) -> Result<()> {
    let mut levels: Vec<i32> = Vec::new();
    let mut by_level: Vec<LevelGroup<'_>> = Vec::new();
    for (adj, mask) in adjust.iter().zip(masks) {
        if !adj.is_overwrite() {
            continue;
        }
        let level = adj.level();
        match levels.iter().position(|&l| l == level) {
            Some(i) => by_level[i].push((adj, mask)),
            None => {
                levels.push(level);
                by_level.push(vec![(adj, mask)]);
            }
        }
    }
    let n = edge_map.n_edges();
    let labels = edge_map.labels();
    let at = |m: &Option<Box<[bool]>>, e: usize| m.as_ref().is_none_or(|b| b[e]);
    for items in &by_level {
        for i in 0..items.len() {
            for j in (i + 1)..items.len() {
                let overlap: Vec<usize> = (0..n)
                    .filter(|&e| at(items[i].1, e) && at(items[j].1, e))
                    .take(5)
                    .collect();
                if overlap.is_empty() {
                    continue;
                }
                let edges: Vec<&str> = overlap.iter().map(|&e| labels[e].as_str()).collect();
                return Err(ModelError::OverlappingOverwrite {
                    left: adj_repr(items[i].0),
                    right: adj_repr(items[j].0),
                    edges: edges.join(", "),
                });
            }
        }
    }
    Ok(())
}

/// The property an entry flow's destinations are grouped by, read syntactically from the rate
/// (`_sum_over_property_name`; kept exactly for parity, break N3).
pub fn entry_group_property(node: &Node) -> Option<Arc<str>> {
    match node {
        Node::FlowRef {
            reduce: FlowReduce::SumBy(p),
            ..
        } => Some(p.clone()),
        Node::Reduce { group_by, .. } => group_by.clone(),
        Node::Capture { inner, .. } => entry_group_property(inner),
        Node::Binary { lhs, rhs, .. } => {
            entry_group_property(lhs).or_else(|| entry_group_property(rhs))
        }
        Node::Foi(f) => f.group_by.as_ref().map(|p| p.name_arc().clone()),
        _ => None,
    }
}

/// Roles of an exit (`source`) or entry flow (`_side_roles`).
fn side_roles(
    pmap: &PropertyMap,
    rows: &[u32],
    bound: BTreeSet<Arc<str>>,
    source: bool,
) -> EdgeRoles {
    let leftover: BTreeSet<Arc<str>> = pmap
        .properties()
        .iter()
        .enumerate()
        .filter(|(c, p)| property_present(pmap, rows, *c) && !bound.contains(p.name()))
        .map(|(_, p)| p.name_arc().clone())
        .collect();
    let mut roles = EdgeRoles {
        bound,
        ..EdgeRoles::default()
    };
    if source {
        roles.src_only = leftover;
    } else {
        roles.dest_only = leftover;
    }
    roles
}

/// Entry edges: destination rows, weights per group, and the dynamic split (`_entry_indices`).
fn entry_indices(
    pmap: &PropertyMap,
    dest: &Selector,
    split: Option<&SplitSpec>,
    group_by: Option<&str>,
) -> Result<(Vec<u32>, Vec<f64>, Option<DynamicSplit>)> {
    let dest_idx = pmap.select(dest)?;
    if dest_idx.is_empty() {
        return Err(ModelError::DestNoMatch);
    }
    let dest_only: Vec<_> = pmap
        .properties()
        .iter()
        .enumerate()
        .filter(|(c, p)| Some(p.name()) != group_by && property_present(pmap, &dest_idx, *c))
        .map(|(_, p)| p.clone())
        .collect();
    let split_n = validate_split(pmap, &dest_idx, &dest_only, split)?;
    let stat = static_split(&split_n);
    let n = dest_idx.len();
    let mut group = vec![0_u32; n];
    let weights = match group_by {
        None => group_weights(pmap, &dest_idx, &dest_only, &stat)?,
        Some(name) => {
            let prop = pmap.get_property(name)?;
            let col = pmap.column_index(PropRef::Name(name))?;
            let codes: Vec<i16> = dest_idx
                .iter()
                .map(|&d| pmap.code(d as usize, col))
                .collect();
            if codes.iter().any(|&c| c < 0) {
                return Err(ModelError::CannotSumBy {
                    prop: str_repr(prop.name()),
                });
            }
            let uniq: BTreeSet<i16> = codes.iter().copied().collect();
            let uniq: Vec<i16> = uniq.into_iter().collect();
            let mut weights = vec![0.0; n];
            for (gi, u) in uniq.iter().enumerate() {
                let rows: Vec<usize> = (0..n).filter(|&j| codes[j] == *u).collect();
                let members: Vec<u32> = rows.iter().map(|&j| dest_idx[j]).collect();
                let w = group_weights(pmap, &members, &dest_only, &stat)?;
                for (&j, wj) in rows.iter().zip(w) {
                    weights[j] = wj;
                    group[j] = gi as u32;
                }
            }
            weights
        }
    };
    let dynamic = build_dynamic_split(pmap, &split_n, &dest_idx, &group)?;
    Ok((dest_idx, weights, dynamic))
}

fn pair_codes(
    pmap: &PropertyMap,
    pairing: Option<&Pairing>,
    src: &[u32],
    dest: &[u32],
) -> Result<Option<PairCodes>> {
    let Some(Pairing::Matrix(m)) = pairing else {
        return Ok(None);
    };
    let col = pmap.column_index(PropRef::Prop(&m.property))?;
    let get = |rows: &[u32]| -> Box<[u32]> {
        rows.iter()
            .map(|&r| pmap.code(r as usize, col).max(0) as u32)
            .collect()
    };
    Ok(Some(PairCodes {
        src: get(src),
        dest: get(dest),
        k: m.property.n_traits() as u32,
    }))
}

fn actualize_transition(
    f: &TransitionFlow,
    pmap: &Arc<PropertyMap>,
    strict_pairing: bool,
) -> Result<FlowEdges> {
    let edges = join_with_pairing(
        pmap,
        &f.source,
        &f.dest,
        f.pairing.as_ref(),
        f.split.as_ref(),
        strict_pairing,
    )?;
    let pair = pair_codes(pmap, f.pairing.as_ref(), &edges.src_idx, &edges.dest_idx)?;
    let mut declared = Vec::new();
    if let Some(Pairing::Chain(chain)) = &f.pairing {
        for (rate, sel) in chain.rate_adjustments()? {
            declared.push(
                Adjustment::multiply(rate)
                    .where_edges(sel)
                    .with_precedence(CHAIN_RATE_PRECEDENCE),
            );
        }
    }
    declared.extend(f.adjust.iter().cloned());
    let adjust = canonical_adjustments(declared);
    let split_props = f
        .split
        .as_ref()
        .map(SplitSpec::property_names)
        .unwrap_or_default();
    let masks = bind_adjust_masks(
        &adjust,
        &edges.edge_map,
        Side::Source,
        &f.name,
        &split_props,
    )?;
    check_overwrite_overlap(&adjust, &masks, &edges.edge_map)?;
    Ok(FlowEdges {
        name: f.name.clone(),
        kind: FlowKind::Transition,
        src_idx: Some(edges.src_idx.into_boxed_slice()),
        dest_idx: Some(edges.dest_idx.into_boxed_slice()),
        weight: edges.weight.into_boxed_slice(),
        scale: edges.scale.into_boxed_slice(),
        rate: f.rate.node().clone(),
        absolute: f.absolute,
        adjust,
        adjust_masks: masks,
        edge_map: edges.edge_map,
        pair,
        dynamic_split: edges.dynamic_split,
    })
}

fn actualize_exit(f: &ExitFlow, pmap: &Arc<PropertyMap>) -> Result<FlowEdges> {
    let src_idx = pmap.select(&f.source)?;
    if src_idx.is_empty() {
        return Err(ModelError::SourceNoMatch);
    }
    let n = src_idx.len();
    let roles = side_roles(pmap, &src_idx, f.source.values(), true);
    let edge_map = EdgeMap::from_indices(pmap.clone(), Some(src_idx.clone()), None, roles)?;
    let adjust = canonical_adjustments(f.adjust.clone());
    let masks = bind_adjust_masks(&adjust, &edge_map, Side::Source, &f.name, &BTreeSet::new())?;
    check_overwrite_overlap(&adjust, &masks, &edge_map)?;
    Ok(FlowEdges {
        name: f.name.clone(),
        kind: FlowKind::Exit,
        src_idx: Some(src_idx.into_boxed_slice()),
        dest_idx: None,
        weight: vec![1.0; n].into_boxed_slice(),
        scale: vec![1.0; n].into_boxed_slice(),
        rate: f.rate.node().clone(),
        absolute: f.absolute,
        adjust,
        adjust_masks: masks,
        edge_map,
        pair: None,
        dynamic_split: None,
    })
}

fn actualize_entry(f: &EntryFlow, pmap: &Arc<PropertyMap>) -> Result<FlowEdges> {
    let group = entry_group_property(f.rate.node());
    let (dest_idx, weights, dynamic_split) =
        entry_indices(pmap, &f.dest, f.split.as_ref(), group.as_deref())?;
    let n = dest_idx.len();
    let roles = side_roles(pmap, &dest_idx, f.dest.values(), false);
    let edge_map = EdgeMap::from_indices(pmap.clone(), None, Some(dest_idx.clone()), roles)?;
    let adjust = canonical_adjustments(f.adjust.clone());
    let masks = bind_adjust_masks(&adjust, &edge_map, Side::Dest, &f.name, &BTreeSet::new())?;
    check_overwrite_overlap(&adjust, &masks, &edge_map)?;
    Ok(FlowEdges {
        name: f.name.clone(),
        kind: FlowKind::Entry,
        src_idx: None,
        dest_idx: Some(dest_idx.into_boxed_slice()),
        weight: weights.into_boxed_slice(),
        scale: vec![1.0; n].into_boxed_slice(),
        rate: f.rate.node().clone(),
        absolute: true,
        adjust,
        adjust_masks: masks,
        edge_map,
        pair: None,
        dynamic_split,
    })
}

/// Resolve `flow` to typed edge arrays against `pmap` (`actualize`).
pub fn actualize(flow: &Flow, pmap: &Arc<PropertyMap>, strict_pairing: bool) -> Result<FlowEdges> {
    match flow {
        Flow::Transition(f) => actualize_transition(f, pmap, strict_pairing),
        Flow::Exit(f) => actualize_exit(f, pmap),
        Flow::Entry(f) => actualize_entry(f, pmap),
    }
}
