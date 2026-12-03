//! Topological order of flows, capture metadata and the stage check
//! (`actualize.py:528-552`, `compiled.py:837-860`, spec section 4.2).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use summer4_expr::{FlowReduce, Node, NodeRef, StageKind};
use summer4_taxonomy::{Property, PropertyMap, list_repr, str_repr};

use crate::error::ModelError;
use crate::flow::FlowEdges;

type Result<T> = std::result::Result<T, ModelError>;

/// Flow names `flow` reads via `FlowRef`: rate, adjustments and split proportions
/// (`flow_rate_refs`).
pub fn flow_rate_refs(flow: &FlowEdges) -> BTreeSet<Arc<str>> {
    flow.roots().iter().flat_map(|r| r.flow_refs()).collect()
}

/// Order flows so every `FlowRef` target comes first (`topo_sort`): rounds of the ready flows,
/// each round sorted by name (byte order).
pub fn topo_sort(flows: Vec<FlowEdges>) -> Result<Vec<FlowEdges>> {
    let names: HashSet<Arc<str>> = flows.iter().map(|f| f.name.clone()).collect();
    let pending: HashMap<Arc<str>, BTreeSet<Arc<str>>> = flows
        .iter()
        .map(|f| (f.name.clone(), flow_rate_refs(f)))
        .collect();
    for f in &flows {
        let unknown: Vec<&str> = pending[&f.name]
            .iter()
            .filter(|d| !names.contains(*d))
            .map(|d| &**d)
            .collect();
        if !unknown.is_empty() {
            return Err(ModelError::UnknownFlowRefs {
                flow: str_repr(&f.name),
                unknown: list_repr(&unknown),
            });
        }
    }
    let mut by_name: HashMap<Arc<str>, FlowEdges> =
        flows.into_iter().map(|f| (f.name.clone(), f)).collect();
    let mut remaining: BTreeSet<Arc<str>> = names.into_iter().collect();
    let mut ordered = Vec::with_capacity(by_name.len());
    while !remaining.is_empty() {
        // `remaining` iterates in byte order, so `ready` is already sorted.
        let ready: Vec<Arc<str>> = remaining
            .iter()
            .filter(|n| pending[*n].is_disjoint(&remaining))
            .cloned()
            .collect();
        if ready.is_empty() {
            let names: Vec<&str> = remaining.iter().map(|n| &**n).collect();
            return Err(ModelError::CyclicFlowRefs {
                names: list_repr(&names),
            });
        }
        for n in ready {
            remaining.remove(&n);
            if let Some(f) = by_name.remove(&n) {
                ordered.push(f);
            }
        }
    }
    Ok(ordered)
}

/// Any flow root of stage `Post` is an error (`flow '<name>' rate depends on a post-solve
/// output`); only reachable from dynamically built trees.
pub fn check_flow_stages(flows: &[FlowEdges]) -> Result<()> {
    for f in flows {
        if f.roots()
            .iter()
            .any(|r| summer4_expr::stage(r) == StageKind::Post)
        {
            return Err(ModelError::PostStageFlow {
                flow: f.name.to_string(),
            });
        }
    }
    Ok(())
}

/// A named capture: a grouped value stashed during the step (`Capture` node or a force of
/// infection).
#[derive(Clone, Debug)]
pub struct CaptureInfo {
    /// Capture name.
    pub name: Arc<str>,
    /// The property the captured value is grouped by, if any.
    pub over: Option<Property>,
    /// The capturing node.
    pub node: NodeRef,
}

/// The property `node`'s value is grouped by, read syntactically (`_infer_over`).
pub fn infer_over(node: &Node, pmap: &PropertyMap) -> Result<Option<Property>> {
    Ok(match node {
        Node::TableInterp { over, .. } => Some(over.clone()),
        Node::HermiteInterp {
            over: Some(over), ..
        } => Some(over.clone()),
        Node::Reduce { group_by: None, .. } => None,
        Node::Reduce {
            group_by: Some(name),
            ..
        } => Some(pmap.get_property(name)?.clone()),
        Node::FlowRef {
            reduce: FlowReduce::SumBy(name),
            ..
        } => Some(pmap.get_property(name)?.clone()),
        Node::FlowRef { .. }
        | Node::Time
        | Node::Const(_)
        | Node::Param(_)
        | Node::State
        | Node::ArrayConst(_) => None,
        Node::Foi(f) if f.group_by.is_some() => f.group_by.clone(),
        _ => {
            for c in node.children() {
                if let Some(p) = infer_over(c, pmap)? {
                    return Ok(Some(p));
                }
            }
            None
        }
    })
}

fn walk_captures(
    node: &NodeRef,
    pmap: &PropertyMap,
    out: &mut Vec<CaptureInfo>,
    seen: &mut HashSet<*const Node>,
) -> Result<()> {
    if !seen.insert(Arc::as_ptr(node)) {
        return Ok(());
    }
    let found = match &**node {
        Node::Capture { name, inner } => Some((name.clone(), infer_over(inner, pmap)?)),
        Node::Foi(f) => Some((f.name.clone(), f.group_by.clone())),
        _ => None,
    };
    if let Some((name, over)) = found {
        match out.iter().find(|c| c.name == name) {
            Some(existing) if existing.node != *node => {
                return Err(ModelError::DuplicateCapture {
                    name: str_repr(&name),
                });
            }
            Some(_) => {}
            None => out.push(CaptureInfo {
                name,
                over,
                node: node.clone(),
            }),
        }
    }
    for c in node.children() {
        walk_captures(c, pmap, out, seen)?;
    }
    Ok(())
}

/// Capture metadata over flows in topological order, in first-sight order: rate, adjustment
/// values and transform arguments, split proportions (`_collect_capture_meta`). Two different
/// nodes with one capture name are an error (break N8; summer4 keeps the last).
pub fn collect_captures(flows: &[FlowEdges], pmap: &PropertyMap) -> Result<Vec<CaptureInfo>> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for f in flows {
        for root in f.roots() {
            walk_captures(root, pmap, &mut out, &mut seen)?;
        }
    }
    Ok(out)
}
