//! Accumulator planning (card X1; spec cumulative-outputs.md section 3.2), a child module of
//! [`super`].
//!
//! Every distinct `FlowCumulative` request of a save plan becomes a slice of hidden accumulator
//! states `acc`, whose derivative is a `SegmentSum` of the flow's per-edge mass. Requests over
//! one flow whose kept edges are pairwise disjoint share one block (one `SegmentSum`).

use std::sync::Arc;

use summer4_expr::post::Quantity;
use summer4_taxonomy::{PropRef, PropertyMap, str_repr};

use super::Result;
use crate::error::ModelError;
use crate::model::ActualizedModel;
use crate::save::{SaveAxis, SavePlan};

/// One `SegmentSum` group of accumulators.
#[derive(Clone, Debug)]
pub(crate) struct AccBlock {
    /// Per flow: its position in `am.flows` and one output id per edge (`-1`: not kept).
    pub flows: Vec<(usize, Vec<i32>)>,
    /// Number of accumulators the block owns.
    pub n_out: usize,
    /// Offset of the block in the accumulator vector.
    pub offset: usize,
}

/// The accumulators of a save plan.
#[derive(Clone, Debug, Default)]
pub(crate) struct AccPlan {
    /// Total number of accumulator states.
    pub n_acc: usize,
    /// The blocks, in order of first use.
    pub blocks: Vec<AccBlock>,
    /// Per distinct quantity: it, its offset in `acc`, its width and its save axis.
    pub quantities: Vec<(Quantity, usize, usize, SaveAxis)>,
}

/// A block while merging.
struct Building {
    flows: Vec<(usize, Vec<i32>)>,
    n_out: usize,
    /// The one flow position every member is over (`None` for a multi-flow block).
    single: Option<usize>,
    used: Vec<bool>,
}

/// Plan the accumulators of `plan` (spec section 3.2).
pub(crate) fn plan_accumulators(am: &ActualizedModel, plan: &SavePlan) -> Result<AccPlan> {
    // Distinct quantities in order of first appearance.
    let mut distinct: Vec<&Quantity> = Vec::new();
    for r in plan.requests.values() {
        if matches!(r.what, Quantity::FlowCumulative { .. }) && !distinct.contains(&&r.what) {
            distinct.push(&r.what);
        }
    }
    let mut blocks: Vec<Building> = Vec::new();
    // Per quantity: block index, shift within the block, width, axis.
    let mut placed: Vec<(usize, usize, usize, SaveAxis)> = Vec::new();
    for q in &distinct {
        let Quantity::FlowCumulative {
            flows,
            where_,
            group_by,
            total,
        } = q
        else {
            unreachable!("filtered above")
        };
        if flows.len() > 1 && group_by.is_none() && !*total {
            return Err(ModelError::CumulativeFlows {
                flows: flows
                    .iter()
                    .map(|f| f.to_string())
                    .collect::<Vec<_>>()
                    .join(", "),
            });
        }
        let mut per_flow: Vec<(usize, Vec<i32>)> = Vec::new();
        let mut n_out = 0;
        let mut axis = None;
        for name in flows.iter() {
            let pos = am
                .flows
                .iter()
                .position(|f| f.name == *name)
                .ok_or_else(|| ModelError::FlowNotSaved {
                    name: str_repr(name),
                })?;
            let fe = &am.flows[pos];
            let e_n = fe.n_edges();
            let kept: Vec<u32> = match where_ {
                Some(w) => fe.edge_map.select(w)?,
                None => (0..e_n as u32).collect(),
            };
            let mut ids = vec![-1i32; e_n];
            if let Some((p, side)) = group_by {
                let gi = fe.edge_map.group_ids(&[PropRef::Name(p.name())], *side)?;
                for &e in &kept {
                    ids[e as usize] = gi.ids[e as usize];
                }
                n_out = p.n_traits();
                axis = Some(SaveAxis::Group(Arc::new(PropertyMap::from_property(p))));
            } else if *total {
                for &e in &kept {
                    ids[e as usize] = 0;
                }
                n_out = 1;
                axis = Some(SaveAxis::Scalar);
            } else {
                for (i, &e) in kept.iter().enumerate() {
                    ids[e as usize] = i as i32;
                }
                n_out = kept.len();
                axis = Some(SaveAxis::Edges {
                    flow: name.clone(),
                    rows: where_.as_ref().map(|_| kept.clone().into()),
                });
            }
            per_flow.push((pos, ids));
        }
        if n_out == 0 {
            return Err(ModelError::EmptyCumulative {
                flows: flows
                    .iter()
                    .map(|f| f.to_string())
                    .collect::<Vec<_>>()
                    .join(", "),
            });
        }
        let axis = axis.expect("a FlowCumulative names at least one flow");
        // Merge into an open single-flow block with disjoint kept edges, else open a block.
        let mut target = None;
        if per_flow.len() == 1 {
            let (pos, ids) = &per_flow[0];
            target = blocks.iter().position(|b| {
                b.single == Some(*pos)
                    && ids.iter().zip(&b.used).all(|(&id, &used)| id < 0 || !used)
            });
        }
        match target {
            Some(bi) => {
                let b = &mut blocks[bi];
                let shift = b.n_out;
                let (_, ids) = &per_flow[0];
                for (e, &id) in ids.iter().enumerate() {
                    if id >= 0 {
                        b.flows[0].1[e] = id + shift as i32;
                        b.used[e] = true;
                    }
                }
                b.n_out += n_out;
                placed.push((bi, shift, n_out, axis));
            }
            None => {
                let single = (per_flow.len() == 1).then(|| per_flow[0].0);
                let used = if per_flow.len() == 1 {
                    per_flow[0].1.iter().map(|&i| i >= 0).collect()
                } else {
                    Vec::new()
                };
                blocks.push(Building {
                    flows: per_flow,
                    n_out,
                    single,
                    used,
                });
                placed.push((blocks.len() - 1, 0, n_out, axis));
            }
        }
    }
    let mut out_blocks = Vec::with_capacity(blocks.len());
    let mut offset = 0;
    for b in blocks {
        out_blocks.push(AccBlock {
            flows: b.flows,
            n_out: b.n_out,
            offset,
        });
        offset += b.n_out;
    }
    let quantities = distinct
        .into_iter()
        .zip(placed)
        .map(|(q, (bi, shift, width, axis))| {
            (q.clone(), out_blocks[bi].offset + shift, width, axis)
        })
        .collect();
    Ok(AccPlan {
        n_acc: offset,
        blocks: out_blocks,
        quantities,
    })
}
