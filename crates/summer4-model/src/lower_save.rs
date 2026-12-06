//! Lowering of save requests onto the step tape (card M5a; spec section 2.4,
//! `compiled.py:1483` and `results/eval.py:128-249`), a child module of [`super`].
//!
//! Each request appends instructions after the `dy` block, sharing the CSE emitter and memo with
//! the rest of the step tape, and records its slot, width and axis in a [`SaveSlot`].

use std::sync::Arc;

use summer4_expr::error::shape_repr;
use summer4_expr::post::Quantity;
use summer4_expr::{BinaryOp, ExprError, Kind, StageKind};
use summer4_taxonomy::{PropRef, Property, PropertyMap, Side, str_repr};

use super::{Lowerer, Result};
use crate::error::ModelError;
use crate::save::{SaveAxis, SaveSlot, capture_axis};
use crate::tape::Slot;

impl Lowerer<'_> {
    /// Lower one request; `offset` is its position in the save vector.
    pub(super) fn lower_save(&mut self, q: &Quantity, offset: usize) -> Result<SaveSlot> {
        let (slot, axis) = match q {
            Quantity::Compartments { where_, group_by } => {
                self.save_compartments(where_.as_ref(), group_by.as_ref())?
            }
            Quantity::FlowMass {
                flows,
                where_,
                group_by,
            } => self.save_flow_mass(flows, where_.as_ref(), group_by.as_ref())?,
            Quantity::FlowCumulative { .. } => {
                let acc = self
                    .acc
                    .expect("a plan with cumulative requests has accumulators");
                let plan = self.acc_plan.expect("accumulators have a plan");
                let (_, off, width, axis) = plan
                    .quantities
                    .iter()
                    .find(|(c, ..)| c == q)
                    .expect("every cumulative request is planned");
                (
                    Slot {
                        off: acc.off + *off as u32,
                        len: *width as u32,
                    },
                    axis.clone(),
                )
            }
            Quantity::GroupedOutput(name) => {
                let Some((kind, slot)) = self.captures.get(name) else {
                    let mut known: Vec<&str> = self.captures.keys().map(|k| &**k).collect();
                    known.sort_unstable();
                    return Err(ModelError::GroupedOutputUnknown {
                        name: str_repr(name),
                        known: if known.is_empty() {
                            "(none)".into()
                        } else {
                            known.join(", ")
                        },
                    });
                };
                (*slot, capture_axis(kind))
            }
            Quantity::SavedExpr { expr, over } => {
                if summer4_expr::stage(expr) == StageKind::Post {
                    return Err(ExprError::StageMismatch {
                        found: StageKind::Post,
                        wanted: StageKind::Step,
                    }
                    .into());
                }
                let v = self.lower(expr)?;
                let slot = self.step_slot(&v);
                let axis = match &v.kind {
                    Kind::Scalar => SaveAxis::Scalar,
                    Kind::Grouped(p) => {
                        if over.as_ref().map(|o| o.name()) != Some(p.name()) {
                            return Err(ModelError::SavedExprOver {
                                prop: str_repr(p.name()),
                                over: over
                                    .as_ref()
                                    .map_or("none".to_string(), |o| o.name().to_string()),
                                prop_name: p.name().to_string(),
                            });
                        }
                        SaveAxis::Prop(p.clone())
                    }
                    k => {
                        let shape = match k {
                            Kind::Array(s) => shape_repr(s),
                            k => shape_repr(&[self.kind_len(k)]),
                        };
                        return Err(ModelError::SavedExprShape { shape });
                    }
                };
                (slot, axis)
            }
            _ => unimplemented!("unknown save quantity"),
        };
        Ok(SaveSlot {
            slot,
            width: slot.n(),
            offset,
            axis,
        })
    }

    fn save_compartments(
        &mut self,
        where_: Option<&summer4_taxonomy::Selector>,
        group_by: Option<&Property>,
    ) -> Result<(Slot, SaveAxis)> {
        let pmap = self.am.pmap.clone();
        let mut x = self.y_slot;
        let mut rows: Option<Vec<u32>> = None;
        if let Some(w) = where_ {
            let idx = pmap.select(w)?;
            let id = self.step.idx_pool(&idx);
            x = self.step.gather(x, id, idx.len());
            rows = Some(idx);
        }
        match group_by {
            Some(g) => {
                let gi = pmap.group_ids(&[PropRef::Name(g.name())])?;
                let ids: Vec<i32> = match &rows {
                    Some(r) => r.iter().map(|&i| gi.ids[i as usize]).collect(),
                    None => gi.ids,
                };
                let ids = self.step.codes_pool(&ids);
                let out = self.step.segment_sum(x, ids, g.n_traits());
                Ok((
                    out,
                    SaveAxis::Group(Arc::new(PropertyMap::from_property(g))),
                ))
            }
            None => {
                let map = match &rows {
                    Some(r) => Arc::new(pmap.take(r)?),
                    None => pmap,
                };
                Ok((x, SaveAxis::Compartments(map)))
            }
        }
    }

    fn save_flow_mass(
        &mut self,
        flows: &[Arc<str>],
        where_: Option<&summer4_taxonomy::EdgeSelector>,
        group_by: Option<&(Property, Side)>,
    ) -> Result<(Slot, SaveAxis)> {
        let am = self.am;
        let mut acc: Option<Slot> = None;
        let mut first: Option<(Arc<str>, Option<Vec<u32>>, EdgeEnds)> = None;
        for name in flows {
            let pos = am
                .flows
                .iter()
                .position(|f| f.name == *name)
                .ok_or_else(|| ModelError::FlowNotSaved {
                    name: str_repr(name),
                })?;
            let fe = &am.flows[pos];
            let mut m = self.mass[pos];
            let mut rows: Option<Vec<u32>> = None;
            if let Some(w) = where_ {
                let idx = fe.edge_map.select(w)?;
                let id = self.step.idx_pool(&idx);
                m = self.step.gather(m, id, idx.len());
                rows = Some(idx);
            }
            let piece = match group_by {
                Some((p, side)) => {
                    let gi = fe.edge_map.group_ids(&[PropRef::Name(p.name())], *side)?;
                    let ids: Vec<i32> = match &rows {
                        Some(r) => r.iter().map(|&i| gi.ids[i as usize]).collect(),
                        None => gi.ids,
                    };
                    let ids = self.step.codes_pool(&ids);
                    self.step.segment_sum(m, ids, p.n_traits())
                }
                None => {
                    // Ungrouped pieces must select the same (src, dest) rows.
                    let pick = |v: Option<&[u32]>| {
                        v.map(|v| match &rows {
                            Some(r) => r.iter().map(|&i| v[i as usize]).collect::<Vec<u32>>(),
                            None => v.to_vec(),
                        })
                    };
                    let ends = (pick(fe.edge_map.src_idx()), pick(fe.edge_map.dest_idx()));
                    match &first {
                        Some((a, _, e0)) if *e0 != ends => {
                            return Err(ModelError::FlowMassDims {
                                a: str_repr(a),
                                b: str_repr(name),
                            });
                        }
                        Some(_) => {}
                        None => first = Some((name.clone(), rows.clone(), ends)),
                    }
                    m
                }
            };
            acc = Some(match acc {
                None => piece,
                Some(a) => self.step.binary(BinaryOp::Add, a, piece),
            });
        }
        let slot = acc.expect("a FlowMass names at least one flow");
        let axis = match group_by {
            Some((p, _)) => SaveAxis::Group(Arc::new(PropertyMap::from_property(p))),
            None => {
                let (flow, rows, _) = first.expect("ungrouped flow mass has a first piece");
                SaveAxis::Edges {
                    flow,
                    rows: rows.map(|r| r.into()),
                }
            }
        };
        Ok((slot, axis))
    }
}

/// The `(src, dest)` rows of the selected edges.
type EdgeEnds = (Option<Vec<u32>>, Option<Vec<u32>>);
