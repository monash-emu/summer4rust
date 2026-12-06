//! Epi and time-varying lowering (card M4), a child module of [`super`] so it can use the
//! lowerer's private state: force of infection (spec section 5.12, `infection.py:422-507`),
//! `Interp`, `TableInterp` and `Lookup` (sections 5.3-5.6), mixing matrices (section 5.7), and
//! the initial population (section 5.13, card M3's wiring).
//!
//! Everything here emits through the same CSE emitter as the rest of lowering. Run-stage knot
//! stacks are emitted on the run tape and hoisted (`H` entries); a value that reads time or
//! state is emitted on the step tape.

use std::sync::Arc;

use summer4_expr::foi::{
    FoiKind, ForceOfInfection, InfectiousnessNormalize, MixingNormalize, MixingSource,
};
use summer4_expr::hermite::RuleRef;
use summer4_expr::{BinaryOp, ExprError, InterpKind, Kind, NdArray, NodeRef, StageKind};
use summer4_taxonomy::{Kleene, PropRef};

use super::{Em, Lowerer, Result, Val, key_slot};
use crate::error::ModelError;
use crate::init::{InitError, InitialPopulation, Lowered as InitLowered};
use crate::tape::{Instr, MaskId, Slot, TableId, TapeBuilder};

/// `t[j*k + i] = m[i*k + j]`.
fn transpose_data(m: &[f64], k: usize) -> Vec<f64> {
    let mut t = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            t[j * k + i] = m[i * k + j];
        }
    }
    t
}

/// A mixing matrix whose reciprocity [`CompiledModel::check_reciprocity`] checks on the host
/// (break N10): slots of the step workspace.
///
/// [`CompiledModel::check_reciprocity`]: crate::CompiledModel::check_reciprocity
#[derive(Clone, Debug)]
pub struct MixingCheck {
    /// The mixed property's name.
    pub prop: Arc<str>,
    /// The resolved (row-normalised) `K x K` matrix.
    pub matrix: Slot,
    /// The per-group denominator `N_g` (`K` values).
    pub population: Slot,
}

fn interp_code(kind: InterpKind) -> u64 {
    match kind {
        InterpKind::Linear => 0,
        InterpKind::Sigmoidal => 1,
        InterpKind::Step => 2,
    }
}

impl Em {
    pub(super) fn interp(
        &mut self,
        kind: InterpKind,
        sharpness: f64,
        xp: Slot,
        fp: Slot,
        k: usize,
        x: Slot,
    ) -> Slot {
        let mut key = vec![30, interp_code(kind), sharpness.to_bits(), k as u64];
        key_slot(&mut key, xp);
        key_slot(&mut key, fp);
        key_slot(&mut key, x);
        self.one(key, |tb| {
            let out = tb.alloc(k);
            tb.push(Instr::Interp {
                kind,
                sharpness,
                xp,
                fp,
                k: k as u32,
                x,
                out,
            });
            out
        })
    }

    pub(super) fn table_interp(
        &mut self,
        kind: InterpKind,
        sharpness: f64,
        times: TableId,
        table: TableId,
        k: usize,
        x: Slot,
    ) -> Slot {
        let mut key = vec![
            31,
            interp_code(kind),
            sharpness.to_bits(),
            k as u64,
            times.0 as u64,
            table.0 as u64,
        ];
        key_slot(&mut key, x);
        self.one(key, |tb| {
            let out = tb.alloc(k);
            tb.push(Instr::TableInterp {
                kind,
                sharpness,
                times,
                table,
                k: k as u32,
                x,
                out,
            });
            out
        })
    }

    pub(super) fn lookup(
        &mut self,
        table: Slot,
        rows: usize,
        row_len: usize,
        clamp: bool,
        index: Slot,
    ) -> Slot {
        let mut key = vec![32, rows as u64, row_len as u64, clamp as u64];
        key_slot(&mut key, table);
        key_slot(&mut key, index);
        self.one(key, |tb| {
            let out = tb.alloc(row_len);
            tb.push(Instr::Lookup {
                table,
                rows: rows as u32,
                row_len: row_len as u32,
                clamp,
                index,
                out,
            });
            out
        })
    }

    pub(super) fn knot_derivs(&mut self, rule: &RuleRef, order: u8, xs: Slot, ys: Slot) -> Slot {
        let rk = rule.key();
        let mut key = vec![37, order as u64];
        key.extend(rk.name.bytes().map(u64::from));
        key.push(u64::MAX);
        key.extend(rk.settings.iter().copied());
        key.push(u64::MAX);
        key_slot(&mut key, xs);
        key_slot(&mut key, ys);
        let rule = rule.clone();
        self.one(key, |tb| {
            let out = tb.alloc(order as usize * ys.n());
            tb.push(Instr::KnotDerivs {
                rule,
                order,
                xs,
                ys,
                out,
            });
            out
        })
    }

    pub(super) fn hermite_interp(
        &mut self,
        order: u8,
        x: Slot,
        xs: Slot,
        ys: Slot,
        d: Slot,
        k: usize,
    ) -> Slot {
        let mut key = vec![38, order as u64];
        key_slot(&mut key, x);
        key_slot(&mut key, xs);
        key_slot(&mut key, ys);
        key_slot(&mut key, d);
        self.one(key, |tb| {
            let out = tb.alloc(k);
            tb.push(Instr::HermiteInterp {
                order,
                x,
                xs,
                ys,
                d,
                out,
            });
            out
        })
    }

    pub(super) fn mat_vec(&mut self, m: Slot, x: Slot, k: usize) -> Slot {
        let mut key = vec![33, k as u64];
        key_slot(&mut key, m);
        key_slot(&mut key, x);
        self.one(key, |tb| {
            let out = tb.alloc(k);
            tb.push(Instr::MatVec {
                m,
                x,
                k: k as u32,
                out,
            });
            out
        })
    }

    /// `t[j*k + i] = m[i*k + j]` (interned).
    pub(super) fn transpose(&mut self, m: Slot, k: usize) -> Slot {
        let mut key = vec![39, k as u64];
        key_slot(&mut key, m);
        self.one(key, |tb| {
            let out = tb.alloc(k * k);
            tb.push(Instr::Transpose {
                m,
                k: k as u32,
                out,
            });
            out
        })
    }

    /// `MatVecT` over `m` and its transpose `mt` (interned).
    pub(super) fn mat_vec_t(&mut self, m: Slot, mt: Slot, x: Slot, k: usize) -> Slot {
        let mut key = vec![40, k as u64];
        key_slot(&mut key, m);
        key_slot(&mut key, mt);
        key_slot(&mut key, x);
        self.one(key, |tb| {
            let out = tb.alloc(k);
            tb.push(Instr::MatVecT {
                m,
                mt,
                x,
                k: k as u32,
                out,
            });
            out
        })
    }

    pub(super) fn row_normalize(&mut self, m: Slot, k: usize) -> Slot {
        let mut key = vec![34, k as u64];
        key_slot(&mut key, m);
        self.one(key, |tb| {
            let out = tb.alloc(k * k);
            tb.push(Instr::RowNormalize {
                m,
                k: k as u32,
                out,
            });
            out
        })
    }

    pub(super) fn masked_scale(&mut self, mask: MaskId, x: Slot, s: Slot) -> Slot {
        let mut key = vec![35, mask.0 as u64];
        key_slot(&mut key, x);
        key_slot(&mut key, s);
        self.one(key, |tb| {
            let out = tb.alloc(x.n());
            tb.push(Instr::MaskedScale { mask, x, s, out });
            out
        })
    }

    pub(super) fn mean(&mut self, x: Slot) -> Slot {
        let mut key = vec![36];
        key_slot(&mut key, x);
        self.one(key, |tb| {
            let out = tb.alloc(1);
            tb.push(Instr::Mean { x, out });
            out
        })
    }
}

impl<'a> Lowerer<'a> {
    /// One slot holding the concatenation of `vals`, usable on the tape of `stage`: a constant
    /// when every value is a literal, a hoisted run-tape stack when every value is run-stage and
    /// the use is on the step tape, else a stack on the tape of use.
    fn stack_vals(&mut self, vals: &[Val], stage: StageKind) -> Slot {
        if vals.iter().all(|v| v.konst.is_some()) {
            let data: Vec<f64> = vals
                .iter()
                .flat_map(|v| v.konst.as_ref().expect("literal").iter().copied())
                .collect();
            return self.em(stage).tb.constant(&data);
        }
        if vals.len() == 1 {
            return self.slot_in(&vals[0], stage);
        }
        if stage == StageKind::Run {
            let xs: Vec<Slot> = vals.iter().map(|v| self.run_slot(v)).collect();
            self.run.stack(&xs)
        } else if vals.iter().all(|v| v.stage == StageKind::Run) {
            // Run-stage knot stack: stacked once per run, one `H` entry per stack.
            let xs: Vec<Slot> = vals.iter().map(|v| self.run_slot(v)).collect();
            let stacked = self.run.stack(&xs);
            self.hoist(stacked)
        } else {
            let xs: Vec<Slot> = vals.iter().map(|v| self.step_slot(v)).collect();
            self.step.stack(&xs)
        }
    }

    pub(super) fn lower_interp(
        &mut self,
        kind: InterpKind,
        bps: &[NodeRef],
        values: &[NodeRef],
        arg: &NodeRef,
        sharpness: f64,
        out_kind: Kind,
    ) -> Result<Val> {
        let bvals = bps
            .iter()
            .map(|b| self.lower(b))
            .collect::<Result<Vec<_>>>()?;
        let vvals = values
            .iter()
            .map(|b| self.lower(b))
            .collect::<Result<Vec<_>>>()?;
        let a = self.lower(arg)?;
        let stage = bvals
            .iter()
            .chain(&vvals)
            .map(|v| v.stage)
            .fold(a.stage, StageKind::max);
        let k = self.kind_len(&out_kind);
        let xp = self.stack_vals(&bvals, stage);
        let fp = self.stack_vals(&vvals, stage);
        let x = self.slot_in(&a, stage);
        let out = self.em(stage).interp(kind, sharpness, xp, fp, k, x);
        Ok(Val::at(stage, out, out_kind))
    }

    pub(super) fn lower_table_interp(
        &mut self,
        kind: InterpKind,
        times: &[f64],
        values: &NdArray,
        arg: &NodeRef,
        sharpness: f64,
        out_kind: Kind,
    ) -> Result<Val> {
        let a = self.lower(arg)?;
        let stage = a.stage;
        let k = values.shape[1];
        let x = self.slot_in(&a, stage);
        let em = self.em(stage);
        let (t, v) = (em.table_pool(times), em.table_pool(&values.data));
        let out = em.table_interp(kind, sharpness, t, v, k, x);
        Ok(Val::at(stage, out, out_kind))
    }

    pub(super) fn lower_lookup(
        &mut self,
        table: &NodeRef,
        index: &NodeRef,
        clamp: bool,
        out_kind: Kind,
    ) -> Result<Val> {
        let t = self.lower(table)?;
        let i = self.lower(index)?;
        let stage = t.stage.max(i.stage);
        let shape = match &t.kind {
            Kind::Array(s) => s.clone(),
            other => {
                return Err(ExprError::LookupTableKind {
                    kind: other.to_string(),
                }
                .into());
            }
        };
        let (rows, row_len) = (shape[0], shape[1..].iter().product::<usize>());
        let ts = self.slot_in(&t, stage);
        let is = self.slot_in(&i, stage);
        let out = self.em(stage).lookup(ts, rows, row_len, clamp, is);
        Ok(Val::at(stage, out, out_kind))
    }

    /// `Node::Stack`: concatenate the parts (scalars or one-axis arrays) into one array value.
    /// All literal: a literal; all run-stage: one run-tape stack (hoisted where a step
    /// instruction reads it); else a step-tape stack.
    pub(super) fn lower_stack(&mut self, parts: &[NodeRef], kind: Kind) -> Result<Val> {
        let vals = parts
            .iter()
            .map(|p| self.lower(p))
            .collect::<Result<Vec<_>>>()?;
        if vals.iter().all(|v| v.konst.is_some()) {
            let data: Vec<f64> = vals
                .iter()
                .flat_map(|v| v.konst.as_ref().expect("literal").iter().copied())
                .collect();
            return Ok(Val::lit(&data, kind));
        }
        let stage = vals.iter().map(|v| v.stage).max().unwrap_or(StageKind::Run);
        let xs: Vec<Slot> = vals.iter().map(|v| self.slot_in(v, stage)).collect();
        let out = self.em(stage).stack(&xs);
        Ok(Val::at(stage, out, kind))
    }

    /// `Node::KnotDerivs`: on the run tape when the knots are run-stage; with literal knots the
    /// derivatives are computed now, at compile time, and become a literal.
    pub(super) fn lower_knot_derivs(
        &mut self,
        rule: &RuleRef,
        order: u8,
        breakpoints: &[NodeRef],
        values: &NodeRef,
        kind: Kind,
    ) -> Result<Val> {
        let bvals = breakpoints
            .iter()
            .map(|b| self.lower(b))
            .collect::<Result<Vec<_>>>()?;
        let yv = self.lower(values)?;
        if let (true, Some(yk)) = (bvals.iter().all(|v| v.konst.is_some()), &yv.konst) {
            let xs: Vec<f64> = bvals
                .iter()
                .map(|v| v.konst.as_ref().expect("literal")[0])
                .collect();
            let ys: Vec<f64> = yk.to_vec();
            let mut b = TapeBuilder::new();
            let (xs_s, ys_s) = (b.constant(&xs), b.constant(&ys));
            let out = b.alloc(order as usize * ys.len());
            b.push(Instr::KnotDerivs {
                rule: rule.clone(),
                order,
                xs: xs_s,
                ys: ys_s,
                out,
            });
            let tape = b.finish();
            let mut ws = tape.new_ws::<f64>();
            tape.forward(&mut ws);
            return Ok(Val::lit(&ws[out.range()], kind));
        }
        let stage = bvals.iter().map(|v| v.stage).fold(yv.stage, StageKind::max);
        let xs = self.stack_vals(&bvals, stage);
        let ys = self.slot_in(&yv, stage);
        let out = self.em(stage).knot_derivs(rule, order, xs, ys);
        Ok(Val::at(stage, out, kind))
    }

    /// `Node::HermiteInterp`: a step instruction (on the run tape when everything is run-stage)
    /// reading the knots and the hoisted derivatives; order 0 ignores the derivatives.
    pub(super) fn lower_hermite(
        &mut self,
        order: u8,
        arg: &NodeRef,
        breakpoints: &[NodeRef],
        values: &NodeRef,
        derivs: &NodeRef,
        out_kind: Kind,
    ) -> Result<Val> {
        let bvals = breakpoints
            .iter()
            .map(|b| self.lower(b))
            .collect::<Result<Vec<_>>>()?;
        let yv = self.lower(values)?;
        let dv = if order > 0 {
            Some(self.lower(derivs)?)
        } else {
            None
        };
        let a = self.lower(arg)?;
        let stage = bvals
            .iter()
            .map(|v| v.stage)
            .chain([yv.stage, a.stage])
            .chain(dv.as_ref().map(|v| v.stage))
            .max()
            .unwrap_or(StageKind::Run);
        let k = self.kind_len(&out_kind);
        let xs = self.stack_vals(&bvals, stage);
        let ys = self.slot_in(&yv, stage);
        let d = match &dv {
            Some(v) => self.slot_in(v, stage),
            None => ys,
        };
        let x = self.slot_in(&a, stage);
        let out = self.em(stage).hermite_interp(order, x, xs, ys, d, k);
        Ok(Val::at(stage, out, out_kind))
    }

    /// A step-tape scalar (hoisting a run-stage value), or an error naming `what`.
    fn scalar_step_slot(&mut self, node: &NodeRef, what: &str) -> Result<Slot> {
        let v = self.lower(node)?;
        if v.kind != Kind::Scalar {
            return Err(ModelError::NotScalar {
                what: what.to_string(),
                kind: v.kind.to_string(),
            });
        }
        Ok(self.step_slot(&v))
    }

    /// Force of infection (`_eval_force_of_infection`, spec section 5.12).
    pub(super) fn lower_foi(&mut self, f: &ForceOfInfection, kind: Kind) -> Result<Val> {
        let pmap = self.am.pmap.clone();
        let n = pmap.size();
        let y = self.y_slot;

        // Groups: the codes of `group_by` (-1 = trait absent), or one group of everything.
        let (gid, n_groups): (Vec<i32>, usize) = match &f.group_by {
            Some(p) => {
                let prop = pmap.get_property(p.name())?;
                let col = pmap.column(PropRef::Name(p.name()))?;
                (col.iter().map(|&c| i32::from(c)).collect(), prop.n_traits())
            }
            None => (vec![0; n], 1),
        };

        // Infectiousness weights, in declaration order (break N11): cw = 1 scaled where masked.
        let mut cw: Option<Slot> = None;
        if !f.infectiousness.is_empty() {
            let mut w = self.step.tb.constant(&vec![1.0; n]);
            for (sel, node) in &f.infectiousness {
                if pmap.select(sel)?.is_empty() {
                    return Err(ModelError::NoCompartmentMatch {
                        what: "infectiousness",
                        sel: sel.py_repr(),
                    });
                }
                let s = self.scalar_step_slot(node, "infectiousness weight")?;
                let mask = self.step.mask_pool(&pmap.mask(sel)?);
                w = self.step.masked_scale(mask, w, s);
            }
            cw = Some(w);
        }
        let wy = match cw {
            Some(w) => self.step.binary(BinaryOp::Mul, y, w),
            None => y,
        };

        // I_g: infectious rows keep True and Unknown (break N5).
        let keep_inf = pmap.kleene(&f.infectious)?;
        let ids_i: Vec<i32> = (0..n)
            .map(|c| {
                if keep_inf[c] != Kleene::False && gid[c] >= 0 {
                    gid[c]
                } else {
                    -1
                }
            })
            .collect();
        let ids_i = self.step.codes_pool(&ids_i);
        let mut inf = self.step.segment_sum(wy, ids_i, n_groups);

        // N_g: the denominator rows (others zeroed), grouped.
        let nc = match &f.denominator {
            None => y,
            Some(d) => {
                let kd = pmap.kleene(d)?;
                let zeroed: Vec<bool> = kd.iter().map(|k| *k == Kleene::False).collect();
                let zero = self.step.tb.constant(&[0.0]);
                let mid = self.step.mask_pool(&zeroed);
                self.step.mask_select(mid, zero, y, n)
            }
        };
        let ids_n = self.step.codes_pool(&gid);
        let nn = self.step.segment_sum(nc, ids_n, n_groups);

        // Rescale the weighted pool (`scale_infectious_pool`).
        if let (Some(w), Some(mode)) = (cw, f.normalize) {
            let mean_w = match mode {
                InfectiousnessNormalize::Population => {
                    let total = self.step.sum(nc);
                    let wn = self.step.binary(BinaryOp::Mul, w, nc);
                    let num = self.step.sum(wn);
                    let floor = self.step.tb.constant(&[1e-12]);
                    let den = self.step.binary(BinaryOp::Maximum, total, floor);
                    self.step.binary(BinaryOp::Div, num, den)
                }
                InfectiousnessNormalize::Mean if f.group_by.is_none() => self.step.mean(w),
                InfectiousnessNormalize::Mean => {
                    let mut count = vec![0.0_f64; n_groups];
                    for &g in &gid {
                        if g >= 0 {
                            count[g as usize] += 1.0;
                        }
                    }
                    let sum_w = self.step.segment_sum(w, ids_n, n_groups);
                    let denom: Vec<f64> = count.iter().map(|c| c.max(1.0)).collect();
                    let denom = self.step.tb.constant(&denom);
                    let q = self.step.binary(BinaryOp::Div, sum_w, denom);
                    let has: Vec<f64> = count.iter().map(|&c| f64::from(c > 0.0)).collect();
                    let has = self.step.tb.constant(&has);
                    let one = self.step.tb.constant(&[1.0]);
                    let eff = self.step.where_(has, q, one);
                    self.step.mean(eff)
                }
            };
            inf = self.step.binary(BinaryOp::Div, inf, mean_w);
        }

        // Shedding.
        let mut shed = match &f.kind {
            FoiKind::Frequency => self.step.binary(BinaryOp::Div, inf, nn),
            FoiKind::Density => inf,
            FoiKind::Generalised => {
                let node = f
                    .exponent
                    .as_ref()
                    .expect("validated: generalised has exponent");
                let e = self.scalar_step_slot(node, "FOI exponent")?;
                let pw = self.step.binary(BinaryOp::Pow, nn, e);
                self.step.binary(BinaryOp::Div, inf, pw)
            }
            FoiKind::Custom(func) => self.step.call(func, &[inf, nn], &[n_groups])[0],
        };

        // Mixing: `mat @ shedding`.
        if let Some(m) = &f.mixing {
            let k = n_groups;
            let mut mat_t: Option<Slot> = None;
            let want_t = self.opts.matvec_transpose;
            let mat = match &m.matrix {
                MixingSource::Static(a) => {
                    if want_t {
                        mat_t = Some(self.step.tb.constant(&transpose_data(&a.data, k)));
                    }
                    self.step.tb.constant(&a.data)
                }
                MixingSource::Expr(node) => {
                    let v = self.lower(node)?;
                    if v.kind != Kind::array(&[k, k]) {
                        let got = match &v.kind {
                            Kind::Array(s) => s.to_vec(),
                            Kind::Scalar => vec![],
                            other => vec![self.kind_len(other)],
                        };
                        return Err(ExprError::MixingShape {
                            prop: m.prop.name().to_string(),
                            n: k,
                            got,
                        }
                        .into());
                    }
                    let s = self.step_slot(&v);
                    match m.normalize {
                        MixingNormalize::Rows => self.step.row_normalize(s, k),
                        MixingNormalize::None => {
                            if want_t {
                                if let Some(kv) = &v.konst {
                                    mat_t = Some(self.step.tb.constant(&transpose_data(kv, k)));
                                } else if v.stage == StageKind::Run {
                                    let rs = self.run_slot(&v);
                                    let t = self.run.transpose(rs, k);
                                    mat_t = Some(self.hoist(t));
                                }
                            }
                            s
                        }
                    }
                }
            };
            if m.check_reciprocal {
                self.mixing_checks.push(MixingCheck {
                    prop: m.prop.name_arc().clone(),
                    matrix: mat,
                    population: nn,
                });
            }
            shed = match mat_t {
                Some(mt) => self.step.mat_vec_t(mat, mt, shed, k),
                None => self.step.mat_vec(mat, shed, k),
            };
        }

        // shedding * contact; one group is a scalar (length-1 slot).
        let cv = self.lower(&f.contact_rate)?;
        let clen = self.kind_len(&cv.kind);
        if clen != 1 && clen != n_groups {
            return Err(ExprError::IncompatibleKinds {
                a: match &f.group_by {
                    Some(p) => Kind::Grouped(p.clone()).to_string(),
                    None => Kind::Scalar.to_string(),
                },
                b: cv.kind.to_string(),
            }
            .into());
        }
        let c = self.step_slot(&cv);
        let res = self.step.binary(BinaryOp::Mul, shed, c);
        self.captures.insert(f.name.clone(), (kind.clone(), res));
        Ok(Val::at(StageKind::Step, res, kind))
    }

    /// The initial population, appended to the run tape; returns the `y0` slot.
    pub(super) fn lower_init(&mut self, pop: &InitialPopulation) -> Result<Slot> {
        let pmap = self.am.pmap.clone();
        let host = pop.host_plan(&pmap).map_err(ModelError::from)?;
        // `HostInit::emit` pushes into a `TapeBuilder` it is handed and calls back to lower the
        // operand expressions. Lowering writes to `self.run.tb`, so lend the real builder to the
        // callback by swapping it in for the call (the dummy stands in meanwhile).
        let mut tb = std::mem::replace(&mut self.run.tb, TapeBuilder::new());
        let mut stash: Option<ModelError> = None;
        let res = host.emit(&mut tb, &mut |b, node| {
            std::mem::swap(&mut self.run.tb, b);
            let r = self.lower_run_node(node);
            std::mem::swap(&mut self.run.tb, b);
            r.map_err(|e| {
                let msg = e.to_string();
                stash = Some(e);
                InitError::Unsupported(msg)
            })
        });
        self.run.tb = tb;
        res.map_err(|e| stash.unwrap_or(ModelError::Init(e)))
    }

    /// Lower a run-stage node onto the run tape for the initial population.
    fn lower_run_node(&mut self, node: &NodeRef) -> Result<InitLowered> {
        let v = self.lower(node)?;
        if v.stage != StageKind::Run {
            return Err(ModelError::Init(InitError::Value(
                "initial-population expressions must be run-stage (parameters and constants only)."
                    .into(),
            )));
        }
        let shape = match &v.kind {
            Kind::Scalar => vec![],
            Kind::Array(s) => s.to_vec(),
            other => {
                return Err(ModelError::Init(InitError::Unsupported(format!(
                    "an initial-population expression cannot have kind {other}."
                ))));
            }
        };
        let slot = self.run_slot(&v);
        Ok(InitLowered { slot, shape })
    }
}
