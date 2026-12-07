//! The post tape (spec §6.3): an [`OutputSet`] compiled to instructions over output buffers.
//!
//! Compilation resolves every host-side decision once (indices, windows, labels, broadcasts,
//! every error of §4.3 and §4.4) against the axes of the saves, so [`PostTape::forward`] and
//! [`PostTape::reverse`] are straight loops over the kernels of [`crate::kernels`] and never
//! allocate. The eager [`Output`] methods run the same kernels through [`crate::plan`].
//!
//! Workspace layout (one `f64` buffer, `vals`, and a same-shaped adjoint buffer, `adj`):
//! `[saves: one slot per used save key][closed roots][constants][one slot per node result]`.
//!
//! ```text
//! let tape = PostTape::compile(&set, &wanted, &saved, &run, &closed)?;
//! let mut ws = tape.new_ws();
//! tape.forward(&mut ws, &save_values, closed_values)?;     // outputs in ws
//! let bars = tape.vjp(&mut ws, &[("incidence", &seed)])?;  // d/d saves, d/d closed roots
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use indexmap::IndexMap;
use summer4_expr::post::Quantity;
use summer4_expr::stage::{StageKind, StageMemo, stage_with};
use summer4_expr::{BinaryOp, Node, NodeRef};
use summer4_model::{CompiledModel, RunSpec, SaveSchedule, SavedModel};

use crate::error::{OutputError, Result};
use crate::kernels::{self, Bcast};
use crate::output::{OutMeta, Output};
use crate::outputset::OutputSet;
use crate::plan::{self, Op1};
use crate::raw::save_meta;

/// A range of the workspace.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Slot {
    /// First index.
    pub at: usize,
    /// Number of values.
    pub len: usize,
}

impl Slot {
    /// The index range.
    pub fn range(self) -> std::ops::Range<usize> {
        self.at..self.at + self.len
    }
}

/// One instruction of the tape.
#[derive(Clone, Debug)]
pub enum PostInstr {
    /// A unary kernel: `out = f(x)`.
    Op {
        /// The kernel and its input shape.
        ins: Op1,
        /// Input.
        x: Slot,
        /// Result.
        out: Slot,
    },
    /// A pointwise binary op with broadcasting; `a` and `b` are outputs, constants or closed
    /// roots (see [`Bcast`]).
    Bin {
        /// The operation.
        op: BinaryOp,
        /// Broadcast of the operands over the result.
        bc: Bcast,
        /// Result rows.
        rows: usize,
        /// Result columns.
        cols: usize,
        /// Left operand.
        a: Slot,
        /// Right operand.
        b: Slot,
        /// Result.
        out: Slot,
    },
}

/// Forward values and adjoints of one tape evaluation. Make it with [`PostTape::new_ws`].
#[derive(Clone, Debug)]
pub struct PostWs {
    vals: Vec<f64>,
    adj: Vec<f64>,
    scratch: Vec<f64>,
    ran: bool,
}

/// Cotangents on the tape's inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct PostBars {
    /// Per used save key (the order of [`PostTape::save_keys`]), `rows × width` row-major.
    pub saves: Vec<Vec<f64>>,
    /// The closed roots' cotangents, concatenated in the order given to `compile`.
    pub closed: Vec<f64>,
}

/// An output set compiled for a given set of save axes and closed roots.
#[derive(Clone, Debug)]
pub struct PostTape {
    save_keys: Vec<Arc<str>>,
    save_slots: Vec<Slot>,
    closed_slots: Vec<Slot>,
    consts: Vec<(usize, f64)>,
    instrs: Vec<PostInstr>,
    outputs: IndexMap<Arc<str>, (Slot, OutMeta)>,
    n_vals: usize,
    scratch_len: usize,
}

/// A closed root of the run tape (a run-stage subtree the post expressions read) and the
/// number of values it has.
pub type ClosedRoot = (NodeRef, usize);

/// Deduplicate closed roots by structural equality, keeping the first of each (the rule of
/// `CompiledModel::plan_saves`, so the indices agree with the run layout's).
pub fn dedup_closed(roots: &[NodeRef]) -> Vec<NodeRef> {
    let mut out: Vec<NodeRef> = Vec::new();
    for c in roots {
        if !out.iter().any(|d| **d == **c) {
            out.push(c.clone());
        }
    }
    out
}

/// The number of values of each closed root of a planned model, in plan order.
pub fn closed_lens(model: &CompiledModel) -> Vec<usize> {
    model
        .run_layout()
        .closed
        .iter()
        .map(|s| s.range().len())
        .collect()
}

#[derive(Clone)]
enum Val {
    Out(Slot, OutMeta),
    /// A constant or closed root.
    Arr(Slot),
}

struct Lower<'a> {
    set: &'a OutputSet,
    bindings: Vec<(Quantity, Arc<str>)>,
    save_index: HashMap<Arc<str>, usize>,
    save_slots: Vec<Slot>,
    save_metas: Vec<OutMeta>,
    closed: &'a [ClosedRoot],
    closed_slots: Vec<Slot>,
    next: usize,
    consts: Vec<(usize, f64)>,
    const_at: HashMap<u64, Slot>,
    instrs: Vec<PostInstr>,
    memo: HashMap<*const Node, Val>,
    stages: StageMemo,
    computed: HashMap<Arc<str>, Val>,
    scratch_len: usize,
}

impl Lower<'_> {
    fn alloc(&mut self, len: usize) -> Slot {
        let s = Slot { at: self.next, len };
        self.next += len;
        s
    }

    fn const_slot(&mut self, x: f64) -> Slot {
        if let Some(s) = self.const_at.get(&x.to_bits()) {
            return *s;
        }
        let s = self.alloc(1);
        self.consts.push((s.at, x));
        self.const_at.insert(x.to_bits(), s);
        s
    }

    fn lower(&mut self, node: &NodeRef) -> Result<Val> {
        let key = Arc::as_ptr(node);
        if let Some(v) = self.memo.get(&key) {
            return Ok(v.clone());
        }
        let v = self.lower_uncached(node)?;
        self.memo.insert(key, v.clone());
        Ok(v)
    }

    fn lower_uncached(&mut self, node: &NodeRef) -> Result<Val> {
        if stage_with(node, &mut self.stages) != StageKind::Post {
            return match &**node {
                Node::Const(x) => Ok(Val::Arr(self.const_slot(*x))),
                _ => {
                    let i = self
                        .closed
                        .iter()
                        .position(|(c, _)| **c == **node)
                        .ok_or_else(|| {
                            OutputError::value(format!(
                                "a run-stage expression ({}) is read by the outputs but is not \
                                 among the closed roots given to compile.",
                                node.py_repr()
                            ))
                        })?;
                    Ok(Val::Arr(self.closed_slots[i]))
                }
            };
        }
        match &**node {
            Node::Saved(q) => {
                let key = self
                    .bindings
                    .iter()
                    .find(|(e, _)| e == q)
                    .map(|(_, k)| k.clone())
                    .ok_or_else(|| OutputError::key(format!("no save key is bound to {q:?}.")))?;
                let i = self.save_index[&key];
                Ok(Val::Out(self.save_slots[i], self.save_metas[i].clone()))
            }
            Node::OutputRef(n) => self.computed.get(n).cloned().ok_or_else(|| {
                OutputError::key(format!(
                    "OutputSet has no output '{n}'. Known: {}.",
                    crate::outputset::names_repr(&self.set.keys())
                ))
            }),
            Node::PostOp { op, arg } => {
                let Val::Out(x, meta) = self.lower(arg)? else {
                    return Err(OutputError::type_err(format!(
                        "{}() applies to an Output, got ArrayImpl.",
                        op.method()
                    )));
                };
                let (new_meta, ins) = plan::plan_op(&meta, op)?;
                Ok(self.emit_op(ins, x, new_meta))
            }
            Node::Unary { op, arg } => {
                let Val::Out(x, meta) = self.lower(arg)? else {
                    return Err(OutputError::type_err(
                        "a unary function applies to an Output, got ArrayImpl.",
                    ));
                };
                let (new_meta, ins) = plan::plan_unary(&meta, *op);
                Ok(self.emit_op(ins, x, new_meta))
            }
            Node::Binary { op, lhs, rhs } => {
                let (l, r) = (self.lower(lhs)?, self.lower(rhs)?);
                match (l, r) {
                    (Val::Out(a, am), Val::Out(b, bm)) => {
                        let (meta, bc) = plan::plan_binary(&am, &bm)?;
                        Ok(self.emit_bin(*op, bc, meta, a, b))
                    }
                    (Val::Out(a, am), Val::Arr(c)) => {
                        let bc = plan::plan_binary_array(&am, c.len, false)?;
                        Ok(self.emit_bin(*op, bc, am, a, c))
                    }
                    (Val::Arr(c), Val::Out(b, bm)) => {
                        let bc = plan::plan_binary_array(&bm, c.len, true)?;
                        Ok(self.emit_bin(*op, bc, bm, c, b))
                    }
                    (Val::Arr(_), Val::Arr(_)) => Err(OutputError::type_err(
                        "arithmetic on two numbers is not an output expression.",
                    )),
                }
            }
            other => Err(OutputError::type_err(format!(
                "a post expression cannot go through {}.",
                other.py_repr()
            ))),
        }
    }

    fn emit_op(&mut self, ins: Op1, x: Slot, meta: OutMeta) -> Val {
        let out = self.alloc(ins.out_len());
        debug_assert_eq!(out.len, meta.rows() * meta.cols());
        self.scratch_len = self.scratch_len.max(ins.scratch_len());
        self.instrs.push(PostInstr::Op { ins, x, out });
        Val::Out(out, meta)
    }

    fn emit_bin(&mut self, op: BinaryOp, bc: Bcast, meta: OutMeta, a: Slot, b: Slot) -> Val {
        let (rows, cols) = (meta.rows(), meta.cols());
        let out = self.alloc(rows * cols);
        self.scratch_len = self.scratch_len.max(a.len).max(b.len);
        self.instrs.push(PostInstr::Bin {
            op,
            bc,
            rows,
            cols,
            a,
            b,
            out,
        });
        Val::Out(out, meta)
    }
}

impl PostTape {
    /// Compile `wanted` (and every output they read) from `set`, given the axes of each save
    /// key (`meta_of`) and the closed roots (with their lengths, in the order the model returns
    /// them).
    pub fn compile_with(
        set: &OutputSet,
        wanted: &[Arc<str>],
        closed: &[ClosedRoot],
        meta_of: &dyn Fn(&str) -> Result<OutMeta>,
    ) -> Result<PostTape> {
        for n in wanted {
            set.get(n)?;
        }
        let eff = set.effective();
        let set: &OutputSet = &eff;
        let needed = set.closure(wanted)?;
        let order: Vec<Arc<str>> = set
            .topo()?
            .into_iter()
            .filter(|n| needed.contains(n))
            .collect();
        let bindings = set.bindings();
        // Used saves, in first-use order.
        let mut save_keys: Vec<Arc<str>> = Vec::new();
        for n in &order {
            for q in set.get(n)?.leaves() {
                let key = bindings
                    .iter()
                    .find(|(e, _)| *e == q)
                    .map(|(_, k)| k.clone())
                    .ok_or_else(|| OutputError::key(format!("no save key is bound to {q:?}.")))?;
                if !save_keys.contains(&key) {
                    save_keys.push(key);
                }
            }
        }
        let mut lw = Lower {
            set,
            bindings,
            save_index: HashMap::new(),
            save_slots: Vec::new(),
            save_metas: Vec::new(),
            closed,
            closed_slots: Vec::new(),
            next: 0,
            consts: Vec::new(),
            const_at: HashMap::new(),
            instrs: Vec::new(),
            memo: HashMap::new(),
            stages: StageMemo::new(),
            computed: HashMap::new(),
            scratch_len: 0,
        };
        for (i, key) in save_keys.iter().enumerate() {
            let meta = meta_of(key)?;
            let slot = lw.alloc(meta.rows() * meta.cols());
            lw.save_index.insert(key.clone(), i);
            lw.save_slots.push(slot);
            lw.save_metas.push(meta);
        }
        for (_, len) in closed {
            let s = lw.alloc(*len);
            lw.closed_slots.push(s);
        }
        let mut outputs = IndexMap::new();
        for name in &order {
            let node = set.get(name)?.node().clone();
            let v = lw.lower(&node)?;
            let Val::Out(slot, meta) = v else {
                return Err(OutputError::value(format!(
                    "Output '{name}' is a constant (it reads only parameters), not a time \
                     series."
                )));
            };
            lw.computed
                .insert(name.clone(), Val::Out(slot, meta.clone()));
            outputs.insert(name.clone(), (slot, meta));
        }
        Ok(PostTape {
            save_keys,
            save_slots: lw.save_slots,
            closed_slots: lw.closed_slots,
            consts: lw.consts,
            instrs: lw.instrs,
            outputs,
            n_vals: lw.next,
            scratch_len: lw.scratch_len,
        })
    }

    /// Compile against a planned model: save axes come from the plan's layout and the save
    /// schedule of `run`, closed lengths from the model's run layout. `closed` is the list
    /// given to `PlanOptions::closed` (it is deduplicated here as `plan_saves` does).
    pub fn compile(
        set: &OutputSet,
        wanted: &[Arc<str>],
        saved: &SavedModel,
        run: &RunSpec,
        closed: &[NodeRef],
    ) -> Result<PostTape> {
        let sched =
            SaveSchedule::new(saved.plan(), run).map_err(|e| OutputError::Model(e.to_string()))?;
        let mut times: HashMap<&str, &Arc<[f64]>> = HashMap::new();
        for g in &sched.groups {
            for k in &g.keys {
                times.insert(&**k, &g.ts);
            }
        }
        let layout = saved.layout();
        let model = saved.model();
        let meta_of = |key: &str| -> Result<OutMeta> {
            let slot = layout.requests.get(key).ok_or_else(|| {
                OutputError::key(format!(
                    "the plan has no save '{key}'; build the save plan with OutputSet::plan."
                ))
            })?;
            let ts = times
                .get(key)
                .ok_or_else(|| OutputError::key(format!("no save times for '{key}'.")))?;
            save_meta(ts, slot.width, &slot.axis, model)
        };
        let closed = dedup_closed(closed);
        let lens = closed_lens(model);
        if lens.len() != closed.len() {
            return Err(OutputError::value(format!(
                "the model has {} closed roots but {} were given to compile.",
                lens.len(),
                closed.len()
            )));
        }
        let pairs: Vec<ClosedRoot> = closed.into_iter().zip(lens).collect();
        Self::compile_with(set, wanted, &pairs, &meta_of)
    }

    /// The used save keys, in input order: `forward` takes their values in this order.
    pub fn save_keys(&self) -> &[Arc<str>] {
        &self.save_keys
    }

    /// The compiled outputs (`wanted` and what they read), in dependency order.
    pub fn output_names(&self) -> impl Iterator<Item = &Arc<str>> {
        self.outputs.keys()
    }

    /// Axes of a compiled output.
    pub fn output_meta(&self, name: &str) -> Option<&OutMeta> {
        self.outputs.get(name).map(|(_, m)| m)
    }

    /// A fresh workspace (constants filled in).
    pub fn new_ws(&self) -> PostWs {
        let mut vals = vec![0.0; self.n_vals];
        for &(at, x) in &self.consts {
            vals[at] = x;
        }
        PostWs {
            vals,
            adj: vec![0.0; self.n_vals],
            scratch: vec![0.0; self.scratch_len],
            ran: false,
        }
    }

    /// Run the tape. `saves[i]` holds the values of `save_keys()[i]` (`rows × width`,
    /// row-major) and `closed` the closed roots' values, concatenated. Allocation-free.
    pub fn forward(&self, ws: &mut PostWs, saves: &[&[f64]], closed: &[f64]) -> Result<()> {
        if saves.len() != self.save_slots.len() {
            return Err(OutputError::value(format!(
                "the post tape reads {} saves, but {} were given.",
                self.save_slots.len(),
                saves.len()
            )));
        }
        for (s, v) in self.save_slots.iter().zip(saves) {
            if v.len() != s.len {
                return Err(OutputError::value(format!(
                    "a save has {} values, but the post tape expects {}.",
                    v.len(),
                    s.len
                )));
            }
            ws.vals[s.range()].copy_from_slice(v);
        }
        let total: usize = self.closed_slots.iter().map(|s| s.len).sum();
        if closed.len() != total {
            return Err(OutputError::value(format!(
                "the closed roots have {} values, but the post tape expects {total}.",
                closed.len()
            )));
        }
        let mut at = 0;
        for s in &self.closed_slots {
            ws.vals[s.range()].copy_from_slice(&closed[at..at + s.len]);
            at += s.len;
        }
        for ins in &self.instrs {
            match ins {
                PostInstr::Op { ins, x, out } => {
                    let (lo, hi) = ws.vals.split_at_mut(out.at);
                    ins.fwd(&lo[x.range()], &mut hi[..out.len], &mut ws.scratch);
                }
                PostInstr::Bin {
                    op,
                    bc,
                    rows,
                    cols,
                    a,
                    b,
                    out,
                } => {
                    let (lo, hi) = ws.vals.split_at_mut(out.at);
                    kernels::binary_fwd(
                        *op,
                        *bc,
                        *rows,
                        *cols,
                        &lo[a.range()],
                        &lo[b.range()],
                        &mut hi[..out.len],
                    );
                }
            }
        }
        ws.ran = true;
        Ok(())
    }

    /// The values of a compiled output after [`PostTape::forward`].
    pub fn output<'w>(&self, ws: &'w PostWs, name: &str) -> Option<&'w [f64]> {
        self.outputs.get(name).map(|(s, _)| &ws.vals[s.range()])
    }

    /// A compiled output as an eager [`Output`] (copies the values).
    pub fn to_output(&self, ws: &PostWs, name: &str) -> Result<Output> {
        let (s, meta) = self
            .outputs
            .get(name)
            .ok_or_else(|| OutputError::key(format!("the post tape has no output '{name}'.")))?;
        Output::new(meta.clone(), ws.vals[s.range()].to_vec())
    }

    /// Total number of values in the save cotangents ([`PostTape::vjp_into`]'s `save_bar`).
    pub fn save_bar_len(&self) -> usize {
        self.save_slots.iter().map(|s| s.len).sum()
    }

    /// Total number of values in the closed-root cotangent.
    pub fn closed_bar_len(&self) -> usize {
        self.closed_slots.iter().map(|s| s.len).sum()
    }

    /// Reverse sweep after [`PostTape::forward`] on the same workspace: seed each named
    /// output's cotangent, walk the instructions backwards with the kernels' VJPs and write
    /// the cotangents of the saves (`save_bar`, concatenated in `save_keys()` order, length
    /// [`PostTape::save_bar_len`]) and of the closed roots (`closed_bar`, length
    /// [`PostTape::closed_bar_len`]). Both are overwritten. Allocation-free.
    pub fn vjp_into(
        &self,
        ws: &mut PostWs,
        output_bars: &[(&str, &[f64])],
        save_bar: &mut [f64],
        closed_bar: &mut [f64],
    ) -> Result<()> {
        if !ws.ran {
            return Err(OutputError::value(
                "the post tape's reverse sweep needs its forward values: run forward first.",
            ));
        }
        if save_bar.len() != self.save_bar_len() || closed_bar.len() != self.closed_bar_len() {
            return Err(OutputError::value(format!(
                "cotangent buffers have {} and {} values, but the post tape needs {} and {}.",
                save_bar.len(),
                closed_bar.len(),
                self.save_bar_len(),
                self.closed_bar_len()
            )));
        }
        ws.adj.fill(0.0);
        for (name, bar) in output_bars {
            let (s, _) = self.outputs.get(*name).ok_or_else(|| {
                OutputError::key(format!("the post tape has no output '{name}'."))
            })?;
            if bar.len() != s.len {
                return Err(OutputError::value(format!(
                    "the cotangent of output '{name}' has {} values, but the output has {}.",
                    bar.len(),
                    s.len
                )));
            }
            for (a, b) in ws.adj[s.range()].iter_mut().zip(*bar) {
                *a += *b;
            }
        }
        for ins in self.instrs.iter().rev() {
            match ins {
                PostInstr::Op { ins, x, out } => {
                    let (lo, hi) = ws.adj.split_at_mut(out.at);
                    ins.vjp(
                        &ws.vals[x.range()],
                        &hi[..out.len],
                        &mut lo[x.range()],
                        &mut ws.scratch,
                    );
                }
                PostInstr::Bin {
                    op,
                    bc,
                    rows,
                    cols,
                    a,
                    b,
                    out,
                } => {
                    let (lo, hi) = ws.adj.split_at_mut(out.at);
                    let v = &hi[..out.len];
                    let (av, bv) = (&ws.vals[a.range()], &ws.vals[b.range()]);
                    if a == b {
                        // Both operands are the same slot (`x * x`): sum into a scratch first.
                        let tmp = &mut ws.scratch[..b.len];
                        tmp.fill(0.0);
                        kernels::binary_vjp(
                            *op,
                            *bc,
                            *rows,
                            *cols,
                            av,
                            bv,
                            v,
                            &mut lo[a.range()],
                            tmp,
                        );
                        for (d, t) in lo[a.range()].iter_mut().zip(tmp.iter()) {
                            *d += *t;
                        }
                    } else {
                        let (first, second, swap) = if a.at < b.at {
                            (*a, *b, false)
                        } else {
                            (*b, *a, true)
                        };
                        let (l1, l2) = lo.split_at_mut(second.at);
                        let (a_bar, b_bar) = if swap {
                            (&mut l2[..second.len], &mut l1[first.range()])
                        } else {
                            (&mut l1[first.range()], &mut l2[..second.len])
                        };
                        kernels::binary_vjp(*op, *bc, *rows, *cols, av, bv, v, a_bar, b_bar);
                    }
                }
            }
        }
        let mut at = 0;
        for s in &self.save_slots {
            save_bar[at..at + s.len].copy_from_slice(&ws.adj[s.range()]);
            at += s.len;
        }
        let mut at = 0;
        for s in &self.closed_slots {
            closed_bar[at..at + s.len].copy_from_slice(&ws.adj[s.range()]);
            at += s.len;
        }
        Ok(())
    }

    /// [`PostTape::vjp_into`] returning fresh vectors: `vjp(output_bars) -> save_bars` plus the
    /// closed-root bars (what `Problem` gradients call).
    pub fn vjp(&self, ws: &mut PostWs, output_bars: &[(&str, &[f64])]) -> Result<PostBars> {
        let mut flat = vec![0.0; self.save_bar_len()];
        let mut closed = vec![0.0; self.closed_bar_len()];
        self.vjp_into(ws, output_bars, &mut flat, &mut closed)?;
        let mut at = 0;
        let saves = self
            .save_slots
            .iter()
            .map(|s| {
                let v = flat[at..at + s.len].to_vec();
                at += s.len;
                v
            })
            .collect();
        Ok(PostBars { saves, closed })
    }
}
