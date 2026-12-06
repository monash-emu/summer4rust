//! Lowering of an [`ActualizedModel`] to the run tape and the step tape (spec sections 4.3-4.7).
//!
//! One walk over the flow roots produces two tapes. Expression nodes whose stage is `Run`
//! (parameters and constants only) are emitted on the **run tape**; nodes that read time, state
//! or another flow are emitted on the **step tape**. A run-stage value that a step-stage
//! instruction reads is *hoisted*: it becomes an entry of the vector `H`, which the run tape
//! outputs and the step tape takes as an input region. That is exactly summer4's hoisting
//! (`stages.py:121-185`): the same values, computed once per run with the same operations.
//!
//! `H` has to be an input region of the step workspace, and its size is only known once the walk
//! is over, so the walk runs twice: the first pass counts the `H` entries, the second allocates
//! the region and emits the final tapes. The walk is deterministic, so both passes assign the
//! same entries.
//!
//! Every instruction is interned (CSE, spec section 4.5) by `(opcode, operand slots, immediates,
//! pool ids)`; pools are interned by content so equal data gets equal ids.
//!
//! Force of infection, `Interp`, `TableInterp` and `Lookup` are lowered by the child module
//! `lower_epi` (card M4). When the model has an initial population, `InitY0` is appended to the
//! run tape (card M3) and [`RunLayout::y0`] names its output.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use indexmap::IndexMap;
use summer4_expr::cond::{CmpOp as CondCmp, CondNode};
use summer4_expr::error::shape_repr;
use summer4_expr::kernels::{apply_binary, apply_unary};
use summer4_expr::kind::{FlowInfo, KindCtx, KindMemo, infer};
use summer4_expr::registry::FnRef;
use summer4_expr::{
    BinaryOp, ExprError, FlowReduce, Kind, Node, NodeRef, ParamLayout, StageKind, UnaryOp,
};
use summer4_taxonomy::{Kleene, PropRef, str_repr};

use crate::adjust::Adjustment;
use crate::error::ModelError;
use crate::flow::{FlowEdges, FlowKind};
use crate::init::InitialPopulation;
use crate::model::{ActualizedModel, TapeOptions};
use crate::save::{SaveLayout, SavePlan, SaveSlot, SaveTape};
use crate::split::DynamicSplit;
use crate::tape::{
    CmpOp, CodeId, FAST_KERNELS_MIN_LEN, FAST_KERNELS_MIN_STATES, IdxId, InputKind, Instr, MaskId,
    Slot, TableId, Tape, TapeBuilder,
};

#[path = "lower_acc.rs"]
mod lower_acc;
#[path = "lower_epi.rs"]
mod lower_epi;
#[path = "lower_save.rs"]
mod lower_save;

pub use lower_epi::MixingCheck;

type Result<T> = std::result::Result<T, ModelError>;

// ---- the instruction emitter ---------------------------------------------------------------

/// A [`TapeBuilder`] with common-subexpression elimination and interned pools.
pub(crate) struct Em {
    pub(crate) tb: TapeBuilder,
    /// Fold `Unary`/`Binary` whose operands are all constants (spec perf-phase-b.md section 5.1).
    pub(crate) fold: bool,
    cse: HashMap<Vec<u64>, Vec<Slot>>,
    idx: HashMap<Box<[u32]>, IdxId>,
    codes: HashMap<Box<[i32]>, CodeId>,
    masks: HashMap<Box<[bool]>, MaskId>,
    tables: HashMap<Vec<u64>, TableId>,
}

fn key_slot(key: &mut Vec<u64>, s: Slot) {
    key.push(s.off as u64);
    key.push(s.len as u64);
}

impl Em {
    pub(crate) fn new() -> Self {
        Em {
            tb: TapeBuilder::new(),
            fold: false,
            cse: HashMap::new(),
            idx: HashMap::new(),
            codes: HashMap::new(),
            masks: HashMap::new(),
            tables: HashMap::new(),
        }
    }

    /// A constant table in the pools, interned by bit pattern.
    pub(crate) fn table_pool(&mut self, v: &[f64]) -> TableId {
        let key: Vec<u64> = v.iter().map(|x| x.to_bits()).collect();
        if let Some(id) = self.tables.get(&key) {
            return *id;
        }
        let id = self.tb.table(v.to_vec());
        self.tables.insert(key, id);
        id
    }

    pub(crate) fn idx_pool(&mut self, v: &[u32]) -> IdxId {
        if let Some(id) = self.idx.get(v) {
            return *id;
        }
        let id = self.tb.idx(v.to_vec());
        self.idx.insert(v.into(), id);
        id
    }

    pub(crate) fn codes_pool(&mut self, v: &[i32]) -> CodeId {
        if let Some(id) = self.codes.get(v) {
            return *id;
        }
        let id = self.tb.codes(v.to_vec());
        self.codes.insert(v.into(), id);
        id
    }

    pub(crate) fn mask_pool(&mut self, v: &[bool]) -> MaskId {
        if let Some(id) = self.masks.get(v) {
            return *id;
        }
        let id = self.tb.mask(v.to_vec());
        self.masks.insert(v.into(), id);
        id
    }

    fn many(
        &mut self,
        key: Vec<u64>,
        make: impl FnOnce(&mut TapeBuilder) -> Vec<Slot>,
    ) -> Vec<Slot> {
        if let Some(v) = self.cse.get(&key) {
            return v.clone();
        }
        let v = make(&mut self.tb);
        self.cse.insert(key, v.clone());
        v
    }

    fn one(&mut self, key: Vec<u64>, make: impl FnOnce(&mut TapeBuilder) -> Slot) -> Slot {
        self.many(key, |tb| vec![make(tb)])[0]
    }

    pub(crate) fn unary(&mut self, op: UnaryOp, x: Slot) -> Slot {
        if self.fold
            && let Some(xv) = self.tb.const_values(x).map(|v| v.to_vec())
        {
            let vals: Vec<f64> = xv.iter().map(|&a| apply_unary::<f64>(op, a)).collect();
            return self.tb.constant(&vals);
        }
        let mut key = vec![1, op as u64];
        key_slot(&mut key, x);
        self.one(key, |tb| {
            let out = tb.alloc(x.n());
            tb.push(Instr::Unary { op, x, out });
            out
        })
    }

    pub(crate) fn binary(&mut self, op: BinaryOp, a: Slot, b: Slot) -> Slot {
        if self.fold
            && let (Some(av), Some(bv)) = (
                self.tb.const_values(a).map(|v| v.to_vec()),
                self.tb.const_values(b).map(|v| v.to_vec()),
            )
        {
            let n = av.len().max(bv.len());
            let vals: Vec<f64> = (0..n)
                .map(|i| {
                    let x = if av.len() == 1 { av[0] } else { av[i] };
                    let y = if bv.len() == 1 { bv[0] } else { bv[i] };
                    apply_binary::<f64>(op, x, y)
                })
                .collect();
            return self.tb.constant(&vals);
        }
        let mut key = vec![2, op as u64];
        key_slot(&mut key, a);
        key_slot(&mut key, b);
        self.one(key, |tb| {
            let out = tb.alloc(a.n().max(b.n()));
            tb.push(Instr::Binary { op, a, b, out });
            out
        })
    }

    pub(crate) fn cmp(&mut self, op: CmpOp, a: Slot, b: Slot) -> Slot {
        let mut key = vec![3, op as u64];
        key_slot(&mut key, a);
        key_slot(&mut key, b);
        self.one(key, |tb| {
            let out = tb.alloc(a.n().max(b.n()));
            tb.push(Instr::CmpMask { op, a, b, out });
            out
        })
    }

    pub(crate) fn mask_and(&mut self, a: Slot, b: Slot) -> Slot {
        let mut key = vec![4];
        key_slot(&mut key, a);
        key_slot(&mut key, b);
        self.one(key, |tb| {
            let out = tb.alloc(a.n().max(b.n()));
            tb.push(Instr::MaskAnd { a, b, out });
            out
        })
    }

    pub(crate) fn mask_or(&mut self, a: Slot, b: Slot) -> Slot {
        let mut key = vec![5];
        key_slot(&mut key, a);
        key_slot(&mut key, b);
        self.one(key, |tb| {
            let out = tb.alloc(a.n().max(b.n()));
            tb.push(Instr::MaskOr { a, b, out });
            out
        })
    }

    pub(crate) fn mask_not(&mut self, x: Slot) -> Slot {
        let mut key = vec![6];
        key_slot(&mut key, x);
        self.one(key, |tb| {
            let out = tb.alloc(x.n());
            tb.push(Instr::MaskNot { x, out });
            out
        })
    }

    pub(crate) fn where_(&mut self, c: Slot, a: Slot, b: Slot) -> Slot {
        let mut key = vec![7];
        key_slot(&mut key, c);
        key_slot(&mut key, a);
        key_slot(&mut key, b);
        self.one(key, |tb| {
            let out = tb.alloc(c.n().max(a.n()).max(b.n()));
            tb.push(Instr::Where { c, a, b, out });
            out
        })
    }

    pub(crate) fn copy(&mut self, src: Slot) -> Slot {
        let mut key = vec![8];
        key_slot(&mut key, src);
        self.one(key, |tb| {
            let out = tb.alloc(src.n());
            tb.push(Instr::Copy { src, out });
            out
        })
    }

    pub(crate) fn stack(&mut self, xs: &[Slot]) -> Slot {
        let mut key = vec![9];
        for x in xs {
            key_slot(&mut key, *x);
        }
        let xs: Box<[Slot]> = xs.into();
        self.one(key, |tb| {
            let out = tb.alloc(xs.iter().map(|s| s.n()).sum());
            tb.push(Instr::Stack { xs, out });
            out
        })
    }

    pub(crate) fn gather(&mut self, x: Slot, idx: IdxId, n: usize) -> Slot {
        let mut key = vec![10, idx.0 as u64];
        key_slot(&mut key, x);
        self.one(key, |tb| {
            let out = tb.alloc(n);
            tb.push(Instr::Gather { x, idx, out });
            out
        })
    }

    pub(crate) fn gather_sum(&mut self, x: Slot, idx: IdxId) -> Slot {
        let mut key = vec![11, idx.0 as u64];
        key_slot(&mut key, x);
        self.one(key, |tb| {
            let out = tb.alloc(1);
            tb.push(Instr::GatherSum { x, idx, out });
            out
        })
    }

    pub(crate) fn sum(&mut self, x: Slot) -> Slot {
        let mut key = vec![12];
        key_slot(&mut key, x);
        self.one(key, |tb| {
            let out = tb.alloc(1);
            tb.push(Instr::Sum { x, out });
            out
        })
    }

    pub(crate) fn segment_sum(&mut self, x: Slot, ids: CodeId, n: usize) -> Slot {
        let mut key = vec![13, ids.0 as u64, n as u64];
        key_slot(&mut key, x);
        self.one(key, |tb| {
            let out = tb.alloc(n);
            tb.push(Instr::SegmentSum { x, ids, out });
            out
        })
    }

    pub(crate) fn pair_gather(&mut self, m: Slot, k: u32, dc: IdxId, sc: IdxId, n: usize) -> Slot {
        let mut key = vec![14, k as u64, dc.0 as u64, sc.0 as u64];
        key_slot(&mut key, m);
        self.one(key, |tb| {
            let out = tb.alloc(n);
            tb.push(Instr::PairGather { m, k, dc, sc, out });
            out
        })
    }

    pub(crate) fn mask_select(&mut self, mask: MaskId, new: Slot, prev: Slot, n: usize) -> Slot {
        let mut key = vec![15, mask.0 as u64];
        key_slot(&mut key, new);
        key_slot(&mut key, prev);
        self.one(key, |tb| {
            let out = tb.alloc(n);
            tb.push(Instr::MaskSelect {
                mask,
                new,
                prev,
                out,
            });
            out
        })
    }

    pub(crate) fn flow_mass(
        &mut self,
        rate: Slot,
        src: Option<IdxId>,
        y: Slot,
        weight: Slot,
        n: usize,
    ) -> Slot {
        let mut key = vec![16, src.map_or(u64::MAX, |s| s.0 as u64), n as u64];
        key_slot(&mut key, rate);
        key_slot(&mut key, y);
        key_slot(&mut key, weight);
        self.one(key, |tb| {
            let out = tb.alloc(n);
            tb.push(Instr::FlowMass {
                rate,
                src,
                y,
                weight,
                out,
            });
            out
        })
    }

    pub(crate) fn dyn_split(
        &mut self,
        static_w: Slot,
        terms: &[(Slot, CodeId)],
        group: IdxId,
        n_groups: u32,
        singleton: MaskId,
    ) -> Slot {
        let n = static_w.n();
        let mut key = vec![17, group.0 as u64, n_groups as u64, singleton.0 as u64];
        key_slot(&mut key, static_w);
        for (t, c) in terms {
            key_slot(&mut key, *t);
            key.push(c.0 as u64);
        }
        let terms: Box<[(Slot, CodeId)]> = terms.into();
        self.one(key, |tb| {
            let out = tb.alloc(n);
            let aux = tb.alloc(n_groups as usize);
            tb.push(Instr::DynSplit {
                static_w,
                terms,
                group,
                n_groups,
                singleton,
                out,
                aux,
            });
            out
        })
    }

    pub(crate) fn call(&mut self, f: &FnRef, args: &[Slot], out_lens: &[usize]) -> Vec<Slot> {
        let mut key = vec![18];
        key.extend(f.name().bytes().map(u64::from));
        key.push(u64::MAX);
        for a in args {
            key_slot(&mut key, *a);
        }
        for l in out_lens {
            key.push(*l as u64);
        }
        let f = f.clone();
        let args: Box<[Slot]> = args.into();
        self.many(key, |tb| {
            let outs: Box<[Slot]> = out_lens.iter().map(|&l| tb.alloc(l)).collect();
            let aux = tb.alloc(args.iter().map(|s| s.n()).sum());
            let result = outs.to_vec();
            tb.push(Instr::Call { f, args, outs, aux });
            result
        })
    }

    /// `dy = 0` (not interned: the `dy` slot is written more than once).
    pub(crate) fn zero(&mut self, n: usize) -> Slot {
        let out = self.tb.alloc(n);
        self.tb.push(Instr::Zero { out });
        out
    }

    /// `FlowAccum` (never interned: each flow updates `dy` once).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flow_accum(
        &mut self,
        rate: Slot,
        gather: Option<IdxId>,
        y: Slot,
        weight: Option<Slot>,
        minus: Option<IdxId>,
        plus: Option<IdxId>,
        dy: Slot,
        n: usize,
    ) -> Slot {
        let mass = self.tb.alloc(n);
        self.tb.push(Instr::FlowAccum {
            rate,
            gather,
            y,
            weight,
            minus,
            plus,
            dy,
            mass,
        });
        mass
    }

    /// `dy[idx] (+|-)= vals` (not interned).
    pub(crate) fn scatter_add(&mut self, dy: Slot, vals: Slot, idx: IdxId, neg: bool) {
        self.tb.push(Instr::ScatterAdd { dy, vals, idx, neg });
    }
}

// ---- values ----------------------------------------------------------------------------------

/// A lowered expression value: where it lives (`stage` picks the tape), its kind, and, for a
/// literal, its data (literals are constant slots of whichever tape reads them).
type Record = Rc<[(Arc<str>, Val)]>;

#[derive(Clone)]
struct Val {
    stage: StageKind,
    slot: Slot,
    kind: Kind,
    konst: Option<Rc<[f64]>>,
    /// The fields of a record-valued call.
    rec: Option<Record>,
}

impl Val {
    fn at(stage: StageKind, slot: Slot, kind: Kind) -> Val {
        Val {
            stage,
            slot,
            kind,
            konst: None,
            rec: None,
        }
    }

    fn lit(data: &[f64], kind: Kind) -> Val {
        Val {
            stage: StageKind::Run,
            slot: Slot { off: 0, len: 0 },
            kind,
            konst: Some(data.into()),
            rec: None,
        }
    }
}

/// Where the run tape keeps its pieces.
#[derive(Clone, Debug)]
pub struct RunLayout {
    /// The flat parameter vector `p` (input region).
    pub p: Slot,
    /// Run-workspace slot of each `H` entry, in `H` order.
    pub h_slots: Vec<Slot>,
    /// Initial state output: the slot holding `y0` when the model has an initial population
    /// (the run tape ends in `InitY0`), else `None`. [`crate::Prepared`] reads `y0` from here.
    pub y0: Option<Slot>,
    /// Run-workspace slot of each closed root (card M5a), in the order given.
    pub closed: Vec<Slot>,
}

/// Where the step tape keeps its pieces.
#[derive(Clone, Debug)]
pub struct StepLayout {
    /// Time input.
    pub t: Slot,
    /// State input.
    pub y: Slot,
    /// The hoisted-values input region `H`.
    pub h: Slot,
    /// The `dy` output.
    pub dy: Slot,
    /// Per flow, in topological order: the per-edge mass.
    pub mass: Vec<Slot>,
    /// Captured grouped values: name to (kind, slot), in capture-metadata order.
    pub captures: IndexMap<Arc<str>, (Kind, Slot)>,
    /// Mixing matrices with `check_reciprocal` (checked host-side, break N10).
    pub mixing_checks: Vec<MixingCheck>,
    /// The hidden accumulator states (spec cumulative-outputs.md), when the plan has any.
    pub acc: Option<AccLayout>,
}

/// The accumulator input region of a step tape and the outputs that drive it.
#[derive(Clone, Debug)]
pub struct AccLayout {
    /// The accumulator input region (length `n_acc`).
    pub y: Slot,
    /// Per block: its `dacc` output slot and its offset in the accumulator vector.
    pub blocks: Vec<(Slot, usize)>,
}

/// The result of lowering.
pub(crate) struct Lowered {
    pub run: Tape,
    pub step: Tape,
    pub run_layout: RunLayout,
    pub step_layout: StepLayout,
    /// The save tape and its layout, when lowered with [`LowerExtras`].
    pub save: Option<SaveTape>,
}

/// Save requests and closed roots appended to the step and run tapes (card M5a).
pub(crate) struct LowerExtras<'e> {
    /// The expanded save plan.
    pub saves: &'e SavePlan,
    /// Run-stage expressions evaluated once per run.
    pub closed: &'e [NodeRef],
}

/// Lower an actualized model. `params` is the flat parameter layout of its expressions.
pub(crate) fn lower_model(
    am: &ActualizedModel,
    params: &ParamLayout,
    init: Option<&InitialPopulation>,
    extras: Option<&LowerExtras<'_>>,
    opts: TapeOptions,
) -> Result<Lowered> {
    // Card A6: on tiny state spaces the fast interpreter falls back (see `tiny_fallback`), and
    // fused one-element flows then cost a little more than the reference `FlowMass` + scatters.
    // Keep the reference instruction stream so the default compile matches reference cost.
    let mut opts = opts;
    if am.pmap.size() < FAST_KERNELS_MIN_STATES {
        opts.fuse_flows = false;
        opts.matvec_transpose = false;
        opts.fuse_mul_chains = false;
    }
    let acc_plan = extras
        .map(|ex| lower_acc::plan_accumulators(am, ex.saves))
        .transpose()?;
    let acc_plan = acc_plan.as_ref();
    let first = Lowerer::new(am, params, init, extras, acc_plan, None, opts).walk()?;
    let n_h: usize = first.h_slots.iter().map(|s| s.n()).sum();
    let second = Lowerer::new(am, params, init, extras, acc_plan, Some(n_h), opts).walk()?;
    debug_assert_eq!(first.h_slots, second.h_slots);
    Ok(second.into_lowered())
}

// ---- the lowerer -----------------------------------------------------------------------------

struct Lowerer<'a> {
    am: &'a ActualizedModel,
    params: &'a ParamLayout,
    run: Em,
    step: Em,
    p_slot: Slot,
    t_slot: Slot,
    y_slot: Slot,
    acc_plan: Option<&'a lower_acc::AccPlan>,
    /// The accumulator input region (`None` without accumulators).
    acc: Option<Slot>,
    /// Per block: the `dacc` output slot (filled by `walk`).
    dacc: Vec<Slot>,
    h_region: Option<Slot>,
    h_slots: Vec<Slot>,
    h_map: HashMap<Slot, Slot>,
    h_len: usize,
    memo: HashMap<*const Node, Val>,
    kind_memo: KindMemo,
    captures: IndexMap<Arc<str>, (Kind, Slot)>,
    mixing_checks: Vec<MixingCheck>,
    init: Option<&'a InitialPopulation>,
    extras: Option<&'a LowerExtras<'a>>,
    opts: TapeOptions,
    // filled by `walk`
    n_step: usize,
    saves: IndexMap<Arc<str>, SaveSlot>,
    closed: Vec<Slot>,
    dy: Slot,
    mass: Vec<Slot>,
    y0: Option<Slot>,
}

struct Walked<'a> {
    low: Lowerer<'a>,
    h_slots: Vec<Slot>,
}

impl<'a> Walked<'a> {
    fn into_lowered(self) -> Lowered {
        let l = self.low;
        let h = l.h_region.unwrap_or(Slot { off: 0, len: 0 });
        // Order the captures as the capture metadata does.
        let mut captures = IndexMap::new();
        for c in &l.am.captures {
            if let Some(v) = l.captures.get(&c.name) {
                captures.insert(c.name.clone(), v.clone());
            }
        }
        for (k, v) in &l.captures {
            captures.entry(k.clone()).or_insert_with(|| v.clone());
        }
        let step_layout = StepLayout {
            t: l.t_slot,
            y: l.y_slot,
            h,
            dy: l.dy,
            mass: l.mass,
            captures,
            mixing_checks: l.mixing_checks,
            acc: l.acc.map(|y| AccLayout {
                y,
                blocks: l
                    .dacc
                    .iter()
                    .copied()
                    .zip(l.acc_plan.expect("accumulators have a plan").blocks.iter())
                    .map(|(s, b)| (s, b.offset))
                    .collect(),
            }),
        };
        let run_layout = RunLayout {
            p: l.p_slot,
            h_slots: self.h_slots,
            y0: l.y0,
            closed: l.closed,
        };
        let mut full = l.step.tb.finish();
        full.fast_kernels = l.opts.fast_kernels;
        // Card A6: on tiny workspaces the fast interpreter's per-instruction overhead loses to
        // the reference (P7: ~0.70× with fast_kernels alone). Keep `fast_kernels` as requested
        // (equivalence tests read it) and fall back only in the execution path.
        full.tiny_fallback = l.opts.fast_kernels && full.layout.len < FAST_KERNELS_MIN_LEN;
        full.activity_index = l.opts.activity_index;
        full.matvec_blocked = l.opts.matvec_blocked;
        let mut run = l.run.tb.finish();
        run.fast_kernels = l.opts.fast_kernels;
        run.tiny_fallback = l.opts.fast_kernels && run.layout.len < FAST_KERNELS_MIN_LEN;
        run.activity_index = l.opts.activity_index;
        run.matvec_blocked = l.opts.matvec_blocked;
        // Card C2: fuse Mul / MaskSelect runs into MulChain on the step (and save) tape.
        let (full, n_step) = if l.opts.fuse_mul_chains && full.takes_fast_path() {
            let protected = protected_step_slots(&step_layout, &l.saves);
            let boundary = if l.extras.is_some() {
                l.n_step
            } else {
                full.instrs.len()
            };
            crate::tape::fuse_mul_chains(&full, &protected, boundary)
        } else {
            (full, l.n_step)
        };
        let (step, save) = if l.extras.is_some() {
            // The step tape is taken before slicing so it is unchanged. Layout and pools stay
            // shared, so one workspace serves both.
            let step = full.prefix(n_step);
            let width = l.saves.values().map(|s| s.width).sum();
            let save_tape = if l.opts.slice_save_tape {
                let keep: Vec<Slot> = l.saves.values().map(|s| s.slot).collect();
                full.slice_to(&keep)
            } else {
                full
            };
            let layout = SaveLayout {
                requests: l.saves,
                width,
            };
            (
                step,
                Some(SaveTape {
                    tape: save_tape,
                    layout,
                }),
            )
        } else {
            (full, None)
        };
        Lowered {
            run,
            step,
            run_layout,
            step_layout,
            save,
        }
    }
}

/// Every step-workspace slot read from outside the step and save tapes: `dy`, the flow masses,
/// the captures, the mixing checks' matrices and populations, and the save requests.
fn protected_step_slots(step: &StepLayout, saves: &IndexMap<Arc<str>, SaveSlot>) -> Vec<Slot> {
    let mut out = Vec::with_capacity(
        1 + step.mass.len() + step.captures.len() + 2 * step.mixing_checks.len() + saves.len(),
    );
    out.push(step.dy);
    out.extend(step.mass.iter().copied());
    out.extend(step.captures.values().map(|(_, s)| *s));
    for c in &step.mixing_checks {
        out.push(c.matrix);
        out.push(c.population);
    }
    out.extend(saves.values().map(|s| s.slot));
    if let Some(a) = &step.acc {
        out.extend(a.blocks.iter().map(|(s, _)| *s));
    }
    out
}

/// Whether `ids` is `0..n` (a gather by it is a copy).
fn is_identity(ids: &[u32], n: usize) -> bool {
    ids.len() == n && ids.iter().enumerate().all(|(i, &g)| g as usize == i)
}

fn gather_of(fe: &FlowEdges) -> &[u32] {
    match fe.kind {
        FlowKind::Entry => fe.dest_idx.as_deref(),
        _ => fe.src_idx.as_deref(),
    }
    .expect("actualized flow has its gather index")
}

fn cond_op(op: CondCmp) -> CmpOp {
    match op {
        CondCmp::Lt => CmpOp::Lt,
        CondCmp::Le => CmpOp::Le,
        CondCmp::Gt => CmpOp::Gt,
        CondCmp::Ge => CmpOp::Ge,
    }
}

impl<'a> Lowerer<'a> {
    fn new(
        am: &'a ActualizedModel,
        params: &'a ParamLayout,
        init: Option<&'a InitialPopulation>,
        extras: Option<&'a LowerExtras<'a>>,
        acc_plan: Option<&'a lower_acc::AccPlan>,
        h_total: Option<usize>,
        opts: TapeOptions,
    ) -> Self {
        let mut run = Em::new();
        let mut step = Em::new();
        run.fold = opts.fold_constants;
        step.fold = opts.fold_constants;
        let p_slot = run.tb.input(InputKind::Params, params.len());
        let t_slot = step.tb.input(InputKind::Time, 1);
        let y_slot = step.tb.input(InputKind::State, am.pmap.size());
        let acc = acc_plan
            .filter(|a| a.n_acc > 0)
            .map(|a| step.tb.input(InputKind::Accumulator, a.n_acc));
        let h_region = h_total.map(|n| step.tb.input(InputKind::Hoisted, n));
        Lowerer {
            am,
            params,
            run,
            step,
            p_slot,
            t_slot,
            y_slot,
            acc_plan,
            acc,
            dacc: Vec::new(),
            h_region,
            h_slots: Vec::new(),
            h_map: HashMap::new(),
            h_len: 0,
            memo: HashMap::new(),
            kind_memo: KindMemo::new(),
            captures: IndexMap::new(),
            mixing_checks: Vec::new(),
            init,
            extras,
            opts,
            n_step: 0,
            saves: IndexMap::new(),
            closed: Vec::new(),
            dy: Slot { off: 0, len: 0 },
            mass: Vec::new(),
            y0: None,
        }
    }

    // ---- stage plumbing

    fn kind_of(&mut self, node: &Node) -> Result<Kind> {
        let am = self.am;
        let flows = |name: &str| {
            am.flow(name).map(|f| FlowInfo {
                n_edges: f.n_edges(),
            })
        };
        let cx = KindCtx {
            pmap: &am.pmap,
            params: self.params,
            flows: &flows,
        };
        Ok(infer(node, &cx, &mut self.kind_memo)?)
    }

    fn kind_len(&self, k: &Kind) -> usize {
        match k {
            Kind::Scalar => 1,
            Kind::Grouped(p) => p.n_traits(),
            Kind::PerCompartment => self.am.pmap.size(),
            Kind::PerEdge(f) => self.am.flow(f).map_or(0, |f| f.n_edges()),
            Kind::Array(s) => s.iter().product(),
            Kind::Record(_) => 0,
        }
    }

    /// The slot of a run-stage `v` on the run tape.
    fn run_slot(&mut self, v: &Val) -> Slot {
        match &v.konst {
            Some(k) => self.run.tb.constant(k),
            None => v.slot,
        }
    }

    /// Entry of `H` for a run-tape slot (allocating it on first use).
    fn hoist(&mut self, run_slot: Slot) -> Slot {
        if let Some(s) = self.h_map.get(&run_slot) {
            return *s;
        }
        let base = self.h_region.map_or(0, |r| r.off);
        let s = Slot {
            off: base + self.h_len as u32,
            len: run_slot.len,
        };
        self.h_len += run_slot.n();
        self.h_slots.push(run_slot);
        self.h_map.insert(run_slot, s);
        s
    }

    /// The slot of `v` on the step tape: its own slot, a constant, or its `H` entry.
    fn step_slot(&mut self, v: &Val) -> Slot {
        if v.stage == StageKind::Step {
            return v.slot;
        }
        match &v.konst {
            Some(k) => self.step.tb.constant(k),
            None => self.hoist(v.slot),
        }
    }

    fn slot_in(&mut self, v: &Val, stage: StageKind) -> Slot {
        if stage == StageKind::Run {
            self.run_slot(v)
        } else {
            self.step_slot(v)
        }
    }

    fn em(&mut self, stage: StageKind) -> &mut Em {
        if stage == StageKind::Run {
            &mut self.run
        } else {
            &mut self.step
        }
    }

    // ---- expressions

    fn lower(&mut self, node: &NodeRef) -> Result<Val> {
        let key = Arc::as_ptr(node);
        if let Some(v) = self.memo.get(&key) {
            return Ok(v.clone());
        }
        let v = self.lower_uncached(node)?;
        self.memo.insert(key, v.clone());
        Ok(v)
    }

    fn un(&mut self, op: UnaryOp, a: &Val, kind: Kind) -> Val {
        let stage = a.stage;
        let x = self.slot_in(a, stage);
        let out = self.em(stage).unary(op, x);
        Val::at(stage, out, kind)
    }

    fn bin(&mut self, op: BinaryOp, a: &Val, b: &Val, kind: Kind) -> Val {
        let stage = a.stage.max(b.stage);
        let (x, y) = (self.slot_in(a, stage), self.slot_in(b, stage));
        let out = self.em(stage).binary(op, x, y);
        Val::at(stage, out, kind)
    }

    fn lower_uncached(&mut self, node: &NodeRef) -> Result<Val> {
        let kind = self.kind_of(node)?;
        if let Kind::Record(_) = kind
            && !matches!(&**node, Node::Call { .. })
        {
            return Err(ExprError::RecordKind.into());
        }
        let pmap = self.am.pmap.clone();
        Ok(match &**node {
            Node::Const(x) => Val::lit(&[*x], kind),
            Node::ArrayConst(a) => Val::lit(&a.data, kind),
            Node::Param(path) => {
                let e = self.params.get(path)?;
                let src = Slot {
                    off: self.p_slot.off + e.offset as u32,
                    len: e.len as u32,
                };
                let out = self.run.copy(src);
                Val::at(StageKind::Run, out, kind)
            }
            Node::Time => Val::at(StageKind::Step, self.t_slot, kind),
            Node::State => Val::at(StageKind::Step, self.y_slot, kind),
            Node::FlowRef { flow, reduce } => {
                let pos = self
                    .am
                    .flows
                    .iter()
                    .position(|f| f.name == *flow)
                    .filter(|&i| i < self.mass.len())
                    .ok_or_else(|| ExprError::UnknownFlow {
                        name: flow.to_string(),
                    })?;
                let mass = self.mass[pos];
                let out = match reduce {
                    FlowReduce::Identity => mass,
                    FlowReduce::Sum => self.step.sum(mass),
                    FlowReduce::SumBy(p) => {
                        let prop = pmap.get_property(p)?;
                        let col = pmap.column(PropRef::Name(p))?;
                        let ids: Vec<i32> = gather_of(&self.am.flows[pos])
                            .iter()
                            .map(|&g| col[g as usize] as i32)
                            .collect();
                        let ids = self.step.codes_pool(&ids);
                        self.step.segment_sum(mass, ids, prop.n_traits())
                    }
                };
                Val::at(StageKind::Step, out, kind)
            }
            Node::Reduce { group_by, where_ } => {
                let y = self.y_slot;
                let out = match (group_by, where_) {
                    (None, None) => self.step.sum(y),
                    (None, Some(sel)) => {
                        let rows = pmap.select(sel)?;
                        let idx = self.step.idx_pool(&rows);
                        self.step.gather_sum(y, idx)
                    }
                    (Some(p), w) => {
                        let prop = pmap.get_property(p)?;
                        let col = pmap.column(PropRef::Name(p))?;
                        let keep = match w {
                            Some(sel) => Some(pmap.kleene(sel)?),
                            None => None,
                        };
                        let ids: Vec<i32> = (0..pmap.size())
                            .map(|c| {
                                let kept = keep.as_ref().is_none_or(|k| k[c] != Kleene::False);
                                if col[c] >= 0 && kept {
                                    col[c] as i32
                                } else {
                                    -1
                                }
                            })
                            .collect();
                        let ids = self.step.codes_pool(&ids);
                        self.step.segment_sum(y, ids, prop.n_traits())
                    }
                };
                Val::at(StageKind::Step, out, kind)
            }
            Node::Unary { op, arg } => {
                let a = self.lower(arg)?;
                self.un(*op, &a, kind)
            }
            Node::Binary { op, lhs, rhs } => {
                let a = self.lower(lhs)?;
                let b = self.lower(rhs)?;
                self.bin(*op, &a, &b, kind)
            }
            Node::GaussianPulse {
                arg,
                centre,
                width,
                height,
            } => {
                // `h * exp(-0.5 * ((x - c) / w)^2)` as the spec's instruction sequence.
                let x = self.lower(arg)?;
                let c = self.lower(centre)?;
                let w = self.lower(width)?;
                let h = self.lower(height)?;
                let d = self.bin(BinaryOp::Sub, &x, &c, kind.clone());
                let z = self.bin(BinaryOp::Div, &d, &w, kind.clone());
                let q = self.bin(BinaryOp::Mul, &z, &z, kind.clone());
                let half = Val::lit(&[-0.5], Kind::Scalar);
                let hq = self.bin(BinaryOp::Mul, &half, &q, kind.clone());
                let e = self.un(UnaryOp::Exp, &hq, kind.clone());
                self.bin(BinaryOp::Mul, &h, &e, kind)
            }
            Node::Capture { name, inner } => {
                let v = self.lower(inner)?;
                let s = self.step_slot(&v);
                self.captures.insert(name.clone(), (kind.clone(), s));
                Val::at(StageKind::Step, s, kind)
            }
            Node::Call { f, args } => {
                let vals = args
                    .iter()
                    .map(|a| self.lower(a))
                    .collect::<Result<Vec<_>>>()?;
                let stage = vals.iter().map(|v| v.stage).max().unwrap_or(StageKind::Run);
                let slots: Vec<Slot> = vals.iter().map(|v| self.slot_in(v, stage)).collect();
                match &kind {
                    Kind::Record(fields) => {
                        let lens: Vec<usize> =
                            fields.iter().map(|f| self.kind_len(&f.kind)).collect();
                        let outs = self.em(stage).call(f, &slots, &lens);
                        let rec: Vec<(Arc<str>, Val)> = fields
                            .iter()
                            .zip(&outs)
                            .map(|(f, s)| (f.name.clone(), Val::at(stage, *s, f.kind.clone())))
                            .collect();
                        Val {
                            stage,
                            slot: Slot { off: 0, len: 0 },
                            kind: kind.clone(),
                            konst: None,
                            rec: Some(rec.into()),
                        }
                    }
                    k => {
                        let len = self.kind_len(k);
                        let outs = self.em(stage).call(f, &slots, &[len]);
                        Val::at(stage, outs[0], kind.clone())
                    }
                }
            }
            Node::Field { arg, name } => {
                let v = self.lower(arg)?;
                let rec = v.rec.as_ref().ok_or_else(|| ExprError::FieldOnNonRecord {
                    name: name.to_string(),
                    kind: v.kind.to_string(),
                })?;
                rec.iter()
                    .find(|(n, _)| n == name)
                    .map(|(_, v)| v.clone())
                    .ok_or_else(|| ExprError::UnknownField {
                        name: name.to_string(),
                    })?
            }
            Node::Item { arg, index } => {
                let a = self.lower(arg)?;
                let chunk = self.kind_len(&kind);
                match &a.konst {
                    Some(k) => Val::lit(&k[index * chunk..(index + 1) * chunk], kind),
                    None => {
                        let src = Slot {
                            off: a.slot.off + (index * chunk) as u32,
                            len: chunk as u32,
                        };
                        let out = self.em(a.stage).copy(src);
                        Val::at(a.stage, out, kind)
                    }
                }
            }
            Node::Where { cond, then, else_ } => {
                let c = self.lower_cond(cond)?;
                let a = self.lower(then)?;
                let b = self.lower(else_)?;
                let stage = c.stage.max(a.stage).max(b.stage);
                let (cs, as_, bs) = (
                    self.slot_in(&c, stage),
                    self.slot_in(&a, stage),
                    self.slot_in(&b, stage),
                );
                let out = self.em(stage).where_(cs, as_, bs);
                Val::at(stage, out, kind)
            }
            Node::Foi(f) => self.lower_foi(f, kind)?,
            Node::Interp {
                kind: ik,
                breakpoints,
                values,
                arg,
                sharpness,
            } => self.lower_interp(*ik, breakpoints, values, arg, *sharpness, kind)?,
            Node::TableInterp {
                kind: ik,
                times,
                values,
                arg,
                sharpness,
                ..
            } => self.lower_table_interp(*ik, times, values, arg, *sharpness, kind)?,
            Node::Lookup {
                table,
                index,
                clamp,
            } => self.lower_lookup(table, index, *clamp, kind)?,
            Node::Stack(parts) => self.lower_stack(parts, kind)?,
            Node::KnotDerivs {
                rule,
                order,
                breakpoints,
                values,
            } => self.lower_knot_derivs(rule, *order, breakpoints, values, kind)?,
            Node::HermiteInterp {
                order,
                arg,
                breakpoints,
                values,
                derivs,
                ..
            } => self.lower_hermite(*order, arg, breakpoints, values, derivs, kind)?,
            Node::Saved(_) | Node::OutputRef(_) | Node::PostOp { .. } => {
                return Err(ExprError::PostKind { node: "post node" }.into());
            }
        })
    }

    fn lower_cond(&mut self, cond: &CondNode) -> Result<Val> {
        let mask_kind = Kind::Scalar;
        Ok(match cond {
            CondNode::Cmp { op, lhs, rhs } => {
                let a = self.lower(lhs)?;
                let b = self.lower(rhs)?;
                let stage = a.stage.max(b.stage);
                let (x, y) = (self.slot_in(&a, stage), self.slot_in(&b, stage));
                let out = self.em(stage).cmp(cond_op(*op), x, y);
                Val::at(stage, out, mask_kind)
            }
            CondNode::And(l, r) | CondNode::Or(l, r) => {
                let a = self.lower_cond(l)?;
                let b = self.lower_cond(r)?;
                let stage = a.stage.max(b.stage);
                let (x, y) = (self.slot_in(&a, stage), self.slot_in(&b, stage));
                let out = if matches!(cond, CondNode::And(..)) {
                    self.em(stage).mask_and(x, y)
                } else {
                    self.em(stage).mask_or(x, y)
                };
                Val::at(stage, out, mask_kind)
            }
            CondNode::Not(c) => {
                let a = self.lower_cond(c)?;
                let x = self.slot_in(&a, a.stage);
                let out = self.em(a.stage).mask_not(x);
                Val::at(a.stage, out, mask_kind)
            }
        })
    }

    // ---- alignment (spec section 4.3)

    /// Put the value `v` on the step tape aligned to the edges of `fe` (`_align_rate`): the
    /// result has one element (scalar) or one per edge.
    fn align(&mut self, v: &Val, fe: &FlowEdges) -> Result<Slot> {
        let pmap = self.am.pmap.clone();
        let (n, e) = (pmap.size(), fe.n_edges());
        let gather = gather_of(fe);
        match &v.kind {
            Kind::Grouped(p) => {
                let col = pmap.column(PropRef::Name(p.name()))?;
                let mut ids = Vec::with_capacity(gather.len());
                for &g in gather {
                    let c = col[g as usize];
                    if c < 0 {
                        return Err(ModelError::AlignGrouped {
                            prop: str_repr(p.name()),
                        });
                    }
                    ids.push(c as u32);
                }
                let x = self.step_slot(v);
                if self.opts.elide_identity_gather && is_identity(&ids, x.n()) {
                    return Ok(x);
                }
                let idx = self.step.idx_pool(&ids);
                Ok(self.step.gather(x, idx, ids.len()))
            }
            Kind::Array(s)
                if s.len() == 2
                    && fe
                        .pair
                        .as_ref()
                        .is_some_and(|pc| s[0] == pc.k as usize && s[1] == pc.k as usize) =>
            {
                let pc = fe.pair.as_ref().expect("checked above");
                let m = self.step_slot(v);
                let dc = self.step.idx_pool(&pc.dest);
                let sc = self.step.idx_pool(&pc.src);
                Ok(self.step.pair_gather(m, pc.k, dc, sc, pc.dest.len()))
            }
            Kind::Scalar => Ok(self.step_slot(v)),
            Kind::PerCompartment => {
                let x = self.step_slot(v);
                if self.opts.elide_identity_gather && is_identity(gather, x.n()) {
                    return Ok(x);
                }
                let idx = self.step.idx_pool(gather);
                Ok(self.step.gather(x, idx, gather.len()))
            }
            Kind::Array(s) if s.len() == 1 && s[0] == n => {
                let x = self.step_slot(v);
                if self.opts.elide_identity_gather && is_identity(gather, x.n()) {
                    return Ok(x);
                }
                let idx = self.step.idx_pool(gather);
                Ok(self.step.gather(x, idx, gather.len()))
            }
            Kind::Array(s) if s.len() == 1 && s[0] == e => Ok(self.step_slot(v)),
            // Break N7: a `PerEdge` value is used as is when its edge count equals this flow's;
            // summer4 would gather it by compartment when the edge count equals the map size.
            Kind::PerEdge(g) if self.kind_len(&Kind::PerEdge(g.clone())) == e => {
                Ok(self.step_slot(v))
            }
            other => {
                let last = match other {
                    Kind::Array(s) => s.last().copied().unwrap_or(1),
                    k => self.kind_len(k),
                };
                let hint = match pmap.parent_row() {
                    Some(pr) if pr.iter().max().is_some_and(|m| *m as usize + 1 == last) => {
                        " It matches the size of the map this one was stratified from; lift it \
                         with arr[..., pmap.parent_row]."
                            .to_string()
                    }
                    _ => String::new(),
                };
                Err(ModelError::AlignLastAxis {
                    n: last,
                    size: n,
                    edges: e,
                    hint,
                })
            }
        }
    }

    fn align_node(&mut self, node: &NodeRef, fe: &FlowEdges) -> Result<Slot> {
        let v = self.lower(node)?;
        self.align(&v, fe)
    }

    // ---- flows (spec section 4.4)

    fn dyn_weight(&mut self, fe: &FlowEdges, d: &DynamicSplit, static_w: Slot) -> Result<Slot> {
        let mut terms = Vec::with_capacity(d.names.len());
        for (r, name) in d.names.iter().enumerate() {
            let mut vals = Vec::with_capacity(d.values[r].len());
            for (j, node) in d.values[r].iter().enumerate() {
                let v = self.lower(node)?;
                if v.kind != Kind::Scalar {
                    let shape = match &v.kind {
                        Kind::Array(s) => shape_repr(s),
                        k => shape_repr(&[self.kind_len(k)]),
                    };
                    return Err(ModelError::SplitNotScalar {
                        flow: str_repr(&fe.name),
                        prop: str_repr(name),
                        trait_: str_repr(&d.traits[r][j]),
                        shape,
                    });
                }
                vals.push(v);
            }
            let table = if vals.iter().all(|v| v.konst.is_some()) {
                let data: Vec<f64> = vals
                    .iter()
                    .map(|v| v.konst.as_ref().expect("literal")[0])
                    .collect();
                self.step.tb.constant(&data)
            } else if vals.iter().all(|v| v.stage == StageKind::Run) {
                let xs: Vec<Slot> = vals.iter().map(|v| self.run_slot(v)).collect();
                let stacked = self.run.stack(&xs);
                self.hoist(stacked)
            } else {
                let xs: Vec<Slot> = vals.iter().map(|v| self.step_slot(v)).collect();
                self.step.stack(&xs)
            };
            let codes = self.step.codes_pool(&d.codes[r]);
            terms.push((table, codes));
        }
        let group = self.step.idx_pool(&d.group);
        let singleton = self.step.mask_pool(&d.singleton);
        Ok(self
            .step
            .dyn_split(static_w, &terms, group, d.n_groups, singleton))
    }

    fn apply_adjustments(&mut self, mut prev: Slot, fe: &FlowEdges) -> Result<Slot> {
        for (adj, mask) in fe.adjust.iter().zip(&fe.adjust_masks) {
            let new = match adj {
                Adjustment::Transform { f, args, .. } => {
                    let mut slots = vec![prev];
                    for a in args {
                        slots.push(self.align_node(a.node(), fe)?);
                    }
                    let len = slots.iter().map(|s| s.n()).max().unwrap_or(1);
                    self.step.call(f, &slots, &[len])[0]
                }
                Adjustment::Overwrite { value, .. } => self.align_node(value.node(), fe)?,
                Adjustment::Multiply { value, .. } => {
                    let v = self.lower(value.node())?;
                    if self.opts.fold_constants
                        && let (Some(k), Some(m)) = (&v.konst, mask)
                        && v.kind == Kind::Scalar
                        && k[0].is_finite()
                        && prev.n() == m.len()
                    {
                        let c = k[0];
                        let f: Vec<f64> = m.iter().map(|&on| if on { c } else { 1.0 }).collect();
                        let fs = self.step.tb.constant(&f);
                        prev = self.step.binary(BinaryOp::Mul, prev, fs);
                        continue;
                    }
                    let aligned = self.align(&v, fe)?;
                    self.step.binary(BinaryOp::Mul, prev, aligned)
                }
            };
            prev = match mask {
                Some(m) => {
                    let mid = self.step.mask_pool(m);
                    self.step.mask_select(mid, new, prev, m.len())
                }
                None => new,
            };
        }
        Ok(prev)
    }

    fn walk(mut self) -> Result<Walked<'a>> {
        let am = self.am;
        let fuse = self.opts.fuse_flows;
        // Fused flows: `dy` is zeroed first and each flow's `FlowAccum` updates it.
        let fused_dy = fuse.then(|| self.step.zero(am.pmap.size()));
        // Per flow: rate, scale, adjustments, weight, mass.
        for fe in &am.flows {
            let e = fe.n_edges();
            let rate_node = fe.rate.clone();
            let mut rate = self.align_node(&rate_node, fe)?;
            if !(fe.scale.iter().all(|&s| s == 1.0) && fe.pair.is_none()) {
                let sc = self.step.tb.constant(&fe.scale);
                rate = self.step.binary(BinaryOp::Mul, rate, sc);
            }
            rate = self.apply_adjustments(rate, fe)?;
            if let Some(dy) = fused_dy {
                let weight = match &fe.dynamic_split {
                    Some(d) => {
                        let static_w = self.step.tb.constant(&fe.weight);
                        Some(self.dyn_weight(fe, d, static_w)?)
                    }
                    None if fe.weight.iter().all(|w| *w == 1.0) => None,
                    None => Some(self.step.tb.constant(&fe.weight)),
                };
                let gather = if fe.kind == FlowKind::Entry || fe.absolute {
                    None
                } else {
                    let rows = fe.src_idx.as_deref().expect("source rows");
                    Some(self.step.idx_pool(rows))
                };
                let (src, dest) = (fe.src_idx.as_deref(), fe.dest_idx.as_deref());
                let minus = match (fe.kind, src) {
                    (FlowKind::Transition | FlowKind::Exit, Some(rows)) => {
                        Some(self.step.idx_pool(rows))
                    }
                    _ => None,
                };
                let plus = match (fe.kind, dest) {
                    (FlowKind::Transition | FlowKind::Entry, Some(rows)) => {
                        Some(self.step.idx_pool(rows))
                    }
                    _ => None,
                };
                let y = self.y_slot;
                let mass = self
                    .step
                    .flow_accum(rate, gather, y, weight, minus, plus, dy, e);
                self.mass.push(mass);
                continue;
            }
            let static_w = self.step.tb.constant(&fe.weight);
            let weight = match &fe.dynamic_split {
                Some(d) => self.dyn_weight(fe, d, static_w)?,
                None => static_w,
            };
            let src = if fe.kind == FlowKind::Entry || fe.absolute {
                None
            } else {
                let rows = fe.src_idx.as_deref().expect("source rows");
                Some(self.step.idx_pool(rows))
            };
            let y = self.y_slot;
            let mass = self.step.flow_mass(rate, src, y, weight, e);
            self.mass.push(mass);
        }
        // Card M3: the initial population ends the run tape.
        if let Some(pop) = self.init {
            self.y0 = Some(self.lower_init(pop)?);
        }

        // dy: zero, then every flow's scatter-adds in topological order.
        let dy = fused_dy.unwrap_or_else(|| self.step.zero(am.pmap.size()));
        for (fe, &mass) in am.flows.iter().zip(&self.mass) {
            if fuse {
                break;
            }
            let (src, dest) = (fe.src_idx.as_deref(), fe.dest_idx.as_deref());
            if let (FlowKind::Transition | FlowKind::Exit, Some(rows)) = (fe.kind, src) {
                let idx = self.step.idx_pool(rows);
                self.step.scatter_add(dy, mass, idx, true);
            }
            if let (FlowKind::Transition | FlowKind::Entry, Some(rows)) = (fe.kind, dest) {
                let idx = self.step.idx_pool(rows);
                self.step.scatter_add(dy, mass, idx, false);
            }
        }
        self.dy = dy;
        // Accumulator derivatives: per block, a `SegmentSum` of each flow's mass.
        if let (Some(plan), Some(_)) = (self.acc_plan, self.acc) {
            for b in &plan.blocks {
                let mut sum: Option<Slot> = None;
                for (pos, ids) in &b.flows {
                    let codes = self.step.codes_pool(ids);
                    let piece = self.step.segment_sum(self.mass[*pos], codes, b.n_out);
                    sum = Some(match sum {
                        None => piece,
                        Some(a) => self.step.binary(BinaryOp::Add, a, piece),
                    });
                }
                self.dacc.push(sum.expect("a block has a flow"));
            }
        }
        // Card M5a: closed roots (run tape, not hoisted), then the save requests, appended to
        // the step tape after the `dy` block.
        self.n_step = self.step.tb.n_instrs();
        if let Some(ex) = self.extras {
            for node in ex.closed {
                if summer4_expr::stage(node) != StageKind::Run {
                    return Err(ModelError::ClosedNotRun {
                        repr: node.py_repr(),
                    });
                }
                let v = self.lower(node)?;
                let s = self.run_slot(&v);
                self.closed.push(s);
            }
            let mut offset = 0;
            for (key, req) in &ex.saves.requests {
                let slot = self.lower_save(&req.what, offset)?;
                offset += slot.width;
                self.saves.insert(key.clone(), slot);
            }
        }
        let h_slots = self.h_slots.clone();
        Ok(Walked { low: self, h_slots })
    }
}
