//! Memory plan (spec §4.6): slots, workspace layout, pools and the [`TapeBuilder`].

use std::collections::HashMap;

use summer4_expr::Scalar;

use super::analysis::{TapeInfo, analyse};
use super::init_kernel::InitPlan;
use super::instr::Instr;

/// Workspace length below which [`Tape::tiny_fallback`] is set when `fast_kernels` is on.
/// Card A6: on P7 (`ws_len` 15) the fast interpreter alone is about 0.70× the reference. P9 at
/// `n_age` 4 (`ws_len` 190) already gains from the fast path.
pub(crate) const FAST_KERNELS_MIN_LEN: usize = 32;

/// State count below which lowering skips `fuse_flows` / `matvec_transpose` (card A6). One-element
/// `FlowAccum`s are no cheaper than `FlowMass` + scatters once the fast interpreter is already
/// falling back, and a quiet A/B put the fused tiny tape about 0.94× the reference.
pub(crate) const FAST_KERNELS_MIN_STATES: usize = 8;

/// A contiguous range of the workspace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Slot {
    /// Offset of the first element.
    pub off: u32,
    /// Number of elements.
    pub len: u32,
}

impl Slot {
    /// Absolute workspace index of element `i`.
    #[inline]
    pub fn at(self, i: usize) -> usize {
        self.off as usize + i
    }
    /// Workspace index of element `i` with scalar broadcast (a length-1 slot ignores `i`).
    #[inline]
    pub fn bi(self, i: usize) -> usize {
        if self.len == 1 {
            self.off as usize
        } else {
            self.off as usize + i
        }
    }
    /// The element range as `usize`.
    #[inline]
    pub fn range(self) -> std::ops::Range<usize> {
        self.off as usize..(self.off + self.len) as usize
    }
    /// Length as `usize`.
    #[inline]
    pub fn n(self) -> usize {
        self.len as usize
    }
}

macro_rules! pool_id {
    ($(#[$m:meta])* $name:ident) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub struct $name(pub u32);
    };
}
pool_id!(
    /// Id of a `u32` index array in [`Pools::idx`].
    IdxId
);
pool_id!(
    /// Id of an `i32` code array (`-1` = none) in [`Pools::codes`].
    CodeId
);
pool_id!(
    /// Id of a boolean mask in [`Pools::masks`].
    MaskId
);
pool_id!(
    /// Id of a constant `f64` table in [`Pools::tables`].
    TableId
);
pool_id!(
    /// Id of an initial-population plan in [`Pools::inits`].
    InitId
);

/// A maximal stretch of an index (or code) array that counts up by one:
/// `idx[k0 + i] == j0 + i` for `i < len`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    /// Position in the array of the run's first entry.
    pub k0: u32,
    /// Value of that entry.
    pub j0: u32,
    /// Number of entries.
    pub len: u32,
}

/// Runs of `idx` in ascending `k0`, or `None` unless `idx.len() >= 8` and the number of runs is
/// at most `idx.len() / 4`. A repeated or descending value always starts a new run, so a kernel
/// that processes runs in order keeps each target's accumulation order.
pub(crate) fn index_runs(idx: &[u32]) -> Option<Box<[Run]>> {
    if idx.len() < 8 {
        return None;
    }
    let mut runs: Vec<Run> = Vec::new();
    for (k, &j) in idx.iter().enumerate() {
        match runs.last_mut() {
            Some(r) if r.k0 as usize + r.len as usize == k && r.j0 + r.len == j => r.len += 1,
            _ => runs.push(Run {
                k0: k as u32,
                j0: j,
                len: 1,
            }),
        }
        if runs.len() > idx.len() / 4 {
            return None;
        }
    }
    Some(runs.into_boxed_slice())
}

/// Runs of the non-negative entries of `codes` (as `u32` ids) in ascending `k0`, or `None` unless
/// at least 8 entries are non-negative and the number of runs is at most (non-negative count) / 4.
/// Negative entries are skipped and end the run they interrupt.
pub(crate) fn code_runs(codes: &[i32]) -> Option<Box<[Run]>> {
    let n = codes.iter().filter(|c| **c >= 0).count();
    if n < 8 {
        return None;
    }
    let mut runs: Vec<Run> = Vec::new();
    for (k, &c) in codes.iter().enumerate() {
        if c < 0 {
            continue;
        }
        let j = c as u32;
        match runs.last_mut() {
            Some(r) if r.k0 as usize + r.len as usize == k && r.j0 + r.len == j => r.len += 1,
            _ => runs.push(Run {
                k0: k as u32,
                j0: j,
                len: 1,
            }),
        }
        if runs.len() > n / 4 {
            return None;
        }
    }
    Some(runs.into_boxed_slice())
}

/// Out-of-line instruction data.
#[derive(Clone, Debug, Default)]
pub struct Pools {
    /// `u32` index arrays.
    pub idx: Vec<Box<[u32]>>,
    /// `i32` code arrays (segment ids, trait codes; `-1` means "none").
    pub codes: Vec<Box<[i32]>>,
    /// Boolean masks.
    pub masks: Vec<Box<[bool]>>,
    /// Constant tables (knot times, interpolation tables).
    pub tables: Vec<Box<[f64]>>,
    /// Initial-population plans.
    pub inits: Vec<InitPlan>,
    /// Run decomposition of each index array, or `None` when its runs are too short to pay.
    pub idx_runs: Vec<Option<Box<[Run]>>>,
    /// Run decomposition of each code array (entries `< 0` are skipped, never part of a run).
    pub code_runs: Vec<Option<Box<[Run]>>>,
}

impl Pools {
    /// The run decomposition of index array `id`, when it has one.
    pub fn runs(&self, id: IdxId) -> Option<&[Run]> {
        self.idx_runs.get(id.0 as usize)?.as_deref()
    }
    /// The run decomposition of code array `id`, when it has one.
    pub fn code_runs_of(&self, id: CodeId) -> Option<&[Run]> {
        self.code_runs.get(id.0 as usize)?.as_deref()
    }
}

/// What an input region of the workspace holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum InputKind {
    /// Time (step tape, length 1).
    Time,
    /// State vector (step tape, length N).
    State,
    /// Hoisted run-stage values `H` (step tape).
    Hoisted,
    /// Flat parameters `p` (run tape).
    Params,
    /// Hidden accumulator states (step tape; spec cumulative-outputs.md).
    Accumulator,
}

/// Workspace layout: total length, input regions and constant slots.
#[derive(Clone, Debug, Default)]
pub struct Layout {
    /// Workspace length.
    pub len: usize,
    /// Input regions in declaration order.
    pub inputs: Vec<(InputKind, Slot)>,
    /// Constant slots with their values (written by [`Tape::new_ws`]).
    pub consts: Vec<(Slot, Box<[f64]>)>,
}

/// A compiled instruction list with its layout and pools.
#[derive(Clone, Debug)]
pub struct Tape {
    /// Instructions in execution order.
    pub instrs: Box<[Instr]>,
    /// Workspace layout.
    pub layout: Layout,
    /// Pools referenced by id from the instructions.
    pub pools: Pools,
    /// Run the slice kernels (default `true`) or the reference interpreter.
    pub fast_kernels: bool,
    /// When set (card A6), use the reference interpreter and a full adjoint fill even though
    /// `fast_kernels` is true. Lowering sets this for workspaces shorter than
    /// [`FAST_KERNELS_MIN_LEN`], where fast dispatch loses; hand-built test tapes leave it
    /// clear so their fast-kernel tests still exercise the slice path.
    pub(crate) tiny_fallback: bool,
    /// Card C1: `slot_active` uses `active_prefix` (default `true`).
    pub(crate) activity_index: bool,
    /// Card C3: the blocked `MatVecT` kernels run for sides 2 to 16 (default `true`).
    pub(crate) matvec_blocked: bool,
    /// Activity and layout facts, computed when the tape is finished.
    pub info: TapeInfo,
    /// Card C1: `active_prefix[i]` is the number of active elements in `[0, i)` of the
    /// workspace (length `layout.len + 1`), built from `info.slot_active` whenever `info` is.
    /// Must be rebuilt with `info`.
    pub(crate) active_prefix: Box<[u32]>,
}

/// Prefix counts of an activity array: `out[0] = 0`, `out[i + 1] = out[i] + active[i] as u32`.
fn active_prefix(active: &[bool]) -> Box<[u32]> {
    let mut out = Vec::with_capacity(active.len() + 1);
    let mut sum = 0u32;
    out.push(0);
    for &a in active {
        sum += u32::from(a);
        out.push(sum);
    }
    out.into_boxed_slice()
}

impl Tape {
    /// A tape over `instrs` with this tape's layout, pools and switches, and `info` (and every
    /// other derived table) recomputed. `prefix` and the Phase C lowering passes build tapes
    /// with it.
    pub(crate) fn with_instrs(&self, instrs: Box<[Instr]>) -> Tape {
        let info = analyse(&instrs, &self.layout);
        let active_prefix = active_prefix(&info.slot_active);
        Tape {
            instrs,
            layout: self.layout.clone(),
            pools: self.pools.clone(),
            fast_kernels: self.fast_kernels,
            tiny_fallback: self.tiny_fallback,
            activity_index: self.activity_index,
            matvec_blocked: self.matvec_blocked,
            info,
            active_prefix,
        }
    }

    /// The first `n` instructions with the same layout and pools, and `info` recomputed.
    pub fn prefix(&self, n: usize) -> Tape {
        self.with_instrs(self.instrs[..n].into())
    }

    /// Whether slot `s` is active (depends on an input region). Conservative: true when any of
    /// its elements is active. O(1) with `activity_index`.
    pub fn slot_active(&self, s: Slot) -> bool {
        if self.activity_index {
            debug_assert_eq!(self.active_prefix.len(), self.layout.len + 1);
            let (a, b) = (s.off as usize, (s.off + s.len) as usize);
            self.active_prefix[b] > self.active_prefix[a]
        } else {
            self.info.slot_active[s.range()].iter().any(|a| *a)
        }
    }

    /// Zero the adjoint entries the reverse reads: the active ranges when the fast path is
    /// taken, else the whole buffer (the reference path is unchanged). Active-only zeroing of a
    /// tiny buffer is slower than one `fill`, and inactive slots are never read, so a full fill
    /// is exact for every active adjoint.
    pub fn zero_active_adj(&self, adj: &mut [f64]) {
        if self.takes_fast_path() {
            for &(a, b) in self.info.active_ranges.iter() {
                adj[a as usize..b as usize].fill(0.0);
            }
        } else {
            adj.fill(0.0);
        }
    }

    /// Whether the fast slice kernels and activity-pruned reverse run for this tape.
    ///
    /// False when `fast_kernels` is off, or when [`Self::tiny_fallback`] is set because the
    /// workspace is below [`FAST_KERNELS_MIN_LEN`] (card A6: P7's fast interpreter alone is
    /// about 0.70× the reference). Same operations, same order either way.
    #[inline]
    pub(crate) fn takes_fast_path(&self) -> bool {
        self.fast_kernels && !self.tiny_fallback
    }

    /// Every instruction index whose `fast_ok` is false (for tests).
    pub fn slow_instrs(&self) -> Vec<usize> {
        self.info
            .fast_ok
            .iter()
            .enumerate()
            .filter(|(_, ok)| !**ok)
            .map(|(i, _)| i)
            .collect()
    }

    /// A workspace with constants filled and everything else zero.
    pub fn new_ws<S: Scalar>(&self) -> Vec<S> {
        let mut ws = vec![S::cst(0.0); self.layout.len];
        for (slot, vals) in &self.layout.consts {
            for (i, v) in vals.iter().enumerate() {
                ws[slot.at(i)] = S::cst(*v);
            }
        }
        ws
    }

    /// The first input slot of the given kind.
    pub fn input(&self, kind: InputKind) -> Option<Slot> {
        self.layout
            .inputs
            .iter()
            .find(|(k, _)| *k == kind)
            .map(|(_, s)| *s)
    }
}

/// Incremental construction of a [`Tape`]: slot allocation, constant interning, pools.
///
/// Outputs are allocated in emission order and never reused. Constants are interned by value
/// bits and live wherever they were first requested (they are not gathered into one region).
/// Auxiliary slots an instruction asks for (`aux`) must be allocated after its operands and
/// outputs.
#[derive(Debug, Default)]
pub struct TapeBuilder {
    len: u32,
    inputs: Vec<(InputKind, Slot)>,
    consts: Vec<(Slot, Box<[f64]>)>,
    const_map: HashMap<Vec<u64>, Slot>,
    /// Slot to index in `consts`, for [`TapeBuilder::const_values`] (filled by `constant`).
    const_at: HashMap<(u32, u32), usize>,
    instrs: Vec<Instr>,
    pools: Pools,
}

impl TapeBuilder {
    /// An empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocate `len` fresh workspace elements.
    pub fn alloc(&mut self, len: usize) -> Slot {
        let slot = Slot {
            off: self.len,
            len: u32::try_from(len).expect("slot length fits u32"),
        };
        self.len = self.len.checked_add(slot.len).expect("workspace fits u32");
        slot
    }

    /// Allocate an input region.
    pub fn input(&mut self, kind: InputKind, len: usize) -> Slot {
        let slot = self.alloc(len);
        self.inputs.push((kind, slot));
        slot
    }

    /// A constant slot holding `vals` (interned by bit pattern).
    pub fn constant(&mut self, vals: &[f64]) -> Slot {
        let key: Vec<u64> = vals.iter().map(|v| v.to_bits()).collect();
        if let Some(s) = self.const_map.get(&key) {
            return *s;
        }
        let slot = self.alloc(vals.len());
        self.consts.push((slot, vals.into()));
        self.const_at
            .insert((slot.off, slot.len), self.consts.len() - 1);
        self.const_map.insert(key, slot);
        slot
    }

    /// The values of `s` if `s` is exactly a constant slot made by [`TapeBuilder::constant`].
    pub fn const_values(&self, s: Slot) -> Option<&[f64]> {
        let i = *self.const_at.get(&(s.off, s.len))?;
        Some(&self.consts[i].1)
    }

    /// Add a `u32` index array to the pools.
    pub fn idx(&mut self, v: impl Into<Box<[u32]>>) -> IdxId {
        let v: Box<[u32]> = v.into();
        self.pools.idx_runs.push(index_runs(&v));
        self.pools.idx.push(v);
        IdxId((self.pools.idx.len() - 1) as u32)
    }
    /// Add an `i32` code array to the pools.
    pub fn codes(&mut self, v: impl Into<Box<[i32]>>) -> CodeId {
        let v: Box<[i32]> = v.into();
        self.pools.code_runs.push(code_runs(&v));
        self.pools.codes.push(v);
        CodeId((self.pools.codes.len() - 1) as u32)
    }
    /// Add a mask to the pools.
    pub fn mask(&mut self, v: impl Into<Box<[bool]>>) -> MaskId {
        self.pools.masks.push(v.into());
        MaskId((self.pools.masks.len() - 1) as u32)
    }
    /// Add a constant table to the pools.
    pub fn table(&mut self, v: impl Into<Box<[f64]>>) -> TableId {
        self.pools.tables.push(v.into());
        TableId((self.pools.tables.len() - 1) as u32)
    }
    /// Add an initial-population plan to the pools.
    pub fn init(&mut self, p: InitPlan) -> InitId {
        self.pools.inits.push(p);
        InitId((self.pools.inits.len() - 1) as u32)
    }

    /// Append an instruction.
    pub fn push(&mut self, instr: Instr) {
        self.instrs.push(instr);
    }

    /// Number of instructions pushed so far.
    pub fn n_instrs(&self) -> usize {
        self.instrs.len()
    }

    /// Finish into a [`Tape`].
    pub fn finish(self) -> Tape {
        let instrs = self.instrs.into_boxed_slice();
        let layout = Layout {
            len: self.len as usize,
            inputs: self.inputs,
            consts: self.consts,
        };
        let info = analyse(&instrs, &layout);
        let active_prefix = active_prefix(&info.slot_active);
        Tape {
            instrs,
            layout,
            pools: self.pools,
            fast_kernels: true,
            tiny_fallback: false,
            activity_index: true,
            matvec_blocked: true,
            info,
            active_prefix,
        }
    }
}

#[cfg(test)]
mod tests {
    use summer4_expr::{BinaryOp, UnaryOp};

    use super::*;
    use crate::tape::Instr;

    /// Card C1: the O(1) index matches a scan for every sub-slot, and `prefix` keeps the table.
    #[test]
    fn slot_active_index_matches_scan() {
        let mut b = TapeBuilder::new();
        let _t = b.input(InputKind::Time, 1);
        let y = b.input(InputKind::State, 6);
        // Interleave constants with active outputs so `slot_active` has ≥4 runs of each value.
        let _c1 = b.constant(&[1.0]);
        let u = b.alloc(6);
        b.push(Instr::Unary {
            op: UnaryOp::Neg,
            x: y,
            out: u,
        });
        let c3 = b.constant(&[2.0, 3.0, 4.0]);
        let bin = b.alloc(6);
        b.push(Instr::Binary {
            op: BinaryOp::Add,
            a: y,
            b: c3,
            out: bin,
        });
        let _c8 = b.constant(&[0.0; 8]);
        let s = b.alloc(1);
        b.push(Instr::Sum { x: y, out: s });
        let _c1b = b.constant(&[5.0]);
        let idx = b.idx(vec![0u32, 2, 4, 1, 3, 5]);
        let g = b.alloc(6);
        b.push(Instr::Gather { x: y, idx, out: g });
        let mut t = b.finish();

        let n_true = t.info.slot_active.iter().filter(|a| **a).count() as u32;
        assert_eq!(t.active_prefix[t.layout.len], n_true);

        let runs = {
            let mut n_t = 0u32;
            let mut n_f = 0u32;
            let mut prev: Option<bool> = None;
            for &a in t.info.slot_active.iter() {
                if prev != Some(a) {
                    if a {
                        n_t += 1;
                    } else {
                        n_f += 1;
                    }
                    prev = Some(a);
                }
            }
            (n_t, n_f)
        };
        assert!(
            runs.0 >= 4 && runs.1 >= 4,
            "need ≥4 runs of each value, got true={}, false={}",
            runs.0,
            runs.1
        );

        for k in 0..=t.instrs.len() {
            assert_eq!(t.prefix(k).active_prefix.len(), t.layout.len + 1);
        }

        let len = t.layout.len;
        for off in 0..=len {
            for l in 0..=12.min(len - off) {
                let s = Slot {
                    off: off as u32,
                    len: l as u32,
                };
                t.activity_index = true;
                let indexed = t.slot_active(s);
                t.activity_index = false;
                let scanned = t.slot_active(s);
                assert_eq!(
                    indexed, scanned,
                    "mismatch at off={off} len={l}: index={indexed} scan={scanned}"
                );
            }
        }
    }
}
