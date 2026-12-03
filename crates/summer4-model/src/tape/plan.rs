//! Memory plan (spec §4.6): slots, workspace layout, pools and the [`TapeBuilder`].

use std::collections::HashMap;

use summer4_expr::Scalar;

use super::init_kernel::InitPlan;
use super::instr::Instr;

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
}

/// What an input region of the workspace holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputKind {
    /// Time (step tape, length 1).
    Time,
    /// State vector (step tape, length N).
    State,
    /// Hoisted run-stage values `H` (step tape).
    Hoisted,
    /// Flat parameters `p` (run tape).
    Params,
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
}

impl Tape {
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
        self.const_map.insert(key, slot);
        slot
    }

    /// Add a `u32` index array to the pools.
    pub fn idx(&mut self, v: impl Into<Box<[u32]>>) -> IdxId {
        self.pools.idx.push(v.into());
        IdxId((self.pools.idx.len() - 1) as u32)
    }
    /// Add an `i32` code array to the pools.
    pub fn codes(&mut self, v: impl Into<Box<[i32]>>) -> CodeId {
        self.pools.codes.push(v.into());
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
        Tape {
            instrs: self.instrs.into_boxed_slice(),
            layout: Layout {
                len: self.len as usize,
                inputs: self.inputs,
                consts: self.consts,
            },
            pools: self.pools,
        }
    }
}
