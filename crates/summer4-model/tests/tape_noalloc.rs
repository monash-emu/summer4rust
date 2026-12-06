//! X12: `forward` (f64 and dual) and `reverse` allocate nothing once the workspace exists.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use summer4_expr::scalar::Dual64;
use summer4_expr::{BinaryOp, InterpKind, UnaryOp};
use summer4_model::tape::{
    ChainFactor, InitPlan, InitSplitPlan, InputKind, Instr, Slot, Tape, TapeBuilder,
};

struct Counting;

thread_local! {
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: forwards every call to the system allocator unchanged; only bumps a thread-local
// counter (const-initialised, no allocation, no destructor).
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let _ = COUNT.try_with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let _ = COUNT.try_with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let _ = COUNT.try_with(|c| c.set(c.get() + 1));
        unsafe { System.alloc_zeroed(l) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    let before = COUNT.with(|c| c.get());
    let r = f();
    (r, COUNT.with(|c| c.get()) - before)
}

fn big_tape() -> (Tape, Slot) {
    let mut b = TapeBuilder::new();
    let x = b.input(InputKind::State, 4);
    let t = b.input(InputKind::Time, 1);
    let u = b.alloc(4);
    b.push(Instr::Unary {
        op: UnaryOp::Exp,
        x,
        out: u,
    });
    let s = b.alloc(1);
    b.push(Instr::Sum { x: u, out: s });
    let w = b.alloc(4);
    b.push(Instr::Binary {
        op: BinaryOp::Mul,
        a: u,
        b: s,
        out: w,
    });
    let ids = b.codes(vec![0i32, 1, 1, -1]);
    let seg = b.alloc(2);
    b.push(Instr::SegmentSum {
        x: w,
        ids,
        out: seg,
    });
    // Interp over inputs.
    let xp = b.constant(&[0.0, 1.0, 2.0]);
    let fp = b.constant(&[1.0, 2.0, 4.0, 8.0, 16.0, 32.0]);
    let ip = b.alloc(2);
    b.push(Instr::Interp {
        kind: InterpKind::Sigmoidal,
        sharpness: 2.0,
        xp,
        fp,
        k: 2,
        x: t,
        out: ip,
    });
    // DynSplit.
    let tab = Slot { off: x.off, len: 3 };
    let st = b.constant(&[0.5, 0.5, 1.0]);
    let codes = b.codes(vec![0i32, 1, -1]);
    let group = b.idx(vec![0u32, 0, 1]);
    let single = b.mask(vec![false, false, true]);
    let dw = b.alloc(3);
    let aux = b.alloc(2);
    b.push(Instr::DynSplit {
        static_w: st,
        terms: vec![(tab, codes)].into(),
        group,
        n_groups: 2,
        singleton: single,
        out: dw,
        aux,
    });
    // FlowMass + scatter.
    let src = b.idx(vec![0u32, 1, 2]);
    let rate = Slot {
        off: x.off + 1,
        len: 1,
    };
    let fm = b.alloc(3);
    b.push(Instr::FlowMass {
        rate,
        src: Some(src),
        y: x,
        weight: dw,
        out: fm,
    });
    let dy = b.alloc(4);
    b.push(Instr::Zero { out: dy });
    b.push(Instr::ScatterAdd {
        dy,
        vals: fm,
        idx: src,
        neg: true,
    });
    // FlowAccum (dy before mass) and MatVecT over a transposed copy.
    let dy2 = b.alloc(4);
    b.push(Instr::Zero { out: dy2 });
    let fa = b.alloc(3);
    b.push(Instr::FlowAccum {
        rate,
        gather: Some(src),
        y: x,
        weight: Some(dw),
        minus: Some(src),
        plus: Some(src),
        dy: dy2,
        mass: fa,
    });
    let mm = Slot { off: x.off, len: 4 };
    let mv = Slot { off: x.off, len: 2 };
    let mt = b.alloc(4);
    b.push(Instr::Transpose {
        m: mm,
        k: 2,
        out: mt,
    });
    let mo = b.alloc(2);
    b.push(Instr::MatVecT {
        m: mm,
        mt,
        x: mv,
        k: 2,
        out: mo,
    });
    // Card C2: a masked two-link MulChain (x = existing u).
    let s_chain = b.constant(&[1.25]);
    let c4 = b.constant(&[1.0, 1.1, 1.2, 1.3]);
    let mask = b.mask(vec![true, false, true, false]);
    let mid = b.alloc(4);
    let chain_out = b.alloc(4);
    b.push(Instr::MulChain {
        x: u,
        factors: vec![
            ChainFactor::new(s_chain, Some(mask)),
            ChainFactor::new(c4, None),
        ]
        .into(),
        mids: vec![mid].into(),
        out: chain_out,
    });
    // InitY0.
    let plan = InitPlan {
        n: 2,
        n_props: 1,
        n_base: 1,
        member: vec![true, true].into(),
        free: vec![true].into(),
        carries: vec![true, true].into(),
        codes: vec![0, 1].into(),
        k: vec![2].into(),
        splits: vec![InitSplitPlan {
            prop: 0,
            rows: vec![0, 1].into(),
            by_flat: vec![0, 0].into(),
            by_k: 1,
            remainder: Some(1),
        }],
    };
    let base = Slot { off: x.off, len: 1 };
    let table = Slot {
        off: x.off + 1,
        len: 2,
    };
    let y0 = b.alloc(2);
    let iaux = b.alloc(plan.aux_len());
    let id = b.init(plan);
    b.push(Instr::InitY0 {
        plan: id,
        bases: vec![base].into(),
        tables: vec![table].into(),
        out: y0,
        aux: iaux,
    });
    (b.finish(), dy)
}

#[test]
fn forward_and_reverse_do_not_allocate() {
    for fast in [true, false] {
        let (mut tape, dy) = big_tape();
        tape.fast_kernels = fast;
        let mut ws = tape.new_ws::<f64>();
        let mut wd = tape.new_ws::<Dual64>();
        let mut adj = vec![0.0; ws.len()];
        for i in 0..4 {
            ws[i] = 0.3 + i as f64 * 0.1;
            wd[i] = Dual64::new(ws[i], 1.0);
        }
        ws[4] = 0.7;
        wd[4] = Dual64::new(0.7, 0.0);
        let (_, n) = allocs(|| tape.forward(&mut ws));
        assert_eq!(n, 0, "forward::<f64> allocated (fast_kernels = {fast})");
        let (_, n) = allocs(|| tape.forward(&mut wd));
        assert_eq!(n, 0, "forward::<Dual64> allocated (fast_kernels = {fast})");
        adj[dy.off as usize] = 1.0;
        let (_, n) = allocs(|| tape.reverse(&ws, &mut adj));
        assert_eq!(n, 0, "reverse allocated (fast_kernels = {fast})");
        assert!(adj.iter().any(|a| *a != 0.0));
        let (_, n) = allocs(|| tape.zero_active_adj(&mut adj));
        assert_eq!(n, 0, "zero_active_adj allocated (fast_kernels = {fast})");
        let (_, n) = allocs(|| tape.forward_reference(&mut ws));
        assert_eq!(n, 0, "forward_reference allocated");
        let (_, n) = allocs(|| tape.reverse_reference(&ws, &mut adj));
        assert_eq!(n, 0, "reverse_reference allocated");
    }
}
