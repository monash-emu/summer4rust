//! `InitY0` kernel (spec §5.13; summer4 `initial.py:240-285`, `:431-492`): distribute base
//! totals over compartments through per-property shares.
//!
//! ```text
//! raw_j   = weight table of split j (REMAINDER entry = 1 - sum of the others)
//! t_j     = raw_j / sum over the last axis
//! s_P[r]  = carries_P[r] ? 1/K_P : 1, then s_P[rows_j[i]] = t_j[by_j[i], code_P[rows_j[i]]]
//! W[e,r]  = (prod over P ascending with free[e,P] of s_P[r]) * member[e,r]
//! den_e   = sum_r W[e,r];  safe_e = den_e == 0 ? 1 : den_e
//! y0[r]   = sum_e (b_e * W[e,r]) / safe_e              (e ascending)
//! ```
//!
//! Intermediates live in the instruction's `aux` workspace slot, laid out
//! `[raw tables | t tables | s (m x N) | W (E_b x N) | den (E_b)]`, so forward and reverse
//! allocate nothing and the reverse sweep reuses the same region of `adj` as scratch.

use summer4_expr::Scalar;

use super::forward::sdiv;
use super::plan::Slot;

/// One `Split` entry of an initial population (host data).
#[derive(Clone, Debug)]
pub struct InitSplitPlan {
    /// Index of the governed property.
    pub prop: usize,
    /// Compartment rows this split governs (already without rows of later splits on the same
    /// property; if rows do repeat, the later split wins, as in summer4's `.at[rows].set`).
    pub rows: Box<[u32]>,
    /// For each governed row, the flat index into the `by` dimensions (`0` when `by` is empty).
    pub by_flat: Box<[u32]>,
    /// Product of the `by` dimension sizes (`1` when `by` is empty).
    pub by_k: usize,
    /// Position of the `Remainder` trait in trait-code order, if any. Its table entry is a
    /// placeholder; the kernel sets it to `1 - sum(others)`.
    pub remainder: Option<usize>,
}

/// Host plan of `InitY0` (ported from `InitPlan.from_population`; the host builds it).
#[derive(Clone, Debug)]
pub struct InitPlan {
    /// Compartments `N`.
    pub n: usize,
    /// Properties `m` that matter.
    pub n_props: usize,
    /// Base entries `E_b`.
    pub n_base: usize,
    /// `member[e * N + r]`: compartment `r` is selected by base entry `e`.
    pub member: Box<[bool]>,
    /// `free[e * m + P]`: property `P` is free (split over) in base entry `e`.
    pub free: Box<[bool]>,
    /// `carries[P * N + r]`: compartment `r` has a trait of property `P`.
    pub carries: Box<[bool]>,
    /// `codes[P * N + r]`: trait code of `r` for `P` (meaningful where `carries`).
    pub codes: Box<[u32]>,
    /// `K_P`: trait counts.
    pub k: Box<[usize]>,
    /// Splits in declaration order.
    pub splits: Vec<InitSplitPlan>,
}

/// Offsets inside the aux region.
struct Dims {
    r_total: usize,
    s: usize,
    w: usize,
    den: usize,
}

impl InitPlan {
    fn table_len(&self, j: usize) -> usize {
        let sp = &self.splits[j];
        sp.by_k * self.k[sp.prop]
    }
    fn raw_off(&self, j: usize) -> usize {
        (0..j).map(|i| self.table_len(i)).sum()
    }
    fn dims(&self) -> Dims {
        let r_total = self.raw_off(self.splits.len());
        let s = 2 * r_total;
        let w = s + self.n_props * self.n;
        let den = w + self.n_base * self.n;
        Dims { r_total, s, w, den }
    }
    /// Length of the weight table operand of split `j` (`by_k * K`).
    pub fn weight_len(&self, j: usize) -> usize {
        self.table_len(j)
    }
    /// Length of the `aux` scratch region the instruction needs.
    pub fn aux_len(&self) -> usize {
        self.dims().den + self.n_base
    }
}

pub(crate) fn forward<S: Scalar>(
    plan: &InitPlan,
    bases: &[Slot],
    tables: &[Slot],
    aux: Slot,
    out: Slot,
    ws: &mut [S],
) {
    let d = plan.dims();
    let a = aux.off as usize;
    let n = plan.n;
    let m = plan.n_props;
    // Weight tables: raw (remainder resolved), then normalised t.
    for (j, sp) in plan.splits.iter().enumerate() {
        let kk = plan.k[sp.prop];
        let raw = a + plan.raw_off(j);
        let t = raw + d.r_total;
        for bk in 0..sp.by_k {
            let rb = raw + bk * kk;
            let tb = t + bk * kk;
            for c in 0..kk {
                ws[rb + c] = ws[tables[j].at(bk * kk + c)];
            }
            if let Some(rem) = sp.remainder {
                let mut others = S::cst(0.0);
                for c in 0..kk {
                    if c != rem {
                        others += ws[rb + c];
                    }
                }
                ws[rb + rem] = S::cst(1.0) - others;
            }
            let mut tot = S::cst(0.0);
            for c in 0..kk {
                tot += ws[rb + c];
            }
            for c in 0..kk {
                ws[tb + c] = sdiv(ws[rb + c], tot);
            }
        }
    }
    // Shares s_P[r].
    for p in 0..m {
        for r in 0..n {
            ws[a + d.s + p * n + r] = if plan.carries[p * n + r] {
                S::cst(1.0 / plan.k[p] as f64)
            } else {
                S::cst(1.0)
            };
        }
    }
    for (j, sp) in plan.splits.iter().enumerate() {
        let kk = plan.k[sp.prop];
        let t = a + plan.raw_off(j) + d.r_total;
        for (i, &row) in sp.rows.iter().enumerate() {
            let row = row as usize;
            let code = plan.codes[sp.prop * n + row] as usize;
            ws[a + d.s + sp.prop * n + row] = ws[t + sp.by_flat[i] as usize * kk + code];
        }
    }
    // W and den.
    for e in 0..plan.n_base {
        let mut den = S::cst(0.0);
        for r in 0..n {
            let mut prod = S::cst(1.0);
            for p in 0..m {
                if plan.free[e * m + p] {
                    prod *= ws[a + d.s + p * n + r];
                }
            }
            let w = prod * S::cst(if plan.member[e * n + r] { 1.0 } else { 0.0 });
            ws[a + d.w + e * n + r] = w;
            den += w;
        }
        ws[a + d.den + e] = den;
    }
    // y0.
    for r in 0..n {
        ws[out.at(r)] = S::cst(0.0);
    }
    for e in 0..plan.n_base {
        let den = ws[a + d.den + e];
        let safe = if den.re() == 0.0 { S::cst(1.0) } else { den };
        let b = ws[bases[e].at(0)];
        for r in 0..n {
            let term = sdiv(b * ws[a + d.w + e * n + r], safe);
            ws[out.at(r)] += term;
        }
    }
}

pub(crate) fn reverse(
    plan: &InitPlan,
    bases: &[Slot],
    tables: &[Slot],
    aux: Slot,
    out: Slot,
    ws: &[f64],
    adj: &mut [f64],
) {
    let d = plan.dims();
    let a = aux.off as usize;
    let n = plan.n;
    let m = plan.n_props;
    for i in 0..plan.aux_len() {
        adj[a + i] = 0.0;
    }
    // Base values and W adjoints.
    for e in 0..plan.n_base {
        let den = ws[a + d.den + e];
        let safe = if den == 0.0 { 1.0 } else { den };
        let b = ws[bases[e].at(0)];
        let mut cbar = 0.0;
        for r in 0..n {
            cbar += adj[out.at(r)] * ws[a + d.w + e * n + r];
        }
        adj[bases[e].at(0)] += cbar / safe;
        let c2 = if den != 0.0 {
            b * cbar / (safe * safe)
        } else {
            0.0
        };
        for r in 0..n {
            adj[a + d.w + e * n + r] = adj[out.at(r)] * b / safe - c2;
        }
    }
    // Share adjoints.
    for p in 0..m {
        for r in 0..n {
            let mut acc = 0.0;
            for e in 0..plan.n_base {
                if plan.free[e * m + p] && plan.member[e * n + r] {
                    let mut prod = 1.0;
                    for q in 0..m {
                        if q != p && plan.free[e * m + q] {
                            prod *= ws[a + d.s + q * n + r];
                        }
                    }
                    acc += adj[a + d.w + e * n + r] * prod;
                }
            }
            adj[a + d.s + p * n + r] = acc;
        }
    }
    // t adjoints: take each governed row's share adjoint, last split first (a row a later split
    // overwrote gives nothing to an earlier one).
    for j in (0..plan.splits.len()).rev() {
        let sp = &plan.splits[j];
        let kk = plan.k[sp.prop];
        let t = a + plan.raw_off(j) + d.r_total;
        for (i, &row) in sp.rows.iter().enumerate() {
            let row = row as usize;
            let code = plan.codes[sp.prop * n + row] as usize;
            let si = a + d.s + sp.prop * n + row;
            adj[t + sp.by_flat[i] as usize * kk + code] += adj[si];
            adj[si] = 0.0;
        }
    }
    // raw adjoints, remainder, operand.
    for (j, sp) in plan.splits.iter().enumerate() {
        let kk = plan.k[sp.prop];
        let raw = a + plan.raw_off(j);
        let t = raw + d.r_total;
        for bk in 0..sp.by_k {
            let (rb, tb) = (raw + bk * kk, t + bk * kk);
            let mut tot = 0.0;
            let mut dot = 0.0;
            for c in 0..kk {
                tot += ws[rb + c];
                dot += adj[tb + c] * ws[rb + c];
            }
            for c in 0..kk {
                adj[rb + c] = adj[tb + c] / tot - dot / (tot * tot);
            }
            if let Some(rem) = sp.remainder {
                let rbar = adj[rb + rem];
                for c in 0..kk {
                    if c != rem {
                        adj[rb + c] -= rbar;
                    }
                }
            }
            for c in 0..kk {
                if sp.remainder != Some(c) {
                    adj[tables[j].at(bk * kk + c)] += adj[rb + c];
                }
            }
        }
    }
}
