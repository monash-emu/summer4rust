//! P-a: stratified SIR right-hand side written the way tape kernels will be: slices, index
//! arrays, a gather/scatter-add, no `dyn`. State layout `y = [S(K) | I(K) | R(K)]`.
use crate::reuse::Case;
use crate::rng::Rng;
use std::autodiff::autodiff_reverse;

/// Strata.
pub const K: usize = 48;
/// States.
pub const NS: usize = 3 * K;
/// Parameters: beta, seasonal amplitude, gamma, waning, ageing rate, 6 group multipliers of gamma.
pub const NP: usize = 11;
/// In-edges per stratum of the contact network.
pub const DEG: usize = 6;
/// Contact edges.
pub const E: usize = K * DEG;
const I_SRC: usize = 0;
const I_DST: usize = E;
const I_GRP: usize = 2 * E;
const I_NXT: usize = 2 * E + K;
const IDX_LEN: usize = 2 * E + 2 * K;
const D_W: usize = 0;
const D_INVN: usize = E;
const DAT_LEN: usize = E + K;

/// Constant model data: integer index arrays and real weights (never differentiated).
pub struct Net {
    /// `[src(E) | dst(E) | group(K) | next-stratum(K)]`
    pub idx: Vec<usize>,
    /// `[edge weight(E) | 1/N(K)]`
    pub dat: Vec<f64>,
}

impl Net {
    /// Deterministic synthetic network.
    pub fn new() -> Net {
        let mut idx = vec![0usize; IDX_LEN];
        let mut dat = vec![0.0f64; DAT_LEN];
        for e in 0..E {
            idx[I_DST + e] = e / DEG;
            idx[I_SRC + e] = (e * 7 + (e / DEG) * 5 + 3) % K;
            dat[D_W + e] = 0.05 + 0.01 * ((e * 13) % 17) as f64;
        }
        for k in 0..K {
            idx[I_GRP + k] = k % 6;
            idx[I_NXT + k] = (k + 1).min(K - 1);
            dat[D_INVN + k] = 1.0 / (1000.0 + 10.0 * k as f64);
        }
        Net { idx, dat }
    }
}

impl Default for Net {
    fn default() -> Self {
        Net::new()
    }
}

/// Right-hand side. Enzyme reverse mode: `t` const; `p`, `y`, `out` duplicated; tables const.
#[autodiff_reverse(d_rhs, Const, Duplicated, Duplicated, Duplicated, Const, Const)]
#[inline(never)]
pub fn rhs(t: f64, p: &[f64], y: &[f64], out: &mut [f64], idx: &[usize], dat: &[f64]) {
    let src = &idx[I_SRC..I_SRC + E];
    let dst = &idx[I_DST..I_DST + E];
    let grp = &idx[I_GRP..I_GRP + K];
    let nxt = &idx[I_NXT..I_NXT + K];
    let w = &dat[D_W..D_W + E];
    let invn = &dat[D_INVN..D_INVN + K];
    let s = &y[0..K];
    let i = &y[K..2 * K];
    let r = &y[2 * K..3 * K];
    let be = p[0] * (1.0 + p[1] * (0.1 * t).sin());
    let mut foi = [0.0f64; K];
    for e in 0..E {
        foi[dst[e]] += be * w[e] * invn[src[e]] * i[src[e]];
    }
    for k in 0..K {
        let inf = foi[k] * s[k];
        let rec = p[2] * p[5 + grp[k]] * i[k];
        let wan = p[3] * r[k];
        let ag = p[4] * s[k];
        out[k] = -inf + wan - ag;
        out[K + k] = inf - rec;
        out[2 * K + k] = rec - wan;
    }
    for k in 0..K {
        out[nxt[k]] += p[4] * s[k];
    }
}

/// Hand-written VJP: accumulates `ct_p += (d out/d p)^T ct` and `ct_y += (d out/d y)^T ct`.
pub fn vjp_hand(
    t: f64,
    p: &[f64],
    y: &[f64],
    ct: &[f64],
    ct_p: &mut [f64],
    ct_y: &mut [f64],
    net: &Net,
) {
    let src = &net.idx[I_SRC..I_SRC + E];
    let dst = &net.idx[I_DST..I_DST + E];
    let grp = &net.idx[I_GRP..I_GRP + K];
    let nxt = &net.idx[I_NXT..I_NXT + K];
    let w = &net.dat[D_W..D_W + E];
    let invn = &net.dat[D_INVN..D_INVN + K];
    let sn = (0.1 * t).sin();
    let be = p[0] * (1.0 + p[1] * sn);
    let mut foi = [0.0f64; K];
    for e in 0..E {
        foi[dst[e]] += be * w[e] * invn[src[e]] * y[K + src[e]];
    }
    let mut ct_foi = [0.0f64; K];
    for k in 0..K {
        let ct_inf = -ct[k] + ct[K + k];
        let ct_rec = -ct[K + k] + ct[2 * K + k];
        let ct_wan = ct[k] - ct[2 * K + k];
        let ct_ag = -ct[k] + ct[nxt[k]];
        ct_foi[k] = ct_inf * y[k];
        ct_y[k] += ct_inf * foi[k] + ct_ag * p[4];
        ct_p[4] += ct_ag * y[k];
        let g = grp[k];
        ct_y[K + k] += ct_rec * p[2] * p[5 + g];
        ct_p[2] += ct_rec * p[5 + g] * y[K + k];
        ct_p[5 + g] += ct_rec * p[2] * y[K + k];
        ct_y[2 * K + k] += ct_wan * p[3];
        ct_p[3] += ct_wan * y[2 * K + k];
    }
    let mut ct_be = 0.0;
    for e in 0..E {
        let c = ct_foi[dst[e]];
        ct_y[K + src[e]] += c * be * w[e] * invn[src[e]];
        ct_be += c * w[e] * invn[src[e]] * y[K + src[e]];
    }
    ct_p[0] += ct_be * (1.0 + p[1] * sn);
    ct_p[1] += ct_be * p[0] * sn;
}

/// Central finite differences of `L = ct . rhs(t, p, y)`: returns `(dL/dp, dL/dy)`.
pub fn vjp_fd(t: f64, p: &[f64], y: &[f64], ct: &[f64], net: &Net) -> (Vec<f64>, Vec<f64>) {
    let eval = |p: &[f64], y: &[f64]| {
        let mut out = vec![0.0; NS];
        rhs(t, p, y, &mut out, &net.idx, &net.dat);
        out.iter().zip(ct).map(|(a, b)| a * b).sum::<f64>()
    };
    let (mut gp, mut gy) = (vec![0.0; p.len()], vec![0.0; y.len()]);
    let mut pp = p.to_vec();
    for j in 0..p.len() {
        let h = 1e-6 * p[j].abs().max(1e-2);
        pp[j] = p[j] + h;
        let a = eval(&pp, y);
        pp[j] = p[j] - h;
        let b = eval(&pp, y);
        pp[j] = p[j];
        gp[j] = (a - b) / (2.0 * h);
    }
    let mut yy = y.to_vec();
    for j in 0..y.len() {
        let h = 1e-6 * y[j].abs().max(1.0);
        yy[j] = y[j] + h;
        let a = eval(p, &yy);
        yy[j] = y[j] - h;
        let b = eval(p, &yy);
        yy[j] = y[j];
        gy[j] = (a - b) / (2.0 * h);
    }
    (gp, gy)
}

/// Reusable Enzyme workspace (primal output and the seed shadow).
pub struct Ws {
    /// Primal output scratch.
    pub out: Vec<f64>,
    /// Shadow of `out` (the cotangent seed); Enzyme zeroes it during the call.
    pub seed: Vec<f64>,
}

impl Ws {
    /// Allocate.
    pub fn new() -> Ws {
        Ws { out: vec![0.0; NS], seed: vec![0.0; NS] }
    }
}

impl Default for Ws {
    fn default() -> Self {
        Ws::new()
    }
}

/// Enzyme VJP: accumulates into `ct_p` and `ct_y` (Enzyme adds into shadows).
pub fn vjp_enzyme(
    t: f64,
    p: &[f64],
    y: &[f64],
    ct: &[f64],
    ct_p: &mut [f64],
    ct_y: &mut [f64],
    net: &Net,
    ws: &mut Ws,
) {
    ws.seed.copy_from_slice(ct);
    d_rhs(t, p, ct_p, y, ct_y, &mut ws.out, &mut ws.seed, &net.idx, &net.dat);
}

/// Random but plausible inputs; returns `t`.
pub fn random_inputs(rng: &mut Rng, p: &mut [f64], y: &mut [f64]) -> f64 {
    for v in p.iter_mut() {
        *v = rng.range(0.02, 1.0);
    }
    for v in y.iter_mut() {
        *v = rng.range(0.1, 1000.0);
    }
    rng.range(-5.0, 50.0)
}

/// P-a as a reusable case (P-b3 reuse tests and benchmarks).
pub struct SirCase {
    /// Network.
    pub net: Net,
    /// Workspace.
    pub ws: Ws,
}

impl SirCase {
    /// New case.
    pub fn new() -> SirCase {
        SirCase { net: Net::new(), ws: Ws::new() }
    }
}

impl Default for SirCase {
    fn default() -> Self {
        SirCase::new()
    }
}

impl Case for SirCase {
    fn name(&self) -> &'static str {
        "P-a SIR rhs"
    }
    fn sizes(&self) -> (usize, usize, usize) {
        (NP, NS, NS)
    }
    fn randomize(&mut self, rng: &mut Rng, p: &mut [f64], y: &mut [f64]) -> f64 {
        random_inputs(rng, p, y)
    }
    fn hand(&mut self, t: f64, p: &[f64], y: &[f64], ct: &[f64], ct_p: &mut [f64], ct_y: &mut [f64]) {
        vjp_hand(t, p, y, ct, ct_p, ct_y, &self.net);
    }
    fn enzyme(&mut self, t: f64, p: &[f64], y: &[f64], ct: &[f64], ct_p: &mut [f64], ct_y: &mut [f64]) {
        vjp_enzyme(t, p, y, ct, ct_p, ct_y, &self.net, &mut self.ws);
    }
    fn seed_after_call(&self) -> Option<&[f64]> {
        Some(&self.ws.seed)
    }
}
