//! Gradient checks shared by the lowering tests: `rhs_vjp` and `run_vjp` against dual-number
//! JVPs (dot-product identity) and central finite differences.

use summer4_expr::scalar::Dual64;
use summer4_expr::{ExtraParams, NdArray, ParamPath, ParamValues};
use summer4_model::{CompileOptions, CompiledModel, FlowModel};
use summer4_solve::{OdeSystem, OdeVjp};

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn vec(&mut self, n: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..n).map(|_| lo + (hi - lo) * self.next()).collect()
    }
}

pub fn values(pairs: &[(&str, f64)]) -> ParamValues {
    pairs
        .iter()
        .map(|(k, v)| (ParamPath::from_name(k), NdArray::scalar(*v)))
        .collect()
}

pub fn flat(cm: &CompiledModel, v: &ParamValues) -> Vec<f64> {
    cm.params().flatten(v, ExtraParams::Error).unwrap()
}

/// One model under test: compiled, parameters, a random state.
pub struct Case {
    pub cm: CompiledModel,
    pub p: Vec<f64>,
    pub y: Vec<f64>,
    pub t: f64,
}

pub fn case(model: &FlowModel, pairs: &[(&str, f64)], seed: u64) -> Case {
    case_with(model, &CompileOptions::default(), pairs, seed)
}

pub fn case_with(
    model: &FlowModel,
    opts: &CompileOptions,
    pairs: &[(&str, f64)],
    seed: u64,
) -> Case {
    let cm = model.compile(opts).unwrap();
    let p = flat(&cm, &values(pairs));
    let y = Rng(seed | 1).vec(cm.n_states(), 0.5, 2.0);
    Case { cm, p, y, t: 3.7 }
}

/// `dy` at an explicit `H`, through the generic step interpreter.
pub fn dy_at(cm: &CompiledModel, t: f64, y: &[f64], h: &[f64]) -> Vec<f64> {
    let mut ws = cm.new_step_ws::<f64>();
    let mut dy = vec![0.0; cm.n_states()];
    cm.step_forward(&mut ws, t, y, h, &mut dy);
    dy
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `rhs_vjp` against the dual-number JVP and central finite differences.
pub fn check_rhs_vjp(c: &Case, what: &str) {
    let cm = &c.cm;
    let prep = cm.prepare_with_y0(&c.p, &c.y).unwrap();
    let (n, n_h) = (cm.n_states(), cm.n_h());
    let mut rng = Rng(0x9E37_79B9);
    let v = rng.vec(n, -1.0, 1.0);

    let mut ws = prep.workspace();
    let (mut y_bar, mut h_bar) = (vec![0.0; n], vec![0.0; n_h]);
    prep.rhs_vjp(&mut ws, c.t, &c.y, &v, &mut y_bar, &mut h_bar);

    // Accumulation: a second call adds the same again.
    let (mut y2, mut h2) = (y_bar.clone(), h_bar.clone());
    prep.rhs_vjp(&mut ws, c.t, &c.y, &v, &mut y2, &mut h2);
    for i in 0..n {
        assert!(
            (y2[i] - 2.0 * y_bar[i]).abs() <= 1e-14 * (1.0 + y_bar[i].abs()),
            "{what}: y_bar accumulates"
        );
    }
    for j in 0..n_h {
        assert!(
            (h2[j] - 2.0 * h_bar[j]).abs() <= 1e-14 * (1.0 + h_bar[j].abs()),
            "{what}: h_bar accumulates"
        );
    }

    // Dot-product identity against the dual-number forward, in a few random directions.
    for _ in 0..3 {
        let (uy, uh) = (rng.vec(n, -1.0, 1.0), rng.vec(n_h, -1.0, 1.0));
        let yd: Vec<Dual64> =
            c.y.iter()
                .zip(&uy)
                .map(|(a, b)| Dual64::new(*a, *b))
                .collect();
        let hd: Vec<Dual64> = prep
            .h()
            .iter()
            .zip(&uh)
            .map(|(a, b)| Dual64::new(*a, *b))
            .collect();
        let mut wsd = cm.new_step_ws::<Dual64>();
        let mut dyd = vec![Dual64::from_re(0.0); n];
        cm.step_forward(&mut wsd, Dual64::from_re(c.t), &yd, &hd, &mut dyd);
        // The dual primal equals the f64 primal.
        let mut dy = vec![0.0; n];
        prep.rhs(&mut ws, c.t, &c.y, &mut dy);
        for i in 0..n {
            assert_eq!(dyd[i].re.to_bits(), dy[i].to_bits(), "{what}: dual primal");
        }
        let lhs: f64 = (0..n).map(|i| v[i] * dyd[i].eps).sum();
        let rhs = dot(&uy, &y_bar) + dot(&uh, &h_bar);
        let scale: f64 = (0..n).map(|i| (v[i] * dyd[i].eps).abs()).sum::<f64>() + 1e-300;
        assert!(
            (lhs - rhs).abs() <= 1e-12 * scale,
            "{what}: dot test <Ju,v> = {lhs}, <u,J^T v> = {rhs}"
        );
    }

    // Central finite differences of L = v . dy in every y_i and H_j.
    let loss = |y: &[f64], h: &[f64]| dot(&v, &dy_at(cm, c.t, y, h));
    let fd = |x0: f64| 1e-6 * x0.abs().max(1.0);
    for i in 0..n {
        let (mut yp, mut ym) = (c.y.clone(), c.y.clone());
        let d = fd(c.y[i]);
        yp[i] += d;
        ym[i] -= d;
        let g = (loss(&yp, prep.h()) - loss(&ym, prep.h())) / (2.0 * d);
        assert!(
            (g - y_bar[i]).abs() <= 1e-6 * (1.0 + g.abs()),
            "{what}: FD y[{i}]: {g} vs {}",
            y_bar[i]
        );
    }
    for j in 0..n_h {
        let (mut hp, mut hm) = (prep.h().to_vec(), prep.h().to_vec());
        let d = fd(prep.h()[j]);
        hp[j] += d;
        hm[j] -= d;
        let g = (loss(&c.y, &hp) - loss(&c.y, &hm)) / (2.0 * d);
        assert!(
            (g - h_bar[j]).abs() <= 1e-6 * (1.0 + g.abs()),
            "{what}: FD H[{j}]: {g} vs {}",
            h_bar[j]
        );
    }
}

/// `run_vjp` against finite differences of `H(p)`, then the chain `p_bar = run_vjp(h_bar)`
/// against finite differences of `v . dy` as a function of `p`.
pub fn check_run_vjp(c: &Case, what: &str) {
    let cm = &c.cm;
    let prep = cm.prepare_with_y0(&c.p, &c.y).unwrap();
    let (n, n_h) = (cm.n_states(), cm.n_h());
    let mut rng = Rng(0xC0FF_EE11);
    let fd = |x0: f64| 1e-6 * x0.abs().max(1.0);

    // L(p) = w . H(p).
    let w = rng.vec(n_h, -1.0, 1.0);
    let g = prep.run_vjp(&w, &[]);
    assert_eq!(g.len(), c.p.len());
    let l = |p: &[f64]| dot(&w, cm.prepare_with_y0(p, &c.y).unwrap().h());
    for i in 0..c.p.len() {
        let (mut pp, mut pm) = (c.p.clone(), c.p.clone());
        let d = fd(c.p[i]);
        pp[i] += d;
        pm[i] -= d;
        let want = (l(&pp) - l(&pm)) / (2.0 * d);
        assert!(
            (want - g[i]).abs() <= 1e-6 * (1.0 + want.abs()),
            "{what}: run_vjp p[{i}]: FD {want} vs {}",
            g[i]
        );
    }

    // The chain: G(p) = v . dy(t, y; H(p)).
    let v = rng.vec(n, -1.0, 1.0);
    let mut ws = prep.workspace();
    let (mut y_bar, mut h_bar) = (vec![0.0; n], vec![0.0; n_h]);
    prep.rhs_vjp(&mut ws, c.t, &c.y, &v, &mut y_bar, &mut h_bar);
    let g = prep.run_vjp(&h_bar, &[]);
    let gl = |p: &[f64]| {
        let pr = cm.prepare_with_y0(p, &c.y).unwrap();
        dot(&v, &dy_at(cm, c.t, &c.y, pr.h()))
    };
    for i in 0..c.p.len() {
        let (mut pp, mut pm) = (c.p.clone(), c.p.clone());
        let d = fd(c.p[i]);
        pp[i] += d;
        pm[i] -= d;
        let want = (gl(&pp) - gl(&pm)) / (2.0 * d);
        assert!(
            (want - g[i]).abs() <= 1e-6 * (1.0 + want.abs()),
            "{what}: chain p[{i}]: FD {want} vs {}",
            g[i]
        );
    }
}
