//! Reference systems for tests (here and in other crates): exponential decay, logistic growth,
//! SIR and Lotka-Volterra, each with a hand-written VJP. Enabled by the `testing` feature.

use std::cell::Cell;

use crate::system::{OdeSystem, OdeVjp};

/// Wraps a test system to check the [`OdeVjp::rhs_vjp_after_rhs`] contract and count calls.
pub struct Checked<S> {
    /// The wrapped system.
    pub inner: S,
    /// Calls to [`OdeSystem::rhs`].
    pub rhs_calls: Cell<usize>,
    /// Calls to [`OdeVjp::rhs_vjp`].
    pub vjp_calls: Cell<usize>,
    /// Calls to [`OdeVjp::rhs_vjp_after_rhs`].
    pub after_rhs_calls: Cell<usize>,
}

/// The workspace of [`Checked`]: the last forward point.
pub struct CheckedWs {
    /// Time of the last [`OdeSystem::rhs`] (or [`OdeVjp::rhs_vjp`]) call.
    pub t: f64,
    /// State of that call.
    pub y: Vec<f64>,
    /// Whether a forward evaluation has been recorded.
    pub valid: bool,
}

impl<S: OdeVjp<Workspace = ()>> Checked<S> {
    /// Wrap `inner` with zeroed counters.
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            rhs_calls: Cell::new(0),
            vjp_calls: Cell::new(0),
            after_rhs_calls: Cell::new(0),
        }
    }
}

impl<S: OdeVjp<Workspace = ()>> OdeSystem for Checked<S> {
    type Workspace = CheckedWs;

    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn error_dim(&self) -> usize {
        self.inner.error_dim()
    }

    fn workspace(&self) -> CheckedWs {
        CheckedWs {
            t: 0.0,
            y: vec![0.0; self.inner.dim()],
            valid: false,
        }
    }

    fn rhs(&self, ws: &mut CheckedWs, t: f64, y: &[f64], dy: &mut [f64]) {
        ws.t = t;
        ws.y.clear();
        ws.y.extend_from_slice(y);
        ws.valid = true;
        self.rhs_calls.set(self.rhs_calls.get() + 1);
        self.inner.rhs(&mut (), t, y, dy);
    }
}

impl<S: OdeVjp<Workspace = ()>> OdeVjp for Checked<S> {
    fn n_params(&self) -> usize {
        self.inner.n_params()
    }

    fn rhs_vjp(
        &self,
        ws: &mut CheckedWs,
        t: f64,
        y: &[f64],
        v: &[f64],
        y_bar: &mut [f64],
        p_bar: &mut [f64],
    ) {
        self.vjp_calls.set(self.vjp_calls.get() + 1);
        ws.t = t;
        ws.y.clear();
        ws.y.extend_from_slice(y);
        ws.valid = true;
        self.inner.rhs_vjp(&mut (), t, y, v, y_bar, p_bar);
    }

    fn rhs_vjp_after_rhs(
        &self,
        ws: &mut CheckedWs,
        t: f64,
        y: &[f64],
        v: &[f64],
        y_bar: &mut [f64],
        p_bar: &mut [f64],
    ) {
        assert!(
            ws.valid,
            "rhs_vjp_after_rhs: workspace has no forward evaluation"
        );
        assert!(
            ws.t.to_bits() == t.to_bits(),
            "rhs_vjp_after_rhs: t mismatch: ws.t={:e} vs t={:e}",
            ws.t,
            t
        );
        assert_eq!(ws.y.len(), y.len(), "rhs_vjp_after_rhs: y length mismatch");
        for (i, (&a, &b)) in ws.y.iter().zip(y).enumerate() {
            assert!(
                a.to_bits() == b.to_bits(),
                "rhs_vjp_after_rhs: y[{i}] mismatch: ws={a:e} vs y={b:e}"
            );
        }
        self.after_rhs_calls.set(self.after_rhs_calls.get() + 1);
        self.inner.rhs_vjp(&mut (), t, y, v, y_bar, p_bar);
    }
}

/// A test system whose parameters can be read and rebuilt (for finite differences).
pub trait TestSystem: OdeVjp<Workspace = ()> + Sized {
    /// The differentiable parameters, in the order [`OdeVjp::rhs_vjp`] fills `p_bar`.
    fn params(&self) -> Vec<f64>;
    /// A copy with the parameters replaced (constants such as `N` are kept).
    fn with_params(&self, p: &[f64]) -> Self;
}

macro_rules! no_workspace {
    ($dim:expr) => {
        type Workspace = ();
        fn dim(&self) -> usize {
            $dim
        }
        fn workspace(&self) {}
    };
}

/// `dy = -k y`. Parameters `[k]`.
#[derive(Clone, Debug)]
pub struct ExpDecay {
    /// Decay rate.
    pub k: f64,
}

impl OdeSystem for ExpDecay {
    no_workspace!(1);
    fn rhs(&self, _: &mut (), _t: f64, y: &[f64], dy: &mut [f64]) {
        dy[0] = -self.k * y[0];
    }
}

impl OdeVjp for ExpDecay {
    fn n_params(&self) -> usize {
        1
    }
    fn rhs_vjp(
        &self,
        _: &mut (),
        _t: f64,
        y: &[f64],
        v: &[f64],
        y_bar: &mut [f64],
        p_bar: &mut [f64],
    ) {
        y_bar[0] += -self.k * v[0];
        p_bar[0] += -y[0] * v[0];
    }
}

impl TestSystem for ExpDecay {
    fn params(&self) -> Vec<f64> {
        vec![self.k]
    }
    fn with_params(&self, p: &[f64]) -> Self {
        Self { k: p[0] }
    }
}

/// `dy = r y (1 - y / K)`. Parameters `[r, K]`.
#[derive(Clone, Debug)]
pub struct Logistic {
    /// Growth rate.
    pub r: f64,
    /// Carrying capacity.
    pub k: f64,
}

impl OdeSystem for Logistic {
    no_workspace!(1);
    fn rhs(&self, _: &mut (), _t: f64, y: &[f64], dy: &mut [f64]) {
        dy[0] = self.r * y[0] * (1.0 - y[0] / self.k);
    }
}

impl OdeVjp for Logistic {
    fn n_params(&self) -> usize {
        2
    }
    fn rhs_vjp(
        &self,
        _: &mut (),
        _t: f64,
        y: &[f64],
        v: &[f64],
        y_bar: &mut [f64],
        p_bar: &mut [f64],
    ) {
        let (r, k, y) = (self.r, self.k, y[0]);
        y_bar[0] += r * (1.0 - 2.0 * y / k) * v[0];
        p_bar[0] += y * (1.0 - y / k) * v[0];
        p_bar[1] += r * y * y / (k * k) * v[0];
    }
}

impl TestSystem for Logistic {
    fn params(&self) -> Vec<f64> {
        vec![self.r, self.k]
    }
    fn with_params(&self, p: &[f64]) -> Self {
        Self { r: p[0], k: p[1] }
    }
}

/// SIR with frequency-dependent infection: `S' = -b S I / N`, `I' = b S I / N - g I`, `R' = g I`.
/// Parameters `[beta, gamma]`; `N` is a constant.
#[derive(Clone, Debug)]
pub struct Sir {
    /// Transmission rate.
    pub beta: f64,
    /// Recovery rate.
    pub gamma: f64,
    /// Total population (not differentiated).
    pub n: f64,
}

impl OdeSystem for Sir {
    no_workspace!(3);
    fn rhs(&self, _: &mut (), _t: f64, y: &[f64], dy: &mut [f64]) {
        let inf = self.beta * y[0] * y[1] / self.n;
        dy[0] = -inf;
        dy[1] = inf - self.gamma * y[1];
        dy[2] = self.gamma * y[1];
    }
}

impl OdeVjp for Sir {
    fn n_params(&self) -> usize {
        2
    }
    fn rhs_vjp(
        &self,
        _: &mut (),
        _t: f64,
        y: &[f64],
        v: &[f64],
        y_bar: &mut [f64],
        p_bar: &mut [f64],
    ) {
        let (s, i) = (y[0], y[1]);
        // Cotangent of the infection flux `inf = beta S I / N`.
        let c = v[1] - v[0];
        y_bar[0] += c * self.beta * i / self.n;
        y_bar[1] += c * self.beta * s / self.n + self.gamma * (v[2] - v[1]);
        p_bar[0] += c * s * i / self.n;
        p_bar[1] += i * (v[2] - v[1]);
    }
}

impl TestSystem for Sir {
    fn params(&self) -> Vec<f64> {
        vec![self.beta, self.gamma]
    }
    fn with_params(&self, p: &[f64]) -> Self {
        Self {
            beta: p[0],
            gamma: p[1],
            n: self.n,
        }
    }
}

/// Lotka-Volterra: `x' = a x - b x y`, `y' = c x y - d y`. Parameters `[a, b, c, d]`.
#[derive(Clone, Debug)]
pub struct LotkaVolterra {
    /// Prey growth.
    pub a: f64,
    /// Predation.
    pub b: f64,
    /// Predator growth per prey eaten.
    pub c: f64,
    /// Predator death.
    pub d: f64,
}

impl OdeSystem for LotkaVolterra {
    no_workspace!(2);
    fn rhs(&self, _: &mut (), _t: f64, y: &[f64], dy: &mut [f64]) {
        dy[0] = self.a * y[0] - self.b * y[0] * y[1];
        dy[1] = self.c * y[0] * y[1] - self.d * y[1];
    }
}

impl OdeVjp for LotkaVolterra {
    fn n_params(&self) -> usize {
        4
    }
    fn rhs_vjp(
        &self,
        _: &mut (),
        _t: f64,
        y: &[f64],
        v: &[f64],
        y_bar: &mut [f64],
        p_bar: &mut [f64],
    ) {
        let (x, w) = (y[0], y[1]);
        y_bar[0] += v[0] * (self.a - self.b * w) + v[1] * self.c * w;
        y_bar[1] += -v[0] * self.b * x + v[1] * (self.c * x - self.d);
        p_bar[0] += v[0] * x;
        p_bar[1] += -v[0] * x * w;
        p_bar[2] += v[1] * x * w;
        p_bar[3] += -v[1] * w;
    }
}

impl TestSystem for LotkaVolterra {
    fn params(&self) -> Vec<f64> {
        vec![self.a, self.b, self.c, self.d]
    }
    fn with_params(&self, p: &[f64]) -> Self {
        Self {
            a: p[0],
            b: p[1],
            c: p[2],
            d: p[3],
        }
    }
}

/// Knot values of the forcing `u` of [`ForcedLinear`] and [`ForcedStep`], at the times `2 j`.
pub const FORCED_VALUES: [f64; 11] = [0.0, 1.0, 0.2, 1.5, 0.3, 1.2, 0.0, 0.8, 0.1, 1.0, 0.5];

/// The step values `W = V ++ [0.5]` of [`ForcedStep`].
const FORCED_STEP_VALUES: [f64; 12] = [0.0, 1.0, 0.2, 1.5, 0.3, 1.2, 0.0, 0.8, 0.1, 1.0, 0.5, 0.5];

/// The interior knots `2, 4, ..., 18` of the forcing (the jump times of the forced systems).
pub fn forced_jumps() -> Vec<f64> {
    (1..10).map(|j| 2.0 * j as f64).collect()
}

/// `dy = -k y + u(t)`, `u` linear through the knots `(2 j, V[j])`, `j = 0..=10`, flat outside.
/// Parameters `[k]`. `u` does not depend on `k`.
#[derive(Clone, Debug)]
pub struct ForcedLinear {
    /// Decay rate.
    pub k: f64,
}

impl ForcedLinear {
    fn u(t: f64) -> f64 {
        let v = &FORCED_VALUES;
        if t <= 0.0 {
            return v[0];
        }
        if t >= 20.0 {
            return v[10];
        }
        // searchsorted(knots, t, side="right"), clamped to 1..=10.
        let i = (((t / 2.0).floor() as usize) + 1).clamp(1, 10);
        let (x0, x1) = (2.0 * (i - 1) as f64, 2.0 * i as f64);
        let (lo, hi) = (v[i - 1], v[i]);
        lo + (t - x0) / (x1 - x0) * (hi - lo)
    }
}

impl OdeSystem for ForcedLinear {
    no_workspace!(1);
    fn rhs(&self, _: &mut (), t: f64, y: &[f64], dy: &mut [f64]) {
        dy[0] = -self.k * y[0] + Self::u(t);
    }
}

impl OdeVjp for ForcedLinear {
    fn n_params(&self) -> usize {
        1
    }
    fn rhs_vjp(
        &self,
        _: &mut (),
        _t: f64,
        y: &[f64],
        v: &[f64],
        y_bar: &mut [f64],
        p_bar: &mut [f64],
    ) {
        y_bar[0] += -self.k * v[0];
        p_bar[0] += -y[0] * v[0];
    }
}

impl TestSystem for ForcedLinear {
    fn params(&self) -> Vec<f64> {
        vec![self.k]
    }
    fn with_params(&self, p: &[f64]) -> Self {
        Self { k: p[0] }
    }
}

/// `dy = -k y + u(t)`, `u(t) = W[#{j : 2 j <= t}]` (right-continuous step), `W = V ++ [0.5]`.
/// Parameters `[k]`.
#[derive(Clone, Debug)]
pub struct ForcedStep {
    /// Decay rate.
    pub k: f64,
}

impl ForcedStep {
    fn u(t: f64) -> f64 {
        let count = if t < 0.0 {
            0
        } else {
            (((t / 2.0).floor() as usize) + 1).min(11)
        };
        FORCED_STEP_VALUES[count]
    }
}

impl OdeSystem for ForcedStep {
    no_workspace!(1);
    fn rhs(&self, _: &mut (), t: f64, y: &[f64], dy: &mut [f64]) {
        dy[0] = -self.k * y[0] + Self::u(t);
    }
}

impl OdeVjp for ForcedStep {
    fn n_params(&self) -> usize {
        1
    }
    fn rhs_vjp(
        &self,
        _: &mut (),
        _t: f64,
        y: &[f64],
        v: &[f64],
        y_bar: &mut [f64],
        p_bar: &mut [f64],
    ) {
        y_bar[0] += -self.k * v[0];
        p_bar[0] += -y[0] * v[0];
    }
}

impl TestSystem for ForcedStep {
    fn params(&self) -> Vec<f64> {
        vec![self.k]
    }
    fn with_params(&self, p: &[f64]) -> Self {
        Self { k: p[0] }
    }
}
