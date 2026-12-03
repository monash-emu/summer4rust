//! Smooth Hermite interpolation (card H1, `docs/specs/conditions-and-hermite.md` §3).
//!
//! One factory, [`Hermite`]`{ order, derivs }`, covers every smooth interpolant of summer4's
//! generalised-interpolator design: `order` 0, 1 or 2 is the continuity of the result in its
//! argument, and `derivs` is a [`Rule`] that turns knot values into knot derivatives. The
//! built-in rules ([`rules::flat`], [`rules::centred`], [`rules::spline`], [`rules::monotone`])
//! each carry a hand-written vector-Jacobian product; a custom rule that has none falls back on
//! dual numbers.
//!
//! Two nodes carry the work: [`Node::KnotDerivs`] (run stage when the knots are) computes the
//! derivatives once per draw, and [`Node::HermiteInterp`] evaluates the piecewise polynomial at
//! every step. The reference is summer4's `smooth.py` (branch `docs/smooth-interpolators`,
//! commit `fab4fa8`); where it and `interps.py` differ, `smooth.py` is normative.
//!
//! **End derivatives are zero for every rule.** The tape instruction sets `d[·, 0]` and
//! `d[·, n−1]` to zero after the rule has run and discards the rule's cotangents there, so
//! clamping outside the knots stays `C^order`. A custom rule need not (and cannot) set them.

use std::fmt;
use std::sync::Arc;

use smallvec::SmallVec;
use summer4_taxonomy::Property;

use crate::error::ExprError;
use crate::expr::{Expr, check_breakpoints, linear};
use crate::node::{NdArray, Node, NodeRef};
use crate::scalar::Scalar;
use crate::stage::{Join, Stage};

#[cfg(feature = "dual")]
use crate::scalar::Dual64;

// ---------------------------------------------------------------------------------------------
// Rule traits

/// Identity of a rule for hash-consing: its name and its settings as `f64` bit patterns.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct RuleKey {
    /// The rule's name (`"centred"`, ...).
    pub name: Arc<str>,
    /// Settings as `f64::to_bits` (for example `eps_rel` of `monotone`).
    pub settings: SmallVec<[u64; 2]>,
}

/// A knot-derivative rule: values at knots to derivatives at knots, one column at a time.
///
/// Implementations are generic over [`Scalar`] so forward mode is free. End derivatives are
/// overwritten with zero by the caller, so a rule only needs to fill the interior.
pub trait Rule: Send + Sync + 'static {
    /// Name and settings, for hash-consing and messages.
    fn key(&self) -> RuleKey;
    /// Highest derivative order the rule provides.
    fn max_order(&self) -> u8;
    /// `d` is `order × n` row-major; `xs` holds `n` breakpoints and `ys` `n` values (one column).
    /// May allocate small scratch (it runs in the run stage, once per draw).
    fn derivs<S: Scalar>(&self, xs: &[S], ys: &[S], order: u8, d: &mut [S])
    where
        Self: Sized;
    /// Optional hand VJP. `d` is the forward result (end entries zero), `d_bar` the cotangent
    /// with its end entries already zeroed; accumulate into `xs_bar` and `ys_bar`. `None` selects
    /// the dual-number fallback (§3.6).
    #[allow(clippy::too_many_arguments)]
    fn vjp(
        &self,
        _xs: &[f64],
        _ys: &[f64],
        _order: u8,
        _d: &[f64],
        _d_bar: &[f64],
        _xs_bar: &mut [f64],
        _ys_bar: &mut [f64],
    ) -> Option<()> {
        None
    }
}

/// The object-safe face of a [`Rule`].
pub trait DynRule: Send + Sync {
    /// Name and settings.
    fn key(&self) -> RuleKey;
    /// Highest derivative order.
    fn max_order(&self) -> u8;
    /// Forward in `f64`.
    fn derivs_f64(&self, xs: &[f64], ys: &[f64], order: u8, d: &mut [f64]);
    /// Forward with one tangent.
    #[cfg(feature = "dual")]
    fn derivs_dual(&self, xs: &[Dual64], ys: &[Dual64], order: u8, d: &mut [Dual64]);
    /// Reverse mode (accumulates), by the rule's hand VJP or the dual-number fallback.
    #[allow(clippy::too_many_arguments)]
    fn vjp(
        &self,
        xs: &[f64],
        ys: &[f64],
        order: u8,
        d: &[f64],
        d_bar: &[f64],
        xs_bar: &mut [f64],
        ys_bar: &mut [f64],
    );
}

/// A shared handle to a rule.
pub type RuleRef = Arc<dyn DynRule>;

impl fmt::Debug for dyn DynRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DynRule({})", self.key().name)
    }
}

/// Erases a [`Rule`] into a [`RuleRef`].
pub struct Ruled<R: Rule>(pub R);

impl<R: Rule> DynRule for Ruled<R> {
    fn key(&self) -> RuleKey {
        self.0.key()
    }
    fn max_order(&self) -> u8 {
        self.0.max_order()
    }
    fn derivs_f64(&self, xs: &[f64], ys: &[f64], order: u8, d: &mut [f64]) {
        self.0.derivs::<f64>(xs, ys, order, d);
    }
    #[cfg(feature = "dual")]
    fn derivs_dual(&self, xs: &[Dual64], ys: &[Dual64], order: u8, d: &mut [Dual64]) {
        self.0.derivs::<Dual64>(xs, ys, order, d);
    }
    fn vjp(
        &self,
        xs: &[f64],
        ys: &[f64],
        order: u8,
        d: &[f64],
        d_bar: &[f64],
        xs_bar: &mut [f64],
        ys_bar: &mut [f64],
    ) {
        if self
            .0
            .vjp(xs, ys, order, d, d_bar, xs_bar, ys_bar)
            .is_some()
        {
            return;
        }
        #[cfg(feature = "dual")]
        {
            // Dual-number fallback: one forward pass per input, seeding that input.
            let n = xs.len();
            let mut xd: Vec<Dual64> = xs.iter().map(|&x| Dual64::from_re(x)).collect();
            let mut yd: Vec<Dual64> = ys.iter().map(|&y| Dual64::from_re(y)).collect();
            let mut out = vec![Dual64::from_re(0.0); d.len()];
            let dot = |out: &[Dual64]| -> f64 {
                out.iter().zip(d_bar).map(|(o, b)| o.eps * b).sum::<f64>()
            };
            for j in 0..n {
                xd[j].eps = 1.0;
                self.0.derivs::<Dual64>(&xd, &yd, order, &mut out);
                xs_bar[j] += dot(&out);
                xd[j].eps = 0.0;
                yd[j].eps = 1.0;
                self.0.derivs::<Dual64>(&xd, &yd, order, &mut out);
                ys_bar[j] += dot(&out);
                yd[j].eps = 0.0;
            }
        }
        #[cfg(not(feature = "dual"))]
        panic!(
            "rule {} has no hand VJP and the `dual` feature is off",
            self.0.key().name
        );
    }
}

/// `a / b` with an exact primal (`f64` division): num-dual's `/` multiplies by a reciprocal,
/// which can differ from `f64` division in the last bit. (The tape interpreter's `sdiv`.)
pub fn sdiv<S: Scalar>(a: S, b: S) -> S {
    let (x, y) = (a.re(), b.re());
    S::chain2(a, b, x / y, 1.0 / y, -x / (y * y))
}

// ---------------------------------------------------------------------------------------------
// Shared pieces of the built-in rules

/// Segment lengths `h_j = x_{j+1} − x_j` and secants `s_j = (y_{j+1} − y_j)/h_j`.
fn secants<S: Scalar>(xs: &[S], ys: &[S]) -> (Vec<S>, Vec<S>) {
    let n = xs.len();
    let mut h = Vec::with_capacity(n.saturating_sub(1));
    let mut s = Vec::with_capacity(n.saturating_sub(1));
    for j in 0..n.saturating_sub(1) {
        let hj = xs[j + 1] - xs[j];
        h.push(hj);
        s.push(sdiv(ys[j + 1] - ys[j], hj));
    }
    (h, s)
}

/// The shared secant step of every VJP: from `s̄_j` and `h̄_j` to `x̄` and `ȳ`.
fn secant_vjp(
    h: &[f64],
    s: &[f64],
    s_bar: &[f64],
    h_bar: &[f64],
    xs_bar: &mut [f64],
    ys_bar: &mut [f64],
) {
    for j in 0..h.len() {
        let g = s_bar[j] / h[j];
        ys_bar[j + 1] += g;
        ys_bar[j] -= g;
        let hb = h_bar[j] - g * s[j];
        xs_bar[j + 1] += hb;
        xs_bar[j] -= hb;
    }
}

/// Solve a tridiagonal system by the Thomas algorithm (no pivoting; the systems here are
/// diagonally dominant). Row `k` reads `sub[k]·z_{k−1} + diag[k]·z_k + sup[k]·z_{k+1} = rhs[k]`;
/// `sub[0]` and `sup[m−1]` are not used.
fn thomas<S: Scalar>(sub: &[S], diag: &[S], sup: &[S], rhs: &[S]) -> Vec<S> {
    let m = diag.len();
    let mut cp = vec![S::cst(0.0); m];
    let mut dp = vec![S::cst(0.0); m];
    for k in 0..m {
        if k == 0 {
            cp[0] = sdiv(sup[0], diag[0]);
            dp[0] = sdiv(rhs[0], diag[0]);
        } else {
            let den = diag[k] - sub[k] * cp[k - 1];
            cp[k] = sdiv(sup[k], den);
            dp[k] = sdiv(rhs[k] - sub[k] * dp[k - 1], den);
        }
    }
    let mut z = dp.clone();
    for k in (0..m.saturating_sub(1)).rev() {
        z[k] = dp[k] - cp[k] * z[k + 1];
    }
    z
}

// ---------------------------------------------------------------------------------------------
// The built-in rules

/// All knot derivatives zero: smoothstep (order 1) or smootherstep (order 2) segments.
#[derive(Clone, Copy, Debug)]
pub struct Flat;

/// Derivatives of the parabola through each knot and its neighbours. Local; can overshoot.
#[derive(Clone, Copy, Debug)]
pub struct Centred;

/// Clamped cubic-spline slopes (the `C²` continuity system with zero end slopes). Global; can
/// overshoot. Order 1 only.
#[derive(Clone, Copy, Debug)]
pub struct Spline;

/// Smooth shape-preserving slopes `m = d0·d1·(d0 + d1)/(d0² + d1² + ε)`. Order 1 only.
#[derive(Clone, Copy, Debug)]
pub struct Monotone {
    /// `ε = eps_rel · mean(s²) + f64::MIN_POSITIVE`.
    pub eps_rel: f64,
}

impl Rule for Flat {
    fn key(&self) -> RuleKey {
        RuleKey {
            name: "flat".into(),
            settings: SmallVec::new(),
        }
    }
    fn max_order(&self) -> u8 {
        2
    }
    fn derivs<S: Scalar>(&self, _xs: &[S], _ys: &[S], _order: u8, d: &mut [S]) {
        d.fill(S::cst(0.0));
    }
    fn vjp(
        &self,
        _xs: &[f64],
        _ys: &[f64],
        _order: u8,
        _d: &[f64],
        _d_bar: &[f64],
        _xs_bar: &mut [f64],
        _ys_bar: &mut [f64],
    ) -> Option<()> {
        Some(())
    }
}

impl Rule for Centred {
    fn key(&self) -> RuleKey {
        RuleKey {
            name: "centred".into(),
            settings: SmallVec::new(),
        }
    }
    fn max_order(&self) -> u8 {
        2
    }
    fn derivs<S: Scalar>(&self, xs: &[S], ys: &[S], order: u8, d: &mut [S]) {
        let n = xs.len();
        d.fill(S::cst(0.0));
        let (h, s) = secants(xs, ys);
        for i in 1..n.saturating_sub(1) {
            let big = h[i - 1] + h[i];
            d[i] = sdiv(h[i] * s[i - 1] + h[i - 1] * s[i], big);
            if order >= 2 {
                d[n + i] = sdiv(S::cst(2.0) * (s[i] - s[i - 1]), big);
            }
        }
    }
    fn vjp(
        &self,
        xs: &[f64],
        ys: &[f64],
        order: u8,
        d: &[f64],
        d_bar: &[f64],
        xs_bar: &mut [f64],
        ys_bar: &mut [f64],
    ) -> Option<()> {
        let n = xs.len();
        let (h, s) = secants(xs, ys);
        let mut s_bar = vec![0.0; n - 1];
        let mut h_bar = vec![0.0; n - 1];
        for i in 1..n - 1 {
            let big = h[i - 1] + h[i];
            let (m, mb) = (d[i], d_bar[i]);
            s_bar[i - 1] += mb * h[i] / big;
            s_bar[i] += mb * h[i - 1] / big;
            h_bar[i] += mb * (s[i - 1] - m) / big;
            h_bar[i - 1] += mb * (s[i] - m) / big;
            if order >= 2 {
                let (c, cb) = (d[n + i], d_bar[n + i]);
                s_bar[i] += 2.0 * cb / big;
                s_bar[i - 1] -= 2.0 * cb / big;
                h_bar[i - 1] -= cb * c / big;
                h_bar[i] -= cb * c / big;
            }
        }
        secant_vjp(&h, &s, &s_bar, &h_bar, xs_bar, ys_bar);
        Some(())
    }
}

impl Rule for Spline {
    fn key(&self) -> RuleKey {
        RuleKey {
            name: "spline".into(),
            settings: SmallVec::new(),
        }
    }
    fn max_order(&self) -> u8 {
        1
    }
    fn derivs<S: Scalar>(&self, xs: &[S], ys: &[S], _order: u8, d: &mut [S]) {
        let n = xs.len();
        d.fill(S::cst(0.0));
        if n < 3 {
            return;
        }
        let (h, s) = secants(xs, ys);
        let m = n - 2;
        let (mut sub, mut diag, mut sup, mut rhs) = (
            Vec::with_capacity(m),
            Vec::with_capacity(m),
            Vec::with_capacity(m),
            Vec::with_capacity(m),
        );
        for i in 1..n - 1 {
            sub.push(h[i]);
            diag.push(S::cst(2.0) * (h[i - 1] + h[i]));
            sup.push(h[i - 1]);
            rhs.push(S::cst(3.0) * (h[i] * s[i - 1] + h[i - 1] * s[i]));
        }
        let z = thomas(&sub, &diag, &sup, &rhs);
        d[1..n - 1].copy_from_slice(&z);
    }
    fn vjp(
        &self,
        xs: &[f64],
        ys: &[f64],
        _order: u8,
        d: &[f64],
        d_bar: &[f64],
        xs_bar: &mut [f64],
        ys_bar: &mut [f64],
    ) -> Option<()> {
        let n = xs.len();
        if n < 3 {
            return Some(());
        }
        let (h, s) = secants(xs, ys);
        let m = n - 2;
        // The interior matrix A: row k (knot i = k + 1) is [h_i, 2 H_i, h_{i-1}].
        let (mut sub, mut diag, mut sup) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
        for k in 0..m {
            let i = k + 1;
            sub[k] = h[i];
            diag[k] = 2.0 * (h[i - 1] + h[i]);
            sup[k] = h[i - 1];
        }
        // Aᵀ: its sub-diagonal is A's super-diagonal shifted, and vice versa.
        let mut sub_t = vec![0.0; m];
        let mut sup_t = vec![0.0; m];
        for k in 0..m {
            if k >= 1 {
                sub_t[k] = sup[k - 1];
            }
            if k + 1 < m {
                sup_t[k] = sub[k + 1];
            }
        }
        let lam = thomas(&sub_t, &diag, &sup_t, &d_bar[1..n - 1]);
        let mut s_bar = vec![0.0; n - 1];
        let mut h_bar = vec![0.0; n - 1];
        for i in 1..n - 1 {
            let l = lam[i - 1];
            h_bar[i] += -l * d[i - 1] + 2.0 * (-l * d[i]) + 3.0 * l * s[i - 1];
            h_bar[i - 1] += 2.0 * (-l * d[i]) - l * d[i + 1] + 3.0 * l * s[i];
            s_bar[i - 1] += 3.0 * l * h[i];
            s_bar[i] += 3.0 * l * h[i - 1];
        }
        secant_vjp(&h, &s, &s_bar, &h_bar, xs_bar, ys_bar);
        Some(())
    }
}

impl Rule for Monotone {
    fn key(&self) -> RuleKey {
        RuleKey {
            name: "monotone".into(),
            settings: SmallVec::from_slice(&[self.eps_rel.to_bits()]),
        }
    }
    fn max_order(&self) -> u8 {
        1
    }
    fn derivs<S: Scalar>(&self, xs: &[S], ys: &[S], _order: u8, d: &mut [S]) {
        let n = xs.len();
        d.fill(S::cst(0.0));
        let (_, s) = secants(xs, ys);
        let mut acc = S::cst(0.0);
        for sj in &s {
            acc += *sj * *sj;
        }
        let mean = sdiv(acc, S::cst(s.len() as f64));
        let eps = S::cst(self.eps_rel) * mean + S::cst(f64::MIN_POSITIVE);
        for i in 1..n.saturating_sub(1) {
            let (d0, d1) = (s[i - 1], s[i]);
            d[i] = sdiv(d0 * d1 * (d0 + d1), d0 * d0 + d1 * d1 + eps);
        }
    }
    fn vjp(
        &self,
        xs: &[f64],
        ys: &[f64],
        _order: u8,
        d: &[f64],
        d_bar: &[f64],
        xs_bar: &mut [f64],
        ys_bar: &mut [f64],
    ) -> Option<()> {
        let n = xs.len();
        let (h, s) = secants(xs, ys);
        let mean = s.iter().map(|v| v * v).sum::<f64>() / s.len() as f64;
        let eps = self.eps_rel * mean + f64::MIN_POSITIVE;
        let mut s_bar = vec![0.0; n - 1];
        let mut eps_bar = 0.0;
        for i in 1..n - 1 {
            let (d0, d1) = (s[i - 1], s[i]);
            let q = d0 * d0 + d1 * d1 + eps;
            let (m, mb) = (d[i], d_bar[i]);
            s_bar[i - 1] += mb * (2.0 * d0 * d1 + d1 * d1 - 2.0 * m * d0) / q;
            s_bar[i] += mb * (d0 * d0 + 2.0 * d0 * d1 - 2.0 * m * d1) / q;
            eps_bar -= mb * m / q;
        }
        for j in 0..n - 1 {
            s_bar[j] += eps_bar * self.eps_rel * 2.0 * s[j] / (n - 1) as f64;
        }
        let h_bar = vec![0.0; n - 1];
        secant_vjp(&h, &s, &s_bar, &h_bar, xs_bar, ys_bar);
        Some(())
    }
}

/// The built-in rules as [`RuleRef`]s.
pub mod rules {
    use super::*;

    /// All knot derivatives zero.
    pub fn flat() -> RuleRef {
        Arc::new(Ruled(Flat))
    }
    /// Parabola-through-neighbours derivatives (orders 1 and 2).
    pub fn centred() -> RuleRef {
        Arc::new(Ruled(Centred))
    }
    /// Clamped cubic-spline slopes (order 1).
    pub fn spline() -> RuleRef {
        Arc::new(Ruled(Spline))
    }
    /// Shape-preserving slopes (order 1); `eps_rel` is the smoothing of the denominator
    /// (`1e-9` in the reference).
    pub fn monotone(eps_rel: f64) -> RuleRef {
        Arc::new(Ruled(Monotone { eps_rel }))
    }
}

// ---------------------------------------------------------------------------------------------
// The factory

/// A Hermite interpolator spec: `C^order` in its argument, knot derivatives from `derivs`.
///
/// `order` 0 is linear (it builds an [`Node::Interp`] of kind `Linear`, so there is one linear
/// evaluator). Outside the knots the value clamps to the end values.
#[derive(Clone)]
pub struct Hermite {
    /// Continuity order: 0, 1 or 2.
    pub order: u8,
    /// The derivative rule.
    pub derivs: RuleRef,
}

impl fmt::Debug for Hermite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Hermite(order={}, derivs={})",
            self.order,
            self.derivs.key().name
        )
    }
}

impl Hermite {
    /// A spec; errors if `order > 2` or the rule does not provide that order.
    pub fn new(order: u8, derivs: RuleRef) -> Result<Self, ExprError> {
        if order > 2 {
            return Err(ExprError::HermiteOrder { order });
        }
        if order > derivs.max_order() {
            return Err(ExprError::RuleOrder {
                rule: derivs.key().name,
                order,
                max: derivs.max_order(),
            });
        }
        Ok(Hermite { order, derivs })
    }

    /// The continuity of the interpolant in its argument (`= order`).
    pub fn continuity(&self) -> u8 {
        self.order
    }

    fn check_knots(&self, bps: &[NodeRef]) -> Result<(), ExprError> {
        check_breakpoints(bps)?;
        if bps.len() < 2 {
            return Err(ExprError::HermiteTooFewKnots { n: bps.len() });
        }
        Ok(())
    }

    fn build<S: Stage>(
        &self,
        arg: NodeRef,
        bps: Box<[NodeRef]>,
        values: NodeRef,
        derivs: Option<NodeRef>,
        over: Option<Property>,
    ) -> Expr<S> {
        let derivs = match (self.order, derivs) {
            (0, _) => values.clone(),
            (_, Some(d)) => d,
            (order, None) => std::sync::Arc::new(Node::KnotDerivs {
                rule: self.derivs.clone(),
                order,
                breakpoints: bps.clone(),
                values: values.clone(),
            }),
        };
        Expr::from_parts(Node::HermiteInterp {
            order: self.order,
            arg,
            breakpoints: bps,
            values,
            derivs,
            over,
        })
    }

    /// Interpolate scalar (or one-axis array) `values` at `breakpoints`, evaluated at `arg`.
    ///
    /// Errors: fewer than two breakpoints, `values.len() != breakpoints.len()`, all-constant
    /// breakpoints that do not strictly increase. Breakpoints given as expressions must stay
    /// strictly increasing at run time; this is not checked.
    pub fn call<A: Stage + Join<K>, K: Stage>(
        &self,
        arg: Expr<A>,
        breakpoints: Vec<Expr<K>>,
        values: Vec<Expr<K>>,
    ) -> Result<Expr<<A as Join<K>>::Out>, ExprError> {
        let bps: Box<[NodeRef]> = breakpoints.into_iter().map(Expr::into_node).collect();
        self.check_knots(&bps)?;
        if values.len() != bps.len() {
            return Err(ExprError::InterpLengths {
                name: "Hermite",
                values: values.len(),
                breakpoints: bps.len(),
            });
        }
        if self.order == 0 {
            return linear(
                arg,
                bps.iter().cloned().map(Expr::from_parts_ref).collect(),
                values,
            );
        }
        let stacked = Arc::new(Node::Stack(
            values.into_iter().map(Expr::into_node).collect(),
        ));
        Ok(self.build(arg.into_node(), bps, stacked, None, None))
    }

    /// As [`Hermite::call`] with `values` one array expression, `Array([n])` or `Array([n, K])`
    /// (its shape is checked when kinds are inferred).
    pub fn call_array<A: Stage + Join<K>, K: Stage>(
        &self,
        arg: Expr<A>,
        breakpoints: Vec<Expr<K>>,
        values: Expr<K>,
    ) -> Result<Expr<<A as Join<K>>::Out>, ExprError> {
        let bps: Box<[NodeRef]> = breakpoints.into_iter().map(Expr::into_node).collect();
        self.check_knots(&bps)?;
        Ok(self.build(arg.into_node(), bps, values.into_node(), None, None))
    }

    /// As [`Hermite::call_array`] with explicit knot derivatives, shape `[order, n]` or
    /// `[order, n, K]` (ignored at order 0).
    pub fn call_with_derivs<A: Stage + Join<K>, K: Stage>(
        &self,
        arg: Expr<A>,
        breakpoints: Vec<Expr<K>>,
        values: Expr<K>,
        derivs: Expr<K>,
    ) -> Result<Expr<<A as Join<K>>::Out>, ExprError> {
        let bps: Box<[NodeRef]> = breakpoints.into_iter().map(Expr::into_node).collect();
        self.check_knots(&bps)?;
        Ok(self.build(
            arg.into_node(),
            bps,
            values.into_node(),
            Some(derivs.into_node()),
            None,
        ))
    }

    /// Interpolate every column of a `(T, K)` table at `arg`; the result is grouped over `over`.
    /// The knots are constants, so lowering folds [`Node::KnotDerivs`] at compile time.
    pub fn table<A: Stage>(
        &self,
        times: &[f64],
        values: NdArray,
        over: &Property,
        arg: Expr<A>,
    ) -> Result<Expr<A>, ExprError> {
        if values.shape.len() != 2 {
            return Err(ExprError::TableValuesNotMatrix {
                shape: values.shape.to_vec(),
            });
        }
        let (rows, cols) = (values.shape[0], values.shape[1]);
        if cols != over.n_traits() {
            return Err(ExprError::TableColumns {
                cols,
                property: over.name().to_string(),
                traits: over.traits().iter().map(|t| t.to_string()).collect(),
            });
        }
        let bps: Box<[NodeRef]> = times.iter().map(|&t| Arc::new(Node::Const(t))).collect();
        self.check_knots(&bps)?;
        if rows != times.len() {
            return Err(ExprError::InterpLengths {
                name: "Hermite",
                values: rows,
                breakpoints: times.len(),
            });
        }
        if times.windows(2).any(|w| w[1] - w[0] <= 0.0) {
            return Err(ExprError::TableTimesNotIncreasing);
        }
        let values = Arc::new(Node::ArrayConst(Arc::new(values)));
        Ok(self.build(arg.into_node(), bps, values, None, Some(over.clone())))
    }
}
