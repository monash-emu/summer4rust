# Spec addendum: conditions and smooth Hermite interpolation

Status: implementation spec, 2026-12-03. Implements decision
[0004](../decisions/0004-conditions-smooth-first.md) (D3 settled). It extends
[expr-model-tape.md](expr-model-tape.md) and replaces that spec's former §2.7 [D3] proposal.

Sources:
- summer4's smooth-interpolator design note, branch `docs/smooth-interpolators` at commit
  `fab4fa8`, not on summer4 `main`: `futureplans/smooth-interpolators.md` ("note" below) and its
  plain-JAX reference module `futureplans/smooth-interpolators/smooth.py` ("ref" below). The
  sibling `interps.py` differs in two details (§3.3, §3.5); **`smooth.py` is normative**.
- summer4 v0.3.0a6 for everything that already exists (`Interp` kinds, `_norm_sigmoid`).

This is ahead of summer4 `main`: when summer4 lands its own API, summer4rust follows it and records
the change (0004, Consequences).

---

## 1. What goes where

| Item | Crate / file | Stage | Card |
|---|---|---|---|
| `SoftCond<S>`, `gt`/`lt` (smooth, the short names), `&`, `|`, `!`, `where_` blend, `ramp`, `staircase`, `window` | `summer4-expr/src/cond.rs` | any | E2 |
| `hard::{gt, ge, lt, le}`, `Cond<S>`, `hard::where_` | `summer4-expr/src/cond.rs` (module `hard`) | any | E2 |
| `Hermite`, `Rule` trait, `flat`, `centred`, `spline`, `monotone`, `KnotDerivs` and `HermiteInterp` nodes | `summer4-expr/src/hermite.rs` | Run (`KnotDerivs`) / Step | H1 |
| Tape instructions `KnotDerivs`, `HermiteInterp` (forward and VJP) | `summer4-model/src/tape/hermite.rs` | | H1 |
| Lowering of the two nodes, constant folding | `summer4-model/src/lower_hermite.rs` | | H1 |
| Diagnostics `HardThreshold`, `Discontinuity`, `allow_hard_conditions`, jump-time extraction | `summer4-model/src/diagnostics.rs` | | C1 |
| `jump_ts` in the solver and its adjoint | `summer4-solve` | | S-J (post-MVP) |

Facade re-exports: `summer4::{gt, lt, where_, ramp, staircase, window, Hermite, rules}` and the
module `summer4::hard`. Python: `summer4rust.gt/lt/where_/ramp/staircase/window`,
`summer4rust.interp.Hermite(order=…, derivs=…)`, `summer4rust.hard.gt(...)`.

Selectors and conditions stay distinct: **selectors choose compartments or edges at compile
time** (index arrays, masks); **conditions choose values at run time** from evaluated
expressions. A condition never selects compartments, and a selector never reads a value.

---

## 2. Conditions

### 2.1 Soft conditions (the default)

```rust
/// A weight in [0, 1], built from ramps. Not an `Expr`: it cannot be added to a rate by accident.
#[derive(Clone)]
pub struct SoftCond<S: Stage> { weight: NodeRef, _s: PhantomData<S> }

impl<A: Stage> Expr<A> {
    /// Smooth `self > at`: `ramp(self, at, width, 2)`.
    pub fn gt<B: Stage>(&self, at: impl Into<Expr<B>>, width: impl Into<Expr<Run>>) -> SoftCond<<A as Join<B>>::Out> where A: Join<B>;
    /// Smooth `self < at`: `1 − ramp(self, at, width, 2)`.
    pub fn lt<B: Stage>(&self, at: impl Into<Expr<B>>, width: impl Into<Expr<Run>>) -> SoftCond<<A as Join<B>>::Out> where A: Join<B>;
    pub fn gt_order<B: Stage>(&self, at: impl Into<Expr<B>>, width: impl Into<Expr<Run>>, order: RampOrder) -> SoftCond<..>;
    pub fn lt_order<B: Stage>(&self, at: impl Into<Expr<B>>, width: impl Into<Expr<Run>>, order: RampOrder) -> SoftCond<..>;
}
impl<A: Join<B>, B: Stage> BitAnd<SoftCond<B>> for SoftCond<A> { type Output = SoftCond<A::Out>; }  // w1·w2
impl<A: Join<B>, B: Stage> BitOr<SoftCond<B>>  for SoftCond<A> { type Output = SoftCond<A::Out>; }  // (w1 + w2) − w1·w2
impl<S: Stage> Not for SoftCond<S> { type Output = SoftCond<S>; }                                       // 1 − w
impl<S: Stage> SoftCond<S> { pub fn weight(&self) -> Expr<S>; }      // explicit escape to arithmetic
```

- `width` is an `Expr<Run>`, so it can be a calibrated parameter. There is no default width and no
  smooth `ge`/`le`: a smooth `ge` would equal `gt`, so offering both would suggest a difference that
  does not exist.
- `RampOrder { One, Two }`; `gt`/`lt` use `Two` (smootherstep, the order the note found mixes best,
  note "Calibrated steps and windows"). Settled 2026-12-03, orchestrator default (S1).
- Every operation builds plain expression nodes (§2.4). A `SoftCond` adds no instruction.
- Kinds broadcast like `Binary` (expr-model-tape §2.5): `Reduce(..).gt(threshold, w)` is Scalar, and
  a `Grouped` operand gives a grouped weight.

### 2.2 Hard conditions (explicit)

```rust
pub mod hard {
    pub enum CmpOp { Lt, Le, Gt, Ge }                 // no float equality
    #[derive(Clone)] pub struct Cond<S: Stage> { node: Arc<CondNode>, _s: PhantomData<S> }
    pub fn gt<A: Join<B>, B: Stage>(a: impl Into<Expr<A>>, b: impl Into<Expr<B>>) -> Cond<A::Out>;   // also ge, lt, le
    impl<A: Join<B>, B: Stage> BitAnd<Cond<B>> for Cond<A> { .. }   // and BitOr; Not for Cond<S>
    pub fn where_<C, A, B>(c: Cond<C>, a: impl Into<Expr<A>>, b: impl Into<Expr<B>>) -> Expr<Join3<C, A, B>>;
}
pub enum CondNode { Cmp { op: CmpOp, lhs: NodeRef, rhs: NodeRef }, And(Arc<CondNode>, Arc<CondNode>),
                    Or(Arc<CondNode>, Arc<CondNode>), Not(Arc<CondNode>) }
```

- `Join3<C, A, B>` = `<C as Join<<A as Join<B>>::Out>>::Out`.
- No operator overloads (`<`, `>`) exist for either kind of condition, and the comparison methods on
  `Expr` are the smooth ones, so a hard condition is only written through `hard::…`.
- Hard and soft conditions combine only explicitly: `Cond<S>::as_weight(&self) -> Expr<S>` is the
  0/1 weight `where_(self, 1.0, 0.0)`, which can then be multiplied with a soft weight
  (`soft.weight() * hard.as_weight()`). There is no `BitAnd<SoftCond>` for `Cond` and no implicit
  coercion. Settled 2026-12-03, orchestrator default (S4).
- Semantics, lowering (`CmpMask`, `MaskAnd`, `MaskOr`, `MaskNot`, `Where`) and the VJP (cotangent to
  the taken branch, none to the condition) are as in expr-model-tape §5.1. A NaN in a comparison is
  false; `!` of it is true.
- The **top-level `where_`** is generic over both kinds:
  `pub fn where_<C: Condition<SC>, ...>(c: C, a, b)`, with `trait Condition<S>` sealed and
  implemented by `SoftCond<S>` (blend, §2.3) and `hard::Cond<S>` (select). `hard::where_` is the
  same function, re-exported for readability.

### 2.3 Blend semantics

`where_(soft, a, b)` = `w·a + (1 − w)·b`, built as `Binary(Add, Binary(Mul, w, a), Binary(Mul,
Binary(Sub, 1, w), b))` in that order. Consequences, all tested (§5.4):
- `w = 1` gives `a` exactly when `b` is finite (`1·a + 0·b`); `w = 0` gives `b` exactly when `a` is
  finite. A non-finite branch leaks through a zero weight (`0·inf = NaN`), unlike a hard `where_`;
  documented.
- `where_(w, a, a) = a` to rounding.
- Gradients reach `a`, `b`, `w`, and through `w` the threshold `at`, the `width` and the argument.

### 2.4 Ramps, staircases, windows (ref `smooth.py` "ramps, steps, windows")

```rust
pub fn ramp<A, B>(arg: impl Into<Expr<A>>, at: impl Into<Expr<B>>, width: impl Into<Expr<Run>>, order: RampOrder) -> Expr<Join<A,B>>;
pub fn staircase<A>(arg: impl Into<Expr<A>>, times: Vec<Expr<_>>, levels: Vec<Expr<_>>, width: impl Into<Expr<Run>>, order: RampOrder) -> Result<Expr<_>, ExprError>;
pub fn window<A>(arg: impl Into<Expr<A>>, start: impl Into<Expr<_>>, end: impl Into<Expr<_>>, width: impl Into<Expr<Run>>, order: RampOrder) -> Expr<_>;
```

Lowered to existing elementwise nodes (expr-model-tape §2.3), in the reference's operation order:
```
z = (arg − at) / width + 0.5
u = minimum(maximum(z, 0.0), 1.0)                       // jnp.clip
order One: u·u·(3 − 2·u)                                // ((u*u) * (3 - (2*u)))
order Two: (u·u·u)·((10 − 15·u) + 6·u·u)                // u**3 * (10 - 15*u + 6*u*u)
staircase = levels[0] + Σ_i (levels[i+1] − levels[i]) · ramp(arg, times[i], width, order)   (i ascending)
window    = ramp(arg, start, w, o) · (1 − ramp(arg, end, w, o))
```
- `staircase`: `levels.len() == times.len() + 1` and `times` non-empty, else `StaircaseLengths`
  (`smooth.py` relies on NumPy shape errors; the Rust message names both lengths). Valid in any order
  of `times`.
- `x.gt(at, w)` is exactly `ramp(x, at, w, Two)`; `x.lt(at, w)` is exactly `1 − ramp(…)`, so
  `x.gt(s, w) & x.lt(e, w)` is **the same expression tree** as `window(x, s, e, w, Two)` and
  evaluates bitwise equal.
- `Maximum`/`Minimum` keep JAX's tie rule (0.5 split). At `u ∈ {0, 1}` the ramp polynomials have zero
  slope, so ties change nothing.

### 2.5 Diagnostics and calibration refusal (card C1)

```rust
pub enum Diagnostic {
    HardThreshold { location: RootLoc, source: HardSource, node: String /* py_repr */, params: Vec<ParamPath>,
                    severity: Severity /* Refusing | Informational */ },
    Discontinuity { location: RootLoc, source: HardSource, node: String, on: DiscontinuityOn /* Time | State */,
                    jump: Option<JumpSource> },
}
pub enum HardSource { Cond, StepInterp, LinearInterp, Floor, LookupIndex }
pub enum RootLoc { FlowRate(Arc<str>), Adjustment(Arc<str>, usize), Split(Arc<str>), Save(Arc<str>), Output(Arc<str>), Init }
impl CompiledModel {
    pub fn diagnostics(&self) -> &[Diagnostic];
    pub fn allow_hard_conditions(self) -> CompiledModel;            // sets a flag
    pub fn check_gradient_ready(&self) -> Result<(), ModelError>;   // HardConditionsRefused unless allowed
    pub fn jump_times(&self, prepared: &Prepared) -> Vec<f64>;      // sorted, deduplicated
}
```

- At `compile()`, every **hard site** reachable from any root is examined. Each distinct node is
  examined once; roots are walked in topo order, then saves, then outputs. The hard sites, settled
  2026-12-03 as an orchestrator default (S2), are:

  | Site (`HardSource`) | "threshold" operands | "switching" operand |
  |---|---|---|
  | `CondNode::Cmp` (`Cond`) | `lhs`, `rhs` | `lhs`, `rhs` |
  | `Interp{Step}` (`StepInterp`) | breakpoints | `arg` |
  | `Interp{Linear}` and `Hermite{order:0}` (`LinearInterp`) | breakpoints | `arg` |
  | `Unary{Floor}` (`Floor`) | the argument's parameter-dependent part | argument |
  | `Lookup` (`LookupIndex`) | `index` | `index` |

  - **HardThreshold** if a threshold operand has a non-empty `param_paths()`. `severity =
    Refusing`, except as noted under jump times below.
  - **Discontinuity** if a switching operand is step stage. `on = Time` when the only step leaf below
    it is `Time`, else `State`. A site can have both.
  - Parameter-free sites, for example tb_scale's `Lookup(Param("mixing"), floor(Time() − 1850))`,
    whose index has no parameter, give at most a Discontinuity and are never refused. A parameter
    *table* is differentiable and does not count.
  - For `Floor`, `floor(Time() − Param("t0"))` is a HardThreshold; `floor(Time() − 1850)` is not.
  - `Interp{Sigmoidal}` and `Hermite{order ≥ 1}` are continuous and are not hard sites.
- `check_gradient_ready` is called by every gradient entry point: `summer4::log_likelihood_and_grad`,
  the `Prepared` gradient helpers of card M6, and the numpyro wrapper. With any `Refusing`
  HardThreshold and no opt-in it returns `HardConditionsRefused`, with this message:
  `this model has hard conditions on parameters ({n}), whose gradient is zero: {first node} at {location}{, …}. Use a smooth condition (x.gt(at, width)) or a Hermite interpolator, or call allow_hard_conditions() to calibrate anyway.`
  Forward runs never refuse.
- **Jump times** (affine forms settled 2026-12-03, orchestrator default, S3). A hard `Cmp` is a
  jump-time candidate when one operand normalises to `a + b·Time()` with run-stage Scalar `a`, `b`
  and the other operand is a run-stage Scalar `c`. The switch time is `τ = (c − a)/b`; `b = 0` at run
  time gives no jump time and an informational note.
  - Normalisation, applied recursively to the operand:
    - `Time()` → `(0, 1)`;
    - `e ± k` → `(a ± k, b)`;
    - `k + e` → `(a + k, b)`;
    - `e · k` and `k · e` → `(a·k, b·k)`;
    - `e / k` → `(a/k, b/k)`;
    - `−e` → `(−a, −b)`.
    Here `k` is any run-stage Scalar and `e` is the recursive operand; this covers `time() ± c`,
    `(time() − a)/b` and `a + b·time()`.
  - Anything else (`Time` under a non-affine op, or two `Time` operands) is not a candidate.
  - Candidates get `jump: Some(JumpSource { tau: run-tape slot })`: a run-tape instruction sequence
    computing `τ` from the `H` entries is emitted, and `τ` itself is an `H` entry. `jump_times`
    reads those values.
  - summer4 parity models contain no hard conditions, so they never produce jump times and keep
    summer4's no-`jump_ts` behaviour (0004). Step and linear interpolation breakpoints are not jump
    candidates in this spec, because that would change summer4 parity runs. *Superseded by D14 /
    card S-J (`docs/specs/jump-times.md`, 2026-12-04): those breakpoints are collected as jump
    groups, and parity runs keep summer4's behaviour through `Jumps::Off` instead.*
- **After S-J lands** (S5): a HardThreshold whose site is a jump-time candidate, with every
  parameter it depends on inside `τ`, is downgraded to `severity = Informational`. It stays listed,
  but no longer refuses calibration, since its gradient is then correct.

---

## 3. Smooth Hermite interpolation (card H1)

### 3.1 The factory

```rust
#[derive(Clone)]
pub struct Hermite { pub order: u8 /* 0 | 1 | 2 */, pub derivs: RuleRef }
impl Hermite {
    pub fn new(order: u8, derivs: RuleRef) -> Result<Self, ExprError>;          // order > 2 or > rule.max_order() → error
    pub fn call<A, K>(&self, arg: impl Into<Expr<A>>, breakpoints: Vec<Expr<K>>, values: Vec<Expr<K>>) -> Result<Expr<Join<A,K>>, ExprError>;
    pub fn call_array<A, K>(&self, arg: impl Into<Expr<A>>, breakpoints: Vec<Expr<K>>, values: Expr<K> /* Array([n]) or ([n, K]) */) -> Result<..>;
    pub fn call_with_derivs<A, K>(&self, arg, breakpoints, values, derivs: Expr<K> /* Array([order, n(, K)]) */) -> Result<..>;
    pub fn table(&self, times: &[f64], values: NdArray /* (T, K) */, over: Property, arg: impl Into<Expr<A>>) -> Result<Expr<A>, ExprError>;  // Grouped(over)
    pub fn continuity(&self) -> u8;                                             // = order
}
pub mod rules { pub fn flat() -> RuleRef; pub fn centred() -> RuleRef; pub fn spline() -> RuleRef; pub fn monotone(eps_rel: f64) -> RuleRef; }
```

Validation (messages new, since the reference has none): `n ≥ 2` breakpoints (`HermiteTooFewKnots`);
`values` length or first axis `n`; all-`Const` breakpoints strictly increasing (as
`timevarying.py:31`); breakpoints Scalar; `derivs` shape `[order, n]` or `[order, n, K]`.
Breakpoints given as expressions must stay strictly increasing at run time; this is not checked
(summer4's rule for `Interp`).

**Relation to `linear` and existing kinds.** summer4's `Interp{Linear, Step, Sigmoidal}` and
`TableInterp` stay unchanged for parity (expr-model-tape §5.3–5.6). `Hermite{order: 0}` lowers to the
same `Interp{Linear}` instruction (`jnp.interp` semantics), so there is one linear evaluator. It
agrees with the reference's order 0 (`y0 + u·(y1 − y0)`, same operations) except for knots closer
than 2^-104, where `jnp.interp` takes the left value. `derivs` is ignored at order 0.

### 3.2 Nodes

```rust
Node::KnotDerivs { rule: RuleRef, order: u8, breakpoints: Box<[NodeRef]>, values: NodeRef /* stacked */ }
    // kind Array([order, n]) or Array([order, n, K]); stage = join(children) (Run for parameter knots)
Node::HermiteInterp { order: u8, arg: NodeRef, breakpoints: Box<[NodeRef]>, values: NodeRef, derivs: NodeRef }
    // kind Scalar or Array([K]); stage = join(children)
```

`Hermite::call` builds `KnotDerivs` (unless given explicit derivs) and `HermiteInterp`; scalar knot
values are stacked into one `values` node first (`Stack`). `KnotDerivs` with run-stage knots lands in
`H` (computed once per draw, note "How it fits summer4"). With constant knots and values it is
**constant-folded** at compile time (evaluated with `f64` into a constant slot). `Hermite::table`
always folds. Hashing for CSE includes the rule's `key()`.

### 3.3 Rules

```rust
pub trait Rule: Send + Sync + 'static {
    fn key(&self) -> RuleKey;                       // RuleKey { name: Arc<str>, settings: SmallVec<[u64; 2]> /* f64 bits */ }
    fn max_order(&self) -> u8;
    /// d: order × n row-major. xs: n breakpoints, ys: n values (one column).
    fn derivs<S: Scalar>(&self, xs: &[S], ys: &[S], order: u8, d: &mut [S]) where Self: Sized;
    /// Optional hand VJP (accumulates). Default None → dual-number fallback (§3.6).
    fn vjp(&self, _xs: &[f64], _ys: &[f64], _order: u8, _d: &[f64], _d_bar: &[f64],
           _xs_bar: &mut [f64], _ys_bar: &mut [f64]) -> Option<()> { None }
}
pub trait DynRule: Send + Sync { /* key, max_order, derivs_f64, derivs_dual, vjp — erased, as DynFn */ }
pub struct Ruled<R: Rule>(pub R);  impl<R: Rule> DynRule for Ruled<R>
pub type RuleRef = Arc<dyn DynRule>;
```

Custom rules register by name in the function registry's rule table (`register_rule!`, same
`inventory` mechanism as `register_fn!`, expr-model-tape §2.8); Python refers to them as
`interp.rule("name", **settings)`. The four built-ins have hand VJPs.

Notation per column: `h_j = x_{j+1} − x_j`, `s_j = (y_{j+1} − y_j)/h_j`, `j = 0..n−2`; interior knots
`i = 1..n−2`; `H_i = h_{i−1} + h_i`. **End derivatives are zero for every rule**: `KnotDerivs` sets
`d[·, 0] = d[·, n−1] = 0` after the rule and discards the rule's end cotangents (the design's
"every rule zeroes them", note "Ends"; custom rules are documented accordingly). The note's
`ends="extend"` option is post-v1; settled 2026-12-03, orchestrator default (S6).

| Rule | `max_order` | Derivatives (interior `i`) | Ref |
|---|---|---|---|
| `flat` | 2 | all zero | `smooth.py` `flat` |
| `centred` | 2 | `m_i = (h_i·s_{i−1} + h_{i−1}·s_i) / H_i`; order 2 also `c_i = 2·(s_i − s_{i−1}) / H_i` | `centred` |
| `spline` | 1 | solve `h_i·m_{i−1} + 2·H_i·m_i + h_{i−1}·m_{i+1} = 3·(h_i·s_{i−1} + h_{i−1}·s_i)` with `m_0 = m_{n−1} = 0` (clamped, zero end slopes; the note calls it natural, the code is clamped) | `spline` |
| `monotone(eps_rel = 1e-9)` | 1 | `d0 = s_{i−1}`, `d1 = s_i`, `ε = eps_rel·mean_j(s_j²) + f64::MIN_POSITIVE`, `m_i = d0·d1·(d0 + d1) / (d0² + d1² + ε)` | `monotone` (`interps.py` uses `1e-300` instead of `MIN_POSITIVE`; `smooth.py` wins) |

- `spline` forward: Thomas algorithm on the tridiagonal system (diagonally dominant, no pivoting;
  the reference uses `jax.lax.linalg.tridiagonal_solve`, hence the 1e-12 parity tolerance).
  `n = 2` gives `[0, 0]`.
- Order > `max_order` → `RuleOrder { rule, order, max }`, message
  `spline is implemented for order=1 (cubic) only` (resp. monotone), as the reference raises.

### 3.4 Instruction `KnotDerivs{rule, order, xs: Slot n, ys: Slot n×K, out: Slot order×n×K}` (run tape)

Forward: per column `k`, `rule.derivs` on `(xs, ys[·, k])`, then zero the ends; layout
`out[(o·n + i)·K + k]`.

VJP (per column, accumulating `x̄`, `ȳ`; `d̄` = cotangent with end entries ignored). Built-in rules
propagate to `s̄_j`, `h̄_j`, then the shared secant step: `ȳ_{j+1} += s̄_j/h_j`, `ȳ_j −= s̄_j/h_j`,
`h̄_j −= s̄_j·s_j/h_j`; `x̄_{j+1} += h̄_j`, `x̄_j −= h̄_j`.

- `centred`: `s̄_{i−1} += m̄_i·h_i/H_i`, `s̄_i += m̄_i·h_{i−1}/H_i`, `h̄_i += m̄_i·(s_{i−1} − m_i)/H_i`,
  `h̄_{i−1} += m̄_i·(s_i − m_i)/H_i`; order 2: `s̄_i += 2c̄_i/H_i`, `s̄_{i−1} −= 2c̄_i/H_i`,
  `h̄_{i−1} −= c̄_i·c_i/H_i`, `h̄_i −= c̄_i·c_i/H_i`.
- `monotone`: with `Q_i = d0² + d1² + ε`, `num_i = d0·d1·(d0 + d1)`:
  `s̄_{i−1} += m̄_i·(2·d0·d1 + d1² − 2·m_i·d0)/Q_i`, `s̄_i += m̄_i·(d0² + 2·d0·d1 − 2·m_i·d1)/Q_i`,
  `ε̄ = −Σ_i m̄_i·m_i/Q_i`, then `s̄_j += ε̄·eps_rel·2·s_j/(n−1)`.
- `spline`: `λ = A⁻ᵀ·m̄` (Thomas on the transposed system); `r̄ = λ`; for interior row `i`:
  `h̄_i += −λ_i·m_{i−1} + 2·(−λ_i·m_i) + 3·r̄_i·s_{i−1}`;
  `h̄_{i−1} += 2·(−λ_i·m_i) − λ_i·m_{i+1} + 3·r̄_i·s_i`; `s̄_{i−1} += 3·r̄_i·h_i`; `s̄_i += 3·r̄_i·h_{i−1}`.
- `flat`: none.
- Custom rules without a hand VJP: §3.6.

### 3.5 Instruction `HermiteInterp{order, x: Slot 1, xs: n, ys: n×K, d: order×n×K, out: K}` (step tape)

Forward, exactly as the reference `Hermite.__call__` (`smooth.py`):
```
idx = clamp(searchsorted_right(xs, x) − 1, 0, n − 2);  x0 = xs[idx]; x1 = xs[idx+1]; h = x1 − x0
r = (x − x0)/h;  u = min(max(r, 0), 1)                          // clamp outside the knots
y0 = ys[idx]; y1 = ys[idx+1]; m0 = d[0, idx]; m1 = d[0, idx+1]
order 1: u2 = u·u; u3 = u·u·u
  f = (2u3 − 3u2 + 1)·y0 + (u3 − 2u2 + u)·h·m0 + (3u2 − 2u3)·y1 + (u3 − u2)·h·m1
order 2: c0 = d[1, idx]; c1 = d[1, idx+1]; u3 = u·u·u; u4 = u3·u; u5 = u4·u
  f = (1 − 10u3 + 15u4 − 6u5)·y0 + (u − 6u3 + 8u4 − 3u5)·h·m0 + (0.5u² − 1.5u3 + 1.5u4 − 0.5u5)·h·h·c0
    + (10u3 − 15u4 + 6u5)·y1 + (−4u3 + 7u4 − 3u5)·h·m1 + (0.5u3 − u4 + 0.5u5)·h·h·c1
```
Terms are summed left to right as written. Clamping is through `u` (no outer `where`), so outside
the range `f` is the end value and every derivative in `x` is zero; the zero end derivatives make
the join `C^order`. (`interps.py` uses an outer `where` and an unclamped `u`; the values agree, and
`smooth.py` is normative.)

VJP, per column with `v = out̄`. Let `b_y0(u) … b_c1(u)` be the six basis polynomials above and
`b'` their `u`-derivatives:
- `ȳ[idx] += v·b_y0`, `ȳ[idx+1] += v·b_y1`, `d̄[0,idx] += v·b_m0·h`, `d̄[0,idx+1] += v·b_m1·h`,
  `d̄[1,idx] += v·b_c0·h²`, `d̄[1,idx+1] += v·b_c1·h²`.
- `g_u = v·Σ b'·coef` (coef = `y0`, `h·m0`, `h²·c0`, `y1`, `h·m1`, `h²·c1`);
  `g_h = v·(b_m0·m0 + b_m1·m1 + 2h·(b_c0·c0 + b_c1·c1))`.
- If `0 ≤ r ≤ 1` (unclamped, **ends included**): `x̄ += g_u/h`, `xs̄[idx] += g_u·(r − 1)/h − g_h`,
  `xs̄[idx+1] += −g_u·r/h + g_h`. Else (clamped): `xs̄[idx] −= g_h`, `xs̄[idx+1] += g_h`, nothing to `x`.
- `x̄` sums over the `K` columns.
- At an exact knot (`r = 0`), JAX's `clip` tie rule gives half the `x` derivative. Rust gives the
  true one-sided derivative, which is continuous there for `order ≥ 1`. Parity sample points avoid
  exact knots (§5.2).

### 3.6 Dual-number fallback for custom rules

When `Rule::vjp` returns `None`: for each input `j` of the column (`n` breakpoints, `n` values), run
`derivs::<Dual64>` with that input seeded (`eps = 1`) and add `Σ d̄·tangent` to its cotangent.
Cost is `2n` rule evaluations per column per draw, run-tape only.

---

## 4. Solver hook `jump_ts` (card S-J, post-MVP, owned by the solve crate)

- `SolveOptions::jump_ts: Vec<f64>` (from `CompiledModel::jump_times`). Semantics are diffrax 0.7
  `ClipStepSizeController(controller, jump_ts)` wrapped around the PID controller: a proposed step
  that would cross a jump time is clipped to end on it, and the next step starts just after it.
  These details are to be read from the pinned diffrax source by that card.
- The adjoint must differentiate the clipped step end as `t_jump(θ)`, so `∂/∂threshold` is nonzero
  (the note's measurement: with traced `jump_ts`, autodiff matched finite differences). The model
  side supplies `JumpSource.tau` (an `H` entry), so `t̄_jump` adds into `H̄[tau]`, and the run-tape
  VJP carries it to `a`, `b` and `c`.
- S-J also switches on the S5 downgrade in `diagnostics.rs`.
- Parity runs pass no `jump_ts`.

---

## 5. Tests

### 5.1 Unit (E2, C1)

- Type-level (compile-fail doctests): `x.gt(a, w) + 1.0` does not compile; `hard::gt(..) &
  x.gt(..)` does not compile; `Expr` has no `PartialOrd`; `Cond` has no `eq`.
- `x.gt(at, w)` at `x = at − w/2 − 1e-9` is `0.0`, at `at + w/2 + 1e-9` is `1.0`, at `at` is
  exactly `0.5`; monotone non-decreasing in `x` on a 1001-point grid.
- `hard::where_` VJP: the taken branch gets `v`, the other 0, the condition's operands 0.
- Diagnostics:
  - a model with `hard::gt(time(), param("t0"))` has one `HardThreshold { source: Cond, severity:
    Refusing }` and one `Discontinuity { on: Time, jump: Some }`;
  - `hard::gt(reduce(None), 5.0)` has a `Discontinuity { on: State, jump: None }` and no
    `HardThreshold`;
  - `check_gradient_ready` fails with the message prefix, and passes after
    `allow_hard_conditions()`;
  - `jump_times` returns the prepared `t0`.
- Hard sites (S2):
  - `step(time(), [param("b")], …)` and `linear(time(), [0, param("b")], …)` are refusing
    HardThresholds;
  - `floor(time() − param("t0"))` and a `Lookup` whose index reads a parameter are refusing
    HardThresholds;
  - tb_scale's `Lookup(param("mixing"), floor(time() − 1850))` and
    `step(time(), [10, 20], [param("a"), …])` (parameter *values*) give no HardThreshold, and
    `check_gradient_ready` passes;
  - `sigmoidal` and `Hermite{1}` with parameter breakpoints give nothing.
- Affine jump detection (S3): `hard::gt(time() − 2.0, p)` → τ = p + 2; `hard::lt((time() − a)/b, c)`
  → τ = a + b·c; `hard::ge(a + b·time(), c)` → τ = (c − a)/b; each τ checked numerically on prepared
  values. `hard::gt(time()·time(), c)` and `hard::gt(exp(time()), c)` are not candidates.
- `as_weight` (S4): `hard::gt(x, a).as_weight()` is 0 or 1 exactly; `soft.weight() *
  hard.as_weight()` compiles, and `soft & hard` does not (compile-fail doctest).

### 5.2 Parity with the reference module (H1)

Exporter: `tools/export_smooth.py`, run in the parity pixi environment against `smooth.py` at
`fab4fa8` (copied into `tools/third_party/smooth_fab4fa8.py` with its provenance header, since the
branch is not on main). It writes `parity/refs/smooth/<case>.json`:

```json
{ "source": "summer4 docs/smooth-interpolators@fab4fa8 smooth.py", "jax": "<version>",
  "case": "nonuniform", "xs": [...], "ys": [[...]],          // ys: n × K (K = 1 for scalar cases)
  "rule": "centred", "order": 2, "eps_rel": null,
  "D": [[[...]]],                                            // knot_derivatives, order × n × K
  "x": [...],                                                // 41 points from xs[0]−1 to xs[-1]+1, no exact knots (offset 1e-3·min h)
  "y": [[...]], "dydx": [[...]],                             // values and jax.grad in x, per column
  "w": [[...]],                                              // fixed random cotangent, seed 0
  "vjp_xs": [...], "vjp_ys": [[...]] }                       // grad of Σ w·y w.r.t. xs, ys
```

Cases:
- Knot sets:
  - `uniform`: `xs = [0, 1, 2, 3, 4]`, `ys = [0, 1, 0.5, 2, 2]`;
  - `nonuniform`: `xs = [0, 0.5, 2, 2.2, 5, 9]`, `ys = [1, 3, 2, 2, −1, 0.5]`;
  - `monotone_data`: the same `xs`, `ys = [0, 0.1, 0.15, 0.9, 1, 1]`;
  - `two_knots`: `xs = [0, 1]`, `ys = [0, 1]`;
  - `columns`: the `nonuniform` `xs` with `ys` of shape `(6, 3)`.
- Combinations: rules × orders `flat` {1, 2}, `centred` {1, 2}, `spline` {1}, `monotone` {1}, plus
  `order = 0`.
- `ramps.json`:
  - `ramp` at `at = 3`, `width = 2`, orders 1 and 2: values on a grid, and `jax.grad` w.r.t. `t`,
    `at` and `width`;
  - `window(t; 2, 6, 1.5)` and `window(t; 6, 2, 1.5)` (end < start);
  - `staircase(t; [5, 1, 3], [0, 1, 0.5, 2], 1)`;
  - all with values and gradients.

Tolerances: values rtol 1e-14 (atol 1e-15); gradients rtol 1e-12; `spline` values and gradients rtol
1e-12 (different tridiagonal algorithm). Rust evaluates through the tape (constant-folding off for
these tests) with the knots as parameters, so `vjp_xs` and `vjp_ys` exercise both instructions' VJPs.

### 5.3 Continuity, bounds, oracles (H1)

- **Continuity:** for every rule and order, and every interior knot `x_i`:
  - first derivative via `Dual64` at `x_i ± δ` (`δ = 1e-7·min h`): for `order ≥ 1`,
    `|y'(x_i+δ) − y'(x_i−δ)| ≤ 1e-5·max|y'|`; for `order = 0` the same test must **fail** on a knot
    where the secants differ (the control case);
  - second derivative by central differences of `Dual64` first derivatives (`ε = 1e-6·min h`) at
    `x_i ± 1e-4·min h`: agrees to relative 1e-3 for `order = 2` (all rules) and `spline` order 1,
    and must visibly differ for `centred` order 1 on `nonuniform`;
  - the same tests in the breakpoint `x_i` as the variable, for `order ≥ 1`;
  - at the outer knots, the derivative just inside is within `1e-6·max|y'|` of 0.
- **Monotone bounds:** on 200 random knot sets with ordered values (`ys` sorted), the `monotone`
  interpolant on a 1001-point grid stays within `[min, max]` of the neighbouring knot values of
  each segment (tolerance 1e-12).
- **Linear identity:** `Hermite{order:0}` equals `linear` (summer4's `Interp{Linear}`) bitwise on the
  `uniform` and `nonuniform` grids.
- **VJP oracles:** each built-in rule's hand VJP against the dual-number fallback (§3.6), rtol 1e-12;
  `HermiteInterp` reverse against `Dual64` forward and the dot-product test (expr-model-tape X10–X12).
- **Hoisting:** a model whose rate is `Hermite{2, centred}(time(), param knots)` gives the same
  vector field whether `KnotDerivs` sits in `H` or is forced into the step tape (test-only flag).

### 5.4 Soft-condition algebra (E2)

On random `w1, w2 ∈ [0, 1]` (1000 draws), with `a`, `b` finite:
- `!!c` equals `c` to rtol 1e-15;
- De Morgan `c1 | c2` against `!(!c1 & !c2)` to 1e-15;
- `c1 & c2` lies in `[0, min(w1, w2)]` and `c1 | c2` in `[max(w1, w2), 1]`;
- `where_(c, a, a) = a` to 1e-15;
- weight exactly 1 or 0 gives `a` or `b` bitwise;
- `x.gt(s, w) & x.lt(e, w)` is structurally equal to `window(x, s, e, w, Two)`;
- `staircase` equals `levels[k]` bitwise on each plateau, and stays within `[min, max]` of the
  levels for ordered `times`.

---

## 6. Card changes (amends expr-model-tape §10)

| Card | Change |
|---|---|
| E2 | now "registry + conditions": `registry.rs`, `cond.rs` (`SoftCond`, `hard`, `where_`, ramps); tests §5.1, §5.4 |
| **H1 Hermite** (new) | `summer4-expr/src/hermite.rs`, `summer4-model/src/tape/hermite.rs`, `summer4-model/src/lower_hermite.rs`; after **T1 and E2**; parallel with **M2/M3**; acceptance §5.2, §5.3 |
| **C1 condition diagnostics** (new, ½ day) | `summer4-model/src/diagnostics.rs` + a hook in `compiled.rs`; after **M2**; parallel with M4; tests §5.1 (diagnostics) |
| **S-J jump_ts** (new, post-MVP, solve lane) | `summer4-solve`: clipped controller and adjoint w.r.t. jump times; after M6; acceptance: a calibrated hard time switch's gradient matches finite differences, and step counts drop as in the note's input-data example |

Order: E1 → (M1 ∥ T1) → (E2, L1) → (M2 ∥ M3) → (H1 ∥ M4) → C1 → M5 → (M6 ∥ O1) → S-J.

## 7. Settled questions (2026-12-03, orchestrator defaults, flagged to the maintainers)

| # | Question | Default |
|---|---|---|
| S1 | Default ramp order for smooth `gt`/`lt` | Order 2 (smootherstep) |
| S2 | Do parameter-dependent step/linear breakpoints and `floor`/`Lookup` indices count as hard? | Yes: `HardThreshold` with refusal (§2.5). Parameter-free ones give at most a `Discontinuity` and are never refused |
| S3 | Affine time forms for jump detection | Normalised: `time() ± c`, `(time() − a)/b` and `a + b·time()` with run-stage `a`, `b`, `b ≠ 0`; nothing else |
| S4 | Combining hard and soft conditions | Only through an explicit `Cond::as_weight() -> Expr<S>` (0/1); no implicit coercion |
| S5 | A calibrated hard time switch fed to `jump_ts` once S-J lands | Allowed without opt-in, still reported (informational) |
| S6 | `ends="extend"` | Post-v1; zero end derivatives for all rules |

No open questions remain for this addendum.
