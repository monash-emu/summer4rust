# Spec: `summer4-expr`, `summer4-model` (tapes) and the `summer4-outputs` outline

Status: implementation spec, 2026-12-03. Source of truth for semantics: summer4 v0.3.0a6 (D8);
references are repo-relative paths in summer4. Depends on [taxonomy.md](taxonomy.md).

Decision tags:
- **[D1] decided**: port the planned unified idiom with typed stages `Run <: Step <: Post`
  (summer4 `plans/unified-lazy-idiom.plan.md` steps 36–38, 43).
- **[D2] decided**: Rust-backed summer4-like Python API; summer4 export only for parity.
- **No-Python rule (decided)**: nothing in a model's evaluation calls Python. Every summer4
  Python door (`defer`, `Transform`, `prepare_fn`, FOI `kind=callable`, `defer` over outputs) is
  replaced by built-in nodes plus the **named Rust function registry** (§2.8).
- **[D3] proposal**: `Cond<S>` comparisons and `where_` (§2.7). Everything tagged [D3] can be
  removed without touching the rest.
- **[D9]** API breaks B1, B2, B5, B6, B7, B10, B11, B13, B15, B18 are assumed adopted; new
  candidates are N1–N2 (taxonomy spec) and N3–N16 (§8).

Notation: `N` compartments, `E` edges of a flow, `K` traits of a property, `n_h` hoisted values,
`P` flat parameters. "Exactly" means the same operations in the same order as summer4, so f64
results agree to rounding (FMA/libm differences only; D5 L1 1e-14, L2 1e-12).

---

## 1. Crates and files

```
crates/summer4-expr/src/   lib.rs node.rs stage.rs expr.rs ops.rs cond.rs kind.rs param.rs
                           scalar.rs kernels.rs registry.rs foi.rs post.rs error.rs
crates/summer4-model/src/  lib.rs flow.rs join.rs split.rs adjust.rs actualize.rs topo.rs
                           init.rs model.rs lower.rs lower_epi.rs save.rs compiled.rs prepared.rs
                           error.rs tape/{mod.rs instr.rs plan.rs forward.rs reverse.rs init_kernel.rs}
crates/summer4-outputs/    (outline only, §7)
```

Dependencies: `summer4-expr` → `summer4-taxonomy`, `num-dual = "0.16"` (feature `dual`, default
on), `thiserror`, `indexmap`, `smallvec`, `inventory = "0.3"`. `summer4-model` →
`summer4-expr`, `summer4-taxonomy`, `summer4-solve` (for the `OdeSystem`/`OdeVjp` traits only).
No `unsafe` in either crate.

---

## 2. `summer4-expr`

### 2.1 `node.rs` — the untyped tree

```rust
pub type NodeRef = Arc<Node>;

pub enum Node {
    // run-stage leaves
    Const(f64),
    ArrayConst(Arc<NdArray>),                 // NdArray { shape: SmallVec<[usize;3]>, data: Box<[f64]> }, row-major
    Param(ParamPath),                         // summer4 FieldRef / Param (rates.py:222,233)
    // step-stage leaves
    Time,
    State,                                    // StateArray (rates.py:253)
    FlowRef { flow: Arc<str>, reduce: FlowReduce },
    Reduce { group_by: Option<Arc<str>>, where_: Option<Selector> },
    // interior
    Unary { op: UnaryOp, arg: NodeRef },
    Binary { op: BinaryOp, lhs: NodeRef, rhs: NodeRef },
    Interp { kind: InterpKind, breakpoints: Box<[NodeRef]>, values: Box<[NodeRef]>, arg: NodeRef, sharpness: f64 },
    TableInterp { kind: InterpKind, times: Arc<[f64]>, values: Arc<NdArray>, over: Property, arg: NodeRef, sharpness: f64 },
    Lookup { table: NodeRef, index: NodeRef, clamp: bool },
    GaussianPulse { arg: NodeRef, centre: NodeRef, width: NodeRef, height: NodeRef },
    Capture { name: Arc<str>, inner: NodeRef },
    Foi(Arc<ForceOfInfection>),               // foi.rs (data only; lowering in summer4-model)
    Call { f: FnRef, args: Box<[NodeRef]> },  // registry call (§2.8): replaces Defer
    Field { arg: NodeRef, name: Arc<str> },   // one field of a record-valued Call: replaces Item
    Where { cond: Arc<CondNode>, then: NodeRef, else_: NodeRef },   // [D3]
    // post stage [D1]
    Saved(Quantity),                          // post.rs
    OutputRef(Arc<str>),
    PostOp { op: PostOpKind, arg: NodeRef },
}
pub enum FlowReduce { Identity, Sum, SumBy(Arc<str>) }      // rates.py:31,281
pub enum InterpKind { Linear, Sigmoidal, Step }             // rates.py:37
```

- Not ported: `Params` (whole parameter object) and `Item` — the registry's record-valued `Call`
  and `Field` replace `field_refs(defer(f)(Params(), …), Schema)` (`rates.py:879`). Python's
  `field_refs(Params(), Schema)` still builds `Param` leaves (it is pure sugar).
- Structural identity: `impl Hash + Eq for Node` (manual): f64 fields compared and hashed by
  `to_bits()`; `Arc` children compared structurally (with an `Arc::ptr_eq` fast path); `FnRef` by
  registry name. Used by CSE (§4.5).
- `Node::children(&self) -> SmallVec<[&NodeRef; 4]>` in summer4's `rate_children` order
  (`rates.py:1081`): `Binary` lhs, rhs; `Unary` arg; `Interp` breakpoints…, values…, arg;
  `GaussianPulse` arg, centre, width, height; `TableInterp` arg; `Lookup` table, index; `Capture`
  inner; `Call` args; `Field` arg; `Where` cond's leaves (left to right), then, else; `Foi`
  contact_rate, exponent?, infectiousness values…, mixing matrix (if an expression); `PostOp` arg.
- `Node::flow_refs()`, `Node::param_paths()`: unions over the tree (`rates.py:1129`, `:1157`).
- `Node::py_repr()`: Python dataclass repr of the node, used only in error messages that embed a
  rate repr; tests compare those messages by prefix (§6.3).

### 2.2 `stage.rs`, `expr.rs` — typed stages [D1]

```rust
mod sealed { pub trait Sealed {} }
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum StageKind { Run = 0, Step = 1, Post = 2 }
pub trait Stage: sealed::Sealed + Copy + Send + Sync + 'static { const KIND: StageKind; }
#[derive(Clone, Copy)] pub struct Run;  #[derive(Clone, Copy)] pub struct Step;  #[derive(Clone, Copy)] pub struct Post;
pub trait Join<B: Stage>: Stage { type Out: Stage; }       // 9 impls: Out = max(Self, B)
pub trait AtMost<B: Stage>: Stage {}                       // Run≤Run,Step,Post; Step≤Step,Post; Post≤Post

#[derive(Clone)]
pub struct Expr<S: Stage> { node: NodeRef, _s: PhantomData<S> }
impl<S: Stage> Expr<S> {
    pub fn node(&self) -> &NodeRef;
    pub fn up<T: Stage>(self) -> Expr<T> where S: AtMost<T>;
    pub fn from_node(node: NodeRef) -> Result<Expr<S>, ExprError>;   // runtime check: stage(node) ≤ S
}
impl From<Expr<Run>> for Expr<Step>; impl From<Expr<Run>> for Expr<Post>; impl From<Expr<Step>> for Expr<Post>;
impl<S: Stage> From<f64> for Expr<S>;                                  // Const
```

- Operators (macro-generated for owned and `&` operands): `Add, Sub, Mul, Div` with
  `Expr<A> ⊗ Expr<B> -> Expr<<A as Join<B>>::Out>`, `Expr<S> ⊗ f64 -> Expr<S>`,
  `f64 ⊗ Expr<S> -> Expr<S>`; `Neg`. Each builds `Node::Binary`/`Unary` verbatim (no folding:
  `2.0 * x` is `Binary(Mul, Const 2, x)`, matching `__rmul__`, `rates.py:118`).
- Methods: `exp ln abs tanh sqrt floor sin cos`, `powf(e)`, `max(e)`, `min(e)`,
  `clip(lo: Option<_>, hi: Option<_>) -> Result` (= `max` then `min`, `rates.py:1033`; both `None`
  → `ClipNoBounds`). Free functions with summer4's names in `ops.rs`: `exp, log, tanh, sqrt, floor,
  maximum, minimum, clip` (`rates.py:994-1066`).
- Leaves: `param(name) -> Expr<Run>`, `field(path: &[&str]) -> Expr<Run>`, `constant(f64)`,
  `array(NdArray) -> Expr<Run>`, `time() -> Expr<Step>`, `state() -> Expr<Step>`,
  `reduce(where_: Option<Selector>) -> Expr<Step>`, `reduce_by(&Property, Option<Selector>)`.
  `FlowRef` comes from `FlowHandle` (§3.2).
- Time-varying constructors (`timevarying.py`), each `-> Result<Expr<Join<A,K>>>` for `arg:
  Expr<A>` and knots `Vec<Expr<K>>`: `linear`, `sigmoidal(…, sharpness)`, `step`, `piecewise`
  (= `step`), `gaussian_pulse(arg, centre, width, height)`. Validation and messages exactly as
  `timevarying.py:25-150` (non-empty, strictly increasing when all `Const`, lengths, sigmoidal ≥ 2).
  `table_interp(kind, times, values: NdArray (T,K), over, arg, sharpness)` validates as
  `rates.py:676-706`. `lookup(table, index, clamp)`: a `Const` table → `LookupScalarTable`
  (TypeError, `rates.py:740`).
- **Runtime stage** `stage(node) -> StageKind` (port of `stages.py:100-118` plus post): `Const,
  ArrayConst, Param` → Run; `Time, State, FlowRef, Reduce, Capture, Foi` → Step (always, even if
  children are Run); `Saved, OutputRef, PostOp` → Post; every other node → max over children
  (`TableInterp` → its `arg`; `Where` includes the condition's leaves); `Call` → max(args) (a
  registry fn may not raise it). Memoised per compile by node pointer.

### 2.3 `ops.rs`, `kernels.rs` — closed op sets (B2)

`UnaryOp { Neg, Exp, Log, Abs, Tanh, Sqrt, Floor, Sin, Cos }`,
`BinaryOp { Add, Sub, Mul, Div, Pow, Maximum, Minimum }`.

Loader names (`algebra.py:29-92`): canonical summer4 strings `neg exp log abs tanh sqrt floor sin
cos add sub mul div pow maximum minimum`, plus aliases `subtract multiply divide true_divide power
float_power negative absolute fabs`. Any other name → `UnknownOp { name }`; names in
`DENY_OPS` (`algebra.py:53`) → `DeniedOp` with summer4's message (`algebra.py:112-116`).
summer4 accepts any `jnp` ufunc; the set above is every op used in summer4's src, docs, tests
and benchmarks (grep, 2026-12-03); more are added on demand (B2).

Each op is one `kernels.rs` function returning value and partials, used by both the forward
interpreter (via `Scalar::chain*`) and the reverse sweep, so forward and reverse modes cannot
disagree. Partials reproduce JAX's JVP rules (ties and zeros included):

| Op | value `f` | `∂f/∂x` (or `∂f/∂a`, `∂f/∂b`) | edge cases |
|---|---|---|---|
| Neg | `-x` | `-1` | |
| Exp | `x.exp()` | `f` | |
| Log | `x.ln()` | `1/x` | `x=0` → `-inf`, `∂=inf`; `x<0` → NaN |
| Abs | `x.abs()` | `sign(x)`, `sign(0)=0`, `sign(NaN)=NaN` | |
| Tanh | `x.tanh()` | `1 - f*f` | |
| Sqrt | `x.sqrt()` | `0.5 / f` | `x=0` → `∂=inf` |
| Floor | `x.floor()` | `0` | |
| Sin / Cos | `sin x` / `cos x` | `cos x` / `-sin x` | |
| Add / Sub | `a+b` / `a-b` | `(1, 1)` / `(1, -1)` | |
| Mul | `a*b` | `(b, a)` | |
| Div | `a/b` | `(1/b, -a/(b*b))` | |
| Pow | `a.powf(b)` | `∂a = if b==0 {0} else {b * a.powf(b-1)}`; `∂b = if a==0 {0} else {a.ln() * f}` | JAX `_pow_jvp_lhs/_rhs`; `a<0`, non-integer `b` → NaN |
| Maximum | NaN if either is NaN, else larger | `a>b:(1,0)`, `a<b:(0,1)`, `a==b:(0.5,0.5)` | JAX `_balanced_eq`; **not** `f64::max` (which drops NaN) |
| Minimum | mirror of Maximum | mirror | |

Open check against the pinned jax (parity env): the two `Pow` zero cases and the 0.5 tie split.

### 2.4 `scalar.rs` — the `Scalar` trait

```rust
pub trait Scalar: Copy + Debug + Send + Sync + 'static
    + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
    + Neg<Output = Self> + AddAssign + MulAssign {
    fn cst(x: f64) -> Self;                                  // constant, zero tangent
    fn re(self) -> f64;                                      // primal value (control flow, masks)
    fn chain1(self, f: f64, dfdx: f64) -> Self;              // value f, tangent dfdx·ẋ
    fn chain2(a: Self, b: Self, f: f64, dfa: f64, dfb: f64) -> Self;
    fn chain_n(xs: &[Self], f: f64, dfs: &[f64]) -> Self;   // registry fns
}
impl Scalar for f64 { /* cst = x, re = self, chain* = f */ }
#[cfg(feature = "dual")]
impl Scalar for num_dual::Dual64 { /* cst = Dual64::from_re(x); re = self.re;
    chain1 = Dual64::new(f, dfdx * self.eps); chain2 = Dual64::new(f, dfa*a.eps + dfb*b.eps) */ }
```

All non-arithmetic ops go through `kernels.rs` + `chain*`. `+ - * /` use the type's operators
(num-dual's rules equal JAX's up to rounding). Lane types (`wide::f64x2/x4`) are Phase 4.

### 2.5 `kind.rs` — value kinds (B5)

```rust
pub enum Kind {
    Scalar,
    Grouped(Property),                 // one value per trait of one property (dense, K)
    PerCompartment,                    // N, pmap row order
    PerEdge(Arc<str>),                 // one value per edge of the named flow
    Array(SmallVec<[usize; 3]>),       // shape; [] and [1] normalise to Scalar
    Record(Arc<[FieldSpec]>),          // record-valued Call; only `Field` may consume it
}
pub struct KindCtx<'a> { pub pmap: &'a PropertyMap, pub params: &'a ParamLayout,
                         pub flows: &'a dyn Fn(&str) -> Option<FlowInfo> }   // n_edges, gather side
pub fn infer(node: &Node, cx: &KindCtx, memo: &mut KindMemo) -> Result<Kind, ExprError>;
```

A summer4 value is grouped by at most one property (`rates.py:291`); multi-property
`GroupedRate`s arise only from `defer`, which no longer exists, so `Grouped` holds one property.

| Node | Kind |
|---|---|
| `Const`, `Time`, `FlowRef{Sum}`, `Reduce{None,_}` | Scalar |
| `ArrayConst` / `Param` | `Array(shape)` from the data / the `ParamLayout` |
| `State` | PerCompartment |
| `FlowRef{Identity}` | `PerEdge(flow)` |
| `FlowRef{SumBy(p)}`, `Reduce{Some(p),_}`, `TableInterp{over: p}` | `Grouped(p)` |
| `Foi` | `Grouped(group_by)`, or Scalar when `group_by` is `None` |
| `Capture{inner}` | inner, which must be `Grouped` (`CaptureNotGrouped`, `compiled.py:419-426`) |
| `Unary` | arg's kind |
| `Binary`, `Where` [D3], `GaussianPulse` | broadcast (below) |
| `Lookup{table: Array([n, rest…]), index: Scalar}` | `Array(rest)` (Scalar if `rest` empty); index not Scalar → `LookupIndexNotScalar` |
| `Interp` | breakpoints and `arg` must be Scalar; values all Scalar → Scalar, all `Array([K])` → `Array([K])`, else `InterpValueKinds` |
| `Call` | `f.out_kind(arg kinds)` (§2.8) |
| `Field{arg: Record, name}` | that field's kind; unknown name → `UnknownField` |

Broadcast `bcast(a, b)` (symmetric unless stated): Scalar ⊗ X → X; `Grouped(p) ⊗ Grouped(q)` →
`Grouped(p)` if `p == q` else `GroupingsDiffer` (message `GroupedRate groupings differ: (p) vs
(q).`, `compiled.py:110`); `Grouped(p) ⊗ Array([K_p])` → `Grouped(p)`;
`PerCompartment ⊗ PerCompartment|Array([N])` → PerCompartment; `PerEdge(f) ⊗ PerEdge(f)` →
`PerEdge(f)`; `Array(s) ⊗ Array(s)` → `Array(s)`; anything else → `IncompatibleKinds { a, b }`
(break N9: NumPy-style broadcasting of unequal non-scalar shapes is not supported).

Alignment to a flow's edges is §4.3.

### 2.6 `param.rs` — parameters (B1)

```rust
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ParamPath(Box<[Arc<str>]>);           // ("mixing",), ("D","migration","baseline")
pub struct ParamEntry { pub offset: usize, pub shape: SmallVec<[usize; 3]>, pub len: usize }
pub struct ParamLayout { entries: IndexMap<ParamPath, ParamEntry>, len: usize }
impl ParamLayout {
    pub fn new(paths: impl IntoIterator<Item = ParamPath>, shapes: &BTreeMap<ParamPath, Vec<usize>>) -> Result<Self, ExprError>;
    pub fn len(&self) -> usize;
    pub fn get(&self, p: &ParamPath) -> Result<&ParamEntry, ExprError>;
    pub fn flatten(&self, values: &ParamValues, extra: ExtraParams) -> Result<Vec<f64>, ExprError>;
    pub fn unflatten(&self, flat: &[f64]) -> ParamValues;
}
pub type ParamValues = IndexMap<ParamPath, NdArray>;
pub enum ExtraParams { Ignore, Error }
```

- Entries are the model's `param_paths()` (rates, adjustments, splits, FOI, initial population,
  saves, outputs), **sorted** by path (component-wise `str` order), offsets contiguous in that
  order. Shape defaults to scalar; array parameters must be declared in `CompileOptions::
  param_shapes` (break N6: summer4 learns shapes at trace time). A declared path the model never
  reads is dropped.
- `flatten`: missing path → `MissingParam`, Python `KeyError`, message
  `Parameters have no field ('beta',).` (`rates.py:1185`, tuple repr of the path); shape mismatch
  → `ParamShape { path, expected, got }`; extra entries: `Ignore` (default for the numpyro bridge,
  which passes likelihood scales too) or `ExtraParam` error. See open question Q6.

### 2.7 `cond.rs` — run-time conditions [D3 proposal]

Selectors choose **compartments and edges at compile time** (they become index arrays and masks).
`Cond` chooses **values at run time** (per scalar or per element, from evaluated expressions). The
two never mix: a `Cond` cannot select compartments, and a `Selector` cannot read a value.

```rust
pub enum CmpOp { Lt, Le, Gt, Ge }                        // no Eq / Ne on floats (see below)
pub enum CondNode { Cmp { op: CmpOp, lhs: NodeRef, rhs: NodeRef },
                    And(Arc<CondNode>, Arc<CondNode>), Or(..), Not(Arc<CondNode>) }
#[derive(Clone)] pub struct Cond<S: Stage> { node: Arc<CondNode>, _s: PhantomData<S> }

impl<A: Stage> Expr<A> {
    pub fn lt<B: Stage>(&self, rhs: impl Into<Expr<B>>) -> Cond<<A as Join<B>>::Out> where A: Join<B>;  // also le, gt, ge
}
impl<A: Join<B>, B: Stage> BitAnd<Cond<B>> for Cond<A> { type Output = Cond<A::Out>; }  // and BitOr
impl<S: Stage> Not for Cond<S> { type Output = Cond<S>; }
pub fn where_<C, A, B>(cond: Cond<C>, a: impl Into<Expr<A>>, b: impl Into<Expr<B>>)
    -> Expr<<C as Join<<A as Join<B>>::Out>>::Out> where A: Join<B>, C: Join<<A as Join<B>>::Out>;
```

- `Cond` is not an `Expr`: there is no `Add` between `Cond` and `Expr`, so a condition can never be
  added to a rate. No `Eq`/`Ne` on floats: exact float equality is fragile and has measure zero
  under a solver; write `a.ge(x) & a.le(x)` if really meant.
- Semantics per element (kinds broadcast as `Binary`): `Lt` is `a < b` (IEEE: any NaN → false);
  `And`/`Or`/`Not` are boolean. `where_(c, a, b)` = `a` where `c`, else `b`; NaN in `a` or `b` is
  passed through only from the taken branch.
- Tape: a condition lowers to a **mask slot** of `S::cst(1.0)`/`S::cst(0.0)` (`CmpMask`,
  `MaskAnd`, `MaskOr`, `MaskNot`); `Where` reads `mask.re() != 0.0`.
- VJP: `a_bar += v` where taken, `b_bar += v` where not, **zero** to the condition's operands.
- Gradient caveat (document in rustdoc and the Python docstring): a parameter used only as a
  threshold inside a hard `where_` has zero gradient almost everywhere, so a sampler cannot
  calibrate it; a condition on `t` or `y` makes the vector field discontinuous, and the adaptive
  controller meets the jump with step rejections (parity of step counts with any other
  implementation then depends on where the jump falls).
- **Smooth alternative** (no new numerics): `smooth_where(x, x0, x1, a, b, sharpness) =
  sigmoidal(x, [x0, x1], [a, b], sharpness)`, i.e. summer4's normalised sigmoid blend
  (`compiled.py:222-236`, §5.6) from `a` at `x ≤ x0` to `b` at `x ≥ x1`. Gradients reach `x0`, `x1`,
  `a`, `b` and `x` inside the transition. Provided as a documented helper in `ops.rs`; it builds a
  plain `Interp` node.

### 2.8 `registry.rs` — named Rust functions (replaces every Python door)

Two function shapes, both generic over `Scalar` so forward mode is free and the VJP has a default:

```rust
/// Elementwise k-ary scalar function, broadcast like `Binary`. Covers defer(f)(Time(), Param(..))
/// patterns (lockdown, seasonality), Transform(fn, prev, *args), FOI custom kind (per group).
pub trait ElementwiseFn: Send + Sync + 'static {
    fn name(&self) -> &str;
    fn arity(&self) -> usize;
    fn eval<S: Scalar>(&self, args: &[S]) -> S where Self: Sized;
}
/// Array function: fixed input shapes → named output fields (a record). Covers prepare_fn,
/// field_refs(defer(f)(Params(), y=StateArray(), t=Time()), Schema) and defer over outputs.
pub trait ArrayFn: Send + Sync + 'static {
    fn name(&self) -> &str;
    fn signature(&self, arg_kinds: &[Kind]) -> Result<Arc<[FieldSpec]>, ExprError>;   // FieldSpec { name, kind }
    fn eval<S: Scalar>(&self, args: &[&[S]], out: &mut [&mut [S]]) where Self: Sized;
    /// Optional hand VJP; default None → dual-number fallback.
    fn vjp(&self, _args: &[&[f64]], _out_bar: &[&[f64]], _args_bar: &mut [&mut [f64]]) -> Option<()> { None }
}
```

Object safety: generic `eval` is not object-safe, so the registry stores an erased wrapper:

```rust
pub trait DynFn: Send + Sync {            // implemented by the blanket wrappers below
    fn name(&self) -> &str;
    fn out_kind(&self, args: &[Kind]) -> Result<Kind, ExprError>;
    fn eval_f64(&self, args: &[&[f64]], out: &mut [&mut [f64]]);
    fn eval_dual(&self, args: &[&[Dual64]], out: &mut [&mut [Dual64]]);
    fn vjp(&self, args: &[&[f64]], out_bar: &[&[f64]], args_bar: &mut [&mut [f64]]);   // accumulates
}
pub struct Elementwise<F: ElementwiseFn>(pub F);   impl<F> DynFn for Elementwise<F>
pub struct Arrayed<F: ArrayFn>(pub F);             impl<F> DynFn for Arrayed<F>
pub type FnRef = Arc<dyn DynFn>;
```

- `Elementwise::out_kind` = `bcast` over args (arity checked, `ArityMismatch`). Its `vjp` per
  element: evaluate `eval::<Dual64>` once per argument with that argument's `eps = 1` (k passes),
  `args_bar[i] += out_bar · ∂f/∂x_i` (summed over broadcast elements for a length-1 argument). Its
  forward under `Dual64` is exact; under f64, `eval::<f64>`.
- `Arrayed::out_kind` = `Kind::Record(signature)` (a single field named `""` collapses to that
  field's kind). Its `vjp`: the hand `vjp` if it returns `Some`, else forward mode column by
  column: for each input element `j`, run `eval::<Dual64>` with that element seeded and add
  `Σ_out out_bar · tangent` to `args_bar[j]` (cost = total input length; fine for parameter-sized
  inputs; state-sized inputs should supply a hand `vjp`).
- **Registration**:
  ```rust
  pub struct Registry { fns: RwLock<HashMap<Arc<str>, FnRef>> }
  pub fn registry() -> &'static Registry;                                  // OnceLock
  impl Registry {
      pub fn register(&self, f: FnRef) -> Result<(), ExprError>;          // duplicate → DuplicateFn
      pub fn get(&self, name: &str) -> Result<FnRef, ExprError>;         // UnknownFn { name, known }
      pub fn names(&self) -> Vec<Arc<str>>;                                // sorted
  }
  pub struct StaticFn(pub fn() -> FnRef);  inventory::collect!(StaticFn);
  #[macro_export] macro_rules! register_fn { ($ctor:expr) => { inventory::submit!(StaticFn(|| $ctor)); } }
  ```
  `registry()` drains `inventory::iter::<StaticFn>` on first use (duplicate names there panic
  with both names — a link-time programming error). Names are globally unique, `snake_case`,
  optionally `crate::name`.
- **Use from Rust**: `call(f: FnRef, args: Vec<Expr<_>>)`; typed helpers `call1/call2/call3`
  compute the stage join; variadic stage is `StageKind` max, checked by `Expr::from_node`.
- **Use from Python**: `summer4rust.fn("name")(*args)` resolves `registry().get(name)` when the
  node is built (unknown name → `KeyError` listing `names()`), and `.field("x")` / attribute
  access builds `Field`. Functions are Rust code linked into the extension module: built-ins
  shipped in `summer4-py`, or a user's own extension crate that depends on `summer4-py` and
  uses `register_fn!` (open question Q7). The export loader maps summer4's `Defer` by its
  `name=` to a registry name (`rates.py:440`, `defer(f, name=...)`) and errors when absent.
- Mapping of summer4 doors: `defer(f)(…)` → `Call` (elementwise or array); `Transform(fn, *args)`
  → `Adjustment::Transform { f: FnRef (elementwise, arity 1+len(args)), args }` evaluated as
  `f(prev, *aligned args)` per edge; `prepare_fn` → run-stage `ArrayFn` calls read through
  `Field`; FOI `kind=callable` → `FoiKind::Custom(FnRef)` elementwise `(I_g, N_g) -> shedding_g`
  (the callable received `GroupedRate`s; summer4 forbids parameters there, `infection.py:269`);
  `defer` over outputs → post-stage `Call` with an `ArrayFn` (§7).

### 2.9 `foi.rs`, `post.rs` — data types used by nodes

```rust
pub struct ForceOfInfection { pub name: Arc<str>, pub infectious: Selector, pub group_by: Option<Property>,
    pub mixing: Option<MixingMatrix>, pub kind: FoiKind, pub contact_rate: NodeRef,
    pub denominator: Option<Selector>, pub infectiousness: Vec<(Selector, NodeRef)>,
    pub normalize: Option<InfectiousnessNormalize>, pub exponent: Option<NodeRef> }
pub enum FoiKind { Frequency, Density, Generalised, Custom(FnRef) }
pub enum InfectiousnessNormalize { Population, Mean }
pub struct MixingMatrix { pub prop: Property, pub matrix: MixingSource, pub normalize: MixingNormalize, pub check_reciprocal: bool }
pub enum MixingSource { Static(Arc<NdArray>) /* already row-normalised if Rows */, Expr(NodeRef) }
pub enum MixingNormalize { Rows, None }
```

Constructors validate exactly as `infection.py:226-262` and `mixing.py:42-74` (same messages):
generalised needs `exponent`, `exponent` only with generalised, `mixing` needs `group_by` with the
same property name, static matrix shape `(K, K)`, zero row sum under `Rows`. Trait-map
infectiousness (`infection.py:95`) is Python sugar producing pairs. `per_trait` is a Rust helper.
`check_reciprocal` cannot raise inside a solve (no-Python rule; break N10): it is stored and
checked by `CompiledModel::check_reciprocity(params, y)`, a host method using `mixing.py:117-160`'s
formula and tolerance `1e-6`.

`Quantity` (post.rs): `Compartments { where_: Option<Selector>, group_by: Option<Property> }`,
`FlowMass { flows: SmallVec<[Arc<str>;1]>, where_: Option<EdgeSelector>, group_by: Option<(Property, Side)> }`,
`GroupedOutput(Arc<str>)`, `SavedExpr { expr: NodeRef, over: Option<Property> }` (`plan.py`).
`PostOpKind` is §7's list.

---

## 3. `summer4-model`: declarations and builder

### 3.1 Declarations (`flow.rs`, `split.rs`, `adjust.rs`, `init.rs`)

```rust
pub struct TransitionFlow { pub name: Arc<str>, pub source: Selector, pub dest: Selector, pub rate: Expr<Step>,
    pub pairing: Option<Pairing>, pub split: Option<SplitSpec>, pub absolute: bool, pub adjust: Vec<Adjustment> }
pub struct ExitFlow  { pub name: Arc<str>, pub source: Selector, pub rate: Expr<Step>, pub absolute: bool, pub adjust: Vec<Adjustment> }
pub struct EntryFlow { pub name: Arc<str>, pub dest: Selector, pub rate: Expr<Step>, pub split: Option<SplitSpec>, pub adjust: Vec<Adjustment> }
pub enum Flow { Transition(TransitionFlow), Exit(ExitFlow), Entry(EntryFlow) }   // From impls

pub enum Pairing { Chain(TraitChain), Matrix(TraitMatrix) }
pub struct TraitChain { pub property: Property, pub pairs: Vec<(Arc<str>, Arc<str>)>, pub rates: Option<Vec<ChainRate>> }
pub enum ChainRate { Number(f64), Expr(Expr<Step>) }      // a Const expr becomes Number (join.py:578)
impl TraitChain { pub fn new(..) -> Result<Self>; pub fn from_breakpoints(age: &Property, unit: f64) -> Result<Self>; }
pub struct TraitMatrix { pub property: Property, pub matrix: NdArray /* (K,K) dest×source */ }

pub struct SplitSpec(pub IndexMap<Arc<str> /*property name*/, IndexMap<Arc<str>, SplitValue>>);
pub enum SplitValue { Number(f64), Expr(Expr<Step>) }    // a Const expr stays Expr → dynamic (join.py:90)

pub enum Adjustment {
    Multiply  { value: Expr<Step>, where_: Option<FlowWhere>, precedence: Option<i32> },
    Overwrite { value: Expr<Step>, where_: Option<FlowWhere>, precedence: Option<i32> },
    Transform { f: FnRef, args: Vec<Expr<Step>>, where_: Option<FlowWhere>, precedence: Option<i32> },
}
pub struct InitialPopulation { pub base: Vec<(Selector, Expr<Run>)>, pub splits: Vec<InitSplit> }
pub struct InitSplit { pub prop: Property, pub weights: InitWeights, pub by: Vec<Property>, pub where_: Option<Selector>, pub normalize: bool }
pub enum InitWeights { Map(IndexMap<Arc<str>, InitWeight>), Expr(Expr<Run>) }
pub enum InitWeight { Number(f64), Expr(Expr<Run>), Remainder }
```

Validation and messages: `TraitChain` `join.py:638-718`, `TraitMatrix` `:725-734`, `SplitSpec`
normalisation `:200-216` (property given twice → `split= names property … more than once`),
adjustment precedence `rates.py:810-824`, `InitialPopulation` `initial.py:107-205` and
`_validate_weights` `:306-372` (exact messages; base value `Expr<Run>` makes the step-stage error
a type error in Rust, kept for dynamic trees via `Expr::from_node`).

### 3.2 Builder (`model.rs`) (B10)

```rust
#[derive(Clone)]
pub struct FlowModel { pmap: Arc<PropertyMap>, flows: Vec<Flow>, init: Option<InitialPopulation> }
pub struct FlowHandle { name: Arc<str> }
impl FlowHandle { pub fn mass(&self) -> Expr<Step>; pub fn sum(&self) -> Expr<Step>; pub fn sum_by(&self, p: &Property) -> Expr<Step>; }
pub struct CompileOptions { pub strict_pairing: bool /* true */, pub param_shapes: BTreeMap<ParamPath, Vec<usize>>,
                            pub save: Option<SavePlan> /* None = EVERYTHING */ }
impl FlowModel {
    pub fn new(pmap: PropertyMap) -> Self;
    pub fn pmap(&self) -> &PropertyMap;
    pub fn add_flow(&mut self, flow: impl Into<Flow>) -> Result<FlowHandle, ModelError>;      // DuplicateFlow
    pub fn flow(&self, name: &str) -> Result<&Flow, ModelError>;                               // UnknownFlow
    pub fn flow_mut(&mut self, name: &str) -> Result<&mut Flow, ModelError>;                   // replaces update_flow
    pub fn adjust_flow(&mut self, name: &str, adj: Vec<Adjustment>) -> Result<FlowHandle, ModelError>; // empty → error
    pub fn stratify(&mut self, prop: Property, where_: Option<Selector>) -> Result<(), ModelError>;
    pub fn set_initial_population(&mut self, pop: InitialPopulation);
    pub fn compile(&self, opts: &CompileOptions) -> Result<CompiledModel, ModelError>;
}
```

Messages: `Duplicate flow name 'x'.` (`compiled.py:1564`), `Unknown flow 'x'. Known: {'a', 'b'}`
(`:1566-1571`, braces and `repr`s joined by `, `), `FlowModel has no flows.`,
`adjust_flow requires at least one adjustment.`. `CompiledModel: Send + Sync`, immutable.

---

## 4. `compile()` step by step

### 4.1 Actualize each flow (`join.rs`, `split.rs`, `actualize.rs`) — L0-exact

Output per flow (`actualize.py:60-140`):
```rust
pub struct FlowEdges { pub name: Arc<str>, pub kind: FlowKind /* Transition|Exit|Entry */,
    pub src_idx: Option<Box<[u32]>>, pub dest_idx: Option<Box<[u32]>>, pub weight: Box<[f64]>, pub scale: Box<[f64]>,
    pub rate: NodeRef, pub absolute: bool, pub adjust: Vec<Adjustment> /* canonical order */,
    pub adjust_masks: Vec<Option<Box<[bool]>>>, pub edge_map: EdgeMap,
    pub pair: Option<PairCodes { src: Box<[u32]>, dest: Box<[u32]>, k: u32 }>, pub dynamic_split: Option<DynamicSplit> }
pub struct DynamicSplit { pub names: Vec<Arc<str>>, pub traits: Vec<Vec<Arc<str>>>, pub values: Vec<Vec<NodeRef>>,
    pub codes: Vec<Box<[i32]>> /* per row, len E */, pub group: Box<[u32]>, pub n_groups: u32, pub singleton: Box<[bool]> }
```

**`identity_join(pmap, source, dest, extra_bound, split, scale, strict)`** (`join.py:412-486`):
1. `src = select(source)`, `dst = select(dest)`; empty → `Source selector matched no
   compartments.` / `Destination selector matched no compartments.`
2. `bound = source.values() ∪ dest.values() ∪ extra_bound`; `mentioned = properties() of both`.
   For each pmap column in order: `src_has`/`dst_has` = any non-NA in the selected rows; both →
   `paired`; skip if bound; both and in `mentioned` → skip; both → **free**; dest only →
   **dest_only** (ordered); src only → `src_only`.
3. Validate split against dest_only (`join.py:218-255`, messages exact; static split: each ≥ 0,
   `|Σ−1| ≤ 1e-9`; dynamic properties skip those checks).
4. **Expand** (`join.py:357-409`): group key = the free-column code tuple. A source group with no
   destination → `No destination match for source {label!r} on free properties [..].` (first
   offending group in ascending *key* order; label of its first source row). Edge order: **for each
   source row in ascending index, its group's destination rows in ascending index.** Weights
   (`_dest_weights_by_group`, `:288-319`): `w = 1`; for each dest_only property in column order
   with a *static* split, `w = multi ? w · lookup(code) : w` (lookup 1 where NA or unnamed); group
   totals summed in ascending dest order; multi-member groups `w / total` (total ≤ 0 → `Dest-split
   weights summed to 0; check split proportions.`), single-member groups `1.0`.
5. `scale = [scale; E]`. Dynamic split (`:103-139`): rows = split properties with any `Expr`
   value, in `split` order; `codes[row][e]` = position of the edge's dest trait in that row's
   trait list, `-1` where NA; `group` = rank of the edge's source row among distinct source rows;
   `singleton = group size == 1`.
6. `EdgeMap::from_indices(src, dst, roles)`; strict pairing: for each pmap property not in
   `bound`, any `moves_mask` true → `strict_pairing: property 'p' is not bound by Trait/IsIn or
   extra_bound but this flow moves people along it.`

**Pairing** (`join.py:737-782`): `Chain`: one `identity_join(source & prop[src], dest & prop[dst],
extra={prop}, scale = number or 1)` per pair in order; `Matrix`: for `dest_code` in 0..K, `src_code`
in 0..K, skip `m[d,s] == 0`, scale `m[d,s]`. Concatenate parts (`_concat_edges`; dynamic splits
re-indexed onto the union of trait lists, groups offset per part, `:532-575`); merged roles; strict
check on the whole. `PairCodes` for `Matrix` only (`actualize.py:143-157`). Chain expression rates
become `Multiply(rate, where=Edge(Source(prop[s]) & Dest(prop[d])), precedence=-1)` prepended
before canonical sorting (`actualize.py:419-432`).

**Exit** (`actualize.py:483-503`): `src = select(source)` (empty → error), weight = scale = 1.
**Entry** (`:384-411`, `:505-525`): `group_prop = entry_group_property(rate)` (below); `dst =
select(dest)` (empty → error); dest_only = every property present on `dst` except `group_prop`;
validate split; no group: one group, `_group_weights` (`join.py:258`: n=1 → [1]; product of static
lookups; `/ Σ`, Σ ≤ 0 → error); grouped: rows with NA in `group_prop` → `Cannot sum_by('p'): some
dest rows lack that property.`; groups = distinct codes ascending, weights per group; `group` =
group rank (for dynamic split); scale 1; `absolute = true`.

**`entry_group_property(node)`** — summer4's syntactic rule (`actualize.py:331-348`), kept
exactly for parity (break N3 explains why B18's kind-based rule is *not* equivalent):
`FlowRef{SumBy(p)}` → p; `Reduce{Some(p)}` → p; `Reduce{None}` → none; `Capture{inner}` →
recurse; `Binary` → left, else right; `Foi` with `group_by` → it; anything else (Unary, Interp,
TableInterp, Lookup, Call, Where, …) → none.

**Adjustments** (`actualize.py:241-327`): sort stably by `(level, declaration index)` with level
= precedence, else Overwrite 0, Multiply 1, Transform 2. For each `where_`:
- `FlowWhere::Edge(s)` is used as is. `FlowWhere::Compartment(s)` is polarised: default side is
  `Source` for transition and exit, `Dest` for entry; for a transition with a split, `polarize(s)`
  (`:204-238`): if `s.properties()` is non-empty and ⊆ split properties → `Dest(s)`; disjoint (or
  empty) → `Source(s)`; else recurse through `And`/`Or`/`Not`, leaves to `Source`.
- `Dest(..)` on a flow without destination → `Dest(...) in where= on a flow without a
  destination`; same for `Source`.
- `mask = edge_map.mask(sel)`. If no edge is true: for each `(side, inner)` in the selector, any
  property of `inner` whose side column is all NA → `Adjustment where={where!r} can never apply on
  flow {name!r}: property {p!r} is absent on the {side} of every edge. Use Dest(...)/Source(...) or
  split=.`
- Overlap: two `Overwrite`s at the same level with intersecting masks (`None` = all) → error
  with summer4's text (`:179-201`); message tested by prefix.

### 4.2 Order, captures, stage checks

- **Topological order** (`actualize.py:528-552`): deps = flow refs of rate, adjustment values,
  transform args and dynamic split values. Unknown → `Flow 'x' references unknown flow(s)
  ['a'].` (KeyError). Then rounds: `ready` = remaining flows whose deps are all already ordered;
  sort `ready` by name (byte order); append; repeat. Empty `ready` → `Cyclic flow-rate references
  among ['a', 'b'].`
- **Stage check** (planned step 36): any flow root with stage `Post` → `flow '<name>' rate
  depends on a post-solve output` (only reachable from dynamic trees).
- **Capture metadata** (`compiled.py:837-860`, `:1683-1692`): walk each flow in topo order: rate,
  adjustment values / transform args, split values; record `Capture{name}` (kind `Grouped(p)`)
  and each `Foi` (its name, `group_by` or none). Insertion order is first sight. Two *different*
  nodes with the same capture name → `DuplicateCapture` (break N8; summer4 silently keeps the
  last).
- `fuse_reductions` (`fuse_reduce.py`) is **not** ported: it only reorders summation (D5 L2
  allows it).

### 4.3 Alignment of a value to a flow's edges

Gather side: `src_idx` for transition and exit, `dest_idx` for entry. Rules in summer4's
precedence (`compiled.py:584-623`):

| Kind | Instruction(s) | Error |
|---|---|---|
| `Grouped(p)` | `Gather` by `codes_p[gather_idx[e]]` | any NA → `Cannot align grouped rate over 'p': some gather rows lack that property.` |
| `Array([K,K])` and the flow has `PairCodes` with that K | `PairGather` (`m[dest_code·K + src_code]`) | |
| Scalar | none (scalar broadcast in later binaries) | |
| `PerCompartment`, or `Array([n])` with `n == N` | `Gather` by `gather_idx` | |
| `PerEdge(g)` with `n_edges(g) == E` | none (used as is; break N7: summer4 gathers by compartment if `E == N`) | |
| `Array([n])` with `n == E` | none | |
| anything else | | `Rate last axis {n} matches neither pmap.size {N} nor n_edges {E}.{hint}` (hint as `:617-623`) |

### 4.4 Lowering to tapes: hoisting is the stage split

Two tapes come out of one lowering walk over the roots in summer4's evaluation order:

- **Run tape** (stage Run): inputs the flat parameter vector `p`; outputs the hoisted vector `H`
  and `y0`.
- **Step tape** (stage Step): inputs `t`, `y`, `H`; outputs `dy` (and, for the save tape, the
  save values, §4.8).

`H` = the run-stage nodes on the **frontier**: run-stage operands of any step-stage instruction,
run-stage flow roots, and run-stage `Interp` knot stacks (one `H` entry per stack). `Const` and
`ArrayConst` are never in `H`; they are constant slots of whichever tape uses them. This equals
summer4's hoisting (`stages.py:121-185`): the same values are computed once per run, with the same
operations; parameter leaves that summer4 reads per step are copied into `H` (`CopyParam`). With
`hoist=False` summer4 recomputes per step; results are identical, so the option is not ported.

Walk order (step tape), per flow in topo order (`compiled.py:1095-1183`):
1. rate → align → `Binary(Mul, rate, scale)` unless all scales are 1.0 **and** the flow is not a
   pairing (summer4 always multiplies; multiplying by 1.0 is exact, so skipping is safe).
2. adjustments in canonical order: lower `value` (or transform args), align, then
   `Overwrite` → `new = value`; `Multiply` → `new = Binary(Mul, prev, value)`; `Transform` →
   `new = Call(f, [prev, args…])`; then `prev = mask ? MaskSelect(mask, new, prev) : new`.
3. weight: static weight constant slot, or `DynSplit` (§5.10) on the evaluated proportions (each
   must be Scalar: else `Flow 'f': split['p']['t'] must evaluate to a scalar (per batch), got shape
   (..).`, `compiled.py:744-750`).
4. `FlowMass` (§5.11): `mass = (absolute ? rate : rate · y[src]) · weight`.
5. After all flows: `Zero(dy)`, then for each flow in topo order: transition → `ScatterAdd(dy,
   src, −mass)`, `ScatterAdd(dy, dest, +mass)`; exit → `−mass` at src; entry → `+mass` at dest
   (the concatenation order of `_fuse_scatter_add`, `compiled.py:778-796`).

Expression lowering is post-order over `children()` (left to right). Node → instructions:

| Node | Lowering |
|---|---|
| `Const` | constant slot (len 1) |
| `ArrayConst` | constant slot (row-major) |
| `Param` | run tape: `CopyParam(offset,len)`; reaching step: via `H` |
| `Time` / `State` | input slots |
| `FlowRef{Identity}` | the producer's mass slot |
| `FlowRef{Sum}` | `Sum(mass)` |
| `FlowRef{SumBy(p)}` | `SegmentSum(mass, ids = codes_p[producer gather_idx[e]] or -1, K)` (`compiled.py:191-219`) |
| `Reduce{None, None}` | `Sum(y)` |
| `Reduce{None, Some(s)}` | `GatherSum(y, select(s))` — **True rows only** |
| `Reduce{Some(p), w}` | `SegmentSum(y, ids, K)`, `ids[c] = codes_p[c]` if present and (`w` is None or `kleene(w)[c] != False`) else `-1` — **keeps True and Unknown** (`PropertyData.keep`, `propertydata.py:145`); break N5 |
| `Unary`/`Binary` | `Unary`/`Binary` (scalar operands broadcast) |
| `Interp` | knots: `Stack(bps)`, `Stack(values)` (in `H` if run stage); then `Interp` |
| `TableInterp` | `TableInterp` (times and values constant) |
| `Lookup` | `Lookup` |
| `GaussianPulse` | `Binary`s: `z = (x−c)/w`, `q = z·z`, `e = exp(−0.5·q)`, `f = h·e` (`compiled.py:470-475`) |
| `Capture{name, inner}` | inner's slot, registered as capture `name` |
| `Foi` | §5.12 sequence |
| `Call` | `Call(f, args)` (record: one slot per field) |
| `Field` | that field's slot |
| `Where` [D3] | `CmpMask`/`MaskAnd`/`MaskOr`/`MaskNot`, then `Where` |

### 4.5 CSE

During lowering each instruction is interned by key `(opcode, operand slot ids, immediates by
bits, index/mask/table pool ids)`: an equal key returns the existing out slot. Constant slots are
interned by value bits. Nodes are pure, so this is safe; it subsumes summer4's per-call memo by
`id(node)` (`compiled.py:300-318`).

### 4.6 Memory plan (`tape/plan.rs`)

```rust
pub struct Slot { pub off: u32, pub len: u32 }
pub struct Layout { pub len: usize, pub inputs: Vec<(InputKind, Slot)>, pub consts: Vec<(Slot, Box<[f64]>)> }
```
- Step workspace: `[t: 1][y: N][H: n_h][consts][instruction outputs in emission order]`.
- Run workspace: `[p: P][consts][instruction outputs]`; outputs `h_slots: Vec<Slot>` (copied to
  `H` in order) and `y0: Slot`.
- No slot reuse: the reverse sweep needs every forward value (recompute-then-reverse per call,
  research B §3.2). tb_scale ≈ 300 instructions × ≤ 790 → < 2 MB.
- Every instruction output is written once (SSA), except the `dy` slot (`Zero`, then
  `ScatterAdd`s). Index arrays (`Box<[u32]>` / `Box<[i32]>`), masks (`Box<[bool]>`) and tables
  live in pools on the tape, referenced by id.

### 4.7 Run tape contents

Frontier values for `H`, then `InitY0` (§5.13) when an initial population exists. Without one,
`Prepared::new(params, Some(y0))` takes `y0` from the caller and `y0_bar` is returned to the
caller instead of being propagated.

### 4.8 Saves: the save tape

`SavePlan { requests: IndexMap<Arc<str>, Quantity>, ts: Option<Arc<[f64]>> }`; empty requests =
EVERYTHING (`compiled.py:1273-1287`): `compartments`, then each flow in topo order
(`FlowMass(flow)`), then each capture in capture-metadata order. `SavedExpr` with `over: None`
infers `over` from its kind.

The **save tape** = the step tape's instructions (shared prefix, same workspace layout) plus a
suffix computing each request into a contiguous save vector `s(t, y)` with layout
`SaveLayout { per request: (name, Slot-in-s, dims) }`:

| Quantity | Suffix |
|---|---|
| `Compartments{w, g}` | `Gather(y, select(w))` (or `y`), then `SegmentSum` by `group_ids([g])` of the taken map (`eval.py:156-170`) |
| `FlowMass{flows, w, g}` | per flow: `Gather(mass, edge_map.select(w))`; `g = (p, side)`: `SegmentSum` by `edge_map.group_ids([p], side)` restricted to the kept edges; flows summed left to right with `Binary(Add)`; different selected dims → `FlowMass flows 'a' and 'b' do not share selected dims after where/group_by.` |
| `GroupedOutput(name)` | the capture slot; unknown → `GroupedOutput 'x' not captured. Known: a, b.` |
| `SavedExpr{expr, over}` | lower `expr`; kind must be Scalar or `Grouped(over)` (messages `eval.py:113-131`) |

`dy` is not a save input. The save tape's forward re-runs the step prefix at the interpolated
state, so a saved flow mass is the instantaneous rate at `y(t)` (`diffrax_backend.py:102-123`).

---

## 5. Tape instructions: forward and VJP

### 5.0 Interpreter contract (`tape/forward.rs`, `tape/reverse.rs`)

```rust
pub struct Tape { pub instrs: Box<[Instr]>, pub layout: Layout, pub pools: Pools }
impl Tape {
    pub fn new_ws<S: Scalar>(&self) -> Vec<S>;                  // consts filled, rest 0
    pub fn forward<S: Scalar>(&self, ws: &mut [S]);             // inputs already written by caller
    pub fn reverse(&self, ws: &[f64], adj: &mut [f64]);         // adj seeded at outputs; accumulates (+=) into
}                                                               // every operand slot, inputs included
```
`forward` and `reverse` never allocate. `reverse` walks instructions backwards; for each it reads
`adj[out]` (`v`) and adds to operand adjoints. Constant-slot adjoints are written but ignored.
Notation below: `v = adj[out]`, `x̄ += …` means `adj[x] += …`. Broadcast scalar operands
(`len 1`) accumulate the sum over elements.

### 5.1 Elementwise

| Instr | Forward | VJP |
|---|---|---|
| `Unary{op,x,out}` | `out[i] = f(x[i])` via `kernels` | `x̄[i] += v[i]·∂f(x[i])` |
| `Binary{op,a,b,out}` | `out[i] = f(a[i∨0], b[i∨0])` | `ā += v·∂a f`, `b̄ += v·∂b f` |
| `CmpMask{op,a,b,out}` [D3] | `out[i] = cst(1 or 0)` | none |
| `MaskAnd/Or/Not` [D3] | `min/max/1−` of mask values | none |
| `Where{c,a,b,out}` [D3] | `c.re()!=0 ? a : b` | `ā += c?v:0`, `b̄ += c?0:v` |
| `Call{f,args,outs}` (elementwise) | `f.eval` per element | `f.vjp` (§2.8) |
| `Call{f,args,outs}` (array) | `f.eval` | `f.vjp` |
| `CopyParam{off,len,out}` / `Copy` | copy | `p̄ += v` |
| `Stack{xs,out}` | `out = concat(xs)` | split `v` back |

### 5.2 Index operations

| Instr | Forward | VJP |
|---|---|---|
| `Gather{x, idx, out}` | `out[k] = x[idx[k]]` | `x̄[idx[k]] += v[k]` |
| `GatherSum{x, idx, out}` | `out = Σ_k x[idx[k]]` (k ascending) | `x̄[idx[k]] += v` |
| `Sum{x,out}` | `Σ_i x[i]` ascending | `x̄[i] += v` |
| `Mean{x,out}` | `Σ x / len` | `x̄[i] += v / len` |
| `SegmentSum{x, ids, n, out}` | `out[g] = Σ_{k: ids[k]=g} x[k]` (k ascending; `-1` skipped) | `x̄[k] += v[ids[k]]` if `ids[k] ≥ 0` |
| `ScatterAdd{dy, vals, idx, neg}` | `dy[idx[k]] += ±vals[k]` (k ascending) | `vals̄[k] += ±adj[dy][idx[k]]` |
| `Zero{out}` | `out = 0` | none (adjoint stops) |
| `PairGather{m, k, dc, sc, out}` | `out[e] = m[dc[e]·k + sc[e]]` | `m̄[dc[e]·k+sc[e]] += v[e]` |
| `MaskSelect{mask, new, prev, out}` | `mask[e] ? new : prev` (scalar operands broadcast) | `new̄ += mask?v:0`, `prev̄ += mask?0:v` |
| `MaskedScale{mask, x, s, out}` | `mask[c] ? x[c]·s : x[c]` | `x̄[c] += mask? v·s : v`; `s̄ += Σ_{mask} v·x[c]` |

### 5.3 Interp, linear (`jnp.interp`, used by `compiled.py:259-266`)

Breakpoints `xp[0..n]`, values `fp[n×K]`, scalar `x`, per column `k`:
```
if n == 1: f = fp[0]
else: i = clamp(searchsorted_right(xp, x), 1, n-1)            // count of xp[j] <= x
      dx = xp[i]-xp[i-1]; δ = x-xp[i-1]; d = fp[i]-fp[i-1]
      dx0 = |dx| <= 2^-104                                       // np.spacing(np.finfo(f64).eps)
      f = dx0 ? fp[i-1] : fp[i-1] + (δ/dx)·d
      if x < xp[0]: f = fp[0];  if x > xp[n-1]: f = fp[n-1]
```
VJP: `x < xp[0]` → `fp̄[0] += v`; `x > xp[n-1]` → `fp̄[n-1] += v`; `dx0` → `fp̄[i-1] += v`; else
with `r = δ/dx`: `fp̄[i-1] += v(1−r)`, `fp̄[i] += v·r`, `x̄ += v·d/dx`, `xp̄[i-1] += v·d(r−1)/dx`,
`xp̄[i] += −v·d·r/dx`. (`x̄` sums over columns.) To verify against the pinned jax source.

### 5.4 Interp, step (`compiled.py:267-269`)

`j = searchsorted_right(xp, x) ∈ 0..=n`; `f = fp[j]` (`fp` has n+1 rows). VJP: `fp̄[j] += v`.

### 5.5 Interp, sigmoidal (`compiled.py:270-281`, `:222-236`)

```
g(u) = 1/(1 + exp(s·(0.5 − u)));  off = 1/(1 + exp(s·0.5));  sc = 1/(1 − off·2)
idx = clamp(searchsorted_right(xp,x) − 1, 0, n−2); x0,x1 = xp[idx],xp[idx+1]; y0,y1 = fp[idx],fp[idx+1]
rel = (x − x0)/(x1 − x0);  b = (g(rel) − off)·sc;  inner = y0 + b·(y1 − y0)
f = x <= xp[0] ? fp[0] : (x >= xp[n−1] ? fp[n−1] : inner)
```
VJP (interior): `y0̄ += v(1−b)`, `y1̄ += v·b`; `gb = v·(y1−y0)·sc·s·g(1−g)` (`g = g(rel)`);
`x̄ += gb/(x1−x0)`, `xp̄[idx] += gb(rel−1)/(x1−x0)`, `xp̄[idx+1] += −gb·rel/(x1−x0)`. Ends: to
`fp̄[0]` / `fp̄[n−1]`.

### 5.6 TableInterp, Lookup

- `TableInterp{kind, times (const), table (const T×K), x, out K}`: §5.3–5.5 per column with
  constant knots; VJP `x̄` only.
- `Lookup{table, rows, row_len, clamp, index, out}` (`compiled.py:462-468`): `i = trunc(index.re())`
  as integer (NaN → 0; to verify); `clamp`: `i = clamp(i, 0, rows−1)`; not clamp: `−rows ≤ i < 0` →
  `i + rows`, out of range → NaN row (JAX `take` fill mode; to verify). `out = table[i·row_len ..]`.
  VJP: `tablē[i·row_len + j] += v[j]`; none to `index`.

### 5.7 MatVec, RowNormalize

- `MatVec{m (K×K), x (K), out}`: `out[i] = Σ_j m[i,j]·x[j]` (j ascending). VJP: `m̄[i,j] += v[i]·x[j]`,
  `x̄[j] += Σ_i m[i,j]·v[i]`.
- `RowNormalize{m, out}`: `r_i = Σ_j m[i,j]`; `out[i,j] = m[i,j]/r_i` (`mixing.py:110-112`). VJP:
  `m̄[i,j] += v[i,j]/r_i − (Σ_k v[i,k]·m[i,k])/r_i²`.

### 5.8 Adjustment masks, scale

Covered by `MaskSelect` and `Binary(Mul)` with a constant scale slot.

### 5.9 Gaussian pulse

Lowered to elementwise instructions (§4.4); no dedicated VJP.

### 5.10 `DynSplit{static_w (const E), terms: [(table: Slot T_r, codes: i32[E])], group, n_groups, singleton, out}` (`compiled.py:728-771`)

```
term_r[e] = codes_r[e] >= 0 ? table_r[codes_r[e]] : 1;  factor[e] = term_0[e]·term_1[e]·… (left to right)
raw[e] = static[e]·factor[e];  tot[g] = Σ_{e∈g} raw[e] (e ascending);  pos[e] = tot[group[e]] > 0
out[e] = singleton[e] ? static[e] : (pos[e] ? raw[e]/tot[group[e]] : 0)
```
VJP: for `e` with `!singleton[e] && pos[e]`: `raw̄[e] += v[e]/tot_g`; `tot̄_g += −v[e]·raw[e]/tot_g²`.
Then `raw̄[e] += tot̄_{group[e]}` for every `e` in a group with `tot > 0` and not singleton;
`factor̄ = raw̄·static`; `term̄_r[e] = factor̄[e]·Π_{q≠r} term_q[e]` (prefix/suffix products, no
division); `tablē_r[codes_r[e]] += term̄_r[e]` where `codes_r[e] ≥ 0`. Zero elsewhere (double-where).

### 5.11 `FlowMass{rate (E or 1), src: Option<IdxId>, weight (E or const), out}` (`compiled.py:1144-1180`)

`c[e] = src.map_or(rate[e], |s| rate[e]·y[s[e]])`; `out[e] = c[e]·weight[e]` (that order).
VJP: `ḡ = v[e]·weight[e]`; `ratē[e] += src ? ḡ·y[s[e]] : ḡ`; `ȳ[s[e]] += ḡ·rate[e]`;
`weight̄[e] += v[e]·c[e]` (only if weight is not constant).

### 5.12 Force of infection (lowering sequence; `infection.py:422-507`)

Host data: `mask_k = pmap.mask(sel_k)` (a selector matching nothing → `infectiousness selector
{sel!r} matches no compartment on this map.`), `keep_inf[c] = kleene(infectious)[c] != False`,
`keep_den[c]` likewise (all true without a denominator), `gid[c]` = codes of `group_by` (or 0 for
the whole population), counts for `Mean`.

```
cw = ConstOnes(N); for k (declaration order; break N11): cw = MaskedScale(mask_k, cw, value_k)
wy = Binary(Mul, y, cw)                           (skip both if no infectiousness)
I  = SegmentSum(wy, ids = keep_inf ? gid : -1, K)  (K = 1 whole population)
nc = denominator ? MaskSelect(!keep_den, 0, y) : y     // keep = where(~sel, 0, y)
Nn = SegmentSum(nc, ids = gid or -1 where NA, K)
normalise (only with weights and a mode):
  Population: tot = Sum(nc); mw = Sum(cw·nc) / max(tot, 1e-12); I = I / mw
  Mean, whole: I = I / Mean(cw);   Mean, grouped: eff = cnt>0 ? SegmentSum(cw)/max(cnt,1) : 1; I = I / Mean(eff)
shed = Frequency: I/Nn | Density: I | Generalised: I / Nn^exponent | Custom(f): Call(f, [I, Nn])
mixing: M = Static const | Expr slot (RowNormalize if Rows); shed = MatVec(M, shed)
res = Binary(Mul, shed, contact)                  // shedding * contact (infection.py:493)
whole population: result = res[0] (Scalar); else Grouped(group_by). Capture(name) = result.
```
VJP = the reverse of these primitives; no FOI-specific rule. Each primitive matches the jnp
call it replaces; the composite is the same arithmetic in the same order except the infectiousness
product order (N11).

### 5.13 `InitY0` (run tape; `initial.py:240-285`, kernel in `tape/init_kernel.rs`)

Host plan (ported from `InitPlan.from_population`, `initial.py:107-205`, messages exact):
`member[E_b][N]`, `free[E_b][m]`, per property `carries`, `codes`, `K`; split plans
`{prop, rows (ascending, minus rows of later splits on the same property), by_codes, by_K, K,
weights}`. Operands: base value slots `b_e`, weight-table slots per split.

```
table: Map → raw = stack in TRAIT-CODE order (N4), REMAINDER entry = 1 − (Σ others); Expr → raw (shape by_K…×K)
       t = raw / Σ_last-axis raw
s_P[r] = carries_P[r] ? 1/K_P : 1;  for each split on P in declaration order: s_P[rows[j]] = t[by_codes[j]…, codes_P[rows[j]]]
W[e,r] = (Π_{P ascending, free[e,P]} s_P[r]) · member[e,r]
den_e = Σ_r W[e,r];  safe_e = den_e == 0 ? 1 : den_e
y0[r] = Σ_e (b_e · W[e,r]) / safe_e            (e ascending)
```
VJP: `b̄_e += Σ_r ȳ[r]·W[e,r]/safe_e`; `W̄[e,r] = ȳ[r]·b_e/safe_e − (den_e≠0 ? Σ_r' ȳ[r']·b_e·W[e,r']/safe_e² : 0)`;
`s̄_P[r] += Σ_{e: free[e,P], member[e,r]} W̄[e,r]·Π_{Q≠P, free[e,Q]} s_Q[r]`; `t̄[…] += s̄_P[row]` for
the governed rows; `raw̄ = t̄/S − (Σ_k t̄_k·raw_k)/S²` per last-axis row; REMAINDER:
`raw̄[other] −= raw̄[rem]`; Expr weights receive `raw̄`. Tested against a `Dual64` forward.
Validation of an expression table's shape happens at compile time from its kind
(`initial.py:480-492` messages).

---

## 6. `CompiledModel`, `Prepared` and the gradient path

### 6.1 Types

```rust
pub struct CompiledModel { pmap: Arc<PropertyMap>, params: ParamLayout, order: Vec<Arc<str>>,
    flows: Vec<FlowEdges>, run: Tape, step: Tape, save: Option<SaveTape>, captures: IndexMap<Arc<str>, Kind>,
    n_h: usize, h_slots: Vec<Slot> }
impl CompiledModel {
    pub fn params(&self) -> &ParamLayout;      pub fn order(&self) -> &[Arc<str>];
    pub fn edges(&self, flow: &str) -> Result<&EdgeMap, ModelError>;       // Unknown flow 'x'. Known: [...]
    pub fn prepare(&self, p: &[f64]) -> Result<Prepared<'_>, ModelError>;  // runs the run tape
    pub fn prepare_with_y0(&self, p: &[f64], y0: &[f64]) -> Result<Prepared<'_>, ModelError>;
    pub fn check_reciprocity(&self, p: &[f64], y: &[f64]) -> Result<(), ModelError>;
    pub fn run_forward<S: Scalar>(&self, p: &[S], h: &mut [S], y0: &mut [S]);              // generic, for duals
    pub fn step_forward<S: Scalar>(&self, ws: &mut [S], t: S, y: &[S], h: &[S], dy: &mut [S]);
}
pub struct Prepared<'m> { model: &'m CompiledModel, p: Vec<f64>, h: Vec<f64>, y0: Vec<f64>, run_ws: Vec<f64> }
pub struct StepWs { vals: Vec<f64>, adj: Vec<f64> }
```

### 6.2 `OdeSystem` / `OdeVjp` for `Prepared`

- `dim() = N`; `workspace()` = `StepWs` with consts and the `H` region filled from `self.h`.
- `rhs(ws, t, y, dy)`: write `t`, `y`; `forward`; copy the `dy` slot.
- `n_params() = n_h`. The `p_bar` of `rhs_vjp` is the cotangent of **`H`**, not of `p`.
- `rhs_vjp(ws, t, y, v, y_bar, p_bar)`: forward at `(t, y)` (recompute); zero `adj`; `adj[dy] = v`;
  `reverse`; `y_bar += adj[Y]`; `p_bar += adj[H]`. **Both accumulate** (settled by the
  orchestrator, 2026-12-03, to match lane 1a's `OdeVjp` contract: "y_bar += (df/dy)^T v,
  p_bar += (df/dp)^T v").
- Saves are **not** a solver hook (settled, 2026-12-03). The solve crate returns states at the save
  times (dense interpolation) and its `adjoint` takes cotangents of those states (`ys_bar`). The
  model applies its save tape outside the solver: `save(ws, t, y, s)` per save time, and
  `save_vjp(ws, t, y, s_bar, y_bar, h_bar)` (both cotangents accumulate) turns output cotangents
  into `ys_bar` for the solve adjoint plus a direct contribution to `H̄`. This is valid because a
  save depends only on `(t, y(t), H)`.

### 6.3 Cotangent flow end to end

```
p ──run tape──▶ (H, y0) ──solve (step tape × stages × accepted steps)──▶ y(t_j) ──save tape──▶ s_j ──post tape──▶ outputs ──▶ loss
p̄ = p̄_post + p̄_loss + run_vjp(p; H̄, ȳ0)
H̄ = Σ_stages rhs_vjp p_bar + Σ_j save_vjp h_bar          (the solve adjoint accumulates both)
ȳ0 = the adjoint's state cotangent at t0
```
`Prepared::run_vjp(h_bar, y0_bar) -> Vec<f64>`: zero the run adjoint, seed `adj[h_slots[i]] +=
h_bar[i]` and `adj[y0] += y0_bar`, `reverse`, return `adj[p region]`. With `prepare_with_y0`,
`y0_bar` is returned to the caller instead. The post tape and likelihood (Phase 3) read `p`
directly and add their own `p̄`.

### 6.4 Errors (`error.rs`)

`ModelError` (thiserror) wraps `TaxonomyError` and `ExprError` and adds the variants named in §3–§5,
each with `py_exc()` and the exact summer4 message cited at its rule. Messages that embed a node
repr (overlapping Overwrite, dead `where=`) are tested by prefix up to the repr.

---

## 7. `summer4-outputs` outline (post tape only; full spec in Phase 3)

Post nodes [D1]: `Saved(Quantity)`, `OutputRef(name)`, `PostOp{op, arg}`, plus `Unary`/`Binary`
over outputs and run-stage subtrees (evaluated once from `p`). `PostOpKind`, with the planned
names (plan step 38) and today's semantics (`results/output.py`):
`Select(sel)` (gather, `:450`), `SumBy(props, side)` (segment sum, `:475`), `Total` (sum last
axis), `Rolling{window, how, center, min_periods}` (`:669-696`: cumsum difference over host
`[lo,hi)`, NaN below `min_periods`), `CumSum{i0,i1}` (`:711`), `CumulativeIntegral{i0,i1}`
(trapezoid, `:738`), `Midpoint` (`:776`), `IntegrateIntervals{trapezoid|simpson}` (`:792`),
`Integrate{…}` (`:833`), `AtTimes(ts)` (lerp weights from `TimeAxis.weights_for`,
`time.py:318-358`), `At(t)`.

Post tape: arrays `(T, D)` row-major over a post workspace `[p | consts | saves | slots]`, one
forward per solve. Every post op is linear in its array argument, so its VJP is its transpose:
gathers ↔ scatter-adds, segment sums ↔ gathers, cumsum ↔ reverse cumsum, `AtTimes` ↔
`x̄[i0] += w0·v, x̄[i1] += w1·v`, `Rolling` ↔ the transposed difference of cumsums (NaN windows
get zero), `Midpoint` ↔ `x̄[i] += v[i]/2 + v[i+1]/2` with `v[T] = 0`, plus `x̄[0] += v[0]/2`. Elementwise
ops reuse §2.3. `defer` over outputs → `Call` with an `ArrayFn` (§2.8). Output dims alignment
follows `Output._combine_outputs` (`output.py:342-362`).

---

## 8. New break candidates (for the maintainers)

| # | summer4 behaviour | Rust behaviour | Recommendation |
|---|---|---|---|
| N3 | Entry-flow weight grouping is syntactic: only `FlowRef.sum_by`, grouped `Reduce`, `Capture`, `BinOp`, FOI (`actualize.py:331`) | B18 proposed kind-based inference, which would **change numbers** for `TableInterp`, `Unary`, `Interp`, `Lookup`-wrapped grouped rates on entry flows | Keep summer4's rule for now (this spec); revisit B18 together with summer4 |
| N4 | Init `Split` mapping weights are stacked in mapping-key order but indexed by trait code (`initial.py:449-463` vs `:263`) — wrong if keys are not in trait order | Stack in trait-code order | Adopt; report upstream as a bug |
| N5 | `Reduce(where)` scalar keeps True rows; `Reduce(p, where)`, FOI `infectious`/`denominator` keep True **and Unknown** rows | Ported as is (parity) | Report upstream; decide later whether to unify |
| N6 | Array parameter shapes known at trace time | Declared at compile (`CompileOptions::param_shapes`; Python infers them from an example params dict) | Adopt (extends B1) |
| N7 | A per-edge `FlowRef` value is gathered by compartment when `n_edges == pmap.size` | Used per edge | Adopt (concrete case of B5) |
| N8 | Duplicate capture names: last write wins silently | Error | Adopt |
| N9 | NumPy broadcasting of any shapes | Only equal lengths or scalars | Adopt; widen on demand |
| N10 | `MixingMatrix(check_reciprocal=True)` raises inside the solve via `jax.debug.callback` | Host method `check_reciprocity` | Adopt (no-Python rule) |
| N11 | FOI infectiousness pairs multiply in digest-sorted order | Declaration order (rounding-level difference) | Adopt |
| N12 | `Item`/`Params()`/`field_refs(defer(f)(Params()…))` | Record-valued registry `Call` + `Field` | Adopt (no-Python rule) |
| N13 | `Transform(fn)` any Python callable on per-edge arrays | Elementwise registry function of `(prev, *args)` | Adopt |
| N14 | FOI `kind=callable` on `GroupedRate`s | Elementwise registry fn of `(I_g, N_g)` | Adopt |
| N15 | No `hoist=` / `fuse_*` compile flags needed | Flags not ported; results agree to rounding | Adopt |
| N16 | Extra parameters are ignored | Ignored by default; strict mode optional | Decide (Q6) |
| [D3] | Comparisons refused in rates (`DENY_OPS`) | `Cond<S>` + `where_` (no `eq`/`ne`), plus `smooth_where` | Proposal; see §2.7 |

## 9. Open questions

1. ~~`rhs_vjp`/`save_vjp` accumulation contract~~ settled: both cotangents accumulate (§6.2).
2. ~~The solve crate's save hook~~ settled: no hook; saves are applied outside the solver (§6.2).
3. Exporter names (lane 1b), proposed: per flow `flows/<name>/{src_idx,dest_idx,weight,scale,adjust_mask_<k>,pair_src_codes,pair_dest_codes,dyn_codes,dyn_group,dyn_singleton}`, `meta.order`, `hoisted/<k>` with `meta.hoist_nodes`, `y0`, `vf/{t,y,dy}`, `vf/flow/<name>`; node table format for the loader.
4. Verify against the pinned jax: `jnp.interp` ε test (§5.3), `take` fill mode and NaN→int cast (§5.6), `pow` and `max` JVP special cases (§2.3).
5. `Dual64` only (one tangent) in the MVP, or `DualVec64<N>` for Jacobian columns?
6. Extra-parameter policy (N16).
7. How Python users ship their own registry functions: built-ins only in the MVP wheel, or a
   documented "extension crate" template that links `summer4-py` and adds `register_fn!` entries?
8. Should `smooth_where` also be offered as a `Cond`-level smoothing (`cond.smooth(width)`)?

---

## 10. Phasing: implementation cards

At most two cards build at once (devq has two slots). Every card: the worker runs only its crate's
filtered tests plus `pixi run quick`; parity tests skip when `parity/refs` is absent.

| Card | Scope (files) | Depends on | Parallel with | Acceptance |
|---|---|---|---|---|
| **E1 expr core** | `summer4-expr`: `node stage expr ops kernels scalar kind param error foi post` | taxonomy | (taxonomy lane) | §10.1 tests X1–X6 |
| **E2 registry + Cond** | `summer4-expr`: `registry.rs`, `cond.rs` | E1 | M1 or T1 | X7–X9 |
| **M1 actualize** | `summer4-model`: `flow split adjust join actualize topo model error` | E1 | T1 | port tests §10.1 M1; **L0** for P1, P2, P3, P5, P6, P7 (edge arrays, weights, scales, masks, pair codes, dynamic split, order) |
| **T1 tape core** | `summer4-model/src/tape/*` (all instructions incl. `InitY0`, `DynSplit`) | E1 | M1, E2 | per-instruction tests X10–X12 |
| **M2 lowering + system** | `lower.rs compiled.rs prepared.rs` (no FOI, no init) | M1, T1 | M3 | **L1–L2** for P1, P3, P5 (`y0` from the export); `rhs_vjp` dot test |
| **M3 initial population** | `init.rs` (host plan) | M1, T1 | M2 | **L1** `y0` for P1, P2, P5, P6, P7; `test_initial_population.py` ports |
| **M4 epi + time** | `lower_epi.rs` (FOI, mixing, Interp/TableInterp/Lookup lowering) | M2 | E2 | **L1–L2** for P2, P6, P7; `test_epi_foi.py`, `test_epi_generalised.py`, `test_table_interp.py`, `test_time_varying.py` ports |
| **M5 saves + solve** | `save.rs`, solve adapter | M2, M4, solve lane | — | **L3** (Euler and Tsit5/PID, step counts) and **L4 raw saves** for P1, P2, P3, P5, P6 |
| **M6 gradients** | `Prepared::run_vjp`, end-to-end gradient of saves | M5, solve adjoint | O1 | P1 y0-gradient vs closed form; L5-style gradient of a sum of saves vs `jax.grad` export for P2, P6; dual-number oracle |
| **O1 outputs** | `summer4-outputs` (separate Phase 3 spec) | M5 | M6 | **L4** named outputs P5, P6; **L5** P7 with likelihoods |
| **L1 loader** | `summer4-parity`: meta.json node table → `Node`, declarations → `FlowModel` | E1, exporter | M1/T1 | loads all six cases |

Dependency order: E1 → (M1 ∥ T1) → (E2, L1) → (M2 ∥ M3) → M4 → M5 → (M6 ∥ O1).

### 10.1 Test list (referenced by the cards)

Ports keep summer4's test names (`tests/…`):

- **X1–X6 (E1)**: stage joins (a compile-fail doctest that `time()` cannot be an `Expr<Run>`;
  `Expr::from_node` rejects a step node as Run); operator structure (`2.0*x` is
  `Binary(Mul, Const, x)`); kernels vs a table of values and JAX JVP edge cases (pow at 0, max
  ties, NaN propagation); `Scalar` f64 vs `Dual64` agreement and FD (central, h = 1e-6, rtol 1e-7)
  for every op; kind inference table §2.5 row by row incl. each error; `ParamLayout` sort order,
  `MissingParam` message. Ports: `test_rate_math.py::test_clip_is_maximum_minimum`,
  `test_mismatched_grouped_rate_still_raises`, `test_grouped_rates.py::test_mismatched_groupings_raise_naming_both`,
  `test_time_varying.py::test_all_const_breakpoints_must_increase`, `test_table_interp.py::test_table_columns_must_match_traits`.
- **X7–X9 (E2)**: register/get/duplicate/unknown messages; elementwise fn VJP vs FD; array fn
  default VJP vs hand VJP; `inventory` registration visible; `Cond`: no `Add` impl (compile-fail
  doctest), `where_` VJP routes to the taken branch, `smooth_where` equals `sigmoidal`.
- **X10–X12 (T1)**: for every instruction: forward on a hand case; `reverse` vs FD and vs
  `Dual64` forward; dot-product test `⟨J u, w⟩ = ⟨u, Jᵀ w⟩` (rtol 1e-12) on random inputs;
  `forward::<f64>` and `forward::<Dual64>` primal equality (bitwise); zero allocations after
  `new_ws` (counting allocator in the test).
- **M1**: `test_flows.py` join tests (`test_identity_join_*`, `test_ageing_chain_has_no_top_band_edge`,
  `test_from_breakpoints_*`, `test_ageing_chain_pair_rates_are_edge_scales`,
  `test_sparse_matrix_emits_nonzero_location_edges`, `test_ragged_dest_defaults_to_equal_split`,
  `test_explicit_split_ratios`, `test_split_product_and_renorm_with_two_dest_properties`,
  `test_split_rejects_*`, `test_unmatched_free_key_raises`, `test_four_free_properties_match_brute_force`,
  `test_flow_ref_cycle_raises`, `test_strict_pairing_cartesian_age_raises`);
  `test_adjust_precedence.py` (all 12); `test_param_split.py::test_missing_trait_still_raises`,
  `test_unknown_param_is_reported` (structure part); `test_property_hashable.py::test_property_and_its_name_in_one_split_raise`.
- **M2**: `test_flows.py::test_transition_mass_conservation`, `test_field_ref_and_flow_ref_vector_field`,
  `test_sum_over_location_replacement_births`, `test_adjust_*` value tests;
  `test_fuse_compartment_updates.py::test_fuse_compartment_updates_matches_per_flow_dy` (vs a
  per-flow reference); `test_param_split.py` value tests; `test_hoisting.py::test_hoist_equivalence`
  (as: frontier `H` equals evaluating the run nodes per step); `test_rate_math.py::test_grouped_pow_and_maximum`;
  `rhs_vjp` vs FD and dot test on P3 and P5.
- **M3**: all of `test_initial_population.py` except the jaxpr/jit tests (`test_under_jit`,
  `test_jaxpr_size_independent_of_n`).
- **M4**: as in the card row, minus jit/jaxpr/digest tests.

Parity tolerances are D5's: L0 exact (floats rtol 1e-15), L1 rtol 1e-14, L2 rtol 1e-12, L3–L4
rtol 1e-6 / atol 1e-9·scale with matching step counts expected, L5 gradient rtol 1e-5.
