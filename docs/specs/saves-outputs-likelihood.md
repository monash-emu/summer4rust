# Spec: saves, gradients, outputs and likelihoods (cards M5, M6, O1–O4)

> **Acceptance changed (2026-12-03):** decision 0005 replaces exact parity. Wherever this spec
> gives an L1–L5 tolerance or asserts step counts or bitwise equality against JAX, read it as the
> 0005 measure: accuracy against the high-accuracy reference (no worse than summer4), agreement
> within `10·(atol + rtol·|y|)`, gradient correctness, and the inference check. Exact comparisons
> become informational reports. Where JAX is less accurate (e.g. `betaln` for b ≥ 8), implement
> the accurate method and record the deviation.

Status: implementation spec, 2026-12-03 (phase 3). Source of truth for semantics: summer4 v0.3.0a6
(D8); `file:line` references are paths in summer4 (`src/summer4/...`), numpyro 0.18 and JAX 0.6
(summer4's `jax06` pins). Extends [expr-model-tape.md](expr-model-tape.md) (§4.8 saves, §6 the
gradient path, §7 the outputs outline, §10 cards M5, M6, O1) and replaces its §7.

Decisions in force: D1 (0001), D2 (0002), no Python in models (0003), conditions (0004), D5
tolerances, D6 (numpyro through `custom_vjp` + `pure_callback`, assumed accepted), D7 (Euler and
Tsit5 only), D12 (own `Output` type with optional axis-kind typestate), D13 (Polars and Arrow only
at the edges). New break candidates are N17–N27 (§12).

Notation: `T` save times of an output, `D` its strata width, `N` compartments, `P` flat
parameters, `θ` the free parameters of a calibration. "Exactly" means the same operations in the
same order as summer4, so f64 results agree to rounding.

---

## 1. Crates and files

| Crate / file | Card | Contents |
|---|---|---|
| `crates/summer4-parity/` (new, `publish = false`) | P0 | `npz.rs`, `models.rs` (moved from `summer4-model/tests/common/{npz,parity_models}.rs`), `refs.rs` (case and run metadata from `meta.json`), `plans.rs` (the L3 save plans of §9.2) |
| `crates/summer4-model/src/save.rs` (new) | M5a | `SavePlan`, `SaveRequest`, `expand`, save-suffix lowering, `SaveLayout`, `SaveAxis`, `PlanOptions`, `SavedModel` |
| `crates/summer4-model/src/lower.rs` | M5a | `walk` takes optional save requests and closed roots; `lower_model` signature |
| `crates/summer4-model/src/compiled.rs`, `prepared.rs` | M5a, M6 | keep the `ActualizedModel`; `save`, `save_vjp`, `closed`, `run_vjp_full` |
| `crates/summer4-model/src/run.rs` (new) | M5b, M6 | `RunSpec`, `End`, `SolverChoice`, `SaveSchedule`, `RawResult`, `run`, `run_with_tape`, `RunTape`, `vjp` |
| `crates/summer4-expr/src/post.rs`, `expr.rs` | O3 | `PostOpKind` as §6.1; `Quantity` constructors; `Expr<Post>` post-op methods |
| `crates/summer4-outputs/` (new) | O1–O4 | below |
| `  src/axes.rs`, `output.rs`, `typed.rs` | O1 | `TimeAxis`, `AxisName`, `Labels`, `Strata`, `OutMeta`, `Output`, typed facade |
| `  src/kernels.rs`, `index.rs` | O1 | post-op forward and VJP kernels on slices; host-side index builders |
| `  src/special.rs`, `likelihood.rs` | O2 | `lgamma`, `digamma`, `betaln`, `algdiv`; `Likelihood`, `Scale`, `Aggregate`, log-prob and partials |
| `  src/outputset.rs`, `targets.rs`, `post_tape.rs`, `problem.rs` | O3, O4 | `OutputSet`, requests sugar, `Target`, `TargetSet`, the post tape, `Problem` |
| `  src/error.rs`, `lib.rs` | O1 (then extended) | `OutputError` with `py_exc()` |
| `tools/export_summer4.py`, `tools/export_special.py`, `tools/export_posterior.py` | X1 | new references (§9.3) |

Dependencies of `summer4-outputs`: `summer4-taxonomy`, `summer4-expr`, `summer4-model`,
`summer4-solve`, `thiserror`, `indexmap`, `smallvec`, `libm = "0.2"`, `num-dual = "0.16"`. No
`unsafe`. Optional features later: `arrow` (D13), `parallel` (rayon, used by `summer4-py`).

---

## 2. Card M5: save plans, the save tape and the solve adapter

### 2.1 Types (`save.rs`)

```rust
pub struct SaveRequest { pub what: Quantity, pub ts: Option<Arc<[f64]>> }
#[derive(Clone, Default)]
pub struct SavePlan { pub requests: IndexMap<Arc<str>, SaveRequest>, pub ts: Option<Arc<[f64]>> }
impl SavePlan {
    pub fn everything() -> Self;                      // empty requests (summer4 EVERYTHING)
    pub fn with(self, key: &str, what: Quantity) -> Self;                       // ts None
    pub fn with_ts(self, key: &str, what: Quantity, ts: &[f64]) -> Self;
    pub fn grid(self, ts: &[f64]) -> Self;            // plan-level ts
    pub fn flow_reads(&self) -> BTreeSet<Arc<str>>;   // plan.py:285
}
```

`Quantity` stays in `summer4-expr/src/post.rs`. O3 adds checked constructors there (M5 may add
them earlier if it needs them; then O3 does not):
`Quantity::flow_mass(names: &[&str], where_: Option<EdgeSelector>, group_by: Option<(Property,
Side)>) -> Result<Quantity, ExprError>` with summer4's messages (`plan.py:111-118`):
`FlowMass.flow must name at least one flow, got ().` and
`FlowMass.flow repeats a name: ('a', 'a').` (both `ValueError`).

`dense` and `solver_stats` of summer4's `SavePlan` are not ported: stats are always returned and
dense output is out of the MVP (N23).

### 2.2 `expand(model, plan) -> Result<SavePlan>` (`compiled.py:1238-1287`)

- Empty `requests`: `"compartments"` → `Compartments{None, None}`; then each flow in topological
  order, key = flow name, `FlowMass{[name], None, None}`; then each capture in capture-metadata
  order, key = capture name, `GroupedOutput(name)`. Inserted with `IndexMap::insert` (a repeated
  key keeps its first position and takes the later value, as a Python dict does). `ts` kept.
- Otherwise each `SavedExpr{expr, over: None}` gets `over = infer_over(expr)`:

  | Node | `infer_over` |
  |---|---|
  | `TableInterp{over, ..}` | `over` |
  | `Reduce{group_by: Some(p), ..}` | `p` |
  | `FlowRef{reduce: SumBy(p), ..}` | `p` |
  | `Foi(f)` with `f.group_by = Some(p)` | `p` |
  | `Binary`, `Unary`, `Capture`, `Call`, `Field`, `Lookup`, `Interp`, `HermiteInterp`, `Where` | first child (in `children()` order) whose answer is `Some` |
  | anything else | `None` |

### 2.3 Re-lowering with saves and closed roots: `CompiledModel::plan_saves`

```rust
pub struct PlanOptions {
    /// Run-stage expressions evaluated once per run and returned (post-tape parameters,
    /// likelihood scales). Deduplicated by structural equality, order kept.
    pub closed: Vec<NodeRef>,
    /// Array shapes for parameters the model itself does not use (break N6).
    pub param_shapes: BTreeMap<ParamPath, Vec<usize>>,
}
pub struct SavedModel { model: CompiledModel, plan: SavePlan /* expanded */, layout: SaveLayout,
                        closed: Vec<(Slot /* run ws */, Kind)> }
impl CompiledModel {
    pub fn plan_saves(&self, plan: &SavePlan, opts: &PlanOptions) -> Result<SavedModel, ModelError>;
}
```

- `CompiledModel` gains `am: ActualizedModel` and `opts: CompileOptions` (set by `compile`), and
  `save: Option<SaveTape>`. `plan_saves` expands `plan`, then calls
  `lower_model(&am, &layout, Some(&LowerExtras{ saves, closed }))`.
- **Parameter layout** of the result = `ParamLayout::new(model paths ∪ saved-expression paths ∪
  closed-root paths, shapes)` with `shapes = self.opts.param_shapes ∪ opts.param_shapes`. Offsets
  can differ from `self.params()`; callers bind by name (`ParamLayout::flatten`). Break N17.
- **Walk** (`lower.rs`): unchanged up to and including the `dy` block. Then, recording
  `n_step = step.tb.n_instrs()` first:
  1. each closed root, in order, is lowered with `self.lower(node)`; it must be stage `Run`, else
     `ModelError::ClosedNotRun` (message §2.9); its run-tape slot is recorded (`run_slot`), it is
     **not** hoisted;
  2. each save request, in plan order, is lowered by §2.4 into the step emitter (shared CSE and
     memo, so a save can reuse step slots).
  Both passes of `lower_model` include the extras, so `H` also holds run-stage operands of saves.
- **Tapes**: the step emitter's `finish()` gives the *save tape* (all instructions). The step tape
  is the same `Tape` with `instrs[..n_step]` (identical layout and pools, so one `StepWs` serves
  both). `SaveTape { tape: Tape, layout: SaveLayout }`.
- `RunLayout` gains `closed: Vec<Slot>`; `Prepared` gains `closed: Vec<f64>` (concatenated) and
  `fn closed(&self) -> &[f64]`.
- The base `CompiledModel` (no plan) is unchanged, so L1 hoisted-value parity keeps comparing it.

### 2.4 Save suffix lowering (`compiled.py:1483`, `results/eval.py:128-249`)

`SaveLayout { pub requests: IndexMap<Arc<str>, SaveSlot>, pub width: usize }` and
`SaveSlot { pub slot: Slot /* step ws */, pub width: usize, pub offset: usize /* in s */,
pub axis: SaveAxis }`. The save vector `s(t, y)` is the requests' slots concatenated in plan order.

```rust
pub enum SaveAxis {
    Scalar,                                             // dims ("time",)
    Compartments(Arc<PropertyMap>),                     // ("time","compartment"); the taken map
    Edges { flow: Arc<str>, rows: Option<Arc<[u32]>> }, // ("time","edge"); first flow's EdgeMap, kept rows
    Group(Arc<PropertyMap>),                            // ("time","group"); PropertyMap::from_property(p)
    Prop(Property),                                     // ("time", p.name()); from_property(p)
}
```

| Quantity | Instructions (step emitter) | `SaveAxis` | Errors |
|---|---|---|---|
| `Compartments{w, g}` | `idx = pmap.select(w)` if `w`; `x = Gather(y, idx)` or the `y` slot; if `g`: `SegmentSum(x, ids, K)` with `ids = pmap.group_ids([g]).ids` gathered at `idx` (−1 kept) | `Group(from_property(g))` if `g`, else `Compartments(pmap.take(idx) or pmap)` | selector errors from taxonomy |
| `FlowMass{flows, w, g}` | per flow `f` in order: `m = mass[f]`; if `w`: `idx_f = edges(f).select(w)`, `m = Gather(m, idx_f)`; if `g = (p, side)`: `m = SegmentSum(m, edges(f).group_ids([p], side).ids` at `idx_f`, `K)`; pieces summed left to right with `Binary(Add)` | `Group(from_property(p))` if `g`, else `Edges{flow: flows[0], rows: idx_0}` | unknown flow: `Flow 'x' not in SaveContext.flows.` (KeyError, `eval.py:60`). Ungrouped pieces whose selected `(src_idx, dest_idx)` row sequences differ, or grouped pieces of different width: `FlowMass flows 'a' and 'b' do not share selected dims after where/group_by.` (ValueError, `eval.py:89`) |
| `GroupedOutput(name)` | the capture slot | `Prop(p)` for kind `Grouped(p)`, else `Scalar` | `GroupedOutput 'x' not captured. Known: a, b.` (KeyError; names sorted, `(none)` if empty; `eval.py:158`) |
| `SavedExpr{expr, over}` | `lower(expr)`, then its step slot (`step_slot`: a run-stage value reads its `H` entry, a constant its constant slot) | `Scalar` or `Prop(over)` | stage `Post` → `ModelError::Expr(StageMismatch)`. Kind `Grouped(p)` with `over != Some(p)`: `A saved expression evaluated to values grouped by ['p'], but its over= is none. Pass SavedExpr(expr, over=p) (or check the expression).` (`none` or the `over` name; TypeError). `PerCompartment`, `PerEdge`, `Array` with more than one element: `A saved expression must give one value, or one per trait of a property; this one has shape (6,). Save per-compartment or per-edge values with Compartments or FlowMass.` (TypeError) |

`dy` is not a save input. Saves see the state from the solver's dense interpolant, so a saved flow
mass is the instantaneous rate at `y(t)` (`diffrax_backend.py:102-123`).

### 2.5 Evaluating saves (`prepared.rs`)

```rust
impl Prepared<'_> {
    /// Write t and y, run the whole save tape, copy every request slot into `s` (len = layout.width).
    pub fn save(&self, ws: &mut StepWs, t: f64, y: &[f64], s: &mut [f64]);
    /// Forward at (t, y), zero adj, `adj[slot_k] += s_bar[offset_k..]` for every request,
    /// reverse the whole save tape, then `y_bar += adj[y]`, `h_bar += adj[H]`. Both accumulate.
    pub fn save_vjp(&self, ws: &mut StepWs, t: f64, y: &[f64], s_bar: &[f64],
                    y_bar: &mut [f64], h_bar: &mut [f64]);
}
```
Seeding is `+=` because two requests can share a slot (`"compartments"` and
`"population_by_age"` in P5a are both the `y` slot). Panics (debug assertions) if the model has no
save tape. Neither allocates.

### 2.6 Run settings (`run.rs`; `solvers/base.py`, `solvers/resolve.py`)

```rust
pub enum End { T1(f64), Steps(usize) }
pub enum SolverChoice {
    /// summer4's default: Tsit5 + PID(rtol 1e-6, atol 1e-9); either tolerance may be overridden.
    Default { rtol: Option<f64>, atol: Option<f64> },
    /// summer4's own fixed-step Euler (no tolerances).
    Euler,
    /// A named diffrax solver (MVP: "tsit5" only, D7). No tolerances → ConstantStepSize;
    /// either tolerance → PID with the other defaulting to rtol 1e-3 / atol 1e-6 (resolve.py:139-145).
    Named { name: Arc<str>, rtol: Option<f64>, atol: Option<f64> },
}
pub struct RunSpec { pub t0: f64, pub end: End, pub dt: f64, pub solver: SolverChoice,
                     pub max_steps: Option<usize> }
```

| Input | Result / error (message, Python class) |
|---|---|
| `dt <= 0` with `T1` | `dt must be > 0, got {dt}.` (ValueError) |
| `steps = round_ties_even((t1 − t0)/dt) < 0` | `t1 must be >= t0.` (ValueError) — Python's `round` is round-half-even |
| `Named` name not in `euler, heun, tsit5, dopri5` | `Unknown solver 'x'. Known names: 'euler', 'heun', 'tsit5', 'dopri5'.` |
| `Named` `heun`/`dopri5` | `ModelError::SolverNotInMvp` `solver 'dopri5' is not available yet (D7); use 'tsit5' or 'euler'.` (ValueError) |
| `Euler` with tolerances (Python sugar only) | `rtol/atol apply to adaptive diffrax solvers, not euler.` |
| `Default` | `Method::Tsit5`, `StepControl::Pid(PidController::with_tolerances(rtol.unwrap_or(1e-6), atol.unwrap_or(1e-9)))` |
| `Euler` | `Method::Euler`, `StepControl::Constant` |
| `Named("tsit5")` | `Method::Tsit5`, `Constant` without tolerances, else `Pid(rtol.unwrap_or(1e-3), atol.unwrap_or(1e-6))` |

### 2.7 The save schedule (`results/groups.py:29-55`, `diffrax_backend.py:203-233`)

`SaveSchedule::new(plan: &SavePlan, spec: &RunSpec) -> Result<SaveSchedule>`:

1. `steps` as in §2.6 (`End::Steps(n)` → `n`). `end = t1` or `t0 + dt·steps`.
2. `default_ts = plan.ts`, else `t0 + dt·(k as f64)` for `k = 0..=steps` (one multiply, one add,
   as `base.py:91`).
3. Groups: requests bucketed by **bitwise-equal** `ts` arrays (`None` → `default_ts`), groups in
   order of first appearance; each group keeps its requested `ts`.
4. Validate each group's `ts`: all finite, non-decreasing, `>= t0`, else
   `ModelError::BadSaveTimes` (§2.9; break N18).
5. `t_end = max(end, max over groups of ts.last())`.
6. `unique` = every group's times, sorted, bitwise-deduplicated. `rows[g][i]` = index of
   `ts_g[i]` in `unique`.
7. `max_steps = spec.max_steps.unwrap_or(SolveSpec::default_max_steps(t0, t_end, dt))`.
8. `SolveSpec { t0, t1: t_end, dt0: dt, save_ts: unique, method, control, max_steps }`.

One solve saves at every unique time. Interpolated saves do not change the step sequence in
diffrax, so this equals summer4's one `SubSaveAt` per group. Euler: the solve crate's constant
grid `t0 + (t_end − t0)·k/n` and summer4's accumulated `t + dt` differ only by rounding in `t`
(L3 Euler tolerance 1e-10 covers it).

### 2.8 `SavedModel::run` and `RawResult`

```rust
pub struct RawSave { pub ts: Arc<[f64]> /* the group's requested times */, pub values: Vec<f64> /* T × width */,
                     pub width: usize, pub axis: SaveAxis }
pub struct RawResult { pub saves: IndexMap<Arc<str>, RawSave>, pub default_ts: Arc<[f64]>,
                       pub stats: Stats, pub status: Status, pub t_final: f64, pub y_final: Vec<f64> }
impl SavedModel {
    pub fn params(&self) -> &ParamLayout;
    pub fn layout(&self) -> &SaveLayout;
    pub fn plan(&self) -> &SavePlan;
    pub fn model(&self) -> &CompiledModel;
    pub fn prepare(&self, p: &[f64], y0: Option<&[f64]>) -> Result<Prepared<'_>, ModelError>;
    pub fn run(&self, prepared: &Prepared<'_>, spec: &RunSpec) -> Result<RawResult, ModelError>;
}
```

- `run`: schedule (§2.7); `solve(prepared, ws, y0, &solve_spec)`; for each unique time `j`
  reached (`sol.ts[j]` finite) call `save(ws, unique[j], sol.y(j), S[j])`; unreached rows of `S`
  are `+inf`. Each request's `values[i·w..]` = `S[rows[g][i]][offset..offset+w]`.
- `y0`: from the run tape when the model has an initial population; a caller `y0` overrides it;
  neither → `NoInitialPopulation`.
- `status != Success` is **not** an error (diffrax `throw=False`); callers read `status`.
- `CompiledModel::run(&self, p, y0, plan, spec)` is sugar: `plan_saves(plan, default)`, prepare,
  run. Allocates; fine for one-off runs.

### 2.9 New `ModelError` variants (all `ValueError` unless stated)

| Variant | Message |
|---|---|
| `ClosedNotRun{repr}` | `eval_closed only evaluates parameter-only expressions (constants and parameters, including exp, log, tanh and pow of them). This expression depends on time, compartment state, or another flow, so it has to be evaluated inside the vector field.` (`compiled.py:497`) |
| `BadSaveTimes{key, reason}` | `save times of '{key}' must be finite, non-decreasing and >= t0 ({reason}).` |
| `SolverNotInMvp{name}`, `UnknownSolver{name}`, `DtNotPositive{dt}`, `T1BeforeT0` | §2.6 |
| `NoSaveTape` | `this model has no save tape; call plan_saves first.` (internal misuse) |
| `GroupedOutputUnknown`, `FlowNotSaved`, `FlowMassDims`, `SavedExprOver`, `SavedExprShape` | §2.4 (with the classes given there) |

---

## 3. Card M6: end-to-end gradients

### 3.1 Recording

```rust
pub struct RunTape<'m> { prepared: Prepared<'m>, solve: summer4_solve::Tape, sol: Solution,
                         schedule: SaveSchedule, spec: SolveSpec }
impl SavedModel {
    pub fn run_with_tape<'m>(&'m self, prepared: Prepared<'m>, spec: &RunSpec)
        -> Result<(RawResult, RunTape<'m>), ModelError>;
    pub fn vjp(&self, tape: &RunTape<'_>, s_bar: &IndexMap<Arc<str>, Vec<f64>>, closed_bar: &[f64])
        -> Result<Grad, ModelError>;
}
pub struct Grad { pub p_bar: Vec<f64>, pub y0_bar: Option<Vec<f64>> /* Some when y0 came from the caller */ }
```

### 3.2 Algorithm (expr-model-tape §6.3 with saves and closed values)

1. `check_gradient_ready()` (card C1); refused → `HardConditionsRefused`.
2. `ys_bar = zeros(n_unique × N)`, `h_bar = zeros(n_h)`.
3. For each unique time `j` with `sol.ts[j]` finite: assemble `S̄[j]` (width of the layout) by
   adding, for every request `k` and every `i` with `rows[g_k][i] == j`, `s_bar[k][i·w..]` into
   its offset (`+=`: equal times from two groups map to one `j`). If `S̄[j]` is all zero, skip; else
   `save_vjp(ws, unique[j], sol.y(j), S̄[j], ys_bar[j], h_bar)`. Unreached rows are skipped.
4. `(y0_bar, h_step) = adjoint(prepared, ws, &solve_tape, &solve_spec, &ys_bar)`;
   `h_bar += h_step`.
5. `p_bar = prepared.run_vjp_full(&h_bar, &y0_bar, closed_bar)`: seeds `H`, `y0` (only when the
   run tape computes it) and the closed slots, one reverse sweep, returns `adj[p]`.
6. `Grad.y0_bar = Some(y0_bar)` when `y0` came from the caller, else `None`.

`Prepared::run_vjp(h_bar, y0_bar)` stays as a wrapper (`closed_bar` empty).

---

## 4. Card O1: `Output` and the post kernels (`summer4-outputs`)

### 4.1 Types (`axes.rs`, `output.rs`)

```rust
#[derive(Clone, PartialEq)] pub struct TimeAxis { pub values: Arc<[f64]> }
#[derive(Clone, PartialEq, Eq)] pub enum AxisName { Compartment, Edge, Group, Prop(Arc<str>) }
#[derive(Clone)] pub enum Labels {
    Map(Arc<PropertyMap>),                                  // compartment, group and Prop axes
    Edges { map: Arc<EdgeMap>, rows: Option<Arc<[u32]>> },  // edge axes (rows = kept edges)
}
#[derive(Clone)] pub struct Strata { pub name: AxisName, pub width: usize, pub labels: Option<Labels> }
#[derive(Clone)] pub struct OutMeta { pub times: TimeAxis, pub timed: bool, pub strata: Option<Strata> }
#[derive(Clone)] pub struct Output { pub meta: OutMeta, pub values: Arc<[f64]> }  // row-major (T or 1) × (D or 1)
```

- `dims()` = `["time"]` if `timed`, then the strata name (`compartment`, `edge`, `group` or the
  property name). Rows = `times.len()` if timed, else 1; columns = `width` or 1.
- `times` is kept on time-free outputs as summer4's anchor: `at(t)` keeps `[t_i]`, `integrate()`
  keeps `[t_last]` (`output.py:571-575`, `:864-868`).
- `labels` is `None` exactly when summer4's values are a raw array, not `PropertyData`
  (§4.4 map rule). `Labels::Map` for groups is `product_map(props)`.
- `Output::from_raw(save: &RawSave, model: &CompiledModel) -> Output` maps `SaveAxis` →
  `Strata` (`Scalar` → no strata; `Edges{flow, rows}` → `Labels::Edges{model.edges(flow), rows}`).
- **Typed facade** (`typed.rs`, D12): `pub struct Typed<T: TimeKind, S: StrataKind>(Output)` with
  markers `Timed`, `Untimed`, `Compartments`, `Edges`, `Groups`, `NoStrata`. `at_times`, `rolling`,
  `cumsum`, `midpoint`, `integrate*` exist only on `Typed<Timed, _>`; `sum_by(props)` on
  `Typed<_, Compartments | Groups>` and `sum_by_side(props, side)` on `Typed<_, Edges>`.
  `TryFrom<Output>` checks the kinds. Tests: one `compile_fail` doctest each for `at_times` on
  `Untimed` and `sum_by` without `side` on `Edges`.

### 4.2 Post instructions: forward and VJP (`kernels.rs`)

Every kernel is `fn fwd(x: &[f64], …, out: &mut [f64])` and `fn vjp(v: &[f64], …, x_bar: &mut
[f64])` (accumulating), f64 only (research E Q6: forward mode over outputs later). `x` is
`T × D` row-major. All structural maps are linear: the VJP is the transpose.

| Kernel | Forward (summer4 source) | VJP (`v` = output cotangent) |
|---|---|---|
| `gather_cols(idx)` (`select`, `output.py:450`) | `out[t,j] = x[t, idx[j]]` | `x̄[t, idx[j]] += v[t,j]` |
| `seg_sum(ids, G)` (`sum_by`, `propertydata.py:158`, `edges.py:181`) | `out[t,g] = Σ_{r: ids[r]=g} x[t,r]`, `r` ascending; `ids[r] = −1` rows skipped (N19) | `x̄[t,r] += v[t, ids[r]]` for `ids[r] ≥ 0` |
| `total` (`sum_by()`, `:501`) | `out[t] = Σ_r x[t,r]` | `x̄[t,r] += v[t]` |
| `mean_cols` (target `reduce="mean"`, `targets.py:118`) | `out[t] = (Σ_r x[t,r]) / D` | `x̄[t,r] += v[t] / D` |
| `lerp(i0, i1, w0, w1)` (`at_times`, `:581-611`) | `out[k,:] = w0[k]·x[i0[k],:] + w1[k]·x[i1[k],:]` | `x̄[i0[k],:] += w0[k]·v[k,:]`; `x̄[i1[k],:] += w1[k]·v[k,:]` |
| `row(i)` (`at`, `:563`) | `out[:] = x[i,:]` | `x̄[i,:] += v` |
| `cumsum(i0, i1)` (`:711-736`) | `c[k] = c[k−1] + x[k]` (sequential, `c[−1] = 0`); `w[k] = c[k] − c[i0−1]` if `i0 > 0` else `c[k]`; `out[k] = w[k]` for `k ∈ [i0, i1]`, else `0` | `x̄[r] += Σ_{k=r}^{i1} v[k]` for `r ∈ [i0, i1]` (suffix sums); nothing elsewhere |
| `cum_trapz(dt, i0, i1)` (`cumulative_integral`, `:738-774`) | `p[k] = (x[k] + x[k+1])·(0.5·dt[k])`; `r[0] = 0`, `r[k+1] = r[k] + p[k]`; `w = r − r[i0]` if `i0 > 0` else `r`; zero outside `[i0, i1]` | `r̄[k] = v[k]` on `[i0, i1]`; if `i0 > 0`: `r̄[i0] −= Σ_{k=i0}^{i1} v[k]`; `p̄[j] = Σ_{k>j} r̄[k]`; `x̄[j] += 0.5·dt[j]·p̄[j]`, `x̄[j+1] += 0.5·dt[j]·p̄[j]` |
| `midpoint` (`:776-790`) | `out[0] = (x[0] + x[0])/2`; `out[i] = (x[i] + x[i−1])/2` | `x̄[0] += v[0]`; for `i ≥ 1`: `x̄[i] += v[i]/2`, `x̄[i−1] += v[i]/2` |
| `trapz_panels(dt)` (`integrate_intervals("trapezoid")`, `:813-818`) | `out[k] = (x[k] + x[k+1])·(0.5·dt[k])`, `T−1` rows | `x̄[k] += 0.5·dt[k]·v[k]`; `x̄[k+1] += 0.5·dt[k]·v[k]` |
| `simpson_panels(dt0)` (`:819-825`) | `out[m] = (dt0/3)·(x[2m] + 4·x[2m+1] + x[2m+2])`, `(T−1)/2` rows | `c = dt0/3`: `x̄[2m] += c·v`, `x̄[2m+1] += 4c·v`, `x̄[2m+2] += c·v` |
| `trapz_total(dt)` (`integrate("trapezoid")`, `:845-850`) | `Σ_k (x[k] + x[k+1])·(0.5·dt[k])`, `k` ascending | per panel as `trapz_panels` with `v[k] = v` |
| `simpson_total(w, dt0)` (`:851-859`) | `(dt0/3)·Σ_k w[k]·x[k]`; `w = [1, 4, 2, 4, …, 2, 4, 1]` | `x̄[k] += (dt0/3)·w[k]·v` |
| `rolling(lo, hi, counts, valid, how)` (`:669-696`) | `c[0] = 0`, `c[k+1] = c[k] + x[k]`; `s[i] = c[hi[i]] − c[lo[i]]`; mean: `s[i]/max(counts[i], 1)`; `out[i] = valid[i] ? filled : NaN` | valid rows only: `g = v[i]` (mean: `/max(counts[i],1)`), `c̄[hi[i]] += g`, `c̄[lo[i]] −= g`; then `x̄[k] += Σ_{m ≥ k+1} c̄[m]`. Invalid rows get zero |
| `unary(op)`, `binary(op, bcast)` | `summer4_expr::kernels` (the rate kernels; `algebra.apply_unary`) | their derivatives (`expr-model-tape` §2.3) |

`binary` broadcasts: `Same`, `AScalar`, `BScalar`, `ARow`/`BRow` (operand of length `D`, repeated
over rows), `ACol`/`BCol` (operand of length `T`, repeated over columns). A broadcast operand's
cotangent is the sum over the repeated axis.

### 4.3 Host-side index builders (`index.rs`)

| Builder | Algorithm (source) |
|---|---|
| `weights_for(times, ts) -> (Vec<[u32;2]>, Vec<[f64;2]>)` | `time.py:318-358` exactly: `t <= times[0]` → `(0,0),(1,0)`; `t >= times[last]` → `(last,last),(1,0)`; `right` = first index with `times[right] >= t`; equal → `(right,right),(1,0)`; else `left = right−1`, `span = times[right] − times[left]`; `span == 0` → `(left,left),(1,0)`; else `alpha = (t − times[left])/span`, `(left,right),(1 − alpha, alpha)`. Empty axis: `Cannot interpolate on an empty TimeAxis.` |
| `locate(times, t) -> usize` | first index of the minimum of `|times[i] − t|` (`time.py:301`) |
| `exact_save_index(times, t, op, bound)` | unique `i` with `times[i] == t`; else unique `i` with `|times[i] − t| <= 1e-8`; else `{op} {bound}={t!r} (model time {t}) is not a save time. Save times run from {t0} to {tN} ({n} points).` (`output.py:213-230`; `t!r` uses Python float repr) |
| `save_window(times, start, end, op) -> (i0, i1)` | defaults `0`, `n−1`; `i1 < i0` → `{op} end is before start (save indexes {i0} and {i1}).` |
| `window_bounds(n, window, center)` | `left = i − window/2` (integer division) if `center` else `i − window + 1`; `right = left + window`; `lo, hi` = clip to `[0, n]`; `counts = hi − lo`; `valid = counts >= min_periods` (`min_periods` defaults to `window`; `< 1` → `min_periods must be >= 1, got {mp}.`; `window < 1` → `window must be >= 1, got {window}.`) |
| `simpson_dt(times, op)` | `n < 3` → `{op}(method='simpson') needs at least 3 time points, got {n}.`; even `n` → `{op}(method='simpson') requires an odd number of time points (even number of intervals), got {n}.`; non-uniform (`np.allclose(dts, dts[0], rtol=1e-9, atol=1e-12)`) → `{op}(method='simpson') requires a uniform time grid.` (`output.py:82-95`) |

`dt[k] = times[k+1] − times[k]` (`np.diff`).

### 4.4 Output algebra and metadata (`output.rs`; `output.py:145-210`, `:342-362`)

Each op produces an `OutMeta` at compile time:

| Op | `times`, `timed` | `strata` | Errors (message, class) |
|---|---|---|---|
| `select(sel)` | same | width `|idx|`; labels: `Map(pmap.take(idx))` or `Edges{map, rows ∘ idx}` | no labels: `select() requires PropertyData values.` (TypeError); compartment selector on edges: `TaxonomyError::CompartmentSelectorOnEdges` (TypeError); mask length: `Boolean mask shape ({n},) does not match aligned size {D}.` |
| `sum_by(props, side)` | same | `Group`, width `G`, labels `Map(product_map(props))` | no props with `side`: `side= is only valid with properties to keep.`; no props on dims `("time",)`: `sum_by() keeps time, and this output has nothing else to sum. Reduce over time with integrate(), cumulative_integral() or rolling().`; edges without side: `sum_by() on a flow (edge) output requires side='source' or side='dest'; neither is a safe default.`; side on compartments: `side= is only valid on edge outputs.`; repeated prop: `sum_by() repeats a property: ['age', 'age'].`; no labels: `sum_by(prop, ...) requires PropertyData values.` (TypeError) |
| `total` (`sum_by()`) | same | none | as above |
| `at_times(ts)` | `ts`, timed | same | time-free: `at_times() needs a 'time' axis, but this output has dims ('group',): it was reduced over time (anchor [10.0] epoch=None). Combine it with a series first (series / total), read a running total with cumsum(), or give an array times with with_values().` (`:588-595`; anchor list as `_describe_times`) |
| `at(t)` | `[times[i]]`, untimed | same | time-free: `Output dims ('group',) have no 'time' axis.` |
| `cumsum`, `cumulative_integral`, `midpoint`, `rolling` | same | same | time-free as `at`; `cumulative_integral` with `method != trapezoid`: `cumulative_integral supports method='trapezoid' only, got 'simpson'.` |
| `integrate_intervals(rule)` | `times[1..]` (trapezoid) or `times[2::2]` (Simpson), timed | same | trapezoid `T < 2`: `integrate_intervals() needs at least 2 time points.`; Simpson §4.3 |
| `integrate(rule)` | `[times[last]]`, untimed | same | `integrate() needs at least 2 time points.`; Simpson §4.3 |
| `a ∘ b`, both outputs | if both timed, `times` must be equal (else `Output time axes differ: {l} vs {r}.`); result times: `b`'s if only `b` is timed, else `a`'s | dims: equal name sets → `a`'s order; one a subset of the other → the richer; else `Output dims ('time', 'group') and ('time', 'age') are not broadcastable. One side's names must equal the other's, or be a subset (for example a per-age output divided by a total).`; widths of a shared strata name must be equal | labels kept iff (both have labels and they are equal: else `Output operands do not share a PropertyMap (dims {l} and {r}).`) or (one has labels and the other has no strata axis), **and** the result's last dim is `compartment`, `edge` or `group` with width equal to the labels' size; otherwise `None` (`_shared_pmap`; break-free) |
| `a ∘ c`, `c` a scalar or array | `a`'s | `a`'s | `c` length must be 1 or `a`'s width (row broadcast); else `OutputError::Broadcast` `cannot broadcast an output of shape {a} with an array of shape {c}.` (N9) |
| unary op | same | same | — |

Rows mapped to `binary` broadcasts: `(T,D)∘(T,D)` `Same`; `(T,D)∘(T)` `BCol`; `(T,D)∘(D)` untimed
`BRow`; `(T,D)∘()` `BScalar`; symmetric cases with `A*`.

### 4.5 Eager `Output` API (used by Python and by tests)

`impl Output` has the summer4 methods `select`, `select_edges`, `sum_by(&[PropRef], Option<Side>)`,
`at`, `at_times`, `cumsum(start, end)`, `cumulative_integral(start, end)`, `midpoint`,
`integrate_intervals(rule)`, `integrate(rule)`, `rolling(window, how, center, min_periods)`,
`unary(op)`, `binary(op, &Output | &[f64])`, `scalar() -> Result<f64>` (`scalar() needs a 0-d
output, but dims ('time',) have shape (61,). Reduce it first (sum_by(), integrate(), at()), or use
array().`), `labels() -> Vec<String>` (pmap labels; edge labels via `EdgeMap::labels` at `rows`),
`dims()`, `shape()`. Each builds the `OutMeta` (§4.4), runs the forward kernel, and returns a new
`Output`. `between`, `resample`, `reduce_by`, `partition`, `group_by` are not in the MVP (N25).

---

## 5. Card O2: likelihood kernels and special functions

### 5.1 Per-observation log densities (numpyro 0.18, `validate_args=False`)

`y` observed, `μ` predicted, all f64. Each kernel returns `(ℓ, ∂ℓ/∂μ, ∂ℓ/∂scale)`.

| Likelihood (summer4 → numpyro) | `ℓ` (operation order as numpyro) | `∂ℓ/∂μ` | `∂ℓ/∂scale` |
|---|---|---|---|
| `Normal{sd: σ}` → `dist.Normal(μ, σ)` (`continuous.py`, `Normal.log_prob`) | `z = (y − μ)/σ`; `ℓ = −0.5·z·z − ln(SQRT_2PI·σ)` with `SQRT_2PI = (2.0·π).sqrt()` | `z/σ` | `z·z/σ − 1/σ` |
| `Poisson` → `dist.Poisson(μ)` (`discrete.py`, non-sparse path) | `ℓ = ln(μ)·y − lgamma(y + 1) − μ` | `y/μ − 1` | — |
| `NegativeBinomial{dispersion: c}` → `dist.NegativeBinomial2(μ, c)` = `GammaPoisson(c, r = c/μ)` (`conjugate.py`) | `r = c/μ`; `q = c + y`; `ℓ = −betaln(c, y + 1) − ln(q) + c·ln(r) − q·ln_1p(r)` | `(q·r/(1 + r) − c)/μ` | `−∂₁betaln − 1/q + ln(r) + 1 − ln_1p(r) − q/((1 + r)·μ)` |

`∂₁betaln` is the derivative with respect to `c` of `betaln(c, y + 1)` through JAX's
`a = min(c, y+1), b = max(c, y+1)`: `∂a` if `c < y+1`, `∂b` if `c > y+1`, `(∂a + ∂b)/2` on a tie
(JAX's balanced min/max JVP).

### 5.2 Special functions (`special.rs`)

| Function | Source | Notes |
|---|---|---|
| `lgamma(x)` | `libm::lgamma` (`libm` 0.2, the musl port of FreeBSD msun `e_lgamma_r.c`) | XLA uses a Lanczos approximation; both are accurate to about 1e-15 away from the roots at 1 and 2. Only constant `lgamma(y+1)` and `betaln` use it |
| `digamma(x)` | own: `x <= 0` or NaN → NaN; `r = 0`; while `x < 10`: `r −= 1/x`, `x += 1`; `f = 1/(x·x)`; `t = f·(−1/12 + f·(1/120 + f·(−1/252 + f·(1/240 + f·(−1/132 + f·(691/32760 + f·(−1/12)))))))`; return `r + ln(x) − 0.5/x + t` | asymptotic series (Abramowitz and Stegun 6.3.18) with the Bernoulli coefficients `B₂ₖ/(2k)`; truncation below 1e-16 for `x >= 10` |
| `betaln(a, b)` | port of JAX `_src/third_party/scipy/betaln.py`: `a, b = min, max`; `b < 8` → `lgamma(a) + (lgamma(b) − lgamma(a + b))`; else `lgamma(a) + algdiv(a, b)` | the `algdiv` constants `c0…c5`, `s3…s11`, `w`, `u = d·ln_1p(a/b)`, `v = a·(ln b − 1)`, `u <= v ? (w − v) − u : (w − u) − v` copied verbatim |
| `betaln_grad(a, b) -> (f64, f64)` | `b < 8`: `(ψ(a) − ψ(a+b), ψ(b) − ψ(a+b))`; else `(ψ(a) + ∂a algdiv, ∂b algdiv)` | `algdiv` written once, generic over `num_dual::DualNum<f64>`; its partials from two `Dual64` evaluations (tangent on `a`, then on `b`), branch chosen on the primal values |

### 5.3 Aggregation and the failure rule

- Per target: `agg(ℓ₁..ℓₙ)`, `Mean` (default, `likelihoods.py:84`) = `(Σ ℓᵢ)/n`, `Sum` = `Σ ℓᵢ`
  (`i` ascending); the partials scale by `1/n` or `1`. Total = sum over targets in order.
- `Scale` is `Fixed(f64)` or `Expr(Expr<Run>)` (a closed root, §6.3); a summer4 `Prior` scale is
  `Expr(param(prior.name))`.
- **Failure rule** (`model.py:279-283`): value `= ok ? ll : −1e30`, then non-finite → `−1e30`.
  When the rule fires, the gradient is **exactly zero** (no NaN), and the result carries
  `status: LogLikStatus::{Ok, SolverFailed(Status), NonFinite}` (research E Q2; §8).

```rust
pub enum Aggregate { Mean, Sum }
pub enum Scale { Fixed(f64), Expr(Expr<Run>) }
pub enum Likelihood { Normal { sd: Scale, aggregate: Aggregate }, Poisson { aggregate: Aggregate },
                      NegativeBinomial { dispersion: Scale, aggregate: Aggregate } }
impl Likelihood {
    pub fn normal_from_tolerance(data: &[f64], tol_pct: f64, aggregate: Aggregate) -> Result<Self, OutputError>;
    /// ll and partials for one target; `scale` is the resolved scale (ignored by Poisson).
    pub fn log_prob(&self, obs: &[f64], pred: &[f64], scale: f64, pred_bar: &mut [f64]) -> (f64, f64 /* d/dscale */);
}
```
`normal_from_tolerance`: `sd = (tol_pct/100)·mean(|data|)/1.96`; errors
`Normal.from_tolerance requires non-empty data.`, `Normal.from_tolerance: mean absolute value is
zero.` (`likelihoods.py:103-123`). `aggregate` strings other than `mean`/`sum` (Python) →
`Unknown likelihood aggregate 'x'.`

---

## 6. Card O3: `OutputSet`, targets and the forward `Problem`

### 6.1 Expression changes (`summer4-expr/src/post.rs`, `expr.rs`)

`PostOpKind` (replaces the outline; start/end are model times, resolved against the output's axis
when the post tape is compiled):

```rust
pub enum OutputSelector { Compartments(Selector), Edges(EdgeSelector), Mask(Arc<[bool]>) }
pub enum PostOpKind {
    Select(OutputSelector),
    SumBy { props: Box<[Arc<str>]> /* non-empty */, side: Option<Side> },
    Total,
    Rolling { window: usize, how: RollingHow /* default Mean */, center: bool, min_periods: Option<usize> },
    CumSum { start: Option<F64Bits>, end: Option<F64Bits> },
    CumulativeIntegral { start: Option<F64Bits>, end: Option<F64Bits> },
    Midpoint,
    IntegrateIntervals(IntegrateRule),
    Integrate(IntegrateRule),
    AtTimes(Arc<[F64Bits]>),
    At(F64Bits),
}
```
`impl Expr<Post>`: `select`, `select_edges`, `sum_by(&[&Property])` (empty → `Total`),
`sum_by_side(&[&Property], Side)`, `rolling(window, RollingOpts)`, `cumsum(start, end)`,
`cumulative_integral(start, end)`, `midpoint`, `integrate_intervals(rule)`, `integrate(rule)`,
`at(t)`, `at_times(&[f64])`; `impl From<Quantity> for Expr<Post>` (a `Saved` node);
`pub fn output_ref(name: &str) -> Expr<Post>`. Stage of every post node is `Post`.

### 6.2 `OutputSet` (`outputset.rs`; `results/outputset.py`)

```rust
pub enum FlowValues { Rate, Midpoint }
pub enum Naming { Suffix(String) /* only {prop},{trait} */, Whole(String), Fn(Arc<dyn Fn(&str, &[Trait]) -> String + Send + Sync>) }
pub struct OutputSet { order: Vec<Arc<str>>, exprs: HashMap<Arc<str>, Expr<Post>>, hidden: HashSet<Arc<str>>,
                       flow_values: FlowValues, naming: Naming /* default Suffix("X{prop}_{trait}") */ }
```

| Method | Semantics (summer4 line) |
|---|---|
| `set(name, value: impl Into<Expr<Post>>, keep) -> Result<Expr<Post>>` | `:435-472`. Empty name: `Output name must be a non-empty string, got ''.` Coercion (§6.3) happens here. A value with no post node: stage `Step` → `Saved(SavedExpr{value, None})`; stage `Run` → `Output 'x' is a constant (it reads only parameters), not a time series. Multiply a saved quantity by it, or save an expression that reads time, state or flows.` A new name is appended to `order`; reassigning replaces the expression and `keep` |
| `insert(name, value)` | `set(.., keep = true)` |
| `get(name)` | `OutputSet has no output 'x'. Known: ['a', 'b'].` (KeyError) |
| `keys()`, `kept()`, `subset(names)` | `:490-517`; `subset` unknown: `OutputSet has no outputs ['x']. Known: [...].` |
| `compartments(name, where_, by, naming, keep)` | `Saved(Compartments{None,None})[.select(where)].total()`, then `fan_out` with `side = None` (`:524-547`) |
| `flow(name, flows, source, dest, values, by, side /* default Source */, naming, keep)` | `Saved(FlowMass(flows))`, `.select_edges(Source(source) & Dest(dest))` when given, `.total()`, `.midpoint()` if `values` (default `flow_values`) is `Midpoint`; `fan_out` with `post = midpoint` likewise (`:549-599`) |
| `aggregate(name, sources, keep)` | left-to-right `+` of refs; empty: `aggregate('x') needs at least one source. summer2 gave zeros for an empty list; write 0.0 * outputs.ref(<any output>) for that.` (`:601-619`) |
| `cumulative_integral(name, source, start, keep)`, `cumsum(name, source, start, keep)` | `:621-645` |
| `fan_out(name, expr, by, side, naming, keep)` | `:674-745` exactly: per grouping `group_name = "{name}[{p1,p2}]"` hidden; per trait combination (`itertools.product` order) stratum `ref(group_name).select(t1 & t2 …).total()`; names by `naming`; duplicate: `naming gives two strata of 'x' the name 'y'; name every grouping property in the template.`; whole-name template with an unknown field: `naming template '...' names ['f'], which this grouping does not have. Known fields: [...].` (KeyError) |
| `bindings()` | `:747-761`: for each name in `order`, each leaf of its expression in pre-order (`children()` order), deduplicated by `Quantity` equality; key = name, then `name__2`, `name__3`, … while taken |
| `topo()` | `:763-789`: DFS over `order`, dependencies = `OutputRef` names in walk order (unique); post-order; cycle: `OutputSet cycle: a -> b -> a.` (ValueError); missing: KeyError as `get` |
| `plan(base) -> Result<SavePlan>` | `:791-814`: `topo()` first; for each binding: key present with a different quantity → `OutputSet save key 'x' is already {q1}, not {q2}.`; absent → add `SaveRequest{q, None}`; `base.ts` kept |

`requests` with `function()` (Python callables) are not ported (0003; N21).

### 6.3 The post tape (`post_tape.rs`)

**Coercion** (at `OutputSet::set`, mirroring `outputset.py:239-257`): a node is *post* if it or a
descendant is `Saved`, `OutputRef` or `PostOp`. Each maximal non-post subtree below a post node is
replaced: stage `Step` → `Saved(SavedExpr{subtree, None})`; stage `Run` stays and becomes a
**closed root** at compile.

**Compile** (`PostTape::compile(set, wanted, targets, saved: &SavedModel, schedule) -> Result`),
two phases because closed roots are lowered on the run tape:
1. *Before `plan_saves`* (`Problem::build`, §6.5): `needed` = closure of `wanted ∪ target keys`
   over refs; closed roots = maximal run-stage subtrees of the needed expressions in topo order and
   pre-order, then each target likelihood's `Scale::Expr`, deduplicated structurally.
2. *After*: workspace `[saves: per plan key, T_g × width][closed: per root, its length][consts]
   [outputs in emission order]`. Lower each needed name in topo order, memoised by node pointer:

| Node | Lowering |
|---|---|
| `Saved(q)` | the binding key of `q` → its save input slot; meta from `Output::from_raw` metadata and the group's `ts` |
| `OutputRef(n)` | `computed[n]` |
| `PostOp{op, arg}` | `arg` must be an output, else `{method}() applies to an Output, got ArrayImpl.` (TypeError, `:908`); host indices by §4.3 against the arg's concrete times; meta by §4.4; one instruction |
| `Unary`, `Binary` | §4.4; a closed or constant operand reads its slot |
| run-stage subtree | its closed slot (value, not an output) |
| `Const` | a constant slot |

The instruction list is `PostInstr` (one variant per §4.2 kernel, with slots and pool ids);
`forward(ws)` and `reverse(ws, adj)` walk it. Forward and reverse never allocate.

### 6.4 Targets (`targets.rs`; `results/targets.py`)

```rust
pub enum ReduceHow { Sum, Mean }
pub struct Target { pub key: Arc<str>, pub times: Arc<[f64]>, pub values: Arc<[f64]>,
                    pub quantity: Option<Quantity>, pub reduce: Option<ReduceHow>, pub likelihood: Option<Likelihood> }
pub struct TargetSet { pub targets: Vec<Target> }
```
- `Target::new`: lengths differ → `Target 'x': times shape (8,) != values shape (7,).`
- `contribute(plan)` (`:189-215`): key absent and no quantity → `Target key 'x' is not in the save
  plan and no quantity was given. Known keys: ['a'].` (KeyError, keys sorted); key absent →
  `SaveRequest{quantity, Some(times)}`; present → `ts = sorted unique(existing ts or None ∪ times)`
  (a `None` existing ts is replaced by just the target times, as `_merge_times(None, …)`).
- Aligned prediction (`:273-291`): source output must be timed (`Target 'x' names a time-free
  output (dims ('group',)), reduced over time. Score a series instead: a whole-period total is
  cumsum() read at the last time, with Target(times=[t_end]).`); `lerp` at `times`; `reduce` →
  `total` or `mean_cols`; then width must be 1, else `Target 'x': prediction shape (8, 3)
  incompatible with values shape (8,).` (append ` after reduce=...` only if reduce is set).
- `log_likelihood` without a likelihood: `Target 'x' has no likelihood; set Target(...,
  likelihood=...) before log_likelihood.`
- Callable `reduce` is not ported (N22).

### 6.5 `Problem` (`problem.rs`): the compiled calibration unit

```rust
pub struct ProblemBuilder<'a> { model: &'a CompiledModel, outputs: Option<&'a OutputSet>, names: Option<Vec<Arc<str>>>,
    targets: Option<&'a TargetSet>, base: SavePlan, run: RunSpec, free: Vec<ParamPath>, fixed: ParamValues,
    y0: Option<Vec<f64>>, export: Export, allow_hard: bool }
pub enum Export { Outputs(Vec<Arc<str>>), Targets, LogLik }
pub struct Problem { saved: SavedModel, schedule: SaveSchedule, post: PostTape, export: Export, free: Vec<(ParamPath, usize, usize)>,
                     p_template: Vec<f64>, y0: Option<Vec<f64>>, run: RunSpec, likelihoods: Vec<(Likelihood, Option<usize> /* closed idx */)> }
impl Problem {
    pub fn n_free(&self) -> usize;   pub fn free_names(&self) -> &[(ParamPath, usize, usize)];
    pub fn export_len(&self) -> usize;
    pub fn evaluate(&self, theta: &[f64]) -> Result<Evaluated, OutputError>;              // named Outputs + RawResult stats
    pub fn forward(&self, theta: &[f64], out: &mut [f64]) -> Result<bool /* ok */, OutputError>;  // the export vector
    pub fn vjp(&self, theta: &[f64], cot: &[f64], theta_bar: &mut [f64]) -> Result<(), OutputError>;
    pub fn log_likelihood(&self, theta: &[f64]) -> Result<LogLik, OutputError>;
    pub fn log_likelihood_and_grad(&self, theta: &[f64], grad: &mut [f64]) -> Result<LogLik, OutputError>;
}
pub struct LogLik { pub value: f64, pub status: LogLikStatus }
```

- **Save plan** (`model.py:168-183`): no outputs → `targets.plan(SavePlan::default())`; else
  `outputs.plan(default)`, then targets whose key is an output name are skipped, a target key that
  is a save key the outputs use → `Target key 'x' is a save key the OutputSet uses for one of its
  inputs. Rename the target, or name an output instead.`, the rest contribute. `base` requests
  are merged first.
- **Scoring source**: an output name (all names evaluated, `keep = false` included,
  `model.py:277`), else the raw save as an `Output`, else `Target 'x' names no output or save key.
  Known: [...].` (KeyError; N26).
- **Parameters**: `layout = saved.params()`. `free` paths must be in the layout, else
  `unknown parameter names: ['x'] (not a prior site or a fixed_params name of this model)`
  (ValueError, `model.py:244`). `p_template = layout.flatten(fixed ∪ zeros for free, Ignore)`; a
  missing fixed path is `MissingParam`. `θ` is the free entries concatenated in `free` order.
- **Export vector**: `Outputs(names)` = each output's values flattened, in order; `Targets` = per
  target its `n` predictions, then its scale if the likelihood has one; `LogLik` = one value.
  `forward` returns `ok = status == Success`; on failure the values are still written (inf rows).
- `Evaluated { outputs: IndexMap<Arc<str>, Output>, raw: RawResult }`.
- `Problem: Send + Sync`; every call allocates its own workspaces (measure before pooling).

---

## 7. Card O4: gradients through outputs and likelihoods

`Problem::vjp(θ, cot)` and `log_likelihood_and_grad(θ)`:

1. `check_gradient_ready` unless `allow_hard` (decision 0004).
2. `p = p_template` with `θ` scattered in; `prepared = saved.prepare(p, y0)`;
   `(raw, tape) = saved.run_with_tape(prepared, run)`.
3. Post forward from `raw` (inputs: saves, `prepared.closed()`).
4. Seeds. `vjp`: `cot` into the export slots (`Targets`: prediction slots and scale slots).
   `log_likelihood_and_grad`: likelihood forward; failure rule (§5.3) fires → value `−1e30`,
   `grad = 0`, return; else `pred_bar` (times `1/n` for mean), `scale_bar` into their slots.
5. Post reverse → save-input cotangents per key (`s_bar`), closed cotangents.
6. `grad = saved.vjp(&tape, &s_bar, &closed_bar)` (§3.2); `θ̄[i] = grad.p_bar[offset_i..]`.

---

## 8. Research E's smaller questions: recommendations (provisional, for the maintainers)

| Question | Recommendation |
|---|---|
| Rolling windows below `min_periods` | Keep summer4: NaN in the forward value, zero cotangent on those rows. A target landing on one gives a NaN log-likelihood and the failure rule. No mask output in the MVP; `Output::valid_mask()` later if wanted |
| The `−1e30` failure sentinel | Keep it as the value on every path (numpyro needs a finite `factor`). The Rust path also returns `LogLikStatus`; the gradient is exactly zero (JAX can give NaN there through `where`; N20) |
| `to_frame()` / `to_pandas()` naming | Match summer4 byte for byte: `time` column, then `pmap.labels()` or edge labels (`state=S -> state=I`), `v{j}` when there are no labels, `value` for a 1-d series (`output.py:873-922`). Built in Python from the labels Rust returns (python-bindings §3.3). `DatetimeIndex` needs an `Epoch`: not in the MVP (B16, N25) |
| Special functions | `libm` for `lgamma`; own `digamma` and a port of JAX's `betaln` (§5.2), tested against JAX at reference points (§9.3). No `statrs` |
| `Output` over dual numbers | f64 only in the MVP |

---

## 9. Parity mapping and references

### 9.1 Ladder

| Level | Cases | Card | Compared | Tolerance (D5) |
|---|---|---|---|---|
| L3 raw saves | P1 (Euler run), P2 (3 runs), P3 (2), P5a, P5b, P5b_adjust, P6 ×2, P7 | M5b | `L3.<run>.<key>` vs `RawResult.saves[key]`; `stats` accepted/rejected equal (Tsit5); `final_state` | Euler rtol 1e-10; Tsit5 rtol 1e-6, atol 1e-9·max|ref| per array |
| L3-grad | P1 Euler | M6 | `d loss/d scale` (`L5.euler.grad_scale`) from `Grad.y0_bar[1]·1.0` | rtol 1e-6 |
| L5-style save gradients | P2 main, P6 ×2 | M6 | `jax.grad` of `Σ w ⊙ saves` (X1 keys `L5.<run>.saves_loss`, `.saves_grad.<param>`) | rtol 1e-5 |
| L4 named outputs | P3 flows (post sums), P5a (7 outputs), P5b, P5b_adjust, P6 ×2 (`infection_by_age_source`), P7 | O3 | `L4.<run>.<name>` and `.times` | as L3 |
| L5-style output gradients | P5a | O4 | `jax.grad` of `Σ w ⊙ outputs` (X1 `L5.main.outputs_grad.<param>`) | rtol 1e-5 |
| L5 | P7 | O4 | `L5.log_likelihood` at `L5.theta` (3 points); `L5.grad` | value rtol 1e-6; gradient rtol 1e-5 |

P1's dopri5 run is skipped with a printed note until Dopri5 lands (D7).

### 9.2 Save plans for L3 (`summer4-parity/src/plans.rs`)

| Case / run | Plan (keys in order) |
|---|---|
| P1 euler | `compartments: Compartments()`, `infected: Compartments(where=state I)`, plan `ts = [0, .25, .5, .75, 1]`; `y0 = [999, 1, 0]`; `Euler`, `Steps(10000)`, `dt = 1e-4` |
| P2 * | `compartments`, `ts = 0..100` (101 points); default solver, `dt = 0.1` |
| P3 main / flows | `compartments` / one `FlowMass(f)` per flow, key = flow name |
| P5a | `compartments`, `infectious: Compartments(where=I)`, `population_by_age: Compartments()`, `incidence_by_age: FlowMass(infection)` |
| P5b, P5b_adjust | `compartments`, `progression_by_focus: FlowMass(progression)`, `active_by_focus: Compartments(where=active)` |
| P6 * | `SavePlan::everything()` (`compartments`, `ageing`, `infection`, `recovery`, `foi`) |
| P7 truth | `new_infections: FlowMass(infection)` |

Run parameters, `t0`, `t1`, `dt` and the solver come from `meta.json` runs (`refs.rs`). O3's L4
tests build the same OutputSets as `tools/export_summer4.py` and check that `OutputSet::plan`
reproduces these keys.

### 9.3 New references (card X1, parity env, ETA under 5 minutes on the laptop)

- `export_summer4.py`: for P2 main, P5a, P6 ×2 and P7 truth, `w[i][j] = 1 + 0.01 i + 0.1 j` over
  each array: `L5.<run>.saves_loss` and `L5.<run>.saves_grad.<param>` = `jax.grad` of
  `Σ_key Σ w ⊙ saves[key]`; for P5a also `L5.main.outputs_loss`/`.outputs_grad.<param>` over the
  named outputs. Record `diffrax.RESULTS.max_steps_reached._value` in `meta.json`.
- `tools/export_special.py` → `parity/refs/special.npz`: `x` grid (1e-3 … 1e3, 200 log-spaced
  points, plus 0.5, 1, 2, 7.999, 8, 8.001, 1e5); `gammaln`, `digamma`; `betaln(a, b)` and
  `jax.grad` both arguments on a 30×30 grid spanning both branches; for each likelihood, `log_prob`
  and `jax.grad` with respect to `μ` and the scale at 50 `(y, μ, scale)` triples including `y = 0`.
- `tools/export_posterior.py` → `parity/refs/posterior/P7.json` (see python-bindings §8).

---

## 10. Tests per card

All tests run with the card's crate filter plus `pixi run quick`; parity tests skip with a message
when `parity/refs` is absent.

- **P0**: existing L0/L1/L2 parity tests pass unchanged through `summer4-parity`; `refs.rs` reads
  every case's runs (names, params, solver, stats).
- **M5a**: `expand` of P6 equals the five keys of §9.2 in order; `infer_over` table row by row; a
  save of each quantity kind on P5a at a hand state equals a hand computation (gather, segment
  sum, multi-flow sum); every §2.4 error; `save_vjp` dot test `⟨J u, w⟩ = ⟨u, Jᵀ w⟩` (rtol 1e-12)
  on P5a and P6 for random `(y, s̄)`; `save_vjp` vs `Dual64` forward through the save tape;
  `step_forward` of a `SavedModel` equals the base model's (bitwise) on P2; closed roots: value of
  `exp(param("a"))` and `ClosedNotRun`; ports `test_save_expressions.py::{test_raw_saved_expr_in_a_save_plan,
  test_equal_expressions_share_one_save, test_table_interp_over_is_inferred,
  test_wrong_over_and_per_compartment_values_raise, test_foi_by_age_saved_by_expression_equals_the_capture_route}`,
  `test_flow_outputs.py::{test_where_with_sum_over_uses_filtered_mass, test_saved_param_expr_is_constant_series}`,
  `test_output_algebra.py::{test_multi_flow_mass_sums_after_the_same_reduction, test_multi_flow_mass_rejects_different_selected_dims, test_flowmass_rejects_an_empty_or_repeated_name}`.
- **M5b**: schedule unit tests (default grid formula, half-even rounding of `steps`, groups by
  bitwise ts, union and row maps, `t_end` extension, `BadSaveTimes`); `SolverChoice` table rows;
  L3 parity (§9.1); `MaxStepsReached` leaves `+inf` rows and `status`; ports
  `test_saveplan_ts_grid.py` (3 tests), `test_targets.py::test_two_targets_equal_times_one_save_group`
  (schedule part).
- **M6**: §9.1 M6 rows; FD oracle on P2 and P5a with `Named("tsit5")` and no tolerances
  (constant steps, smooth map): central differences `h = 1e-6·max(1, |p|)`, rtol 1e-6; unreached
  rows contribute nothing; `HardConditionsRefused` on a model with a hard parameter threshold.
- **O1**: per kernel a hand case, the dot test (rtol 1e-12) on random `T × D` (T ∈ {1, 2, 7, 61},
  D ∈ {1, 3}), and the VJP equals the transpose built by probing unit vectors; every §4.3 builder
  and error; §4.4 meta table row by row; typed facade compile-fail doctests; ports
  `test_time.py::{test_weights_for_on_grid_is_exact_gather, test_weights_for_interpolates_off_grid, test_rolling_spec_counts}`,
  `test_sum_by.py` (all but the jit/expression ones), `test_cumulative_integral.py::{test_matches_hand_trapezoid_on_a_non_uniform_grid,
  test_window_starts_at_zero_and_zeros_outside, test_equals_integrate_intervals_cumsum_shifted_by_one_point,
  test_keeps_the_property_map_and_integrates_each_column, test_single_save_time_is_zero, test_cumsum_is_a_running_sum}`,
  `test_output_algebra.py::{test_per_age_over_total_keeps_the_map, test_same_map_addition_and_reflected_scalar,
  test_time_and_dim_mismatches_name_both_sides, test_cumsum_window_zeros_outside_and_requires_a_save_time,
  test_midpoint_matches_summer2_convention, test_rolling_matches_clipped_window_and_jaxpr_is_flat_in_t}` (value part),
  `test_flow_outputs.py::{test_sum_over_source_vs_dest_ageing, test_sum_over_requires_side_on_edge,
  test_integrate_trapezoid_second_order, test_simpson_beats_trapezoid_and_raises}`,
  `test_time_free_outputs.py::{test_eager_series_over_its_integral_matches_hand_values, test_series_minus_value_at_a_time,
  test_two_series_on_different_grids_still_raise, test_two_time_free_outputs_combine_whatever_their_anchors,
  test_at_times_on_a_time_free_output_raises}`.
- **O2**: `special.npz` (X1): `lgamma` |Δ| ≤ 1e-13·max(1, |ref|); `digamma` rtol 1e-12 (abs 1e-14
  near its root at 1.4616); `betaln` value rtol 1e-12, gradients rtol 1e-10; each likelihood's
  value rtol 1e-12 and partials rtol 1e-10; `normal_from_tolerance` and its errors; mean vs sum;
  failure rule (NaN prediction, `ok = false`) gives `−1e30` and zero partials; port
  `test_epi_calibration.py::{test_likelihood_log_prob_matches_numpyro, test_normal_from_tolerance,
  test_targetset_log_likelihood_matches_hand_mean}` (against the exported values).
- **O3**: L4 parity (§9.1); bindings and plans of `test_output_set.py::{test_plan_saves_leaves_only_and_dedups_specs,
  test_several_leaves_in_one_expression_get_suffixed_keys, test_plan_keeps_existing_times_and_rejects_a_different_quantity,
  test_plan_merges_with_target_times, test_cycle_and_missing_ref_are_named, test_assignment_rejects_a_bare_number,
  test_chain_on_a_spec_is_an_expression, test_evaluate_matches_manual_output_algebra}`; all of
  `test_output_requests.py` except the jaxpr and `function` tests; `test_targets.py::{test_contribute_merges_dedupes_idempotent,
  test_absent_key_without_quantity_raises, test_gather_and_residuals, test_residuals_reduce_sum_and_mean_match_aggregate,
  test_sparse_and_dense_agree_at_observation_times}`; `test_bayesian_output_targets.py` (value parts);
  `test_time_free_outputs.py::{test_target_on_a_time_free_output_names_the_key, test_lazy_share_of_whole_period_total_matches_eager,
  test_lazy_at_on_refs_and_save_specs, test_per_age_over_all_age_total_keeps_the_map}`; coercion: a
  `Time()`-dependent operand becomes a `SavedExpr` leaf, a `param` operand a closed root.
- **O4**: L5 P7 (§9.1); P5a output gradients; `vjp` dot test against `forward` by FD on P5a with
  constant steps (rtol 1e-6); `Targets` export + O2 kernels equals `LogLik` export (value rtol
  1e-12, grad rtol 1e-10); failure rule with `max_steps = 5` gives `−1e30` and a zero gradient;
  hierarchical scale: `Normal{sd: Expr(param("sd"))}` gradient in `sd` vs FD; port
  `test_epi_calibration.py::{test_rate_expression_scale_resolves_from_params, test_rate_expression_sd_matches_float_sd,
  test_rate_expression_dispersion_matches_float_dispersion, test_time_dependent_scale_is_rejected,
  test_log_likelihood_requires_likelihood, test_solver_failure_penalises_log_density}`.

---

## 11. Cards

At most two build at once. Each is a day of agent work or less. Workers run only their crate's
filtered tests and `pixi run quick`.

| Card | Files (disjoint where marked) | Depends on | Parallel with | Acceptance |
|---|---|---|---|---|
| **X1 references** | `tools/export_summer4.py`, `tools/export_special.py`, `tools/export_posterior.py`, `parity/README.md` (Python only) | — | any | new keys of §9.3 regenerate reproducibly (`pixi run -e parity parity-ref`); `parity-check` passes |
| **P0 parity crate** (½ d) | `crates/summer4-parity/*`; `summer4-model/tests/*` switch to it; removes `tests/common/{npz,parity_models}.rs` | phase 2 | O1, O2, X1 | P0 tests §10 |
| **O1 outputs core** | `summer4-outputs/src/{lib,error,axes,output,typed,kernels,index}.rs`, `Cargo.toml` | — | P0, M5a, O2 | O1 tests §10 |
| **O2 likelihood kernels** | `summer4-outputs/src/{special,likelihood}.rs` (+2 `mod` lines in `lib.rs`) | O1's `lib.rs` exists (or creates the crate skeleton itself), X1 for `special.npz` | O1 after skeleton, M5a | O2 tests §10 |
| **M5a save tape** | `summer4-model/src/{save,lower,compiled,prepared,lib,error}.rs` | phase 2 incl. M3 follow-up (`InitY0` on the run tape), M4, C1; P0 | O1, O2 | M5a tests §10 |
| **M5b solve adapter** | `summer4-model/src/run.rs`, `summer4-parity/src/plans.rs`, `summer4-model/tests/parity_l3.rs` | M5a, P0 | O1, O2 | **L3** §9.1 |
| **M6 gradients** | `summer4-model/src/{run,prepared}.rs`, `tests/gradients.rs` | M5b, X1 | O3 | M6 rows §9.1; M6 tests §10 |
| **O3 outputs, targets, Problem forward** | `summer4-expr/src/{post,expr}.rs`; `summer4-outputs/src/{outputset,targets,post_tape,problem}.rs`; `tests/parity_l4.rs` | M5b, O1 | M6 | **L4** §9.1; O3 tests §10 |
| **O4 Problem gradients** | `summer4-outputs/src/{problem,post_tape}.rs`, `tests/parity_l5.rs` | M6, O2, O3 | python-bindings Y2/Y3 | **L5** §9.1; O4 tests §10 |

Order: (X1 ∥ P0 ∥ O1) → (O2 ∥ M5a) → M5b → (M6 ∥ O3) → O4.

---

## 12. New API-break candidates (for the maintainers)

| # | summer4 behaviour | summer4rust behaviour | Recommendation |
|---|---|---|---|
| N17 | One parameter pytree for model, outputs and likelihood | A planned model's flat layout is the union of the paths of the model, its saved expressions, post-stage parameters and likelihood scales; offsets differ from the bare `CompiledModel` | Adopt (binding is by name) |
| N18 | Save times outside the window or unsorted: undefined (diffrax error or garbage) | `BadSaveTimes` error | Adopt |
| N19 | `sum_by` multiplies absent rows by 0 (`NaN·0` and `inf·0` reach group 0) | Absent rows are skipped | Adopt (differs only for non-finite values, which hit the failure rule anyway) |
| N20 | `jnp.where` + `nan_to_num`: the gradient at a failed solve can be NaN | Exactly zero, plus an explicit `LogLikStatus` | Adopt (§8) |
| N21 | `OutputSet.function()`, `defer` over outputs: Python callables | Not in the MVP; later through registry `ArrayFn`s (0003) | Adopt |
| N22 | `Target.reduce` may be a callable | `sum`/`mean` only | Adopt |
| N23 | `dense=True` and the `Result.dense` interpolant | Not ported in the MVP | Defer |
| N24 | `FlowMass(where=<bool mask>)` | `OutputSelector::Mask` on outputs only; `FlowMass` takes an `EdgeSelector` | Adopt |
| N25 | Calendar `Epoch`, `resample`, `reduce_by`, `between`, `partition`, `group_by` on outputs | Not in the MVP (B16) | Defer |
| N26 | A target key found in neither outputs nor saves raises from `Result.__getitem__` | One explicit message naming the known keys | Adopt |
| N27 | Saves evaluated per `SubSaveAt` group | One solve saves at the union of the groups' times; same numbers | Adopt (internal) |

## 13. Open questions for the maintainers

1. **Re-lowering per save plan** (§2.3): a planned model has its own `H` and parameter layout. Fine,
   or should `compile()` take the plan up front?
2. Is the provisional §8 list acceptable as it stands (NaN rolling rows, sentinel plus status,
   byte-for-byte frame names, own special functions)?
3. `diffrax` result codes: should `SolverInfo.result_code` mirror diffrax's integers (X1 records
   them) or be a summer4rust enum?
4. P1's dopri5 run: add Dopri5 now (same RK machinery, about half a day) or keep D7's "when a
   model needs it"?
5. Should `Problem` pool workspaces (thread-local) from the start, or only after the P7 benchmark
   shows allocation cost?
