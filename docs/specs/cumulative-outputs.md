# Spec: exact cumulative observation outputs (Phase 5, decision D-perf-13)

Status: implementation spec, 2026-12-07. Branch `phase5/cumulative-onset`, base `phase4/perf`.
Decision: D-perf-13 resolved by the maintainers on 2026-12-07 as **adopt, on by default**
([perf-phase-d.md](perf-phase-d.md) section 10; [results](../results/perf-phase-d.md), "D2 probe /
D-perf-13": `default / obs_saves` = 1.084 on P9-linear 64 states). Equivalence:
[0005](../decisions/0005-equivalence-not-exact-parity.md), amended here (section 5.3). Precedent:
jump times ([jump-times.md](jump-times.md), D14, D-sj-1): a default-on numerics choice summer4
lacks, with an off switch the parity harness uses.

Provisional decision id: **D-phase5-1** (the real number is taken on `main`). Card ids are new
(X0 to X5). "Bitwise" means the harness's `same_bits` (`a.to_bits() == b.to_bits()`, or both NaN).

---

## 0. Summary

| Item | Decision |
|---|---|
| What becomes exact | A quadrature of a **flow mass** in an `OutputSet` expression: `integrate_intervals(rule)`, `integrate(rule)`, `cumulative_integral(start, end)`. The integrand may pass through `select`, `sum_by` and `total` (and `OutputRef`s) between the `FlowMass` leaf and the quadrature. Quadratures of anything else (compartments, saved expressions, captures, arithmetic) keep summer4's rule. Eager methods on an already computed `Output` keep summer4's rule (they have no solve to read). |
| How | Hidden accumulator states `C(t) = ∫_{t0}^{t} m(s) ds` of the (reduced) flow mass, solved with the model; the quadrature becomes a difference of `C` at two save times. One `SegmentSum` instruction per accumulated flow on the step tape; the saves read `C` from the solver state (empty save tape). |
| Error norm | Over the model's own states only (`OdeSystem::error_dim`). The step sequence and every model state are bitwise those of the trapezoid run. |
| Rolling sums | `rolling(w, "sum")` of exact interval integrals (through time-free factors such as `* rho`) telescopes to `C(t_k) - C(t_{k-w})`. |
| Saving at observation times | A `Problem` whose targets are all increments of accumulators (P9) runs the likelihood on a second save plan that saves `C` only at the times the targets read (31 times on P9, from 211). Value and gradient are bitwise those of the full daily plan. |
| Switch | `summer4_outputs::Observation { Exact, Trapezoid }`, `#[non_exhaustive]`, default `Exact`, held by the `OutputSet`; `ProblemBuilder::observation`; Python `observation="exact" \| "trapezoid"` on `CompiledModel.run` and `build_problem` (so `BayesianModel(run_kwargs={"observation": ...})`). `Trapezoid` is bitwise today's behaviour. |
| Parity | Every comparison with a summer4 reference runs with `Observation::Trapezoid`, as jump-time parity passes summer4's `jump_ts`. |
| Accuracy | Scored against a truth for the exact-integral model: a tight solve (rtol 1e-12, atol 1e-14) integrated by composite Simpson on a 1/64-day save grid. |
| Expected effect, P9-linear 64 | Gradient through `Problem::log_likelihood_and_grad` about 5% faster (range 3-8%); weekly case predictions move by 0.1-0.5% (the trapezoid's error), outputs about 1000 times closer to the truth. |

---

## 1. Where the trapezoid lives today

It is a general summer4 derived-output kind, not P9-specific code.

- **summer4 (JAX)**, `results/output.py`: `integrate_intervals` (`:813-825`), `integrate`,
  `cumulative_integral` (`:738-774`) on the saved series.
- **Rust**: `PostOpKind::{IntegrateIntervals(IntegrateRule), Integrate(IntegrateRule),
  CumulativeIntegral { start, end }}` (`crates/summer4-expr/src/post.rs`); planned by
  `plan::{plan_integrate_intervals, plan_integrate, plan_cumulative_integral}`
  (`crates/summer4-outputs/src/plan.rs`) into `Kernel::{TrapzPanels, SimpsonPanels, TrapzTotal,
  SimpsonTotal, CumTrapz}`, run by `kernels::{trapz_panels_fwd, simpson_panels_fwd, cum_trapz_fwd}`
  and their VJPs. The eager `Output` methods and the `PostTape` share these plans.
- **Python**: `summer4rust` wraps the same Rust (`crates/summer4-py/src/expr.rs`
  `integrate_intervals`, `outputs.rs`); there is no Python-side quadrature.
- **P9**: `tools/p9_model.py::output_set` and its Rust mirror
  `crates/summer4-outputs/tests/common/p9.rs::output_set`:
  `cases_<g> = (onset.select(Dest(age in g)).sum_by().integrate_intervals() * rho).rolling(7, "sum")`,
  read by the targets at `OBS_TIMES = 7, 14, ..., 210` from daily saves (`t0 = 0`, `t1 = 210`,
  `dt = 1`). Each weekly value is a trapezoid over eight daily saves of the instantaneous `E -> I`
  rate. The Python side calls `sum_by()` with no property (a total), the Rust side `total()`.

The other in-repo uses are the ladder's `infected_so_far = incidence_by_age.cumulative_integral()`
(`tools/export_summer4.py:924`, `crates/summer4-py/tests/ladder_runs.py:109`) and Python tests in
`test_outputs.py` (lines 407, 425, 444); all are compared with summer4 or hand values computed with
the trapezoid, so they take the parity rule (section 5.1).

---

## 2. API

### 2.1 Rust

`crates/summer4-outputs/src/observation.rs` (new; re-exported from the crate root):

```rust
/// How an `OutputSet` computes quadratures of flow masses (spec cumulative-outputs.md).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Observation {
    /// Exact integrals from hidden accumulator states (the default; decision D-phase5-1).
    #[default]
    Exact,
    /// summer4's rule: trapezoid or Simpson on the saved rates. Bitwise the pre-Phase-5 outputs.
    Trapezoid,
}
```

Card X2 lands it with `Trapezoid` as the `#[default]`; card X4 moves `#[default]` to `Exact`
(section 8, ordering).

`OutputSet` (additive):

```rust
pub fn observation(&self) -> Observation;
pub fn set_observation(&mut self, o: Observation);
pub fn with_observation(mut self, o: Observation) -> Self;
/// Which outputs went exact and which quadratures kept summer4's rule (empty with Trapezoid).
pub fn exact_report(&self) -> ExactReport;
```

`ProblemBuilder` (additive): `observation(self, o: Observation) -> Self` (overrides the set's mode;
not called means the set's own) and `narrow_saves(self, on: bool) -> Self` (default `true`;
section 3.5). `Problem` (additive): `observation(&self) -> Observation`,
`has_observation_path(&self) -> bool`, `observation_saved(&self) -> Option<&SavedModel>`.

`summer4_model` (additive): `CompiledModel::n_acc(&self) -> usize` (accumulator states; 0 without
cumulative save requests), `Prepared::solve_y0(&self) -> Vec<f64>` (`y0` followed by `n_acc`
zeros). `summer4_solve::OdeSystem` gains the provided method `fn error_dim(&self) -> usize {
self.dim() }` (non-breaking, as D-perf-4's provided method).

Why on the `OutputSet` and not `RunSpec`: the mode decides the save plan (`OutputSet::plan`), the
bindings and the post tape, all of which read the set; `RunSpec` is built by struct literal
throughout and has no `#[non_exhaustive]`, so a field there is a break.

### 2.2 Python

`CompiledModel.run(..., observation=None)` and `build_problem(..., observation=None)`, next to
`jumps`. `None` or `"exact"`: `Observation::Exact`; `"trapezoid"`: `Observation::Trapezoid`. Errors,
exactly: `ValueError("observation must be 'exact' or 'trapezoid', got 'x'.")` for another string,
`ValueError("observation must be 'exact' or 'trapezoid', got int.")` for a non-string (the type
name; the same shapes as `jumps_of`). `BayesianModel(run_kwargs={"observation": ...})` passes
through as `jumps` does. summer4 has no such keyword; summer4 code passing nothing gets `"exact"`.

### 2.3 Breaks (need maintainer sign-off, section 9)

| # | Break | Why |
|---|---|---|
| B1 | `summer4_expr::post::Quantity` gains `FlowCumulative { .. }` and becomes `#[non_exhaustive]` | the hidden save request |
| B2 | `summer4_expr::post::PostOpKind` gains `IntervalIncrements`, `TotalIncrement`, `CumulativeIncrement`, `IncrementsAt` (and the struct `IncRow`) and becomes `#[non_exhaustive]` | the exact ops |
| B3 | `summer4_model::tape::InputKind` gains `Accumulator` and becomes `#[non_exhaustive]` | the accumulator input region |
| B4 | `summer4_outputs::plan::Kernel` gains `RowDiff` and becomes `#[non_exhaustive]` | the exact kernel |
| B5 | `summer4_model::StepLayout` gains the pub field `acc: Option<AccLayout>` | literal construction breaks (none outside the crate) |
| B6 | Behaviour: with the default, `OutputSet` quadratures of flows return exact integrals (P9 weekly cases move 0.1-0.5%); `OutputSet::bindings`/`plan` list hidden `FlowCumulative` requests; Rust `RawResult::saves` contains them; `Prepared::dim()` is `n_states + n_acc` for a model planned with them | the decision itself |

---

## 3. Mechanism

### 3.1 The cumulative quantity (`summer4-expr`)

```rust
// Quantity, new variant:
/// The integral from `t0` of a flow mass (spec cumulative-outputs.md): `FlowMass` with the same
/// `flows`, `where_` and `group_by`, then summed over the kept columns when `total`. Solved as
/// hidden accumulator states; never visible to Python results.
FlowCumulative {
    flows: SmallVec<[Arc<str>; 1]>,
    where_: Option<EdgeSelector>,
    group_by: Option<(Property, Side)>,
    /// Sum every kept column into one value (`group_by` must be `None`).
    total: bool,
},
```

`SavePlan::flow_reads` includes its flows. More than one flow is accepted only with `group_by`
or `total` (else `ModelError::CumulativeFlows { flows }`, message
`"FlowCumulative over several flows ({flows}) needs group_by or total."`).

### 3.2 Accumulator states (`summer4-model`)

**Plan.** `fn plan_accumulators(am: &ActualizedModel, plan: &SavePlan) -> Result<AccPlan>` (new,
`crates/summer4-model/src/lower_acc.rs`, a child module of `lower` like `lower_save`):

1. Collect the distinct `FlowCumulative` quantities of the plan in order of first appearance
   (equal quantities share states).
2. Per quantity and per flow `f` (position `pos` in `am.flows`, else `ModelError::FlowNotSaved`):
   edge ids `ids: Vec<i32>` of length `E_f`, all `-1`, then for the kept edges `K` (`where_` →
   `fe.edge_map.select(w)`, else all): `group_by (p, side)` → `ids[e] = group_ids(p, side)[e]`,
   `n_out = p.n_traits()`; `total` → `ids[e] = 0`, `n_out = 1`; neither → `ids[e] =` position of
   `e` in `K`, `n_out = |K|`.
3. **Merge** into blocks: quantities over the same single flow whose `ids` keep pairwise disjoint
   edge sets share one block; the block's ids are the quantities' ids shifted by the running
   `n_out` offset, in quantity order. Every other quantity is its own block; a multi-flow quantity
   is one block with one id vector per flow.
4. `AccPlan { n_acc, blocks: Vec<AccBlock { flows: Vec<(usize /*pos*/, Vec<i32>)>, n_out, offset }>,
   quantities: Vec<(Quantity, usize /*offset in acc*/, usize /*width*/, SaveAxis)> }`. Axis:
   `group_by` → `SaveAxis::Group(PropertyMap::from_property(p))`; `total` → `SaveAxis::Scalar`;
   neither → `SaveAxis::Edges { flow, rows: Some(K) }` (`rows: None` when `where_` is `None`).

P9 (`n_age` 16): the three `cases_*` give three `total` quantities over `onset` with disjoint
`Dest` groups: **one block, one `SegmentSum`, `n_acc = 3`**.

**Lowering** (`lower.rs`):
- `Lowerer::new`: when `extras` is present, compute the `AccPlan` and, if `n_acc > 0`, allocate
  `acc = step.tb.input(InputKind::Accumulator, n_acc)` right after `y_slot`. Both lowering passes
  compute the same plan.
- `walk`: after the `dy` block and **before** `self.n_step = ...`, per block: per flow
  `s = self.step.segment_sum(self.mass[pos], codes_pool(ids), n_out)`; with several flows, sum the
  pieces with `self.step.binary(BinaryOp::Add, ..)` in flow order. The block's output slot is its
  `dacc` slot. These instructions are part of the step tape.
- `lower_save` for `FlowCumulative`: the request's slot is the sub-slot
  `Slot { off: acc.off + offset, len: width }` of the accumulator input; no instruction.
- `StepLayout` gains `pub acc: Option<AccLayout>`; `pub struct AccLayout { pub y: Slot, pub blocks:
  Vec<(Slot, usize)> }` (input region; per block its `dacc` output slot and offset).
- `protected_step_slots` adds every block's `dacc` slot.

With the sliced save tape (default) a plan of only `FlowCumulative` requests has an **empty** save
tape (the requests are input slots). Unsliced, it is the step tape plus the suffix, as today.

**`Prepared`** (`prepared.rs`), with `n = model.n_states()`, `a = model.n_acc()`:
- `dim()` = `n + a`; `error_dim()` = `n`.
- `eval_step`: `vals[y] = y[..n]`; with `acc`: `vals[acc.y] = y[n..]`.
- `rhs`: `dy[..n] = vals[dy]`; per block `dy[n + off .. n + off + len] = vals[dacc]`.
- `step_reverse`: `adj[dy] = v[..n]`; per block `adj[dacc] = v[n + off ..]`; reverse;
  `y_bar[..n] += adj[y]`. **`y_bar[n..]` is not touched** (no step instruction reads `acc`, and
  reading `adj[acc.y]` could pick up stale save seeds).
- `save`: also `vals[acc.y] = y[n..]`.
- `save_vjp`: also `vals[acc.y] = y[n..]`; **zero `adj[acc.y]` before seeding**; after the reverse,
  `y_bar[n..] += adj[acc.y]`.
- `solve_y0()`: `y0` then `a` zeros. Every solve and adjoint in `run.rs`, `grad.rs` and
  `record_step_grid` starts from it; `run_vjp` receives `y0_bar[..n]`.
- `RawResult::y_final` is `y_final[..n]` (model states only).

### 3.3 Error norm: model states only

`controller.rs` `err_norm` and its callers compute the RMS norm over `y[..sys.error_dim()]` (the
NaN guard over the same prefix); `Solution::max_err_norm` and the step-grid error report likewise.

Decision: **accumulators are excluded**. Reasons:
1. The step sequence, every accepted step time and every model state stay **bitwise** those of the
   same run without accumulators (the accumulator rows feed nothing back: `rhs` rows `0..n` read
   only `y[..n]`, and the norm reads only `0..n`). `Trapezoid` versus `Exact` then differ only in
   the observation, and every solver statistic, jump plan and frozen grid is shared.
2. The accumulator is a quadrature of the controlled states' own flow rates over the controlled
   steps. Its local error is the step length times the error in the mass, which is a smooth
   function of the controlled states (`rate * E` on P9), so it inherits their accuracy; section
   6.2 asserts it lies within `10 (atol + rtol |C|)` of the truth.
3. Including it would add a growing, monotone component to the RMS (dividing by `n + a`) and change
   steps whenever an observation is added or removed, coupling the solve to the output set.

`Prepared::rhs_vjp`/the adjoint need no change: gradients are frozen-step (jump-times §1.1), so
the norm never enters the reverse pass.

### 3.4 Exact ops on the post side (`summer4-outputs`)

**New ops** (`PostOpKind`, `summer4-expr`):

```rust
/// Exact `integrate_intervals(rule)` over a cumulative input, telescoped over `window` panels:
/// row m reads C at panel ends; NaN where fewer than `min_periods` panels exist.
IntervalIncrements { rule: IntegrateRule, window: usize, min_periods: usize },
/// Exact `integrate(rule)`: C(last) - C(first), time-free.
TotalIncrement(IntegrateRule),
/// Exact `cumulative_integral(start, end)`: C(t_k) - C(t_i0) on [i0, i1], zero elsewhere.
CumulativeIncrement { start: Option<F64Bits>, end: Option<F64Bits> },
/// The observation path's form (section 3.5): one row per `IncRow`.
IncrementsAt(Arc<[IncRow]>),

/// One row of `IncrementsAt`: the row's time, the save time to read (`None`: the row is 0.0) and
/// the save time to subtract (`None`: the row is NaN).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct IncRow { pub t: F64Bits, pub hi: Option<F64Bits>, pub lo: Option<F64Bits> }
```

`method()`: `"integrate_intervals"`, `"integrate"`, `"cumulative_integral"`, `"increments_at"`
(so misuse errors read as summer4's).

**Kernel** (`plan.rs`, `kernels.rs`):

```rust
/// `out[j] = x[hi[j]] - x[lo[j]]` per column; `hi[j] == ROW_ZERO`: 0.0; `lo[j] == ROW_NAN`: NaN.
Kernel::RowDiff { hi: Arc<[u32]>, lo: Arc<[u32]> },
pub const ROW_ZERO: u32 = u32::MAX;
pub const ROW_NAN: u32 = u32::MAX - 1;
pub fn row_diff_fwd(x: &[f64], d: usize, hi: &[u32], lo: &[u32], out: &mut [f64]);
/// `x̄[hi] += v`, `x̄[lo] -= v` for every regular row (in row order, columns inner).
pub fn row_diff_vjp(v: &[f64], d: usize, hi: &[u32], lo: &[u32], x_bar: &mut [f64]);
```

**Plans** (input `T` rows, times `t`):

| Op | Errors (same text as the quadrature it replaces) | Rows | `hi`, `lo` | Meta |
|---|---|---|---|---|
| `IntervalIncrements { Trapezoid, w, p }` | `T < 2`: `"integrate_intervals() needs at least 2 time points."` | `M = T - 1`, `lag = 1` | `hi = (m+1)·lag`; `n = min(m+1, w)`; `lo = ROW_NAN` if `n < p`, else `(m+1-n)·lag` | times `t[hi]` |
| `IntervalIncrements { Simpson, w, p }` | `index::simpson_dt(t, "integrate_intervals")?` | `M = (T-1)/2`, `lag = 2` | as above | times `t[hi]` |
| `TotalIncrement(r)` | Trapezoid `T < 2`: `"integrate() needs at least 2 time points."`; Simpson `simpson_dt(t, "integrate")?` | 1 | `hi = T-1`, `lo = 0` | `times [t[T-1]]`, `timed: false` |
| `CumulativeIncrement { s, e }` | `index::save_window(t, s, e, "cumulative_integral")?` → `(i0, i1)` | `T` | `k in [i0, i1]`: `hi = k`, `lo = i0`; else `hi = ROW_ZERO` | unchanged |
| `IncrementsAt(rows)` | a `hi`/`lo` time not among `t` (bitwise): `"increments_at: time {x} is not a save time of its input."` | `rows.len()` | rows found by bitwise time | times `rows[j].t`, timed |

`IntervalIncrements` requires `1 <= p <= w` (plan error otherwise:
`"rolling() min_periods must be between 1 and window."`).

**The rewrite** (`crates/summer4-outputs/src/exact.rs`, new):

```rust
pub(crate) fn rewrite_set(set: &OutputSet) -> (OutputSet, ExactReport);
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct ExactReport {
    /// (output name, method) of every quadrature computed exactly.
    pub exact: Vec<(Arc<str>, &'static str)>,
    /// (output name, method) of every quadrature that keeps summer4's rule (non-flow integrand).
    pub kept: Vec<(Arc<str>, &'static str)>,
}
```

Infallible; walks each output's expression bottom-up, memoised by node pointer, and rebuilds
changed nodes with `Expr::from_node(Arc::new(Node::PostOp { .. }))`. Definitions:
- **Flow chain** `flow_chain(node) -> Option<(FlowMassFields, Vec<PostOpKind>)>`:
  `Saved(Quantity::FlowMass { flows, where_, group_by })` is the base; `OutputRef(n)` recurses into
  output `n`'s (original) expression; `PostOp { Select(_) | SumBy { .. } | Total, arg }` recurses
  and appends the op. Anything else: `None`.
- **Fold** (fewer states): if the base has `where_ == None` and `group_by == None` and the chain
  starts with `Select(OutputSelector::Edges(sel))`, move `sel` into `where_`; then, if the next op
  (or the first, without a select) is `Total` and `group_by` is `None`, set `total = true` and drop
  it. The leaf is `Saved(Quantity::FlowCumulative { flows, where_, group_by, total })`; the
  remaining chain ops are re-applied, in order, on top of it.
- **Time-free**: `stage_with(node) != StageKind::Post` (a constant, parameter or closed root).

Rules:
- **E1** `PostOp { IntegrateIntervals(r), arg }` with `flow_chain(arg)` →
  `IntervalIncrements { rule: r, window: 1, min_periods: 1 }` over the folded leaf and chain.
- **E2** `PostOp { Integrate(r), .. }` → `TotalIncrement(r)`; **E3** `PostOp {
  CumulativeIntegral { start, end }, .. }` → `CumulativeIncrement { start, end }`; same matching.
- **E4 (telescoping)** `PostOp { Rolling { window: w, how: Sum, center: false, min_periods: mp },
  arg }` where `arg`, after rewriting and seeing through `OutputRef`s, is a spine of
  `Binary(Mul, x, s)`, `Binary(Mul, s, x)` or `Binary(Div, x, s)` (any depth, `s` time-free) over
  `PostOp { IntervalIncrements { rule, window: 1, min_periods: 1 }, y }`, and `mp` is `None` or in
  `1..=w` → the same spine over `IntervalIncrements { rule, window: w, min_periods: mp.unwrap_or(w) }`
  of `y`. Otherwise the rolling stays a post op over the exact increments (still exact, not
  narrowable).
- A quadrature whose integrand is not a flow chain is unchanged and listed in `kept`.

P9 result for `cases_0_19`: `Binary(Mul, PostOp { IntervalIncrements { Trapezoid, 7, 7 },
Saved(FlowCumulative { [onset], Some(Dest(age in 0_19)), None, true }) }, Param(rho))`.

**OutputSet wiring** (`outputset.rs`): fields `observation: Observation` and `rewritten: bool`;
`pub(crate) fn effective(&self) -> Cow<'_, OutputSet>`: `Trapezoid` or `rewritten` → borrowed
`self`, else the rewritten set (with `rewritten = true`). `plan`, `bindings`, `closure`,
`closed_roots`, `evaluate`, `evaluate_closed` and `PostTape::compile`/`compile_with` work on
`effective()`. `keys`, `get`, `kept`, `topo` keep the original names and expressions (the rewrite
keeps names). `bindings`: a `FlowCumulative` leaf takes the key `"{name}__cumulative"` (then
`__cumulative__2`, ...), so hidden keys never shadow an output name.

### 3.5 Saving only at the observation times (`Problem`)

The full plan in exact mode still saves `C` on the run's daily grid, and other outputs (P9's own
`onset`) keep daily `FlowMass` saves. The likelihood needs `C` at a few times only, so `Problem`
builds a second, **observation path** when all of the following hold: `Observation::Exact`,
`narrow_saves` on, at least one target, and every target key names an output whose effective
expression (through `OutputRef`s) is a **spine** (as E4) over `PostOp { IntervalIncrements | CumulativeIncrement, L(Saved(FlowCumulative q)) }` with
`L` a chain of `Select`/`SumBy`/`Total`. Otherwise there is no observation path (all or
nothing; `has_observation_path()` says which).

Construction, per target (in `ProblemBuilder::build`, new private `fn observation_path(..)`):
1. `meta_q` = the full path's save meta of `q` (from the full `SavedModel` and
   `SaveSchedule::new(plan, run)` times; `raw::save_meta`); `meta_L` = `L` planned over it;
   `(meta_inc, op)` = the increments op planned over `meta_L` (its `Kernel::RowDiff { hi, lo }`).
2. `(idx, _) = index::weights_for(&meta_inc.times.values, &target.times)?`; needed output rows
   `R` = sorted unique `idx[j][0]` and `idx[j][1]`.
3. Rows `IncRow { t: meta_inc.times[r], hi: map(hi[r]), lo: map(lo[r]) }` for `r in R`, mapping a
   row index to `meta_L.times[i]` and the sentinels to `None`.
4. Observation expression: the same spine over `PostOp { IncrementsAt(rows), L(Saved(q)) }`.
5. Needed times of `q`: the bitwise-sorted union of every `hi`/`lo` time over all targets.

Then: an `OutputSet` of the target keys and these expressions (`Observation::Exact`, nothing left
to rewrite); its `plan(&SavePlan::default())` with each `FlowCumulative` request's `ts` set to its
needed times; `model.plan_saves(.., PlanOptions { closed })` with the closed roots of that set
plus the targets' scale expressions; its `PostTape`; its own `p_template` and, per free
parameter, `Option<usize>` offset into its layout (a free parameter the path does not read gets
gradient 0 from it). `Problem` holds `obs: Option<ObsPath>` beside the full path.

**Which path runs:** `log_likelihood`, `log_likelihood_and_grad`, and `run_taped`, `forward`,
`vjp` when `export == Export::LogLik`, use the observation path when present. `evaluate`,
`run_raw`, `run_full`, `record_step_grid` and the other exports use the full path. A step grid set
by `set_step_grid` serves both (the step sequence is identical, section 3.3).

**Exactness.** Saves are interpolated inside accepted steps and never change steps, so `C` at a
save time is bitwise the same in both paths; `RowDiff`, the row-wise `L`, the time-free spine and
`at_times` (same bracket, same two times, same weights) then give bitwise the same predictions and
likelihood. The adjoint's extra zero-cotangent save rows of the full path add `+0` only (and
`grad.rs` skips all-zero save VJPs). Section 6.4 asserts value and gradient bitwise.

P9: needed times `{0, 7, ..., 210}` (31; `lo` of the week ending at 7 is day 0), one request of
width 3, empty save tape.

### 3.6 Interactions

| With | Effect |
|---|---|
| Jump times | Unchanged: jump plans come from the model; accumulators are integrals of the same piecewise-smooth flows, integrated at full order between pinned jumps. `Jumps::Off` leaves them the same kink error as the states. |
| Sliced save tape (D2) | Cumulative requests are input slots: sliced tape empty for them; unsliced is the step tape plus suffix (both exact). |
| Frozen step grid (D1) | The grid has no state dimension; `max_err_norm` uses `error_dim`. One grid serves both paths. |
| `TapeOptions::reference()` | Accumulators are part of the plan, not a tape option: the reference compile lowers them too and must be bitwise equal to the default compile (section 6.2). |
| MulChain fusion (C2) | `dacc` slots are protected; `SegmentSum` is not fused. |
| A6 tiny fallback | Unaffected. |
| Euler / constant steps | Accumulators work (the error norm is unused). |

### 3.7 What is hidden

- Model-state outputs (`Compartments` saves read the `y` slot) never include accumulators.
- `RawResult::y_final` and Python `final_state`: model states only.
- Python `RunResult` (`arrays`, `keys`, `__iter__`, `__len__`, `__contains__`, `__getitem__`) skips
  every save whose request quantity is `FlowCumulative`; `outputs` and `to_frame` show named
  outputs only, so nothing changes there.
- Rust `RawResult::saves` keeps them (documented on the field), keyed `"{output}__cumulative"`.
- `Problem` exports (`Export::Outputs`, `Targets`) name outputs and targets only.

---

## 4. Expected effect on P9-linear, 64 states

**Speed.** The D2 probe bounds the save side at `default / obs_saves = 1.084` (180 fewer saves,
interpolations, save VJPs and adjoint save-loop rows). The observation path also drops the daily
post tape (trapezoid panels and rolling sums over 210 rows, the 16-column `onset` gathers). Costs:
3 extra solver states (about 5% more of the dimension-proportional work, which is about 15% of the
gradient: about 0.7%) and one 16-element `SegmentSum` per right-hand-side sweep forward and
reverse (about 2500 sweeps at 5-8 ns: 1.5-2.3%). Net estimate: **about 5% faster** through
`Problem::log_likelihood_and_grad` (range 3-8%), measured in section 7.

**Accuracy.** The trapezoid's relative error on a daily panel is about `(dt²/12) f''/f`: with
growth rates of 0.1-0.2 per day, 0.1-0.3%, up to about 0.5% near the peak and the knots. The exact
outputs are within the solver envelope (about 1e-6 relative at rtol 1e-6), so about 1000 times
closer to the truth. The likelihood shifts by a systematic 0.1-0.5% in expected weekly cases; with
negative-binomial noise (`phi = 20`, about 22% sd per observation) this moves `rho` by a similar
relative amount, an expected posterior mean shift of about 0.02-0.05 sd and IS efficiency near 0.99
(reported, not asserted; section 6.5).

---

## 5. Decision 0005 assessment

### 5.1 Parity uses the trapezoid switch

As jump-time comparisons pass exactly the `jump_ts` summer4 used, every comparison with a summer4
reference runs summer4rust with `Observation::Trapezoid` (items 3, 4 and 5: agreement, gradient
agreement, IS and NUTS bands). Where it is set:
- Rust: `crates/summer4-outputs/tests/common/p9.rs::output_set` returns a `Trapezoid` set (card
  X2); exact tests use the new `output_set_exact` (card X2) or `ProblemBuilder::observation`.
- Python: `crates/summer4-py/tests/ladder_runs.py` adds `"observation": "trapezoid"` to the
  summer4rust keyword set (and strips it for summer4, as `jumps`);
  `crates/summer4-py/tests/p9_calibration.py` `run_kwargs.setdefault("observation", "trapezoid")`;
  any other test that compares a flow quadrature with summer4 or with trapezoid hand values passes
  `observation="trapezoid"` (card X4 lists them by running the suites).
- The exporter (`tools/export_summer4.py`) and the references are unchanged: summer4 has only the
  trapezoid.

### 5.2 Accuracy uses a truth for the exact-integral model

Truth = the tight solve (rtol 1e-12, atol 1e-14) with each observed integral taken by composite
Simpson over a 1/64-day save grid of the flow mass (13441 points on `[0, 210]`), through the
existing `Trapezoid`-mode post ops (`integrate_intervals(Simpson)` then a rolling sum of 224 panels
per week). It uses no accumulator code, so it checks the mechanism independently; Simpson's error at
`h = 1/64` is below 1e-12 relative on P9. A second check ties it to the exporter's truth: the same
tight solve in `Trapezoid` mode reproduces `TRUTH.L5.log_likelihood` within 1e-9 relative.

Assertions (item 2 and item 3's envelope, applied to the exact model): at the run's own
tolerances, each exact output is within `10 (atol + rtol |truth|)` of the exact truth, and
`err_exact <= max(1.5 err_trapezoid, atol + rtol |truth|)` where `err_trapezoid` is summer4rust's
`Trapezoid` output against the same truth (summer4's trapezoid error is the same quantity to
within the envelope). The likelihood: `|ll_exact - ll_truth| <= max(1.5 |ll_trap - ll_truth|,
atol + rtol |ll_truth|)`.

### 5.3 Amendment to 0005 (applied to `docs/decisions/0005-equivalence-not-exact-parity.md`)

A new section "Modelling choices summer4 lacks", after "The measure":

> - **Exact observation integrals (D-phase5-1, 2026-12-07).** summer4rust computes a quadrature of
>   a flow mass in an `OutputSet` (`integrate_intervals`, `integrate`, `cumulative_integral`) as an
>   exact integral by default, from hidden accumulator states; summer4 applies the trapezoid or
>   Simpson rule to saved rates. Every comparison with a summer4 reference (items 3 to 5) runs
>   summer4rust with `Observation::Trapezoid` (Python `observation="trapezoid"`), as comparisons
>   pass exactly the jump times summer4 used. Accuracy (item 2) for exact outputs is scored against a
>   truth for the exact-integral model: a tight solve (rtol 1e-12, atol 1e-14) with each integral
>   taken by composite Simpson on a 1/64-day save grid. Exact outputs must lie within item 3's
>   envelope of that truth; summer4's trapezoid error against it is reported. Inference with exact
>   observations is reported (item 5's IS efficiency and mean shifts between the two observation
>   models), not asserted: they are different likelihoods.
> - The same rule covers jump times (D-sj-1) and applies to any later default-on choice summer4
>   lacks: parity runs with the switch that restores summer4's behaviour; accuracy binds against a
>   truth for the model summer4rust actually solves.

### 5.4 Entry resolving D-perf-13 (applied to `docs/decisions/open.md`)

See the "From Phase 5" section of `open.md` (D-perf-13 resolved; D-phase5-1 with the breaks for
sign-off).

---

## 6. Tests

Every new test file starts `//! Card <id> (spec cumulative-outputs.md section <n>): ...`.

### 6.1 Solver (`crates/summer4-solve/tests/error_dim.rs`, card X0)

- `error_dim_excludes_trailing_states`: system A, dim 1, `y' = -y`, `y0 = 1`; system B, dim 2,
  `error_dim = 1`, `y0' = -y0`, `y1' = 50 cos(50 t)`, `y0 = [1, 0]`. Tsit5, PID rtol 1e-6, atol 1e-9,
  `t in [0, 10]`, saves at `0..=10`. Assert `stats.accepted`, `stats.rejected`, `stats.rhs_evals`
  equal, every save of `y0` bitwise equal between A and B, and `max_err_norm` bitwise equal.
- `error_dim_default_is_dim`: a system without the override reports `error_dim() == dim()`.

### 6.2 Model (`crates/summer4-model/tests/cumulative.rs`, card X1)

Models: `decay_model(rate)` copied from `tests/jumps.rs` (`EntryFlow "in"`, `ExitFlow "out"` with
rate `k`), and `summer4_parity::models::p9(BetaShape::Linear, 4)`. Daily saves `0..=20` for the
decay model, the P9 run spec otherwise. `cin`/`cout` denote `FlowCumulative { flows: [name],
where_: None, group_by: None, total: false }`.

- `constant_flow_integral_is_exact`: `rate = constant(2.0)`, `k = 0.5`, `y0 = [0]`; plan `cin` and
  `comp(None)`. `|cin(t) - 2t| <= 1e-12 (1 + 2t)` at every save.
- `exponential_flow_integral`: `rate = constant(0.0)`, `y0 = [1]`, `k = 0.5`; plan `cout` and
  `out` = `flow_mass("out")`. Truth `1 - exp(-0.5 t)`. Default tolerances (rtol 1e-6, atol 1e-9):
  `|err| <= 10 (1e-9 + 1e-6 |truth|)`; tight (1e-12, 1e-14): `|err| <= 1e-10`. Print the daily
  trapezoid error of `out` at `t = 20` and assert it is at least 100 times the exact error.
- `step_sequence_unchanged`: P9 linear 4 with plan `comp(None)` + `onset` and the same plus three
  totals `FlowCumulative { [onset], Some(Dest(age in g)), None, true }`, `Jumps::Auto` and
  `Jumps::Off`: `accepted`, `rejected`, `rhs_evals`, `jumps` equal; `compartments` saves bitwise
  equal; `max_err_norm` bitwise equal.
- `p9_accumulator_layout`: P9 linear 16 with the three totals: `model().n_acc() == 3`; the step
  tape has exactly one more instruction than without them and it is a `SegmentSum` reading the
  `onset` mass slot with `out` of length 3; `prepare(..).dim() == n_states + 3`,
  `error_dim() == n_states`; `RawResult::y_final.len() == n_states`; with the default compile the
  save tape of a plan holding only the three totals has 0 instructions; with `slice_save_tape =
  false` its first `n_step` instructions format-equal the step tape's.
- `merge_rules`: three disjoint totals give one block; two overlapping selections (`Dest(age in
  0_19)` total and an ungrouped `onset`) give two blocks with `n_acc = 1 + 16`.
- `fold_matches_unfolded`: on P9 linear 4, a total with `where_` versus the per-edge cumulative
  summed over the same columns: relative difference at most 1e-12 at every save.
- `cumulative_gradient`: decay model, `y0 = [1]`, `k` free, save `cout` at `T = 8`, cotangent 1:
  `vjp` gives `d/dk = T exp(-kT)` (k = 0.5) within 1e-8 relative at tight tolerances, and agrees
  with central finite differences (step 1e-6) within 1e-6 relative at default tolerances. Use the
  helpers of `tests/common/grad.rs`.
- `save_vjp_accumulates_once`: two consecutive `save_vjp` calls on one workspace (same inputs,
  `y_bar` and `h_bar` restarted from the same non-zero values) give bitwise equal results.
- `reference_matches_default`: P9 linear 4 with the three totals, `TapeOptions::reference()` versus
  default: every save and the gradient for unit cotangents bitwise equal.
- `cumulative_errors`: two flows without `group_by`/`total` give `ModelError::CumulativeFlows` with
  the message of section 3.1; an unknown flow gives `FlowNotSaved`.
- `tests/tape_equiv.rs`: the `InputKind` match gains `Accumulator` (random positive values, as
  `State`).

### 6.3 Post side (card X2)

`crates/summer4-outputs/tests/kernels.rs` (append):
- `row_diff_forward_and_vjp`: `x` 5 x 2 rows of distinct values, `hi = [1, 3, ROW_ZERO, 4]`,
  `lo = [0, 1, 0, ROW_NAN]`: out rows `x1-x0`, `x3-x1`, `0`, `NaN`. VJP with `v = 1` on every row
  and `x_bar` starting at 0: `x_bar` rows `[-1, 0, 0, 1, 0]` in each column (row 0 gives `+1` to 1
  and `-1` to 0, row 1 gives `+1` to 3 and `-1` to 1, the zero and NaN rows give nothing). A
  dual-number check of the VJP against the forward on random `v`.

`crates/summer4-outputs/tests/exact_rewrite.rs` (new):
- `p9_rewrite_shape`: `output_set_exact(16).exact_report()` lists `cases_0_19`, `cases_20_59`,
  `cases_60p` with `"integrate_intervals"`, `kept` empty; each `effective()` expression is the
  section 3.4 P9 form (match the node structure, the fold and `IntervalIncrements { Trapezoid, 7, 7 }`).
- `p9_bindings`: the effective plan of `output_set_exact(16)` holds `onset` (`FlowMass`) and three
  `FlowCumulative` requests keyed `cases_0_19__cumulative`, `cases_20_59__cumulative`,
  `cases_60p__cumulative`, in that order.
- `trapezoid_is_untouched`: with `Observation::Trapezoid` the plan, bindings and every expression
  are equal (`==`) to those of the same set before `with_observation`; `exact_report()` is empty.
- `non_flow_kept`: `compartments.integrate_intervals(Trapezoid)` and
  `(flow * 2.0).integrate_intervals(..)` (arithmetic in the integrand) are unchanged and listed in
  `kept`.
- `rolling_rules`: `rolling(7, Sum, center = true)`, `rolling(7, Mean)` and `rolling(7, Sum,
  min_periods = Some(0))` are not telescoped; `rolling(7, Sum, false, Some(3))` becomes
  `IntervalIncrements { .., 7, 3 }`; `(inc / 2.0 * rho).rolling(7)` telescopes through both factors.
- `plan_rows`: `plan_op` on a synthetic 8-row meta: `IntervalIncrements { Trapezoid, 3, 3 }` gives
  `hi = [1..7]`, `lo = [NAN, NAN, 0, 1, 2, 3, 4]`; Simpson on 9 rows `hi = [2, 4, 6, 8]`, `lo = [0,
  2, 4, 6]`; `CumulativeIncrement { 2.0, 5.0 }` on times `0..8` gives `hi = [Z, Z, 2, 3, 4, 5, Z, Z]`,
  `lo = 2`; `TotalIncrement` one row `(7, 0)`, `timed == false`; each error of the table in 3.4 with
  its exact text.

### 6.4 Problem and P9 (card X3)

`crates/summer4-outputs/tests/exact_outputs.rs` (new), the decay model of 6.2 through an
`OutputSet` with `out = flow_mass("out")`:
- `integrate_intervals_exact`: `out.integrate_intervals(Trapezoid)` in `Exact` mode equals
  `C(t_k) - C(t_{k-1})` of the closed form within `10 (atol + rtol |truth|)`; Simpson likewise on an
  odd grid; `integrate` and `cumulative_integral(2.0, 15.0)` (zero outside) likewise.
- `telescoped_equals_summed`: `out.integrate_intervals(Trapezoid).rolling(7, Sum)` (telescoped by
  E4) versus `(out.integrate_intervals(Trapezoid) + 0.0).rolling(7, Sum)` (an `Add` is outside the
  spine rule, so the rolling sum runs over the exact daily increments): relative difference at most
  1e-12 where finite, the same NaN rows (the first 6).

`crates/summer4-outputs/tests/p9_exact.rs` (new; `mod common; use common::p9;`, cases
`P9_linear`, `P9_linear_jumps`, `P9_smooth`, skip when refs are absent):
- `observation_path_present`: the exact problem has `has_observation_path()`, its
  `observation_saved()` plan holds exactly three `FlowCumulative` requests, each with `ts = [0, 7,
  ..., 210]`, and its save tape has 0 instructions; the trapezoid problem has none.
- `observation_path_matches_full_path`: at the three L5 points, exact with `narrow_saves(true)`
  versus `narrow_saves(false)`: `log_likelihood` and `log_likelihood_and_grad` bitwise; also with a
  step grid recorded at the truth point and set on both. A row the likelihood never reads (a
  warm-up row of NaN) must contribute exactly nothing to any cotangent on either path (amended in
  X3, after the full path gave a NaN gradient).
- `exact_truth_is_independent`: at the `truth` point and tight tolerances, the exact `cases_*`
  outputs versus the Simpson truth of 5.2: relative difference at most 1e-9; the tight `Trapezoid`
  likelihood versus `TRUTH.L5.log_likelihood`: at most 1e-8 relative (amended in X3: the reference
  comes from a different solver, diffrax Dopri8 at rtol 1e-12, and a likelihood summing about 500
  terms agrees with it to about 1e-9 at best; P9-linear measured 1.004e-9).
- `exact_accuracy`: at the L5 points and default tolerances, every exact `cases_*` value within
  `10 (atol + rtol |truth|)` of the Simpson truth; the likelihood rule of 5.2. Print `err_exact`,
  `err_trapezoid` and their ratio per case. Asserted for `P9_linear_jumps` and `P9_smooth` only:
  `P9_linear` without jump times has kinks the solver steps across, so its solver error (about 1e-3
  relative, shared by both observation modes) exceeds the bound; it is printed, not asserted, as
  decision 0005 item 3's jump-times exemption does for kinked inputs (amended in X3).
- `exact_gradient_matches_fd`: the existing `fd_check` logic (`p9_likelihood.rs`) on the exact
  problem at `c.tight()`; bound `1e-5` for kinked cases, else `FD_RTOL` (copy both helpers).
- Every test in this file checks all cases, collects the failures and asserts once at the end, so
  one failing case does not hide the others (amended in X3).
- `p9_exact_report` (informational): per case and L5 point, `ll_exact - ll_trapezoid` and the
  largest relative change of any `cases_*` value.
- `p9_trapezoid_matches_golden` stays in its own file (card X0) and keeps passing.

`crates/summer4-outputs/tests/tape_equiv_e2e.rs`: add a `P9_linear` exact case (default compile
versus `TapeOptions::reference()`, both exact): log-likelihood and gradient bitwise at the L5
points.

### 6.5 Inference (card X3, informational)

`crates/summer4-outputs/tests/inference_p9.rs`, new test `p9_exact_vs_trapezoid_report`, for
`P9_linear_jumps` over the summer4 posterior draws: `delta = ll_exact - ll_trapezoid` per draw;
print the IS efficiency, max `|delta|`, and the weighted mean shift of every site in posterior sd
(same formulas as `check`). Asserts only `LogLikStatus::Ok` for every draw. The posteriors may
differ legitimately; card X5 reports the numbers.

### 6.6 Golden capture of today's behaviour (card X0)

`crates/summer4-outputs/tests/p9_trapezoid_golden.rs`:
- `#[ignore] record_p9_trapezoid_golden`: for each case and L5 point, writes
  `crates/summer4-outputs/tests/fixtures/p9_trapezoid_golden.json`: `{ "os", "arch", "cases": {
  case: [ { "point", "ll": hex, "grad": [hex], "outputs": { "cases_<g>": [hex] } } ] } }` (hex =
  `format!("{:016x}", x.to_bits())`; `ll` from `log_likelihood`, `grad` from
  `log_likelihood_and_grad`, outputs from `evaluate` at that point).
- `p9_trapezoid_matches_golden`: skips (with a message) when the fixture or the refs are absent or
  `os`/`arch` differ from `std::env::consts`; otherwise recomputes with `c.problem(c.spec.clone())`
  and asserts every value bitwise, printing the first difference.
Recorded once on the unchanged base (`phase4/perf` tip), before any other card merges.

### 6.7 Python (card X4)

`crates/summer4-py/tests/test_observation.py` (new):
- `test_run_observation`: the decay model of 6.2 built in Python with an `OutputSet` holding
  `integrate_intervals()` of the exit flow: `observation="exact"` within `10 (atol + rtol |truth|)`
  of the closed form; `"trapezoid"` equal (`np.array_equal`) to the pre-change trapezoid formula
  computed in numpy from the run's own `out` saves; the default equals `"exact"`.
- `test_observation_errors`: the two messages of 2.2.
- `test_hidden_keys`: an exact run's result has no key ending `__cumulative` in `keys()`, `arrays`,
  iteration or `in`; `result["...__cumulative"]` raises `KeyError`; `final_state` has
  `n_states` values.
- `test_build_problem_observation`: `build_problem(..., observation="trapezoid")` and
  `BayesianModel(run_kwargs={"observation": "trapezoid"})` give the same log-likelihood (bitwise) as
  each other and differ from the default by more than 1e-9.

---

## 7. Measurement (card X5)

- `crates/summer4-model/tests/perf_p9.rs` `p9_scaling`, P9 cells: two arms beside `obs_saves`:
  - `exact`: the three totals of 6.2 on `obs_days()` (31 times) only, unit cotangents;
  - `exact_daily`: the same on `0..=210` (the accumulator cost alone, no narrowing).
  Print `PERF exact {key} default/exact {:.3} obs_saves/exact {:.3} default/exact_daily {:.3}`.
- `crates/summer4-outputs/tests/p9_likelihood.rs` `timing_p9`: arms `trapezoid`, `exact` (with the
  observation path) and `exact_full` (`narrow_saves(false)`) through
  `Problem::log_likelihood_and_grad` on `P9_linear`, `P9_linear_jumps` and `P9_smooth`.
- Strict protocol of perf-track.md section 3: `LAPTOP_BENCH=1 LAPTOP_BENCH_WAIT=1200
  scripts/laptop.sh test --release -p summer4-model --test perf_p9 p9_scaling -- --ignored
  --nocapture` and the same for `timing_p9`; exit 76 or the scanner warning: rerun.
- Report (not a gate; the decision is taken): if `trapezoid / exact < 0.98` on P9-linear 64
  through `timing_p9`, say so prominently and flag it to the maintainers.
- Write-up: `docs/results/cumulative-outputs.md` (new): the timing tables (strict status table as
  `perf-phase-d.md` results), 6.4's accuracy prints, 6.5's IS report, estimate against measured.

---

## 8. Cards

Worker rules for every card (put them in every brief): perf-phase-d.md section 2 ("Worker
rules"), plus: stop at about 150 tool calls and hand back what is done and what is left; pipe
builds and tests through `tail`/`grep` (`cargo -q`, failing tests only); read files with offset and
limit. Implementers do not commit. If a count or a bitwise check here does not hold, stop and report
the listing; do not change an expected value or loosen a bound.

Waves (cards in one wave have disjoint files; at most two run at once):

| Wave | Cards | Depends on |
|---|---|---|
| 1 | **X0** (types, solver `error_dim`, golden capture) | base |
| 2 | **X1** (model engine) ∥ **X2** (post side, rewrite, `Observation`) | X0 |
| 3 | **X3** (`Problem` observation path, P9 tests) ∥ **X4** (Python, default flip) | X1, X2 |
| 4 | **X5** (measurement and write-up) | X3, X4 |

### X0: types, solver `error_dim`, golden capture (Haiku-sized; one card, sequential steps)

1. **Golden first** (on the untouched base): write `tests/p9_trapezoid_golden.rs` (6.6) against
   the current API, run `scripts/laptop.sh test -p summer4-outputs --release --test
   p9_trapezoid_golden -- --ignored record --nocapture`, then the non-ignored test; keep the
   fixture.
2. `crates/summer4-expr/src/post.rs`: `Quantity::FlowCumulative` (3.1, with its doc) and
   `#[non_exhaustive]` on `Quantity`; the four `PostOpKind` variants and `IncRow` (3.4, with docs),
   `#[non_exhaustive]` on `PostOpKind`; `method()` arms.
3. `crates/summer4-model/src/tape/plan.rs`: `InputKind::Accumulator` (doc: "Hidden accumulator
   states (step tape; spec cumulative-outputs.md)") and `#[non_exhaustive]`.
4. Make the workspace compile: every exhaustive `match` on these enums gets an arm. Permanent arms:
   `SavePlan::flow_reads` (FlowCumulative flows), Python quantity repr in
   `crates/summer4-py/src/outputs.rs` (`FlowCumulative(flows=[...], total=...)`), parity
   `plans.rs` if it matches, `tests/tape_equiv.rs` (`Accumulator` as `State`). Temporary arms:
   `lower_save` and `plan_op` return `unimplemented!("card X1")` / `unimplemented!("card X2")`.
5. `crates/summer4-solve/src/system.rs`: `fn error_dim(&self) -> usize { self.dim() }` on
   `OdeSystem` with doc "Leading components that enter the error norm (spec
   cumulative-outputs.md section 3.3)". `controller.rs` and every `err_norm` call site (grep
   `err_norm(`): norm over `[..sys.error_dim()]` of `y0`, the candidate and the error, NaN guard on
   the same prefix. Tests 6.1.

Checks: `scripts/laptop.sh test -p summer4-solve --test error_dim`, `… -p summer4-solve --lib`,
`… -p summer4-solve --test solver`, `… -p summer4-solve --test jumps`, `… -p summer4-solve --test
grid`, `… -p summer4-outputs --release --test p9_trapezoid_golden`, `scripts/laptop.sh quick`.
Acceptance: every existing solver test bitwise unchanged; the golden test passes.

### X1: accumulator states in the model (Sonnet)

Files: `crates/summer4-model/src/{lower.rs, lower_acc.rs (new), lower_save.rs, prepared.rs,
run.rs, grad.rs, compiled.rs, save.rs (docs), error.rs, lib.rs}`, `tests/cumulative.rs` (new).
Implements 3.1's error, 3.2 entirely, `CompiledModel::n_acc`, `Prepared::solve_y0`,
`Prepared::error_dim`, `RawResult::y_final` truncation, the `RawResult::saves` doc of 3.7. Grep
`n_states()`, `y0()`, `solve(`, `solve_with`, `adjoint` in `summer4-model/src` and use the solver
length (`n + a`) for solves and adjoints, the model length elsewhere. Tests 6.2.

Checks: `scripts/laptop.sh test -p summer4-model --test cumulative`, `… --test save_slice`, `… --test
save_tape`, `… --test gradients`, `… --test jumps`, `… --test equiv_l3`, `… --release --test
tape_equiv`, `… --test tape_noalloc`, `scripts/laptop.sh quick`. Acceptance: 6.2; every existing
model test unchanged (no plan in them has a cumulative request, so `n_acc = 0` and nothing moves).

### X2: exact ops, rewrite and `Observation` (Sonnet)

Files: `crates/summer4-outputs/src/{observation.rs (new), exact.rs (new), plan.rs, kernels.rs,
outputset.rs, post_tape.rs, lib.rs}`, `tests/kernels.rs`, `tests/exact_rewrite.rs` (new),
`tests/common/p9.rs`. Implements 2.1's `Observation` (with `#[default]` on **`Trapezoid`** and the
doc line "The default becomes `Exact` in card X4"), `OutputSet::{observation, set_observation,
with_observation, exact_report}`, 3.4 entirely (ops, kernel, plans, rewrite, `effective`, binding
keys). `common/p9.rs`: `output_set(n)` returns `.with_observation(Observation::Trapezoid)`; new
`output_set_exact(n)` returns the same set with `Observation::Exact`. Tests 6.3 (structure and
kernels only; end-to-end runs need X1 and are card X3's).

Checks: `scripts/laptop.sh test -p summer4-outputs --test kernels`, `… --test exact_rewrite`, `…
--test post_tape`, `… --test output`, `… --test parity_l4`, `scripts/laptop.sh quick`. Acceptance:
6.3; with `Trapezoid` every existing outputs test unchanged.

### X3: `Problem` observation path and P9 tests (Sonnet)

Files: `crates/summer4-outputs/src/problem.rs`, `tests/exact_outputs.rs` (new), `tests/p9_exact.rs`
(new), `tests/tape_equiv_e2e.rs`, `tests/inference_p9.rs`. Implements `ProblemBuilder::{observation,
narrow_saves}`, `Problem::{observation, has_observation_path, observation_saved}` and 3.5
entirely (path construction, path selection, shared grid, per-path parameter offsets). Remove the
`unimplemented!` arms only if X1/X2 left any (they should not). Tests 6.4, 6.5.

Checks: `scripts/laptop.sh test -p summer4-outputs --release --test exact_outputs`, `… --test
p9_exact`, `… --test tape_equiv_e2e`, `… --test p9_likelihood -- --skip timing`, `… --test
step_grid_p9`, `… --test p9_trapezoid_golden`, `… --test inference_p9 exact -- --nocapture`,
`scripts/laptop.sh quick`. Acceptance: 6.4; the golden test bitwise; the IS report printed.

### X4: Python and the default flip (Sonnet)

Files: `crates/summer4-py/src/{model.rs, calibration.rs, outputs.rs}`, the Python stubs that
declare `jumps` (`crates/summer4-py/python/summer4rust/*.pyi` or the module docstrings),
`crates/summer4-py/python/summer4rust/calibration.py` only if `run_kwargs` filters keys,
`crates/summer4-py/tests/{test_observation.py (new), ladder_runs.py, p9_calibration.py}`,
`crates/summer4-outputs/src/observation.rs` (the flip only). Steps:
1. `observation_of(o: Option<&Bound<PyAny>>) -> PyResult<Observation>` beside `jumps_of`; the
   keyword on `run_py`/`CompiledModel.run` (sets the cloned set's mode before `plan` and
   `evaluate`) and `build_problem` (`ProblemBuilder::observation`); docstrings.
2. Hidden keys in `PyRunResult` (3.7), from the plan's request quantities.
3. Parity rule (5.1) in `ladder_runs.py` and `p9_calibration.py`.
4. Flip `#[default]` to `Exact` in `observation.rs`; update its doc.
5. Run the named suites below; a failing Python test that compares a flow quadrature with summer4
   or with trapezoid hand values gets `observation="trapezoid"` and a comment citing this spec;
   never change an expected number. List every such edit in the hand-back.
Tests 6.7.

Checks (the flip makes these the proof, so they are named): `scripts/laptop.sh test -p
summer4-outputs --test parity_l4`, `… --test parity_l5`, `… --test post_tape`, `… --test vjp_p7`,
`… --release --test inference_p7`, `… --release --test p9_trapezoid_golden`, `scripts/laptop.sh -e
py develop`, `scripts/laptop.sh -e py test-py`, `scripts/laptop.sh -e py stubtest`,
`scripts/laptop.sh -e pyparity test-py-parity -k "outputs or ladder or p9"`, `scripts/laptop.sh
quick`. Acceptance: 6.7; every parity suite passes with unchanged expected values.

### X5: measurement and write-up (Sonnet)

Files: `crates/summer4-model/tests/perf_p9.rs`, `crates/summer4-outputs/tests/p9_likelihood.rs`
(`timing_p9` only), `docs/results/cumulative-outputs.md` (new). Section 7. Build-check first
(`scripts/laptop.sh test --release -p summer4-model --test perf_p9 --no-run`, same for
`p9_likelihood`), one unbenched run to confirm the output parses, then the strict runs, then
`scripts/laptop.sh test -p summer4-outputs --release --test p9_exact -- --nocapture` and
`… --test inference_p9 exact -- --nocapture` for the accuracy and IS prints. NUTS is not part of
this phase.

### 8.1 The orchestrator's wide run (after each wave)

perf-phase-d.md section 9.2's list, plus `summer4-model --test cumulative`, `summer4-outputs
--test {exact_rewrite, exact_outputs, p9_exact, p9_trapezoid_golden}` (release), `summer4-solve
--test error_dim`, and after wave 3 `-e pyparity test-py-parity`.

---

## 9. Decisions for the maintainers

- **D-phase5-1 (provisional id): exact observation integrals on by default.** Adopted in substance
  on 2026-12-07 (D-perf-13). For sign-off: the breaks B1 to B6 (section 2.3). *Recommendation:*
  accept; B1 to B4 mark the enums `#[non_exhaustive]` in the same change, as D-perf-1 did for
  `Instr`, so later additions are not breaks.
- **Q1. Scope: flows only.** Quadratures of compartments (person-days), saved expressions and
  captures keep summer4's rule. *Recommendation:* flows only now; the same accumulator works for any
  step-stage quantity if wanted later.
- **Q2. Eager `Output` methods stay quadratures.** A computed `Output` has no solve to read.
  *Recommendation:* keep, and document on the three methods.
- **Q3. Error norm over model states only** (3.3). *Recommendation:* adopt; it keeps every solver
  statistic, jump plan and frozen grid shared between the two observation modes.
- **Q4. The observation path compiles a second `SavedModel`** (one more lowering per
  `ProblemBuilder::build`, milliseconds on P9) and is all-or-nothing across targets.
  *Recommendation:* accept; partial narrowing can come later if a model needs it.
- **Q5. Hidden save keys stay visible in Rust `RawResult::saves`**, hidden in Python.
  *Recommendation:* keep (Rust callers may want `C`; the key suffix makes them recognisable).
- **Q6. Default for ported summer4 models.** As D-sj-1 (a): summer4rust can't tell a ported model
  from a native one, so the parity harness, not the library default, keeps summer4's behaviour.
  *Recommendation:* adopt.
